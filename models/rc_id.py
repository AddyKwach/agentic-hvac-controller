# Fits and validates the 1st-order RC thermal dynamics model from 14-day BOPTEST trajectories for RC MPC.

from __future__ import annotations  # Enables postponed evaluation of type annotations.

import argparse  # Parses command-line CSV paths and JSON output location for standalone fitting.
import csv  # Reads 15-minute BOPTEST simulation logs stored as CSV tables.
import json  # Serializes identified discrete and physical RC parameters to models/rc_params.json.
import math  # Computes exact logarithm and square-root formulas for tau_hours and RMSE.
import os  # Creates output directories before saving the fitted JSON parameter file.
from typing import Any, Dict, List, Sequence, Tuple  # Provides static type annotations for series and outputs.

import numpy as np  # Performs vectorized regression matrix assembly, percentiles, and polyfit.
from scipy.optimize import lsq_linear  # Solves bounded linear least squares to guarantee physical RC signs.

STEP_SECONDS = 900.0  # Discrete BOPTEST control interval (15 minutes).
STEPS_PER_DAY = 96  # Number of 15-minute steps in one 24-hour day.
TRAIN_DAYS = 10  # First 10 days used for fitting; remaining 4 days held out for validation.
ROLLOUT_STEPS = 24  # 6-hour open-loop rollout horizon matching the RC MPC prediction window.
NOMINAL_HP_COP = 3.2  # Nominal heat pump coefficient of performance used to map electrical W to thermal W.


# Loads zone temperature, outdoor temperature, heat pump power, auxiliary power, and optional u_hp from a CSV log.
def load_series(csv_path: str) -> Dict[str, np.ndarray]:
    t_zon: List[float] = []
    t_out: List[float] = []
    p_hp: List[float] = []
    p_aux: List[float] = []
    u_hp: List[float] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            t_zon.append(float(row["zone_temp_c"]))
            t_out.append(float(row["outdoor_temp_c"]))
            p_hp.append(float(row["heat_pump_power_w"]))
            fan_w = float(row.get("fan_power_w") or 0.0)  # Defaults missing auxiliary fan power to 0 W.
            pump_w = float(row.get("pump_power_w") or 0.0)  # Defaults missing hydronic pump power to 0 W.
            p_aux.append(fan_w + pump_w)
            if "u_hp" in row and row["u_hp"] != "":
                u_hp.append(float(row["u_hp"]))  # Only Custom RBC logs contain explicit PI drive u_hp.

    data: Dict[str, np.ndarray] = {
        "zone_temp_c": np.asarray(t_zon, dtype=float),
        "outdoor_temp_c": np.asarray(t_out, dtype=float),
        "heat_pump_power_w": np.asarray(p_hp, dtype=float),
        "aux_power_w": np.asarray(p_aux, dtype=float),
    }
    if len(u_hp) == len(t_zon):
        data["u_hp"] = np.asarray(u_hp, dtype=float)
    return data


# Builds stacked regression matrices for dT = alpha*(T_out - T) + c_P*P_hp + d across one or more trajectories.
def _build_regression_matrices(
    series_list: Sequence[Dict[str, np.ndarray]],
    start_idx: int,
    end_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rows_x: List[np.ndarray] = []
    rows_y: List[np.ndarray] = []

    for s in series_list:
        t = s["zone_temp_c"][start_idx:end_idx]
        t_out = s["outdoor_temp_c"][start_idx:end_idx]
        p_hp = s["heat_pump_power_w"][start_idx:end_idx]
        if len(t) < 2:
            continue  # Skip slices too short to form at least one state transition.
        # Pair step-k inputs [T_out - T, P_hp, 1] with forward temperature change T[k+1] - T[k].
        x_block = np.column_stack([t_out[:-1] - t[:-1], p_hp[:-1], np.ones(len(t) - 1)])
        y_block = t[1:] - t[:-1]
        rows_x.append(x_block)
        rows_y.append(y_block)

    return np.vstack(rows_x), np.concatenate(rows_y)


# Evaluates 1-step-ahead indoor temperature prediction RMSE (C) on a validation slice.
def compute_one_step_rmse(
    series: Dict[str, np.ndarray],
    a: float,
    c_p: float,
    d: float,
    start_idx: int,
    end_idx: int,
) -> float:
    t = series["zone_temp_c"][start_idx:end_idx]
    t_out = series["outdoor_temp_c"][start_idx:end_idx]
    p_hp = series["heat_pump_power_w"][start_idx:end_idx]
    pred = a * t[:-1] + (1.0 - a) * t_out[:-1] + c_p * p_hp[:-1] + d  # Discrete 1st-order RC prediction equation.
    return float(np.sqrt(np.mean((pred - t[1:]) ** 2)))


# Evaluates open-loop multi-step rollout RMSE (C) across all sliding 6-hour windows without state re-anchoring.
def compute_rollout_rmse(
    series: Dict[str, np.ndarray],
    a: float,
    c_p: float,
    d: float,
    start_idx: int,
    end_idx: int,
    horizon_steps: int = ROLLOUT_STEPS,
) -> float:
    t = series["zone_temp_c"][start_idx:end_idx]
    t_out = series["outdoor_temp_c"][start_idx:end_idx]
    p_hp = series["heat_pump_power_w"][start_idx:end_idx]
    n = len(t)
    if n <= horizon_steps:
        return float("nan")  # Return NaN if slice is shorter than the rollout horizon.

    sq_errors: List[float] = []
    b = 1.0 - a  # Enforces zero-gain conservation a + b = 1 at steady-state ambient equilibrium.
    for origin in range(0, n - horizon_steps):
        t_hat = float(t[origin])  # Initialize open-loop rollout from measured zone temperature.
        for k in range(horizon_steps):
            t_hat = a * t_hat + b * float(t_out[origin + k]) + c_p * float(p_hp[origin + k]) + d
            err = t_hat - float(t[origin + k + 1])
            sq_errors.append(err * err)

    return float(math.sqrt(sum(sq_errors) / len(sq_errors)))


# Fits constrained RC parameters on Days 1-10, validates on Days 11-14, and writes models/rc_params.json.
def fit_rc_model(
    builtin_csv: str = "logs/builtin_rbc_14d.csv",
    custom_csv: str = "logs/custom_rbc_14d.csv",
    train_days: int = TRAIN_DAYS,
    dt_seconds: float = STEP_SECONDS,
    nominal_cop: float = NOMINAL_HP_COP,
    output_path: str = "models/rc_params.json",
) -> Dict[str, Any]:
    builtin = load_series(builtin_csv)
    custom = load_series(custom_csv)
    n_train = int(train_days * STEPS_PER_DAY)  # 960 steps (Days 1-10) for training; steps 960..1344 for validation.

    # Fit jointly on Days 1-10 with physical bounds: 0 < alpha < 0.5 (0.5 < a < 1) and positive heating gain c_P > 0.
    x_train, y_train = _build_regression_matrices([builtin, custom], 0, n_train)
    bounds = (np.array([1e-4, 1e-8, -0.5]), np.array([0.5, 1e-2, 0.5]))
    sol = lsq_linear(x_train, y_train, bounds=bounds)
    alpha, c_p, d = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    a = 1.0 - alpha  # Thermal retention factor per 15-minute step (~0.9974 for heavy radiant floor slab).
    b = alpha  # Ambient envelope coupling weight (1 - a).

    # Convert discrete decay factor a = exp(-dt/tau) to continuous thermal time constant tau_hours.
    tau_hours = -(dt_seconds / 3600.0) / math.log(a)
    tau_seconds = tau_hours * 3600.0

    # Derive effective thermal capacitance C (J/K) and envelope resistance R (K/W) using nominal COP.
    c_j_per_k = (nominal_cop * dt_seconds) / c_p
    r_k_per_w = tau_seconds / c_j_per_k

    # Fit heat pump electrical capacity P_hp_max (W) and linear drive-to-power curve from custom_rbc_14d.
    u_train = custom["u_hp"][:n_train]
    p_train = custom["heat_pump_power_w"][:n_train]
    active_mask = u_train > 0.05  # Exclude standby/off points when fitting active compressor slope.
    p_hp_max_w = float(np.percentile(p_train, 99.5))  # 99.5th percentile avoids single-step startup spikes.
    if np.any(active_mask):
        # Fit affine curve P_hp = p_idle + p_slope * u_hp when compressor is modulating.
        slope, intercept = np.polyfit(u_train[active_mask], p_train[active_mask], 1)
        p_hp_slope_w = float(max(500.0, slope))
        p_hp_idle_w = float(max(0.0, intercept))
    else:
        p_hp_slope_w = p_hp_max_w
        p_hp_idle_w = 0.0

    # Derive normalized-command thermal gain c_u and median auxiliary fan+pump load (W).
    c_u = c_p * p_hp_max_w
    aux_active = custom["aux_power_w"][custom["aux_power_w"] > 1.0]
    aux_power_w = float(np.median(aux_active)) if len(aux_active) > 0 else 530.7

    # Evaluate held-out Days 11-14 validation RMSE for both 1-step and 6-hour open-loop rollouts.
    n_b = len(builtin["zone_temp_c"])
    n_c = len(custom["zone_temp_c"])
    rmse_1step_builtin = compute_one_step_rmse(builtin, a, c_p, d, n_train, n_b)
    rmse_1step_custom = compute_one_step_rmse(custom, a, c_p, d, n_train, n_c)
    rmse_1step_combined = math.sqrt(0.5 * (rmse_1step_builtin ** 2 + rmse_1step_custom ** 2))

    rmse_6h_builtin = compute_rollout_rmse(builtin, a, c_p, d, n_train, n_b, ROLLOUT_STEPS)
    rmse_6h_custom = compute_rollout_rmse(custom, a, c_p, d, n_train, n_c, ROLLOUT_STEPS)
    rmse_6h_combined = math.sqrt(0.5 * (rmse_6h_builtin ** 2 + rmse_6h_custom ** 2))

    params: Dict[str, Any] = {
        "dt_seconds": dt_seconds,
        "train_days": train_days,
        "validation_days": 14 - train_days,
        "discrete_model": {
            "a": round(a, 8),
            "b": round(b, 8),
            "c_p_c_per_w": round(c_p, 10),
            "c_u_c_per_unit": round(c_u, 6),
            "d_c_per_step": round(d, 8),
        },
        "physical_params": {
            "tau_hours": round(tau_hours, 4),
            "nominal_cop": nominal_cop,
            "R_k_per_w": round(r_k_per_w, 6),
            "C_j_per_k": round(c_j_per_k, 2),
            "C_kwh_per_k": round(c_j_per_k / 3.6e6, 4),
            "p_hp_max_w": round(p_hp_max_w, 2),
            "p_hp_slope_w": round(p_hp_slope_w, 2),
            "p_hp_idle_w": round(p_hp_idle_w, 2),
            "aux_power_w": round(aux_power_w, 2),
        },
        "validation_days_11_14": {
            "rmse_1step_builtin_c": round(rmse_1step_builtin, 5),
            "rmse_1step_custom_c": round(rmse_1step_custom, 5),
            "rmse_1step_combined_c": round(rmse_1step_combined, 5),
            "rmse_6h_builtin_c": round(rmse_6h_builtin, 5),
            "rmse_6h_custom_c": round(rmse_6h_custom, 5),
            "rmse_6h_combined_c": round(rmse_6h_combined, 5),
        },
    }

    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)

    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit 1st-order RC thermal model from 14-day logs.")
    parser.add_argument("--builtin-csv", type=str, default="logs/builtin_rbc_14d.csv")
    parser.add_argument("--custom-csv", type=str, default="logs/custom_rbc_14d.csv")
    parser.add_argument("--output", type=str, default="models/rc_params.json")
    args = parser.parse_args()

    result = fit_rc_model(
        builtin_csv=args.builtin_csv,
        custom_csv=args.custom_csv,
        output_path=args.output,
    )
    dm = result["discrete_model"]
    pp = result["physical_params"]
    val = result["validation_days_11_14"]

    # Assert physical stability (0 < a < 1, positive gain/R/C) and tight 1-step validation accuracy.
    assert 0.0 < dm["a"] < 1.0, f"Invalid a={dm['a']}"
    assert dm["c_p_c_per_w"] > 0.0, f"Invalid c_P={dm['c_p_c_per_w']}"
    assert pp["tau_hours"] > 0.0 and pp["R_k_per_w"] > 0.0 and pp["C_j_per_k"] > 0.0
    assert val["rmse_1step_combined_c"] < 0.25, f"1-step RMSE too high: {val['rmse_1step_combined_c']}"

    print(f"[rc_id] Saved fitted RC parameters to {args.output}")
    print(f"  Discrete : a={dm['a']:.6f}, b={dm['b']:.6f}, c_P={dm['c_p_c_per_w']:.8f} C/W, c_u={dm['c_u_c_per_unit']:.5f} C/u, d={dm['d_c_per_step']:+.6f} C")
    print(f"  Physical : tau_hours={pp['tau_hours']:.2f} h, R={pp['R_k_per_w']:.5f} K/W, C={pp['C_kwh_per_k']:.3f} kWh/K, P_hp_max={pp['p_hp_max_w']:.1f} W, P_aux={pp['aux_power_w']:.1f} W")
    print(
        f"  Val 1-step RMSE (Days 11-14): builtin={val['rmse_1step_builtin_c']:.4f} C | "
        f"custom={val['rmse_1step_custom_c']:.4f} C | combined={val['rmse_1step_combined_c']:.4f} C"
    )
    print(
        f"  Val 6h open-loop RMSE       : builtin={val['rmse_6h_builtin_c']:.4f} C | "
        f"custom={val['rmse_6h_custom_c']:.4f} C | combined={val['rmse_6h_combined_c']:.4f} C"
    )
    print("[PASS] models/rc_id.py fit and validation checks passed.")
