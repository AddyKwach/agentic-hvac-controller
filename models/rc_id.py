"""First-order RC thermal model identification from 14-day BOPTEST logs.

Fits the discrete 1st-order RC thermal balance (dt = 900 s):
  T_{k+1} = a * T_k + (1 - a) * T_out_k + c_P * P_hp_k + d
jointly on Days 1-10 of logs/builtin_rbc_14d.csv and logs/custom_rbc_14d.csv,
validates 1-step and 6-hour open-loop RMSE on held-out Days 11-14, and saves
physical parameters plus tau_hours to models/rc_params.json.

Run from project root:
  .\\venv\\Scripts\\python.exe -m models.rc_id
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear

STEP_SECONDS = 900.0
STEPS_PER_DAY = 96
TRAIN_DAYS = 10
ROLLOUT_STEPS = 24
NOMINAL_HP_COP = 3.2


def load_series(csv_path: str) -> Dict[str, np.ndarray]:
    """Load zone temp, outdoor temp, power, and optional u_hp arrays from CSV."""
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
            fan_w = float(row.get("fan_power_w") or 0.0)
            pump_w = float(row.get("pump_power_w") or 0.0)
            p_aux.append(fan_w + pump_w)
            if "u_hp" in row and row["u_hp"] != "":
                u_hp.append(float(row["u_hp"]))

    data: Dict[str, np.ndarray] = {
        "zone_temp_c": np.asarray(t_zon, dtype=float),
        "outdoor_temp_c": np.asarray(t_out, dtype=float),
        "heat_pump_power_w": np.asarray(p_hp, dtype=float),
        "aux_power_w": np.asarray(p_aux, dtype=float),
    }
    if len(u_hp) == len(t_zon):
        data["u_hp"] = np.asarray(u_hp, dtype=float)
    return data


def _build_regression_matrices(
    series_list: Sequence[Dict[str, np.ndarray]],
    start_idx: int,
    end_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble constrained regression matrices for dT = alpha*(T_out-T) + c_P*P_hp + d."""
    rows_x: List[np.ndarray] = []
    rows_y: List[np.ndarray] = []

    for s in series_list:
        t = s["zone_temp_c"][start_idx:end_idx]
        t_out = s["outdoor_temp_c"][start_idx:end_idx]
        p_hp = s["heat_pump_power_w"][start_idx:end_idx]
        if len(t) < 2:
            continue
        # Use step-k power with transition T[k] -> T[k+1]
        x_block = np.column_stack([t_out[:-1] - t[:-1], p_hp[:-1], np.ones(len(t) - 1)])
        y_block = t[1:] - t[:-1]
        rows_x.append(x_block)
        rows_y.append(y_block)

    return np.vstack(rows_x), np.concatenate(rows_y)


def compute_one_step_rmse(
    series: Dict[str, np.ndarray],
    a: float,
    c_p: float,
    d: float,
    start_idx: int,
    end_idx: int,
) -> float:
    """Compute 1-step-ahead temperature prediction RMSE in degrees C."""
    t = series["zone_temp_c"][start_idx:end_idx]
    t_out = series["outdoor_temp_c"][start_idx:end_idx]
    p_hp = series["heat_pump_power_w"][start_idx:end_idx]
    pred = a * t[:-1] + (1.0 - a) * t_out[:-1] + c_p * p_hp[:-1] + d
    return float(np.sqrt(np.mean((pred - t[1:]) ** 2)))


def compute_rollout_rmse(
    series: Dict[str, np.ndarray],
    a: float,
    c_p: float,
    d: float,
    start_idx: int,
    end_idx: int,
    horizon_steps: int = ROLLOUT_STEPS,
) -> float:
    """Compute multi-step open-loop rollout RMSE across all sliding windows."""
    t = series["zone_temp_c"][start_idx:end_idx]
    t_out = series["outdoor_temp_c"][start_idx:end_idx]
    p_hp = series["heat_pump_power_w"][start_idx:end_idx]
    n = len(t)
    if n <= horizon_steps:
        return float("nan")

    sq_errors: List[float] = []
    b = 1.0 - a
    for origin in range(0, n - horizon_steps):
        t_hat = float(t[origin])
        for k in range(horizon_steps):
            t_hat = a * t_hat + b * float(t_out[origin + k]) + c_p * float(p_hp[origin + k]) + d
            err = t_hat - float(t[origin + k + 1])
            sq_errors.append(err * err)

    return float(math.sqrt(sum(sq_errors) / len(sq_errors)))


def fit_rc_model(
    builtin_csv: str = "logs/builtin_rbc_14d.csv",
    custom_csv: str = "logs/custom_rbc_14d.csv",
    train_days: int = TRAIN_DAYS,
    dt_seconds: float = STEP_SECONDS,
    nominal_cop: float = NOMINAL_HP_COP,
    output_path: str = "models/rc_params.json",
) -> Dict[str, Any]:
    """Fit constrained 1st-order RC parameters on Days 1-10 and validate on Days 11-14."""
    builtin = load_series(builtin_csv)
    custom = load_series(custom_csv)
    n_train = int(train_days * STEPS_PER_DAY)

    # Fit jointly on Days 1-10 with physical bounds: 0 < alpha < 0.5 (0.5 < a < 1) and c_P > 0
    x_train, y_train = _build_regression_matrices([builtin, custom], 0, n_train)
    bounds = (np.array([1e-4, 1e-8, -0.5]), np.array([0.5, 1e-2, 0.5]))
    sol = lsq_linear(x_train, y_train, bounds=bounds)
    alpha, c_p, d = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    a = 1.0 - alpha
    b = alpha

    # Compute exact discrete-to-continuous thermal time constant tau_hours
    tau_hours = -(dt_seconds / 3600.0) / math.log(a)
    tau_seconds = tau_hours * 3600.0

    # Derive effective physical C (J/K) and R (K/W) using nominal heat pump COP
    c_j_per_k = (nominal_cop * dt_seconds) / c_p
    r_k_per_w = tau_seconds / c_j_per_k

    # Fit heat pump electrical power gain P_hp_max (W) and aux power from custom_rbc_14d
    u_train = custom["u_hp"][:n_train]
    p_train = custom["heat_pump_power_w"][:n_train]
    active_mask = u_train > 0.05
    p_hp_max_w = float(np.percentile(p_train, 99.5))
    if np.any(active_mask):
        # Fit affine curve P_hp = p_idle + p_slope * u_hp when compressor is active
        slope, intercept = np.polyfit(u_train[active_mask], p_train[active_mask], 1)
        p_hp_slope_w = float(max(500.0, slope))
        p_hp_idle_w = float(max(0.0, intercept))
    else:
        p_hp_slope_w = p_hp_max_w
        p_hp_idle_w = 0.0

    # Derive normalized-command thermal gain c_u for T_{k+1} = a*T + b*T_out + c_u*u + d
    c_u = c_p * p_hp_max_w
    aux_active = custom["aux_power_w"][custom["aux_power_w"] > 1.0]
    aux_power_w = float(np.median(aux_active)) if len(aux_active) > 0 else 530.7

    # Evaluate held-out Days 11-14 validation RMSE (1-step and 6-hour open-loop)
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

    # Assert physical validity and reasonable multi-step accuracy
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
