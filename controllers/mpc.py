"""Receding-horizon linear/quadratic RC MPC supervisory HVAC controller.

Solves a 6-hour (24-step) convex QP in cvxpy (OSQP, fallback CLARABEL, and
deterministic CustomRBC fallback on solver failure) minimizing electricity cost,
occupied comfort violations, high-tariff peak demand, and power slew. Outputs a
supervisory zone setpoint routed through the shared SafetyGuardrails + PI loop.

Run offline self-test from project root:
  .\\venv\\Scripts\\python.exe -m controllers.mpc
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import cvxpy as cp
import numpy as np

from controllers.rbc import CustomRBC

DEFAULT_PARAMS_PATH = "models/rc_params.json"


def load_rc_params(params_path: str = DEFAULT_PARAMS_PATH) -> Dict[str, Any]:
    """Load identified RC parameters from JSON, falling back to nominal values."""
    if params_path and os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "dt_seconds": 900.0,
        "discrete_model": {
            "a": 0.997379,
            "b": 0.002621,
            "c_p_c_per_w": 4.062e-5,
            "d_c_per_step": -0.013826,
        },
        "physical_params": {
            "p_hp_max_w": 3307.6,
            "p_hp_slope_w": 2092.5,
            "p_hp_idle_w": 1097.2,
            "aux_power_w": 530.7,
        },
    }


def _pad_horizon(values: Sequence[float], length: int, default: float) -> np.ndarray:
    """Pad or truncate a forecast sequence to an exact horizon length."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return np.full(length, float(default), dtype=float)
    if len(clean) >= length:
        return np.asarray(clean[:length], dtype=float)
    pad = [clean[-1]] * (length - len(clean))
    return np.asarray(clean + pad, dtype=float)


class RCMPCController:
    """Receding-horizon quadratic RC MPC producing guarded supervisory setpoints."""

    def __init__(
        self,
        *,
        params_path: str = DEFAULT_PARAMS_PATH,
        params: Optional[Dict[str, Any]] = None,
        horizon_steps: int = 24,
        dt_seconds: float = 900.0,
        min_temp_c: float = 18.0,
        max_temp_c: float = 26.0,
        comfort_margin_c: float = 0.30,
        unoccupied_floor_c: float = 19.0,
        high_price_threshold: float = 0.2720,
        peak_power_limit_w: float = 3300.0,
        pi_kp: float = 0.5,
        pi_ki: float = 0.0001,
        w_cost: float = 1.0,
        w_comfort_lin: float = 6.0,
        w_comfort_quad: float = 18.0,
        w_peak_kw: float = 0.8,
        w_power_slew_kw: float = 0.02,
        w_temp_slew: float = 0.05,
        fallback_rbc: Optional[CustomRBC] = None,
    ) -> None:
        cfg = params if params is not None else load_rc_params(params_path)
        dm = cfg["discrete_model"]
        pp = cfg["physical_params"]

        self.a = float(dm["a"])
        self.b = float(dm["b"])
        self.c_p = float(dm["c_p_c_per_w"])
        self.d = float(dm["d_c_per_step"])

        self.p_hp_max_w = float(pp["p_hp_max_w"])
        self.p_hp_slope_w = float(pp.get("p_hp_slope_w", self.p_hp_max_w))
        self.p_hp_idle_w = float(pp.get("p_hp_idle_w", 0.0))
        self.aux_power_w = float(pp.get("aux_power_w", 530.7))

        self.horizon_steps = max(4, int(horizon_steps))
        self.dt_seconds = float(dt_seconds)
        self.dt_hours = self.dt_seconds / 3600.0
        self.min_temp_c = float(min_temp_c)
        self.max_temp_c = float(max_temp_c)
        self.comfort_margin_c = float(comfort_margin_c)
        self.unoccupied_floor_c = float(unoccupied_floor_c)
        self.high_price_threshold = float(high_price_threshold)
        self.peak_power_limit_w = float(peak_power_limit_w)
        self.pi_kp = float(pi_kp)
        self.pi_ki = float(pi_ki)

        self.w_cost = float(w_cost)
        self.w_comfort_lin = float(w_comfort_lin)
        self.w_comfort_quad = float(w_comfort_quad)
        self.w_peak_kw = float(w_peak_kw)
        self.w_power_slew_kw = float(w_power_slew_kw)
        self.w_temp_slew = float(w_temp_slew)

        self.fallback_rbc = fallback_rbc if fallback_rbc is not None else CustomRBC(
            high_price_threshold=self.high_price_threshold
        )
        self._prev_opt_power_w: Optional[float] = None

    def reset(self) -> None:
        """Reset internal warm-start power history between runs."""
        self._prev_opt_power_w = None

    def _power_to_drive(self, power_w: float) -> float:
        """Map optimal heat pump electrical power (W) to normalized PI drive u in [0, 1]."""
        if power_w <= 250.0:
            return 0.0
        if power_w <= self.p_hp_idle_w:
            # Smoothly scale low-load demand into the compressor turn-on region
            return max(0.0, min(0.15, 0.15 * (power_w / max(1.0, self.p_hp_idle_w))))
        u_val = (power_w - self.p_hp_idle_w) / max(1.0, self.p_hp_slope_w)
        return float(max(0.0, min(1.0, u_val)))

    def _map_to_supervisory_setpoint(
        self,
        *,
        current_temp_c: float,
        opt_temps: np.ndarray,
        opt_power_w: float,
        occupied_now: bool,
        lower_setp_now: float,
        upper_setp_now: float,
        pi_integral: Optional[float],
    ) -> float:
        """Convert optimal MPC power and trajectory into a responsive PI target setpoint."""
        u_target = self._power_to_drive(opt_power_w)
        lookahead_idx = min(4, len(opt_temps) - 1)
        t_lookahead = float(opt_temps[lookahead_idx])

        if pi_integral is not None:
            # Invert inner PI law u = Kp*(T_set - T_zon) + Ki*I to eliminate radiant-slab lag
            u_int = self.pi_ki * float(pi_integral)
            sp_inv = current_temp_c + (u_target - u_int) / max(1e-6, self.pi_kp)
            # Blend PI inversion with 1-hour optimal temperature for smooth tracking
            raw_sp = 0.75 * sp_inv + 0.25 * t_lookahead
        else:
            # Fallback lead mapping when PI integral state is unavailable
            raw_sp = t_lookahead + 1.2 * (u_target - 0.4)

        # Keep setpoint inside hard envelope and active occupied comfort bounds
        lo_bound = max(self.min_temp_c, lower_setp_now) if occupied_now else self.min_temp_c
        hi_bound = min(self.max_temp_c, upper_setp_now) if occupied_now else self.max_temp_c
        if lo_bound > hi_bound:
            hi_bound = lo_bound
        return round(float(max(lo_bound, min(hi_bound, raw_sp))), 2)

    def _solve_qp(
        self,
        current_temp_c: float,
        t_out: np.ndarray,
        prices: np.ndarray,
        lower_setp: np.ndarray,
        upper_setp: np.ndarray,
        occupied: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """Solve the 6-hour convex QP with OSQP and CLARABEL fallback."""
        n = self.horizon_steps
        t_var = cp.Variable(n + 1)
        p_kw = cp.Variable(n, nonneg=True)
        s_lo = cp.Variable(n, nonneg=True)
        s_hi = cp.Variable(n, nonneg=True)
        s_pk = cp.Variable(n, nonneg=True)

        p_max_kw = self.p_hp_max_w / 1000.0
        hp_peak_kw = max(0.5, (self.peak_power_limit_w - self.aux_power_w) / 1000.0)
        c_p_kw = self.c_p * 1000.0

        constraints: List[Any] = [
            t_var[0] == current_temp_c,
            t_var[1:] >= self.min_temp_c,
            t_var[1:] <= self.max_temp_c,
            p_kw <= p_max_kw,
        ]

        # Enforce 1st-order RC dynamics and active comfort constraints across the horizon
        for k in range(n):
            constraints.append(
                t_var[k + 1] == self.a * t_var[k] + self.b * t_out[k] + c_p_kw * p_kw[k] + self.d
            )
            if occupied[k] > 0.5:
                eff_lo = min(self.max_temp_c, max(self.min_temp_c, lower_setp[k] + self.comfort_margin_c))
                eff_hi = max(eff_lo, min(self.max_temp_c, upper_setp[k]))
                constraints.append(t_var[k + 1] + s_lo[k] >= eff_lo)
                constraints.append(t_var[k + 1] - s_hi[k] <= eff_hi)
            else:
                # Preserve moderate unoccupied slab temperature to ease return-to-comfort recovery
                constraints.append(t_var[k + 1] + s_lo[k] >= self.unoccupied_floor_c)
                constraints.append(t_var[k + 1] - s_hi[k] <= self.max_temp_c)

            if prices[k] >= self.high_price_threshold:
                constraints.append(p_kw[k] - s_pk[k] <= hp_peak_kw)

        # Build convex quadratic objective balancing energy cost, comfort, peak load, and slew
        energy_cost = cp.sum(cp.multiply(prices, p_kw)) * self.dt_hours
        comfort_pen = (
            self.w_comfort_lin * cp.sum(s_lo + s_hi)
            + self.w_comfort_quad * cp.sum_squares(s_lo)
            + self.w_comfort_quad * cp.sum_squares(s_hi)
        )
        peak_pen = self.w_peak_kw * cp.sum_squares(s_pk)
        power_slew = self.w_power_slew_kw * cp.sum_squares(p_kw[1:] - p_kw[:-1])
        if self._prev_opt_power_w is not None:
            power_slew = power_slew + self.w_power_slew_kw * cp.square(p_kw[0] - (self._prev_opt_power_w / 1000.0))
        temp_slew = self.w_temp_slew * cp.sum_squares(t_var[1:] - t_var[:-1])

        problem = cp.Problem(
            cp.Minimize(self.w_cost * energy_cost + comfort_pen + peak_pen + power_slew + temp_slew),
            constraints,
        )

        # Try OSQP first, then CLARABEL if OSQP does not reach an optimal solution
        last_status = "solver_error"
        for solver_name, solver_obj in [("OSQP", cp.OSQP), ("CLARABEL", cp.CLARABEL)]:
            try:
                problem.solve(solver=solver_obj, warm_start=True, verbose=False)
                last_status = f"{solver_name}:{problem.status}"
                if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and t_var.value is not None and p_kw.value is not None:
                    return np.asarray(t_var.value, dtype=float), np.asarray(p_kw.value, dtype=float) * 1000.0, last_status
            except Exception as exc:
                last_status = f"{solver_name}_exc:{type(exc).__name__}"

        return None, None, last_status

    def compute(
        self,
        *,
        current_temp_c: float,
        outdoor_forecast_c: Sequence[float],
        price_forecast_eur_kwh: Sequence[float],
        lower_setp_forecast_c: Sequence[float],
        upper_setp_forecast_c: Sequence[float],
        occupancy_forecast: Sequence[float],
        pi_integral: Optional[float] = None,
        sim_time_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Solve receding-horizon RC MPC and return supervisory setpoint plus diagnostics."""
        t0 = time.perf_counter()
        n = self.horizon_steps

        t_out = _pad_horizon(outdoor_forecast_c, n, default=0.0)
        prices = _pad_horizon(price_forecast_eur_kwh, n, default=0.25)
        lo_sp = _pad_horizon(lower_setp_forecast_c, n, default=21.0)
        hi_sp = _pad_horizon(upper_setp_forecast_c, n, default=24.0)
        occ = _pad_horizon(occupancy_forecast, n, default=1.0)
        occ_flags = (occ > 0.0).astype(float)

        opt_temps, opt_powers, status = self._solve_qp(
            current_temp_c=float(current_temp_c),
            t_out=t_out,
            prices=prices,
            lower_setp=lo_sp,
            upper_setp=hi_sp,
            occupied=occ_flags,
        )
        solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if opt_temps is None or opt_powers is None:
            # Fall back deterministically to CustomRBC on solver failure
            fb_sp = self.fallback_rbc.compute(
                sim_time_s=sim_time_s,
                current_price=float(prices[0]),
                active_lower_setp_c=float(lo_sp[0]),
                occupied=bool(occ_flags[0] > 0.5),
            )
            return {
                "setpoint_c": fb_sp,
                "pred_next_temp_c": round(float(current_temp_c), 4),
                "opt_power_w": 0.0,
                "opt_drive_u": 0.0,
                "solve_ms": solve_ms,
                "status": f"rbc_fallback({status})",
                "used_fallback": True,
            }

        opt_p0 = float(max(0.0, opt_powers[0]))
        self._prev_opt_power_w = opt_p0
        target_sp = self._map_to_supervisory_setpoint(
            current_temp_c=float(current_temp_c),
            opt_temps=opt_temps,
            opt_power_w=opt_p0,
            occupied_now=bool(occ_flags[0] > 0.5),
            lower_setp_now=float(lo_sp[0]),
            upper_setp_now=float(hi_sp[0]),
            pi_integral=pi_integral,
        )

        return {
            "setpoint_c": target_sp,
            "pred_next_temp_c": round(float(opt_temps[1]), 4),
            "opt_power_w": round(opt_p0, 2),
            "opt_drive_u": round(self._power_to_drive(opt_p0), 4),
            "solve_ms": solve_ms,
            "status": status,
            "used_fallback": False,
        }


if __name__ == "__main__":
    mpc = RCMPCController()
    n = mpc.horizon_steps

    # 1. Steady occupied comfort when cold outdoors
    r_occ = mpc.compute(
        current_temp_c=20.6,
        outdoor_forecast_c=[0.0] * n,
        price_forecast_eur_kwh=[0.25] * n,
        lower_setp_forecast_c=[21.0] * n,
        upper_setp_forecast_c=[24.0] * n,
        occupancy_forecast=[5.0] * n,
        pi_integral=2500.0,
    )
    assert not r_occ["used_fallback"] and r_occ["setpoint_c"] >= 21.0 and r_occ["opt_power_w"] > 1000.0

    # 2. Pre-heating ahead of an upcoming high-tariff spike (off-peak now -> high tariff in 2h)
    mpc.reset()
    spike_prices = [0.23] * 8 + [0.34] * 16
    r_preheat = mpc.compute(
        current_temp_c=21.2,
        outdoor_forecast_c=[-1.0] * n,
        price_forecast_eur_kwh=spike_prices,
        lower_setp_forecast_c=[21.0] * n,
        upper_setp_forecast_c=[24.0] * n,
        occupancy_forecast=[5.0] * n,
        pi_integral=3000.0,
    )
    mpc.reset()
    flat_prices = [0.28] * n
    r_flat = mpc.compute(
        current_temp_c=21.2,
        outdoor_forecast_c=[-1.0] * n,
        price_forecast_eur_kwh=flat_prices,
        lower_setp_forecast_c=[21.0] * n,
        upper_setp_forecast_c=[24.0] * n,
        occupancy_forecast=[5.0] * n,
        pi_integral=3000.0,
    )
    assert not r_preheat["used_fallback"] and r_preheat["opt_power_w"] >= r_flat["opt_power_w"]

    # 3. Unoccupied setback reduces power when already warm
    mpc.reset()
    r_unocc = mpc.compute(
        current_temp_c=21.5,
        outdoor_forecast_c=[3.0] * n,
        price_forecast_eur_kwh=[0.28] * n,
        lower_setp_forecast_c=[15.0] * n,
        upper_setp_forecast_c=[30.0] * n,
        occupancy_forecast=[0.0] * n,
        pi_integral=3000.0,
    )
    assert not r_unocc["used_fallback"] and r_unocc["opt_power_w"] < 300.0 and r_unocc["setpoint_c"] < 21.5

    # 4. Deterministic CustomRBC fallback on forced solver failure
    mpc_bad = RCMPCController()
    mpc_bad._solve_qp = lambda *args, **kwargs: (None, None, "forced_fail")  # type: ignore[method-assign]
    r_fb = mpc_bad.compute(
        current_temp_c=21.0,
        outdoor_forecast_c=[1.0] * n,
        price_forecast_eur_kwh=[0.25] * n,
        lower_setp_forecast_c=[21.0] * n,
        upper_setp_forecast_c=[24.0] * n,
        occupancy_forecast=[5.0] * n,
    )
    assert r_fb["used_fallback"] is True and r_fb["setpoint_c"] == 21.5

    print(
        f"[PASS] controllers/mpc.py offline tests passed "
        f"(occ SP={r_occ['setpoint_c']} C, preheat P={r_preheat['opt_power_w']:.0f} W vs flat {r_flat['opt_power_w']:.0f} W, "
        f"unocc SP={r_unocc['setpoint_c']} C, solve={r_occ['solve_ms']:.1f} ms)."
    )
