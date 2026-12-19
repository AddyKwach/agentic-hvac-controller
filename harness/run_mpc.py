"""Benchmark runner for the Receding-Horizon RC MPC supervisory controller.

Runs controllers/mpc.py over a 6-hour forecast horizon on the local Docker
BOPTEST bestest_hydronic_heat_pump scenario (peak_heat_day + highly_dynamic,
dt = 900 s), routing every proposed setpoint through the shared 4-layer
SafetyGuardrails -> PIController -> BOPTESTClient.advance() stack.

Run from project root:
  .\\venv\\Scripts\\python.exe -m harness.run_mpc --days 1
  .\\venv\\Scripts\\python.exe -m harness.run_mpc --days 14
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional

from controllers.guardrails import SafetyGuardrails
from controllers.mpc import DEFAULT_PARAMS_PATH, RCMPCController
from controllers.pi_controller import PIController
from controllers.rbc import CustomRBC
from harness.boptest_client import (
    BOPTESTClient,
    DEFAULT_FORECAST_CONTEXT_POINTS,
    kelvin_to_celsius,
    parse_state,
)
from harness.run_rbc import (
    DEFAULT_SCENARIO_DAYS,
    STEP_SECONDS,
    STEPS_PER_DAY,
    count_reversals,
    percentile,
    print_kpis,
    print_power_stats,
    print_price_stats,
    resolve_steps,
    write_csv,
)


def run_mpc_scenario(
    *,
    base_url: str = "http://127.0.0.1:8000",
    total_steps: int = DEFAULT_SCENARIO_DAYS * STEPS_PER_DAY,
    horizon_hours: float = 6.0,
    params_path: str = DEFAULT_PARAMS_PATH,
    price_threshold: float = 0.2720,
    peak_power_limit_w: float = 3300.0,
    output_path: str = "logs/mpc_14d.csv",
    kpi_output_path: str = "logs/mpc_kpis.json",
) -> Dict[str, Any]:
    """Run RC MPC -> SafetyGuardrails -> PIController on peak_heat_day + highly_dynamic."""
    horizon_steps = max(4, int(round((float(horizon_hours) * 3600.0) / STEP_SECONDS)))
    horizon_s = horizon_steps * STEP_SECONDS

    rbc = CustomRBC(
        occupied_base_c=21.0,
        comfort_margin_c=0.5,
        unoccupied_setpoint_c=19.5,
        enable_price_setback=True,
        high_price_setback_c=1.0,
        high_price_threshold=price_threshold,
    )
    guardrails = SafetyGuardrails(
        peak_power_limit_w=peak_power_limit_w,
        fallback_rbc=rbc,
    )
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=STEP_SECONDS)
    mpc = RCMPCController(
        params_path=params_path,
        horizon_steps=horizon_steps,
        dt_seconds=float(STEP_SECONDS),
        high_price_threshold=price_threshold,
        peak_power_limit_w=peak_power_limit_w,
        pi_kp=pi.kp,
        pi_ki=pi.ki,
        fallback_rbc=rbc,
    )

    rows: List[Dict[str, Any]] = []
    hp_powers: List[float] = []
    total_powers: List[float] = []
    prices: List[float] = []
    u_series: List[float] = []
    solve_times_ms: List[float] = []
    reason_counts: Counter = Counter()
    clamped_steps = 0
    fallback_steps = 0
    mpc_fallbacks = 0
    prev_safe_sp: Optional[float] = None

    print(
        f"[rc_mpc] Starting RC MPC on peak_heat_day + highly_dynamic "
        f"({total_steps} steps = {total_steps / STEPS_PER_DAY:.2f} days, "
        f"horizon={horizon_hours:.1f} h / {horizon_steps} steps, "
        f"peak_limit={peak_power_limit_w:.0f} W)..."
    )

    with BOPTESTClient(base_url=base_url) as client:
        obs = client.set_scenario(time_period="peak_heat_day", electricity_price="highly_dynamic")
        client.set_step(STEP_SECONDS)
        fc_points = list(DEFAULT_FORECAST_CONTEXT_POINTS) + [client.price_point_name]

        for step_idx in range(1, total_steps + 1):
            # Query 6-hour forecast once per step for both current context and MPC horizon
            fc = client.get_forecast(point_names=fc_points, horizon=horizon_s, interval=STEP_SECONDS)
            pre_state = parse_state(obs, fc, price_point=client.price_point_name)
            curr_price = pre_state["price_eur_kwh"]
            if curr_price is not None:
                prices.append(curr_price)
            is_high_tariff = curr_price is not None and curr_price >= price_threshold

            # Convert Kelvin forecast trajectories to Celsius for the RC QP
            tdry_c = [kelvin_to_celsius(v) for v in (fc.get("TDryBul") or [])]
            lo_c = [kelvin_to_celsius(v) for v in (fc.get("LowerSetp[1]") or [])]
            hi_c = [kelvin_to_celsius(v) for v in (fc.get("UpperSetp[1]") or [])]
            occ_fc = [float(v) for v in (fc.get("Occupancy[1]") or [])]
            price_fc = [float(v) for v in (fc.get(client.price_point_name) or [])]

            # 1. Solve receding-horizon RC MPC using live PI integral for lag-free setpoint tracking
            mpc_res = mpc.compute(
                current_temp_c=pre_state["zone_temp_c"],
                outdoor_forecast_c=tdry_c,
                price_forecast_eur_kwh=price_fc,
                lower_setp_forecast_c=lo_c,
                upper_setp_forecast_c=hi_c,
                occupancy_forecast=occ_fc,
                pi_integral=pi.integral,
                sim_time_s=pre_state["sim_time_s"],
            )
            raw_sp = mpc_res["setpoint_c"]
            solve_times_ms.append(mpc_res["solve_ms"])
            if mpc_res["used_fallback"]:
                mpc_fallbacks += 1

            # 2. Route proposed setpoint strictly through shared 4-layer SafetyGuardrails
            gr = guardrails.validate(
                raw_sp,
                previous_setpoint=prev_safe_sp,
                current_temp_c=pre_state["zone_temp_c"],
                occupancy=pre_state["occupancy"],
                comfort_min_c=pre_state["lower_setp_c"],
                comfort_max_c=pre_state["upper_setp_c"],
                power_w=pre_state["total_elec_power_w"],
                is_high_tariff=is_high_tariff,
                current_price=curr_price,
                sim_time_s=pre_state["sim_time_s"],
            )
            safe_sp = gr["safe_setpoint"]
            prev_safe_sp = safe_sp

            if gr["was_clamped"]:
                clamped_steps += 1
            if gr["used_fallback"]:
                fallback_steps += 1
            for reason in gr["reasons"]:
                reason_counts[reason] += 1

            # 3. Execute shared inner-loop PI controller and advance BOPTEST
            u = pi.compute(safe_sp, pre_state["zone_temp_c"])
            u_series.append(u)

            next_obs = client.advance({"oveHeaPumY_activate": 1, "oveHeaPumY_u": u})
            if next_obs is None:
                print(f"  [rc_mpc] Scenario ended naturally at step {step_idx - 1}.")
                break
            obs = next_obs
            post_state = parse_state(obs, fc, price_point=client.price_point_name)

            hp_powers.append(post_state["heat_pump_power_w"])
            total_powers.append(post_state["total_elec_power_w"])
            rows.append(
                {
                    "step": step_idx,
                    "sim_time_s": round(post_state["sim_time_s"], 1),
                    "hour_of_day": round(pre_state["hour_of_day"], 4),
                    "zone_temp_c": round(post_state["zone_temp_c"], 4),
                    "outdoor_temp_c": round(post_state["outdoor_temp_c"], 3) if post_state["outdoor_temp_c"] is not None else "",
                    "occupancy": pre_state["occupancy"],
                    "lower_setp_c": round(pre_state["lower_setp_c"], 2) if pre_state["lower_setp_c"] is not None else "",
                    "upper_setp_c": round(pre_state["upper_setp_c"], 2) if pre_state["upper_setp_c"] is not None else "",
                    "price_eur_kwh": round(curr_price, 5) if curr_price is not None else "",
                    "is_high_tariff": int(is_high_tariff),
                    "raw_setpoint_c": raw_sp,
                    "safe_setpoint_c": safe_sp,
                    "was_clamped": int(gr["was_clamped"]),
                    "used_fallback": int(gr["used_fallback"]),
                    "guardrail_reasons": ";".join(gr["reasons"]),
                    "u_hp": round(u, 4),
                    "integral": round(pi.integral, 2),
                    "heat_pump_power_w": round(post_state["heat_pump_power_w"], 2),
                    "fan_power_w": round(post_state["fan_power_w"], 2),
                    "pump_power_w": round(post_state["pump_power_w"], 2),
                    "total_elec_power_w": round(post_state["total_elec_power_w"], 2),
                    "mpc_pred_temp_c": mpc_res["pred_next_temp_c"],
                    "mpc_opt_power_w": mpc_res["opt_power_w"],
                    "mpc_solve_ms": mpc_res["solve_ms"],
                    "mpc_status": mpc_res["status"],
                }
            )

            if step_idx % STEPS_PER_DAY == 0 or step_idx == total_steps:
                print(
                    f"  Day {step_idx / STEPS_PER_DAY:05.2f} (step {step_idx:4d}) | "
                    f"T_zon={post_state['zone_temp_c']:.2f} C | raw={raw_sp:.2f} -> safe={safe_sp:.2f} C | "
                    f"u={u:.3f} | P_tot={post_state['total_elec_power_w']:.1f} W | "
                    f"solve={mpc_res['solve_ms']:.1f} ms"
                )

        kpis = client.get_kpis()

    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_path, fieldnames, rows)

    reversals = count_reversals(u_series)
    mean_solve = sum(solve_times_ms) / len(solve_times_ms) if solve_times_ms else 0.0
    p95_solve = percentile(solve_times_ms, 95) if solve_times_ms else 0.0
    max_solve = max(solve_times_ms) if solve_times_ms else 0.0
    max_total_power = max(total_powers) if total_powers else 0.0

    summary = {
        "controller": "rc_mpc",
        "steps": len(rows),
        "days": round(len(rows) / STEPS_PER_DAY, 2),
        "horizon_hours": horizon_hours,
        "csv_path": output_path,
        "official_kpis": kpis,
        "diagnostics": {
            "clamped_steps": clamped_steps,
            "guardrail_fallback_steps": fallback_steps,
            "mpc_solver_fallbacks": mpc_fallbacks,
            "guardrail_reasons": dict(reason_counts.most_common()),
            "actuator_reversals_u_hp": reversals,
            "max_total_elec_power_w": round(max_total_power, 2),
            "max_heat_pump_power_w": round(max(hp_powers), 2) if hp_powers else 0.0,
            "solve_ms_mean": round(mean_solve, 2),
            "solve_ms_p95": round(p95_solve, 2),
            "solve_ms_max": round(max_solve, 2),
        },
    }

    kpi_parent = os.path.dirname(kpi_output_path)
    if kpi_parent:
        os.makedirs(kpi_parent, exist_ok=True)
    with open(kpi_output_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n[rc_mpc] Saved {len(rows)} steps to {output_path} and KPIs to {kpi_output_path}")
    print("\n--- Guardrail, Actuator & Solver Diagnostics ---")
    print(f"  Clamped steps        : {clamped_steps}/{len(rows)}")
    print(f"  Guardrail fallbacks  : {fallback_steps}/{len(rows)}")
    print(f"  MPC solver fallbacks : {mpc_fallbacks}/{len(rows)}")
    print(f"  Actuator reversals   : {reversals}")
    print(f"  Solver time (ms)     : mean={mean_solve:.2f} | p95={p95_solve:.2f} | max={max_solve:.2f}")
    if reason_counts:
        print("  Trigger breakdown    :")
        for reason, count in reason_counts.most_common():
            print(f"    - {reason}: {count}")
    else:
        print("  Trigger breakdown    : none")
    print_power_stats(hp_powers, total_powers)
    print_price_stats(prices, threshold=price_threshold)
    print_kpis("Receding-Horizon RC MPC", kpis)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Receding-Horizon RC MPC benchmark on BOPTEST.")
    parser.add_argument(
        "--days",
        type=float,
        default=DEFAULT_SCENARIO_DAYS,
        help=f"Scenario duration in days (default: {DEFAULT_SCENARIO_DAYS} days = 1344 steps)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Explicit 900s step count (overrides --days)")
    parser.add_argument("--horizon-hours", type=float, default=6.0, help="MPC prediction horizon in hours (default: 6.0)")
    parser.add_argument("--params", type=str, default=DEFAULT_PARAMS_PATH, help="Fitted RC parameters JSON path")
    parser.add_argument("--price-threshold", type=float, default=0.2720, help="High-tariff threshold (EUR/kWh)")
    parser.add_argument("--peak-limit-w", type=float, default=3300.0, help="Layer 3 peak power ceiling (W)")
    parser.add_argument("--output", type=str, default=None, help="Optional CSV output path")
    parser.add_argument("--kpi-output", type=str, default=None, help="Optional KPI summary JSON output path")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000", help="Local BOPTEST server URL")
    args = parser.parse_args()

    total_steps = resolve_steps(days=args.days, steps=args.steps, default_days=DEFAULT_SCENARIO_DAYS)
    is_full_14d = total_steps >= DEFAULT_SCENARIO_DAYS * STEPS_PER_DAY
    csv_out = args.output or ("logs/mpc_14d.csv" if is_full_14d else "logs/mpc_run.csv")
    kpi_out = args.kpi_output or ("logs/mpc_kpis.json" if is_full_14d else "logs/mpc_run_kpis.json")

    run_mpc_scenario(
        base_url=args.base_url,
        total_steps=total_steps,
        horizon_hours=args.horizon_hours,
        params_path=args.params,
        price_threshold=args.price_threshold,
        peak_power_limit_w=args.peak_limit_w,
        output_path=csv_out,
        kpi_output_path=kpi_out,
    )


if __name__ == "__main__":
    main()
