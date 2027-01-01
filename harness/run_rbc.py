# Multi-mode benchmark runner executing 24h PI verification, Built-In BOPTEST RBC, and Custom RBC with shared KPI/chatter helpers for KELVIN.

from __future__ import annotations  # Enables deferred evaluation of type annotations across runner utilities.

import argparse  # Parses CLI execution mode, horizon duration, tariff threshold, and output path flags.
import csv  # Serializes 15-minute benchmark trajectories to CSV logs.
import math  # Computes linear interpolation bounds and finiteness checks for empirical percentiles.
import os  # Creates parent log directories prior to writing benchmark CSV files.
from collections import Counter  # Aggregates SafetyGuardrails trigger frequencies across Custom RBC runs.
from typing import Any, Dict, List, Optional, Sequence  # Provides static type hints for trajectory and KPI helpers.

from controllers.guardrails import SafetyGuardrails  # Enforces shared 4-layer safety stack on Custom RBC proposals.
from controllers.pi_controller import PIController  # Executes shared inner-loop PI compressor modulation.
from controllers.rbc import CustomRBC  # Generates forecast-free reactive residential setpoints.
from harness.boptest_client import BOPTESTClient, parse_state  # Manages Docker BOPTEST sessions and telemetry parsing.

STEP_SECONDS = 900  # Standard 15-minute BOPTEST control timestep (900 s).
STEPS_PER_DAY = 86400 // STEP_SECONDS  # Exactly 96 control steps per simulated day.
DEFAULT_SCENARIO_DAYS = 14  # Full BOPTEST peak_heat_day benchmark duration (14 days = 1,344 steps).


# Computes linear-interpolated percentile matching numpy.percentile without external dependencies.
def percentile(values: Sequence[float], pct: float) -> float:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return float("nan")
    if len(clean) == 1:
        return clean[0]
    rank = (pct / 100.0) * (len(clean) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return clean[lo] + frac * (clean[hi] - clean[lo])


# Counts direction reversals in an actuator signal trajectory to quantify compressor chatter.
def count_reversals(series: Sequence[float], eps: float = 1e-4) -> int:
    reversals = 0
    prev_dir = 0
    for idx in range(1, len(series)):
        delta = series[idx] - series[idx - 1]
        if abs(delta) <= eps:
            continue  # Ignore numerical noise smaller than eps.
        curr_dir = 1 if delta > 0.0 else -1
        if prev_dir != 0 and curr_dir == -prev_dir:
            reversals += 1
        prev_dir = curr_dir
    return reversals


# Prints empirical min, median, p90, and max HVAC electrical loads (W) to calibrate Layer 3 ceilings.
def print_power_stats(hp_powers: Sequence[float], total_powers: Sequence[float]) -> None:
    print("\n--- Empirical Electrical Power Calibration Stats (W) ---")
    print(
        f"  heat_pump_power_w (reaPHeaPum_y) : "
        f"min={percentile(hp_powers, 0):.1f} | "
        f"median={percentile(hp_powers, 50):.1f} | "
        f"p90={percentile(hp_powers, 90):.1f} | "
        f"max={percentile(hp_powers, 100):.1f}"
    )
    print(
        f"  total_elec_power_w (HP+Fan+Pump) : "
        f"min={percentile(total_powers, 0):.1f} | "
        f"median={percentile(total_powers, 50):.1f} | "
        f"p90={percentile(total_powers, 90):.1f} | "
        f"max={percentile(total_powers, 100):.1f}"
    )


# Prints empirical tariff percentiles and fraction of steps at or above the static high-tariff cutoff.
def print_price_stats(prices: Sequence[float], threshold: float) -> None:
    clean = [p for p in prices if p is not None and math.isfinite(p)]
    if not clean:
        return
    pct_above = 100.0 * sum(1 for p in clean if p >= threshold) / len(clean)
    print("\n--- Empirical Electricity Price Stats (EUR/kWh) ---")
    print(
        f"  PriceElectricPowerHighlyDynamic  : "
        f"min={percentile(clean, 0):.4f} | "
        f"median={percentile(clean, 50):.4f} | "
        f"p75={percentile(clean, 75):.4f} | "
        f"p80={percentile(clean, 80):.4f} | "
        f"max={percentile(clean, 100):.4f}"
    )
    print(f"  Steps >= threshold ({threshold:.4f})    : {pct_above:.1f}% ({sum(1 for p in clean if p >= threshold)}/{len(clean)})")


# Prints official BOPTEST KPI values in a standardized console table.
def print_kpis(title: str, kpis: Dict[str, Any]) -> None:
    print(f"\n--- {title} (Official BOPTEST KPIs) ---")
    for key in ["tdis_tot", "ener_tot", "cost_tot", "pele_tot", "emis_tot", "idis_tot", "pgas_tot", "pdih_tot", "time_rat"]:
        if key in kpis:
            val = kpis[key]
            print(f"  {key:<10}: {val:.6f}" if isinstance(val, (int, float)) else f"  {key:<10}: {val}")


# Writes structured step trajectory dictionaries to a UTF-8 CSV file, creating parent directories if needed.
def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Converts CLI --steps or --days flags into a positive integer count of 15-minute control steps.
def resolve_steps(days: Optional[float], steps: Optional[int], default_days: float = DEFAULT_SCENARIO_DAYS) -> int:
    if steps is not None:
        return max(1, int(steps))
    target_days = default_days if days is None else float(days)
    return max(1, int(round(target_days * STEPS_PER_DAY)))


# Runs a 24-hour cold-start (start_time=0) zero-offset PI verification without altering logs/pi_baseline.csv.
def run_pi_24h(base_url: str, output_path: str) -> Dict[str, Any]:
    setpoint_c = 21.0
    total_steps = STEPS_PER_DAY  # 96 steps = 24 simulated hours.
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=STEP_SECONDS)

    rows: List[Dict[str, Any]] = []
    hp_powers: List[float] = []
    total_powers: List[float] = []
    u_series: List[float] = []

    print(f"[pi_24h] Starting 24h cold-start zero-offset PI verification (Kp={pi.kp}, Ki={pi.ki}, I_max={pi.i_max})...")
    with BOPTESTClient(base_url=base_url) as client:
        obs = client.initialize(start_time=0, warmup_period=0)
        client.set_step(STEP_SECONDS)
        state = parse_state(obs)
        initial_temp_c = state["zone_temp_c"]

        for step_idx in range(1, total_steps + 1):
            curr_temp_c = state["zone_temp_c"]
            u = pi.compute(setpoint_c, curr_temp_c)  # Compute bounded compressor drive u in [0, 1].
            u_series.append(u)

            next_obs = client.advance({"oveHeaPumY_activate": 1, "oveHeaPumY_u": u})
            if next_obs is None:
                break
            state = parse_state(next_obs)
            err_c = setpoint_c - state["zone_temp_c"]

            hp_powers.append(state["heat_pump_power_w"])
            total_powers.append(state["total_elec_power_w"])
            rows.append(
                {
                    "step": step_idx,
                    "hour": round(step_idx * 0.25, 2),
                    "sim_time_s": round(state["sim_time_s"], 1),
                    "zone_temp_c": round(state["zone_temp_c"], 4),
                    "outdoor_temp_c": round(state["outdoor_temp_c"], 3) if state["outdoor_temp_c"] is not None else "",
                    "setpoint_c": setpoint_c,
                    "error_c": round(err_c, 4),
                    "u_hp": round(u, 4),
                    "integral": round(pi.integral, 2),
                    "heat_pump_power_w": round(state["heat_pump_power_w"], 2),
                    "fan_power_w": round(state["fan_power_w"], 2),
                    "pump_power_w": round(state["pump_power_w"], 2),
                    "total_elec_power_w": round(state["total_elec_power_w"], 2),
                }
            )

            if step_idx % 16 == 0 or step_idx == total_steps:
                print(
                    f"  Hour {step_idx / 4:05.2f} | T_zon={state['zone_temp_c']:.3f} °C | "
                    f"err={err_c:+.4f} °C | u={u:.3f} | I={pi.integral:.1f} | "
                    f"P_hp={state['heat_pump_power_w']:.1f} W"
                )

        kpis = client.get_kpis()

    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_path, fieldnames, rows)

    # Compute steady-state tracking error over the final 4 hours (16 steps) to confirm zero offset.
    last_4h = rows[-16:] if len(rows) >= 16 else rows
    last_4h_mean_err = sum(r["error_c"] for r in last_4h) / len(last_4h)
    last_4h_mae = sum(abs(r["error_c"]) for r in last_4h) / len(last_4h)
    final_row = rows[-1]

    print(f"\n[pi_24h] Saved {len(rows)} steps to {output_path}")
    print("\n--- Zero-Offset PI Verification Summary (Chapter 5 Table 5.1) ---")
    print(f"  Initial zone temp    : {initial_temp_c:.3f} °C")
    print(f"  Final zone temp (24h): {final_row['zone_temp_c']:.4f} °C (target {setpoint_c:.1f} °C)")
    print(f"  Final tracking error : {final_row['error_c']:+.4f} °C")
    print(f"  Last-4h mean error   : {last_4h_mean_err:+.4f} °C (MAE: {last_4h_mae:.4f} °C)")
    print(f"  Final integral state : {final_row['integral']:.1f} (I_max={pi.i_max:.1f})")
    print(f"  Actuator reversals   : {count_reversals(u_series)}")
    print_power_stats(hp_powers, total_powers)
    print_kpis("24h Zero-Offset PI", kpis)
    return {"kpis": kpis, "rows": len(rows), "output_path": output_path}


# Runs the Built-In BOPTEST RBC baseline ({} empty override) on peak_heat_day + highly_dynamic.
def run_builtin_scenario(
    base_url: str,
    output_path: str,
    total_steps: int,
    price_threshold: float,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    hp_powers: List[float] = []
    total_powers: List[float] = []
    prices: List[float] = []

    print(
        f"[builtin] Starting Built-In BOPTEST RBC on peak_heat_day + highly_dynamic "
        f"({total_steps} steps = {total_steps / STEPS_PER_DAY:.2f} days)..."
    )
    with BOPTESTClient(base_url=base_url) as client:
        obs = client.set_scenario(time_period="peak_heat_day", electricity_price="highly_dynamic")
        client.set_step(STEP_SECONDS)

        for step_idx in range(1, total_steps + 1):
            fc = client.get_current_forecast_context(interval=STEP_SECONDS)
            pre_state = parse_state(obs, fc, price_point=client.price_point_name)
            if pre_state["price_eur_kwh"] is not None:
                prices.append(pre_state["price_eur_kwh"])

            # Empty override dict delegates full control to BOPTEST's built-in literature baseline RBC.
            next_obs = client.advance({})
            if next_obs is None:
                print(f"  [builtin] Scenario ended naturally at step {step_idx - 1}.")
                break
            obs = next_obs
            post_state = parse_state(obs, fc, price_point=client.price_point_name)

            hp_powers.append(post_state["heat_pump_power_w"])
            total_powers.append(post_state["total_elec_power_w"])
            rows.append(
                {
                    "step": step_idx,
                    "sim_time_s": round(post_state["sim_time_s"], 1),
                    "hour_of_day": round(post_state["hour_of_day"], 4),
                    "zone_temp_c": round(post_state["zone_temp_c"], 4),
                    "outdoor_temp_c": round(post_state["outdoor_temp_c"], 3) if post_state["outdoor_temp_c"] is not None else "",
                    "occupancy": pre_state["occupancy"],
                    "lower_setp_c": round(pre_state["lower_setp_c"], 2) if pre_state["lower_setp_c"] is not None else "",
                    "upper_setp_c": round(pre_state["upper_setp_c"], 2) if pre_state["upper_setp_c"] is not None else "",
                    "tset_hea_c": round(post_state["tset_hea_c"], 2) if post_state["tset_hea_c"] is not None else "",
                    "price_eur_kwh": round(pre_state["price_eur_kwh"], 5) if pre_state["price_eur_kwh"] is not None else "",
                    "heat_pump_power_w": round(post_state["heat_pump_power_w"], 2),
                    "fan_power_w": round(post_state["fan_power_w"], 2),
                    "pump_power_w": round(post_state["pump_power_w"], 2),
                    "total_elec_power_w": round(post_state["total_elec_power_w"], 2),
                }
            )

            if step_idx % STEPS_PER_DAY == 0 or step_idx == total_steps:
                print(
                    f"  Day {step_idx / STEPS_PER_DAY:05.2f} (step {step_idx:4d}) | "
                    f"T_zon={post_state['zone_temp_c']:.2f} °C | "
                    f"P_hp={post_state['heat_pump_power_w']:.1f} W | "
                    f"P_tot={post_state['total_elec_power_w']:.1f} W"
                )

        kpis = client.get_kpis()

    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_path, fieldnames, rows)
    print(f"\n[builtin] Saved {len(rows)} steps to {output_path}")
    print_power_stats(hp_powers, total_powers)
    print_price_stats(prices, threshold=price_threshold)
    print_kpis("Built-In BOPTEST RBC", kpis)
    return {"kpis": kpis, "rows": len(rows), "output_path": output_path}


# Runs Custom Transparent RBC routed through the shared 4-layer SafetyGuardrails and PIController stack.
def run_custom_rbc_scenario(
    base_url: str,
    output_path: str,
    total_steps: int,
    price_threshold: float,
    enable_price_setback: bool,
    peak_power_limit_w: float,
) -> Dict[str, Any]:
    rbc = CustomRBC(
        occupied_base_c=21.0,
        comfort_margin_c=0.5,
        unoccupied_setpoint_c=19.5,
        enable_price_setback=enable_price_setback,
        high_price_setback_c=1.0,
        high_price_threshold=price_threshold,
    )
    guardrails = SafetyGuardrails(
        peak_power_limit_w=peak_power_limit_w,
        fallback_rbc=rbc,
    )
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=STEP_SECONDS)

    rows: List[Dict[str, Any]] = []
    hp_powers: List[float] = []
    total_powers: List[float] = []
    prices: List[float] = []
    u_series: List[float] = []
    reason_counts: Counter = Counter()
    clamped_steps = 0
    fallback_steps = 0
    prev_safe_sp: Optional[float] = None

    print(
        f"[custom_rbc] Starting Custom RBC on peak_heat_day + highly_dynamic "
        f"({total_steps} steps = {total_steps / STEPS_PER_DAY:.2f} days, "
        f"price_threshold={price_threshold:.3f}, setback={enable_price_setback}, "
        f"peak_limit={peak_power_limit_w:.0f} W)..."
    )
    with BOPTESTClient(base_url=base_url) as client:
        obs = client.set_scenario(time_period="peak_heat_day", electricity_price="highly_dynamic")
        client.set_step(STEP_SECONDS)

        for step_idx in range(1, total_steps + 1):
            fc = client.get_current_forecast_context(interval=STEP_SECONDS)
            pre_state = parse_state(obs, fc, price_point=client.price_point_name)
            curr_price = pre_state["price_eur_kwh"]
            if curr_price is not None:
                prices.append(curr_price)

            # Stage 1: Compute forecast-free reactive setpoint from current occupancy and tariff.
            rbc_info = rbc.compute_with_details(
                sim_time_s=pre_state["sim_time_s"],
                current_price=curr_price,
                active_lower_setp_c=pre_state["lower_setp_c"],
                occupied=pre_state["occupied"],
            )
            raw_sp = rbc_info["setpoint_c"]

            # Stage 2: Filter setpoint through shared 4-layer SafetyGuardrails (Layer 3 monitors total HVAC power).
            gr = guardrails.validate(
                raw_sp,
                previous_setpoint=prev_safe_sp,
                current_temp_c=pre_state["zone_temp_c"],
                occupancy=pre_state["occupancy"],
                comfort_min_c=pre_state["lower_setp_c"],
                comfort_max_c=pre_state["upper_setp_c"],
                power_w=pre_state["total_elec_power_w"],
                is_high_tariff=rbc_info["is_high_tariff"],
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

            # Stage 3: Convert safe setpoint into heat pump modulation u via shared PIController and advance FMU.
            u = pi.compute(safe_sp, pre_state["zone_temp_c"])
            u_series.append(u)

            next_obs = client.advance({"oveHeaPumY_activate": 1, "oveHeaPumY_u": u})
            if next_obs is None:
                print(f"  [custom_rbc] Scenario ended naturally at step {step_idx - 1}.")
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
                    "is_high_tariff": int(rbc_info["is_high_tariff"]),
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
                }
            )

            if step_idx % STEPS_PER_DAY == 0 or step_idx == total_steps:
                print(
                    f"  Day {step_idx / STEPS_PER_DAY:05.2f} (step {step_idx:4d}) | "
                    f"T_zon={post_state['zone_temp_c']:.2f} °C | raw={raw_sp:.1f} -> safe={safe_sp:.1f} °C | "
                    f"u={u:.3f} | P_hp={post_state['heat_pump_power_w']:.1f} W"
                )

        kpis = client.get_kpis()

    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_path, fieldnames, rows)

    print(f"\n[custom_rbc] Saved {len(rows)} steps to {output_path}")
    print("\n--- Guardrail & Actuator Diagnostics ---")
    print(f"  Clamped steps        : {clamped_steps}/{len(rows)}")
    print(f"  Fallback steps       : {fallback_steps}/{len(rows)}")
    print(f"  Actuator reversals   : {count_reversals(u_series)}")
    if reason_counts:
        print("  Trigger breakdown    :")
        for reason, count in reason_counts.most_common():
            print(f"    - {reason}: {count}")
    else:
        print("  Trigger breakdown    : none")
    print_power_stats(hp_powers, total_powers)
    print_price_stats(prices, threshold=price_threshold)
    print_kpis("Custom Transparent RBC", kpis)
    return {"kpis": kpis, "rows": len(rows), "output_path": output_path}


# Parses CLI arguments and dispatches to pi_24h, builtin, or custom_rbc benchmark execution.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PI verification, Built-In BOPTEST RBC, or Custom RBC benchmarks."
    )
    parser.add_argument(
        "--mode",
        choices=["pi_24h", "builtin", "custom_rbc"],
        default="custom_rbc",
        help="Execution mode (pi_24h | builtin | custom_rbc)",
    )
    parser.add_argument(
        "--days",
        type=float,
        default=None,
        help=f"Scenario duration in days for builtin/custom_rbc (default: {DEFAULT_SCENARIO_DAYS} days = 1344 steps)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Explicit number of 900s steps for builtin/custom_rbc (overrides --days)",
    )
    parser.add_argument(
        "--price-threshold",
        type=float,
        default=0.2720,
        help="Static high-tariff threshold in EUR/kWh (default: 0.2720, 14-day p75)",
    )
    parser.add_argument(
        "--no-price-setback",
        action="store_true",
        help="Disable static high-tariff setback in Custom RBC",
    )
    parser.add_argument(
        "--peak-limit-w",
        type=float,
        default=3300.0,
        help="Layer 3 total electrical peak demand ceiling in Watts (default: 3300.0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional custom CSV output path",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Local BOPTEST server URL",
    )
    args = parser.parse_args()

    if args.mode == "pi_24h":
        out = args.output or "logs/pi_zero_offset_verify.csv"
        run_pi_24h(base_url=args.base_url, output_path=out)
    elif args.mode == "builtin":
        out = args.output or "logs/builtin_rbc_run.csv"
        steps = resolve_steps(days=args.days, steps=args.steps, default_days=DEFAULT_SCENARIO_DAYS)
        run_builtin_scenario(
            base_url=args.base_url,
            output_path=out,
            total_steps=steps,
            price_threshold=args.price_threshold,
        )
    elif args.mode == "custom_rbc":
        out = args.output or "logs/rbc_run.csv"
        steps = resolve_steps(days=args.days, steps=args.steps, default_days=DEFAULT_SCENARIO_DAYS)
        run_custom_rbc_scenario(
            base_url=args.base_url,
            output_path=out,
            total_steps=steps,
            price_threshold=args.price_threshold,
            enable_price_setback=not args.no_price_setback,
            peak_power_limit_w=args.peak_limit_w,
        )


if __name__ == "__main__":
    main()
