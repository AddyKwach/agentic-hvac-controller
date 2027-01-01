# Benchmark and human-in-the-loop runner for the Guardrailed Low-Autonomy Gemini HVAC agent on BOPTEST.

from __future__ import annotations  # Enables deferred evaluation of type annotations across runner routines.

import argparse  # Parses CLI options for scenario duration, supervisory interval, prompts, and outputs.
import json  # Serializes per-step supervisory reasoning traces to JSONL.
import math  # Verifies numeric HITL operator setpoint overrides are finite floats.
import os  # Creates parent log directories before writing JSONL trace files.
from typing import Any, Dict, List, Optional, Tuple  # Provides static type hints for runner state and outputs.

from controllers.llm_agent import (  # Imports default operator prompt, model constant, and supervisory Gemini agent.
    DEFAULT_OPERATOR_INSTRUCTION,  # Default plain-English comfort and cost-saving operator objective.
    LowAutonomyLLMAgent,  # Strictly JSON-output supervisory setpoint advisor with 1-retry and fallback.
    MODEL_NAME,  # Default Gemini model identifier used for supervisory calls and optional auditing.
)
from harness.boptest_client import BOPTESTClient  # Manages local Docker BOPTEST lifecycle and scenario stepping.
from harness.judge import print_judge_summary, run_judge  # Runs Dual-Tier Judge evaluation automatically after each episode.
from harness.run_rbc import (  # Reuses shared timing constants, CSV persistence, and diagnostic printers.
    STEP_SECONDS,  # Standard 900-second (15-minute) inner control interval.
    STEPS_PER_DAY,  # 96 control steps per 24-hour simulated day.
    print_kpis,  # Prints formatted official BOPTEST KPIs at run completion.
    print_power_stats,  # Prints empirical electrical power percentiles for peak-ceiling verification.
    print_price_stats,  # Prints empirical dynamic tariff summary statistics.
    resolve_steps,  # Converts --days and --steps CLI flags into total simulation steps.
    write_csv,  # Persists 15-minute closed-loop trajectory rows to CSV.
)
from harness.tools import (  # Imports guarded HVAC toolbox and default tariff and peak-power thresholds.
    DEFAULT_HIGH_PRICE_THRESHOLD,  # Static high-tariff threshold (0.2720 EUR/kWh).
    DEFAULT_PEAK_POWER_LIMIT_W,  # Layer 3 total electrical peak demand ceiling (3300.0 W).
    HVACToolbox,  # Enforces the strict three-tool boundary around BOPTEST, guardrails, and PI.
)


# Prints a concise state, forecast, and Gemini proposal summary panel for interactive HITL review.
def _format_hitl_panel(
    step_idx: int,
    state: Dict[str, Any],
    forecast: Dict[str, Any],
    decision: Dict[str, Any],
) -> None:
    fc_sum = forecast.get("summary") or {}
    print("\n" + "=" * 72)
    print(
        f"[HITL Review] Step {step_idx} | Hour {state['hour_of_day']:05.2f} | "
        f"T_zon={state['zone_temp_c']:.2f} °C | T_out={state['outdoor_temp_c']:.2f} °C"
    )
    print(
        f"  Occupancy={state['occupancy']} (occupied={state['occupied']}) | "
        f"Bounds=[{state['lower_setp_c']}, {state['upper_setp_c']}] °C | "
        f"Power={state['total_elec_power_w']:.1f} W"
    )
    print(
        f"  Tariff={state['price_eur_kwh']:.4f} EUR/kWh (high={state['is_high_tariff']}) | "
        f"6h Forecast: price=[{fc_sum.get('price_min_eur_kwh')}, {fc_sum.get('price_max_eur_kwh')}], "
        f"high_steps={fc_sum.get('high_tariff_steps')}, "
        f"next_high={fc_sum.get('next_high_tariff_in_hours')}h, "
        f"next_occ_chg={fc_sum.get('next_occupancy_change_in_hours')}h->{fc_sum.get('next_occupancy_state')}"
    )
    print(f"  Active instruction : {decision['operator_instruction']}")
    print(
        f"  Gemini proposal    : setpoint={decision['effective_setpoint_c']} °C "
        f"(fallback={decision['fallback_used']}, failure={decision['failure_reason']}, "
        f"tokens={decision['total_tokens']}, latency={decision['latency_ms']:.0f} ms)"
    )
    print(f"  Gemini reasoning   : {decision['reasoning']}")
    print("=" * 72)


# Runs interactive HITL approval loop supporting approval, numeric override, live prompt re-query, or clean quit.
def _prompt_hitl_operator(
    step_idx: int,
    state: Dict[str, Any],
    forecast: Dict[str, Any],
    agent: LowAutonomyLLMAgent,
    decision: Dict[str, Any],
) -> Tuple[Dict[str, Any], Any, str, bool]:
    current_decision = decision
    while True:
        _format_hitl_panel(step_idx, state, forecast, current_decision)
        try:
            user_in = input(
                "Action [Enter=approve | <float>=override °C | <text>=new prompt & re-query | q=quit]: "
            ).strip()
        except EOFError:
            user_in = ""

        if user_in == "":
            raw_sp = None if current_decision["fallback_used"] else current_decision["proposed_setpoint_c"]
            return current_decision, raw_sp, "approved", False

        if user_in.lower() in ("q", "quit", "exit"):
            raw_sp = None if current_decision["fallback_used"] else current_decision["proposed_setpoint_c"]
            return current_decision, raw_sp, "quit_requested", True

        # Attempt to parse operator input as an explicit finite numeric setpoint override first.
        try:
            override_sp = float(user_in)
            if math.isfinite(override_sp):
                return current_decision, round(override_sp, 2), f"override_setpoint:{override_sp:.2f}", False
        except ValueError:
            pass

        # Treat non-numeric input as a new plain-English operator instruction and re-query Gemini immediately.
        new_instruction = user_in[7:].strip() if user_in.lower().startswith("prompt:") else user_in
        if new_instruction:
            agent.set_operator_instruction(new_instruction)
            print(f"[HITL] Updated operator instruction -> re-querying {agent.model_name}...")
            current_decision = agent.propose_setpoint(state, forecast, operator_instruction=new_instruction)


# Persists a list of supervisory reasoning trace dictionaries as newline-delimited JSON.
def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


# Executes the Guardrailed Low-Autonomy Gemini Agent on BOPTEST peak_heat_day + highly_dynamic and invokes Dual-Tier Judge.
def run_llm_scenario(
    *,
    base_url: str = "http://127.0.0.1:8000",
    total_steps: int = STEPS_PER_DAY,
    supervisory_interval_steps: int = 4,
    operator_instruction: str = DEFAULT_OPERATOR_INSTRUCTION,
    interactive: bool = False,
    horizon_hours: float = 6.0,
    price_threshold: float = DEFAULT_HIGH_PRICE_THRESHOLD,
    peak_power_limit_w: float = DEFAULT_PEAK_POWER_LIMIT_W,
    timeout_s: float = 20.0,
    model_name: str = MODEL_NAME,
    csv_output: str = "logs/llm_run.csv",
    trace_output: str = "logs/llm_trace.jsonl",
    report_output: str = "logs/judge_report.json",
    enable_llm_audit: bool = False,
    audit_sample: int = 24,
) -> Dict[str, Any]:
    interval = max(1, int(supervisory_interval_steps))
    agent = LowAutonomyLLMAgent(
        model_name=model_name,
        operator_instruction=operator_instruction,
        timeout_s=timeout_s,
        max_reflection_retries=1,
        high_price_threshold=price_threshold,
        peak_power_limit_w=peak_power_limit_w,
    )

    csv_rows: List[Dict[str, Any]] = []
    trace_records: List[Dict[str, Any]] = []
    hp_powers: List[float] = []
    total_powers: List[float] = []
    prices: List[float] = []

    held_supervisory_sp: Optional[float] = None
    stop_early = False

    print(
        f"[llm_agent] Starting Low-Autonomy Gemini Agent ({model_name}) on "
        f"peak_heat_day + highly_dynamic ({total_steps} steps = {total_steps / STEPS_PER_DAY:.2f} days, "
        f"supervisory_interval={interval} steps = {interval * 15} min, interactive={interactive})..."
    )

    with BOPTESTClient(base_url=base_url) as client:
        init_obs = client.set_scenario(time_period="peak_heat_day", electricity_price="highly_dynamic")
        client.set_step(STEP_SECONDS)

        toolbox = HVACToolbox(
            client=client,
            initial_obs=init_obs,
            step_seconds=STEP_SECONDS,
            price_threshold=price_threshold,
            peak_power_limit_w=peak_power_limit_w,
        )

        for step_idx in range(1, total_steps + 1):
            is_supervisory_step = ((step_idx - 1) % interval == 0)
            operator_action = "auto"
            decision: Optional[Dict[str, Any]] = None
            state_snapshot: Optional[Dict[str, Any]] = None
            forecast_data: Optional[Dict[str, Any]] = None

            if is_supervisory_step:
                # Query read-only zone telemetry and deterministic forecast through the strict toolbox.
                state_snapshot = toolbox.get_zone_state()
                forecast_data = toolbox.get_forecast_and_price(horizon_hours=horizon_hours)

                # Request a strict JSON supervisory setpoint proposal from Gemini.
                decision = agent.propose_setpoint(state_snapshot, forecast_data)

                if interactive:
                    decision, raw_sp_for_step, operator_action, stop_early = _prompt_hitl_operator(
                        step_idx=step_idx,
                        state=state_snapshot,
                        forecast=forecast_data,
                        agent=agent,
                        decision=decision,
                    )
                    if stop_early:
                        print(f"  [HITL] Operator stopped run cleanly before step {step_idx}.")
                        break
                else:
                    # Pass None on LLM failure so Guardrails Layer 4 applies CustomRBC and records the fallback tag.
                    raw_sp_for_step = None if decision["fallback_used"] else decision["proposed_setpoint_c"]
            else:
                # Hold the last supervisory setpoint on intermediate 15-min steps while still running Guardrails -> PI.
                raw_sp_for_step = held_supervisory_sp

            # Forward exact failure_reason so Layer 4 distinguishes api_error, api_timeout, and schema fallbacks.
            step_fallback_reason = (
                decision["failure_reason"]
                if (is_supervisory_step and decision is not None and decision["fallback_used"])
                else None
            )
            step_res = toolbox.apply_setpoint(raw_sp_for_step, fallback_reason=step_fallback_reason)
            if step_res["done"]:
                print(f"  [llm_agent] Scenario ended naturally at step {step_idx - 1}.")
                break

            pre_state = step_res["pre_state"]
            post_state = step_res["post_state"]
            gr = step_res["guardrail"]
            u_hp = step_res["u_hp"]
            integral = step_res["integral"]

            # Hold the approved raw target (or Layer 4 safe_setpoint on fallback) so intermediate steps do not multi-count one failure.
            if is_supervisory_step:
                held_supervisory_sp = raw_sp_for_step if raw_sp_for_step is not None else gr["safe_setpoint"]

            curr_price = pre_state["price_eur_kwh"]
            if curr_price is not None:
                prices.append(curr_price)
            hp_powers.append(post_state["heat_pump_power_w"])
            total_powers.append(post_state["total_elec_power_w"])

            if is_supervisory_step and decision is not None:
                trace_entry = {
                    "step": step_idx,
                    "sim_time_s": pre_state["sim_time_s"],
                    "hour_of_day": pre_state["hour_of_day"],
                    "model": decision["model"],
                    "operator_instruction": decision["operator_instruction"],
                    "operator_action": operator_action,
                    "state_snapshot": state_snapshot,
                    "forecast_summary": forecast_data["summary"] if forecast_data else {},
                    "proposed_setpoint_c": decision["proposed_setpoint_c"],
                    "effective_setpoint_c": decision["effective_setpoint_c"],
                    "applied_raw_setpoint_c": raw_sp_for_step,
                    "safe_setpoint_c": gr["safe_setpoint"],
                    "was_clamped": gr["was_clamped"],
                    "guardrail_reasons": gr["reasons"],
                    "reasoning": decision["reasoning"],
                    "schema_valid": decision["schema_valid"],
                    "first_try_valid": decision["first_try_valid"],
                    "api_retries": decision.get("api_retries", 0),
                    "reflection_retries": decision["reflection_retries"],
                    "fallback_used": decision["fallback_used"],
                    "failure_reason": decision["failure_reason"],
                    "error_detail": decision["error_detail"],
                    "prompt_tokens": decision["prompt_tokens"],
                    "completion_tokens": decision["completion_tokens"],
                    "total_tokens": decision["total_tokens"],
                    "latency_ms": decision["latency_ms"],
                }
                trace_records.append(trace_entry)

                print(
                    f"  Step {step_idx:4d} (Hr {pre_state['hour_of_day']:05.2f}) [LLM] | "
                    f"T_zon={post_state['zone_temp_c']:.2f} °C | "
                    f"raw={raw_sp_for_step if raw_sp_for_step is not None else 'FALLBACK'} -> "
                    f"safe={gr['safe_setpoint']:.2f} °C | u={u_hp:.3f} | "
                    f"P_tot={post_state['total_elec_power_w']:.0f} W | "
                    f"tok={decision['total_tokens']} | {decision['latency_ms']:.0f} ms"
                )

            csv_rows.append(
                {
                    "step": step_idx,
                    "sim_time_s": round(post_state["sim_time_s"], 1),
                    "hour_of_day": round(pre_state["hour_of_day"], 4),
                    "is_supervisory_step": str(is_supervisory_step),
                    "zone_temp_c": round(post_state["zone_temp_c"], 4),
                    "outdoor_temp_c": round(post_state["outdoor_temp_c"], 3) if post_state["outdoor_temp_c"] is not None else "",
                    "occupancy": pre_state["occupancy"],
                    "lower_setp_c": round(pre_state["lower_setp_c"], 2) if pre_state["lower_setp_c"] is not None else "",
                    "upper_setp_c": round(pre_state["upper_setp_c"], 2) if pre_state["upper_setp_c"] is not None else "",
                    "price_eur_kwh": round(curr_price, 5) if curr_price is not None else "",
                    "is_high_tariff": int(pre_state["is_high_tariff"]),
                    "raw_setpoint_c": raw_sp_for_step if raw_sp_for_step is not None else "",
                    "safe_setpoint_c": gr["safe_setpoint"],
                    "was_clamped": int(gr["was_clamped"]),
                    "used_fallback": int(gr["used_fallback"]),
                    "guardrail_reasons": ";".join(gr["reasons"]),
                    "u_hp": u_hp,
                    "integral": integral,
                    "heat_pump_power_w": round(post_state["heat_pump_power_w"], 2),
                    "fan_power_w": round(post_state["fan_power_w"], 2),
                    "pump_power_w": round(post_state["pump_power_w"], 2),
                    "total_elec_power_w": round(post_state["total_elec_power_w"], 2),
                    "operator_action": operator_action if is_supervisory_step else "hold",
                    "llm_fallback": int(decision["fallback_used"]) if decision is not None else 0,
                    "llm_failure_reason": (decision["failure_reason"] or "") if decision is not None else "",
                    "llm_latency_ms": decision["latency_ms"] if decision is not None else "",
                    "llm_total_tokens": decision["total_tokens"] if decision is not None else 0,
                }
            )

        kpis = client.get_kpis()

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    write_csv(csv_output, fieldnames, csv_rows)
    write_jsonl(trace_output, trace_records)

    print(f"\n[llm_agent] Saved {len(csv_rows)} steps to {csv_output}")
    print(f"[llm_agent] Saved {len(trace_records)} supervisory traces to {trace_output}")
    print_power_stats(hp_powers, total_powers)
    print_price_stats(prices, threshold=price_threshold)
    print_kpis("Guardrailed Low-Autonomy LLM Agent", kpis)

    # Automatically run the Dual-Tier Judge and persist the evaluation report to JSON.
    judge_report = run_judge(
        csv_path=csv_output,
        trace_path=trace_output,
        kpis=kpis,
        output_path=report_output,
        price_threshold=price_threshold,
        peak_power_limit_w=peak_power_limit_w,
        enable_llm_audit=enable_llm_audit,
        audit_sample=audit_sample,
        llm_audit_model=model_name,
    )
    print_judge_summary(judge_report)
    print(f"\n[llm_agent] Saved Dual-Tier Judge report to {report_output}")

    return {
        "kpis": kpis,
        "rows": len(csv_rows),
        "traces": len(trace_records),
        "judge_report": judge_report,
    }


# Parses CLI arguments and launches the Guardrailed Low-Autonomy Gemini HVAC benchmark runner.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Guardrailed Low-Autonomy Gemini HVAC Supervisory Agent."
    )
    parser.add_argument(
        "--days",
        type=float,
        default=1.0,
        help="Scenario duration in days (default: 1.0 for safe testing, up to 14.0)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Explicit number of 900s steps (overrides --days, e.g. --steps 16 for 4h smoke test)",
    )
    parser.add_argument(
        "--supervisory-interval-steps",
        type=int,
        default=4,
        help="Steps between LLM supervisory calls (default: 4 = hourly; PI + guardrails still run every 15 min)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_OPERATOR_INSTRUCTION,
        help="Plain-English operator instruction for Gemini",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable human-in-the-loop (HITL) review/override/prompt editing at each supervisory step",
    )
    parser.add_argument(
        "--horizon-hours",
        type=float,
        default=6.0,
        help="Forecast lookahead horizon in hours (default: 6.0)",
    )
    parser.add_argument(
        "--price-threshold",
        type=float,
        default=DEFAULT_HIGH_PRICE_THRESHOLD,
        help="High-tariff threshold in EUR/kWh (default: 0.2720)",
    )
    parser.add_argument(
        "--peak-limit-w",
        type=float,
        default=DEFAULT_PEAK_POWER_LIMIT_W,
        help="Layer 3 total electrical peak demand ceiling in Watts (default: 3300.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-call Gemini API request timeout in seconds (default: 20.0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Gemini model identifier (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--csv-output",
        type=str,
        default="logs/llm_run.csv",
        help="CSV trajectory output path (default: logs/llm_run.csv)",
    )
    parser.add_argument(
        "--trace-output",
        type=str,
        default="logs/llm_trace.jsonl",
        help="JSONL trace output path (default: logs/llm_trace.jsonl)",
    )
    parser.add_argument(
        "--report-output",
        type=str,
        default="logs/judge_report.json",
        help="Dual-Tier Judge JSON output path (default: logs/judge_report.json)",
    )
    parser.add_argument(
        "--llm-audit",
        action="store_true",
        help="Also run optional LLM-as-a-Judge Tier 2 sample audit at the end of the run",
    )
    parser.add_argument(
        "--audit-sample",
        type=int,
        default=24,
        help="Max sampled trace records when --llm-audit is enabled (default: 24)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Local BOPTEST server URL",
    )
    args = parser.parse_args()

    total_steps = resolve_steps(days=args.days, steps=args.steps, default_days=1.0)
    run_llm_scenario(
        base_url=args.base_url,
        total_steps=total_steps,
        supervisory_interval_steps=args.supervisory_interval_steps,
        operator_instruction=args.prompt,
        interactive=args.interactive,
        horizon_hours=args.horizon_hours,
        price_threshold=args.price_threshold,
        peak_power_limit_w=args.peak_limit_w,
        timeout_s=args.timeout,
        model_name=args.model,
        csv_output=args.csv_output,
        trace_output=args.trace_output,
        report_output=args.report_output,
        enable_llm_audit=args.llm_audit,
        audit_sample=args.audit_sample,
    )


if __name__ == "__main__":
    main()
