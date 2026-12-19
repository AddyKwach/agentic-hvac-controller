"""KELVIN Interactive Terminal UI for Low-Autonomy Supervisory HVAC Control.

Provides a live Rich terminal dashboard over the shared BOPTESTClient,
HVACToolbox (3 guarded tools), SafetyGuardrails, PIController, LowAutonomyLLMAgent,
and Dual-Tier Judge stack.

Run live session from project root:
  .\\venv\\Scripts\\python.exe -m harness.tui --days 1 --model gemini-3.5-flash-lite

Run offline rendering and command self-test (no BOPTEST or Gemini API calls):
  .\\venv\\Scripts\\python.exe -m harness.tui --dry-run
"""

from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from controllers.guardrails import SafetyGuardrails
from controllers.llm_agent import (
    DEFAULT_OPERATOR_INSTRUCTION,
    LowAutonomyLLMAgent,
    MODEL_NAME,
)
from controllers.rbc import CustomRBC
from harness.boptest_client import BOPTESTClient
from harness.judge import CORE_KPI_KEYS, evaluate_tier1, run_judge
from harness.run_llm import write_jsonl
from harness.run_rbc import (
    STEP_SECONDS,
    STEPS_PER_DAY,
    count_reversals,
    resolve_steps,
    write_csv,
)
from harness.tools import (
    DEFAULT_HIGH_PRICE_THRESHOLD,
    DEFAULT_PEAK_POWER_LIMIT_W,
    HVACToolbox,
)

KELVIN_ASCII = (
    " _  _______ _ __     _____ _   _\n"
    "| |/ / ____| |\\ \\   / /_ _| \\ | |\n"
    "| ' /|  _| | | \\ \\ / / | ||  \\| |\n"
    "| . \\| |___| |__\\ V /  | || |\\  |\n"
    "|_|\\_\\_____|_____\\_/  |___|_| \\_|"
)


@dataclass(frozen=True)
class OperatorCommand:
    """Structured result from parsing an operator command string."""

    kind: str
    value: Any = None
    error: Optional[str] = None


def parse_operator_command(raw_input: str) -> OperatorCommand:
    """Parse one operator command line into a validated OperatorCommand."""
    text = raw_input.strip()
    if text == "":
        return OperatorCommand(kind="approve")

    lower = text.lower()
    if lower in ("/quit", "/q", "quit", "exit"):
        return OperatorCommand(kind="quit")

    if lower == "/kpi":
        return OperatorCommand(kind="kpi")

    if lower == "/retry":
        return OperatorCommand(kind="retry")

    if lower == "/prompt" or lower.startswith("/prompt "):
        new_prompt = text[len("/prompt"):].strip()
        if not new_prompt:
            return OperatorCommand(
                kind="invalid",
                error="Usage: /prompt <new plain-English operator instruction>",
            )
        return OperatorCommand(kind="prompt", value=new_prompt)

    if lower == "/auto" or lower.startswith("/auto "):
        arg = text[len("/auto"):].strip()
        try:
            hours = int(arg)
        except ValueError:
            hours = 0
        if hours < 1:
            return OperatorCommand(
                kind="invalid",
                error="Usage: /auto <N> where N is a positive integer number of simulated hours.",
            )
        return OperatorCommand(kind="auto", value=hours)

    if text.startswith("/"):
        return OperatorCommand(
            kind="invalid",
            error="Unknown slash command. Use /prompt <text>, /retry, /auto <N>, /kpi, or /quit.",
        )

    # Attempt to parse a finite numeric setpoint override
    try:
        sp = float(text)
    except ValueError:
        # Treat multi-word plain-English text directly as a new operator prompt
        if len(text.split()) >= 2:
            return OperatorCommand(kind="prompt", value=text)
        return OperatorCommand(
            kind="invalid",
            error="Unrecognized command. Use Enter, <setpoint>, a plain-English prompt, /retry, /auto <N>, /kpi, or /quit.",
        )

    if not math.isfinite(sp):
        return OperatorCommand(kind="invalid", error="Setpoint override must be a finite number.")
    return OperatorCommand(kind="override", value=round(sp, 2))


def preview_guardrails(
    guardrails: SafetyGuardrails,
    raw_setpoint: Any,
    state: Dict[str, Any],
    *,
    fallback_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a non-mutating 4-layer guardrail preview using a deep clone."""
    # Deep copy protects anti-chatter dwell state and any nested attributes
    cloned = copy.deepcopy(guardrails)
    result = cloned.validate(
        raw_setpoint,
        previous_setpoint=state.get("previous_setpoint_c"),
        current_temp_c=state.get("zone_temp_c"),
        occupancy=state.get("occupancy"),
        comfort_min_c=state.get("lower_setp_c"),
        comfort_max_c=state.get("upper_setp_c"),
        power_w=state.get("total_elec_power_w"),
        is_high_tariff=bool(state.get("is_high_tariff", False)),
        current_price=state.get("price_eur_kwh"),
        sim_time_s=state.get("sim_time_s"),
        fallback_reason=fallback_reason,
    )

    if result["used_fallback"]:
        status = "RBC FALLBACK"
    elif result["was_clamped"]:
        status = "CLAMPED"
    else:
        status = "PASS"

    return {
        "status": status,
        "raw_setpoint": raw_setpoint,
        "safe_setpoint": result["safe_setpoint"],
        "was_clamped": result["was_clamped"],
        "used_fallback": result["used_fallback"],
        "reasons": list(result["reasons"]),
    }


def _resolve_approval_raw_setpoint(decision: Dict[str, Any]) -> Any:
    """Return None when fallback_used is True so Layer 4 records the fallback."""
    if decision.get("fallback_used"):
        return None
    return decision.get("proposed_setpoint_c")


def _format_power_bar(power_w: float, limit_w: float, width: int = 24) -> Text:
    """Build a color-coded ASCII electrical load bar against the Layer 3 ceiling."""
    ratio = max(0.0, power_w / limit_w) if limit_w > 0.0 else 0.0
    filled = min(width, int(round(min(ratio, 1.0) * width)))
    empty = max(0, width - filled)
    pct = ratio * 100.0

    if ratio >= 1.0:
        color = "bold red"
    elif ratio >= 0.8:
        color = "bold yellow"
    else:
        color = "bold green"

    bar = Text("[")
    bar.append("#" * filled, style=color)
    bar.append("-" * empty, style="dim")
    bar.append(f"] {power_w:.0f} / {limit_w:.0f} W ({pct:.0f}%)", style=color)
    return bar


def build_header_panel(
    *,
    model_name: str,
    step_idx: int,
    total_steps: int,
    hour_of_day: float,
    operator_instruction: str,
    scenario_label: str = "peak_heat_day | highly_dynamic",
    auto_hours_remaining: int = 0,
) -> Panel:
    """Render the branded KELVIN header banner with scenario and active prompt."""
    sim_day = ((max(1, step_idx) - 1) // STEPS_PER_DAY) + 1
    hh = int(hour_of_day) % 24
    mm = int(round((hour_of_day - math.floor(hour_of_day)) * 60.0)) % 60

    banner = Text(KELVIN_ASCII, style="bold cyan")
    subtitle = Text("\nKELVIN -- Low-Autonomy Supervisory HVAC Agent", style="bold white")

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold cyan", no_wrap=True)
    meta.add_column(style="white")
    meta.add_row("Model:", model_name)
    meta.add_row("Scenario:", scenario_label)
    meta.add_row("Sim Clock:", f"Day {sim_day:02d} | {hh:02d}:{mm:02d} | Step {step_idx}/{total_steps}")
    if auto_hours_remaining > 0:
        meta.add_row("Mode:", f"[bold magenta]AUTO-RUN ({auto_hours_remaining}h remaining, Ctrl-C to pause)[/]")
    else:
        meta.add_row("Mode:", "[bold green]INTERACTIVE HITL (Approval Required)[/]")
    meta.add_row("Operator Prompt:", operator_instruction)

    body = Group(banner, subtitle, Text(""), meta)
    return Panel(body, border_style="cyan", box=box.ROUNDED, padding=(0, 2))


def build_telemetry_panel(state: Dict[str, Any], peak_limit_w: float) -> Panel:
    """Render live zone temperature, comfort band, occupancy, tariff, and load bar."""
    t_zon = state.get("zone_temp_c")
    t_out = state.get("outdoor_temp_c")
    lo = state.get("lower_setp_c")
    hi = state.get("upper_setp_c")
    occ = state.get("occupancy")
    occupied = bool(state.get("occupied"))
    price = state.get("price_eur_kwh")
    high_tariff = bool(state.get("is_high_tariff"))
    threshold = state.get("high_tariff_threshold_eur_kwh", DEFAULT_HIGH_PRICE_THRESHOLD)
    p_tot = float(state.get("total_elec_power_w") or 0.0)
    p_hp = float(state.get("heat_pump_power_w") or 0.0)
    p_fan = float(state.get("fan_power_w") or 0.0)
    p_pump = float(state.get("pump_power_w") or 0.0)
    prev_sp = state.get("previous_setpoint_c")

    # Classify current zone temperature against the active comfort band
    if t_zon is not None and lo is not None and hi is not None:
        if t_zon < lo:
            band_badge = "[bold yellow]BELOW BAND[/]"
        elif t_zon > hi:
            band_badge = "[bold red]ABOVE BAND[/]"
        else:
            band_badge = "[bold green]IN BAND[/]"
        temp_str = f"[bold white]{t_zon:.2f} C[/]  (Band: [{lo:.1f}, {hi:.1f}] C)  {band_badge}"
    else:
        temp_str = f"{t_zon} C"

    occ_badge = (
        f"[bold green]OCCUPIED[/] ({occ:.0f} persons)"
        if occupied and occ is not None
        else "[dim]UNOCCUPIED (0 persons)[/]"
    )

    if price is not None:
        tariff_badge = (
            f"[bold red]HIGH TARIFF[/] ({price:.4f} >= {threshold:.3f} EUR/kWh)"
            if high_tariff
            else f"[bold green]OFF-PEAK[/] ({price:.4f} < {threshold:.3f} EUR/kWh)"
        )
    else:
        tariff_badge = "[dim]N/A[/]"

    tbl = Table.grid(padding=(0, 2))
    tbl.add_column(style="bold cyan", no_wrap=True)
    tbl.add_column()
    tbl.add_row("Zone Temp:", temp_str)
    tbl.add_row("Outdoor Temp:", f"{t_out:.2f} C" if t_out is not None else "N/A")
    tbl.add_row("Last Safe SP:", f"{prev_sp:.2f} C" if prev_sp is not None else "None (initial step)")
    tbl.add_row("Occupancy:", occ_badge)
    tbl.add_row("Tariff Status:", tariff_badge)
    tbl.add_row("Elec Load:", _format_power_bar(p_tot, peak_limit_w))
    tbl.add_row("Breakdown:", f"[dim]HP {p_hp:.0f} W | Fan {p_fan:.0f} W | Pump {p_pump:.0f} W[/]")

    return Panel(tbl, title="[bold]Live Telemetry[/]", border_style="blue", box=box.ROUNDED)


def build_forecast_table(forecast: Dict[str, Any]) -> Panel:
    """Render the 6-hour forecast horizon table with color-coded tariffs."""
    summary = forecast.get("summary") or {}
    points = forecast.get("hourly_points") or []

    table = Table(box=box.SIMPLE_HEAVY, expand=True, pad_edge=False)
    table.add_column("Offset", style="bold cyan", justify="right")
    table.add_column("T_out (C)", justify="right")
    table.add_column("Comfort (C)", justify="center")
    table.add_column("Occ", justify="center")
    table.add_column("Price (EUR/kWh)", justify="right")

    for pt in points:
        off = pt.get("offset_hours", 0.0)
        t_out = pt.get("outdoor_temp_c")
        lo = pt.get("lower_setp_c")
        hi = pt.get("upper_setp_c")
        occ_flag = pt.get("occupied")
        price = pt.get("price_eur_kwh")
        is_high = pt.get("is_high_tariff")

        band = f"{lo:.1f}-{hi:.1f}" if lo is not None and hi is not None else "-"
        occ_str = "[green]YES[/]" if occ_flag else "[dim]NO[/]"
        if price is None:
            price_str = "-"
        elif is_high:
            price_str = f"[bold red]{price:.4f} HIGH[/]"
        else:
            price_str = f"[green]{price:.4f}[/]"

        table.add_row(
            f"+{off:.0f}h",
            f"{t_out:.1f}" if t_out is not None else "-",
            band,
            occ_str,
            price_str,
        )

    next_hi = summary.get("next_high_tariff_in_hours")
    next_occ_h = summary.get("next_occupancy_change_in_hours")
    next_occ_st = summary.get("next_occupancy_state")
    occ_txt = (
        f"+{next_occ_h:.2f}h -> {'OCC' if next_occ_st else 'UNOCC'}"
        if next_occ_h is not None
        else "steady"
    )
    hi_txt = f"+{next_hi:.2f}h" if next_hi is not None else "none in horizon"
    footer = Text(
        f"Next high tariff: {hi_txt}  |  Next occupancy change: {occ_txt}",
        style="dim",
    )

    return Panel(
        Group(table, footer),
        title=f"[bold]{forecast.get('horizon_hours', 6):.0f}-Hour Forecast Horizon[/]",
        border_style="blue",
        box=box.ROUNDED,
    )


def build_proposal_panel(decision: Dict[str, Any], preview: Dict[str, Any]) -> Panel:
    """Render KELVIN's proposal, reasoning, latency/tokens, and guardrail preview."""
    status = preview["status"]
    if status == "PASS":
        badge = f"[bold green]PASS[/] -> {preview['safe_setpoint']:.2f} C"
        border = "green"
    elif status == "CLAMPED":
        reasons_txt = ", ".join(preview["reasons"])
        badge = f"[bold yellow]CLAMPED[/] -> {preview['safe_setpoint']:.2f} C ({reasons_txt})"
        border = "yellow"
    else:
        reasons_txt = ", ".join(preview["reasons"])
        fail_txt = decision.get("failure_reason") or "schema_fallback"
        badge = f"[bold red]RBC FALLBACK[/] -> {preview['safe_setpoint']:.2f} C ({fail_txt}; {reasons_txt})"
        border = "red"

    proposed = decision.get("proposed_setpoint_c")
    prop_str = f"[bold white]{proposed:.2f} C[/]" if proposed is not None else "[bold red]NONE (Fallback)[/]"

    tbl = Table.grid(padding=(0, 2))
    tbl.add_column(style="bold cyan", no_wrap=True)
    tbl.add_column()
    tbl.add_row("Proposed SP:", prop_str)
    tbl.add_row("Guardrail Preview:", badge)
    tbl.add_row("Reasoning:", str(decision.get("reasoning") or ""))
    tbl.add_row(
        "Telemetry:",
        (
            f"tokens={decision.get('total_tokens', 0)} "
            f"(in={decision.get('prompt_tokens', 0)}, out={decision.get('completion_tokens', 0)})  |  "
            f"latency={float(decision.get('latency_ms', 0.0)):.0f} ms  |  "
            f"api_retries={decision.get('api_retries', 0)}  |  "
            f"schema_retries={decision.get('reflection_retries', 0)}"
        ),
    )

    return Panel(
        tbl,
        title="[bold]KELVIN Proposal & 4-Layer Guardrail Preview[/]",
        border_style=border,
        box=box.ROUNDED,
    )


def build_command_bar() -> Panel:
    """Render the operator command reference strip."""
    cmds = (
        "[bold green]Enter[/] Approve 1h  |  "
        "[bold yellow]<float>[/] Override SP  |  "
        "[bold cyan]<text> or /prompt <text>[/] Re-prompt  |  "
        "[bold white]/retry[/] Re-query  |  "
        "[bold magenta]/auto <N>[/] Auto Nh  |  "
        "[bold blue]/kpi[/] KPIs  |  "
        "[bold red]/quit[/] Stop & Judge"
    )
    return Panel(cmds, title="[bold]Operator Command Bar[/]", border_style="white", box=box.ROUNDED)


def build_midrun_kpi_panel(
    kpis: Dict[str, Any],
    csv_rows: Sequence[Dict[str, Any]],
    trace_records: Sequence[Dict[str, Any]],
) -> Panel:
    """Render live mid-run BOPTEST KPIs, guardrail counts, reversals, and token totals."""
    t1 = evaluate_tier1(csv_rows, trace_records, kpis=kpis)
    official = t1["official_kpis"]
    gr = t1["guardrails"]
    llm = t1["llm_telemetry"]

    table = Table(box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    for k in CORE_KPI_KEYS:
        if k in official:
            table.add_row(k, f"{official[k]:.6f}" if isinstance(official[k], (int, float)) else str(official[k]))
    table.add_row("Completed steps", str(t1["steps"]["total_steps"]))
    table.add_row("Guardrail clamps", f"{gr['clamped_steps']} ({gr['clamped_rate_pct']}%)")
    table.add_row("Guardrail fallbacks", str(gr["guardrail_fallback_steps"]))
    table.add_row("Actuator reversals (u_hp)", str(t1["steps"]["actuator_reversals_u_hp"]))
    table.add_row("Max total_elec_power_w", f"{t1['electrical_power']['max_total_elec_power_w']:.2f} W")
    table.add_row("Total API tokens", str(llm["tokens"]["total_tokens"]))

    return Panel(table, title="[bold]Mid-Run KPI & Safety Snapshot[/]", border_style="magenta", box=box.ROUNDED)


def build_judge_scorecard(report: Dict[str, Any]) -> Panel:
    """Render the final Dual-Tier Judge scorecard after run completion or /quit."""
    t1 = report["tier1_deterministic_verifier"]
    t2_det = report["tier2_semantic_auditor"]["deterministic_audit"]
    t2_llm = report["tier2_semantic_auditor"]["llm_audit"]
    kpis = t1["official_kpis"]
    gr = t1["guardrails"]
    llm = t1["llm_telemetry"]
    pwr = t1["electrical_power"]

    kpi_tbl = Table(title="Tier 1: Official KPIs & Safety", box=box.SIMPLE_HEAVY, expand=True)
    kpi_tbl.add_column("Metric", style="bold cyan")
    kpi_tbl.add_column("Value", justify="right")
    for k in CORE_KPI_KEYS:
        if k in kpis:
            kpi_tbl.add_row(k, f"{kpis[k]:.6f}" if isinstance(kpis[k], (int, float)) else str(kpis[k]))
    kpi_tbl.add_row("Steps (supervisory)", f"{t1['steps']['total_steps']} ({t1['steps']['supervisory_steps']})")
    kpi_tbl.add_row("Guardrail clamps", f"{gr['clamped_steps']} ({gr['clamped_rate_pct']}%)")
    kpi_tbl.add_row("Guardrail fallbacks", str(gr["guardrail_fallback_steps"]))
    kpi_tbl.add_row("Actuator reversals", str(t1["steps"]["actuator_reversals_u_hp"]))
    kpi_tbl.add_row("Max total power", f"{pwr['max_total_elec_power_w']:.2f} W")

    llm_tbl = Table(title="Tier 1 LLM & Tier 2 Audit", box=box.SIMPLE_HEAVY, expand=True)
    llm_tbl.add_column("Metric", style="bold cyan")
    llm_tbl.add_column("Value", justify="right")
    llm_tbl.add_row("Supervisory calls", str(llm["total_supervisory_calls"]))
    llm_tbl.add_row("First-try JSON valid", f"{llm['first_try_schema_compliance_pct']}%")
    llm_tbl.add_row("Final JSON valid", f"{llm['final_schema_compliance_pct']}%")
    llm_tbl.add_row("Reflection retries", str(llm["reflection_retries_total"]))
    llm_tbl.add_row("LLM fallbacks", str(llm["llm_fallback_calls"]))
    llm_tbl.add_row("Mean / Max latency", f"{llm['latency_ms']['mean_ms']} / {llm['latency_ms']['max_ms']} ms")
    llm_tbl.add_row("Total API tokens", str(llm["tokens"]["total_tokens"]))
    llm_tbl.add_row(
        "Tier 2 deterministic pass",
        f"{t2_det['passed_records']}/{t2_det['audited_records']} ({t2_det['semantic_pass_rate_pct']}%)",
    )
    if t2_llm.get("enabled"):
        llm_tbl.add_row(
            "Tier 2 LLM-judge pass",
            f"{t2_llm['passed_records']}/{t2_llm['sampled_records']} ({t2_llm['pass_rate_pct']}%)",
        )

    art = report.get("artifacts") or {}
    footer = Text(
        f"Logs saved -> CSV: {art.get('csv_path')} | Trace: {art.get('trace_path')} | Report: {art.get('report_path')}",
        style="dim",
    )

    return Panel(
        Group(Columns([kpi_tbl, llm_tbl], equal=True, expand=True), footer),
        title="[bold green]KELVIN Final Dual-Tier Judge Scorecard[/]",
        border_style="green",
        box=box.ROUNDED,
    )


def render_dashboard(
    console: Console,
    *,
    model_name: str,
    step_idx: int,
    total_steps: int,
    state: Dict[str, Any],
    forecast: Dict[str, Any],
    decision: Dict[str, Any],
    preview: Dict[str, Any],
    peak_limit_w: float,
    auto_hours_remaining: int = 0,
    clear_screen: bool = False,
) -> None:
    """Render the full KELVIN dashboard stack onto the given Rich console."""
    if clear_screen:
        console.clear()
    console.print(
        build_header_panel(
            model_name=model_name,
            step_idx=step_idx,
            total_steps=total_steps,
            hour_of_day=float(state.get("hour_of_day") or 0.0),
            operator_instruction=str(decision.get("operator_instruction") or ""),
            auto_hours_remaining=auto_hours_remaining,
        )
    )
    console.print(
        Columns(
            [
                build_telemetry_panel(state, peak_limit_w=peak_limit_w),
                build_forecast_table(forecast),
            ],
            equal=True,
            expand=True,
        )
    )
    console.print(build_proposal_panel(decision, preview))
    console.print(build_command_bar())


def run_tui_session(
    *,
    base_url: str = "http://127.0.0.1:8000",
    total_steps: int = STEPS_PER_DAY,
    supervisory_interval_steps: int = 4,
    operator_instruction: str = DEFAULT_OPERATOR_INSTRUCTION,
    horizon_hours: float = 6.0,
    price_threshold: float = DEFAULT_HIGH_PRICE_THRESHOLD,
    peak_power_limit_w: float = DEFAULT_PEAK_POWER_LIMIT_W,
    timeout_s: float = 20.0,
    model_name: str = MODEL_NAME,
    csv_output: str = "logs/kelvin_tui_run.csv",
    trace_output: str = "logs/kelvin_tui_trace.jsonl",
    report_output: str = "logs/kelvin_judge_report.json",
    enable_llm_audit: bool = False,
    audit_sample: int = 24,
) -> Dict[str, Any]:
    """Run an interactive KELVIN supervisory control session with live BOPTEST."""
    console = Console()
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
    auto_hours_remaining = 0
    kpis: Dict[str, Any] = {}

    console.print(f"[cyan]Connecting KELVIN ({model_name}) to BOPTEST at {base_url}...[/]")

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

        step_idx = 1
        quit_requested = False

        while step_idx <= total_steps and not quit_requested:
            state = toolbox.get_zone_state()
            forecast = toolbox.get_forecast_and_price(horizon_hours=horizon_hours)
            decision = agent.propose_setpoint(state, forecast)
            raw_sp = _resolve_approval_raw_setpoint(decision)
            preview = preview_guardrails(
                toolbox._guardrails,
                raw_sp,
                state,
                fallback_reason=decision.get("failure_reason") if decision.get("fallback_used") else None,
            )

            render_dashboard(
                console,
                model_name=model_name,
                step_idx=step_idx,
                total_steps=total_steps,
                state=state,
                forecast=forecast,
                decision=decision,
                preview=preview,
                peak_limit_w=peak_power_limit_w,
                auto_hours_remaining=auto_hours_remaining,
                clear_screen=False,
            )

            operator_action = "approved"
            if auto_hours_remaining > 0:
                operator_action = "auto_run"
                auto_hours_remaining -= 1
                try:
                    # Brief pause point allows Ctrl-C to return to interactive approval
                    pass
                except KeyboardInterrupt:
                    auto_hours_remaining = 0
            else:
                while True:
                    try:
                        raw_cmd = console.input("[bold cyan]KELVIN > [/]")
                    except (EOFError, KeyboardInterrupt):
                        raw_cmd = "/quit"

                    cmd = parse_operator_command(raw_cmd)
                    if cmd.kind == "invalid":
                        console.print(f"[bold red]{cmd.error}[/]")
                        continue

                    if cmd.kind == "kpi":
                        live_kpis = client.get_kpis() if csv_rows else {}
                        console.print(build_midrun_kpi_panel(live_kpis, csv_rows, trace_records))
                        continue

                    if cmd.kind == "quit":
                        quit_requested = True
                        break

                    if cmd.kind == "retry":
                        console.print(f"[cyan]Re-querying {model_name} with active prompt...[/]")
                        decision = agent.propose_setpoint(state, forecast)
                        raw_sp = _resolve_approval_raw_setpoint(decision)
                        preview = preview_guardrails(
                            toolbox._guardrails,
                            raw_sp,
                            state,
                            fallback_reason=decision.get("failure_reason") if decision.get("fallback_used") else None,
                        )
                        render_dashboard(
                            console,
                            model_name=model_name,
                            step_idx=step_idx,
                            total_steps=total_steps,
                            state=state,
                            forecast=forecast,
                            decision=decision,
                            preview=preview,
                            peak_limit_w=peak_power_limit_w,
                            auto_hours_remaining=0,
                            clear_screen=False,
                        )
                        continue

                    if cmd.kind == "prompt":
                        agent.set_operator_instruction(cmd.value)
                        console.print(f"[cyan]Updated operator prompt; re-querying {model_name}...[/]")
                        decision = agent.propose_setpoint(state, forecast, operator_instruction=cmd.value)
                        raw_sp = _resolve_approval_raw_setpoint(decision)
                        preview = preview_guardrails(
                            toolbox._guardrails,
                            raw_sp,
                            state,
                            fallback_reason=decision.get("failure_reason") if decision.get("fallback_used") else None,
                        )
                        render_dashboard(
                            console,
                            model_name=model_name,
                            step_idx=step_idx,
                            total_steps=total_steps,
                            state=state,
                            forecast=forecast,
                            decision=decision,
                            preview=preview,
                            peak_limit_w=peak_power_limit_w,
                            auto_hours_remaining=0,
                            clear_screen=False,
                        )
                        continue

                    if cmd.kind == "auto":
                        auto_hours_remaining = int(cmd.value) - 1
                        operator_action = f"auto_start:{cmd.value}h"
                        break

                    if cmd.kind == "override":
                        raw_sp = cmd.value
                        operator_action = f"override_setpoint:{raw_sp:.2f}"
                        ov_preview = preview_guardrails(toolbox._guardrails, raw_sp, state)
                        if ov_preview["was_clamped"]:
                            console.print(
                                f"[yellow]Override {raw_sp:.2f} C clamped by guardrails -> "
                                f"{ov_preview['safe_setpoint']:.2f} C ({', '.join(ov_preview['reasons'])})[/]"
                            )
                        break

                    if cmd.kind == "approve":
                        raw_sp = _resolve_approval_raw_setpoint(decision)
                        operator_action = "approved"
                        break

            if quit_requested:
                break

            # Execute 1 supervisory hour (supervisory step + intermediate 15-min steps)
            held_sp: Optional[float] = None
            steps_in_block = min(interval, total_steps - step_idx + 1)

            for sub_idx in range(steps_in_block):
                is_sup = (sub_idx == 0)
                step_raw = raw_sp if is_sup else held_sp
                step_fb_reason = (
                    decision.get("failure_reason")
                    if (is_sup and decision.get("fallback_used") and step_raw is None)
                    else None
                )
                try:
                    step_res = toolbox.apply_setpoint(step_raw, fallback_reason=step_fb_reason)
                except KeyboardInterrupt:
                    auto_hours_remaining = 0
                    quit_requested = True
                    break

                if step_res["done"]:
                    quit_requested = True
                    break

                pre_state = step_res["pre_state"]
                post_state = step_res["post_state"]
                gr = step_res["guardrail"]
                u_hp = step_res["u_hp"]
                integral = step_res["integral"]

                # Hold safe_setpoint on fallback so intermediate steps do not double-count Layer 4
                if is_sup:
                    held_sp = step_raw if step_raw is not None else gr["safe_setpoint"]
                    trace_records.append(
                        {
                            "step": step_idx,
                            "sim_time_s": pre_state["sim_time_s"],
                            "hour_of_day": pre_state["hour_of_day"],
                            "model": decision["model"],
                            "operator_instruction": decision["operator_instruction"],
                            "operator_action": operator_action,
                            "state_snapshot": state,
                            "forecast_summary": forecast["summary"],
                            "proposed_setpoint_c": decision["proposed_setpoint_c"],
                            "effective_setpoint_c": decision["effective_setpoint_c"],
                            "applied_raw_setpoint_c": step_raw,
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
                    )

                curr_price = pre_state["price_eur_kwh"]
                csv_rows.append(
                    {
                        "step": step_idx,
                        "sim_time_s": round(post_state["sim_time_s"], 1),
                        "hour_of_day": round(pre_state["hour_of_day"], 4),
                        "is_supervisory_step": str(is_sup),
                        "zone_temp_c": round(post_state["zone_temp_c"], 4),
                        "outdoor_temp_c": round(post_state["outdoor_temp_c"], 3) if post_state["outdoor_temp_c"] is not None else "",
                        "occupancy": pre_state["occupancy"],
                        "lower_setp_c": round(pre_state["lower_setp_c"], 2) if pre_state["lower_setp_c"] is not None else "",
                        "upper_setp_c": round(pre_state["upper_setp_c"], 2) if pre_state["upper_setp_c"] is not None else "",
                        "price_eur_kwh": round(curr_price, 5) if curr_price is not None else "",
                        "is_high_tariff": int(pre_state["is_high_tariff"]),
                        "raw_setpoint_c": step_raw if step_raw is not None else "",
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
                        "operator_action": operator_action if is_sup else "hold",
                        "llm_fallback": int(decision["fallback_used"]) if is_sup else 0,
                        "llm_failure_reason": (decision["failure_reason"] or "") if is_sup else "",
                        "llm_latency_ms": decision["latency_ms"] if is_sup else "",
                        "llm_total_tokens": decision["total_tokens"] if is_sup else 0,
                    }
                )
                step_idx += 1

        if csv_rows:
            kpis = client.get_kpis()

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    if csv_rows:
        write_csv(csv_output, fieldnames, csv_rows)
        write_jsonl(trace_output, trace_records)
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
        console.print(build_judge_scorecard(judge_report))
        return {"kpis": kpis, "rows": len(csv_rows), "traces": len(trace_records), "judge_report": judge_report}

    console.print("[yellow]Session ended before advancing any steps; no logs written.[/]")
    return {"kpis": {}, "rows": 0, "traces": 0, "judge_report": None}


def run_dry_run_self_test(model_name: str = MODEL_NAME) -> None:
    """Offline self-test verifying command parsing, deepcopy guardrail preview, and Rich panels."""
    # 1. Verify all operator commands including direct plain-English prompts and /retry
    assert parse_operator_command("") == OperatorCommand(kind="approve")
    assert parse_operator_command("   ") == OperatorCommand(kind="approve")
    assert parse_operator_command("21.5") == OperatorCommand(kind="override", value=21.5)
    assert parse_operator_command("/prompt Keep cozy above 21.5 C") == OperatorCommand(
        kind="prompt", value="Keep cozy above 21.5 C"
    )
    assert parse_operator_command("Keep occupants warm above 22 C tonight") == OperatorCommand(
        kind="prompt", value="Keep occupants warm above 22 C tonight"
    )
    assert parse_operator_command("/retry") == OperatorCommand(kind="retry")
    assert parse_operator_command("/auto 6") == OperatorCommand(kind="auto", value=6)
    assert parse_operator_command("/kpi") == OperatorCommand(kind="kpi")
    assert parse_operator_command("/quit") == OperatorCommand(kind="quit")
    assert parse_operator_command("/prompt").kind == "invalid"
    assert parse_operator_command("/unknown").kind == "invalid"
    assert parse_operator_command("/auto 0").kind == "invalid"
    assert parse_operator_command("nan").kind == "invalid"
    assert parse_operator_command("nonsense").kind == "invalid"

    # 2. Verify fallback approval returns None for Layer 4 deterministic handling
    assert _resolve_approval_raw_setpoint({"fallback_used": False, "proposed_setpoint_c": 21.5}) == 21.5
    assert _resolve_approval_raw_setpoint({"fallback_used": True, "proposed_setpoint_c": None}) is None

    # 3. Verify preview_guardrails uses deepcopy and never mutates dwell state or nested counters
    rbc = CustomRBC(high_price_threshold=0.2720)
    guardrails = SafetyGuardrails(peak_power_limit_w=3300.0, fallback_rbc=rbc)
    # Prime dwell state and attach a synthetic mutable counter to verify deep isolation
    guardrails.validate(22.0, previous_setpoint=21.0, current_temp_c=21.0)
    guardrails._synthetic_counter = {"calls": 1}  # type: ignore[attr-defined]
    dir_before = guardrails._last_direction
    steps_before = guardrails._steps_since_change

    sample_state = {
        "sim_time_s": 1393200.0,
        "hour_of_day": 6.0,
        "zone_temp_c": 21.15,
        "outdoor_temp_c": 0.9,
        "heat_pump_power_w": 2860.0,
        "fan_power_w": 510.2,
        "pump_power_w": 20.5,
        "total_elec_power_w": 3390.7,
        "lower_setp_c": 21.0,
        "upper_setp_c": 24.0,
        "occupancy": 5.0,
        "occupied": True,
        "price_eur_kwh": 0.2810,
        "is_high_tariff": True,
        "high_tariff_threshold_eur_kwh": 0.2720,
        "peak_power_limit_w": 3300.0,
        "previous_setpoint_c": 21.5,
    }

    prev_pass = preview_guardrails(guardrails, 21.5, sample_state)
    assert prev_pass["status"] == "PASS" and prev_pass["safe_setpoint"] == 21.5

    prev_clamped = preview_guardrails(guardrails, 23.0, sample_state)
    assert prev_clamped["status"] == "CLAMPED" and prev_clamped["safe_setpoint"] == 22.0
    assert "peak_demand_ramp_cap" in prev_clamped["reasons"]

    prev_fb = preview_guardrails(guardrails, None, sample_state)
    assert prev_fb["status"] == "RBC FALLBACK" and prev_fb["used_fallback"] is True
    assert "invalid_schema_rbc_fallback" in prev_fb["reasons"]

    prev_fb_api = preview_guardrails(guardrails, None, sample_state, fallback_reason="api_error")
    assert prev_fb_api["status"] == "RBC FALLBACK" and "api_error_rbc_fallback" in prev_fb_api["reasons"]

    prev_fb_to = preview_guardrails(guardrails, None, sample_state, fallback_reason="api_timeout")
    assert prev_fb_to["status"] == "RBC FALLBACK" and "api_timeout_rbc_fallback" in prev_fb_to["reasons"]

    # Confirm original guardrails dwell state and nested counter remained completely untouched
    assert guardrails._last_direction == dir_before
    assert guardrails._steps_since_change == steps_before
    assert guardrails._synthetic_counter == {"calls": 1}  # type: ignore[attr-defined]

    # 4. Render all Rich panels in dry-run mode (dashboard, mid-run KPI, final judge scorecard)
    sample_forecast = {
        "horizon_hours": 6.0,
        "summary": {
            "next_high_tariff_in_hours": 0.0,
            "next_occupancy_change_in_hours": 1.25,
            "next_occupancy_state": False,
        },
        "hourly_points": [
            {"offset_hours": 0.0, "outdoor_temp_c": 0.9, "lower_setp_c": 21.0, "upper_setp_c": 24.0, "occupied": True, "price_eur_kwh": 0.2810, "is_high_tariff": True},
            {"offset_hours": 1.0, "outdoor_temp_c": 1.1, "lower_setp_c": 21.0, "upper_setp_c": 24.0, "occupied": True, "price_eur_kwh": 0.2750, "is_high_tariff": True},
            {"offset_hours": 2.0, "outdoor_temp_c": 1.4, "lower_setp_c": 15.0, "upper_setp_c": 30.0, "occupied": False, "price_eur_kwh": 0.2580, "is_high_tariff": False},
            {"offset_hours": 3.0, "outdoor_temp_c": 1.9, "lower_setp_c": 15.0, "upper_setp_c": 30.0, "occupied": False, "price_eur_kwh": 0.2490, "is_high_tariff": False},
            {"offset_hours": 4.0, "outdoor_temp_c": 2.5, "lower_setp_c": 15.0, "upper_setp_c": 30.0, "occupied": False, "price_eur_kwh": 0.2440, "is_high_tariff": False},
            {"offset_hours": 5.0, "outdoor_temp_c": 2.8, "lower_setp_c": 15.0, "upper_setp_c": 30.0, "occupied": False, "price_eur_kwh": 0.2420, "is_high_tariff": False},
            {"offset_hours": 6.0, "outdoor_temp_c": 2.9, "lower_setp_c": 15.0, "upper_setp_c": 30.0, "occupied": False, "price_eur_kwh": 0.2460, "is_high_tariff": False},
        ],
    }
    sample_decision = {
        "model": model_name,
        "operator_instruction": DEFAULT_OPERATOR_INSTRUCTION,
        "proposed_setpoint_c": 23.0,
        "effective_setpoint_c": 23.0,
        "reasoning": "Zone is occupied at 21.15 C; proposing 23.0 C to verify Layer 3 peak-demand clamp preview.",
        "total_tokens": 1365,
        "prompt_tokens": 1290,
        "completion_tokens": 75,
        "latency_ms": 1420.0,
        "reflection_retries": 0,
        "fallback_used": False,
        "failure_reason": None,
    }
    sample_kpis = {
        "tdis_tot": 0.000517,
        "ener_tot": 0.054696,
        "cost_tot": 0.013305,
        "pele_tot": 0.019082,
        "emis_tot": 0.009134,
    }
    sample_report = {
        "artifacts": {
            "csv_path": "logs/kelvin_tui_run.csv",
            "trace_path": "logs/kelvin_tui_trace.jsonl",
            "report_path": "logs/kelvin_judge_report.json",
        },
        "tier1_deterministic_verifier": evaluate_tier1(
            [
                {
                    "step": 1,
                    "is_supervisory_step": "True",
                    "was_clamped": "1",
                    "used_fallback": "0",
                    "guardrail_reasons": "peak_demand_ramp_cap",
                    "u_hp": "0.85",
                    "heat_pump_power_w": "2860.0",
                    "total_elec_power_w": "3390.7",
                }
            ],
            [
                {
                    "first_try_valid": True,
                    "schema_valid": True,
                    "reflection_retries": 0,
                    "fallback_used": False,
                    "prompt_tokens": 1290,
                    "completion_tokens": 75,
                    "total_tokens": 1365,
                    "latency_ms": 1420.0,
                }
            ],
            kpis=sample_kpis,
        ),
        "tier2_semantic_auditor": {
            "deterministic_audit": {
                "audited_records": 1,
                "passed_records": 1,
                "flagged_records": 0,
                "semantic_pass_rate_pct": 100.0,
            },
            "llm_audit": {"enabled": False},
        },
    }

    console = Console(width=110)
    render_dashboard(
        console,
        model_name=model_name,
        step_idx=25,
        total_steps=96,
        state=sample_state,
        forecast=sample_forecast,
        decision=sample_decision,
        preview=prev_clamped,
        peak_limit_w=3300.0,
        auto_hours_remaining=0,
        clear_screen=False,
    )
    console.print(build_midrun_kpi_panel(sample_kpis, [], []))
    console.print(build_judge_scorecard(sample_report))
    print("[PASS] harness/tui.py dry-run self-test passed (commands, deepcopy preview, and Rich panels verified).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KELVIN -- Interactive Rich Terminal UI for Low-Autonomy Supervisory HVAC Control."
    )
    parser.add_argument("--model", type=str, default=MODEL_NAME, help=f"Gemini model identifier (default: {MODEL_NAME})")
    parser.add_argument("--days", type=float, default=1.0, help="Scenario duration in days (default: 1.0, up to 14.0)")
    parser.add_argument("--steps", type=int, default=None, help="Explicit number of 900s steps (overrides --days)")
    parser.add_argument(
        "--supervisory-interval-steps",
        type=int,
        default=4,
        help="15-min steps per supervisory hour (default: 4 = 1 simulated hour)",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_OPERATOR_INSTRUCTION, help="Initial plain-English operator goal")
    parser.add_argument("--horizon-hours", type=float, default=6.0, help="Forecast horizon in hours (default: 6.0)")
    parser.add_argument("--price-threshold", type=float, default=DEFAULT_HIGH_PRICE_THRESHOLD, help="High-tariff threshold (EUR/kWh)")
    parser.add_argument("--peak-limit-w", type=float, default=DEFAULT_PEAK_POWER_LIMIT_W, help="Layer 3 peak power ceiling (W)")
    parser.add_argument("--timeout", type=float, default=20.0, help="Gemini API timeout in seconds (default: 20.0)")
    parser.add_argument("--csv-output", type=str, default="logs/kelvin_tui_run.csv", help="CSV output path")
    parser.add_argument("--trace-output", type=str, default="logs/kelvin_tui_trace.jsonl", help="JSONL trace output path")
    parser.add_argument("--report-output", type=str, default="logs/kelvin_judge_report.json", help="Judge report JSON output path")
    parser.add_argument("--llm-audit", action="store_true", help="Enable optional LLM-as-a-Judge Tier 2 sample audit on exit")
    parser.add_argument("--audit-sample", type=int, default=24, help="Max sampled trace records when --llm-audit is set")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000", help="Local BOPTEST server URL")
    parser.add_argument("--dry-run", action="store_true", help="Run offline rendering and command self-test without BOPTEST or Gemini")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_self_test(model_name=args.model)
        return

    total_steps = resolve_steps(days=args.days, steps=args.steps, default_days=1.0)
    run_tui_session(
        base_url=args.base_url,
        total_steps=total_steps,
        supervisory_interval_steps=args.supervisory_interval_steps,
        operator_instruction=args.prompt,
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
