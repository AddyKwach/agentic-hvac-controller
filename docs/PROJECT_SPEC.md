# Project Specification: Guardrailed Agentic AI for Supervisory HVAC Control

## 1. Objective & Architecture
Build a modular, reproducible Python codebase benchmarking four supervisory HVAC controllers on a local Docker BOPTEST server (`http://127.0.0.1:8000`, test case: `bestest_hydronic_heat_pump`, step size `dt = 900` s):
1. **Built-In BOPTEST RBC** (`harness/test_boptest.py`): Empty override payload (`{}`) for external literature reference.
2. **Custom Transparent RBC** (`controllers/rbc.py` + `harness/run_rbc.py`): Daytime comfort (`21.0 °C`, 07:00–20:00), night setback (`18.5 °C`), optional static high-tariff setback (`-1.0 °C`), running on the shared PI + Guardrails stack.
3. **Linear RC MPC** (`models/rc_id.py`, `controllers/mpc.py` + `harness/run_mpc.py`): 1st-order RC model ($T_{k+1} = a T_k + b T_{\text{out},k} + c u_k$) + receding-horizon `cvxpy` optimizer on the shared PI + Guardrails stack.
4. **Guardrailed Gemini Supervisory Agent** (`controllers/llm_agent.py` + `harness/run_llm.py`): Uses `openai` SDK (`base_url="https://generativelanguage.googleapis.com/v1beta/openai/"`, `MODEL_NAME="gemini-3.5-flash-lite"`, key from `.env` `GEMINI_API_KEY`). Outputs strict JSON (`{"reasoning": "...", "setpoint_c": float}`), allows 1 reflection retry on schema/parse error, and falls back to Custom RBC on timeout or repeated failure.

## 2. Shared Control & Safety Stack
- **Inner PI Loop (`controllers/pi_controller.py`)**: Discrete PI ($K_p = 0.5$, $K_i = 0.0001$, $\Delta t = 900\text{ s}$, $u \in [0.0, 1.0]$) with full-authority anti-windup cap $I_{\max} = u_{\max} / K_i = 10000$ and conditional saturation clamping (eliminating steady-state offset). Overrides BOPTEST via `{"oveHeaPumY_activate": 1, "oveHeaPumY_u": u}`.
- **4-Layer Safety Guardrails (`controllers/guardrails.py`)**:
  - *Layer 1 (Thermal & Occupancy):* Clamp within `[18.0, 26.0] °C`, active occupancy comfort bounds (`reaTSetHea_y`, `reaTSetCoo_y`), and `±2.0 °C/step` max ramp.
  - *Layer 2 (Equipment Anti-Chatter):* Deadband hold (`0.15 °C`) to prevent minor setpoint noise from short-cycling the compressor.
  - *Layer 3 (Electrical Peak Demand):* Read `reaPHeaPum_y`; if high tariff and power $\ge 3500\text{ W}$, cap upward ramp to `+0.5 °C`.
  - *Layer 4 (Schema & RBC Fallback):* Validate finite float; on invalid output or API timeout, deterministically return Custom RBC setpoint and log `"invalid_schema_rbc_fallback"`.
- **Agent Tools (`harness/tools.py`)**:
  - `get_zone_state()`: Returns `reaTZon_y`, `TDryBul`, `reaPHeaPum_y`, and comfort bounds in °C / W.
  - `get_forecast_and_price()`: Queries `/forecast` for upcoming outdoor temps, electricity prices, and occupancy.
  - `apply_setpoint()`: Passes raw setpoint through `SafetyGuardrails` $\to$ `PIController` $\to$ BOPTEST `/advance`.

## 3. Dual-Tier Judge & Logging (`harness/judge.py`)
- **Logs (`logs/`)**: Save step trajectories to CSV (`logs/<controller>_run.csv`) and LLM step traces to `logs/llm_trace.jsonl` (including `prompt_tokens`, `completion_tokens`, `total_tokens`, latency, guardrail reasons, fallback flag).
- **Tier 1 (Deterministic Verifier)**: Computes official BOPTEST KPIs (`tdis_tot`, `ener_tot`, `cost_tot`, `pele_tot`, `emis_tot`), guardrail override counts, actuator reversal counts, RBC fallback counts, and JSON schema validity.
- **Tier 2 (Semantic Reasoning Auditor)**: Audits `logs/llm_trace.jsonl` against tool observations and active plain-English operator instructions to verify compliance and flag logical contradictions.

## 4. Coding Standards
- Clean, modular Python files runnable from project root via `python -m <package>.<module>`.
- Clear, concise inline comments explaining *why* each control, safety, and API block works.
- Every standalone module includes a concise `if __name__ == "__main__":` verification block.