# Engineering Incident & Hardening Log

## Issue #001 — Live `HTTP 503 InternalServerError` During Step 9 Interactive Prompting (`gemini-3.5-flash-lite`)

- **Date:** 2026-12-19
- **Component:** `controllers/llm_agent.py`, `controllers/guardrails.py`, `harness/tools.py`, `harness/judge.py`, `harness/run_llm.py`, `harness/tui.py`
- **Model / Endpoint:** `gemini-3.5-flash-lite` via `https://generativelanguage.googleapis.com/v1beta/openai/`
- **Severity:** Medium (cloud transient outage; zero plant/comfort impact)

### Observed Incident
During an interactive KELVIN TUI session at Step 9, updating the plain-English operator instruction triggered a transient cloud `HTTP 503 InternalServerError` from the Gemini OpenAI-compatible endpoint.

### Safety System Behavior (Verified)
- **Zero unsafe actuation:** Because the client had `max_retries=0` and routed `raw_setpoint=None` into `HVACToolbox.apply_setpoint()`, **Layer 4 (`SafetyGuardrails`)** absorbed the cloud outage deterministically and engaged `CustomRBC` (`21.50 °C` occupied comfort target), keeping closed-loop PI control stable with zero comfort or equipment violations.
- **Two diagnostic / UX gaps identified:**
  1. Single transient 5xx/429 blips immediately triggered fallback without a bounded retry window.
  2. Layer 4 tagged all `raw_setpoint=None` fallbacks generically as `invalid_schema_rbc_fallback`, conflating upstream cloud outages (`api_error` / `api_timeout`) with malformed JSON schema outputs in CSV logs and Judge reports.
  3. Operators in `harness/tui.py` had to prefix every plain-English instruction with `/prompt ` and had no `/retry` command to immediately re-query KELVIN after a transient cloud failure.

### Fixes Applied
1. **Bounded Exponential Backoff (`controllers/llm_agent.py`):** Added max 2 transient API retries (`1.5 s` then `3.0 s`) for HTTP `429/500/502/503/504`, `APIConnectionError`, `APITimeoutError`, `RateLimitError`, and `InternalServerError` before falling back to `CustomRBC`. Tracked `api_retries` separately from `reflection_retries` in JSONL traces and Tier 1 Judge telemetry, verified with offline mock tests (transient `503 -> 200` recovery and persistent `503 -> fallback`).
2. **Accurate Layer 4 Fallback Tagging (`controllers/guardrails.py`, `harness/tools.py`, `harness/judge.py`, `harness/run_llm.py`, `harness/tui.py`):** Added optional `fallback_reason` propagation through `apply_setpoint(..., fallback_reason=...)` and `SafetyGuardrails.validate(...)` so CSV logs and Judge reports distinguish `api_error_rbc_fallback` and `api_timeout_rbc_fallback` from `invalid_schema_rbc_fallback` (default when unspecified).
3. **Interactive TUI Prompting & Recovery (`harness/tui.py`):** Enabled direct multi-word plain-English prompting (without requiring `/prompt `, while keeping `/prompt <text>` as an alias) and added `/retry` to immediately re-query KELVIN with the active prompt, covered by `--dry-run` self-tests.
