# Strictly low-autonomy Gemini supervisory HVAC setpoint advisor with bounded backoff, 1-retry schema recovery, and RBC fallback.

from __future__ import annotations  # Enables deferred evaluation of type annotations across agent utilities.

import json  # Serializes telemetry payloads and parses strict JSON setpoint responses from Gemini.
import math  # Verifies proposed setpoint_c values are finite real numbers.
import os  # Reads GEMINI_API_KEY from environment variables without printing or logging it.
import re  # Strips optional Markdown JSON code fences before strict JSON parsing.
import time  # Measures end-to-end supervisory API latency and sleeps between transient retry backoffs.
from typing import Any, Dict, List, Optional, Tuple  # Provides static type hints for telemetry and agent decisions.

from dotenv import load_dotenv  # Loads GEMINI_API_KEY from the local .env file at runtime.
from openai import (  # Imports OpenAI-compatible client and transient error types for the Gemini endpoint.
    APIConnectionError,  # Identifies transient network connection drops eligible for bounded backoff.
    APITimeoutError,  # Identifies SDK request timeouts for retry and api_timeout fallback tagging.
    InternalServerError,  # Identifies transient 5xx server failures eligible for bounded backoff.
    OpenAI,  # Instantiates the OpenAI-compatible client pointed at the Gemini base URL.
    RateLimitError,  # Identifies HTTP 429 rate-limit responses eligible for bounded backoff.
)

from controllers.rbc import CustomRBC  # Computes deterministic fallback setpoints on timeout, API, or schema failure.

MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_API_RETRY_DELAYS = (1.5, 3.0)
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}

DEFAULT_OPERATOR_INSTRUCTION = (
    "Keep occupants comfortable within active comfort bounds while minimizing "
    "electricity cost and peak demand: pre-heat gently during cheaper periods "
    "ahead of high tariffs (>= 0.272 EUR/kWh) or upcoming occupancy, and use "
    "moderate setback during unoccupied hours."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


# Parses and strictly validates Gemini JSON output for non-empty reasoning and finite float setpoint_c.
def parse_and_validate_decision(raw_text: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "Empty response text."

    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON syntax: {exc.msg} (pos {exc.pos})."

    if not isinstance(parsed, dict):
        return None, f"Expected JSON object, got {type(parsed).__name__}."

    if "reasoning" not in parsed or "setpoint_c" not in parsed:
        return None, "Missing required keys: both 'reasoning' and 'setpoint_c' are mandatory."

    reasoning = parsed.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        return None, "'reasoning' must be a non-empty string."

    sp_raw = parsed.get("setpoint_c")
    # Explicitly reject booleans because isinstance(True, int) is True in Python.
    if sp_raw is None or isinstance(sp_raw, bool) or not isinstance(sp_raw, (int, float)):
        return None, f"'setpoint_c' must be a JSON number, got {type(sp_raw).__name__}."

    sp_val = float(sp_raw)
    if not math.isfinite(sp_val):
        return None, "'setpoint_c' must be a finite number."

    return {"reasoning": reasoning.strip(), "setpoint_c": round(sp_val, 2)}, None


# Safely extracts (prompt_tokens, completion_tokens, total_tokens) from an OpenAI-compatible response.
def _extract_usage(response: Any) -> Tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tok = int(getattr(usage, "total_tokens", prompt_tok + completion_tok) or (prompt_tok + completion_tok))
    return prompt_tok, completion_tok, total_tok


# Classifies standard library, httpx, and OpenAI timeout exceptions consistently for Layer 4 tagging.
def _is_timeout_exception(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, APITimeoutError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "timeout" in name or "timed out" in msg


# Identifies transient network, timeout, HTTP 429, or 5xx API failures eligible for bounded backoff retries.
def _is_transient_api_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in TRANSIENT_HTTP_CODES:
        return True
    if _is_timeout_exception(exc):
        return True
    msg = str(exc)
    return any(str(code) in msg for code in TRANSIENT_HTTP_CODES)


# Strictly JSON-output Gemini supervisory setpoint advisor with bounded retries and deterministic CustomRBC fallback.
class LowAutonomyLLMAgent:
    # Configures Gemini endpoint, operator instruction, timeout/retry limits, thresholds, and fallback RBC client.
    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        base_url: str = GEMINI_OPENAI_BASE_URL,
        operator_instruction: str = DEFAULT_OPERATOR_INSTRUCTION,
        timeout_s: float = 20.0,
        max_reflection_retries: int = 1,
        api_retry_delays: Tuple[float, ...] = DEFAULT_API_RETRY_DELAYS,
        sleep_fn: Any = time.sleep,
        temperature: float = 0.1,
        high_price_threshold: float = 0.2720,
        peak_power_limit_w: float = 3300.0,
        fallback_rbc: Optional[CustomRBC] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.model_name = str(model_name)
        self.base_url = str(base_url)
        self.operator_instruction = (
            operator_instruction.strip()
            if operator_instruction and operator_instruction.strip()
            else DEFAULT_OPERATOR_INSTRUCTION
        )
        self.timeout_s = float(timeout_s)
        self.max_reflection_retries = max(0, min(1, int(max_reflection_retries)))
        self.api_retry_delays = tuple(max(0.0, float(d)) for d in api_retry_delays)
        self._sleep = sleep_fn
        self.temperature = float(temperature)
        self.high_price_threshold = float(high_price_threshold)
        self.peak_power_limit_w = float(peak_power_limit_w)

        self.fallback_rbc = fallback_rbc if fallback_rbc is not None else CustomRBC(
            occupied_base_c=21.0,
            comfort_margin_c=0.5,
            unoccupied_setpoint_c=19.5,
            enable_price_setback=True,
            high_price_setback_c=1.0,
            high_price_threshold=self.high_price_threshold,
        )

        if client is not None:
            # Uses injected mock or pre-configured client so offline unit tests make zero network calls.
            self._client = client
        else:
            # Loads GEMINI_API_KEY at runtime without ever printing or logging the secret.
            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set in the environment or .env file."
                )
            # Disables silent SDK retries so explicit timeout and bounded backoff remain deterministic.
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout_s,
                max_retries=0,
            )

    # Updates the active plain-English operator instruction mid-episode during interactive HITL runs.
    def set_operator_instruction(self, instruction: str) -> None:
        if instruction and instruction.strip():
            self.operator_instruction = instruction.strip()

    # Builds grounded system and user chat messages embedding safety rules, telemetry, forecast, and operator intent.
    def _build_messages(
        self,
        state: Dict[str, Any],
        forecast: Dict[str, Any],
        instruction: str,
    ) -> List[Dict[str, str]]:
        system_prompt = (
            "You are a strictly low-autonomy supervisory HVAC setpoint advisor for a single-zone "
            "residential hydronic heat pump building (bestest_hydronic_heat_pump, slow floor-slab "
            "thermal mass, 15-minute inner PI control loop).\n"
            "SAFETY & PHYSICS RULES:\n"
            "- Hard supervisory bounds: [18.0, 26.0] °C and max ±2.0 °C per step.\n"
            "- When occupied (occupied=true), keep setpoint_c >= lower_setp_c (typically 21.0 °C) "
            "and <= upper_setp_c (typically 24.0 °C). Use small comfort buffer (+0.3 to +0.5 °C) "
            "when cold outdoors or pre-heating.\n"
            "- High electricity tariff is defined as price_eur_kwh >= "
            f"{self.high_price_threshold:.4f} EUR/kWh.\n"
            f"- Peak electrical demand guardrail triggers at total_elec_power_w >= {self.peak_power_limit_w:.0f} W "
            "during high tariffs (caps upward ramp to +0.5 °C/step).\n"
            "- Never invent sensor values; reference only the exact state and forecast provided.\n"
            f"ACTIVE OPERATOR INSTRUCTION:\n{instruction}\n\n"
            "OUTPUT FORMAT (STRICT JSON ONLY, NO MARKDOWN, NO EXTRA TEXT):\n"
            '{"reasoning": "<1-2 concise sentences citing current temp, occupancy, tariff/forecast, and operator goal>", "setpoint_c": <float>}'
        )

        payload = {
            "current_state": state,
            "forecast": forecast,
        }
        user_prompt = (
            "Choose the single best supervisory zone temperature setpoint (°C) for the upcoming "
            "supervisory interval based on this telemetry and forecast:\n"
            f"{json.dumps(payload, separators=(',', ':'))}"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    # Computes the deterministic CustomRBC fallback setpoint matching current telemetry.
    def _compute_rbc_fallback(self, state: Dict[str, Any]) -> float:
        return self.fallback_rbc.compute(
            sim_time_s=state.get("sim_time_s"),
            hour_of_day=state.get("hour_of_day"),
            current_price=state.get("price_eur_kwh"),
            active_lower_setp_c=state.get("lower_setp_c"),
            occupied=state.get("occupied"),
        )

    # Invokes chat completions with strict JSON response format and explicit request timeout.
    def _call_model(self, messages: List[Dict[str, str]]) -> Any:
        return self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            timeout=self.timeout_s,
        )

    # Calls chat completions with bounded exponential backoff retries on transient API errors.
    def _call_model_with_backoff(self, messages: List[Dict[str, str]]) -> Tuple[Optional[Any], int, Optional[Exception]]:
        retries_used = 0
        max_calls = 1 + len(self.api_retry_delays)
        last_exc: Optional[Exception] = None

        for call_idx in range(max_calls):
            try:
                resp = self._call_model(messages)
                return resp, retries_used, None
            except Exception as exc:
                last_exc = exc
                # Retry only transient network/timeout/5xx errors up to the configured backoff schedule.
                if _is_transient_api_error(exc) and call_idx < len(self.api_retry_delays):
                    delay = self.api_retry_delays[call_idx]
                    retries_used += 1
                    if delay > 0.0:
                        self._sleep(delay)
                    continue
                return None, retries_used, exc

        return None, retries_used, last_exc

    # Requests a supervisory setpoint from Gemini with API backoff, at most 1 schema retry, and RBC fallback.
    def propose_setpoint(
        self,
        state: Dict[str, Any],
        forecast: Dict[str, Any],
        operator_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        instruction = (
            operator_instruction.strip()
            if operator_instruction and operator_instruction.strip()
            else self.operator_instruction
        )
        messages = self._build_messages(state, forecast, instruction)

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        raw_responses: List[str] = []
        api_retries = 0
        reflection_retries = 0
        first_try_valid = False
        schema_valid = False
        failure_reason: Optional[str] = None
        last_error: Optional[str] = None
        model_used = self.model_name

        t_start = time.perf_counter()
        max_attempts = 1 + self.max_reflection_retries

        for attempt in range(max_attempts):
            response, call_retries, call_exc = self._call_model_with_backoff(messages)
            api_retries += call_retries
            if call_exc is not None or response is None:
                failure_reason = "api_timeout" if (call_exc is not None and _is_timeout_exception(call_exc)) else "api_error"
                last_error = f"{type(call_exc).__name__}: {call_exc}" if call_exc is not None else "Empty API response"
                break

            model_used = getattr(response, "model", None) or self.model_name
            p_tok, c_tok, t_tok = _extract_usage(response)
            prompt_tokens += p_tok
            completion_tokens += c_tok
            total_tokens += t_tok

            content = ""
            choices = getattr(response, "choices", None)
            if choices and len(choices) > 0:
                msg_obj = getattr(choices[0], "message", None)
                content = getattr(msg_obj, "content", "") or ""
            raw_responses.append(content)

            parsed, err = parse_and_validate_decision(content)
            if parsed is not None:
                schema_valid = True
                first_try_valid = attempt == 0
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return {
                    "model": model_used,
                    "operator_instruction": instruction,
                    "proposed_setpoint_c": parsed["setpoint_c"],
                    "effective_setpoint_c": parsed["setpoint_c"],
                    "reasoning": parsed["reasoning"],
                    "schema_valid": True,
                    "first_try_valid": first_try_valid,
                    "api_retries": api_retries,
                    "reflection_retries": reflection_retries,
                    "fallback_used": False,
                    "failure_reason": None,
                    "error_detail": None,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms,
                    "raw_responses": raw_responses,
                }

            # Allow at most one concise reflection retry when JSON syntax or schema validation fails.
            last_error = err
            if attempt < self.max_reflection_retries:
                reflection_retries += 1
                messages = list(messages) + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed strict schema validation: {err}\n"
                            "Return ONLY a single valid JSON object with exact keys "
                            '{"reasoning": "<concise string>", "setpoint_c": <finite float>}.'
                        ),
                    },
                ]
            else:
                failure_reason = "invalid_json_schema"

        # Return proposed_setpoint_c=None so SafetyGuardrails Layer 4 logs the exact fallback tag.
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        rbc_sp = self._compute_rbc_fallback(state)
        if failure_reason is None:
            failure_reason = "invalid_json_schema"

        return {
            "model": model_used,
            "operator_instruction": instruction,
            "proposed_setpoint_c": None,
            "effective_setpoint_c": rbc_sp,
            "reasoning": f"Deterministic CustomRBC fallback ({failure_reason}): {last_error}",
            "schema_valid": schema_valid,
            "first_try_valid": first_try_valid,
            "api_retries": api_retries,
            "reflection_retries": reflection_retries,
            "fallback_used": True,
            "failure_reason": failure_reason,
            "error_detail": last_error,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
            "raw_responses": raw_responses,
        }


if __name__ == "__main__":
    # Mock token usage payload for offline unit tests.
    class _MockUsage:
        # Stores synthetic prompt, completion, and total token counts.
        def __init__(self, p: int, c: int) -> None:
            self.prompt_tokens = p
            self.completion_tokens = c
            self.total_tokens = p + c

    # Mock assistant message container returning scripted JSON content.
    class _MockMessage:
        # Stores synthetic message content text.
        def __init__(self, content: str) -> None:
            self.content = content

    # Mock completion choice wrapping a synthetic assistant message.
    class _MockChoice:
        # Wraps synthetic content into a choice.message attribute.
        def __init__(self, content: str) -> None:
            self.message = _MockMessage(content)

    # Mock chat completion response with model name, choice, and usage metadata.
    class _MockResponse:
        # Populates response fields expected by LowAutonomyLLMAgent.
        def __init__(self, content: str, p: int = 120, c: int = 35) -> None:
            self.model = MODEL_NAME
            self.choices = [_MockChoice(content)]
            self.usage = _MockUsage(p, c)

    # Mock completions endpoint replaying scripted responses or raising scripted exceptions.
    class _MockCompletions:
        # Initializes scripted response queue and call counter.
        def __init__(self, script: List[Any]) -> None:
            self._script = list(script)
            self.calls = 0

        # Pops the next scripted item, raising it if it is an Exception.
        def create(self, **kwargs: Any) -> Any:
            self.calls += 1
            item = self._script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    # Mock chat namespace exposing the scripted completions endpoint.
    class _MockChat:
        # Attaches a scripted _MockCompletions instance.
        def __init__(self, script: List[Any]) -> None:
            self.completions = _MockCompletions(script)

    # Mock OpenAI-compatible client enabling zero-spend offline verification.
    class _MockClient:
        # Attaches a scripted _MockChat namespace.
        def __init__(self, script: List[Any]) -> None:
            self.chat = _MockChat(script)

    sample_state = {
        "sim_time_s": 1382400.0,
        "hour_of_day": 0.0,
        "zone_temp_c": 20.8,
        "outdoor_temp_c": 0.5,
        "total_elec_power_w": 2200.0,
        "lower_setp_c": 21.0,
        "upper_setp_c": 24.0,
        "occupancy": 5.0,
        "occupied": True,
        "price_eur_kwh": 0.2500,
        "is_high_tariff": False,
        "previous_setpoint_c": 21.0,
    }
    sample_forecast = {
        "horizon_hours": 6.0,
        "summary": {"next_high_tariff_in_hours": 2.0, "price_max_eur_kwh": 0.285},
        "hourly_points": [],
    }

    # Test 1: Valid JSON accepted on the first try with zero retries or fallback.
    c1 = _MockClient([
        _MockResponse('{"reasoning": "Off-peak price 0.25 EUR/kWh; pre-heat slightly to 21.5 C before spike.", "setpoint_c": 21.5}', 100, 30)
    ])
    agent1 = LowAutonomyLLMAgent(client=c1)
    res1 = agent1.propose_setpoint(sample_state, sample_forecast)
    assert res1["schema_valid"] is True and res1["first_try_valid"] is True
    assert res1["reflection_retries"] == 0 and res1["fallback_used"] is False
    assert res1["failure_reason"] is None and res1["proposed_setpoint_c"] == 21.5
    assert res1["prompt_tokens"] == 100 and res1["completion_tokens"] == 30 and res1["total_tokens"] == 130

    # Test 2: Schema error on attempt 1 recovers cleanly on the single reflection retry.
    c2 = _MockClient([
        _MockResponse('{"reasoning": "Missing setpoint"}', 100, 20),
        _MockResponse('{"reasoning": "Fixed schema; maintain 21.5 C while occupied.", "setpoint_c": 21.5}', 140, 30),
    ])
    agent2 = LowAutonomyLLMAgent(client=c2)
    res2 = agent2.propose_setpoint(sample_state, sample_forecast)
    assert res2["schema_valid"] is True and res2["first_try_valid"] is False
    assert res2["reflection_retries"] == 1 and res2["fallback_used"] is False
    assert res2["failure_reason"] is None and res2["proposed_setpoint_c"] == 21.5
    assert res2["total_tokens"] == 290 and c2.chat.completions.calls == 2

    # Test 3: Repeated schema failure triggers deterministic CustomRBC fallback with proposed_setpoint_c=None.
    c3 = _MockClient([
        _MockResponse("not json at all", 100, 10),
        _MockResponse('{"reasoning": "Still broken", "setpoint_c": true}', 130, 15),
    ])
    agent3 = LowAutonomyLLMAgent(client=c3)
    res3 = agent3.propose_setpoint(sample_state, sample_forecast)
    assert res3["schema_valid"] is False and res3["reflection_retries"] == 1
    assert res3["fallback_used"] is True and res3["failure_reason"] == "invalid_json_schema"
    assert res3["proposed_setpoint_c"] is None and res3["effective_setpoint_c"] == 21.5
    assert c3.chat.completions.calls == 2

    # Test 4: Persistent timeouts exhaust bounded backoff retries then fall back to CustomRBC.
    sleep_log_4: List[float] = []
    c4 = _MockClient([
        TimeoutError("Simulated timeout 1"),
        TimeoutError("Simulated timeout 2"),
        TimeoutError("Simulated timeout 3"),
    ])
    agent4 = LowAutonomyLLMAgent(client=c4, sleep_fn=sleep_log_4.append)
    res4 = agent4.propose_setpoint(sample_state, sample_forecast)
    assert res4["fallback_used"] is True and res4["failure_reason"] == "api_timeout"
    assert res4["proposed_setpoint_c"] is None and res4["effective_setpoint_c"] == 21.5
    assert res4["api_retries"] == 2 and res4["reflection_retries"] == 0
    assert sleep_log_4 == [1.5, 3.0] and c4.chat.completions.calls == 3

    # Test 5: Transient HTTP 503 recovers on backoff retry with zero fallback.
    class _MockHTTP503Error(Exception):
        status_code = 503

    sleep_log_5: List[float] = []
    c5 = _MockClient([
        _MockHTTP503Error("HTTP 503 Service Unavailable"),
        _MockResponse('{"reasoning": "Recovered after transient 503; holding 21.5 C.", "setpoint_c": 21.5}', 110, 28),
    ])
    agent5 = LowAutonomyLLMAgent(client=c5, sleep_fn=sleep_log_5.append)
    res5 = agent5.propose_setpoint(sample_state, sample_forecast)
    assert res5["fallback_used"] is False and res5["failure_reason"] is None
    assert res5["proposed_setpoint_c"] == 21.5 and res5["api_retries"] == 1
    assert res5["reflection_retries"] == 0 and sleep_log_5 == [1.5]
    assert c5.chat.completions.calls == 2

    # Test 6: Persistent HTTP 503 responses exhaust bounded retries then fall back to CustomRBC.
    sleep_log_6: List[float] = []
    c6 = _MockClient([
        _MockHTTP503Error("HTTP 503 Service Unavailable"),
        _MockHTTP503Error("HTTP 503 Service Unavailable"),
        _MockHTTP503Error("HTTP 503 Service Unavailable"),
    ])
    agent6 = LowAutonomyLLMAgent(client=c6, sleep_fn=sleep_log_6.append)
    res6 = agent6.propose_setpoint(sample_state, sample_forecast)
    assert res6["fallback_used"] is True and res6["failure_reason"] == "api_error"
    assert res6["proposed_setpoint_c"] is None and res6["effective_setpoint_c"] == 21.5
    assert res6["api_retries"] == 2 and res6["reflection_retries"] == 0
    assert sleep_log_6 == [1.5, 3.0] and c6.chat.completions.calls == 3

    print("[PASS] controllers/llm_agent.py offline unit tests passed (valid, 1-retry, 503 recovery, 503 fallback, timeout backoff).")
