# Strictly guarded three-tool HVAC interface exposing read-only telemetry, forecasts, and Guardrails-to-PI actuation.

from __future__ import annotations  # Enables deferred evaluation of type annotations across toolbox methods.

import math  # Validates finite electricity tariff values before threshold comparisons.
from typing import Any, Dict, List, Optional  # Provides static type hints for tool schemas and step results.

from controllers.guardrails import SafetyGuardrails  # Enforces the shared 4-layer safety filter before actuation.
from controllers.pi_controller import PIController  # Translates approved setpoints into heat pump modulation u.
from controllers.rbc import CustomRBC  # Provides deterministic Layer 4 fallback inside the shared guardrails.
from harness.boptest_client import (  # Imports BOPTEST client, forecast channels, and telemetry normalization helpers.
    BOPTESTClient,  # Communicates with the local Docker BOPTEST server for forecasts and stepping.
    DEFAULT_FORECAST_CONTEXT_POINTS,  # Standard weather, occupancy, and comfort bound forecast point names.
    kelvin_to_celsius,  # Converts Kelvin temperature forecast series to degrees Celsius.
    parse_state,  # Normalizes raw BOPTEST measurements into Celsius, Watts, and tariff fields.
)

STEP_SECONDS = 900
DEFAULT_HIGH_PRICE_THRESHOLD = 0.2720
DEFAULT_PEAK_POWER_LIMIT_W = 3300.0


# Strict three-tool wrapper around BOPTESTClient, SafetyGuardrails, and PIController preventing raw actuator access.
class HVACToolbox:
    ALLOWED_TOOLS = ("get_zone_state", "get_forecast_and_price", "apply_setpoint")

    # Initializes the BOPTEST client wrapper, shared safety guardrails, inner PI loop, and deterministic RBC fallback.
    def __init__(
        self,
        client: BOPTESTClient,
        initial_obs: Dict[str, Any],
        *,
        step_seconds: int = STEP_SECONDS,
        price_threshold: float = DEFAULT_HIGH_PRICE_THRESHOLD,
        peak_power_limit_w: float = DEFAULT_PEAK_POWER_LIMIT_W,
        guardrails: Optional[SafetyGuardrails] = None,
        pi_controller: Optional[PIController] = None,
        fallback_rbc: Optional[CustomRBC] = None,
    ) -> None:
        self._client = client
        self._current_obs: Dict[str, Any] = dict(initial_obs)
        self.step_seconds = int(step_seconds)
        self.price_threshold = float(price_threshold)
        self.peak_power_limit_w = float(peak_power_limit_w)

        # Shared supervisory safety and inner-loop PI stack with deterministic CustomRBC fallback.
        self._rbc = fallback_rbc if fallback_rbc is not None else CustomRBC(
            occupied_base_c=21.0,
            comfort_margin_c=0.5,
            unoccupied_setpoint_c=19.5,
            enable_price_setback=True,
            high_price_setback_c=1.0,
            high_price_threshold=self.price_threshold,
        )
        self._guardrails = guardrails if guardrails is not None else SafetyGuardrails(
            peak_power_limit_w=self.peak_power_limit_w,
            fallback_rbc=self._rbc,
        )
        self._pi = pi_controller if pi_controller is not None else PIController(
            kp=0.5,
            ki=0.0001,
            dt_seconds=self.step_seconds,
        )
        self._prev_safe_setpoint: Optional[float] = None
        self._last_state: Optional[Dict[str, Any]] = None

    @property
    # Returns the most recent guardrail-approved setpoint in Celsius, or None before step 1.
    def prev_safe_setpoint(self) -> Optional[float]:
        return self._prev_safe_setpoint

    @property
    # Exposes the current inner-loop PI integral state read-only for trajectory logging.
    def pi_integral(self) -> float:
        return float(self._pi.integral)

    # Normalizes raw BOPTEST measurements and current forecast context into the agent telemetry schema.
    def _build_state(self, obs: Dict[str, Any], fc: Optional[Dict[str, List[Any]]]) -> Dict[str, Any]:
        price_point = getattr(self._client, "price_point_name", "PriceElectricPowerHighlyDynamic")
        parsed = parse_state(obs, fc, price_point=price_point)
        curr_price = parsed["price_eur_kwh"]
        is_high_tariff = (
            curr_price is not None
            and math.isfinite(float(curr_price))
            and float(curr_price) >= self.price_threshold
        )
        return {
            "sim_time_s": round(parsed["sim_time_s"], 1),
            "hour_of_day": round(parsed["hour_of_day"], 4),
            "zone_temp_c": round(parsed["zone_temp_c"], 4) if parsed["zone_temp_c"] is not None else None,
            "outdoor_temp_c": round(parsed["outdoor_temp_c"], 3) if parsed["outdoor_temp_c"] is not None else None,
            "heat_pump_power_w": round(parsed["heat_pump_power_w"], 2),
            "fan_power_w": round(parsed["fan_power_w"], 2),
            "pump_power_w": round(parsed["pump_power_w"], 2),
            "total_elec_power_w": round(parsed["total_elec_power_w"], 2),
            "lower_setp_c": round(parsed["lower_setp_c"], 2) if parsed["lower_setp_c"] is not None else None,
            "upper_setp_c": round(parsed["upper_setp_c"], 2) if parsed["upper_setp_c"] is not None else None,
            "occupancy": parsed["occupancy"],
            "occupied": parsed["occupied"],
            "price_eur_kwh": round(curr_price, 5) if curr_price is not None else None,
            "is_high_tariff": bool(is_high_tariff),
            "high_tariff_threshold_eur_kwh": self.price_threshold,
            "peak_power_limit_w": self.peak_power_limit_w,
            "previous_setpoint_c": self._prev_safe_setpoint,
        }

    # Tool 1: returns read-only current zone temperature, outdoor temp, HVAC power, bounds, occupancy, and tariff.
    def get_zone_state(self) -> Dict[str, Any]:
        fc = self._client.get_current_forecast_context(interval=self.step_seconds)
        state = self._build_state(self._current_obs, fc)
        self._last_state = state
        return dict(state)

    # Tool 2: queries BOPTEST /forecast for upcoming outdoor temperature, comfort bounds, occupancy, and tariffs.
    def get_forecast_and_price(self, horizon_hours: float = 6.0) -> Dict[str, Any]:
        horizon_h = max(0.25, float(horizon_hours))
        horizon_s = int(round(horizon_h * 3600.0))
        price_point = getattr(self._client, "price_point_name", "PriceElectricPowerHighlyDynamic")
        points = list(DEFAULT_FORECAST_CONTEXT_POINTS) + [price_point]
        raw_fc = self._client.get_forecast(
            point_names=points,
            horizon=horizon_s,
            interval=self.step_seconds,
        )

        tdry_k = raw_fc.get("TDryBul", []) or []
        occ_list = raw_fc.get("Occupancy[1]", []) or []
        lo_k = raw_fc.get("LowerSetp[1]", []) or []
        hi_k = raw_fc.get("UpperSetp[1]", []) or []
        price_list = raw_fc.get(price_point, []) or []

        n_steps = max(len(tdry_k), len(occ_list), len(lo_k), len(hi_k), len(price_list))
        tdry_c = [round(kelvin_to_celsius(v), 2) for v in tdry_k]
        lo_c = [round(kelvin_to_celsius(v), 2) for v in lo_k]
        hi_c = [round(kelvin_to_celsius(v), 2) for v in hi_k]
        prices = [round(float(v), 5) for v in price_list]
        occupancies = [float(v) for v in occ_list]

        # Summarize upcoming high-tariff windows and occupancy transitions for concise supervisory reasoning.
        high_tariff_indices = [i for i, p in enumerate(prices) if p >= self.price_threshold]
        next_high_tariff_h = (
            round((high_tariff_indices[0] * self.step_seconds) / 3600.0, 2)
            if high_tariff_indices
            else None
        )

        occ_bools = [o > 0.0 for o in occupancies]
        next_occ_change_h: Optional[float] = None
        next_occ_state: Optional[bool] = None
        if occ_bools:
            initial_occ = occ_bools[0]
            for idx in range(1, len(occ_bools)):
                if occ_bools[idx] != initial_occ:
                    next_occ_change_h = round((idx * self.step_seconds) / 3600.0, 2)
                    next_occ_state = occ_bools[idx]
                    break

        # Sample hourly snapshots (+0h through +horizon_h) to keep LLM prompts compact and token-efficient.
        steps_per_hour = max(1, int(round(3600.0 / self.step_seconds)))
        hourly_points: List[Dict[str, Any]] = []
        for idx in range(0, n_steps, steps_per_hour):
            pt_price = prices[idx] if idx < len(prices) else None
            pt_occ = occupancies[idx] if idx < len(occupancies) else None
            hourly_points.append(
                {
                    "offset_hours": round((idx * self.step_seconds) / 3600.0, 2),
                    "outdoor_temp_c": tdry_c[idx] if idx < len(tdry_c) else None,
                    "lower_setp_c": lo_c[idx] if idx < len(lo_c) else None,
                    "upper_setp_c": hi_c[idx] if idx < len(hi_c) else None,
                    "occupancy": pt_occ,
                    "occupied": (pt_occ > 0.0) if pt_occ is not None else None,
                    "price_eur_kwh": pt_price,
                    "is_high_tariff": (pt_price >= self.price_threshold) if pt_price is not None else None,
                }
            )

        summary = {
            "outdoor_temp_min_c": min(tdry_c) if tdry_c else None,
            "outdoor_temp_max_c": max(tdry_c) if tdry_c else None,
            "outdoor_temp_mean_c": round(sum(tdry_c) / len(tdry_c), 2) if tdry_c else None,
            "price_min_eur_kwh": min(prices) if prices else None,
            "price_max_eur_kwh": max(prices) if prices else None,
            "price_mean_eur_kwh": round(sum(prices) / len(prices), 5) if prices else None,
            "high_tariff_steps": len(high_tariff_indices),
            "total_forecast_steps": n_steps,
            "next_high_tariff_in_hours": next_high_tariff_h,
            "upcoming_occupied_steps": sum(1 for o in occ_bools if o),
            "next_occupancy_change_in_hours": next_occ_change_h,
            "next_occupancy_state": next_occ_state,
        }

        return {
            "horizon_hours": horizon_h,
            "step_minutes": round(self.step_seconds / 60.0, 2),
            "high_tariff_threshold_eur_kwh": self.price_threshold,
            "summary": summary,
            "hourly_points": hourly_points,
        }

    # Tool 3: routes a raw setpoint strictly through SafetyGuardrails -> PIController -> BOPTEST /advance.
    def apply_setpoint(
        self,
        raw_setpoint: Any,
        *,
        fallback_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        fc = self._client.get_current_forecast_context(interval=self.step_seconds)
        pre_state = self._build_state(self._current_obs, fc)

        # Validate proposed setpoint through the shared 4-layer safety guardrails with explicit Layer 4 tag.
        gr = self._guardrails.validate(
            raw_setpoint,
            previous_setpoint=self._prev_safe_setpoint,
            current_temp_c=pre_state["zone_temp_c"],
            occupancy=pre_state["occupancy"],
            comfort_min_c=pre_state["lower_setp_c"],
            comfort_max_c=pre_state["upper_setp_c"],
            power_w=pre_state["total_elec_power_w"],
            is_high_tariff=pre_state["is_high_tariff"],
            current_price=pre_state["price_eur_kwh"],
            sim_time_s=pre_state["sim_time_s"],
            fallback_reason=fallback_reason,
        )
        safe_sp = gr["safe_setpoint"]
        self._prev_safe_setpoint = safe_sp

        # Convert guarded setpoint to heat pump modulation u via shared inner PI controller (Kp=0.5, Ki=0.0001).
        u_hp = self._pi.compute(safe_sp, pre_state["zone_temp_c"])

        # Advance BOPTEST strictly via the PI compressor command so the LLM never touches raw actuators.
        next_obs = self._client.advance({"oveHeaPumY_activate": 1, "oveHeaPumY_u": u_hp})
        if next_obs is None:
            return {
                "done": True,
                "pre_state": pre_state,
                "post_state": None,
                "guardrail": gr,
                "u_hp": round(u_hp, 4),
                "integral": round(self._pi.integral, 2),
            }

        self._current_obs = dict(next_obs)
        post_state = self._build_state(self._current_obs, fc)
        self._last_state = post_state

        return {
            "done": False,
            "pre_state": pre_state,
            "post_state": post_state,
            "guardrail": gr,
            "u_hp": round(u_hp, 4),
            "integral": round(self._pi.integral, 2),
        }


if __name__ == "__main__":
    # Mock BOPTEST client enabling offline unit verification without Docker or network calls.
    class _MockBOPTESTClient:
        price_point_name = "PriceElectricPowerHighlyDynamic"

        # Initializes synthetic Day 16 overnight occupied telemetry state.
        def __init__(self) -> None:
            self.sim_time_s = 1382400.0  # Day 16 00:00 (occupied overnight).
            self.zone_temp_k = 273.15 + 20.5
            self.last_advance_payload: Optional[Dict[str, Any]] = None
            self.total_power_hp = 2900.0

        # Returns synthetic single-step weather, occupancy, comfort bound, and high-tariff context.
        def get_current_forecast_context(self, interval: int = 900) -> Dict[str, List[Any]]:
            return {
                "TDryBul": [273.15 + 1.0, 273.15 + 0.8],
                "Occupancy[1]": [5.0, 5.0],
                "LowerSetp[1]": [273.15 + 21.0, 273.15 + 21.0],
                "UpperSetp[1]": [273.15 + 24.0, 273.15 + 24.0],
                self.price_point_name: [0.2800, 0.2750],
            }

        # Returns synthetic multi-step forecast series with an upcoming tariff drop and occupancy exit.
        def get_forecast(self, point_names: List[str], horizon: int = 21600, interval: int = 900) -> Dict[str, List[Any]]:
            n = int(horizon // interval) + 1
            return {
                "TDryBul": [273.15 + 1.0 - 0.05 * i for i in range(n)],
                "Occupancy[1]": [5.0 if i < 16 else 0.0 for i in range(n)],
                "LowerSetp[1]": [273.15 + (21.0 if i < 16 else 15.0) for i in range(n)],
                "UpperSetp[1]": [273.15 + (24.0 if i < 16 else 30.0) for i in range(n)],
                self.price_point_name: [0.2800 if i < 4 else 0.2400 for i in range(n)],
            }

        # Records actuator override payload and advances synthetic zone temperature by one 900-second step.
        def advance(self, u_payload: Dict[str, Any]) -> Dict[str, Any]:
            self.last_advance_payload = dict(u_payload)
            self.sim_time_s += 900.0
            self.zone_temp_k += 0.15 * float(u_payload.get("oveHeaPumY_u", 0.0))
            return {
                "time": self.sim_time_s,
                "reaTZon_y": self.zone_temp_k,
                "weaSta_reaWeaTDryBul_y": 273.15 + 1.0,
                "reaTSetHea_y": 273.15 + 21.0,
                "reaTSetCoo_y": 273.15 + 24.0,
                "reaPHeaPum_y": self.total_power_hp,
                "reaPFan_y": 350.0,
                "reaPPumEmi_y": 150.0,
            }

    mock_client = _MockBOPTESTClient()
    init_obs = {
        "time": 1382400.0,
        "reaTZon_y": 273.15 + 20.5,
        "weaSta_reaWeaTDryBul_y": 273.15 + 1.0,
        "reaTSetHea_y": 273.15 + 21.0,
        "reaTSetCoo_y": 273.15 + 24.0,
        "reaPHeaPum_y": 2900.0,
        "reaPFan_y": 350.0,
        "reaPPumEmi_y": 150.0,
    }
    toolbox = HVACToolbox(mock_client, init_obs)  # type: ignore[arg-type]

    # 1. Verify strictly 3 public tool methods and zero raw actuator override APIs.
    public_methods = [
        name for name in dir(toolbox)
        if not name.startswith("_") and callable(getattr(toolbox, name))
    ]
    assert set(public_methods) == set(HVACToolbox.ALLOWED_TOOLS), f"Unexpected methods: {public_methods}"
    assert not hasattr(toolbox, "advance") and not hasattr(toolbox, "set_compressor")

    # 2. Verify Tool 1 returns normalized zone temp, outdoor temp, total HVAC power, and tariff flag.
    st = toolbox.get_zone_state()
    assert abs(st["zone_temp_c"] - 20.5) < 1e-4
    assert abs(st["outdoor_temp_c"] - 1.0) < 1e-4
    assert abs(st["total_elec_power_w"] - 3400.0) < 1e-4  # 2900 + 350 + 150 W.
    assert st["occupied"] is True and st["lower_setp_c"] == 21.0 and st["is_high_tariff"] is True

    # 3. Verify Tool 2 returns 6-hour forecast summary metrics and 7 hourly snapshots (+0h..+6h).
    fc = toolbox.get_forecast_and_price(horizon_hours=6)
    assert fc["horizon_hours"] == 6.0
    assert fc["summary"]["high_tariff_steps"] == 4
    assert fc["summary"]["next_high_tariff_in_hours"] == 0.0
    assert fc["summary"]["next_occupancy_change_in_hours"] == 4.0
    assert fc["summary"]["next_occupancy_state"] is False
    assert len(fc["hourly_points"]) == 7

    # 4. Verify Tool 3 triggers Layer 4 deterministic CustomRBC fallback on None input.
    step1 = toolbox.apply_setpoint(None)
    assert step1["done"] is False
    assert step1["guardrail"]["used_fallback"] is True
    assert "invalid_schema_rbc_fallback" in step1["guardrail"]["reasons"]
    assert step1["guardrail"]["safe_setpoint"] == 21.0  # Occupied + high tariff -> 21.0 C.
    assert mock_client.last_advance_payload is not None
    assert mock_client.last_advance_payload["oveHeaPumY_activate"] == 1
    assert 0.0 <= mock_client.last_advance_payload["oveHeaPumY_u"] <= 1.0

    # Verify Layer 3 peak demand ramp cap limits upward jump to +0.5 C when power >= 3300 W under high tariff.
    step2 = toolbox.apply_setpoint(23.0)
    assert step2["guardrail"]["safe_setpoint"] == 21.5
    assert "peak_demand_ramp_cap" in step2["guardrail"]["reasons"]

    # Verify distinct Layer 4 fallback tags for explicit API errors and timeouts.
    step3 = toolbox.apply_setpoint(None, fallback_reason="api_error")
    assert step3["guardrail"]["used_fallback"] is True
    assert "api_error_rbc_fallback" in step3["guardrail"]["reasons"]
    step4 = toolbox.apply_setpoint(None, fallback_reason="api_timeout")
    assert step4["guardrail"]["used_fallback"] is True
    assert "api_timeout_rbc_fallback" in step4["guardrail"]["reasons"]

    print("[PASS] harness/tools.py offline unit tests passed (3 guarded tools verified).")
