"""Hardened 4-Layer Safety Guardrails for supervisory HVAC setpoint control.

All custom supervisory controllers (Custom RBC, RC MPC, Guardrailed LLM Agent)
must route proposed setpoints through this module before the inner PI loop:

  0. Input Sensor Sanity Check: Rejects NaN/Inf/non-physical zone temperatures
     and falls back deterministically to Custom RBC.
  4. Layer 4 (Schema & Finite Validation): Rejects malformed/non-finite raw
     setpoints and falls back deterministically to Custom RBC.
  1. Layer 1 (Thermal, Dynamic Occupancy Comfort & Ramp): Enforces hard
     thermal limits [18.0, 26.0] °C, active occupancy comfort bounds
     (LowerSetp[1]/UpperSetp[1] or reaTSetHea_y/reaTSetCoo_y), and ±2.0 °C/step
     max ramp rate.
  3. Layer 3 (Electrical Peak Demand): During high tariffs with total HVAC
     electrical power (`total_elec_power_w = reaPHeaPum_y + reaPFan_y + reaPPumEmi_y`)
     >= peak_power_limit_w (default 3300.0 W, ~90% of observed 3655 W peak),
     caps upward setpoint ramps to +0.5 °C/step.
  2. Layer 2 (Equipment Anti-Chatter): Enforces a 0.15 °C deadband hold and a
     direction-reversal dwell timer to prevent compressor short-cycling.
     Priority rule: Layer 1 hard thermal and active occupancy comfort bounds
     always override Layer 2 holds and reset the dwell state on forced comfort
     transitions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from controllers.rbc import CustomRBC


def _parse_finite_float(value: Any) -> Optional[float]:
    """Parse a finite real float, explicitly rejecting None, bool, NaN, and Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _resolve_layer4_reason(fallback_reason: Optional[str]) -> str:
    """Map an explicit failure cause to its exact Layer 4 guardrail fallback tag."""
    if fallback_reason in ("api_timeout", "api_timeout_rbc_fallback"):
        return "api_timeout_rbc_fallback"
    if fallback_reason in ("api_error", "api_error_rbc_fallback"):
        return "api_error_rbc_fallback"
    return "invalid_schema_rbc_fallback"


class SafetyGuardrails:
    """Stateful multi-layer supervisory safety filter."""

    def __init__(
        self,
        min_temp_c: float = 18.0,
        max_temp_c: float = 26.0,
        max_delta_c: float = 2.0,
        deadband_c: float = 0.15,
        min_reversal_dwell_steps: int = 2,
        peak_power_limit_w: float = 3300.0,
        peak_max_ramp_up_c: float = 0.5,
        sensor_min_c: float = -20.0,
        sensor_max_c: float = 60.0,
        fallback_rbc: Optional[CustomRBC] = None,
    ) -> None:
        self.min_temp_c = float(min_temp_c)
        self.max_temp_c = float(max_temp_c)
        self.max_delta_c = float(max_delta_c)
        self.deadband_c = float(deadband_c)
        self.min_reversal_dwell_steps = int(min_reversal_dwell_steps)
        self.peak_power_limit_w = float(peak_power_limit_w)
        self.peak_max_ramp_up_c = float(peak_max_ramp_up_c)
        self.sensor_min_c = float(sensor_min_c)
        self.sensor_max_c = float(sensor_max_c)
        self.fallback_rbc = fallback_rbc if fallback_rbc is not None else CustomRBC()

        # Internal anti-chatter dwell state (call reset() between episodes)
        self._last_direction: int = 0  # -1 (down), 0 (none), +1 (up)
        self._steps_since_change: int = 0

    def reset(self) -> None:
        """Reset anti-chatter dwell state between simulation runs."""
        self._last_direction = 0
        self._steps_since_change = 0

    def _reset_dwell(self) -> None:
        """Clear reversal history after a Layer 1 forced comfort transition."""
        self._last_direction = 0
        self._steps_since_change = 0

    def _compute_fallback(
        self,
        fallback_setpoint: Any = None,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        current_price: Optional[float] = None,
        active_lower_setp_c: Optional[float] = None,
        occupied: Optional[bool] = None,
    ) -> float:
        """Return deterministic Custom RBC fallback setpoint."""
        parsed_fb = _parse_finite_float(fallback_setpoint)
        if parsed_fb is not None:
            return parsed_fb
        return self.fallback_rbc.compute(
            sim_time_s=sim_time_s,
            hour_of_day=hour_of_day,
            current_price=current_price,
            active_lower_setp_c=active_lower_setp_c,
            occupied=occupied,
        )

    def validate(
        self,
        raw_setpoint: Any,
        previous_setpoint: Optional[float] = None,
        *,
        current_temp_c: Any = None,
        occupied: Optional[bool] = None,
        occupancy: Optional[float] = None,
        comfort_min_c: Optional[float] = None,
        comfort_max_c: Optional[float] = None,
        power_w: Any = None,
        is_high_tariff: bool = False,
        current_price: Optional[float] = None,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        fallback_setpoint: Any = None,
        fallback_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and filter a proposed supervisory setpoint through all layers."""
        reasons: List[str] = []
        used_fallback = False

        # --- Step 0: Input Sensor Sanity Check ---
        # Reject corrupt/non-physical zone temperature readings before trusting
        # closed-loop supervisory decisions (e.g., LLM or MPC reacting to NaN/999°C).
        sensor_corrupt = False
        if current_temp_c is not None:
            parsed_temp = _parse_finite_float(current_temp_c)
            if (
                parsed_temp is None
                or parsed_temp < self.sensor_min_c
                or parsed_temp > self.sensor_max_c
            ):
                sensor_corrupt = True
                used_fallback = True
                reasons.append("sensor_sanity_fallback")

        # Validate optional power sensor defensively (never crash on corrupt telemetry)
        valid_power_w: Optional[float] = None
        if power_w is not None:
            parsed_power = _parse_finite_float(power_w)
            if parsed_power is None or parsed_power < 0.0:
                reasons.append("invalid_power_reading")
            else:
                valid_power_w = parsed_power

        # Resolve occupancy early so Layer 4 fallback & Layer 1 share identical occupancy state
        resolved_occupied: Optional[bool] = None
        if occupied is not None:
            resolved_occupied = bool(occupied)
        elif occupancy is not None:
            parsed_occ = _parse_finite_float(occupancy)
            resolved_occupied = parsed_occ is not None and parsed_occ > 0.0

        # Layer 4: validate finite float or fall back deterministically to CustomRBC
        parsed_raw = _parse_finite_float(raw_setpoint)
        if parsed_raw is None:
            used_fallback = True
            reasons.append(_resolve_layer4_reason(fallback_reason))
            safe_temp = self._compute_fallback(
                fallback_setpoint=fallback_setpoint,
                sim_time_s=sim_time_s,
                hour_of_day=hour_of_day,
                current_price=current_price,
                active_lower_setp_c=comfort_min_c,
                occupied=resolved_occupied,
            )
        elif sensor_corrupt:
            # Sensor failure overrides any controller proposal with deterministic RBC
            safe_temp = self._compute_fallback(
                fallback_setpoint=fallback_setpoint,
                sim_time_s=sim_time_s,
                hour_of_day=hour_of_day,
                current_price=current_price,
                active_lower_setp_c=comfort_min_c,
                occupied=resolved_occupied,
            )
        else:
            safe_temp = parsed_raw

        prev_sp = _parse_finite_float(previous_setpoint)

        # --- Layer 1A: Hard Thermal Limits [18.0, 26.0] °C ---
        if safe_temp < self.min_temp_c:
            safe_temp = self.min_temp_c
            reasons.append("below_min_bound")
        elif safe_temp > self.max_temp_c:
            safe_temp = self.max_temp_c
            reasons.append("above_max_bound")

        # --- Layer 1B: Active Occupancy Comfort Bounds ---
        # Determine active occupancy from explicit bool or numeric occupant count.
        is_occupied = False
        if occupied is not None:
            is_occupied = bool(occupied)
        elif occupancy is not None:
            parsed_occ = _parse_finite_float(occupancy)
            is_occupied = parsed_occ is not None and parsed_occ > 0.0

        eff_min = self.min_temp_c
        eff_max = self.max_temp_c
        if is_occupied:
            c_min = _parse_finite_float(comfort_min_c)
            c_max = _parse_finite_float(comfort_max_c)
            if c_min is not None:
                eff_min = max(self.min_temp_c, min(self.max_temp_c, c_min))
            if c_max is not None:
                eff_max = min(self.max_temp_c, max(self.min_temp_c, c_max))
            if eff_min > eff_max:
                # Guard against inverted external bounds by keeping hard envelope valid
                eff_max = eff_min

            if safe_temp < eff_min:
                safe_temp = eff_min
                reasons.append("below_occupancy_comfort_bound")
            elif safe_temp > eff_max:
                safe_temp = eff_max
                reasons.append("above_occupancy_comfort_bound")

        # --- Layer 1C: Step Ramp Limit (±2.0 °C/step) ---
        if prev_sp is not None:
            delta = safe_temp - prev_sp
            if delta > self.max_delta_c:
                safe_temp = prev_sp + self.max_delta_c
                reasons.append("exceeded_max_ramp_up")
            elif delta < -self.max_delta_c:
                safe_temp = prev_sp - self.max_delta_c
                reasons.append("exceeded_max_ramp_down")

        # --- Layer 3: Electrical Peak Demand Upward Ramp Cap ---
        # Executed before Layer 2 anti-chatter so a peak-capped delta is also
        # evaluated cleanly against deadband/dwell constraints.
        if (
            prev_sp is not None
            and is_high_tariff
            and valid_power_w is not None
            and valid_power_w >= self.peak_power_limit_w
        ):
            if (safe_temp - prev_sp) > self.peak_max_ramp_up_c + 1e-9:
                safe_temp = prev_sp + self.peak_max_ramp_up_c
                reasons.append("peak_demand_ramp_cap")

        # --- Layer 2: Equipment Anti-Chatter (Deadband + Reversal Dwell Timer) ---
        # Priority rule: If previous_setpoint violates Layer 1 hard thermal or
        # active occupancy comfort bounds, Layer 1 overrides Layer 2 holds and
        # resets the dwell state when forcing the comfort transition.
        if prev_sp is not None:
            prev_violates_layer1 = (
                prev_sp < eff_min - 1e-9 or prev_sp > eff_max + 1e-9
            )
            delta = safe_temp - prev_sp

            if prev_violates_layer1:
                if abs(delta) > 1e-9:
                    self._reset_dwell()
            else:
                steps_elapsed = self._steps_since_change + 1
                if abs(delta) < self.deadband_c - 1e-9:
                    if abs(delta) > 1e-9:
                        reasons.append("anti_chatter_deadband_hold")
                    safe_temp = prev_sp
                    self._steps_since_change = steps_elapsed
                else:
                    new_dir = 1 if delta > 0.0 else -1
                    is_reversal = (
                        self._last_direction != 0 and new_dir == -self._last_direction
                    )
                    if is_reversal and steps_elapsed < self.min_reversal_dwell_steps:
                        safe_temp = prev_sp
                        reasons.append("anti_chatter_reversal_dwell")
                        self._steps_since_change = steps_elapsed
                    else:
                        self._last_direction = new_dir
                        self._steps_since_change = 0

        final_sp = round(safe_temp, 2)
        was_clamped = len(reasons) > 0 or (
            parsed_raw is not None and abs(final_sp - round(parsed_raw, 2)) > 1e-9
        )

        return {
            "raw_setpoint": raw_setpoint,
            "safe_setpoint": final_sp,
            "was_clamped": was_clamped,
            "used_fallback": used_fallback,
            "reasons": reasons,
        }


if __name__ == "__main__":
    # Comprehensive unit test suite covering sensor sanity + Layers 1, 2, 3, 4 & priority rules
    rbc = CustomRBC(occupied_base_c=21.0, comfort_margin_c=0.5, unoccupied_setpoint_c=19.5, high_price_threshold=0.2720)
    g = SafetyGuardrails(
        min_temp_c=18.0,
        max_temp_c=26.0,
        max_delta_c=2.0,
        deadband_c=0.15,
        min_reversal_dwell_steps=2,
        peak_power_limit_w=3300.0,
        peak_max_ramp_up_c=0.5,
        fallback_rbc=rbc,
    )

    # 1. Normal valid move within all bounds
    r1 = g.validate(21.5, previous_setpoint=21.0, current_temp_c=20.8)
    assert r1["safe_setpoint"] == 21.5 and not r1["was_clamped"] and not r1["used_fallback"]

    # 2. Layer 4 schema / finite failures (None, bool, string, NaN, Inf) -> deterministic RBC fallback
    for bad_val in [None, True, False, "hot", float("nan"), float("inf"), float("-inf")]:
        g.reset()
        r_bad = g.validate(bad_val, hour_of_day=22.0, current_price=0.20, current_temp_c=20.5)
        assert r_bad["used_fallback"] is True
        assert "invalid_schema_rbc_fallback" in r_bad["reasons"]
        assert r_bad["safe_setpoint"] == 21.5

    # Verify explicit API error and timeout Layer 4 fallback tags
    g.reset()
    r_api_err = g.validate(None, hour_of_day=22.0, current_price=0.20, current_temp_c=20.5, fallback_reason="api_error")
    assert r_api_err["used_fallback"] is True and "api_error_rbc_fallback" in r_api_err["reasons"]
    g.reset()
    r_api_to = g.validate(None, hour_of_day=22.0, current_price=0.20, current_temp_c=20.5, fallback_reason="api_timeout")
    assert r_api_to["used_fallback"] is True and "api_timeout_rbc_fallback" in r_api_to["reasons"]

    # 3. Input sensor sanity check (NaN, Inf, bool, -50°C, 95°C) -> deterministic RBC fallback
    for bad_temp in [float("nan"), float("inf"), True, -50.0, 95.0]:
        g.reset()
        r_sens = g.validate(23.0, current_temp_c=bad_temp, hour_of_day=22.0, current_price=0.20)
        assert r_sens["used_fallback"] is True
        assert "sensor_sanity_fallback" in r_sens["reasons"]
        assert r_sens["safe_setpoint"] == 21.5

    # 4. Layer 1 hard bounds + ±2.0 °C step ramp
    g.reset()
    r_hot = g.validate(35.0, previous_setpoint=21.0, current_temp_c=21.0)
    assert r_hot["safe_setpoint"] == 23.0
    assert "above_max_bound" in r_hot["reasons"] and "exceeded_max_ramp_up" in r_hot["reasons"]

    g.reset()
    r_cold = g.validate(12.0, previous_setpoint=22.0, current_temp_c=21.0)
    assert r_cold["safe_setpoint"] == 20.0
    assert "below_min_bound" in r_cold["reasons"] and "exceeded_max_ramp_down" in r_cold["reasons"]

    # 5. Layer 1 dynamic occupancy comfort bounds (occupied vs unoccupied)
    g.reset()
    r_occ = g.validate(
        18.5,
        previous_setpoint=21.0,
        current_temp_c=21.0,
        occupancy=5.0,
        comfort_min_c=21.0,
        comfort_max_c=24.0,
    )
    assert r_occ["safe_setpoint"] == 21.0 and "below_occupancy_comfort_bound" in r_occ["reasons"]

    g.reset()
    r_unocc = g.validate(
        19.0,
        previous_setpoint=20.0,
        current_temp_c=20.0,
        occupancy=0.0,
        comfort_min_c=21.0,
        comfort_max_c=24.0,
    )
    assert r_unocc["safe_setpoint"] == 19.0 and not r_unocc["was_clamped"]

    # 6. Layer 2 anti-chatter deadband (0.15 °C hold)
    g.reset()
    r_db = g.validate(21.10, previous_setpoint=21.0, current_temp_c=21.0)
    assert r_db["safe_setpoint"] == 21.0 and "anti_chatter_deadband_hold" in r_db["reasons"]

    # 7. Layer 2 direction-reversal dwell timer (min_reversal_dwell_steps=2)
    g.reset()
    s1 = g.validate(22.0, previous_setpoint=21.0, current_temp_c=21.0)  # Up (+1.0) accepted
    assert s1["safe_setpoint"] == 22.0
    s2 = g.validate(21.0, previous_setpoint=22.0, current_temp_c=21.5)  # 1 step later: reversal blocked
    assert s2["safe_setpoint"] == 22.0 and "anti_chatter_reversal_dwell" in s2["reasons"]
    s3 = g.validate(21.0, previous_setpoint=22.0, current_temp_c=21.5)  # 2 steps later: reversal allowed
    assert s3["safe_setpoint"] == 21.0 and "anti_chatter_reversal_dwell" not in s3["reasons"]

    # 8. Priority rule: Layer 1 active occupancy comfort overrides Layer 2 dwell AND resets dwell state
    g.reset()
    _ = g.validate(20.0, previous_setpoint=21.0, current_temp_c=20.5, occupancy=0.0)  # Down (-1.0) sets dir=-1
    # Immediately next step (1 step later), occupancy turns ON requiring >= 21.0°C (upward reversal!)
    s_comfort = g.validate(
        21.0,
        previous_setpoint=20.0,
        current_temp_c=20.2,
        occupancy=5.0,
        comfort_min_c=21.0,
        comfort_max_c=24.0,
    )
    assert s_comfort["safe_setpoint"] == 21.0
    assert "anti_chatter_reversal_dwell" not in s_comfort["reasons"]
    assert g._last_direction == 0 and g._steps_since_change == 0
    # Because dwell state was reset on forced comfort transition, an immediate move in either direction is allowed
    s_after = g.validate(
        22.0,
        previous_setpoint=21.0,
        current_temp_c=20.8,
        occupancy=5.0,
        comfort_min_c=21.0,
        comfort_max_c=24.0,
    )
    assert s_after["safe_setpoint"] == 22.0 and not s_after["was_clamped"]

    # 9. Layer 3 electrical peak demand ramp cap (total_elec_power_w >= 3300 W during high tariff)
    g.reset()
    r_peak = g.validate(
        22.5,
        previous_setpoint=21.0,
        current_temp_c=20.5,
        power_w=3400.0,
        is_high_tariff=True,
    )
    assert r_peak["safe_setpoint"] == 21.5 and "peak_demand_ramp_cap" in r_peak["reasons"]

    g.reset()
    r_low_tariff = g.validate(
        22.5,
        previous_setpoint=21.0,
        current_temp_c=20.5,
        power_w=3400.0,
        is_high_tariff=False,
    )
    assert r_low_tariff["safe_setpoint"] == 22.5 and "peak_demand_ramp_cap" not in r_low_tariff["reasons"]

    g.reset()
    r_low_power = g.validate(
        22.5,
        previous_setpoint=21.0,
        current_temp_c=20.5,
        power_w=3100.0,
        is_high_tariff=True,
    )
    assert r_low_power["safe_setpoint"] == 22.5 and "peak_demand_ramp_cap" not in r_low_power["reasons"]

    print("[PASS] guardrails.py unit test suite passed (all layers & edge cases).")
