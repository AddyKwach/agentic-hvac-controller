# Custom forecast-free reactive rule-based supervisory HVAC controller and Layer 4 deterministic fallback for KELVIN.

from __future__ import annotations  # Enables deferred evaluation of type annotations.

from typing import Any, Dict, Optional  # Provides type hints for telemetry arguments and decision payloads.


# Computes transparent residential setpoints from current occupancy and static high-tariff shedding with zero forecasts.
class CustomRBC:
    # Configures occupied targets, unoccupied setback, clock fallback window, and high-tariff shedding thresholds.
    def __init__(
        self,
        occupied_base_c: float = 21.0,
        comfort_margin_c: float = 0.5,
        unoccupied_setpoint_c: float = 19.5,
        unoccupied_start_hour: float = 7.25,
        unoccupied_end_hour: float = 20.0,
        min_safe_setpoint_c: float = 18.0,
        enable_price_setback: bool = True,
        high_price_setback_c: float = 1.0,
        high_price_threshold: float = 0.2720,
    ) -> None:
        self.occupied_base_c = float(occupied_base_c)  # Baseline occupied heating floor (21.0 C).
        self.comfort_margin_c = float(comfort_margin_c)  # Comfort buffer (+0.5 C) held during off-peak occupied hours.
        self.unoccupied_setpoint_c = float(unoccupied_setpoint_c)  # Moderate slab-preserving setback (19.5 C) while away.
        self.unoccupied_start_hour = float(unoccupied_start_hour)  # Clock fallback start of weekday unoccupied window (07:15).
        self.unoccupied_end_hour = float(unoccupied_end_hour)  # Clock fallback end of weekday unoccupied window (20:00).
        self.min_safe_setpoint_c = float(min_safe_setpoint_c)  # Hard minimum floor matching Guardrails Layer 1A (18.0 C).
        self.enable_price_setback = bool(enable_price_setback)  # Enables reactive shedding during high-tariff steps.
        self.high_price_setback_c = float(high_price_setback_c)  # Unoccupied tariff setback magnitude (-1.0 C -> 18.5 C).
        self.high_price_threshold = float(high_price_threshold)  # Static high-tariff cutoff (0.2720 EUR/kWh).

    @staticmethod
    # Resolves local hour-of-day in [0, 24) from explicit hour_of_day or cumulative BOPTEST sim_time_s.
    def resolve_hour(
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
    ) -> float:
        if hour_of_day is not None:
            return float(hour_of_day) % 24.0
        if sim_time_s is not None:
            return (float(sim_time_s) % 86400.0) / 3600.0
        # Defaults to evening occupied comfort (21:00) if no simulation clock is provided.
        return 21.0

    # Returns True when current electricity price meets or exceeds the static high-tariff threshold.
    def is_high_tariff(self, current_price: Optional[float]) -> bool:
        if current_price is None:
            return False
        return float(current_price) >= self.high_price_threshold

    # Determines current occupancy strictly from live telemetry flags, active lower setpoint, or fallback clock.
    def _resolve_occupancy(
        self,
        hour: float,
        occupied: Optional[bool],
        active_lower_setp_c: Optional[float],
    ) -> bool:
        if occupied is not None:
            return bool(occupied)
        if active_lower_setp_c is not None:
            # In bestest_hydronic_heat_pump, LowerSetp[1] is 21 C when occupied vs 15 C when unoccupied.
            return float(active_lower_setp_c) >= self.min_safe_setpoint_c
        # Clock-only residential fallback assumes unoccupied weekday daytime [07:15, 20:00).
        return not (self.unoccupied_start_hour <= hour < self.unoccupied_end_hour)

    # Computes reactive supervisory setpoint (C) along with transparent period and tariff decision metadata.
    def compute_with_details(
        self,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        current_price: Optional[float] = None,
        active_lower_setp_c: Optional[float] = None,
        occupied: Optional[bool] = None,
    ) -> Dict[str, Any]:
        hour = self.resolve_hour(sim_time_s=sim_time_s, hour_of_day=hour_of_day)
        is_occupied = self._resolve_occupancy(
            hour=hour,
            occupied=occupied,
            active_lower_setp_c=active_lower_setp_c,
        )
        high_tariff = self.is_high_tariff(current_price)
        price_setback_applied = self.enable_price_setback and high_tariff

        if is_occupied:
            # Hold active LowerSetp + 0.5 C normally; shed margin down to LowerSetp (21.0 C) under high tariff.
            comfort_floor_c = (
                max(self.min_safe_setpoint_c, float(active_lower_setp_c))
                if active_lower_setp_c is not None
                else self.occupied_base_c
            )
            base_setpoint_c = comfort_floor_c + self.comfort_margin_c
            setpoint_c = comfort_floor_c if price_setback_applied else base_setpoint_c
            mode = "occupied"
        else:
            # Apply moderate unoccupied setback (19.5 C, or 18.5 C under high tariff) floored at 18.0 C.
            floor_c = self.min_safe_setpoint_c
            if active_lower_setp_c is not None:
                floor_c = max(floor_c, float(active_lower_setp_c))
            base_setpoint_c = max(self.unoccupied_setpoint_c, floor_c)
            if price_setback_applied:
                setpoint_c = max(base_setpoint_c - self.high_price_setback_c, floor_c)
            else:
                setpoint_c = base_setpoint_c
            mode = "unoccupied"

        return {
            "setpoint_c": round(setpoint_c, 2),
            "base_setpoint_c": round(base_setpoint_c, 2),
            "hour_of_day": round(hour, 4),
            "period": mode,
            "is_occupied": is_occupied,
            "is_high_tariff": high_tariff,
            "price_setback_applied": price_setback_applied,
        }

    # Returns only the numeric supervisory setpoint (C) prior to SafetyGuardrails filtering.
    def compute(
        self,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        current_price: Optional[float] = None,
        active_lower_setp_c: Optional[float] = None,
        occupied: Optional[bool] = None,
    ) -> float:
        return float(
            self.compute_with_details(
                sim_time_s=sim_time_s,
                hour_of_day=hour_of_day,
                current_price=current_price,
                active_lower_setp_c=active_lower_setp_c,
                occupied=occupied,
            )["setpoint_c"]
        )


if __name__ == "__main__":
    rbc = CustomRBC(
        occupied_base_c=21.0,
        comfort_margin_c=0.5,
        unoccupied_setpoint_c=19.5,
        enable_price_setback=True,
        high_price_setback_c=1.0,
        high_price_threshold=0.2720,
    )

    # Verify occupied normal vs high-tariff shedding never violates active 21.0 C comfort bound.
    assert rbc.compute(hour_of_day=2.0, current_price=0.25, active_lower_setp_c=21.0, occupied=True) == 21.5
    assert rbc.compute(hour_of_day=2.0, current_price=0.2720, active_lower_setp_c=21.0, occupied=True) == 21.0
    # Verify weekend daytime occupancy is honored automatically via live telemetry flags.
    assert rbc.compute(hour_of_day=12.0, current_price=0.25, active_lower_setp_c=21.0, occupied=True) == 21.5
    assert rbc.compute(hour_of_day=12.0, current_price=0.29, active_lower_setp_c=21.0, occupied=True) == 21.0

    # Verify unoccupied daytime normal (19.5 C) vs high-tariff setback (18.5 C) stays above 18.0 C floor.
    assert rbc.compute(hour_of_day=10.0, current_price=0.25, active_lower_setp_c=15.0, occupied=False) == 19.5
    assert rbc.compute(hour_of_day=10.0, current_price=0.2744, active_lower_setp_c=15.0, occupied=False) == 18.5

    # Verify clock-only fallback matches residential occupied/unoccupied boundaries at 07:15 and 20:00.
    assert rbc.compute(hour_of_day=7.00, current_price=0.25) == 21.5
    assert rbc.compute(hour_of_day=7.25, current_price=0.25) == 19.5
    assert rbc.compute(hour_of_day=19.75, current_price=0.25) == 19.5
    assert rbc.compute(hour_of_day=20.00, current_price=0.25) == 21.5

    # Verify multi-day sim_time_s modulo rollover maps peak_heat_day start cleanly to 00:00 and +10h.
    assert rbc.compute(sim_time_s=1382400.0, current_price=0.25) == 21.5
    assert rbc.compute(sim_time_s=1382400.0 + 10 * 3600.0, current_price=0.25) == 19.5

    # Verify disabling price setback keeps full comfort margin even during high tariffs.
    rbc_no_price = CustomRBC(enable_price_setback=False, high_price_threshold=0.2720)
    assert rbc_no_price.compute(hour_of_day=12.0, current_price=0.40, active_lower_setp_c=21.0, occupied=True) == 21.5

    print("[PASS] rbc.py self-tests passed.")
