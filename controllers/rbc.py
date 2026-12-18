"""Custom Transparent Rule-Based Controller (RBC) for residential HVAC.

Strictly reactive and forecast-free supervisory controller designed for the
residential `bestest_hydronic_heat_pump` test case (occupied overnight/weekends
with LowerSetp[1]=21.0 °C, unoccupied weekday daytime with LowerSetp[1]=15.0 °C):

  - Occupied (active comfort band): tracks `active_lower_setp_c + comfort_margin_c`
    (21.5 °C) under normal tariffs, and sheds the margin down to `active_lower_setp_c`
    (21.0 °C) when `current_price >= high_price_threshold` (never violating active
    LowerSetp comfort bounds).
  - Unoccupied: holds a moderate slab-preserving setback (`unoccupied_setpoint_c`,
    19.5 °C) under normal tariffs and sheds by `high_price_setback_c` (-1.0 °C ->
    18.5 °C) under high tariffs, always floored above `min_safe_setpoint_c` (18.0 °C).
  - Clock-only fallback (when `occupied` / `active_lower_setp_c` are omitted):
    uses the residential weekday profile (unoccupied 07:15–19:45, occupied otherwise).

Also serves as the deterministic Layer 4 fallback for SafetyGuardrails.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class CustomRBC:
    """Strictly forecast-free residential reactive RBC with static high-tariff shedding."""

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
        self.occupied_base_c = float(occupied_base_c)
        self.comfort_margin_c = float(comfort_margin_c)
        self.unoccupied_setpoint_c = float(unoccupied_setpoint_c)
        self.unoccupied_start_hour = float(unoccupied_start_hour)
        self.unoccupied_end_hour = float(unoccupied_end_hour)
        self.min_safe_setpoint_c = float(min_safe_setpoint_c)
        self.enable_price_setback = bool(enable_price_setback)
        self.high_price_setback_c = float(high_price_setback_c)
        self.high_price_threshold = float(high_price_threshold)

    @staticmethod
    def resolve_hour(
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
    ) -> float:
        """Resolve local hour-of-day in [0, 24) from hour_of_day or sim_time_s."""
        if hour_of_day is not None:
            return float(hour_of_day) % 24.0
        if sim_time_s is not None:
            return (float(sim_time_s) % 86400.0) / 3600.0
        # Safe residential fallback (occupied comfort) if no clock is supplied
        return 21.0

    def is_high_tariff(self, current_price: Optional[float]) -> bool:
        """Return True when current electricity price meets or exceeds static threshold."""
        if current_price is None:
            return False
        return float(current_price) >= self.high_price_threshold

    def _resolve_occupancy(
        self,
        hour: float,
        occupied: Optional[bool],
        active_lower_setp_c: Optional[float],
    ) -> bool:
        """Determine current occupancy strictly from current-step telemetry or clock."""
        if occupied is not None:
            return bool(occupied)
        if active_lower_setp_c is not None:
            # In bestest_hydronic_heat_pump, LowerSetp[1] is 21°C occupied vs 15°C unoccupied
            return float(active_lower_setp_c) >= self.min_safe_setpoint_c
        # Clock-only residential fallback: unoccupied weekday daytime [07:15, 20:00)
        return not (self.unoccupied_start_hour <= hour < self.unoccupied_end_hour)

    def compute_with_details(
        self,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        current_price: Optional[float] = None,
        active_lower_setp_c: Optional[float] = None,
        occupied: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute reactive supervisory setpoint (°C) with transparent decision metadata."""
        hour = self.resolve_hour(sim_time_s=sim_time_s, hour_of_day=hour_of_day)
        is_occupied = self._resolve_occupancy(
            hour=hour,
            occupied=occupied,
            active_lower_setp_c=active_lower_setp_c,
        )
        high_tariff = self.is_high_tariff(current_price)
        price_setback_applied = self.enable_price_setback and high_tariff

        if is_occupied:
            # Track active LowerSetp (21.0°C) + small comfort margin under normal tariffs;
            # shed the margin right down to active LowerSetp under high tariffs.
            comfort_floor_c = (
                max(self.min_safe_setpoint_c, float(active_lower_setp_c))
                if active_lower_setp_c is not None
                else self.occupied_base_c
            )
            base_setpoint_c = comfort_floor_c + self.comfort_margin_c
            setpoint_c = comfort_floor_c if price_setback_applied else base_setpoint_c
            mode = "occupied"
        else:
            # Moderate slab-preserving setback while away, floored at min_safe_setpoint_c
            # (18.0°C) and active_lower_setp_c so guardrails never see artificial clamps.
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

    def compute(
        self,
        sim_time_s: Optional[float] = None,
        hour_of_day: Optional[float] = None,
        current_price: Optional[float] = None,
        active_lower_setp_c: Optional[float] = None,
        occupied: Optional[bool] = None,
    ) -> float:
        """Return raw supervisory setpoint (°C) before SafetyGuardrails."""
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

    # 1. Occupied normal vs high-tariff shedding (never drops below active LowerSetp = 21.0°C)
    assert rbc.compute(hour_of_day=2.0, current_price=0.25, active_lower_setp_c=21.0, occupied=True) == 21.5
    assert rbc.compute(hour_of_day=2.0, current_price=0.2720, active_lower_setp_c=21.0, occupied=True) == 21.0
    # Weekend daytime occupied (handled automatically via current telemetry, not clock)
    assert rbc.compute(hour_of_day=12.0, current_price=0.25, active_lower_setp_c=21.0, occupied=True) == 21.5
    assert rbc.compute(hour_of_day=12.0, current_price=0.29, active_lower_setp_c=21.0, occupied=True) == 21.0

    # 2. Unoccupied daytime normal vs high-tariff setback (stays >= 18.0°C hard floor)
    assert rbc.compute(hour_of_day=10.0, current_price=0.25, active_lower_setp_c=15.0, occupied=False) == 19.5
    assert rbc.compute(hour_of_day=10.0, current_price=0.2744, active_lower_setp_c=15.0, occupied=False) == 18.5

    # 3. Clock-only fallback (matches residential schedule: occupied 00:00-07:00 & 20:00-24:00)
    assert rbc.compute(hour_of_day=7.00, current_price=0.25) == 21.5
    assert rbc.compute(hour_of_day=7.25, current_price=0.25) == 19.5
    assert rbc.compute(hour_of_day=19.75, current_price=0.25) == 19.5
    assert rbc.compute(hour_of_day=20.00, current_price=0.25) == 21.5

    # 4. Multi-day sim_time_s rollover (peak_heat_day t=1382400 s -> 00:00 occupied, +10h -> 10:00 unoccupied)
    assert rbc.compute(sim_time_s=1382400.0, current_price=0.25) == 21.5
    assert rbc.compute(sim_time_s=1382400.0 + 10 * 3600.0, current_price=0.25) == 19.5

    # 5. Disabled price setback mode
    rbc_no_price = CustomRBC(enable_price_setback=False, high_price_threshold=0.2720)
    assert rbc_no_price.compute(hour_of_day=12.0, current_price=0.40, active_lower_setp_c=21.0, occupied=True) == 21.5

    print("[PASS] rbc.py self-tests passed.")
