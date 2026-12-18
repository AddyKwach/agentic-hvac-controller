"""Discrete inner-loop PI controller for heat pump compressor modulation.

Shared across all custom supervisory controllers (Custom RBC, RC MPC, and
Guardrailed LLM Agent) to translate a safe zone temperature setpoint (°C) into
the BOPTEST compressor modulating signal `oveHeaPumY_u` in [0.0, 1.0].
"""

from __future__ import annotations

from typing import Optional


class PIController:
    """Discrete PI controller with full-authority cap and conditional anti-windup.

    Setting `i_max = u_max / ki` (10,000 for u_max=1.0, ki=0.0001) grants the
    integrator full actuator authority so steady-state heating loads above 50%
    capacity converge with zero steady-state tracking offset. Conditional
    saturation clamping halts integration whenever the actuator is already
    saturated in the same direction as the tracking error, preventing windup
    overshoot during cold starts or warm periods.
    """

    def __init__(
        self,
        kp: float = 0.5,
        ki: float = 0.0001,
        dt_seconds: float = 900.0,
        u_min: float = 0.0,
        u_max: float = 1.0,
        i_max: Optional[float] = None,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.dt_seconds = float(dt_seconds)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        # Full-authority anti-windup ceiling: I_max = u_max / K_i (= 10000.0 by default)
        if i_max is not None:
            self.i_max = float(i_max)
        elif self.ki > 0.0:
            self.i_max = self.u_max / self.ki
        else:
            self.i_max = 0.0
        self.integral = 0.0

    def reset(self) -> None:
        """Reset accumulated integral state between episodes."""
        self.integral = 0.0

    def compute(self, setpoint_c: float, current_temp_c: float) -> float:
        """Compute bounded compressor modulation u in [u_min, u_max]."""
        error = float(setpoint_c) - float(current_temp_c)

        # Tentative integral update bounded by full-authority ceiling [-i_max, +i_max]
        candidate_integral = self.integral + (error * self.dt_seconds)
        candidate_integral = max(-self.i_max, min(self.i_max, candidate_integral))
        candidate_u = (self.kp * error) + (self.ki * candidate_integral)

        # Conditional saturation clamping: freeze integrator if output is saturated
        # and the current error would push the actuator further into saturation.
        saturating_high = candidate_u > self.u_max and error > 0.0
        saturating_low = candidate_u < self.u_min and error < 0.0
        if not (saturating_high or saturating_low):
            self.integral = candidate_integral

        raw_u = (self.kp * error) + (self.ki * self.integral)
        return max(self.u_min, min(self.u_max, raw_u))


if __name__ == "__main__":
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=900.0)
    assert pi.i_max == 10000.0, f"Expected i_max=10000.0, got {pi.i_max}"

    # 1. Cold start saturation: error=+3.0°C -> P term alone is 1.5 > u_max=1.0,
    #    so conditional clamping must freeze the integrator at 0.0 (no windup).
    u_cold = pi.compute(21.0, 18.0)
    assert u_cold == 1.0, f"Expected saturated u=1.0, got {u_cold}"
    assert pi.integral == 0.0, f"Expected integrator frozen at 0.0, got {pi.integral}"

    # 2. Hot room saturation: error=-3.0°C -> P term is -1.5 < u_min=0.0,
    #    integrator must remain frozen at 0.0 (no negative windup).
    u_hot = pi.compute(21.0, 24.0)
    assert u_hot == 0.0, f"Expected saturated u=0.0, got {u_hot}"
    assert pi.integral == 0.0, f"Expected integrator frozen at 0.0, got {pi.integral}"

    # 3. Zero steady-state offset test on a synthetic 1st-order plant needing u_ss = 0.75
    #    (would stall with steady-state offset under the legacy I_max = 5000 cap).
    pi.reset()
    temp_c = 18.0
    setpoint = 21.0
    t_out = 0.0
    # Plant: T_{k+1} = 0.96*T_k + 0.04*T_out + 1.12*u_k -> steady-state at 21°C needs u = 0.04*21/1.12 = 0.75
    for _ in range(200):
        u = pi.compute(setpoint, temp_c)
        temp_c = 0.96 * temp_c + 0.04 * t_out + 1.12 * u

    final_err = abs(setpoint - temp_c)
    assert final_err < 0.01, f"Steady-state error too large: {final_err:.4f} °C (temp={temp_c:.4f})"
    assert 7400.0 <= pi.integral <= 7600.0, f"Expected integral near 7500, got {pi.integral:.1f}"

    print(
        f"[PASS] pi_controller.py self-tests passed "
        f"(u_cold={u_cold:.2f}, u_hot={u_hot:.2f}, final_T={temp_c:.3f}°C, "
        f"final_err={final_err:.4f}°C, integral={pi.integral:.1f})."
    )
