# Shared discrete inner-loop PI controller converting guarded zone setpoints into heat pump modulation u in [0, 1].

from __future__ import annotations  # Enables deferred evaluation of type hints.

from typing import Optional  # Allows optional explicit override of the anti-windup integral ceiling.


# Translates a safe zone temperature setpoint (C) into bounded compressor modulation with conditional anti-windup.
class PIController:
    # Initializes PI gains, timestep, actuator saturation bounds, and full-authority anti-windup cap I_max = u_max / K_i.
    def __init__(
        self,
        kp: float = 0.5,
        ki: float = 0.0001,
        dt_seconds: float = 900.0,
        u_min: float = 0.0,
        u_max: float = 1.0,
        i_max: Optional[float] = None,
    ) -> None:
        self.kp = float(kp)  # Proportional gain (1/C) driving immediate response to setpoint error.
        self.ki = float(ki)  # Integral gain (1/(C*s)) eliminating steady-state tracking offset.
        self.dt_seconds = float(dt_seconds)  # Discrete integration timestep (900 s = 15 minutes).
        self.u_min = float(u_min)  # Lower actuator modulation saturation bound (0.0 = compressor off).
        self.u_max = float(u_max)  # Upper actuator modulation saturation bound (1.0 = full capacity).
        # Full-authority anti-windup ceiling: I_max = u_max / K_i (= 10000.0) lets steady-state loads reach 100% drive.
        if i_max is not None:
            self.i_max = float(i_max)
        elif self.ki > 0.0:
            self.i_max = self.u_max / self.ki
        else:
            self.i_max = 0.0
        self.integral = 0.0  # Accumulated temperature-error integral state (C*s).

    # Clears accumulated integral state between independent simulation episodes.
    def reset(self) -> None:
        self.integral = 0.0

    # Computes bounded heat pump modulation u in [u_min, u_max] using conditional saturation anti-windup.
    def compute(self, setpoint_c: float, current_temp_c: float) -> float:
        error = float(setpoint_c) - float(current_temp_c)  # Positive error requests more heating.

        # Compute tentative integral update clamped inside [-i_max, +i_max] before checking saturation.
        candidate_integral = self.integral + (error * self.dt_seconds)
        candidate_integral = max(-self.i_max, min(self.i_max, candidate_integral))
        candidate_u = (self.kp * error) + (self.ki * candidate_integral)

        # Freeze the integrator whenever output is saturated and error would drive it deeper into saturation.
        saturating_high = candidate_u > self.u_max and error > 0.0
        saturating_low = candidate_u < self.u_min and error < 0.0
        if not (saturating_high or saturating_low):
            self.integral = candidate_integral

        raw_u = (self.kp * error) + (self.ki * self.integral)  # Final discrete PI control law.
        return max(self.u_min, min(self.u_max, raw_u))


if __name__ == "__main__":
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=900.0)
    assert pi.i_max == 10000.0, f"Expected i_max=10000.0, got {pi.i_max}"

    # Verify cold-start high saturation freezes the integrator at 0.0 to prevent windup overshoot.
    u_cold = pi.compute(21.0, 18.0)
    assert u_cold == 1.0, f"Expected saturated u=1.0, got {u_cold}"
    assert pi.integral == 0.0, f"Expected integrator frozen at 0.0, got {pi.integral}"

    # Verify warm-room low saturation freezes the integrator at 0.0 to prevent negative windup.
    u_hot = pi.compute(21.0, 24.0)
    assert u_hot == 0.0, f"Expected saturated u=0.0, got {u_hot}"
    assert pi.integral == 0.0, f"Expected integrator frozen at 0.0, got {pi.integral}"

    # Verify zero steady-state offset on a synthetic 1st-order plant requiring u_ss = 0.75 (>50% capacity).
    pi.reset()
    temp_c = 18.0
    setpoint = 21.0
    t_out = 0.0
    # Synthetic plant: T_{k+1} = 0.96*T_k + 0.04*T_out + 1.12*u_k needs u = 0.04*21/1.12 = 0.75 at 21 C.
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
