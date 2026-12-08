class PIController:
    def __init__(self, kp=0.5, ki=0.0001, dt_seconds=900, u_min=0.0, u_max=1.0):
        self.kp = kp
        self.ki = ki
        self.dt_seconds = dt_seconds
        self.u_min = u_min
        self.u_max = u_max
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0


    def compute(self, setpoint_c, current_temp_c):
        error = setpoint_c - current_temp_c
        self.integral = self.integral + (error * self.dt_seconds)
        self.integral = max(-5000.0, min(5000.0, self.integral))
        
        raw_u = (self.kp * error) + (self.ki * self.integral)
        u = max(self.u_min, min(self.u_max,raw_u))
        return u



if __name__ == "__main__":
    pi = PIController(kp=0.5, ki=0.0001, dt_seconds=900)
    print("Cold room (18°C -> 21°C):", pi.compute(21.0, 18.0))
    print("On target (21°C -> 21°C):", pi.compute(21.0, 21.0))
    print("Hot room  (24°C -> 21°C):", pi.compute(21.0, 24.0))