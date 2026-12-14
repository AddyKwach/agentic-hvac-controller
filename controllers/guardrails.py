class SafetyGuardrails:
    # Runs once when we create the guardrail, storing our safety limits
    def __init__(self, min_temp_c=18.0, max_temp_c=26.0, max_delta_c=2.0):
        self.min_temp_c = min_temp_c    # Coldest allowed setpoint (18°C)
        self.max_temp_c = max_temp_c    # Hottest allowed setpoint (26°C)
        self.max_delta_c = max_delta_c  # Biggest temperature jump allowed in one step (2°C)

    # Checks a proposed setpoint from the LLM and fixes it if it breaks any rule
    def validate(self, raw_setpoint, previous_setpoint=None):
        safe_temp = float(raw_setpoint)  # Make sure the input is a decimal number
        reasons = []                     # Empty list to record any rules that got broken

        # Rule 1: Hard safety limits (keep room between 18°C and 26°C)
        if safe_temp < self.min_temp_c:
            safe_temp = self.min_temp_c
            reasons.append("below_min_bound")
        elif safe_temp > self.max_temp_c:
            safe_temp = self.max_temp_c
            reasons.append("above_max_bound")

        # Rule 2: Smoothness limit (stop sudden jumps from the last setpoint)
        if previous_setpoint is not None:
            delta = safe_temp - previous_setpoint  # How big the jump is

            if delta > self.max_delta_c:
                # Jumping up too fast -> cap it at previous + 2°C
                safe_temp = previous_setpoint + self.max_delta_c
                reasons.append("exceeded_max_ramp_up")
            elif delta < -self.max_delta_c:
                # Dropping too fast -> cap it at previous - 2°C
                safe_temp = previous_setpoint - self.max_delta_c
                reasons.append("exceeded_max_ramp_down")

        # Hand back the final safe temperature plus a mini report card
        return {
            "raw_setpoint": raw_setpoint,        # What the LLM originally asked for
            "safe_setpoint": round(safe_temp, 2),# What we actually allow through
            "was_clamped": len(reasons) > 0,     # True if we had to step in, else False
            "reasons": reasons,                  # List of rules that were triggered
        }



#test block 
if __name__ == "__main__":
    g = SafetyGuardrails()
    print("Test 1 (Normal):", g.validate(21.5, previous_setpoint=21.0))
    print("Test 2 (Too hot):", g.validate(35.0, previous_setpoint=21.0))
    print("Test 3 (Too cold):", g.validate(12.0, previous_setpoint=22.0))