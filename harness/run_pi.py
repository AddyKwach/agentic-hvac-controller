# Standalone 24-hour cold-start inner-loop PI runner logging trajectory CSV and BOPTEST KPIs for KELVIN.

import csv  # Writes step-by-step zone temperature and modulation trajectories to CSV.
import requests  # Calls local Docker BOPTEST REST endpoints directly during the 24-hour PI run.
from controllers.pi_controller import PIController  # Imports shared discrete PI controller with anti-windup.

pi = PIController(kp=0.5, ki=0.0001, dt_seconds=900)  # Inner PI gains matching KELVIN's shared control stack.
setpoint_c = 21.0  # Constant occupied target temperature (C) for cold-start step response testing.

url = "http://127.0.0.1:8000"  # Local Docker BOPTEST server base URL.
testcase = "bestest_hydronic_heat_pump"  # Residential hydronic heat pump testcase.

print("Connecting to local BOPTEST...")
response = requests.post(f"{url}/testcases/{testcase}/select", timeout=45)  # Allocates a fresh BOPTEST worker session.
testid = response.json()["testid"]
print(f"Connected! Test ID for {testcase} is: {testid}")

try:
    # Initialize at cold-start t=0 with zero warmup and read initial indoor temperature in Celsius.
    init_resp = requests.put(
        f"{url}/initialize/{testid}",
        json={"start_time": 0, "warmup_period": 0},
        timeout=45,
    )
    temp_c = init_resp.json()["payload"]["reaTZon_y"] - 273.15

    # Configure BOPTEST discrete control interval to 900 seconds (15 minutes).
    requests.put(
        f"{url}/step/{testid}",
        json={"step": 900},
        timeout=45,
    )

    # Run 24-hour closed-loop PI simulation (96 x 15-minute steps).
    rows = []
    for i in range(96):
        u = pi.compute(setpoint_c, temp_c)  # Compute bounded heat pump modulation u in [0.0, 1.0].

        adv = requests.post(
            f"{url}/advance/{testid}",
            json={"oveHeaPumY_activate": 1, "oveHeaPumY_u": u},
            timeout=45,
        )
        temp_c = adv.json()["payload"]["reaTZon_y"] - 273.15
        rows.append([i + 1, (i + 1) * 0.25, round(temp_c, 2), setpoint_c, round(u, 3)])

        if (i + 1) % 4 == 0:
            hour = (i + 1) // 4
            print(f"Hour {hour:02d} | Room Temp: {temp_c:.2f} °C | Heat Pump u: {u:.3f}")

    # Persist 24-hour trajectory rows to CSV for downstream PI response plotting.
    with open("logs/pi_baseline.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "hour", "temp_c", "setpoint_c", "u_hp"])
        writer.writerows(rows)
    print("\nSaved trajectory to logs/pi_baseline.csv")

    # Fetch official BOPTEST KPIs once at the end of the 24-hour episode.
    reply = requests.get(f"{url}/kpi/{testid}", timeout=45)
    kpis = reply.json()["payload"]

    print("\n--- 24-Hour Custom PI Controller KPIs ---")
    for key, value in kpis.items():
        print(f"  {key}: {value}")

finally:
    # Always stop the Docker BOPTEST worker to prevent leaked FMU containers.
    requests.put(f"{url}/stop/{testid}", timeout=45)
    print(f"\nTest case {testcase} stopped successfully for test id:", testid)
