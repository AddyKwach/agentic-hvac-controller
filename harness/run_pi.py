#RUNS OUR CUSTOM INNER-LOOP PI CONTROLLER AND CSV LOGS
import csv
import requests
from controllers.pi_controller import PIController

pi = PIController(kp=0.5, ki=0.0001, dt_seconds=900)
setpoint_c = 21.0

url = "http://127.0.0.1:8000"
testcase = "bestest_hydronic_heat_pump"

print("Connecting to local BOPTEST...")
response = requests.post(f"{url}/testcases/{testcase}/select", timeout=45)
testid = response.json()["testid"]
print(f"Connected! Test ID for {testcase} is: {testid}")

try:
    # 1. Initialize and grab starting indoor temperature
    init_resp = requests.put(
        f"{url}/initialize/{testid}",
        json={"start_time": 0, "warmup_period": 0},
        timeout=45,
    )
    temp_c = init_resp.json()["payload"]["reaTZon_y"] - 273.15

    # 2. Set 15-minute (900 s) step size
    requests.put(
        f"{url}/step/{testid}",
        json={"step": 900},
        timeout=45,
    )

    # 3. Run 24-hour closed-loop PI simulation (96 steps)
    rows = []
    for i in range(96):
        u = pi.compute(setpoint_c, temp_c)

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

    # 4. Save step-by-step trajectory for plots
    with open("logs/pi_baseline.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "hour", "temp_c", "setpoint_c", "u_hp"])
        writer.writerows(rows)
    print("\nSaved trajectory to logs/pi_baseline.csv")

    # 5. Fetch official KPIs once at the end
    reply = requests.get(f"{url}/kpi/{testid}", timeout=45)
    kpis = reply.json()["payload"]

    print("\n--- 24-Hour Custom PI Controller KPIs ---")
    for key, value in kpis.items():
        print(f"  {key}: {value}")

finally:
    requests.put(f"{url}/stop/{testid}", timeout=45)
    print(f"\nTest case {testcase} stopped successfully for test id:", testid)