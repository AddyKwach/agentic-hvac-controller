#RUNS OUR BUILT IN RBC BASELINE WITH BOPTEST INBUILT OCCUPANCY AND SCHEDULE RUNS
import requests

url = "http://127.0.0.1:8000"
testcase = "bestest_hydronic_heat_pump"

print("Connecting to local BOPTEST...")
response = requests.post(f"{url}/testcases/{testcase}/select", timeout=45)
testid = response.json()["testid"]
print(f"Connected! Test ID for {testcase} is: {testid}")

try:
    # 1. Start simulation at time 0 with no warmup
    requests.put(
        f"{url}/initialize/{testid}",
        json={"start_time": 0, "warmup_period": 0},
        timeout=45,
    )

    # 2. Set simulation step size to 15 minutes (900 seconds)
    requests.put(
        f"{url}/step/{testid}",
        json={"step": 900},
        timeout=45,
    )
    print("Running 24-hour baseline simulation in 15-minute intervals...")

    # 3. Step through 96 intervals (96 * 15 min = 24 hours)
    for i in range(96):
        adv = requests.post(
            f"{url}/advance/{testid}",
            json={},
            timeout=45,
        )
        temp_k = adv.json()["payload"]["reaTZon_y"]
        temp_c = temp_k - 273.15

        # Print once every simulated hour (every 4 steps)
        if (i + 1) % 4 == 0:
            hour = (i + 1) // 4
            print(f"Hour {hour:02d} | Room Temp: {temp_c:.2f} °C")

    # 4. Fetch official BOPTEST KPIs
    reply = requests.get(f"{url}/kpi/{testid}", timeout=45)
    kpis = reply.json()["payload"]

    print("\n--- 24-Hour Built-In Baseline KPIs ---")
    for key, value in kpis.items():
        print(f"  {key}: {value}")

finally:
    requests.put(f"{url}/stop/{testid}", timeout=45)
    print(f"\nTest case {testcase}  stopped successfully for test id:", testid)