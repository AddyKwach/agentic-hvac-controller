import requests
import urllib3

# Suppress SSL warning if the public academic server's certificate is expired
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://api.boptest.net"
TESTCASE = "bestest_hydronic_heat_pump"

print(f"Selecting {TESTCASE}...")
resp = requests.post(f"{BASE_URL}/testcases/{TESTCASE}/select", verify=False).json()
testid = resp["testid"]
print(f"Started testid: {testid}")

try:
    step = requests.get(f"{BASE_URL}/step/{testid}", verify=False).json()["payload"]
    print(f"Control step size: {step} seconds")

    adv = requests.post(f"{BASE_URL}/advance/{testid}", json={}, verify=False).json()
    print("Advance status:", adv.get("status"))
    print("Sample measurements:", list(adv["payload"].keys())[:8])
finally:
    requests.put(f"{BASE_URL}/stop/{testid}", verify=False)
    print("Test case stopped cleanly.")