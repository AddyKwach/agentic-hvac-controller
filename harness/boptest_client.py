"""Shared REST client for local Docker BOPTEST (bestest_hydronic_heat_pump).

Provides a context manager that guarantees `PUT /stop/{testid}` on exit and
supports two mutually exclusive session startup modes:
  1. Cold-start initialization (`initialize` -> `PUT /initialize/{testid}`)
  2. Official BOPTEST scenario (`set_scenario` -> `PUT /scenario/{testid}`)
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

import requests

KELVIN_OFFSET = 273.15

# Mapping from BOPTEST electricity_price scenario names to exact /forecast_points keys
PRICE_POINT_BY_TARIFF = {
    "highly_dynamic": "PriceElectricPowerHighlyDynamic",
    "dynamic": "PriceElectricPowerDynamic",
    "constant": "PriceElectricPowerConstant",
}

DEFAULT_FORECAST_CONTEXT_POINTS = [
    "TDryBul",
    "Occupancy[1]",
    "LowerSetp[1]",
    "UpperSetp[1]",
]


def kelvin_to_celsius(temp_k: Optional[float]) -> Optional[float]:
    """Convert Kelvin to Celsius, returning None when input is None."""
    if temp_k is None:
        return None
    return float(temp_k) - KELVIN_OFFSET


def parse_state(
    obs: Dict[str, Any],
    forecast: Optional[Dict[str, List[Any]]] = None,
    price_point: str = "PriceElectricPowerHighlyDynamic",
) -> Dict[str, Any]:
    """Normalize raw BOPTEST observation + optional current-step forecast into °C / W.

    Step 0 discovery confirmed that `Occupancy[1]`, `LowerSetp[1]`, `UpperSetp[1]`,
    and electricity tariff prices are forecast-only points (not present in `/advance`
    measurements), so index 0 of `/forecast` supplies the active step values.
    """
    sim_time_s = float(obs.get("time", 0.0))
    hour_of_day = (sim_time_s % 86400.0) / 3600.0

    zone_temp_c = kelvin_to_celsius(obs.get("reaTZon_y"))
    outdoor_temp_c = kelvin_to_celsius(obs.get("weaSta_reaWeaTDryBul_y"))
    tset_hea_c = kelvin_to_celsius(obs.get("reaTSetHea_y"))
    tset_coo_c = kelvin_to_celsius(obs.get("reaTSetCoo_y"))

    heat_pump_power_w = float(obs.get("reaPHeaPum_y", 0.0))
    fan_power_w = float(obs.get("reaPFan_y", 0.0))
    pump_power_w = float(obs.get("reaPPumEmi_y", 0.0))
    total_elec_power_w = heat_pump_power_w + fan_power_w + pump_power_w

    occupancy: Optional[float] = None
    lower_setp_c: Optional[float] = tset_hea_c
    upper_setp_c: Optional[float] = tset_coo_c
    price_eur_kwh: Optional[float] = None

    if forecast:
        if "TDryBul" in forecast and forecast["TDryBul"] and outdoor_temp_c is None:
            outdoor_temp_c = kelvin_to_celsius(forecast["TDryBul"][0])
        if "Occupancy[1]" in forecast and forecast["Occupancy[1]"]:
            occupancy = float(forecast["Occupancy[1]"][0])
        if "LowerSetp[1]" in forecast and forecast["LowerSetp[1]"]:
            lower_setp_c = kelvin_to_celsius(forecast["LowerSetp[1]"][0])
        if "UpperSetp[1]" in forecast and forecast["UpperSetp[1]"]:
            upper_setp_c = kelvin_to_celsius(forecast["UpperSetp[1]"][0])
        if price_point in forecast and forecast[price_point]:
            price_eur_kwh = float(forecast[price_point][0])

    return {
        "sim_time_s": sim_time_s,
        "hour_of_day": hour_of_day,
        "zone_temp_c": zone_temp_c,
        "outdoor_temp_c": outdoor_temp_c,
        "tset_hea_c": tset_hea_c,
        "tset_coo_c": tset_coo_c,
        "lower_setp_c": lower_setp_c,
        "upper_setp_c": upper_setp_c,
        "occupancy": occupancy,
        "occupied": (occupancy > 0.0) if occupancy is not None else None,
        "price_eur_kwh": price_eur_kwh,
        "heat_pump_power_w": heat_pump_power_w,
        "fan_power_w": fan_power_w,
        "pump_power_w": pump_power_w,
        "total_elec_power_w": total_elec_power_w,
    }


class BOPTESTClient:
    """Context-managed REST client for a single BOPTEST simulation session."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        testcase: str = "bestest_hydronic_heat_pump",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.testcase = testcase
        self.timeout = timeout
        self.testid: Optional[str] = None
        self.startup_mode: Optional[str] = None  # "cold_start" or "official_scenario"
        self.price_point_name: str = PRICE_POINT_BY_TARIFF["highly_dynamic"]
        self.scenario_meta: Dict[str, Any] = {}
        self._session = requests.Session()

    def __enter__(self) -> "BOPTESTClient":
        self.select()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Always stop the Docker FMU worker even if an exception occurred mid-run.
        try:
            self.stop()
        finally:
            self._session.close()

    def _require_testid(self) -> str:
        if not self.testid:
            raise RuntimeError("No active BOPTEST testid. Use 'with BOPTESTClient() as client:' or call select().")
        return self.testid

    def select(self) -> str:
        """Select the BOPTEST test case and obtain a session testid."""
        resp = self._session.post(
            f"{self.base_url}/testcases/{self.testcase}/select",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self.testid = resp.json()["testid"]
        self.startup_mode = None
        return self.testid

    def stop(self) -> None:
        """Stop the active BOPTEST test session safely (idempotent)."""
        if not self.testid:
            return
        tid = self.testid
        self.testid = None
        try:
            resp = self._session.put(f"{self.base_url}/stop/{tid}", timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[BOPTESTClient] Warning: failed to stop testid {tid}: {exc}")

    def initialize(self, start_time: int = 0, warmup_period: int = 0) -> Dict[str, Any]:
        """Cold-start mode via PUT /initialize (mutually exclusive with set_scenario).

        Returns the normalized initial measurement observation dictionary.
        """
        if self.startup_mode is not None:
            raise RuntimeError(
                f"Session already started in '{self.startup_mode}' mode; "
                "do not combine PUT /initialize and PUT /scenario in the same session."
            )
        tid = self._require_testid()
        resp = self._session.put(
            f"{self.base_url}/initialize/{tid}",
            json={"start_time": int(start_time), "warmup_period": int(warmup_period)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self.startup_mode = "cold_start"
        payload = resp.json().get("payload")
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected /initialize payload: {payload!r}")
        return payload

    def set_scenario(
        self,
        time_period: str = "peak_heat_day",
        electricity_price: str = "highly_dynamic",
    ) -> Dict[str, Any]:
        """Official scenario mode via PUT /scenario (mutually exclusive with initialize).

        BOPTEST automatically initializes the FMU at the scenario start time and
        returns the initial observation dict inside `payload["time_period"]`.
        Returns that normalized initial observation dictionary directly so callers
        see the exact same shape as `initialize()`.
        """
        if self.startup_mode is not None:
            raise RuntimeError(
                f"Session already started in '{self.startup_mode}' mode; "
                "do not combine PUT /initialize and PUT /scenario in the same session."
            )
        tid = self._require_testid()
        resp = self._session.put(
            f"{self.base_url}/scenario/{tid}",
            json={"time_period": time_period, "electricity_price": electricity_price},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self.startup_mode = "official_scenario"
        self.price_point_name = PRICE_POINT_BY_TARIFF.get(
            electricity_price, "PriceElectricPowerHighlyDynamic"
        )
        payload = resp.json().get("payload", {})
        self.scenario_meta = {
            k: v for k, v in payload.items() if k != "time_period"
        }
        initial_obs = payload.get("time_period")
        if not isinstance(initial_obs, dict):
            raise RuntimeError(f"Unexpected /scenario time_period payload: {initial_obs!r}")
        return initial_obs

    def set_step(self, step_seconds: int = 900) -> None:
        """Configure the control step size in seconds."""
        tid = self._require_testid()
        resp = self._session.put(
            f"{self.base_url}/step/{tid}",
            json={"step": int(step_seconds)},
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def advance(self, u_payload: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Advance the simulation by one control step.

        Returns the measurement dict, or None when an official BOPTEST scenario reaches its end.
        """
        tid = self._require_testid()
        resp = self._session.post(
            f"{self.base_url}/advance/{tid}",
            json=u_payload if u_payload is not None else {},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json().get("payload")
        if not payload:
            return None
        return payload

    def get_forecast(
        self,
        point_names: List[str],
        horizon: int = 86400,
        interval: int = 900,
    ) -> Dict[str, List[Any]]:
        """Query BOPTEST deterministic forecast points over `horizon` seconds."""
        tid = self._require_testid()
        resp = self._session.put(
            f"{self.base_url}/forecast/{tid}",
            json={
                "point_names": list(point_names),
                "horizon": int(horizon),
                "interval": int(interval),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("payload", {})

    def get_current_forecast_context(
        self,
        interval: int = 900,
        price_point: Optional[str] = None,
    ) -> Dict[str, List[Any]]:
        """Fetch current-step occupancy, comfort bounds, outdoor temp, and tariff price."""
        target_price = price_point or self.price_point_name
        points = list(DEFAULT_FORECAST_CONTEXT_POINTS) + [target_price]
        return self.get_forecast(point_names=points, horizon=interval, interval=interval)

    def get_kpis(self) -> Dict[str, Any]:
        """Fetch official BOPTEST KPIs for the current session."""
        tid = self._require_testid()
        resp = self._session.get(f"{self.base_url}/kpi/{tid}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("payload", {})

    def get_measurements_meta(self) -> Dict[str, Any]:
        tid = self._require_testid()
        resp = self._session.get(f"{self.base_url}/measurements/{tid}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("payload", {})

    def get_inputs_meta(self) -> Dict[str, Any]:
        tid = self._require_testid()
        resp = self._session.get(f"{self.base_url}/inputs/{tid}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("payload", {})

    def get_forecast_points_meta(self) -> Dict[str, Any]:
        tid = self._require_testid()
        resp = self._session.get(f"{self.base_url}/forecast_points/{tid}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("payload", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-test for harness/boptest_client.py")
    parser.add_argument("--live", action="store_true", help="Also run a live select/meta/stop check")
    args = parser.parse_args()

    # 1. Offline normalization test
    sample_obs = {
        "time": 1382400.0,
        "reaTZon_y": 294.15,
        "weaSta_reaWeaTDryBul_y": 274.65,
        "reaTSetHea_y": 294.15,
        "reaTSetCoo_y": 297.15,
        "reaPHeaPum_y": 2400.0,
        "reaPFan_y": 120.0,
        "reaPPumEmi_y": 45.0,
    }
    sample_fc = {
        "Occupancy[1]": [5, 5],
        "LowerSetp[1]": [294.15, 294.15],
        "UpperSetp[1]": [297.15, 297.15],
        "PriceElectricPowerHighlyDynamic": [0.2486, 0.2466],
    }
    state = parse_state(sample_obs, sample_fc)
    assert abs(state["zone_temp_c"] - 21.0) < 1e-6
    assert abs(state["outdoor_temp_c"] - 1.5) < 1e-6
    assert state["occupied"] is True and state["occupancy"] == 5.0
    assert abs(state["total_elec_power_w"] - 2565.0) < 1e-6
    assert abs(state["price_eur_kwh"] - 0.2486) < 1e-6

    # 2. Mutual exclusivity guard test (offline)
    dummy = BOPTESTClient()
    dummy.testid = "fake-id"
    dummy.startup_mode = "official_scenario"
    try:
        dummy.initialize(start_time=0)
        raise AssertionError("Expected RuntimeError when calling initialize after set_scenario")
    except RuntimeError:
        pass
    print("[PASS] boptest_client.py offline unit checks passed.")

    # 3. Optional live smoke test
    if args.live:
        with BOPTESTClient() as client:
            obs = client.set_scenario("peak_heat_day", "highly_dynamic")
            fc = client.get_current_forecast_context(interval=900)
            st = parse_state(obs, fc, price_point=client.price_point_name)
            print("[PASS] Live scenario state:", {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()})
