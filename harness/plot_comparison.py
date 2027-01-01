# Publication-grade 300 DPI 4-controller comparison plotter generating Overleaf-ready trajectory and KPI Pareto figures for KELVIN.

from __future__ import annotations  # Enables deferred evaluation of type annotations across plotting helpers.

import argparse  # Parses CLI paths for controller CSVs, KPI JSONs, zoom window, and --self-test mode.
import csv  # Reads 15-minute benchmark trajectory CSV files into column arrays.
import json  # Loads official BOPTEST KPIs from mpc_kpis.json or judge_report.json files.
import os  # Checks log availability and creates docs/figures output directories.
import tempfile  # Provides isolated temporary output directory during offline --self-test rendering.
from typing import Any, Dict, List, Optional, Tuple  # Provides static type hints for trajectory and KPI maps.

import matplotlib  # Configures headless Agg rendering backend prior to importing pyplot.

matplotlib.use("Agg")  # Prevents GUI backend failures in headless terminal or CI environments.
import matplotlib.pyplot as plt  # Constructs and exports 300 DPI light-mode publication figures.
import numpy as np  # Performs vectorized time-window masking, bar positioning, and synthetic self-test signals.

KPI_KEYS = ("tdis_tot", "ener_tot", "cost_tot", "pele_tot", "emis_tot")  # Five primary BOPTEST KPIs plotted.
KPI_LABELS = {
    "tdis_tot": "Discomfort\n(tdis_tot)",
    "ener_tot": "Energy\n(ener_tot)",
    "cost_tot": "Cost\n(cost_tot)",
    "pele_tot": "Peak Power\n(pele_tot)",
    "emis_tot": "Emissions\n(emis_tot)",
}

# Verified 14-day official BOPTEST KPIs used as defaults when baseline KPI JSONs are not present separately.
DEFAULT_BASELINE_KPIS: Dict[str, Dict[str, float]] = {
    "Built-In RBC": {
        "tdis_tot": 8.381693,
        "ener_tot": 3.477773,
        "cost_tot": 0.908686,
        "pele_tot": 0.018913,
        "emis_tot": 0.580788,
    },
    "Custom RBC": {
        "tdis_tot": 34.738608,
        "ener_tot": 3.087029,
        "cost_tot": 0.791627,
        "pele_tot": 0.020496,
        "emis_tot": 0.515534,
    },
}

# Consistent color, line style, width, and scatter marker palette across all 4 benchmarked controllers.
CONTROLLER_STYLE: Dict[str, Dict[str, Any]] = {
    "Built-In RBC": {"color": "#4B5563", "linestyle": "--", "linewidth": 1.6, "marker": "s"},
    "Custom RBC": {"color": "#2563EB", "linestyle": "-", "linewidth": 1.7, "marker": "o"},
    "RC MPC": {"color": "#059669", "linestyle": "-", "linewidth": 1.9, "marker": "^"},
    "KELVIN": {"color": "#D97706", "linestyle": "-", "linewidth": 2.0, "marker": "D"},
}


# Configures crisp white-background matplotlib styling and typography suitable for academic paper figures.
def _apply_light_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


# Hides top and right axis borders to keep publication figures uncluttered.
def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Loads step-indexed temperature, comfort-bound, occupancy, tariff, and electrical power arrays from a run CSV.
def load_trajectory_csv(csv_path: str) -> Dict[str, np.ndarray]:
    cols: Dict[str, List[float]] = {
        "step": [],
        "zone_temp_c": [],
        "outdoor_temp_c": [],
        "lower_setp_c": [],
        "upper_setp_c": [],
        "occupancy": [],
        "price_eur_kwh": [],
        "total_elec_power_w": [],
    }
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cols["step"].append(float(row["step"]))
            cols["zone_temp_c"].append(float(row["zone_temp_c"]))
            cols["outdoor_temp_c"].append(float(row["outdoor_temp_c"]) if row.get("outdoor_temp_c") else np.nan)
            cols["lower_setp_c"].append(float(row["lower_setp_c"]) if row.get("lower_setp_c") else np.nan)
            cols["upper_setp_c"].append(float(row["upper_setp_c"]) if row.get("upper_setp_c") else np.nan)
            cols["occupancy"].append(float(row["occupancy"]) if row.get("occupancy") else 0.0)
            cols["price_eur_kwh"].append(float(row["price_eur_kwh"]) if row.get("price_eur_kwh") else np.nan)
            cols["total_elec_power_w"].append(float(row["total_elec_power_w"]))

    out = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    # Convert 1-based 15-minute step indices into elapsed simulation hours starting at 0.0 h.
    out["elapsed_hours"] = (out["step"] - 1.0) * 0.25
    return out


# Extracts the 5 core BOPTEST KPI floats from either a run_mpc JSON or a Dual-Tier Judge report JSON.
def _extract_kpis_from_json(json_path: str) -> Optional[Dict[str, float]]:
    if not json_path or not os.path.exists(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if "official_kpis" in payload and isinstance(payload["official_kpis"], dict):
        src = payload["official_kpis"]
    elif "tier1_deterministic_verifier" in payload:
        src = payload["tier1_deterministic_verifier"].get("official_kpis", {})
    else:
        src = payload

    extracted = {k: float(src[k]) for k in KPI_KEYS if k in src and src[k] is not None}
    return extracted if len(extracted) == len(KPI_KEYS) else None


# Dynamically discovers available 14-day controller CSV logs and official KPI dicts for plotting.
def discover_controllers(
    *,
    builtin_csv: str = "logs/builtin_rbc_14d.csv",
    custom_csv: str = "logs/custom_rbc_14d.csv",
    mpc_csv: str = "logs/mpc_14d.csv",
    kelvin_csv: str = "logs/llm_14d.csv",
    builtin_kpi_json: Optional[str] = "logs/builtin_rbc_kpis.json",
    custom_kpi_json: Optional[str] = "logs/custom_rbc_kpis.json",
    mpc_kpi_json: Optional[str] = "logs/mpc_kpis.json",
    kelvin_kpi_json: Optional[str] = "logs/llm_14d_judge_report.json",
    min_steps_for_14d: int = 192,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, float]]]:
    trajectories: Dict[str, Dict[str, np.ndarray]] = {}
    kpis: Dict[str, Dict[str, float]] = {}

    candidates = [
        ("Built-In RBC", builtin_csv, builtin_kpi_json, DEFAULT_BASELINE_KPIS.get("Built-In RBC")),
        ("Custom RBC", custom_csv, custom_kpi_json, DEFAULT_BASELINE_KPIS.get("Custom RBC")),
        ("RC MPC", mpc_csv, mpc_kpi_json, None),
        ("KELVIN", kelvin_csv, kelvin_kpi_json, None),
    ]

    for name, csv_path, kpi_path, fallback_kpi in candidates:
        if csv_path and os.path.exists(csv_path):
            traj = load_trajectory_csv(csv_path)
            if len(traj["step"]) >= min_steps_for_14d:
                trajectories[name] = traj

        loaded_kpi = _extract_kpis_from_json(kpi_path) if kpi_path else None
        if loaded_kpi is not None:
            kpis[name] = loaded_kpi
        elif fallback_kpi is not None and name in trajectories:
            kpis[name] = dict(fallback_kpi)

    return trajectories, kpis


# Renders the 4-panel synchronized 48-hour comparison of zone temp, outdoor temp, tariff, and total power at 300 DPI.
def plot_48h_trajectories(
    trajectories: Dict[str, Dict[str, np.ndarray]],
    output_path: str,
    *,
    start_hour: float = 144.0,
    window_hours: float = 48.0,
    price_threshold: float = 0.2720,
    peak_power_limit_w: float = 3300.0,
) -> str:
    if not trajectories:
        raise ValueError("No controller trajectories available for 48-hour trajectory plot.")

    _apply_light_style()
    ref_name = next(iter(trajectories.keys()))
    ref = trajectories[ref_name]
    max_h = float(ref["elapsed_hours"][-1])

    # Clamp window start safely when plotting trajectories shorter than start_hour + window_hours.
    eff_start = min(float(start_hour), max(0.0, max_h - float(window_hours)))
    eff_end = min(max_h, eff_start + float(window_hours))

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 0.85, 0.95, 1.15]})

    ref_mask = (ref["elapsed_hours"] >= eff_start) & (ref["elapsed_hours"] <= eff_end)
    t_ref = ref["elapsed_hours"][ref_mask] - eff_start
    lo_ref = ref["lower_setp_c"][ref_mask]
    hi_ref = ref["upper_setp_c"][ref_mask]
    occ_ref = ref["occupancy"][ref_mask] > 0.0
    tout_ref = ref["outdoor_temp_c"][ref_mask]
    price_ref = ref["price_eur_kwh"][ref_mask]

    # Panel 1: Zone temperatures plotted against the shaded occupied comfort band.
    ax0 = axes[0]
    ax0.fill_between(
        t_ref,
        lo_ref,
        hi_ref,
        where=occ_ref,
        color="#DBEAFE",
        alpha=0.55,
        label="Occupied Comfort Band",
        interpolate=True,
    )
    ax0.plot(t_ref, np.where(occ_ref, lo_ref, np.nan), color="#1D4ED8", linestyle=":", linewidth=1.1, alpha=0.8)
    for name, traj in trajectories.items():
        mask = (traj["elapsed_hours"] >= eff_start) & (traj["elapsed_hours"] <= eff_end)
        if not np.any(mask):
            continue
        st = CONTROLLER_STYLE.get(name, {"color": "#111827", "linestyle": "-", "linewidth": 1.6})
        ax0.plot(
            traj["elapsed_hours"][mask] - eff_start,
            traj["zone_temp_c"][mask],
            label=name,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
        )
    ax0.set_ylabel("Zone Temp (°C)")
    ax0.set_title(
        f"48-Hour Supervisory HVAC Trajectory Comparison (Sim Hours {eff_start:.0f}–{eff_end:.0f})",
        fontweight="bold",
        pad=8,
    )
    ax0.legend(loc="upper right", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    _clean_spines(ax0)

    # Panel 2: Ambient outdoor dry-bulb temperature profile.
    ax1 = axes[1]
    ax1.plot(t_ref, tout_ref, color="#0284C7", linewidth=1.6)
    ax1.set_ylabel("Outdoor (°C)")
    _clean_spines(ax1)

    # Panel 3: Highly dynamic electricity price step profile with red high-tariff shading above threshold.
    ax2 = axes[2]
    ax2.step(t_ref, price_ref, where="post", color="#7C3AED", linewidth=1.5, label="Highly Dynamic Tariff")
    ax2.axhline(price_threshold, color="#DC2626", linestyle="--", linewidth=1.1, label=f"High-Tariff ({price_threshold:.3f})")
    ax2.fill_between(
        t_ref,
        price_threshold,
        price_ref,
        where=price_ref >= price_threshold,
        color="#FEE2E2",
        alpha=0.8,
        step="post",
    )
    ax2.set_ylabel("Price (EUR/kWh)")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    _clean_spines(ax2)

    # Panel 4: Total HVAC electrical load compared against the Layer 3 peak-demand ceiling.
    ax3 = axes[3]
    for name, traj in trajectories.items():
        mask = (traj["elapsed_hours"] >= eff_start) & (traj["elapsed_hours"] <= eff_end)
        if not np.any(mask):
            continue
        st = CONTROLLER_STYLE.get(name, {"color": "#111827", "linestyle": "-", "linewidth": 1.5})
        ax3.plot(
            traj["elapsed_hours"][mask] - eff_start,
            traj["total_elec_power_w"][mask],
            label=name,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=1.35,
            alpha=0.9,
        )
    ax3.axhline(peak_power_limit_w, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Layer 3 Ceiling ({peak_power_limit_w:.0f} W)")
    ax3.set_ylabel("Total Power (W)")
    ax3.set_xlabel("Elapsed Window Time (Hours)")
    ax3.set_xlim(0.0, eff_end - eff_start)
    ax3.legend(loc="upper right", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    _clean_spines(ax3)

    fig.tight_layout()
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


# Renders side-by-side Cost-vs-Discomfort Pareto scatter and Built-In-normalized 5-KPI bar chart at 300 DPI.
def plot_kpi_pareto_and_bars(
    kpis: Dict[str, Dict[str, float]],
    output_path: str,
) -> str:
    if not kpis:
        raise ValueError("No controller KPI dictionaries available for KPI comparison plot.")

    _apply_light_style()
    names = list(kpis.keys())
    baseline_name = "Built-In RBC" if "Built-In RBC" in kpis else names[0]
    base = kpis[baseline_name]

    fig, (ax_p, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left panel: Operational cost vs thermal discomfort Pareto trade-off scatter.
    for name in names:
        st = CONTROLLER_STYLE.get(name, {"color": "#111827", "marker": "o"})
        x_val = kpis[name]["tdis_tot"]
        y_val = kpis[name]["cost_tot"]
        cost_delta_pct = 100.0 * (y_val - base["cost_tot"]) / max(1e-9, base["cost_tot"])
        label_txt = f"{name}\n({cost_delta_pct:+.1f}% cost)" if name != baseline_name else f"{name}\n(Baseline)"
        ax_p.scatter(x_val, y_val, s=110, color=st["color"], marker=st["marker"], edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
        ax_p.annotate(
            label_txt,
            xy=(x_val, y_val),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=st["color"],
        )

    ax_p.set_xlabel("Thermal Discomfort, tdis_tot (Kh/zone)  [Lower is Better]")
    ax_p.set_ylabel("Operational Cost, cost_tot (EUR/m²)  [Lower is Better]")
    ax_p.set_title("Cost vs. Thermal Discomfort Pareto", fontweight="bold", pad=8)
    ax_p.margins(x=0.22, y=0.18)
    _clean_spines(ax_p)

    # Right panel: Grouped bar chart normalizing every controller KPI to Built-In RBC = 1.00.
    x_idx = np.arange(len(KPI_KEYS))
    bar_w = min(0.20, 0.78 / max(1, len(names)))

    for idx, name in enumerate(names):
        st = CONTROLLER_STYLE.get(name, {"color": "#111827"})
        norm_vals = [
            kpis[name][k] / base[k] if base[k] > 1e-9 else 1.0
            for k in KPI_KEYS
        ]
        offset = (idx - 0.5 * (len(names) - 1)) * bar_w
        bars = ax_b.bar(x_idx + offset, norm_vals, width=bar_w * 0.92, label=name, color=st["color"], alpha=0.9)
        for bar, val in zip(bars, norm_vals):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.03,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax_b.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([KPI_LABELS[k] for k in KPI_KEYS])
    ax_b.set_ylabel(f"Normalized Ratio ({baseline_name} = 1.00)")
    ax_b.set_title("Normalized 14-Day Official BOPTEST KPIs", fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    ax_b.margins(y=0.18)
    _clean_spines(ax_b)

    fig.tight_layout()
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


# Runs an offline synthetic 4-controller rendering test into a temporary directory to verify both figures.
def run_self_test() -> None:
    steps = np.arange(1, 241, dtype=float)
    hrs = (steps - 1.0) * 0.25
    occ = np.where((hrs % 24.0 < 7.25) | (hrs % 24.0 >= 20.0), 5.0, 0.0)
    lo = np.where(occ > 0.0, 21.0, 15.0)
    hi = np.where(occ > 0.0, 24.0, 30.0)
    tout = 1.0 + 2.5 * np.sin(2.0 * np.pi * hrs / 24.0)
    price = 0.255 + 0.035 * np.sin(2.0 * np.pi * (hrs - 5.0) / 24.0)

    # Generates one synthetic controller trajectory dict with parameterized temperature bias and power scale.
    def _make_traj(temp_bias: float, p_scale: float) -> Dict[str, np.ndarray]:
        return {
            "step": steps,
            "elapsed_hours": hrs,
            "zone_temp_c": 21.2 + temp_bias - 0.6 * (occ == 0.0) + 0.2 * np.cos(hrs / 3.0),
            "outdoor_temp_c": tout,
            "lower_setp_c": lo,
            "upper_setp_c": hi,
            "occupancy": occ,
            "price_eur_kwh": price,
            "total_elec_power_w": np.clip(2200.0 * p_scale + 700.0 * np.sin(hrs / 2.0), 0.0, 3600.0),
        }

    synth_trajs = {
        "Built-In RBC": _make_traj(0.1, 1.05),
        "Custom RBC": _make_traj(-0.2, 0.95),
        "RC MPC": _make_traj(0.0, 0.90),
        "KELVIN": _make_traj(0.05, 0.92),
    }
    synth_kpis = {
        "Built-In RBC": {"tdis_tot": 8.38, "ener_tot": 3.48, "cost_tot": 0.909, "pele_tot": 0.0189, "emis_tot": 0.581},
        "Custom RBC": {"tdis_tot": 34.74, "ener_tot": 3.09, "cost_tot": 0.792, "pele_tot": 0.0205, "emis_tot": 0.516},
        "RC MPC": {"tdis_tot": 9.10, "ener_tot": 3.12, "cost_tot": 0.780, "pele_tot": 0.0175, "emis_tot": 0.520},
        "KELVIN": {"tdis_tot": 11.40, "ener_tot": 3.18, "cost_tot": 0.805, "pele_tot": 0.0181, "emis_tot": 0.531},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = plot_48h_trajectories(synth_trajs, os.path.join(tmpdir, "fig_48h_trajectories.png"), start_hour=0.0, window_hours=48.0)
        f2 = plot_kpi_pareto_and_bars(synth_kpis, os.path.join(tmpdir, "fig_kpi_pareto_bars.png"))
        assert os.path.exists(f1) and os.path.getsize(f1) > 10_000
        assert os.path.exists(f2) and os.path.getsize(f2) > 10_000

    print("[PASS] harness/plot_comparison.py offline self-test passed (4-way 48h + KPI Pareto/bars verified).")


# Parses CLI arguments to either run the offline self-test or export 300 DPI Overleaf figures from logs.
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Overleaf-ready 4-way HVAC comparison figures.")
    parser.add_argument("--builtin-csv", type=str, default="logs/builtin_rbc_14d.csv")
    parser.add_argument("--custom-csv", type=str, default="logs/custom_rbc_14d.csv")
    parser.add_argument("--mpc-csv", type=str, default="logs/mpc_14d.csv")
    parser.add_argument("--kelvin-csv", type=str, default="logs/llm_14d.csv")
    parser.add_argument("--mpc-kpi", type=str, default="logs/mpc_kpis.json")
    parser.add_argument("--kelvin-kpi", type=str, default="logs/llm_14d_judge_report.json")
    parser.add_argument("--out-dir", type=str, default="docs/figures", help="Output figure directory (default: docs/figures)")
    parser.add_argument("--start-hour", type=float, default=144.0, help="Start hour for 48-hour zoom window (default: 144)")
    parser.add_argument("--window-hours", type=float, default=48.0, help="Duration of trajectory zoom window in hours (default: 48)")
    parser.add_argument("--price-threshold", type=float, default=0.2720)
    parser.add_argument("--peak-limit-w", type=float, default=3300.0)
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic 4-controller rendering test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    trajectories, kpis = discover_controllers(
        builtin_csv=args.builtin_csv,
        custom_csv=args.custom_csv,
        mpc_csv=args.mpc_csv,
        kelvin_csv=args.kelvin_csv,
        mpc_kpi_json=args.mpc_kpi,
        kelvin_kpi_json=args.kelvin_kpi,
    )
    print(f"[plot_comparison] Discovered trajectories: {list(trajectories.keys())}")
    print(f"[plot_comparison] Discovered KPIs        : {list(kpis.keys())}")

    f1 = plot_48h_trajectories(
        trajectories,
        os.path.join(args.out_dir, "fig_48h_trajectories.png"),
        start_hour=args.start_hour,
        window_hours=args.window_hours,
        price_threshold=args.price_threshold,
        peak_power_limit_w=args.peak_limit_w,
    )
    f2 = plot_kpi_pareto_and_bars(
        kpis,
        os.path.join(args.out_dir, "fig_kpi_pareto_bars.png"),
    )
    print(f"[plot_comparison] Saved Overleaf figures:\n  - {f1}\n  - {f2}")


if __name__ == "__main__":
    main()
