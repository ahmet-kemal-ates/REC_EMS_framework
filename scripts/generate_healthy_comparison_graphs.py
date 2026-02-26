import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


SCENARIOS = [
    {
        "id": "offline_1mg_1d",
        "label": "Offline 1MG 1d",
        "mode": "offline",
        "linear": "results_lite/offline/hier/linear_fast/test/results_exec_0/results.json",
        "ennc_lite": "results_lite/offline/hier/ennc_lite_fast/test/results_exec_0/results.json",
    },
    {
        "id": "offline_2mg_7d",
        "label": "Offline 2MG 7d",
        "mode": "offline",
        "linear": "results_lite/offline/hier/direct_linear/test/results_exec_0/results.json",
        "ennc_lite": "results_lite/offline/hier/direct_ennc_lite/test/results_exec_0/results.json",
    },
    {
        "id": "offline_2mg_60d",
        "label": "Offline 2MG 60d",
        "mode": "offline",
        "linear": "results_lite/offline/hier/direct_linear_2mg_60d/test/results_exec_0/results.json",
        "ennc_lite": "results_lite/offline/hier/direct_ennc_lite_2mg_60d/test/results_exec_0/results.json",
    },
    {
        "id": "online_2mg_practical",
        "label": "Online 2MG practical",
        "mode": "online",
        "linear": "results_lite/online/hier/online_linear_practical/test/results_exs/results.json",
        "ennc_lite": "results_lite/online/hier/online_ennc_lite_practical/test/results_exs/results.json",
    },
    {
        "id": "online_2mg_parallel",
        "label": "Online 2MG parallel",
        "mode": "online",
        "linear": "results_lite/online/hier/online_linear_parallel/test/results_exs/results.json",
        "ennc_lite": "results_lite/online/hier/online_ennc_lite_parallel/test/results_exs/results.json",
    },
]


def _pct_gain(linear_cost, ennc_cost):
    if linear_cost == 0:
        return 0.0
    return (linear_cost - ennc_cost) / linear_cost * 100.0


def _load_metrics(project_dir, scenario):
    linear_path = (project_dir / scenario["linear"]).resolve()
    ennc_path = (project_dir / scenario["ennc_lite"]).resolve()
    if not linear_path.exists():
        raise FileNotFoundError(f"Missing file: {linear_path}")
    if not ennc_path.exists():
        raise FileNotFoundError(f"Missing file: {ennc_path}")

    linear_data = json.loads(linear_path.read_text(encoding="utf-8"))
    ennc_data = json.loads(ennc_path.read_text(encoding="utf-8"))

    if scenario["mode"] == "offline":
        linear_cost = linear_data["community"]["min_cost"]
        ennc_cost = ennc_data["community"]["min_cost"]
        linear_monthly = linear_data["community"]["min_monthly_cost"]
        ennc_monthly = ennc_data["community"]["min_monthly_cost"]
        no_pv = linear_data["community"].get("no_pv_cost")
    else:
        linear_cost = linear_data["mean_cost_c"]
        ennc_cost = ennc_data["mean_cost_c"]
        linear_monthly = linear_data["mean_monthly_cost_c"]
        ennc_monthly = ennc_data["mean_monthly_cost_c"]
        no_pv = linear_data.get("mean_no_pv_cost_c")

    return {
        "id": scenario["id"],
        "label": scenario["label"],
        "mode": scenario["mode"],
        "linear_cost": linear_cost,
        "ennc_cost": ennc_cost,
        "linear_monthly_cost": linear_monthly,
        "ennc_monthly_cost": ennc_monthly,
        "no_pv_cost": no_pv,
        "gain_pct": _pct_gain(linear_cost, ennc_cost),
        "linear_path": str(linear_path),
        "ennc_path": str(ennc_path),
    }


def _plot_grouped_costs(records, out_dir):
    offline = [r for r in records if r["mode"] == "offline"]
    online = [r for r in records if r["mode"] == "online"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    colors = {"linear": "#1f77b4", "ennc": "#ff7f0e"}
    width = 0.35

    for ax, subset, title in [
        (axes[0], offline, "Offline: Community Daily Cost"),
        (axes[1], online, "Online: Community Daily Mean Cost"),
    ]:
        labels = [r["label"] for r in subset]
        x = list(range(len(labels)))
        linear_vals = [r["linear_cost"] for r in subset]
        ennc_vals = [r["ennc_cost"] for r in subset]
        ax.bar([i - width / 2 for i in x], linear_vals, width=width, color=colors["linear"], label="Linear")
        ax.bar([i + width / 2 for i in x], ennc_vals, width=width, color=colors["ennc"], label="ENNC-lite")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Cost")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

    out_path = out_dir / "figure_1_daily_cost_grouped.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_savings(records, out_dir):
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    labels = [r["label"] for r in records]
    vals = [r["gain_pct"] for r in records]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]
    x = list(range(len(labels)))
    bars = ax.bar(x, vals, color=colors)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Cost gain of ENNC-lite vs Linear (%)")
    ax.set_title("ENNC-lite Relative Cost Gain Across Healthy Comparisons")
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    out_path = out_dir / "figure_2_relative_gain.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_monthly(records, out_dir):
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    labels = [r["label"] for r in records]
    x = list(range(len(labels)))
    width = 0.35

    linear_vals = [r["linear_monthly_cost"] for r in records]
    ennc_vals = [r["ennc_monthly_cost"] for r in records]
    ax.bar([i - width / 2 for i in x], linear_vals, width=width, color="#1f77b4", label="Linear")
    ax.bar([i + width / 2 for i in x], ennc_vals, width=width, color="#ff7f0e", label="ENNC-lite")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Monthly-equivalent cost")
    ax.set_title("Monthly-Equivalent Cost Comparison (Healthy Runs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    out_path = out_dir / "figure_3_monthly_cost.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _write_summary(records, out_dir, fig_paths):
    json_path = out_dir / "healthy_comparison_summary.json"
    json_path.write_text(json.dumps({"scenarios": records}, indent=2), encoding="utf-8")

    md_lines = []
    md_lines.append("# Healthy Linear vs ENNC-lite Comparison")
    md_lines.append("")
    md_lines.append("This report includes only trusted runs and metrics:")
    md_lines.append("- Offline runs: `community.min_cost` from `test/results_exec_0/results.json`")
    md_lines.append("- Online runs: `mean_cost_c` from `test/results_exs/results.json`")
    md_lines.append("")
    md_lines.append("## Scenario Table")
    md_lines.append("")
    md_lines.append("| Scenario | Linear cost | ENNC-lite cost | ENNC-lite gain % |")
    md_lines.append("|---|---:|---:|---:|")
    for r in records:
        md_lines.append(
            f"| {r['label']} | {r['linear_cost']:.3f} | {r['ennc_cost']:.3f} | {r['gain_pct']:.2f}% |"
        )
    md_lines.append("")
    md_lines.append("## Figures")
    md_lines.append("")

    fig1 = fig_paths["daily"].name
    fig2 = fig_paths["gain"].name
    fig3 = fig_paths["monthly"].name

    md_lines.append(f"![Figure 1 - Daily Cost Grouped]({fig1})")
    md_lines.append("")
    md_lines.append(
        "Figure 1: Side-by-side daily community costs for linear and ENNC-lite, separated into offline and online groups."
    )
    md_lines.append("")
    md_lines.append(f"![Figure 2 - Relative Gain]({fig2})")
    md_lines.append("")
    md_lines.append(
        "Figure 2: Positive values mean ENNC-lite reduces cost compared with linear; negative values mean linear is better."
    )
    md_lines.append("")
    md_lines.append(f"![Figure 3 - Monthly Equivalent Cost]({fig3})")
    md_lines.append("")
    md_lines.append(
        "Figure 3: Monthly-equivalent view to compare longer-horizon economic impact across all healthy scenarios."
    )
    md_lines.append("")
    md_lines.append("## Source Files")
    md_lines.append("")
    for r in records:
        md_lines.append(f"- `{r['label']}` linear: `{r['linear_path']}`")
        md_lines.append(f"- `{r['label']}` ennc_lite: `{r['ennc_path']}`")

    md_path = out_dir / "healthy_comparison_graphs.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Generate merged graphs from healthy linear vs ENNC-lite comparisons.")
    parser.add_argument("--project_dir", default=".", help="Path to original_framework root")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/healthy_comparison")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [_load_metrics(project_dir, s) for s in SCENARIOS]
    fig_daily = _plot_grouped_costs(records, out_dir)
    fig_gain = _plot_savings(records, out_dir)
    fig_monthly = _plot_monthly(records, out_dir)
    json_path, md_path = _write_summary(
        records,
        out_dir,
        {"daily": fig_daily, "gain": fig_gain, "monthly": fig_monthly},
    )

    print(fig_daily)
    print(fig_gain)
    print(fig_monthly)
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
