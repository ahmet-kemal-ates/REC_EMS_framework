"""
thesis_model_comparison_report.py
----------------------------------
Generate thesis-quality figures and tables from the seed-sweep CSV produced
by seed_sweep_compare.py.

Usage (from framework root):
    py -3 scripts/thesis_model_comparison_report.py \\
        --csv results_lite/offline/hier/seed_sweep_1mg_rows.csv \\
        --out_dir results_lite/thesis_report \\
        --scenario "Offline 1MG – 28-day window" \\
        --reference linear

Outputs (all in --out_dir):
    fig1_mean_cost_bar.png     – mean min-cost per model (+ error bars = std)
    fig2_cost_distribution.png – box-plot over seeds
    fig3_gain_vs_ref.png       – % gain of each model vs reference model
    thesis_table.md            – LaTeX-ready Markdown table
    summary.json               – machine-readable stats
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Friendly display names ────────────────────────────────────────────────────
MODEL_LABELS = {
    "linear":    "Linear",
    "empirical": "Empirical",
    "ennc_lite": "ENNC-lite",
    "kan":       "KAN",
}
MODEL_COLORS = {
    "linear":    "#1f77b4",
    "empirical": "#9467bd",
    "ennc_lite": "#ff7f0e",
    "kan":       "#2ca02c",
}


def _load_rows(csv_path: Path):
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _aggregate(rows, model_order=None):
    """Return dict model -> stats dict."""
    from collections import defaultdict
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(float(r["min_cost"]))

    if model_order is None:
        model_order = list(by_model.keys())

    stats = {}
    for m in model_order:
        if m not in by_model:
            continue
        vals = np.array(by_model[m])
        stats[m] = {
            "n":      len(vals),
            "mean":   float(np.mean(vals)),
            "std":    float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min":    float(np.min(vals)),
            "max":    float(np.max(vals)),
            "values": vals.tolist(),
        }
    return stats, {m: by_model[m] for m in model_order if m in by_model}


def _gain_pct(ref_cost, model_cost):
    if ref_cost == 0:
        return 0.0
    return (ref_cost - model_cost) / ref_cost * 100.0


# ── Figure 1: mean cost bar chart ─────────────────────────────────────────────
def fig_mean_cost_bar(stats, out_dir, scenario_label):
    models = list(stats.keys())
    means  = [stats[m]["mean"] for m in models]
    stds   = [stats[m]["std"]  for m in models]
    labels = [MODEL_LABELS.get(m, m) for m in models]
    colors = [MODEL_COLORS.get(m, "#888888") for m in models]

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(models)), 5), constrained_layout=True)
    x = np.arange(len(models))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, width=0.5, error_kw={"ecolor": "black", "linewidth": 1.2})

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 0.05,
                f"{mean:.3f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean community cost [EUR/day]", fontsize=10)
    ax.set_title(f"Mean Optimised Cost – {scenario_label}", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(bottom=0)

    out_path = out_dir / "fig1_mean_cost_bar.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ── Figure 2: cost distribution box-plot ─────────────────────────────────────
def fig_cost_distribution(raw_values, out_dir, scenario_label):
    models = list(raw_values.keys())
    data   = [raw_values[m] for m in models]
    labels = [MODEL_LABELS.get(m, m) for m in models]
    colors = [MODEL_COLORS.get(m, "#888888") for m in models]

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(models)), 5), constrained_layout=True)
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    for i, vals in enumerate(data, start=1):
        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=28, color="black", alpha=0.5, zorder=3)

    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Community cost [EUR/day]", fontsize=10)
    ax.set_title(f"Cost Distribution Across Seeds – {scenario_label}", fontsize=11)
    ax.grid(axis="y", alpha=0.25)

    out_path = out_dir / "fig2_cost_distribution.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ── Figure 3: % gain vs reference ────────────────────────────────────────────
def fig_gain_vs_reference(stats, reference, out_dir, scenario_label):
    ref_mean = stats[reference]["mean"]
    models   = [m for m in stats if m != reference]
    gains    = [_gain_pct(ref_mean, stats[m]["mean"]) for m in models]
    labels   = [MODEL_LABELS.get(m, m) for m in models]
    colors   = ["#2ca02c" if g >= 0 else "#d62728" for g in gains]

    fig, ax = plt.subplots(figsize=(max(5, 2 * len(models)), 5), constrained_layout=True)
    x = np.arange(len(models))
    bars = ax.bar(x, gains, color=colors, width=0.5)
    ax.axhline(0.0, color="black", linewidth=1.0)

    for bar, g in zip(bars, gains):
        yoff = 0.3 if g >= 0 else -0.8
        ax.text(bar.get_x() + bar.get_width() / 2,
                g + yoff,
                f"{g:+.2f}%",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ref_label = MODEL_LABELS.get(reference, reference)
    ax.set_ylabel(f"Cost reduction vs {ref_label} (%)", fontsize=10)
    ax.set_title(f"Cost Gain Relative to {ref_label} – {scenario_label}", fontsize=11)
    ax.grid(axis="y", alpha=0.25)

    out_path = out_dir / "fig3_gain_vs_reference.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ── Markdown table ────────────────────────────────────────────────────────────
def write_markdown_table(stats, reference, out_dir, scenario_label):
    ref_mean = stats[reference]["mean"]
    lines = []
    lines.append(f"# Model Comparison – {scenario_label}\n")
    lines.append(f"Reference model: **{MODEL_LABELS.get(reference, reference)}**\n")
    lines.append("")
    lines.append("| Model | N seeds | Mean cost | Std | Min | Max | Gain vs ref (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m, s in stats.items():
        gain = _gain_pct(ref_mean, s["mean"])
        label = MODEL_LABELS.get(m, m)
        ref_mark = " *(ref)*" if m == reference else ""
        lines.append(
            f"| {label}{ref_mark} | {s['n']} "
            f"| {s['mean']:.4f} | {s['std']:.4f} "
            f"| {s['min']:.4f} | {s['max']:.4f} "
            f"| {gain:+.2f}% |"
        )
    lines.append("")
    lines.append("*Gain = (ref_mean − model_mean) / ref_mean × 100 — positive means model is cheaper.*")

    out_path = out_dir / "thesis_table.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate thesis comparison report from seed-sweep CSV.")
    parser.add_argument("--csv",       required=True,      help="Path to seed_sweep rows CSV.")
    parser.add_argument("--out_dir",   default="results_lite/thesis_report")
    parser.add_argument("--scenario",  default="Battery Model Comparison", help="Scenario label for plot titles.")
    parser.add_argument("--reference", default="linear",   help="Reference model for gain calculation.")
    parser.add_argument("--models",    default="",         help="Comma-sep ordered model list (default: all in CSV).")
    args = parser.parse_args()

    csv_path  = Path(args.csv).resolve()
    out_dir   = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(csv_path)
    if args.models:
        model_order = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        seen = {}
        for r in rows:
            seen[r["model"]] = True
        model_order = list(seen.keys())

    stats, raw_values = _aggregate(rows, model_order)

    if args.reference not in stats:
        raise ValueError(f"Reference model '{args.reference}' not found in CSV. Available: {list(stats)}")

    f1 = fig_mean_cost_bar(stats, out_dir, args.scenario)
    f2 = fig_cost_distribution(raw_values, out_dir, args.scenario)
    f3 = fig_gain_vs_reference(stats, args.reference, out_dir, args.scenario)
    md = write_markdown_table(stats, args.reference, out_dir, args.scenario)

    summary = {
        "scenario": args.scenario,
        "reference": args.reference,
        "models": stats,
        "figures": {
            "mean_cost_bar":    str(f1),
            "cost_distribution": str(f2),
            "gain_vs_reference": str(f3),
        },
        "table_md": str(md),
    }
    json_out = out_dir / "summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] Figures and report saved to: {out_dir}")
    print(f"  {f1.name}")
    print(f"  {f2.name}")
    print(f"  {f3.name}")
    print(f"  {md.name}")
    print(f"  summary.json")


if __name__ == "__main__":
    main()
