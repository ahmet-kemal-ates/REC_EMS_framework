"""
thesis_report.py  --  Thesis-quality comparison figures for the CIPAR REC HEMS.

Reads runs.csv produced by main_thesis.py and generates:
    fig1_cost_by_scenario.pdf/png   grouped bar: mean cost, offline vs online
    fig2_gain_vs_linear.pdf/png     horizontal bar: % cost reduction vs Linear
    fig3_parallelization.pdf/png    par vs no-par stability per model
    fig4_cost_distribution.pdf/png  box-plots across seeds
    thesis_table.md                 publication-ready Markdown table

Usage (from framework root):
    py -3 scripts/thesis_report.py --csv results/thesis_YYYYMMDD/runs.csv
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Style ─────────────────────────────────────────────────────────────────────

PALETTE = {
    "linear":    "steelblue",
    "empirical": "mediumpurple",
    "ennc_lite": "darkorange",
    "kan":       "seagreen",
}
LABELS = {
    "linear":    "Linear",
    "empirical": "Empirical",
    "ennc_lite": "ENNC-lite",
    "kan":       "KAN",
}

plt.rcParams.update({
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "legend.fontsize":  10,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})


def _save(fig, out_dir: Path, stem: str):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)


# ── Data loading ──────────────────────────────────────────────────────────────

def _load(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0, "std": 0, "min": 0, "max": 0, "n": 0, "values": []}
    return {
        "mean":   statistics.mean(values),
        "std":    statistics.stdev(values) if len(values) > 1 else 0.0,
        "min":    min(values),
        "max":    max(values),
        "n":      len(values),
        "values": values,
    }


def _group(rows: list[dict]) -> dict:
    """
    Returns nested dict:
        data[model][simulation][par] = stats_dict
    """
    from collections import defaultdict
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        raw[r["model"]][r["simulation"]][r["parallelization"]].append(
            float(r["min_cost"]))
    return {m: {s: {p: _stats(raw[m][s][p])
                    for p in raw[m][s]}
                for s in raw[m]}
            for m in raw}


# ── Figure 1: grouped bar — offline vs online, per model ─────────────────────

def fig_cost_by_scenario(data: dict, models: list, out_dir: Path):
    sims   = ["offline", "online"]
    n_m    = len(models)
    n_s    = len(sims)
    width  = 0.8 / n_m
    x      = np.arange(n_s)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    for i, model in enumerate(models):
        means, errs = [], []
        for sim in sims:
            # average over all par modes and seeds
            all_vals = []
            for par in data.get(model, {}).get(sim, {}).values():
                all_vals.extend(par["values"])
            s = _stats(all_vals)
            means.append(s["mean"])
            errs.append(s["std"])

        offset = (i - n_m / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width=width * 0.9,
                      color=PALETTE.get(model, "gray"),
                      label=LABELS.get(model, model),
                      yerr=errs, capsize=4,
                      error_kw={"elinewidth": 1.2, "ecolor": "black"})
        for bar, mean in zip(bars, means):
            if mean > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(errs + [0]) * 0.1,
                        f"{mean:.3f}", ha="center", va="bottom",
                        fontsize=8, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(["Offline (90 d)", "Online (14 d window)"])
    ax.set_ylabel("Mean community cost  [EUR / day]")
    ax.set_title("Battery Model Comparison — Optimised Community Cost")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.4)
    ax.set_ylim(bottom=0)
    _save(fig, out_dir, "fig1_cost_by_scenario")


# ── Figure 2: horizontal bar — % gain vs Linear ───────────────────────────────

def fig_gain_vs_linear(data: dict, models: list, out_dir: Path,
                       reference: str = "linear"):
    sims       = ["offline", "online"]
    non_ref    = [m for m in models if m != reference]
    ref_means  = {}
    for sim in sims:
        all_vals = []
        for par in data.get(reference, {}).get(sim, {}).values():
            all_vals.extend(par["values"])
        ref_means[sim] = _stats(all_vals)["mean"]

    n_m   = len(non_ref)
    n_s   = len(sims)
    fig, axes = plt.subplots(1, n_s, figsize=(5 * n_s, max(3, 1.2 * n_m + 1.5)),
                             constrained_layout=True, sharey=False)
    if n_s == 1:
        axes = [axes]

    for ax, sim in zip(axes, sims):
        gains = []
        colors = []
        for model in non_ref:
            all_vals = []
            for par in data.get(model, {}).get(sim, {}).values():
                all_vals.extend(par["values"])
            mean = _stats(all_vals)["mean"]
            ref  = ref_means[sim]
            g    = (ref - mean) / ref * 100 if ref else 0
            gains.append(g)
            colors.append("#2ca02c" if g >= 0 else "#d62728")

        y      = np.arange(n_m)
        labels = [LABELS.get(m, m) for m in non_ref]
        bars   = ax.barh(y, gains, color=colors, height=0.5)
        ax.axvline(0, color="black", linewidth=1.0)

        for bar, g in zip(bars, gains):
            xoff = 0.2 if g >= 0 else -0.2
            ha   = "left" if g >= 0 else "right"
            ax.text(g + xoff, bar.get_y() + bar.get_height() / 2,
                    f"{g:+.2f}%", va="center", ha=ha, fontsize=9)

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel(f"Cost reduction vs {LABELS.get(reference, reference)}  (%)")
        sim_label = "Offline (90 d)" if sim == "offline" else "Online (14 d window)"
        ax.set_title(sim_label)
        ax.grid(True, axis="x", alpha=0.4)

    fig.suptitle(f"Cost Gain Relative to {LABELS.get(reference, reference)}", fontsize=12)
    _save(fig, out_dir, "fig2_gain_vs_linear")


# ── Figure 3: parallelization stability ───────────────────────────────────────

def fig_parallelization(data: dict, models: list, out_dir: Path):
    sims   = ["offline", "online"]
    fig, axes = plt.subplots(1, len(sims), figsize=(5 * len(sims), 4.5),
                             constrained_layout=True)
    if len(sims) == 1:
        axes = [axes]

    for ax, sim in zip(axes, sims):
        x      = np.arange(len(models))
        width  = 0.35
        par_vals   = []
        nopar_vals = []
        par_errs   = []
        nopar_errs = []

        for model in models:
            s_par   = _stats(data.get(model, {}).get(sim, {}).get("yes", {}).get("values", []))
            s_nopar = _stats(data.get(model, {}).get(sim, {}).get("no",  {}).get("values", []))
            par_vals.append(s_par["mean"])
            nopar_vals.append(s_nopar["mean"])
            par_errs.append(s_par["std"])
            nopar_errs.append(s_nopar["std"])

        ax.bar(x - width / 2, nopar_vals, width, label="No parallelisation",
               color="steelblue", alpha=0.85,
               yerr=nopar_errs, capsize=3, error_kw={"elinewidth": 1})
        ax.bar(x + width / 2, par_vals, width, label="Parallelised",
               color="darkorange", alpha=0.85,
               yerr=par_errs, capsize=3, error_kw={"elinewidth": 1})

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in models])
        ax.set_ylabel("Mean community cost  [EUR / day]")
        sim_label = "Offline (90 d)" if sim == "offline" else "Online (14 d window)"
        ax.set_title(sim_label)
        ax.legend()
        ax.grid(True, axis="y", alpha=0.4)
        ax.set_ylim(bottom=0)

    fig.suptitle("Optimiser Stability: Parallel vs Serial GA Evaluation", fontsize=12)
    _save(fig, out_dir, "fig3_parallelization")


# ── Figure 4: box-plots over seeds ────────────────────────────────────────────

def fig_cost_distribution(data: dict, models: list, out_dir: Path):
    sims = ["offline", "online"]
    fig, axes = plt.subplots(1, len(sims), figsize=(5 * len(sims), 5),
                             constrained_layout=True)
    if len(sims) == 1:
        axes = [axes]

    rng = np.random.default_rng(42)

    for ax, sim in zip(axes, sims):
        all_data   = []
        tick_labels = []
        colors     = []

        for model in models:
            vals = []
            for par in data.get(model, {}).get(sim, {}).values():
                vals.extend(par["values"])
            all_data.append(vals)
            tick_labels.append(LABELS.get(model, model))
            colors.append(PALETTE.get(model, "gray"))

        bp = ax.boxplot(all_data, patch_artist=True, widths=0.5,
                        medianprops={"color": "black", "linewidth": 2.0})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        for i, vals in enumerate(all_data, start=1):
            if vals:
                jitter = rng.uniform(-0.15, 0.15, len(vals))
                ax.scatter(np.full(len(vals), i) + jitter, vals,
                           s=30, color="black", alpha=0.55, zorder=3)

        ax.set_xticklabels(tick_labels)
        ax.set_ylabel("Community cost  [EUR / day]")
        sim_label = "Offline (90 d)" if sim == "offline" else "Online (14 d window)"
        ax.set_title(sim_label)
        ax.grid(True, axis="y", alpha=0.4)

    fig.suptitle("Cost Distribution Across Seeds", fontsize=12)
    _save(fig, out_dir, "fig4_cost_distribution")


# ── Markdown table ────────────────────────────────────────────────────────────

def write_table(data: dict, models: list, out_dir: Path, reference: str = "linear"):
    lines = ["# Thesis Battery Model Comparison\n",
             f"Reference: **{LABELS.get(reference, reference)}**\n",
             ""]

    for sim in ["offline", "online"]:
        sim_label = "Offline (90-day)" if sim == "offline" else "Online (14-day window)"
        lines.append(f"## {sim_label}\n")
        lines.append("| Model | N | Mean cost | Std | Min | Max | Gain vs Linear |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")

        ref_vals = []
        for par in data.get(reference, {}).get(sim, {}).values():
            ref_vals.extend(par["values"])
        ref_mean = _stats(ref_vals)["mean"]

        for model in models:
            all_vals = []
            for par in data.get(model, {}).get(sim, {}).values():
                all_vals.extend(par["values"])
            s    = _stats(all_vals)
            gain = (ref_mean - s["mean"]) / ref_mean * 100 if ref_mean else 0
            ref_mark = " *(ref)*" if model == reference else ""
            lines.append(
                f"| {LABELS.get(model, model)}{ref_mark} "
                f"| {s['n']} "
                f"| {s['mean']:.4f} | {s['std']:.4f} "
                f"| {s['min']:.4f} | {s['max']:.4f} "
                f"| {gain:+.2f}% |"
            )
        lines.append("")

    out_path = out_dir / "thesis_table.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate thesis comparison report from runs.csv.")
    parser.add_argument("--csv",       required=True)
    parser.add_argument("--out_dir",   default="")
    parser.add_argument("--reference", default="linear")
    parser.add_argument("--models",    default=",".join(
                            ["linear", "empirical", "ennc_lite", "kan"]))
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    out_dir  = Path(args.out_dir).resolve() if args.out_dir \
               else csv_path.parent / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows   = _load(csv_path)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    # keep only models that appear in the data
    present = {r["model"] for r in rows}
    models  = [m for m in models if m in present]

    data = _group(rows)

    print(f"[*CIPAR*] Generating thesis report -> {out_dir}")
    print(f"          models present: {models}")

    fig_cost_by_scenario(data, models, out_dir)
    print("  [ok]  fig1_cost_by_scenario.pdf/png")

    if args.reference in present:
        fig_gain_vs_linear(data, models, out_dir, reference=args.reference)
        print("  [ok]  fig2_gain_vs_linear.pdf/png")

    fig_parallelization(data, models, out_dir)
    print("  [ok]  fig3_parallelization.pdf/png")

    fig_cost_distribution(data, models, out_dir)
    print("  [ok]  fig4_cost_distribution.pdf/png")

    md = write_table(data, models, out_dir, reference=args.reference)
    print(f"  [ok]  {md.name}")

    # summary JSON
    summary_path = out_dir / "report_summary.json"
    summary = {
        "models": models, "reference": args.reference,
        "scenarios": {
            f"{m}_{s}_par{p}": data.get(m, {}).get(s, {}).get(p, {})
            for m in models for s in ["offline", "online"] for p in ["no", "yes"]
        }
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ok]  report_summary.json")
    print(f"\n  All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
