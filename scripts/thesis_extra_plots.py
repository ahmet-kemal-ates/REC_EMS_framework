"""
thesis_extra_plots.py
---------------------
Four additional thesis-quality figures from the raw results.json files.

    fig5_soe_dispatch.png      -- SoE trajectory + battery dispatch (test day, seed=10)
    fig6_savings_vs_baseline.png -- Optimised cost vs no-PV baseline (savings %)
    fig7_runtime_cost_scatter.png -- Runtime vs cost tradeoff per run
    fig8_seed_strip.png        -- Per-seed strip chart (mean line + individual dots)

Usage:
    py -3 scripts/thesis_extra_plots.py \
        --results_dir results/thesis_20260316_155336 \
        --csv        results/thesis_20260316_155336/runs.csv \
        --out_dir    results/thesis_20260316_155336/report
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Palette / labels ──────────────────────────────────────────────────────────
PALETTE = {
    "linear":    "steelblue",
    "ennc_lite": "darkorange",
    "kan":       "seagreen",
}
LABELS = {
    "linear":    "Linear",
    "ennc_lite": "ENNC-lite",
    "kan":       "KAN",
}
MARKERS = {"offline": "o", "online": "s"}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

DT_MIN  = 15          # minutes per timestep
N_SLOTS = 96          # slots in one day


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _offline_result(results_dir, model, seed, par="no"):
    par_tag = f"par{par}"
    p = (Path(results_dir) / "offline" / "hier"
         / f"{model}_offline_{par_tag}_s{seed}"
         / "test" / "results_exec_0" / "results.json")
    return _load_json(p)


def _save(fig, out_dir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(Path(out_dir) / f"{stem}.{ext}")
    plt.close(fig)


# ── Plot 1: SoE trajectory + battery dispatch ─────────────────────────────────

def fig_soe_dispatch(results_dir, out_dir, models, seed=10):
    """
    2-row figure:
      Row 1: SoE over the test day for MG-0 and MG-1 (one column each)
      Row 2: Battery dispatch power (p_GL_S, last 96 slots) for MG-0 and MG-1
    """
    time_h = np.arange(N_SLOTS) * DT_MIN / 60   # hours 0..24

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    titles_top = ["MG-0  State of Energy (test day)", "MG-1  State of Energy (test day)"]
    titles_bot = ["MG-0  Battery dispatch power (test day)", "MG-1  Battery dispatch power (test day)"]

    for col, mg_key in enumerate(["mg_0", "mg_1"]):
        ax_soe  = axes[0][col]
        ax_disp = axes[1][col]

        for model in models:
            try:
                d    = _offline_result(results_dir, model, seed)
                mg   = d[mg_key]
                soe  = np.array(mg["SoE"])[:N_SLOTS + 1]   # 97 points
                pgls = np.array(mg["p_GL_S"])[-N_SLOTS:]    # last 96 = test day

                t_soe = np.arange(len(soe)) * DT_MIN / 60
                ax_soe.plot(t_soe, soe,
                            color=PALETTE[model], label=LABELS[model], linewidth=1.8)
                ax_disp.step(time_h, pgls,
                             color=PALETTE[model], label=LABELS[model],
                             linewidth=1.5, where="post")
            except Exception as e:
                print(f"  [warn] {model} seed={seed} {mg_key}: {e}")

        # SoE limits
        ax_soe.axhline(0.15, color="red",  linewidth=1.0, linestyle="--", alpha=0.6, label="SoE_min (0.15)")
        ax_soe.axhline(0.95, color="green", linewidth=1.0, linestyle="--", alpha=0.6, label="SoE_max (0.95)")
        ax_soe.set_xlim(0, 24)
        ax_soe.set_ylim(0, 1.05)
        ax_soe.set_xlabel("Time of day [h]")
        ax_soe.set_ylabel("SoE [-]")
        ax_soe.set_title(titles_top[col])
        ax_soe.legend(fontsize=9)
        ax_soe.grid(True, alpha=0.3)
        ax_soe.xaxis.set_major_locator(mticker.MultipleLocator(4))

        # Dispatch
        ax_disp.axhline(0, color="black", linewidth=0.8)
        ax_disp.set_xlim(0, 24)
        ax_disp.set_xlabel("Time of day [h]")
        ax_disp.set_ylabel("Power [kW]")
        ax_disp.set_title(titles_bot[col])
        ax_disp.legend(fontsize=9)
        ax_disp.grid(True, alpha=0.3)
        ax_disp.xaxis.set_major_locator(mticker.MultipleLocator(4))
        # Label charge/discharge
        ylim = ax_disp.get_ylim()
        ax_disp.text(0.5, 0.97, "discharge (+)", transform=ax_disp.transAxes,
                     ha="center", va="top", fontsize=8, color="gray")
        ax_disp.text(0.5, 0.03, "charge (-)", transform=ax_disp.transAxes,
                     ha="center", va="bottom", fontsize=8, color="gray")

    fig.suptitle(f"Battery Trajectory Comparison  (offline, seed={seed})", fontsize=13)
    _save(fig, out_dir, "fig5_soe_dispatch")
    print(f"  [ok]  fig5_soe_dispatch.pdf/png")


# ── Plot 2: Savings vs no-PV baseline ─────────────────────────────────────────

def fig_savings_vs_baseline(results_dir, out_dir, models, seeds=(10, 11, 12)):
    """
    For each model × simulation mode show:
      - no-PV cost (gray) vs mean optimised cost (coloured)
      - savings % annotated on top
    Uses mean across seeds for the optimised cost.
    """
    sims = ["offline", "online"]
    sim_labels = {"offline": "Offline", "online": "Online"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    for ax, sim in zip(axes, sims):
        n = len(models)
        x = np.arange(n)
        width = 0.35

        no_pv_means = []
        opt_means   = []
        opt_stds    = []

        for model in models:
            nopv_vals = []
            opt_vals  = []
            for seed in seeds:
                try:
                    if sim == "offline":
                        d = _offline_result(results_dir, model, seed)
                        nopv_vals.append(d["community"]["no_pv_cost"])
                        opt_vals.append(d["community"]["min_cost"])
                    else:
                        p = (Path(results_dir) / "online" / "hier"
                             / f"{model}_online_parno_s{seed}"
                             / "test" / "results_exs" / "results.json")
                        d = _load_json(p)
                        nopv_vals.append(d["mean_no_pv_cost_c"])
                        opt_vals.append(d["mean_cost_c"])
                except Exception as e:
                    print(f"  [warn] {model} {sim} seed={seed}: {e}")

            no_pv_means.append(float(np.mean(nopv_vals)) if nopv_vals else 0)
            opt_means.append(float(np.mean(opt_vals))   if opt_vals  else 0)
            opt_stds.append(float(np.std(opt_vals, ddof=1)) if len(opt_vals) > 1 else 0)

        # Baseline bars (grey, behind)
        ax.bar(x - width / 2, no_pv_means, width,
               color="lightgrey", edgecolor="grey", label="No-PV baseline", zorder=2)

        # Optimised bars
        for i, (model, mean, std) in enumerate(zip(models, opt_means, opt_stds)):
            ax.bar(x[i] + width / 2, mean, width,
                   color=PALETTE[model], label=LABELS[model],
                   yerr=std, capsize=4,
                   error_kw={"elinewidth": 1.2, "ecolor": "black"},
                   zorder=3)

            # Savings annotation
            if no_pv_means[i] > 0:
                savings = (no_pv_means[i] - mean) / no_pv_means[i] * 100
                ax.text(x[i] + width / 2,
                        mean + std + no_pv_means[i] * 0.02,
                        f"-{savings:.1f}%",
                        ha="center", va="bottom", fontsize=9,
                        color="black", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in models])
        ax.set_ylabel("Community cost  [EUR / day]")
        ax.set_title(f"{sim_labels[sim]}  —  Optimised vs No-PV Baseline")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, axis="y", alpha=0.35)
        ax.set_ylim(bottom=0)

    fig.suptitle("Energy Cost Savings Relative to Unoptimised No-PV Scenario", fontsize=13)
    _save(fig, out_dir, "fig6_savings_vs_baseline")
    print(f"  [ok]  fig6_savings_vs_baseline.pdf/png")


# ── Plot 3: Runtime vs cost scatter ───────────────────────────────────────────

def fig_runtime_cost_scatter(csv_path, out_dir, models):
    rows = _load_csv(csv_path)
    rows = [r for r in rows if r["model"] in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True,
                             sharey=False)

    for ax, sim in zip(axes, ["offline", "online"]):
        sim_rows = [r for r in rows if r["simulation"] == sim]
        sim_label = "Offline" if sim == "offline" else "Online"

        for model in models:
            m_rows = [r for r in sim_rows if r["model"] == model]
            if not m_rows:
                continue
            xs = [float(r["elapsed_sec"]) for r in m_rows]
            ys = [float(r["min_cost"])    for r in m_rows]
            seeds = [str(r["seed"]) for r in m_rows]

            ax.scatter(xs, ys,
                       color=PALETTE[model],
                       s=90, zorder=4,
                       label=LABELS[model],
                       edgecolors="white", linewidths=0.6)
            for x_pt, y_pt, s in zip(xs, ys, seeds):
                ax.annotate(f"s{s}", (x_pt, y_pt),
                            textcoords="offset points", xytext=(5, 3),
                            fontsize=8, color=PALETTE[model])

        ax.set_xlabel("Wall-clock time  [s]")
        ax.set_ylabel("Community cost  [EUR / day]")
        ax.set_title(f"{sim_label}  —  Runtime vs Optimised Cost")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Runtime-Accuracy Tradeoff per Run  (each dot = one seed)", fontsize=13)
    _save(fig, out_dir, "fig7_runtime_cost_scatter")
    print(f"  [ok]  fig7_runtime_cost_scatter.pdf/png")


# ── Plot 4: Per-seed strip chart ───────────────────────────────────────────────

def fig_seed_strip(csv_path, out_dir, models):
    """
    Better than a box-plot with only 3 seeds.
    Shows every individual dot + a bold mean line.
    Offline and online as two panels.
    """
    rows = _load_csv(csv_path)
    rows = [r for r in rows if r["model"] in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    rng = np.random.default_rng(42)

    for ax, sim in zip(axes, ["offline", "online"]):
        sim_rows = [r for r in rows if r["simulation"] == sim]
        sim_label = "Offline (90-day train)" if sim == "offline" else "Online (14-day window)"

        x_pos = np.arange(len(models))

        for i, model in enumerate(x_pos):
            m_rows = [r for r in sim_rows if r["model"] == models[i]]
            if not m_rows:
                continue
            ys  = [float(r["min_cost"]) for r in m_rows]
            jit = rng.uniform(-0.08, 0.08, len(ys))

            # Individual seed dots
            ax.scatter(np.full(len(ys), i) + jit, ys,
                       color=PALETTE[models[i]], s=70, zorder=4,
                       edgecolors="white", linewidths=0.5)

            # Seed labels
            for j, (y_val, jv, r) in enumerate(zip(ys, jit, m_rows)):
                ax.annotate(f"s{r['seed']}", (i + jv, y_val),
                            textcoords="offset points", xytext=(5, 2),
                            fontsize=8, color=PALETTE[models[i]], alpha=0.8)

            # Mean line
            mean_v = float(np.mean(ys))
            ax.hlines(mean_v, i - 0.2, i + 0.2,
                      colors=PALETTE[models[i]], linewidths=2.5, zorder=5)
            ax.text(i + 0.22, mean_v,
                    f"  {mean_v:.4f}",
                    va="center", fontsize=9, color=PALETTE[models[i]], fontweight="bold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels([LABELS[m] for m in models], fontsize=11)
        ax.set_ylabel("Community cost  [EUR / day]")
        ax.set_title(sim_label)
        ax.grid(True, axis="y", alpha=0.3)
        # Tighten y-axis around data
        all_y = [float(r["min_cost"]) for r in sim_rows if r["model"] in models]
        if all_y:
            margin = (max(all_y) - min(all_y)) * 0.5
            ax.set_ylim(min(all_y) - margin, max(all_y) + margin * 1.5)

    fig.suptitle("Per-Seed Cost Spread  (dots = individual seeds, bar = mean)", fontsize=13)
    _save(fig, out_dir, "fig8_seed_strip")
    print(f"  [ok]  fig8_seed_strip.pdf/png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extra thesis plots from raw results.")
    parser.add_argument("--results_dir", required=True,
                        help="Root results directory (e.g. results/thesis_20260316_155336)")
    parser.add_argument("--csv",         required=True,
                        help="Path to runs.csv")
    parser.add_argument("--out_dir",     default="",
                        help="Output directory (default: <results_dir>/report)")
    parser.add_argument("--models",      default="linear,ennc_lite,kan")
    parser.add_argument("--seed",        type=int, default=10,
                        help="Representative seed for trajectory plots")
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    csv_path    = Path(args.csv).resolve()
    out_dir     = Path(args.out_dir).resolve() if args.out_dir \
                  else results_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"[*CIPAR*] Extra plots -> {out_dir}")
    print(f"          models: {models}  trajectory seed: {args.seed}")

    fig_soe_dispatch(results_dir, out_dir, models, seed=args.seed)
    fig_savings_vs_baseline(results_dir, out_dir, models)
    fig_runtime_cost_scatter(csv_path, out_dir, models)
    fig_seed_strip(csv_path, out_dir, models)

    print(f"\n  All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
