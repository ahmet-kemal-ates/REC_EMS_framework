import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASES = [
    {"id": "off_np_14", "label": "Offline | No Parallel | 14d", "sim": "offline", "parallel": "no", "window_days": 14},
    {"id": "off_np_28", "label": "Offline | No Parallel | 28d", "sim": "offline", "parallel": "no", "window_days": 28},
    {"id": "on_np_14", "label": "Online | No Parallel | 14d", "sim": "online", "parallel": "no", "window_days": 14},
    {"id": "on_np_28", "label": "Online | No Parallel | 28d", "sim": "online", "parallel": "no", "window_days": 28},
    {"id": "off_p_14", "label": "Offline | Parallel | 14d", "sim": "offline", "parallel": "yes", "window_days": 14},
    {"id": "off_p_28", "label": "Offline | Parallel | 28d", "sim": "offline", "parallel": "yes", "window_days": 28},
    {"id": "on_p_14", "label": "Online | Parallel | 14d", "sim": "online", "parallel": "yes", "window_days": 14},
    {"id": "on_p_28", "label": "Online | Parallel | 28d", "sim": "online", "parallel": "yes", "window_days": 28},
]


def _pick_cases(cases_arg: str):
    by_id = {c["id"]: c for c in CASES}
    if not cases_arg or cases_arg.strip().lower() == "all":
        return CASES
    picked = []
    for raw in cases_arg.split(","):
        cid = raw.strip()
        if not cid:
            continue
        if cid not in by_id:
            raise ValueError(f"Unknown case id '{cid}'. Available: {', '.join(by_id)}")
        picked.append(by_id[cid])
    if not picked:
        raise ValueError("No valid case ids provided.")
    return picked


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pct_gain(linear_val: float, ennc_val: float) -> float:
    if linear_val == 0:
        return 0.0
    return (linear_val - ennc_val) / linear_val * 100.0


def _read_costs(project_dir: Path, case_id: str, model: str, sim: str):
    if sim == "offline":
        p = project_dir / "results_lite" / "offline" / "hier" / f"{case_id}_{model}" / "test" / "results_exec_0" / "results.json"
        d = _load_json(p)["community"]
        return p, d["min_cost"], d["min_daily_cost"], d["min_monthly_cost"]
    p = project_dir / "results_lite" / "online" / "hier" / f"{case_id}_{model}" / "test" / "results_exs" / "results.json"
    d = _load_json(p)
    return p, d["mean_cost_c"], d["mean_daily_cost_c"], d["mean_monthly_cost_c"]


def _build_rows(project_dir: Path, selected_cases):
    rows = []
    for c in selected_cases:
        p_lin, lin_cost, lin_daily, lin_monthly = _read_costs(project_dir, c["id"], "linear", c["sim"])
        p_en, en_cost, en_daily, en_monthly = _read_costs(project_dir, c["id"], "ennc_lite", c["sim"])
        rows.append(
            {
                "case_id": c["id"],
                "label": c["label"],
                "simulation": c["sim"],
                "parallel": c["parallel"],
                "window_days": c["window_days"],
                "linear_cost": float(lin_cost),
                "ennc_cost": float(en_cost),
                "delta_abs_cost": float(lin_cost - en_cost),
                "delta_pct_cost": float(_pct_gain(lin_cost, en_cost)),
                "linear_daily_cost": float(lin_daily),
                "ennc_daily_cost": float(en_daily),
                "delta_abs_daily": float(lin_daily - en_daily),
                "delta_pct_daily": float(_pct_gain(lin_daily, en_daily)),
                "linear_monthly_cost": float(lin_monthly),
                "ennc_monthly_cost": float(en_monthly),
                "delta_abs_monthly": float(lin_monthly - en_monthly),
                "delta_pct_monthly": float(_pct_gain(lin_monthly, en_monthly)),
                "linear_path": str(p_lin),
                "ennc_path": str(p_en),
            }
        )
    return rows


def _write_csv(rows, path: Path):
    cols = [
        "case_id",
        "label",
        "simulation",
        "parallel",
        "window_days",
        "linear_cost",
        "ennc_cost",
        "delta_abs_cost",
        "delta_pct_cost",
        "linear_daily_cost",
        "ennc_daily_cost",
        "delta_abs_daily",
        "delta_pct_daily",
        "linear_monthly_cost",
        "ennc_monthly_cost",
        "delta_abs_monthly",
        "delta_pct_monthly",
        "linear_path",
        "ennc_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _plot_grouped_cost(rows, out_dir: Path):
    labels = [r["case_id"] for r in rows]
    x = np.arange(len(labels))
    width = 0.38
    lin = [r["linear_cost"] for r in rows]
    en = [r["ennc_cost"] for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(x - width / 2, lin, width=width, label="Linear", color="#1f77b4")
    ax.bar(x + width / 2, en, width=width, label="ENNC-lite", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Cost")
    ax.set_title("Linear vs ENNC-lite Cost by Case")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    p = out_dir / "figure_1_grouped_cost.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def _plot_delta_pct(rows, out_dir: Path):
    labels = [r["case_id"] for r in rows]
    vals = [r["delta_pct_cost"] for r in rows]
    x = np.arange(len(labels))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    bars = ax.bar(x, vals, color=colors)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("ENNC-lite Gain vs Linear (%)")
    ax.set_title("Relative Cost Gain per Case")
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    p = out_dir / "figure_2_delta_pct.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def _plot_monthly(rows, out_dir: Path):
    labels = [r["case_id"] for r in rows]
    x = np.arange(len(labels))
    width = 0.38
    lin = [r["linear_monthly_cost"] for r in rows]
    en = [r["ennc_monthly_cost"] for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(x - width / 2, lin, width=width, label="Linear", color="#1f77b4")
    ax.bar(x + width / 2, en, width=width, label="ENNC-lite", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Monthly-Equivalent Cost")
    ax.set_title("Monthly-Equivalent Cost by Case")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    p = out_dir / "figure_3_grouped_monthly.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def _plot_heatmap(rows, out_dir: Path):
    order_rows = [("offline", "no"), ("offline", "yes"), ("online", "no"), ("online", "yes")]
    windows = [14, 28]
    need = {(s, p, w) for s, p in order_rows for w in windows}
    have = {(r["simulation"], r["parallel"], r["window_days"]) for r in rows}
    if not need.issubset(have):
        return None
    m = np.zeros((len(order_rows), len(windows)), dtype=float)
    for i, rc in enumerate(order_rows):
        for j, w in enumerate(windows):
            rec = next(r for r in rows if r["simulation"] == rc[0] and r["parallel"] == rc[1] and r["window_days"] == w)
            m[i, j] = rec["delta_pct_cost"]
    fig, ax = plt.subplots(figsize=(6, 4.8), constrained_layout=True)
    im = ax.imshow(m, cmap="RdYlGn")
    ax.set_xticks(np.arange(len(windows)))
    ax.set_xticklabels([str(w) for w in windows])
    ax.set_yticks(np.arange(len(order_rows)))
    ax.set_yticklabels([f"{s}-{p}" for s, p in order_rows])
    ax.set_xlabel("Window Days")
    ax.set_ylabel("Simulation-Parallel")
    ax.set_title("ENNC-lite Gain Heatmap (%)")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}%", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.9)
    p = out_dir / "figure_4_gain_heatmap.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def _write_markdown(rows, out_md: Path, figs):
    ranked = sorted(rows, key=lambda r: r["delta_pct_cost"], reverse=True)
    lines = [
        "# ENNC-lite vs Linear Case Matrix",
        "",
        "## Main Table",
        "",
        "| Case | Sim | Parallel | Window | Linear Cost | ENNC-lite Cost | Delta | Gain % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case_id']} | {r['simulation']} | {r['parallel']} | {r['window_days']} | "
            f"{r['linear_cost']:.4f} | {r['ennc_cost']:.4f} | {r['delta_abs_cost']:.4f} | {r['delta_pct_cost']:.2f}% |"
        )

    lines += [
        "",
        "## Ranking (Best ENNC-lite Gain First)",
        "",
        "| Rank | Case | Gain % |",
        "|---:|---|---:|",
    ]
    for i, r in enumerate(ranked, start=1):
        lines.append(f"| {i} | {r['case_id']} | {r['delta_pct_cost']:.2f}% |")

    lines += [
        "",
        "## Figures",
        "",
        f"![Grouped Cost]({figs['cost'].name})",
        "",
        f"![Delta Percent]({figs['delta'].name})",
        "",
        f"![Grouped Monthly]({figs['monthly'].name})",
        "",
    ]
    if figs.get("heatmap") is not None:
        lines += [
            f"![Gain Heatmap]({figs['heatmap'].name})",
            "",
        ]
    lines += [
        "## Notes",
        "- Positive gain means ENNC-lite has lower cost than linear.",
        "- Online no-PV derived metrics are not emphasized due to known aggregation issues in the current main.py.",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generate merged comparison tables and figures for selected cases.")
    parser.add_argument("--project_dir", default=".", help="Project root containing results_lite/")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/case_matrix_report")
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case ids (e.g. off_np_28,on_np_14) or 'all'.",
    )
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_cases = _pick_cases(args.cases)

    rows = _build_rows(project_dir, selected_cases)
    csv_path = out_dir / "comparison_summary.csv"
    json_path = out_dir / "comparison_summary.json"
    md_path = out_dir / "comparison_report.md"

    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps({"cases": rows}, indent=2), encoding="utf-8")

    figs = {
        "cost": _plot_grouped_cost(rows, out_dir),
        "delta": _plot_delta_pct(rows, out_dir),
        "monthly": _plot_monthly(rows, out_dir),
        "heatmap": _plot_heatmap(rows, out_dir),
    }
    _write_markdown(rows, md_path, figs)

    print(csv_path)
    print(json_path)
    print(md_path)
    for p in figs.values():
        print(p)


if __name__ == "__main__":
    main()
