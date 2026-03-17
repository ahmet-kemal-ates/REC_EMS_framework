import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASES = [
    {"id": "off_np_14", "sim": "offline", "parallel": "no", "window_days": 14},
    {"id": "off_np_28", "sim": "offline", "parallel": "no", "window_days": 28},
    {"id": "on_np_14", "sim": "online", "parallel": "no", "window_days": 14},
    {"id": "on_np_28", "sim": "online", "parallel": "no", "window_days": 28},
    {"id": "off_p_14", "sim": "offline", "parallel": "yes", "window_days": 14},
    {"id": "off_p_28", "sim": "offline", "parallel": "yes", "window_days": 28},
    {"id": "on_p_14", "sim": "online", "parallel": "yes", "window_days": 14},
    {"id": "on_p_28", "sim": "online", "parallel": "yes", "window_days": 28},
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


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals):
    if len(vals) <= 1:
        return 0.0
    mu = _mean(vals)
    return math.sqrt(sum((x - mu) ** 2 for x in vals) / (len(vals) - 1))


def _pct_gain(linear_val, ennc_val):
    if linear_val == 0:
        return 0.0
    return (linear_val - ennc_val) / linear_val * 100.0


def _read_cost(path: Path, sim: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    if sim == "offline":
        return float(data["community"]["min_cost"])
    return float(data["mean_cost_c"])


def _path_for(project_dir: Path, case_id: str, sim: str, model: str, seed: int, tag: str):
    dyn = f"{case_id}_{model}_{tag}{seed}"
    if sim == "offline":
        return project_dir / "results_lite" / "offline" / "hier" / dyn / "test" / "results_exec_0" / "results.json"
    return project_dir / "results_lite" / "online" / "hier" / dyn / "test" / "results_exs" / "results.json"


def _plot_errorbars(summary_rows, out_dir: Path):
    labels = [r["case_id"] for r in summary_rows]
    x = np.arange(len(labels))
    width = 0.38
    lin_m = [r["linear_mean"] for r in summary_rows]
    lin_s = [r["linear_std"] for r in summary_rows]
    en_m = [r["ennc_mean"] for r in summary_rows]
    en_s = [r["ennc_std"] for r in summary_rows]

    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(x - width / 2, lin_m, width=width, yerr=lin_s, capsize=3, label="Linear", color="#1f77b4")
    ax.bar(x + width / 2, en_m, width=width, yerr=en_s, capsize=3, label="ENNC-lite", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Cost (mean ± std)")
    ax.set_title("Seed Robustness by Case")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    p = out_dir / "figure_7_robustness_errorbars.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def main():
    parser = argparse.ArgumentParser(description="Summarize seed robustness for selected cases from existing run outputs.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/case_matrix_report")
    parser.add_argument("--cases", default="off_np_28,on_np_14")
    parser.add_argument("--seeds", default="10,11,12")
    parser.add_argument("--tag", default="s", help="dynamic_dir seed prefix, uses '<tag><seed>' (default: s).")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_cases = _pick_cases(args.cases)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    rows = []
    for c in selected_cases:
        for seed in seeds:
            for model in ("linear", "ennc_lite"):
                p = _path_for(project_dir, c["id"], c["sim"], model, seed, args.tag)
                if not p.exists():
                    raise FileNotFoundError(f"Missing run result: {p}")
                cost = _read_cost(p, c["sim"])
                rows.append(
                    {
                        "case_id": c["id"],
                        "simulation": c["sim"],
                        "parallel": c["parallel"],
                        "window_days": c["window_days"],
                        "seed": seed,
                        "model": model,
                        "cost": cost,
                        "path": str(p),
                    }
                )

    rows_csv = out_dir / "robustness_rows.csv"
    with rows_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["case_id", "simulation", "parallel", "window_days", "seed", "model", "cost", "path"],
        )
        w.writeheader()
        w.writerows(rows)

    summary_rows = []
    for c in selected_cases:
        lin = [r["cost"] for r in rows if r["case_id"] == c["id"] and r["model"] == "linear"]
        en = [r["cost"] for r in rows if r["case_id"] == c["id"] and r["model"] == "ennc_lite"]
        summary_rows.append(
            {
                "case_id": c["id"],
                "simulation": c["sim"],
                "parallel": c["parallel"],
                "window_days": c["window_days"],
                "n_seeds": len(seeds),
                "linear_mean": _mean(lin),
                "linear_std": _std(lin),
                "ennc_mean": _mean(en),
                "ennc_std": _std(en),
                "gain_pct_mean": _pct_gain(_mean(lin), _mean(en)),
            }
        )

    summary_csv = out_dir / "robustness_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "simulation",
                "parallel",
                "window_days",
                "n_seeds",
                "linear_mean",
                "linear_std",
                "ennc_mean",
                "ennc_std",
                "gain_pct_mean",
            ],
        )
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = out_dir / "robustness_summary.json"
    summary_json.write_text(json.dumps({"cases": summary_rows}, indent=2), encoding="utf-8")
    fig = _plot_errorbars(summary_rows, out_dir)

    md = out_dir / "robustness_report.md"
    lines = [
        "# Robustness Summary",
        "",
        "| Case | Sim | Parallel | Window | N seeds | Linear mean | Linear std | ENNC mean | ENNC std | Gain % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['case_id']} | {r['simulation']} | {r['parallel']} | {r['window_days']} | {r['n_seeds']} | "
            f"{r['linear_mean']:.4f} | {r['linear_std']:.4f} | {r['ennc_mean']:.4f} | {r['ennc_std']:.4f} | "
            f"{r['gain_pct_mean']:.2f}% |"
        )
    lines += ["", f"![Robustness]({fig.name})"]
    md.write_text("\n".join(lines), encoding="utf-8")

    print(rows_csv)
    print(summary_csv)
    print(summary_json)
    print(md)
    print(fig)


if __name__ == "__main__":
    main()
