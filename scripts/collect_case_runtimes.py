import argparse
import csv
import json
import subprocess
import sys
import time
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


def _cfg_for(case_id: str, model: str) -> str:
    if case_id.startswith("off_"):
        return "ENNC/configs/data_linear_regular_fast.json" if model == "linear" else "ENNC/configs/data_ennc_lite_regular_fast.json"
    if case_id.endswith("_14"):
        return "ENNC/configs/data_linear_online_w14.json" if model == "linear" else "ENNC/configs/data_ennc_lite_online_w14.json"
    return "ENNC/configs/data_linear_online_w28.json" if model == "linear" else "ENNC/configs/data_ennc_lite_online_w28.json"


def _run_timed(project_dir: Path, case: dict, model: str, suffix: str):
    dynamic_dir = f"{case['id']}_{model}_{suffix}"
    cmd = [
        sys.executable,
        "main.py",
        "--num_MGs",
        "2",
        "--data_file",
        _cfg_for(case["id"], model),
        "--simulation",
        case["sim"],
        "--approach",
        "hier",
        "--execution",
        "1",
        "--parallelization",
        case["parallel"],
        "--save_dir",
        "results_lite",
        "--dynamic_dir",
        dynamic_dir,
    ]
    if case["sim"] == "offline":
        cmd.extend(["--offline_train_days", str(case["window_days"])])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(project_dir), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed {case['id']} {model}\n"
            f"STDOUT tail:\n{proc.stdout[-2000:]}\n"
            f"STDERR tail:\n{proc.stderr[-2000:]}"
        )
    return dynamic_dir, round(dt, 3)


def _pct(base: float, new: float) -> float:
    if base == 0:
        return 0.0
    return (base - new) / base * 100.0


def _plot_runtime(summary_rows, out_dir: Path):
    labels = [r["case_id"] for r in summary_rows]
    x = np.arange(len(labels))
    width = 0.38
    lin = [r["linear_elapsed_sec"] for r in summary_rows]
    en = [r["ennc_elapsed_sec"] for r in summary_rows]
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(x - width / 2, lin, width=width, label="Linear", color="#1f77b4")
    ax.bar(x + width / 2, en, width=width, label="ENNC-lite", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Elapsed Time (s)")
    ax.set_title("Runtime by Case (Linear vs ENNC-lite)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    p = out_dir / "figure_5_runtime_grouped.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def _plot_runtime_gain(summary_rows, out_dir: Path):
    labels = [r["case_id"] for r in summary_rows]
    vals = [r["ennc_time_gain_pct_vs_linear"] for r in summary_rows]
    x = np.arange(len(labels))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    bars = ax.bar(x, vals, color=colors)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("ENNC-lite Runtime Gain vs Linear (%)")
    ax.set_title("Runtime Gain per Case")
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    p = out_dir / "figure_6_runtime_gain_pct.png"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def main():
    parser = argparse.ArgumentParser(description="Collect runtime for selected cases by rerunning each model.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/case_matrix_report")
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case ids (e.g. off_np_28,on_np_14) or 'all'.",
    )
    parser.add_argument("--suffix", default="rt", help="dynamic_dir suffix used for runtime runs.")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_cases = _pick_cases(args.cases)

    rows = []
    for case in selected_cases:
        for model in ("linear", "ennc_lite"):
            dyn, elapsed = _run_timed(project_dir, case, model, args.suffix)
            rows.append(
                {
                    "case_id": case["id"],
                    "simulation": case["sim"],
                    "parallel": case["parallel"],
                    "window_days": case["window_days"],
                    "model": model,
                    "elapsed_sec": elapsed,
                    "dynamic_dir": dyn,
                }
            )
            print(f"[ok] {case['id']} {model} elapsed={elapsed:.3f}s")

    rows_csv = out_dir / "runtime_rows.csv"
    with rows_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["case_id", "simulation", "parallel", "window_days", "model", "elapsed_sec", "dynamic_dir"],
        )
        w.writeheader()
        w.writerows(rows)

    summary = []
    for case in selected_cases:
        lin = next(r for r in rows if r["case_id"] == case["id"] and r["model"] == "linear")
        en = next(r for r in rows if r["case_id"] == case["id"] and r["model"] == "ennc_lite")
        summary.append(
            {
                "case_id": case["id"],
                "simulation": case["sim"],
                "parallel": case["parallel"],
                "window_days": case["window_days"],
                "linear_elapsed_sec": lin["elapsed_sec"],
                "ennc_elapsed_sec": en["elapsed_sec"],
                "delta_elapsed_sec": lin["elapsed_sec"] - en["elapsed_sec"],
                "ennc_time_gain_pct_vs_linear": _pct(lin["elapsed_sec"], en["elapsed_sec"]),
            }
        )

    summary_csv = out_dir / "runtime_case_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "simulation",
                "parallel",
                "window_days",
                "linear_elapsed_sec",
                "ennc_elapsed_sec",
                "delta_elapsed_sec",
                "ennc_time_gain_pct_vs_linear",
            ],
        )
        w.writeheader()
        w.writerows(summary)

    summary_json = out_dir / "runtime_case_summary.json"
    summary_json.write_text(json.dumps({"cases": summary}, indent=2), encoding="utf-8")

    fig_runtime = _plot_runtime(summary, out_dir)
    fig_gain = _plot_runtime_gain(summary, out_dir)

    md = out_dir / "runtime_report.md"
    lines = [
        "# Runtime Case Report",
        "",
        "| Case | Sim | Parallel | Window | Linear (s) | ENNC-lite (s) | Delta (s) | ENNC Runtime Gain % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['case_id']} | {r['simulation']} | {r['parallel']} | {r['window_days']} | "
            f"{r['linear_elapsed_sec']:.3f} | {r['ennc_elapsed_sec']:.3f} | {r['delta_elapsed_sec']:.3f} | "
            f"{r['ennc_time_gain_pct_vs_linear']:.2f}% |"
        )
    lines += ["", f"![Runtime Grouped]({fig_runtime.name})", "", f"![Runtime Gain]({fig_gain.name})"]
    md.write_text("\n".join(lines), encoding="utf-8")

    print(rows_csv)
    print(summary_csv)
    print(summary_json)
    print(md)
    print(fig_runtime)
    print(fig_gain)


if __name__ == "__main__":
    main()
