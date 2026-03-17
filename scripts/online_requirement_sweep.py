import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt


CASES = {
    "on_np_14": {"parallel": "no", "online_window": 14},
    "on_np_28": {"parallel": "no", "online_window": 28},
    "on_p_14": {"parallel": "yes", "online_window": 14},
    "on_p_28": {"parallel": "yes", "online_window": 28},
}


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _pick_cases(raw: str):
    if not raw or raw.strip().lower() == "all":
        return list(CASES.keys())
    out = []
    for c in raw.split(","):
        cid = c.strip()
        if not cid:
            continue
        if cid not in CASES:
            raise ValueError(f"Unknown case '{cid}'. Available: {', '.join(CASES.keys())}")
        out.append(cid)
    if not out:
        raise ValueError("No valid cases provided.")
    return out


def _parse_int_list(raw: str):
    vals = []
    for x in raw.split(","):
        s = x.strip()
        if s:
            vals.append(int(s))
    if not vals:
        raise ValueError("Expected at least one integer value.")
    return vals


def _mk_cfg(
    base_cfg: Path,
    *,
    seed: int,
    parallel: str,
    online_window: int,
    pop_size: int,
    generations: int,
) -> Path:
    cfg = _load_json(base_cfg)
    cfg["global"]["Seed"] = int(seed)
    cfg["global"]["Simulation"] = "online"
    cfg["global"]["Parallelization"] = parallel
    cfg["global"]["Online window"] = int(online_window)
    mp = cfg["optimization_params"]["meta_params"]
    mp["population_size"] = int(pop_size)
    mp["number_generations"] = int(generations)
    mp["number_elite"] = max(1, min(int(mp.get("number_elite", 1)), int(pop_size)))

    fd, tmp_name = tempfile.mkstemp(prefix="cfg_online_req_", suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    _save_json(tmp_path, cfg)
    return tmp_path


def _run_online_case(
    project_dir: Path,
    *,
    cfg_path: Path,
    num_mgs: int,
    parallel: str,
    save_dir: str,
    dynamic_dir: str,
):
    cmd = [
        sys.executable,
        "main.py",
        "--num_MGs",
        str(num_mgs),
        "--data_file",
        str(cfg_path),
        "--simulation",
        "online",
        "--approach",
        "hier",
        "--execution",
        "1",
        "--parallelization",
        parallel,
        "--save_dir",
        save_dir,
        "--dynamic_dir",
        dynamic_dir,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(project_dir), capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"main.py failed for {dynamic_dir}\n"
            f"STDOUT tail:\n{proc.stdout[-2000:]}\n"
            f"STDERR tail:\n{proc.stderr[-2000:]}"
        )

    res_path = (
        project_dir
        / save_dir
        / "online"
        / "hier"
        / dynamic_dir
        / "test"
        / "results_exs"
        / "results.json"
    )
    d = _load_json(res_path)
    return round(elapsed, 3), float(d["mean_cost_c"]), float(d["mean_monthly_cost_c"])


def _pct_gain(base: float, new: float):
    if base == 0:
        return 0.0
    return (base - new) / base * 100.0


def _write_csv(path: Path, rows, cols):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _plot_case_tradeoff(case_rows, out_png: Path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.axvline(1, color="black", linewidth=0.9)

    for r in case_rows:
        label = f"p{r['population_size']}-g{r['number_generations']}"
        color = "#2ca02c" if r["runtime_ratio_ennc_over_linear"] <= 1 else "#d62728"
        ax.scatter(
            r["runtime_ratio_ennc_over_linear"],
            r["cost_gain_pct_ennc_vs_linear"],
            color=color,
            s=50,
            alpha=0.85,
        )
        ax.text(
            r["runtime_ratio_ennc_over_linear"],
            r["cost_gain_pct_ennc_vs_linear"],
            f" {label}",
            fontsize=8,
            va="bottom",
        )

    ax.set_xlabel("Runtime Ratio (ENNC-lite / Linear)")
    ax.set_ylabel("Cost Gain % (ENNC-lite vs Linear)")
    ax.set_title(f"Online Requirement Tradeoff: {case_rows[0]['case_id']}")
    ax.grid(alpha=0.25)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep online GA settings to evaluate ENNC-lite vs linear runtime/cost feasibility."
    )
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--save_dir", default="results_lite")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/online_requirement")
    parser.add_argument("--cases", default="on_np_14,on_p_14")
    parser.add_argument("--pops", default="4,6,8")
    parser.add_argument("--gens", default="2,3,4")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--num_mgs", type=int, default=2)
    parser.add_argument("--tag", default="req")
    parser.add_argument("--max_runtime_ratio", type=float, default=1.20)
    parser.add_argument("--min_cost_gain_pct", type=float, default=0.0)
    parser.add_argument("--linear_cfg_14", default="ENNC/configs/data_linear_online_w14.json")
    parser.add_argument("--linear_cfg_28", default="ENNC/configs/data_linear_online_w28.json")
    parser.add_argument("--ennc_cfg_14", default="ENNC/configs/data_ennc_lite_online_w14.json")
    parser.add_argument("--ennc_cfg_28", default="ENNC/configs/data_ennc_lite_online_w28.json")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    case_ids = _pick_cases(args.cases)
    pops = _parse_int_list(args.pops)
    gens = _parse_int_list(args.gens)

    linear_cfg = {
        14: (project_dir / args.linear_cfg_14).resolve(),
        28: (project_dir / args.linear_cfg_28).resolve(),
    }
    ennc_cfg = {
        14: (project_dir / args.ennc_cfg_14).resolve(),
        28: (project_dir / args.ennc_cfg_28).resolve(),
    }

    rows_raw = []
    tmp_files = []
    try:
        for case_id in case_ids:
            c = CASES[case_id]
            for pop in pops:
                for gen in gens:
                    for model in ("linear", "ennc_lite"):
                        cfg_base = linear_cfg[c["online_window"]] if model == "linear" else ennc_cfg[c["online_window"]]
                        cfg_tmp = _mk_cfg(
                            cfg_base,
                            seed=args.seed,
                            parallel=c["parallel"],
                            online_window=c["online_window"],
                            pop_size=pop,
                            generations=gen,
                        )
                        tmp_files.append(cfg_tmp)
                        dyn = f"{args.tag}_{case_id}_{model}_p{pop}_g{gen}_s{args.seed}"
                        elapsed, mean_cost_c, mean_monthly_cost_c = _run_online_case(
                            project_dir,
                            cfg_path=cfg_tmp,
                            num_mgs=args.num_mgs,
                            parallel=c["parallel"],
                            save_dir=args.save_dir,
                            dynamic_dir=dyn,
                        )
                        row = {
                            "case_id": case_id,
                            "parallel": c["parallel"],
                            "online_window": c["online_window"],
                            "seed": args.seed,
                            "population_size": pop,
                            "number_generations": gen,
                            "model": model,
                            "elapsed_sec": elapsed,
                            "mean_cost_c": mean_cost_c,
                            "mean_monthly_cost_c": mean_monthly_cost_c,
                            "dynamic_dir": dyn,
                        }
                        rows_raw.append(row)
                        print(
                            f"[ok] {case_id} {model} p={pop} g={gen} "
                            f"cost={mean_cost_c:.4f} elapsed={elapsed:.3f}s"
                        )
    finally:
        for p in tmp_files:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    raw_csv = out_dir / f"{args.tag}_raw_rows.csv"
    _write_csv(
        raw_csv,
        rows_raw,
        [
            "case_id",
            "parallel",
            "online_window",
            "seed",
            "population_size",
            "number_generations",
            "model",
            "elapsed_sec",
            "mean_cost_c",
            "mean_monthly_cost_c",
            "dynamic_dir",
        ],
    )

    summary_rows = []
    for case_id in case_ids:
        for pop in pops:
            for gen in gens:
                lin = next(
                    r
                    for r in rows_raw
                    if r["case_id"] == case_id
                    and r["population_size"] == pop
                    and r["number_generations"] == gen
                    and r["model"] == "linear"
                )
                en = next(
                    r
                    for r in rows_raw
                    if r["case_id"] == case_id
                    and r["population_size"] == pop
                    and r["number_generations"] == gen
                    and r["model"] == "ennc_lite"
                )
                runtime_ratio = en["elapsed_sec"] / lin["elapsed_sec"] if lin["elapsed_sec"] else 0.0
                summary_rows.append(
                    {
                        "case_id": case_id,
                        "parallel": lin["parallel"],
                        "online_window": lin["online_window"],
                        "seed": args.seed,
                        "population_size": pop,
                        "number_generations": gen,
                        "linear_elapsed_sec": lin["elapsed_sec"],
                        "ennc_elapsed_sec": en["elapsed_sec"],
                        "runtime_ratio_ennc_over_linear": runtime_ratio,
                        "runtime_gain_pct_ennc_vs_linear": _pct_gain(lin["elapsed_sec"], en["elapsed_sec"]),
                        "linear_mean_cost_c": lin["mean_cost_c"],
                        "ennc_mean_cost_c": en["mean_cost_c"],
                        "cost_gain_pct_ennc_vs_linear": _pct_gain(lin["mean_cost_c"], en["mean_cost_c"]),
                        "linear_mean_monthly_cost_c": lin["mean_monthly_cost_c"],
                        "ennc_mean_monthly_cost_c": en["mean_monthly_cost_c"],
                        "monthly_gain_pct_ennc_vs_linear": _pct_gain(
                            lin["mean_monthly_cost_c"], en["mean_monthly_cost_c"]
                        ),
                        "pass_requirement": int(
                            runtime_ratio <= args.max_runtime_ratio
                            and _pct_gain(lin["mean_cost_c"], en["mean_cost_c"]) >= args.min_cost_gain_pct
                        ),
                        "linear_dynamic_dir": lin["dynamic_dir"],
                        "ennc_dynamic_dir": en["dynamic_dir"],
                    }
                )

    summary_csv = out_dir / f"{args.tag}_summary.csv"
    _write_csv(
        summary_csv,
        summary_rows,
        [
            "case_id",
            "parallel",
            "online_window",
            "seed",
            "population_size",
            "number_generations",
            "linear_elapsed_sec",
            "ennc_elapsed_sec",
            "runtime_ratio_ennc_over_linear",
            "runtime_gain_pct_ennc_vs_linear",
            "linear_mean_cost_c",
            "ennc_mean_cost_c",
            "cost_gain_pct_ennc_vs_linear",
            "linear_mean_monthly_cost_c",
            "ennc_mean_monthly_cost_c",
            "monthly_gain_pct_ennc_vs_linear",
            "pass_requirement",
            "linear_dynamic_dir",
            "ennc_dynamic_dir",
        ],
    )

    best_rows = []
    for case_id in case_ids:
        sub = [r for r in summary_rows if r["case_id"] == case_id]
        sub_sorted = sorted(sub, key=lambda x: (x["runtime_ratio_ennc_over_linear"], -x["cost_gain_pct_ennc_vs_linear"]))
        best_rows.append(sub_sorted[0])
        _plot_case_tradeoff(sub, out_dir / f"{args.tag}_{case_id}_tradeoff.png")

    best_csv = out_dir / f"{args.tag}_best_by_case.csv"
    _write_csv(
        best_csv,
        best_rows,
        [
            "case_id",
            "parallel",
            "online_window",
            "seed",
            "population_size",
            "number_generations",
            "runtime_ratio_ennc_over_linear",
            "runtime_gain_pct_ennc_vs_linear",
            "cost_gain_pct_ennc_vs_linear",
            "monthly_gain_pct_ennc_vs_linear",
            "pass_requirement",
            "linear_dynamic_dir",
            "ennc_dynamic_dir",
        ],
    )

    md = out_dir / f"{args.tag}_report.md"
    lines = [
        "# Online Requirement Sweep",
        "",
        "Goal: find online settings where ENNC-lite keeps/improves cost while staying computationally close to or faster than linear.",
        "",
        "## Best per case (sorted by runtime ratio, then cost gain)",
        "",
        "| Case | p | g | Runtime ratio ENNC/Linear | Runtime gain % | Cost gain % | Monthly gain % | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in best_rows:
        lines.append(
            f"| {r['case_id']} | {r['population_size']} | {r['number_generations']} | "
            f"{r['runtime_ratio_ennc_over_linear']:.3f} | {r['runtime_gain_pct_ennc_vs_linear']:.2f}% | "
            f"{r['cost_gain_pct_ennc_vs_linear']:.2f}% | {r['monthly_gain_pct_ennc_vs_linear']:.2f}% | "
            f"{r['pass_requirement']} |"
        )
    lines.append("")
    lines.append("## Tradeoff figures")
    lines.append("")
    for case_id in case_ids:
        lines.append(f"![{case_id}]({args.tag}_{case_id}_tradeoff.png)")
        lines.append("")
    md.write_text("\n".join(lines), encoding="utf-8")

    print(raw_csv)
    print(summary_csv)
    print(best_csv)
    print(md)


if __name__ == "__main__":
    main()
