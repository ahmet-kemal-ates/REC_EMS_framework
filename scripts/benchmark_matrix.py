import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _mk_cfg(
    base_cfg: Path,
    *,
    model: str,
    seed: int,
    online_window: int,
    sim_mode: str,
    offline_pop: int,
    offline_gen: int,
    online_pop: int,
    online_gen: int,
) -> Path:
    cfg = _load_json(base_cfg)
    cfg["global"]["Seed"] = seed
    cfg["global"]["Parallelization"] = "no"
    cfg["global"]["Simulation"] = sim_mode
    cfg["global"]["Online window"] = int(online_window)
    mp = cfg["optimization_params"]["meta_params"]
    if sim_mode == "offline":
        mp["population_size"] = int(offline_pop)
        mp["number_generations"] = int(offline_gen)
    else:
        mp["population_size"] = int(online_pop)
        mp["number_generations"] = int(online_gen)
    mp["number_elite"] = max(1, min(int(mp.get("number_elite", 1)), int(mp["population_size"])))

    for mg_key in ("mg0", "mg1"):
        if mg_key in cfg["architecture"]:
            cfg["architecture"][mg_key]["ESS"]["model"] = model

    fd, tmp_name = tempfile.mkstemp(prefix=f"cfg_{sim_mode}_{model}_s{seed}_", suffix=".json")
    os.close(fd)
    tmp = Path(tmp_name)
    _save_json(tmp, cfg)
    return tmp


def _run_main(
    project_dir: Path,
    cfg_path: Path,
    *,
    num_mgs: int,
    sim_mode: str,
    offline_days: int,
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
        sim_mode,
        "--approach",
        "hier",
        "--execution",
        "1",
        "--parallelization",
        "no",
        "--save_dir",
        save_dir,
        "--dynamic_dir",
        dynamic_dir,
    ]
    if sim_mode == "offline":
        cmd.extend(["--offline_train_days", str(offline_days)])

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(project_dir), capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"main.py failed [{dynamic_dir}]\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    if sim_mode == "offline":
        res_path = project_dir / save_dir / "offline" / "hier" / dynamic_dir / "test" / "results_exec_0" / "results.json"
        d = _load_json(res_path)["community"]
        return {
            "elapsed_sec": round(elapsed, 3),
            "min_cost": d["min_cost"],
            "min_daily_cost": d["min_daily_cost"],
            "min_monthly_cost": d["min_monthly_cost"],
            "mean_cost_per_mg": d["mean_cost_per_mg"],
            "no_pv_cost": d["no_pv_cost"],
        }

    # online
    res_path = project_dir / save_dir / "online" / "hier" / dynamic_dir / "test" / "results_exs" / "results.json"
    d = _load_json(res_path)
    return {
        "elapsed_sec": round(elapsed, 3),
        "min_cost": d["mean_cost_c"],
        "min_daily_cost": d["mean_daily_cost_c"],
        "min_monthly_cost": d["mean_monthly_cost_c"],
        "mean_cost_per_mg": d["mean_mean_cost_mg"],
        "no_pv_cost": d["mean_no_pv_cost_c"],
    }


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def main():
    parser = argparse.ArgumentParser(description="Run full benchmark matrix for linear vs ennc_lite.")
    parser.add_argument("--project_dir", default=".", help="original_framework root")
    parser.add_argument("--linear_cfg", default="ENNC/configs/data_linear_large_benchmark.json")
    parser.add_argument("--ennc_cfg", default="ENNC/configs/data_ennc_lite_large_benchmark.json")
    parser.add_argument("--seeds", default="10,11,12,13,14")
    parser.add_argument("--save_dir", default="results_lite")
    parser.add_argument("--tag", default="full_matrix")
    parser.add_argument("--scenario_set", default="all", choices=["all", "offline_only", "online_only"])
    parser.add_argument("--offline_pop", type=int, default=20)
    parser.add_argument("--offline_gen", type=int, default=10)
    parser.add_argument("--online_pop", type=int, default=10)
    parser.add_argument("--online_gen", type=int, default=5)
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    linear_cfg = (project_dir / args.linear_cfg).resolve()
    ennc_cfg = (project_dir / args.ennc_cfg).resolve()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    scenarios_all = [
        {"name": "offline_1mg_1d", "sim": "offline", "num_mgs": 1, "offline_days": 1, "online_window": 7},
        {"name": "offline_2mg_1d", "sim": "offline", "num_mgs": 2, "offline_days": 1, "online_window": 7},
        {"name": "offline_2mg_7d", "sim": "offline", "num_mgs": 2, "offline_days": 7, "online_window": 7},
        {"name": "offline_2mg_60d", "sim": "offline", "num_mgs": 2, "offline_days": 60, "online_window": 7},
        {"name": "online_2mg_w7", "sim": "online", "num_mgs": 2, "offline_days": 1, "online_window": 7},
        {"name": "online_2mg_w30", "sim": "online", "num_mgs": 2, "offline_days": 1, "online_window": 30},
    ]
    if args.scenario_set == "offline_only":
        scenarios = [s for s in scenarios_all if s["sim"] == "offline"]
    elif args.scenario_set == "online_only":
        scenarios = [s for s in scenarios_all if s["sim"] == "online"]
    else:
        scenarios = scenarios_all

    rows = []
    tmp_files = []
    try:
        for sc in scenarios:
            for seed in seeds:
                for model, base in (("linear", linear_cfg), ("ennc_lite", ennc_cfg)):
                    cfg_tmp = _mk_cfg(
                        base,
                        model=model,
                        seed=seed,
                        online_window=sc["online_window"],
                        sim_mode=sc["sim"],
                        offline_pop=args.offline_pop,
                        offline_gen=args.offline_gen,
                        online_pop=args.online_pop,
                        online_gen=args.online_gen,
                    )
                    tmp_files.append(cfg_tmp)
                    dyn = f"{args.tag}_{sc['name']}_{model}_s{seed}"
                    out = _run_main(
                        project_dir,
                        cfg_tmp,
                        num_mgs=sc["num_mgs"],
                        sim_mode=sc["sim"],
                        offline_days=sc["offline_days"],
                        save_dir=args.save_dir,
                        dynamic_dir=dyn,
                    )
                    out.update({
                        "scenario": sc["name"],
                        "sim": sc["sim"],
                        "num_mgs": sc["num_mgs"],
                        "offline_days": sc["offline_days"],
                        "online_window": sc["online_window"],
                        "seed": seed,
                        "model": model,
                        "dynamic_dir": dyn,
                    })
                    rows.append(out)
                    print(
                        f"[ok] {sc['name']} seed={seed} model={model} "
                        f"cost={out['min_cost']:.3f} elapsed={out['elapsed_sec']:.2f}s"
                    )
    finally:
        for p in tmp_files:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    out_dir = project_dir / args.save_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = out_dir / f"{args.tag}_rows.csv"
    summary_json = out_dir / f"{args.tag}_summary.json"

    with rows_csv.open("w", encoding="utf-8", newline="") as f:
        cols = [
            "scenario", "sim", "num_mgs", "offline_days", "online_window", "seed", "model",
            "min_cost", "min_daily_cost", "min_monthly_cost", "mean_cost_per_mg", "no_pv_cost",
            "elapsed_sec", "dynamic_dir",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    summary = {"tag": args.tag, "seeds": seeds, "scenarios": {}}
    for sc in {r["scenario"] for r in rows}:
        summary["scenarios"][sc] = {}
        for model in ("linear", "ennc_lite"):
            sub = [r for r in rows if r["scenario"] == sc and r["model"] == model]
            summary["scenarios"][sc][model] = {
                "n": len(sub),
                "mean_min_cost": _mean([r["min_cost"] for r in sub]),
                "mean_min_monthly_cost": _mean([r["min_monthly_cost"] for r in sub]),
                "mean_cost_per_mg": _mean([r["mean_cost_per_mg"] for r in sub]),
                "mean_elapsed_sec": _mean([r["elapsed_sec"] for r in sub]),
            }
    summary["artifacts"] = {"rows_csv": str(rows_csv), "summary_json": str(summary_json)}
    _save_json(summary_json, summary)
    print(f"rows_csv={rows_csv}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
