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


def _mk_cfg(base_cfg: Path, seed: int, model: str, num_mgs: int) -> Path:
    cfg = _load_json(base_cfg)
    cfg["global"]["Seed"] = seed
    cfg["global"]["Parallelization"] = "no"
    cfg["global"]["Simulation"] = "offline"
    for i in range(num_mgs):
        mg_key = f"mg{i}"
        if mg_key not in cfg["architecture"]:
            break
        cfg["architecture"][mg_key]["ESS"]["model"] = model
    fd, tmp_name = tempfile.mkstemp(prefix=f"cfg_{model}_{num_mgs}mg_s{seed}_", suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    _save_json(tmp_path, cfg)
    return tmp_path


def _run_once(
    project_dir: Path,
    cfg_path: Path,
    num_mgs: int,
    offline_train_days: int,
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
        "offline",
        "--approach",
        "hier",
        "--execution",
        "1",
        "--parallelization",
        "no",
        "--offline_train_days",
        str(offline_train_days),
        "--save_dir",
        save_dir,
        "--dynamic_dir",
        dynamic_dir,
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(project_dir),
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Run failed ({dynamic_dir})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    res_path = project_dir / save_dir / "offline" / "hier" / dynamic_dir / "test" / "results_exec_0" / "results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Expected results file not found: {res_path}")
    data = _load_json(res_path)
    c = data["community"]
    return {
        "elapsed_sec": round(elapsed, 3),
        "min_cost": c["min_cost"],
        "min_daily_cost": c["min_daily_cost"],
        "min_monthly_cost": c["min_monthly_cost"],
        "no_pv_cost": c["no_pv_cost"],
        "mean_cost_per_mg": c["mean_cost_per_mg"],
    }


def main():
    parser = argparse.ArgumentParser(description="Seed sweep comparison for all battery models.")
    parser.add_argument("--project_dir", default=".", help="Path to framework root.")
    parser.add_argument("--linear_cfg", default="ENNC/configs/data_linear_regular_fast.json", help="Base linear config.")
    parser.add_argument("--ennc_lite_cfg", default="ENNC/configs/data_ennc_lite_regular_fast.json", help="Base ennc_lite config.")
    parser.add_argument("--kan_cfg", default="data/data_kan_regular_fast.json", help="Base KAN config.")
    parser.add_argument("--empirical_cfg", default="", help="Base empirical config (optional).")
    parser.add_argument("--models", default="linear,ennc_lite,kan", help="Comma-separated models to run.")
    parser.add_argument("--seeds", default="10,11,12,13,14", help="Comma-separated seeds.")
    parser.add_argument("--num_mgs", type=int, default=1, help="Number of MGs to simulate.")
    parser.add_argument("--offline_train_days", type=int, default=1, help="Training window in days.")
    parser.add_argument("--save_dir", default="results_lite", help="Output results directory (framework side).")
    parser.add_argument("--tag", default="seed_sweep", help="Tag for output summary files.")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    cfg_map = {
        "linear":    (project_dir / args.linear_cfg).resolve(),
        "ennc_lite": (project_dir / args.ennc_lite_cfg).resolve(),
        "kan":       (project_dir / args.kan_cfg).resolve(),
    }
    if args.empirical_cfg:
        cfg_map["empirical"] = (project_dir / args.empirical_cfg).resolve()

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    model_pairs = [(m, cfg_map[m]) for m in model_list if m in cfg_map]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    rows = []
    tmp_files = []
    try:
        for seed in seeds:
            for model_name, base_cfg in model_pairs:
                cfg_tmp = _mk_cfg(base_cfg, seed=seed, model=model_name, num_mgs=args.num_mgs)
                tmp_files.append(cfg_tmp)
                dyn = f"{args.tag}_{model_name}_{args.num_mgs}mg_s{seed}"
                out = _run_once(
                    project_dir=project_dir,
                    cfg_path=cfg_tmp,
                    num_mgs=args.num_mgs,
                    offline_train_days=args.offline_train_days,
                    save_dir=args.save_dir,
                    dynamic_dir=dyn,
                )
                out.update({"seed": seed, "model": model_name, "num_mgs": args.num_mgs, "dynamic_dir": dyn})
                rows.append(out)
                print(f"[ok] seed={seed} model={model_name} elapsed={out['elapsed_sec']}s min_cost={out['min_cost']}")
    finally:
        for p in tmp_files:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    out_dir = project_dir / args.save_dir / "offline" / "hier"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.tag}_{args.num_mgs}mg_rows.csv"
    json_path = out_dir / f"{args.tag}_{args.num_mgs}mg_summary.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "model",
                "num_mgs",
                "elapsed_sec",
                "min_cost",
                "min_daily_cost",
                "min_monthly_cost",
                "no_pv_cost",
                "mean_cost_per_mg",
                "dynamic_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    by_model = {}
    for model_name in model_list:
        subset = [r for r in rows if r["model"] == model_name]
        if not subset:
            continue
        by_model[model_name] = {
            "n_runs": len(subset),
            "mean_elapsed_sec": sum(r["elapsed_sec"] for r in subset) / len(subset),
            "mean_min_cost": sum(r["min_cost"] for r in subset) / len(subset),
            "mean_min_monthly_cost": sum(r["min_monthly_cost"] for r in subset) / len(subset),
            "mean_cost_per_mg": sum(r["mean_cost_per_mg"] for r in subset) / len(subset),
        }

    summary = {
        "tag": args.tag,
        "num_mgs": args.num_mgs,
        "seeds": seeds,
        "offline_train_days": args.offline_train_days,
        "model_list": model_list,
        "models": by_model,
        "artifacts": {"rows_csv": str(csv_path), "summary_json": str(json_path)},
    }
    _save_json(json_path, summary)
    print(f"rows_csv={csv_path}")
    print(f"summary_json={json_path}")


if __name__ == "__main__":
    main()
