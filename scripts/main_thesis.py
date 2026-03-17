"""
main_thesis.py  --  Thesis comparison runner for the CIPAR REC HEMS framework.

Drives all 16 simulation scenarios (4 models × 2 modes × 2 parallelisation
settings) over a 90-day window, with optional seed repetition for statistical
robustness.  Calls main.py as a subprocess — the original framework is
never touched.

Usage (from framework root, with venv active):
    python scripts/main_thesis.py
    python scripts/main_thesis.py --seeds 10,11,12 --num_mgs 2
    python scripts/main_thesis.py --models linear,kan --simulations offline

Outputs:
    results/thesis_YYYYMMDD_HHMMSS/
        <model>_<sim>_<par>/seed_<s>/   <- raw framework results
        runs.csv                          <- one row per completed run
        summary.json                      <- aggregated stats
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from itertools import product
from pathlib import Path

# ── Resolve the Python executable ─────────────────────────────────────────────
# When run via `py -3` on Windows the launcher picks the system Python even if
# a venv is active.  We search for a .venv in the project tree first, then fall
# back to VIRTUAL_ENV, then sys.executable.
def _resolve_python() -> str:
    # 1. Walk up from this script looking for .venv/Scripts/python.exe
    here = Path(__file__).resolve()
    for parent in [here.parent, here.parent.parent, here.parent.parent.parent]:
        for venv_name in (".venv", "venv", "env"):
            for sub in (("Scripts", "python.exe"), ("bin", "python")):
                cand = parent / venv_name / Path(*sub)
                if cand.exists():
                    return str(cand)
    # 2. VIRTUAL_ENV env var (may or may not be the project venv on Windows)
    venv = os.environ.get("VIRTUAL_ENV", "")
    if venv:
        for sub in (("Scripts", "python.exe"), ("bin", "python")):
            cand = Path(venv) / Path(*sub)
            if cand.exists():
                return str(cand)
    # 3. Last resort: whatever is running this script
    return sys.executable

PYTHON = _resolve_python()


# ── Constants ─────────────────────────────────────────────────────────────────

MODELS       = ["linear", "empirical", "ennc_lite", "kan"]
SIMULATIONS  = ["offline", "online"]
PAR_MODES    = ["no", "yes"]
DEFAULT_SEEDS = [10, 11, 12]
TRAIN_DAYS   = 90      # --offline_train_days passed to main.py
NUM_MGS      = 2       # default number of microgrids


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _patch_config(base_cfg: Path, model: str, simulation: str,
                  parallelization: str, seed: int, num_mgs: int) -> Path:
    """Return path to a temp config with the requested overrides applied."""
    cfg = _load_json(base_cfg)
    cfg["global"]["Seed"]            = seed
    cfg["global"]["Simulation"]      = simulation
    cfg["global"]["Parallelization"] = parallelization

    for i in range(num_mgs):
        mg_key = f"mg{i}"
        if mg_key not in cfg["architecture"]:
            break
        cfg["architecture"][mg_key]["ESS"]["model"] = model

    fd, tmp_name = tempfile.mkstemp(
        prefix=f"thesis_{model}_{simulation}_{parallelization}_s{seed}_",
        suffix=".json"
    )
    os.close(fd)
    _save_json(Path(tmp_name), cfg)
    return Path(tmp_name)


def _run_one(project_dir: Path, cfg_path: Path, simulation: str,
             num_mgs: int, save_dir: str, dynamic_dir: str) -> tuple[dict, str]:
    """
    Run main.py once.  Returns (metrics_dict, stderr_snippet).
    Raises RuntimeError on non-zero exit.
    """
    cmd = [
        PYTHON, "main.py",
        "--num_MGs",          str(num_mgs),
        "--data_file",        str(cfg_path),
        "--simulation",       simulation,
        "--approach",         "hier",
        "--execution",        "1",
        "--save_dir",         save_dir,
        "--dynamic_dir",      dynamic_dir,
        "--offline_train_days", str(TRAIN_DAYS),
    ]
    # parallelization is baked into the config; main.py reads it from there
    # (it also accepts --parallelization but the config value is authoritative
    #  for the GA; we patch it in the config to be safe)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(project_dir),
                          capture_output=True, text=True)
    elapsed = round(time.time() - t0, 1)

    if proc.returncode != 0:
        snippet = (proc.stderr or proc.stdout)[-800:]
        raise RuntimeError(f"main.py failed:\n{snippet}")

    # locate results.json
    if simulation == "offline":
        res_path = (project_dir / save_dir / "offline" / "hier"
                    / dynamic_dir / "test" / "results_exec_0" / "results.json")
    else:
        res_path = (project_dir / save_dir / "online" / "hier"
                    / dynamic_dir / "test" / "results_exs" / "results.json")

    if not res_path.exists():
        raise FileNotFoundError(f"Expected results not found: {res_path}")

    data = _load_json(res_path)
    if simulation == "offline":
        c = data["community"]
        metrics = {
            "min_cost":         c["min_cost"],
            "min_daily_cost":   c["min_daily_cost"],
            "min_monthly_cost": c["min_monthly_cost"],
            "no_pv_cost":       c.get("no_pv_cost", None),
        }
    else:
        metrics = {
            "min_cost":         data["mean_cost_c"],
            "min_daily_cost":   data.get("mean_daily_cost_c", None),
            "min_monthly_cost": data.get("mean_monthly_cost_c", None),
            "no_pv_cost":       data.get("mean_no_pv_cost_c", None),
        }

    metrics["elapsed_sec"] = elapsed
    metrics["results_path"] = str(res_path)
    return metrics


# ── Progress table ────────────────────────────────────────────────────────────

_COL = "{:<12} {:<9} {:<7} {:>6}  {:>10}  {:>8}  {}"
_HEADER = _COL.format("MODEL", "SIM", "PAR", "SEED",
                      "MIN COST", "TIME (s)", "STATUS")
_SEP = "-" * 72


def _print_header():
    print()
    print(_SEP)
    print(_HEADER)
    print(_SEP)


def _print_row(model, sim, par, seed, metrics=None, status="ok"):
    if metrics:
        cost = f"{metrics['min_cost']:.4f}"
        t    = f"{metrics['elapsed_sec']}"
    else:
        cost, t = "—", "—"
    print(_COL.format(model, sim, par, seed, cost, t, status))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Thesis 16-scenario comparison runner.")
    parser.add_argument("--project_dir", default=".",
                        help="Framework root directory.")
    parser.add_argument("--base_cfg", default="data/data_thesis.json",
                        help="Base config file (relative to project_dir).")
    parser.add_argument("--models", default=",".join(MODELS),
                        help="Comma-separated model names to run.")
    parser.add_argument("--simulations", default=",".join(SIMULATIONS),
                        help="Comma-separated: offline,online")
    parser.add_argument("--par_modes", default=",".join(PAR_MODES),
                        help="Comma-separated parallelisation modes: no,yes")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)),
                        help="Comma-separated random seeds.")
    parser.add_argument("--num_mgs", type=int, default=NUM_MGS,
                        help="Number of MGs per simulation.")
    parser.add_argument("--out_dir", default="",
                        help="Override timestamped output directory name.")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    base_cfg    = (project_dir / args.base_cfg).resolve()
    models      = [m.strip() for m in args.models.split(",")     if m.strip()]
    simulations = [s.strip() for s in args.simulations.split(",") if s.strip()]
    par_modes   = [p.strip() for p in args.par_modes.split(",")   if p.strip()]
    seeds       = [int(s.strip()) for s in args.seeds.split(",")  if s.strip()]

    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_tag = args.out_dir if args.out_dir else f"thesis_{ts}"
    save_dir = f"results/{out_tag}"

    # total runs
    combos = list(product(models, simulations, par_modes, seeds))
    print(f"\n[*CIPAR*] Thesis runner  |  {len(combos)} runs  |  output -> {save_dir}")
    print(f"          models={models}  sims={simulations}  par={par_modes}  seeds={seeds}")

    _print_header()

    rows     = []
    tmp_cfgs = []
    failed   = []

    try:
        for idx, (model, sim, par, seed) in enumerate(combos, 1):
            label = f"{model}_{sim}_par{par}_s{seed}"
            dynamic_dir = label

            cfg_tmp = _patch_config(base_cfg, model, sim, par, seed, args.num_mgs)
            tmp_cfgs.append(cfg_tmp)

            try:
                metrics = _run_one(
                    project_dir = project_dir,
                    cfg_path    = cfg_tmp,
                    simulation  = sim,
                    num_mgs     = args.num_mgs,
                    save_dir    = save_dir,
                    dynamic_dir = dynamic_dir,
                )
                _print_row(model, sim, par, seed, metrics, status=f"[ok]  [{idx}/{len(combos)}]")
                row = {"model": model, "simulation": sim, "parallelization": par,
                       "seed": seed, **metrics}
                rows.append(row)

            except Exception as exc:
                _print_row(model, sim, par, seed, status=f"FAILED [{idx}/{len(combos)}]")
                print(f"    ERROR: {exc}")
                failed.append({"model": model, "simulation": sim,
                               "parallelization": par, "seed": seed,
                               "error": str(exc)})

    finally:
        for p in tmp_cfgs:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    print(_SEP)
    print(f"\n[*CIPAR*] Completed {len(rows)}/{len(combos)} runs"
          + (f"  |  {len(failed)} failed" if failed else ""))

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_path = project_dir / save_dir
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / "runs.csv"
    if rows:
        fieldnames = ["model", "simulation", "parallelization", "seed",
                      "min_cost", "min_daily_cost", "min_monthly_cost",
                      "no_pv_cost", "elapsed_sec", "results_path"]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"  runs.csv  -> {csv_path}")

    # ── Save summary JSON ─────────────────────────────────────────────────────
    by_scenario = {}
    for r in rows:
        key = f"{r['model']}_{r['simulation']}_par{r['parallelization']}"
        by_scenario.setdefault(key, []).append(r["min_cost"])

    stats = {}
    import statistics
    for key, costs in by_scenario.items():
        stats[key] = {
            "n":    len(costs),
            "mean": round(statistics.mean(costs), 6),
            "std":  round(statistics.stdev(costs), 6) if len(costs) > 1 else 0.0,
            "min":  round(min(costs), 6),
            "max":  round(max(costs), 6),
        }

    summary = {
        "timestamp":      ts,
        "train_days":     TRAIN_DAYS,
        "num_mgs":        args.num_mgs,
        "models":         models,
        "simulations":    simulations,
        "par_modes":      par_modes,
        "seeds":          seeds,
        "n_completed":    len(rows),
        "n_failed":       len(failed),
        "scenario_stats": stats,
        "failed_runs":    failed,
    }
    json_path = out_path / "summary.json"
    _save_json(json_path, summary)
    print(f"  summary   -> {json_path}")

    if failed:
        print(f"\n  Failed runs:")
        for f in failed:
            print(f"    {f['model']} {f['simulation']} par={f['parallelization']} "
                  f"seed={f['seed']}: {f['error'][:120]}")

    print(f"\n  Next step:")
    print(f"    py -3 scripts/thesis_report.py --csv {csv_path} --out_dir {out_path / 'report'}")


if __name__ == "__main__":
    main()
