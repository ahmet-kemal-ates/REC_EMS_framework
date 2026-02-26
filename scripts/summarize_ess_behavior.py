import argparse
import csv
import json
from pathlib import Path


CASES = [
    "off_np_14",
    "off_np_28",
    "on_np_14",
    "on_np_28",
    "off_p_14",
    "off_p_28",
    "on_p_14",
    "on_p_28",
]


def _pick_cases(cases_arg: str):
    if not cases_arg or cases_arg.strip().lower() == "all":
        return CASES
    chosen = [x.strip() for x in cases_arg.split(",") if x.strip()]
    bad = [c for c in chosen if c not in CASES]
    if bad:
        raise ValueError(f"Unknown case ids: {', '.join(bad)}")
    return chosen


def _sim_for_case(case_id: str):
    return "offline" if case_id.startswith("off_") else "online"


def _load_result(project_dir: Path, case_id: str, model: str):
    sim = _sim_for_case(case_id)
    if sim == "offline":
        p = project_dir / "results_lite" / "offline" / "hier" / f"{case_id}_{model}" / "test" / "results_exec_0" / "results.json"
    else:
        # For detailed ESS dynamics we use per-execution vectors.
        p = project_dir / "results_lite" / "online" / "hier" / f"{case_id}_{model}" / "test" / "results_exec_0" / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing ESS behavior source: {p}")
    return p, json.loads(p.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Build ESS behavior summary from existing selected runs.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--cases", default="all")
    parser.add_argument("--out_csv", default="results_lite/benchmarks/case_matrix_report/ess_behavior_summary.csv")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_csv = (project_dir / args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cases = _pick_cases(args.cases)

    rows = []
    for case_id in cases:
        sim = _sim_for_case(case_id)
        for model in ("linear", "ennc_lite"):
            p, data = _load_result(project_dir, case_id, model)
            for mg in ("mg_0", "mg_1"):
                soe = data[mg]["SoE"]
                alpha = data[mg]["alphas"]
                wear = data[mg]["C_b_ks"]
                rows.append(
                    {
                        "case_id": case_id,
                        "simulation": sim,
                        "model": model,
                        "mg": mg,
                        "n_steps": len(soe),
                        "soe_min": min(soe) if soe else 0.0,
                        "soe_max": max(soe) if soe else 0.0,
                        "soe_mean": (sum(soe) / len(soe)) if soe else 0.0,
                        "alpha_mean": (sum(alpha) / len(alpha)) if alpha else 0.0,
                        "ess_wear_cost_total": sum(wear) if wear else 0.0,
                        "source_path": str(p),
                    }
                )

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "simulation",
                "model",
                "mg",
                "n_steps",
                "soe_min",
                "soe_max",
                "soe_mean",
                "alpha_mean",
                "ess_wear_cost_total",
                "source_path",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    print(out_csv)


if __name__ == "__main__":
    main()
