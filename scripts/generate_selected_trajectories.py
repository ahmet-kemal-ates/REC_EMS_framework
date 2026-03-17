import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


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
        # For trajectories we prefer per-execution result with full vectors.
        p = project_dir / "results_lite" / "online" / "hier" / f"{case_id}_{model}" / "test" / "results_exec_0" / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing trajectory source: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _plot_pair(series_a, series_b, title, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    ax.plot(series_a, label="Linear", linewidth=1.3)
    ax.plot(series_b, label="ENNC-lite", linewidth=1.3)
    ax.set_title(title)
    ax.set_xlabel("timeslot")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate SoE/alpha/cost trajectories for selected cases from existing outputs.")
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--cases", default="off_np_28,on_np_14,on_p_28")
    parser.add_argument("--out_dir", default="results_lite/benchmarks/case_matrix_report/trajectories")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = (project_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _pick_cases(args.cases)

    for case_id in cases:
        data_linear = _load_result(project_dir, case_id, "linear")
        data_ennc = _load_result(project_dir, case_id, "ennc_lite")
        for mg in ("mg_0", "mg_1"):
            for key, label in (("SoE", "SoE"), ("alphas", "alpha"), ("costs", "cost")):
                _plot_pair(
                    data_linear[mg][key],
                    data_ennc[mg][key],
                    f"{case_id} | {mg} | {label}",
                    out_dir / f"{case_id}_{mg}_{key}.png",
                )

    print(out_dir)


if __name__ == "__main__":
    main()
