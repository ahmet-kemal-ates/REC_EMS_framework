# REC EMS + ENNC-lite

This branch integrates `ennc_lite` as an ESS model in the REC HEMS framework and includes ready-to-use benchmark/report tooling.

## Framework Overview
This project simulates and optimizes energy flows in a Renewable Energy Community (REC).

At a high level:
- A **Community** is the full REC.
- Each **MG** (microgrid) is a REC participant node (prosumer/consumer with local generation/load and storage).
- Each MG contains:
  - `PV` (local generation),
  - `ESS` (battery storage),
  - local power/load time series from dataset.
- The EMS layer decides how much each MG should charge/discharge storage over time in order to minimize REC-level costs.

The optimization loop is:
1. Read config + dataset.
2. Build community (`N` MGs).
3. Run optimization according to selected mode (`hier` / `self`, `offline` / `online`).
4. Save per-run metrics, trajectories, and plots.

## Core Concepts
### Community
- The REC object containing all MGs.
- Holds shared economic parameters and simulation timestep.

### MG (Microgrid)
- A node in the REC.
- Simulates local energy balance and costs over each timeslot.
- Stores trajectories such as `SoE`, `alpha`, `costs`, `revenues`, `p_GL*`.

### ESS models
- `linear`: baseline battery behavior from the original framework.
- `ennc_lite`: data-driven LUT-based model inspired by ENNC identification.
- Model is selected per MG via config JSON (`architecture.mgX.ESS.model`).

### EMS approaches
- `hier` (hierarchical):
  - Local self-consumption is evaluated first.
  - A REC-level controller can override local decisions for global cost minimization.
  - Uses FIS + GA optimization path.
- `self`:
  - Pure local self-consumption baseline (no REC-level hierarchical override).
  - Primarily a reference strategy.

### Simulation modes
- `offline`:
  - Train on a historical window, then evaluate on final-day test window.
  - Use `--offline_train_days` to control training window length.
- `online`:
  - Rolling timeslot optimization (train-and-decide repeatedly).
  - Uses `Online window` from config to define rolling history length.

### Parallelization
- `--parallelization yes|no` toggles parallel objective evaluation inside GA.
- `yes` can reduce runtime but depends on machine resources and case size.

## Usage Logic (When To Use What)
- Use `hier + offline` to benchmark economic potential and compare ESS models in controlled conditions.
- Use `hier + online` to evaluate practical rolling operation behavior and runtime tradeoffs.
- Use `self + offline` as a baseline reference against hierarchical gains.
- Use `linear` as baseline and `ennc_lite` as experimental model under identical scenario settings.
- For fair comparisons:
  - keep same scenario knobs (`num_MGs`, window, parallelization, seed policy),
  - change only the ESS model (`linear` vs `ennc_lite`).

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Run from project root (the folder containing `main.py`).

## Main Run Pattern
```powershell
python .\main.py --num_MGs <N> --data_file .\data\<config>.json --simulation <offline|online> --approach hier --execution 1 --parallelization <yes|no> --save_dir results_lite --dynamic_dir <run_name>
```

Offline-only option:
```powershell
--offline_train_days <days>
```

Key CLI arguments:
- `--num_MGs`: number of MG nodes to instantiate from config architecture.
- `--data_file`: scenario/config JSON path.
- `--simulation`: `offline` or `online`.
- `--approach`: `hier` or `self`.
- `--execution`: number of repeated executions for stochastic runs.
- `--parallelization`: GA objective eval in parallel (`yes`) or serial (`no`).
- `--save_dir`: root output folder.
- `--dynamic_dir`: run-specific output subfolder label.

Output paths:
- Offline: `results_lite/offline/hier/<dynamic_dir>/...`
- Online: `results_lite/online/hier/<dynamic_dir>/...`

## Important Configs
- Offline fast:
  - `data/data_linear_regular_fast.json`
  - `data/data_ennc_lite_regular_fast.json`
- Online tuned:
  - `data/data_linear_online_w14.json`, `data/data_linear_online_w28.json`
  - `data/data_ennc_lite_online_w14.json`, `data/data_ennc_lite_online_w28.json`
- ENNC-lite LUT models:
  - `data/ennc_lite_model.json`
  - `data/ennc_lite_model_online.json`

## Benchmark / Report Scripts
- `scripts/generate_case_matrix_report.py`
- `scripts/collect_case_runtimes.py`
- `scripts/summarize_seed_subset.py`
- `scripts/generate_selected_trajectories.py`
- `scripts/summarize_ess_behavior.py`

Typical reduced workflow:
1. Run selected comparison cases with `main.py`.
2. Build cost report (`generate_case_matrix_report.py`).
3. Collect runtime subset (`collect_case_runtimes.py`).
4. Run seed subset and summarize (`summarize_seed_subset.py`).
5. Generate trajectories and ESS behavior summaries.

## Final Exam Artifacts
All generated exam artifacts are in:
- `results_lite/benchmarks/case_matrix_report/`

Main files:
- `final_exam_report.md`
- `comparison_report.md`
- `runtime_report.md`
- `robustness_report.md`
- `comparison_summary.csv`
- `runtime_case_summary.csv`
- `robustness_summary.csv`
- `ess_behavior_summary.csv`

Figures:
- `figure_1_grouped_cost.png`
- `figure_2_delta_pct.png`
- `figure_3_grouped_monthly.png`
- `figure_4_gain_heatmap.png`
- `figure_5_runtime_grouped.png`
- `figure_6_runtime_gain_pct.png`
- `figure_7_robustness_errorbars.png`
- `trajectories/*.png`

## Notes
- `ennc_lite` is stronger in tested offline scenarios, while `linear` is slightly better in tested online scenarios.
- Very large raw `results_exec_0/results.json` files may exceed GitHub size limits; summaries/plots are the portable deliverables.

                 
