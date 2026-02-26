# REC EMS Framework + ENNC-lite Integration

## Quick Start (IDE Setup)

### 1. Clone and open branch

```bash
git clone https://github.com/ahmet-kemal-ates/copy_REC_EMS_framework.git
cd copy_REC_EMS_framework
git checkout ennc-lite-integration
```

Open this folder in your IDE (VS Code / PyCharm).

### 2. Create and activate virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. First sanity run

```bash
python .\main.py --num_MGs 1 --data_file .\data\data_linear_regular_fast.json --simulation offline --approach hier --execution 1 --parallelization no --offline_train_days 1 --save_dir results_lite --dynamic_dir quick_start_linear
```

## What Was Done

This branch integrates a new `ennc_lite` battery model into the REC EMS framework as a fully runnable ESS option.

Implemented changes:
- Added `ESS_ennc_lite` model and wired model selection in MG creation.
- Added config-path plumbing to `Community`, `GA`, and `EMS_FIS`.
- Added `offline_train_days` argument in `main.py` for practical offline windows.
- Hardened fuzzy inference behavior (reduced `No firing rule!` instability).
- Added robust dataset loading independent of current working directory.
- Added benchmark/utility scripts and ENNC-lite example config files.
- Added ENNC-lite LUT model JSON support generated from ENNC identification data.

## Environment

- Python: `3.12` recommended.
- Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` already includes the plotting dependencies used by benchmark/report scripts.

Run commands from project root:
- `copy_REC_EMS_framework/` (the directory containing `main.py`)

## Framework Usage (General)

Basic run pattern:

```bash
python .\main.py ^
  --num_MGs <N> ^
  --data_file .\data\<config>.json ^
  --simulation <offline|online> ^
  --approach hier ^
  --execution 1 ^
  --parallelization <yes|no> ^
  --save_dir results_lite ^
  --dynamic_dir <run_name>
```

Optional for offline:

```bash
--offline_train_days <days>
```

Output folders:
- Offline: `results_lite/offline/hier/<dynamic_dir>/...`
- Online: `results_lite/online/hier/<dynamic_dir>/...`

## ENNC-lite Usage (Detailed)

You can run ENNC-lite immediately after clone using the included model files:
- `data/ennc_lite_model.json`
- `data/ennc_lite_model_online.json`
- ENNC source + training datasets are included under: `ENNC/`

### 1. (Optional) Rebuild ENNC-lite LUT model from MAT data

Default train data location used by the script:
- `ENNC/ENNC/Ststem Identification/Models/trainRW*.mat`

Example:

```bash
python .\scripts\build_ennc_lite_from_data.py ^
  --train_glob "ENNC\ENNC\Ststem Identification\Models\trainRW*.mat" ^
  --out_json "data\ennc_lite_model.json" ^
  --soc_points 41 ^
  --i_points 61 ^
  --temp_values 25
```

### 2. Configure ESS in framework JSON

Inside each MG ESS block (`mg0`, `mg1`, ...):

```json
"ESS": {
  "model": "ennc_lite",
  "ennc_lite_model": "data/ennc_lite_model.json",
  "temp_c": 25.0,
  "min_voltage_v": 2.5,
  "max_voltage_v": 4.2,
  "fallback_to_nominal_voltage": true
}
```

Notes:
- `ennc_lite_model` is required when `model` is `ennc_lite`.
- Keep path relative to project root for portability.

### 3. Run with ENNC-lite

Offline example:

```bash
python .\main.py --num_MGs 2 --data_file .\data\data_ennc_lite_large_benchmark.json --simulation offline --approach hier --execution 1 --parallelization no --offline_train_days 7 --save_dir results_lite --dynamic_dir direct_ennc_lite
```

Online example:

```bash
python .\main.py --num_MGs 2 --data_file .\data\data_ennc_lite_online_tuned.json --simulation online --approach hier --execution 1 --parallelization no --save_dir results_lite --dynamic_dir online_ennc_lite_practical
```

## Recommended Starting Configs

- Fast offline sanity:
  - `data/data_linear_regular_fast.json`
  - `data/data_ennc_lite_regular_fast.json`
- Larger offline comparison:
  - `data/data_linear_large_benchmark.json`
  - `data/data_ennc_lite_large_benchmark.json`
- Online practical:
  - `data/data_linear_online_practical.json`
  - `data/data_ennc_lite_online_tuned.json`

## Benchmark Helpers

Scripts:
- `scripts/build_ennc_lite_from_data.py`
- `scripts/seed_sweep_compare.py`
- `scripts/benchmark_matrix.py`
- `scripts/benchmark_report.py`
- `scripts/generate_healthy_comparison_graphs.py`

Healthy comparison report/figures are generated under:
- `results_lite/benchmarks/healthy_comparison`

## Current Observed Behavior

From healthy completed comparisons on this branch:
- Offline scenarios: `ennc_lite` consistently outperformed `linear`.
- Online practical scenarios: `linear` was slightly better than `ennc_lite`.

                 
