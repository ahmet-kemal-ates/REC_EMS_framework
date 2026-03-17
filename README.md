# REC EMS — ENNC-lite + KAN Integration

This repository extends the [CIPAR Labs](https://cipar.eu) Renewable Energy Community (REC)
Hierarchical EMS framework with two data-driven battery models — **ENNC-lite** and **KAN** —
and a self-contained thesis comparison pipeline that benchmarks all available ESS models
under identical conditions.

---

## What This Branch Adds

| Component | Description |
|---|---|
| `EMS/Community/MG/ESS/ESS_kan.py` | New KAN-based ESS model (pure NumPy inference) |
| `ENNC/ennc_lite_model.json` | ENNC-lite LUT moved from `data/` into `ENNC/` |
| `data/data_thesis.json` | Single unified config for all comparison scenarios |
| `scripts/main_thesis.py` | 16-scenario batch runner (4 models × 2 modes × 2 par settings × N seeds) |
| `scripts/thesis_report.py` | Thesis-quality figures from `runs.csv` |
| `scripts/thesis_extra_plots.py` | SoE trajectories, savings vs baseline, runtime-cost scatter, seed strips |

---

## Framework Architecture

```
REC Community
└── MG[0..N]
    ├── PV          local generation (15-min resolution from dataset)
    ├── ESS         battery model — pluggable (linear / ennc_lite / KAN)
    └── Load        local consumption time series

EMS Layer
├── FIS             Fuzzy Inference System (Mamdani) — dispatch decision
├── GA              Genetic Algorithm — optimises FIS membership function parameters
└── Objective       Hierarchical cost function (REC-level)
```

The optimizer tunes the FIS parameters that map State of Energy (SoE) to a dispatch
ratio `alpha`. The battery model determines how power translates to SoE change —
which is where the different ESS models diverge.

---

## ESS Models

### Linear (`linear`)
Baseline model from the original framework. SoE update uses power directly:

```
en = p_kW * eta * delta_t / Q
```

No voltage model. Divides by `Q` (kWh capacity). This produces the largest SoE change
per unit of power among all models.

### Empirical (`empirical`)
Equivalent Circuit Model (ECM) with a Vocv–SoC polynomial. **Not usable** with the
current parameter set — the ECM's Vocv polynomial yields ~2 V while the SoC regression
requires 3.5–4.0 V input, causing immediate SoE bounds violations. All empirical runs
fail with `ValueError: SoE out of bounds`.

### ENNC-lite (`ennc_lite`)
Data-driven lookup table exported from ENNC (Electro-Neural Network Characterisation)
training. Maps `(SoC, I, T)` → `V` via 3D trilinear interpolation. Current is then
derived as `I = p_kW / V` and SoE updated as:

```
en = (p_kW / V) * delta_t / Q_n
```

With V ≈ 3.85 V, the SoE step is ~4× smaller than Linear for the same power input.
LUT file: `ENNC/ennc_lite_model.json`.

### KAN (`kan`)
Kolmogorov–Arnold Network trained on ENNC battery characterisation data.
Uses exact B-spline inference (Cox–de Boor recursion) — **no PyTorch at runtime**,
pure NumPy only.

#### Theoretical basis

The **Kolmogorov–Arnold Representation Theorem** states that any continuous
multivariate function `f : R^n → R` can be written as a finite composition of
univariate continuous functions:

```
f(x_1, ..., x_n) = Σ_q Φ_q( Σ_p φ_{q,p}(x_p) )
```

KANs operationalise this by placing learnable univariate functions on **edges**
(rather than fixed activations on nodes as in MLPs). Each edge function is
parameterised as a sum of a base term and a B-spline expansion:

```
φ(x) = w_b · SiLU(x)  +  w_s · Σ_k  c_k · B_k(x)
```

where:
- `w_b`, `w_s`   — learned scalar weights
- `SiLU(x) = x / (1 + exp(−x))`  — smooth base activation
- `B_k(x)`       — k-th B-spline basis function of order `p` on a uniform grid
- `c_k`          — spline coefficients (learned during training)

#### B-spline basis (Cox–de Boor recursion)

Given a knot grid `{t_0, t_1, ..., t_G}` and spline order `p`, the basis functions
are built recursively:

```
B_k^0(x) = 1   if  t_k ≤ x < t_{k+1},  else 0          (order 0)

B_k^p(x) = (x − t_k)     / (t_{k+p} − t_k)     · B_k^{p−1}(x)
          + (t_{k+p+1} − x) / (t_{k+p+1} − t_{k+1}) · B_{k+1}^{p−1}(x)
```

This is evaluated exactly in `ESS_kan._b_splines_numpy()` using NumPy broadcasting,
mirroring the `efficient_kan` training library without any approximation.

#### KAN layer forward pass

For a layer with input `x ∈ R^F` and output `y ∈ R^{F'}`:

```
B(x) ∈ R^{F × (G + p)}         # B-spline bases for each input feature
y    = SiLU(x) · W_b^T  +  B(x).reshape(F·(G+p)) · W_s^T
```

where `W_b ∈ R^{F' × F}` and `W_s ∈ R^{F' × F·(G+p)}` are the base and spline
weight matrices stored in `KAN/splines_kan.json`.

#### Our specific network

```
Input  x = [I_norm, SoC, T_norm, dI_norm]  ∈ R^4

          KAN layer 1  (4 → hidden)
          KAN layer 2  (hidden → 1)

Output V_norm ∈ R^1
       V = V_norm · (V_max − V_min) + V_min    [V, cell-level]
```

Input normalisation:
```
I_norm  = I / I_abs_max                         I in kW/V
T_norm  = (T − T_min) / (T_max − T_min)        T in °C
dI_norm = (I[k] − I[k−1]) / I_abs_max          dynamic current step
SoC     passed as-is ∈ [0, 1]
```

#### OCV warm-start and current derivation

Because `I` depends on `V` and `V` depends on `I`, a single-iteration scheme is used:

```
1.  V_init  = V_last  (last predicted V, or OCV(SoC) at start)
2.  I_est   = p_kW / V_init
3.  V_kan   = KAN(I_est, SoC, T, dI)
4.  I_final = p_kW / V_kan             (one Newton step)
```

**Unit convention** (matches ennc_lite):
```
I  = p_kW / V_cell          [kW/V — numerically equivalent to cell amps at ~1 V scale]
en = |I · delta_t| / Q_n    [SoE increment per timestep]
```

Splines file: `KAN/splines_kan.json`.

---

## Thesis Comparison Methodology

### Scenario Matrix

All four models are tested across a full factorial:

| Dimension | Values |
|---|---|
| ESS model | `linear`, `empirical`, `ennc_lite`, `kan` |
| Simulation mode | `offline` (90-day train window), `online` (14-day rolling) |
| Parallelization | `no`, `yes` |
| Seeds | `10`, `11`, `12` |

Total: 4 × 2 × 2 × 3 = **48 runs** (empirical fails all 12).

### Single Config Approach

Rather than maintaining per-model config files, a single template
`data/data_thesis.json` is patched in memory at runtime by `scripts/main_thesis.py`.
For each run the runner:

1. Loads `data/data_thesis.json` into a Python dict
2. Overwrites `global.Seed`, `global.Simulation`, `global.Parallelization`
3. Sets `architecture.mgX.ESS.model` for each MG
4. Writes to a temp file → passes as `--data_file` to `main.py`
5. Deletes the temp file after the run

All model-specific parameters (`ennc_lite_model`, `temp_c`, `V_n`, `Q_n`, voltage bounds)
are already present in the template, so any model can be activated without editing
anything else.

### What the Offline Mode Measures

`offline_train_days=90` is the training history window fed to the GA. The GA runs once
over that window to find optimal FIS parameters. A final test evaluation then runs on
the last day of the dataset. `min_cost` is the community cost on that test day in
EUR/day.

### What the Online Mode Measures

Rolling window optimisation: for each time slot the GA re-optimises over the last
`Online window = 14` days of history. `mean_cost_c` is the average per-day cost
across all windows.

---

## Key Findings

### Economic results (mean across seeds 10, 11, 12)

| Model | Offline [EUR/day] | Online [EUR/day] |
|---|---|---|
| Linear | 1.695 | 1.075 |
| ENNC-lite | 1.372 | 1.146 |
| KAN | 1.370 | 1.143 |

- **Offline**: both ENNC-lite and KAN outperform Linear (cost reduced ~19%)
- **Online**: Linear is slightly cheaper (~6% better than ENNC-lite/KAN)
- Parallelization changes runtime only — zero effect on optimised cost

### Runtime

| Model | Offline [s] | Online [s] |
|---|---|---|
| Linear | ~25 | ~338 |
| ENNC-lite | ~28 | ~417 |
| KAN | ~61 | ~1061 |

KAN is ~2× slower than ENNC-lite offline and ~2.5× slower online, for essentially
the same cost outcome.

### Why ENNC-lite and KAN produce near-identical results

Both models predict terminal voltages in the 3.7–4.0 V range with ≤4.4% deviation
between them. This means:

1. Their per-step SoE updates differ by ≤4.4% — within the GA's sensitivity threshold
2. With the same random seed the GA follows the same exploration path and finds a
   bit-for-bit identical optimal FIS parameter vector (`best_ind`)
3. The small cost difference between them (~0.003 EUR/day) is a test-phase effect
   from slightly different SoE trajectories, not a different dispatch strategy

The meaningful comparison is **Linear vs {ENNC-lite, KAN}**: the voltage-based models
produce a qualitatively different SoE profile (battery stays 0.38–0.50 vs depleting
to 0.15 for Linear).

---

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Run a single scenario

```powershell
python main.py `
  --num_MGs 2 `
  --data_file data/data_thesis.json `
  --simulation offline `
  --approach hier `
  --execution 1 `
  --save_dir results/my_run `
  --dynamic_dir linear_test `
  --offline_train_days 90
```

### Run the full thesis comparison (36 valid runs)

```powershell
py -3 scripts/main_thesis.py --models linear,ennc_lite,kan
```

Optional flags:
```
--seeds 10,11,12       random seeds (default: 10,11,12)
--num_mgs 2            number of MGs (default: 2)
--simulations offline,online
--par_modes no,yes
```

### Generate reports

```powershell
# Standard thesis figures (4 figures + Markdown table)
py -3 scripts/thesis_report.py `
  --csv results/thesis_YYYYMMDD_HHMMSS/runs.csv `
  --out_dir results/thesis_YYYYMMDD_HHMMSS/report

# Extra figures (SoE trajectory, savings vs baseline, runtime scatter, seed strip)
py -3 scripts/thesis_extra_plots.py `
  --results_dir results/thesis_YYYYMMDD_HHMMSS `
  --csv results/thesis_YYYYMMDD_HHMMSS/runs.csv `
  --out_dir results/thesis_YYYYMMDD_HHMMSS/report
```

---

## Project Structure

```
.
├── main.py                          framework entry point
├── data/
│   ├── data_thesis.json             unified thesis config (all models)
│   ├── data.json                    default single-run config
│   └── raw_data.csv                 365-day, 15-min interval dataset
├── EMS/
│   └── Community/MG/ESS/
│       ├── ESS.py                   base class (linear SoE update + wear cost)
│       ├── ESS_linear.py
│       ├── ESS_empirical.py
│       ├── ESS_ennc_lite.py         3D LUT voltage model
│       └── ESS_kan.py               KAN B-spline voltage model (NEW)
├── ENNC/
│   ├── ennc_lite_model.json         offline LUT (SoC x I x T -> V)
│   ├── ennc_lite_model_online.json  online LUT variant
│   ├── dataset_generator_RWx.py
│   └── configs/                     scenario config files
│       ├── data_linear_regular_fast.json
│       ├── data_linear_online_w14.json
│       ├── data_linear_online_w28.json
│       ├── data_linear_large_benchmark.json
│       ├── data_linear_online_practical.json
│       ├── data_ennc_lite_regular_fast.json
│       ├── data_ennc_lite_online_w14.json
│       ├── data_ennc_lite_online_w28.json
│       ├── data_ennc_lite_large_benchmark.json
│       ├── data_ennc_lite_online_tuned.json
│       └── data_ennc_lite_example.json
├── KAN/
│   ├── splines_kan.json             exported B-spline weights + norm params
│   ├── best_model.pt                trained KAN checkpoint (PyTorch, training only)
│   ├── config.json                  training hyperparameters
│   └── *.pdf                        training diagnostics (loss, activations, error dist)
├── scripts/
│   ├── main_thesis.py               48-run batch runner
│   ├── thesis_report.py             4 standard figures + Markdown table
│   ├── thesis_extra_plots.py        SoE/dispatch trajectories + 3 additional figures
│   └── ...                          earlier exploration scripts
├── Trainer/GA/GA.py                 Genetic Algorithm
├── requirements.txt
└── results/                         generated outputs (not versioned)
```

---

## Config Reference (`data/data_thesis.json`)

Key fields relevant to ESS model selection:

```json
{
  "global": {
    "Simulation":      "offline",    // patched at runtime
    "Parallelization": "no",         // patched at runtime
    "Seed":            10,           // patched at runtime
    "Online window":   14
  },
  "architecture": {
    "mg0": {
      "ESS": {
        "model":          "linear",  // patched at runtime: linear|ennc_lite|kan
        "V_n":            3.6,       // cell nominal voltage [V]
        "Q_n":            5,         // capacity denominator for SoE update
        "ennc_lite_model":"ENNC/ennc_lite_model.json",
        "temp_c":         25.0
      }
    }
  },
  "optimization_params": {
    "meta_params": {
      "population_size":   20,
      "number_generations": 15
    }
  }
}
```

---

## Notes

- `results/` is versioned and contains the full thesis run outputs (36 valid runs, figures, and `runs.csv`).
- KAN inference requires only NumPy — `best_model.pt` is only needed to retrain.
- Empirical model is excluded from the thesis comparison (ECM parameter mismatch
  causes SoE bounds violations on every run).
- `py -3` on Windows may bypass the `.venv` even when it is active. `main_thesis.py`
  resolves this by walking the directory tree to find `.venv/Scripts/python.exe`.
