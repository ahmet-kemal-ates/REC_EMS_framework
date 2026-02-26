# Final Exam Report - ENNC-lite Integration in REC HEMS

## 1. Objective and Scope
This work addresses the exam assignment topic from `report_kerbal_topic.pdf`: integration and evaluation of a data-driven ESS model inside the REC HEMS framework.

Implemented model in framework:
- `linear` ESS baseline
- `ennc_lite` ESS data-driven model

Evaluation strategy (aligned with papers [2] and [3]):
- Economic performance (`min_cost`, daily/monthly derived cost)
- Computational cost (runtime)
- Robustness over seeds (mean/std)
- Interpretability/behavior checks (SoE, alpha, ESS wear proxies)

Given execution-time constraints, a reduced but representative subset was used for runtime/robustness deep analysis.

## 2. Experimental Design
### 2.1 Case Matrix
Primary comparison cases:
- `off_np_28` (offline, no parallel, 28-day window)
- `on_np_14` (online, no parallel, 14-day window)
- `off_p_28` (offline, parallel, 28-day window)
- `on_p_14` (online, parallel, 14-day window)

### 2.2 Robustness Subset
Seed robustness tested on two critical cases:
- `off_np_28` (best ENNC-lite improvement case)
- `on_np_14` (online degradation case)

Seeds used: `10, 11, 12`.

## 3. Main Results
### 3.1 Economic Comparison
From [comparison_summary.csv](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/comparison_summary.csv):

- `off_np_28`: linear `1.793` vs ENNC-lite `1.244` -> `+30.62%` gain for ENNC-lite.
- `off_p_28`: linear `1.793` vs ENNC-lite `1.244` -> `+30.62%` gain for ENNC-lite.
- `on_np_14`: linear `1.117` vs ENNC-lite `1.175` -> `-5.19%` (linear better).
- `on_p_14`: linear `1.117` vs ENNC-lite `1.160` -> `-3.85%` (linear better).

Interpretation:
- Offline: ENNC-lite consistently improves REC economic objective.
- Online: linear remains slightly better in tested settings.

### 3.2 Runtime Comparison
From [runtime_case_summary.csv](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/runtime_case_summary.csv):

- ENNC-lite is slower than linear in all measured cases.
- Runtime overhead ranges roughly `15%` to `40%` depending on scenario.
- Largest overhead is in online settings.

This matches the expected tradeoff emphasized in [3]: better model expressiveness usually increases compute load.

### 3.3 Robustness (Seed Mean/Std)
From [robustness_summary.csv](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/robustness_summary.csv):

- `off_np_28` (3 seeds):
  - linear mean `1.6397` (std `0.2359`)
  - ENNC-lite mean `1.3253` (std `0.0888`)
  - mean gain `+19.17%` (ENNC-lite better)
- `on_np_14` (3 seeds):
  - linear mean `1.1107` (std `0.0458`)
  - ENNC-lite mean `1.1627` (std `0.0214`)
  - mean gain `-4.68%` (linear better)

Conclusion from robustness:
- The offline advantage and online disadvantage are stable under tested seeds.

### 3.4 ESS/Trajectory Behavior
From [ess_behavior_summary.csv](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/ess_behavior_summary.csv) and trajectory plots in [trajectories](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/trajectories):

- SoE and alpha trajectories differ significantly between models, especially offline.
- In `off_np_28`, ENNC-lite shows lower total ESS wear cost proxy than linear on both MGs.
- In `on_np_14`, behavior differences are smaller and cost outcome remains favorable to linear.

These plots provide interpretable evidence supporting the aggregated cost metrics.

## 4. Produced Artifacts
- Cost report: [comparison_report.md](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/comparison_report.md)
- Runtime report: [runtime_report.md](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/runtime_report.md)
- Robustness report: [robustness_report.md](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/robustness_report.md)
- Key figures:
  - [figure_1_grouped_cost.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_1_grouped_cost.png)
  - [figure_2_delta_pct.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_2_delta_pct.png)
  - [figure_3_grouped_monthly.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_3_grouped_monthly.png)
  - [figure_5_runtime_grouped.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_5_runtime_grouped.png)
  - [figure_6_runtime_gain_pct.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_6_runtime_gain_pct.png)
  - [figure_7_robustness_errorbars.png](C:/Users/Asus/Desktop/Ahmet/VScodeFiles/copy_REC_EMS_framework-ennc-lite-integration/results_lite/benchmarks/case_matrix_report/figure_7_robustness_errorbars.png)

## 5. Assignment Alignment
Against exam requirements:
- Integration into existing REC HEMS framework: completed.
- Comparative testing and documentation: completed.
- Economic and computational evaluation: completed.
- Robustness evidence: completed (reduced subset).
- Interpretable analysis support: completed (trajectory + ESS behavior summaries).

Status:
- The work is in a strong delivery-ready state for exam submission.
- Remaining optional enhancement: extend robustness/runtimes from subset to full 8-case matrix for stronger statistical coverage.


