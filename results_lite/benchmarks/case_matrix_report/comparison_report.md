# ENNC-lite vs Linear Case Matrix

## Main Table

| Case | Sim | Parallel | Window | Linear Cost | ENNC-lite Cost | Delta | Gain % |
|---|---|---|---:|---:|---:|---:|---:|
| off_np_28 | offline | no | 28 | 1.7930 | 1.2440 | 0.5490 | 30.62% |
| on_np_14 | online | no | 14 | 1.1170 | 1.1750 | -0.0580 | -5.19% |
| off_p_28 | offline | yes | 28 | 1.7930 | 1.2440 | 0.5490 | 30.62% |
| on_p_14 | online | yes | 14 | 1.1170 | 1.1600 | -0.0430 | -3.85% |

## Ranking (Best ENNC-lite Gain First)

| Rank | Case | Gain % |
|---:|---|---:|
| 1 | off_np_28 | 30.62% |
| 2 | off_p_28 | 30.62% |
| 3 | on_p_14 | -3.85% |
| 4 | on_np_14 | -5.19% |

## Figures

![Grouped Cost](figure_1_grouped_cost.png)

![Delta Percent](figure_2_delta_pct.png)

![Grouped Monthly](figure_3_grouped_monthly.png)

## Notes
- Positive gain means ENNC-lite has lower cost than linear.
- Online no-PV derived metrics are not emphasized due to known aggregation issues in the current main.py.