# Runtime Case Report

| Case | Sim | Parallel | Window | Linear (s) | ENNC-lite (s) | Delta (s) | ENNC Runtime Gain % |
|---|---|---|---:|---:|---:|---:|---:|
| off_np_14 | offline | no | 14 | 29.605 | 38.580 | -8.975 | -30.32% |
| off_np_28 | offline | no | 28 | 55.495 | 71.803 | -16.308 | -29.39% |
| on_np_14 | online | no | 14 | 629.534 | 835.767 | -206.233 | -32.76% |
| on_np_28 | online | no | 28 | 1162.347 | 1588.089 | -425.742 | -36.63% |
| off_p_14 | offline | yes | 14 | 6.822 | 7.849 | -1.027 | -15.05% |
| off_p_28 | offline | yes | 28 | 9.125 | 10.722 | -1.597 | -17.50% |
| on_p_14 | online | yes | 14 | 89.592 | 124.642 | -35.050 | -39.12% |
| on_p_28 | online | yes | 28 | 155.429 | 216.862 | -61.433 | -39.52% |

![Runtime Grouped](figure_5_runtime_grouped.png)

![Runtime Gain](figure_6_runtime_gain_pct.png)