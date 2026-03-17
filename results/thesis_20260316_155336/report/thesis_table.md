# Thesis Battery Model Comparison

Reference: **Linear**


## Offline (90-day)

| Model | N | Mean cost | Std | Min | Max | Gain vs Linear |
|---|---:|---:|---:|---:|---:|---:|
| Linear *(ref)* | 6 | 1.6923 | 0.1735 | 1.4740 | 1.8450 | +0.00% |
| ENNC-lite | 6 | 1.3720 | 0.1317 | 1.2030 | 1.4730 | +18.93% |
| KAN | 6 | 1.3700 | 0.1294 | 1.2040 | 1.4690 | +19.05% |

## Online (14-day window)

| Model | N | Mean cost | Std | Min | Max | Gain vs Linear |
|---|---:|---:|---:|---:|---:|---:|
| Linear *(ref)* | 6 | 1.0753 | 0.0069 | 1.0690 | 1.0840 | +0.00% |
| ENNC-lite | 6 | 1.1457 | 0.0429 | 1.1090 | 1.2000 | -6.54% |
| KAN | 6 | 1.1423 | 0.0462 | 1.0980 | 1.1990 | -6.23% |
