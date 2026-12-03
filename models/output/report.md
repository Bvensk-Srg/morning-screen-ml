# Early-warning model — test report

- Question: at day 15, will a staff member finish the month below 80% of target?
- Training months: 2025-09 .. 2026-07 (990 staff-months); test months: 2026-08, 2026-09, 2026-10 (270 staff-months, 58 actually missed 80%).
- Costs: ₺50,000 per missed at-risk person, ₺2,000 per coaching intervention (break-even probability 0.04).
- Chosen model (by validation cost): **Gradient boosting**, threshold **0.02** (chosen on out-of-fold validation months, not on test).

## Test results

|                                      |   precision |   recall |   f1 |   flagged | total_cost   |
|:-------------------------------------|------------:|---------:|-----:|----------:|:-------------|
| Baseline rule (pace < 80% at day 15) |        0.63 |     0.83 | 0.72 |        76 | ₺652,000     |
| Logistic regression (threshold 0.14) |        0.53 |     0.97 | 0.69 |       105 | ₺310,000     |
| Gradient boosting (threshold 0.02)   |        0.35 |     1    | 0.52 |       167 | ₺334,000     |
| Flag nobody                          |        0    |     0    | 0    |         0 | ₺2,900,000   |
| Flag everybody                       |        0.21 |     1    | 0.35 |       270 | ₺540,000     |

## Confusion matrices (rows = actual, columns = predicted)

**Baseline rule**: made 80% & not flagged 184, made 80% but flagged 28, missed & not flagged 10, missed & flagged 48  
**Gradient boosting**: made 80% & not flagged 103, made 80% but flagged 109, missed & not flagged 0, missed & flagged 58  

## Top feature importances (permutation, test)

|                     |   drop in avg precision |
|:--------------------|------------------------:|
| pace_vs_expected    |                  0.2823 |
| sales_to_target     |                  0.1034 |
| n_transactions      |                  0.0161 |
| store_id            |                  0.0107 |
| avg_basket          |                  0.0049 |
| month_cos           |                  0.0046 |
| discount_rate       |                  0.0031 |
| mix_dishwasher      |                  0.0013 |
| mix_washing_machine |                  0.0005 |
| mix_dryer           |                  0.0005 |

## Missed at-risk staff (false negatives)

None.

## False alarms (false positives)

| staff_id   | store_id   | month   |   risk_probability |   pace_vs_expected |   prev_attainment |   tenure_months |   attainment |
|:-----------|:-----------|:--------|-------------------:|-------------------:|------------------:|----------------:|-------------:|
| SP37       | ST10       | 2026-08 |               0.9  |               0.59 |              0.6  |            29.1 |         0.98 |
| SP27       | ST07       | 2026-10 |               0.86 |               0.43 |              0.83 |            33.3 |         0.83 |
| SP82       | ST22       | 2026-08 |               0.81 |               0.67 |              0.46 |            55.6 |         1.03 |
| SP44       | ST11       | 2026-10 |               0.81 |               0.7  |              0.59 |            33.7 |         0.9  |
| SP42       | ST11       | 2026-10 |               0.8  |               0.62 |              0.57 |            32   |         0.92 |

## At-risk staff the baseline rule missed (with the model's risk)

| staff_id   | store_id   | month   |   risk_probability |   pace_vs_expected |   prev_attainment |   tenure_months |   attainment |
|:-----------|:-----------|:--------|-------------------:|-------------------:|------------------:|----------------:|-------------:|
| SP38       | ST10       | 2026-08 |               0.41 |               0.85 |              0.72 |            61.1 |         0.72 |
| SP64       | ST17       | 2026-08 |               0.1  |               0.95 |              1.08 |            56.9 |         0.73 |
| SP71       | ST18       | 2026-08 |               0.35 |               0.87 |              0.68 |           112.6 |         0.63 |
| SP16       | ST04       | 2026-09 |               0.11 |               0.89 |              0.95 |            84.5 |         0.72 |
| SP70       | ST18       | 2026-09 |               0.16 |               0.84 |              2.12 |            68.9 |         0.61 |
| SP75       | ST19       | 2026-09 |               0.28 |               0.82 |              0.98 |            43.7 |         0.73 |
| SP15       | ST04       | 2026-10 |               0.14 |               0.95 |              0.83 |            45.6 |         0.78 |
| SP37       | ST10       | 2026-10 |               0.55 |               0.82 |              0.61 |            31.1 |         0.54 |
| SP65       | ST17       | 2026-10 |               0.35 |               0.81 |              0.93 |           112.5 |         0.79 |
| SP71       | ST18       | 2026-10 |               0.29 |               0.96 |              0.5  |           114.6 |         0.74 |

Charts: `cost_curve.png`, `confusion_matrices.png`, `feature_importance.png`. Predictions: `data/predictions.csv`.