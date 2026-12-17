# 2-Data-Analysis/results/3-Engines-v12-v13: v12 and v13 gradient-boosting engines, kept for the record

v12 (success) and v13 (attempt decision): AUROC by feature block, validation splits, calibration. Written by `stealiq.py v12 v13` (research.py).

| File | What it is |
|---|---|
| `v12_auroc_by_block.csv` | The v12 success engine's accuracy (AUROC) as each block of inputs is added. |
| `v12_calibration.csv` | The v12 engine's predicted against observed success, by tenth of prediction. |
| `v12_validation.csv` | The v12 engine tested three ways: random, grouped by player, and forward in time. |
| `v13_attempt_decision.csv` | The v13 decision engine (does the runner go?): AUROC and precision-recall area by input block and split. |
| `v13_calibration.csv` | The v13 engine's predicted against observed attempt rates in the forward test. |
| `v13_selection_effect.csv` | How often runners attempt a steal, by fifth of sprint speed. |
| `v13_speed_percentiles.csv` | Sprint-speed percentiles among the runners on first with second base open (the opportunities). |
