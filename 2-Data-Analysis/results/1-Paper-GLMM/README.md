# 2-Data-Analysis/results/1-Paper-GLMM: The paper (StealIQ_Paper.pdf, StealIQ_Figure_Discussion.pdf)

Per-base logistic mixed models (GLMMs) with runner, pitcher and catcher random intercepts. The success model (inputs through the release of the pitch) is the best predictor of a steal; the decision model (pre-pitch inputs only) makes the go / hold call against the break-even rate. Written by `stealiq.py decide success popchoice paperfigs` (and `glmmcheck`), code in paper.py.

**Headline.** Success GLMM: AUROC 0.803 (95% CI 0.785-0.821) on 3,145 attempts of 2026, fit on 2023-25; decision GLMM 0.635; v16 tuned 0.782 on the same attempts (paper_forward_test_all_models.csv).

| File | What it is |
|---|---|
| `paper_anatomy.csv` | The median steal of second: lead, ground gained, sprint speed, delivery time, pitch flight time and pop time (paper, Figure 1). |
| `paper_break_even.csv` | The success rate a steal of second or third must beat to gain runs, by outs (paper, Figure 2, Table A2). |
| `paper_break_even_by_count.csv` | The same break-even rate by base, outs and count, from the 288-state run expectancy of 2023-26 (paper, Limitations). |
| `paper_calibration_all_models.csv` | Predicted against observed success in 2026, in bins, for every model (paper, Figure 4B). |
| `paper_decision_calibration.csv` | Predicted against observed success in 2026 for the decision model, in bins, by base. |
| `paper_decision_cross_validation.csv` | How the count enters the decision model, chosen by five-fold cross-validation on 2023-25 (paper, Table C4). |
| `paper_decision_fixed_effects.csv` | The decision model's fixed effects for each base (paper, Figure 5, Table B2). Rows with model = evaluation belong to the retired decision-plus-ground-gained model. |
| `paper_decision_forward_test.csv` | The decision model's forecast test for each base, against simpler before-the-pitch models (its calibration is quoted in paper §4.3). |
| `paper_decision_player_effects.csv` | Every player's shrunken effect in the decision model (paper, Table 5). |
| `paper_decision_value.csv` | Runs per attempt in 2026 by how far the decision model's prediction cleared the break-even bar, with go and hold totals (paper, Figure 10). |
| `paper_decision_variance.csv` | How much runners, pitchers and catchers differ in the decision model, with likelihood-ratio intervals (paper, Figure 9A, Table B3). |
| `paper_forward_test_all_models.csv` | The headline: every model fit on 2023-25 and scored on the same 2026 attempts, with AUROC (a runner-clustered interval, and by base), log loss, Brier score, calibration and the paired difference from v16 (paper, Table 2, Figure 4). |
| `paper_green_light.csv` | The 2027 green-light list: each recent runner's predicted success by outs, against an average and a tough battery (paper, Figure 11, Table 4). |
| `paper_ground.csv` | The ground a runner needs by release to clear each break-even rate, by base, outs and catcher, and the share of attempts that reach it (paper, Figure 6). |
| `paper_influence.csv` | Each input's weight in log-odds per standard deviation (indicators 0 to 1), in the decision and success models, by base (paper, Figure 5). |
| `paper_mixed_model_check.csv` | Proof of the mixed-model code: the estimates recovered from 20 simulated data sets, and a cross-check against statsmodels (paper, Table C1). |
| `paper_pop_time_choice.csv` | Steals of third: pop time to third against pop time to second in the decision model, on the same attempts (paper, Table C3). |
| `paper_recalibration.csv` | The calibration fix: each model before and after rescaling by a slope fitted out of fold on 2023-25, scored on 2026 (paper §4.3). |
| `paper_roc_curves.csv` | The ROC curve of every model on 2026 (paper, Figure 4A). |
| `paper_run_expectancy.csv` | Runs scored from each base-out state to the end of the half-inning, by season: the run-expectancy table (paper, Appendix A). |
| `paper_run_expectancy_by_count.csv` | Runs to the end of the half-inning by season, base-out state and count (288 states), from the cached Statcast games. |
| `paper_runner_speed.csv` | Runner-season speed against success: the correlation with and without Josh Naylor, binomial noise, reliability, the true spread and the corrected correlation (paper, Figure 8). |
| `paper_speed_bins.csv` | Steals of second by sprint-speed bin: stolen bases and caught stealing by season, success, runner-seasons and attempts per runner-season (paper, Table 3). |
| `paper_speed_second_base.csv` | Sprint speed and steals of second, season by season: slope, p-value, swing, AUROC and the runner-level correlation (paper, Figure 7). |
| `paper_success_cross_validation.csv` | Choosing the success model: each candidate specification scored by five-fold cross-validation on 2023-25 only, per base (paper, Table C2). |
| `paper_success_fixed_effects.csv` | The success model's fixed effects for each base, 2023-26, with each input's 10th and 90th percentiles (paper, Table B1). |
| `paper_success_player_effects.csv` | Every player's shrunken effect in the success model: his skill once the jump and the pitch are accounted for. |
| `paper_success_variance.csv` | How much runners, pitchers and catchers differ in the success model (the random-intercept standard deviations), with likelihood-ratio intervals (paper, Figure 9B, Table B3). |
