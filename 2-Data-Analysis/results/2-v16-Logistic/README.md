# 2-Data-Analysis/results/2-v16-Logistic: v16 pooled logistic regression, the previous best

One logistic regression for both bases on sprint speed, lead at first move, ground gained, pop time, pitch class and base; the tuned version adds splines and pairwise interactions chosen by Optuna in nested cross-validation. Superseded by the success GLMM (paper, Table 2). Written by `stealiq.py v16 v16checks` (research.py).

**Headline.** v16: AUROC 0.789 cross-validated on 2023-26 (v16_models.csv); 0.780 default and 0.783 tuned, fit on 2023-25 and scored on 2026 (v16_forward_test.csv).

| File | What it is |
|---|---|
| `v16_base_slopes.csv` | Separate slopes for steals of second and third. Rejected. |
| `v16_base_stolen.csv` | Whether the base being stolen (second or third) matters once the other inputs are in (technical report §3.3). |
| `v16_final_trials.csv` | Every trial of the final Optuna tuning run. |
| `v16_forward_test.csv` | v16 trained on 2023-25 and tested on 2026. |
| `v16_leakage_audit.csv` | When each candidate input becomes known, before or after the pitch (technical report §2.6). |
| `v16_models.csv` | The v16 headline: the shipped model, then adding pitch type, then the base, then tuning and isotonic calibration (technical report §3.2). |
| `v16_nested_choices.csv` | The configuration chosen in each outer fold of the nested cross-validation. |
| `v16_pop_time_prior_season.csv` | The catcher's pop time from the same season against the season before. |
| `v16_recalibration.csv` | Ways to correct the drift in predicted rates from one season to the next (technical report §2.5). |
| `v16_run_summary.json` | v16's run summary: the final settings, input importances, maximum-likelihood coefficients and the delivery-time coefficient. |
| `v16_score_audit_v12.csv` | A one-off audit of v12 with no score, the end-of-plate-appearance score, and a clean start-of-plate-appearance score. |
| `v16_score_audit_v13.csv` | The same one-off audit for v13. |
| `v16_score_leak_fix.csv` | A one-off record of v12 and v13 before and after the leaked score was removed. |
| `v16_weights.csv` | v16's input weights on one scale (technical report §3.4). |
