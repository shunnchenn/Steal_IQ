# 5-Live-Webapp/results: The live site: calculator, leaderboard and season metrics

What the public site shows: the steal-odds calculator, the season metrics (Steal+, Burst) and the payload written into docs/index.html. Written by `python3 5-Live-Webapp/webapp.py`.

**Headline.** Calculator: the success GLMM's fixed part, AUROC 0.802 on the 2026 forward test (calculator.csv).

| File | What it is |
|---|---|
| `calculator.csv` | The calculator on the live site: the success model's fixed part for each base, term by term exactly as the page computes it, with its accuracy (AUROC) on the 2026 forward test. |
| `steal_drivers.csv` | What made each runner-season's steals work, from the success model: the share of his edge that came from his jump, speed, lead, the pitch, the catcher, the situation and his own extra skill. The leaderboard draws it as the "Made of" bar. |
| `success_model.csv` | The v15 four-input logistic regression fit on 2023-26: intercept, four coefficients and cross-validated AUROC. Its lead weights define Ground and Burst on the leaderboard, and the 2015-22 calculator uses the same four inputs fit on that era. |
| `v15_leaderboard.csv` | The published leaderboard: every qualified runner-season's Steal+, Burst and percentiles. |
| `v15_players.json` | The data the site loads (league fits, validation and every player), written into docs/index.html. |
| `v15_reliability.csv` | How much of one season's Steal+ is signal and how much is chance. |
| `v15_reliability_top.csv` | The top runner-seasons, each with the range chance alone would produce. |
| `v15_validation.csv` | The validation behind each claim the site makes about its season metrics. |
