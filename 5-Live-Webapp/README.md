# 5 · Live Webapp

The code behind the public site, **[shunnchenn.github.io/Steal_IQ](https://shunnchenn.github.io/Steal_IQ/)**: the leaderboard
(Steal+, Burst), the season metrics and the steal-odds calculator. `webapp.py` computes them and writes them into the
payload embedded in `docs/index.html`. The page itself stays in `docs/` at the repository root, because GitHub Pages
serves only the root or `docs/`.

```
5-Live-Webapp/
├── webapp.py      refit the calculator and leaderboard, write results/ and figures/, sync docs/index.html
├── results/       leaderboard, validation, calculator coefficients, the site payload (generated; not committed)
└── figures/       the site's figures (generated; not committed)
```

## Update the site

```bash
python3 1-Data-Ingestion/ingest.py meta     # only if the data changed: rebuild the per-season tables
python3 5-Live-Webapp/webapp.py             # refit, rewrite results/ and figures/, sync docs/index.html
```

Then commit `docs/index.html` and push; Pages republishes within a few minutes. `python3 2-Data-Analysis/stealiq.py v15`
runs the same step.

## What made his steals work

`run_drivers` (also `python3 2-Data-Analysis/stealiq.py drivers`) splits each successful steal's edge over an
average steal, from the success model, into the jump, speed, lead, the pitch he ran on, the catcher, the situation and
the runner's own effect; each runner-season shows the shares of what helped, as a bar in the leaderboard and in his card.
The parts add up exactly to the model's edge (checked to 1e-14). It reads the leaderboard's payload, so it does not refit it.

## The calculator

The 2023–26 calculator runs the best predictor in the project: the paper's per-base success GLMM (AUROC 0.803 on the
2026 attempts, against 0.782 for v16; `2-Data-Analysis/results/1-Paper-GLMM/paper_forward_test_all_models.csv`). A browser cannot
know who is running, pitching or catching, so it runs the model's fixed part, every player's own effect at average. Fit
on 2023–25 and scored on the same 2026 attempts, that part reaches AUROC 0.802 (`results/calculator.csv`). The page
sets each attempt's chance of being safe against the break-even rate for its base and outs.

`webapp.py` (`run_calculator`, also `python3 2-Data-Analysis/stealiq.py calc`) does it in four steps on every run:

1. It reads the specification that won the paper's cross-validation (`paper_success_cross_validation.csv`) and refits it on every
   2023–26 attempt, per base.
2. It exports the fit term by term (coefficient, input, centring) with the slider ranges, the defaults and the break-even
   rates, into `CALC_MODEL` in `docs/index.html`.
3. Before writing, it checks the formula twice on every attempt: in Python against the model's own design matrix, then
   the page's own JavaScript (`calcEta`, run in node). Either gap above 1e-9 stops the run.
4. It scores the same model fit on 2023–25 on the paper's 2026 forward-test attempts; the page quotes that number.

When the paper's model changes, rerun `stealiq.py success`, then `stealiq.py calc`: the calculator follows. A new term
in the specification needs one line in `CALC_TERMS` (how the page computes it from the inputs) and nothing else; if the
paper's best model stops being the success GLMM, the step says so. The 2015–22 era keeps the four-input v15 model, fit
on its own attempts; the same model fit on 2023–26 (`results/success_model.csv`) still supplies the two lead weights
behind the leaderboard's Ground and Burst.
