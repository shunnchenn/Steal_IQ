# 2-Data-Analysis/results/4-Studies: Studies behind the archived technical report

Powers et al. replication and speed suppression, delivery time from video, pre-pitch inputs, game context, learner choice, pitch type, jump speed, expected ground. Written by `stealiq.py powers prepitch needle context algo jump prior expground counts pitchloc disengage statcastcs` (research.py).

| File | What it is |
|---|---|
| `study_delivery_time.csv` | The pitcher's delivery time, measured from video, as an input: its coefficient estimated five ways (technical report §6.2). |
| `study_disengagements.csv` | Disengagements so far in the plate appearance (pickoff throws and step-offs), added to the decision model and tested on 2026 (research.py §16). |
| `study_expected_ground.csv` | Ground gained predicted from the runner's and pitcher's histories, and whether it improves the decision model on 2026 (research.py §13). |
| `study_jump_runners.csv` | Each runner's ground gained, split into the part from his jump speed and the part from the pitcher's time. |
| `study_jump_speed.csv` | Each attempt's jump speed (technical report §6.4). |
| `study_jump_tests.csv` | Tests of jump speed: how ground gained splits into it, how repeatable it is, and what it adds out of sample. |
| `study_learning_algorithms.csv` | Logistic regression against splines, XGBoost and LightGBM on the same attempts (technical report §2.2). |
| `study_pitch_location.csv` | The pitch's speed and location added to the success model, tested on 2026 (research.py §15; paper, Limitations). |
| `study_pitch_type.csv` | Success, and observed minus expected success, by pitch type (technical report §3.3). |
| `study_pitch_type_by_state.csv` | Pitch type crossed with the game state, and tests of whether the two interact. |
| `study_powers_summary.json` | The summary of the Powers et al. and speed-suppression study: the verdict, the reproduced coefficients of the shipped model, the M2 maximum-likelihood fit and the delivery-time test. |
| `study_pre_pitch_context.csv` | A before-the-pitch model with the game context added. |
| `study_pre_pitch_delivery.csv` | The pitcher's 2023 delivery profile as an input to a before-the-pitch model (technical report §6.3). |
| `study_pre_pitch_inputs.csv` | Six before-the-pitch inputs on one scale, to see which moves the chance of success most (technical report §6.3). |
| `study_prior_delivery.csv` | The pitcher's earlier delivery times as a before-the-pitch input (technical report §6.5). |
| `study_speed_suppression.csv` | Sprint speed's coefficient across models M0 to M3, how much of it runs through ground gained (mediation), mixed-model fits and speed bands (technical report §4). |
| `study_statcast_caught_stealing.csv` | The success model against Statcast's own caught-stealing probability, on the same 2026 attempts (research.py §16). |
| `study_success_by_count.csv` | Success on steals of second by the count before the pitch, pooled and season by season, with Wilson intervals (research.py §14). |
