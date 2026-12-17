#!/usr/bin/env python3
"""
build_catalog.py — writes the repository's catalog: CATALOG.md and 0-Catalog.pdf at the root (every folder, data file,
result and figure: what it is and which code uses it, found by scanning the code) and a README.md in every results/
and figures/ folder with that folder's headline number. build_paper.py runs it after the PDFs.

Usage:  python3 build_catalog.py
"""
from __future__ import annotations
import re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stealiq as IQ  # noqa: E402
from stealiq import res_path  # noqa: E402

REPO = IQ.ROOT.parent
CODE = {"1-Data-Ingestion/ingest.py": "ingest.py", "1-Data-Ingestion/vision/delivery.py": "delivery.py",
        "2-Data-Analysis/core.py": "core.py", "2-Data-Analysis/paper.py": "paper.py", "2-Data-Analysis/research.py": "research.py",
        "5-Live-Webapp/webapp.py": "webapp.py", "2-Data-Analysis/build_paper.py": "build_paper.py",
        "2-Data-Analysis/build_notebook.py": "build_notebook.py", "2-Data-Analysis/literature.py": "literature.py"}
DESC = {
    "Raw_Attempts.csv": ("play_id", "Every tracked running event since 2023 from Savant's running-game drawer: stolen bases and caught stealing, plus pickoffs (PK), balks (BK) and disengagements (FB). Each row has the runner, pitcher, catcher, base, result, lead at first move and ground gained to release, and this file sets the attempt order every other table follows."),
    "Raw_Statcast_xCS.csv": ("play_id", "Statcast's own caught-stealing probability for each attempt (exp_cs), with the runner's distance from the base at his first move and as the pitch crosses the plate, and the pitchout and delayed-steal flags (Savant's catcher-throwing drawer)."),
    "Raw_Attempt_Context.csv": ("play_id", "Context from the MLB feed for each attempt: the pitcher's hand, the batter's side, the pitch code, outs, inning and disengagements. Its balls and strikes are recorded after the pitch and its score after the plate appearance, so neither is ever a model input."),
    "Raw_Statcast_Pitches.csv.gz": ("play_id", "The full Statcast row for the pitch of every attempt, matched through the MLB feed's at-bat and pitch numbers."),
    "Raw_Season.csv": ("runner_id, season", "One row per runner-season: sprint speed and running splits, stolen bases, caught stealing, attempts and team (the v7 features plus a live overlay)."),
    "Raw_Opportunities.csv.gz": ("play_id", "Every pitch thrown with a runner on first and second base open: the denominator of the decision model."),
    "poptime.csv": ("catcher_id, season", "Each catcher's pop time, arm strength and exchange time by season, from Savant."),
    "sprint_speed.csv": ("runner_id, season", "Statcast sprint speed for every runner, by season."),
    "team_map.csv": ("runner_id, season", "Each runner's team by season, for the site's display."),
    "league_sb_rates.csv": ("season", "League-wide regular-season stolen bases, caught stealing, games, success rate and attempts per game, from the MLB StatsAPI (all 30 teams)."),
    "people.csv": ("player_id", "The MLB name of every runner and batter id (MLB StatsAPI)."),
    "statcast_csv_docs.csv": ("field", "Savant's own definition of each Statcast CSV field (baseballsavant.mlb.com/csv-docs)."),
    "DF_v7_SSSI.csv": ("runner_id, season", "The frozen v7 season features (runner skill), an input to Raw_Season and the engines."),
    "DF_v7_xSB_Outcome.csv": ("runner_id, season", "The frozen v7 expected stolen-base outcomes, an input to Raw_Season."),
    "data_dictionary.csv": ("column", "Every column of the meta tables: its block, source, description and share non-missing, with the dropped columns listed."),
    "delivery_gold.csv": ("play_id", "The video timing scored against 50 hand-labelled clips: the accuracy check for delivery time."),
}
for s in range(2023, 2040):
    DESC[f"meta_{s}.csv"] = ("play_id + runner_id", f"The {s} table: one row per tracked running event, with every Statcast field, the MLB-feed context, the season's pop time and sprint speed, the delivery time measured from video, video links and quality-check flags.")
    DESC[f"delivery_{s}.csv"] = ("play_id", f"The pitcher's delivery time, measured from video, for every {s} steal attempt: the quality-check verdict, frames, delivery_s and confidence.")
RES = {"study_disengagements.csv": "Disengagements so far in the plate appearance (pickoff throws and step-offs), added to the decision model and tested on 2026 (research.py §16).",
       "study_statcast_caught_stealing.csv": "The success model against Statcast's own caught-stealing probability, on the same 2026 attempts (research.py §16).",
       "steal_drivers.csv": "What made each runner-season's steals work, from the success model: the share of his edge that came from his jump, speed, lead, the pitch, the catcher, the situation and his own extra skill. The leaderboard draws it as the \"Made of\" bar.",
       "calculator.csv": "The calculator on the live site: the success model's fixed part for each base, term by term exactly as the page computes it, with its accuracy (AUROC) on the 2026 forward test.",
       "success_model.csv": "The v15 four-input logistic regression fit on 2023-26: intercept, four coefficients and cross-validated AUROC. Its lead weights define Ground and Burst on the leaderboard, and the 2015-22 calculator uses the same four inputs fit on that era.",
       "v15_leaderboard.csv": "The published leaderboard: every qualified runner-season's Steal+, Burst and percentiles.",
       "v15_validation.csv": "The validation behind each claim the site makes about its season metrics.",
       "v15_reliability.csv": "How much of one season's Steal+ is signal and how much is chance.",
       "v15_reliability_top.csv": "The top runner-seasons, each with the range chance alone would produce.",
       "v15_players.json": "The data the site loads (league fits, validation and every player), written into docs/index.html.",
       "v12_auroc_by_block.csv": "The v12 success engine's accuracy (AUROC) as each block of inputs is added.",
       "v12_validation.csv": "The v12 engine tested three ways: random, grouped by player, and forward in time.",
       "v12_calibration.csv": "The v12 engine's predicted against observed success, by tenth of prediction.",
       "v13_attempt_decision.csv": "The v13 decision engine (does the runner go?): AUROC and precision-recall area by input block and split.",
       "v13_calibration.csv": "The v13 engine's predicted against observed attempt rates in the forward test.",
       "v13_selection_effect.csv": "How often runners attempt a steal, by fifth of sprint speed.",
       "v13_speed_percentiles.csv": "Sprint-speed percentiles among the runners on first with second base open (the opportunities).",
       "study_speed_suppression.csv": "Sprint speed's coefficient across models M0 to M3, how much of it runs through ground gained (mediation), mixed-model fits and speed bands (technical report §4).",
       "study_delivery_time.csv": "The pitcher's delivery time, measured from video, as an input: its coefficient estimated five ways (technical report §6.2).",
       "study_powers_summary.json": "The summary of the Powers et al. and speed-suppression study: the verdict, the reproduced coefficients of the shipped model, the M2 maximum-likelihood fit and the delivery-time test.",
       "study_pre_pitch_delivery.csv": "The pitcher's 2023 delivery profile as an input to a before-the-pitch model (technical report §6.3).",
       "study_pre_pitch_inputs.csv": "Six before-the-pitch inputs on one scale, to see which moves the chance of success most (technical report §6.3).",
       "study_expected_ground.csv": "Ground gained predicted from the runner's and pitcher's histories, and whether it improves the decision model on 2026 (research.py §13).",
       "study_success_by_count.csv": "Success on steals of second by the count before the pitch, pooled and season by season, with Wilson intervals (research.py §14).",
       "study_learning_algorithms.csv": "Logistic regression against splines, XGBoost and LightGBM on the same attempts (technical report §2.2).",
       "study_pre_pitch_context.csv": "A before-the-pitch model with the game context added.",
       "study_pitch_type.csv": "Success, and observed minus expected success, by pitch type (technical report §3.3).",
       "study_pitch_type_by_state.csv": "Pitch type crossed with the game state, and tests of whether the two interact.",
       "study_jump_speed.csv": "Each attempt's jump speed (technical report §6.4).",
       "study_jump_tests.csv": "Tests of jump speed: how ground gained splits into it, how repeatable it is, and what it adds out of sample.",
       "study_jump_runners.csv": "Each runner's ground gained, split into the part from his jump speed and the part from the pitcher's time.",
       "study_prior_delivery.csv": "The pitcher's earlier delivery times as a before-the-pitch input (technical report §6.5).",
       "study_pitch_location.csv": "The pitch's speed and location added to the success model, tested on 2026 (research.py §15; paper, Limitations).",
       "v16_models.csv": "The v16 headline: the shipped model, then adding pitch type, then the base, then tuning and isotonic calibration (technical report §3.2).",
       "v16_weights.csv": "v16's input weights on one scale (technical report §3.4).",
       "v16_forward_test.csv": "v16 trained on 2023-25 and tested on 2026.",
       "v16_leakage_audit.csv": "When each candidate input becomes known, before or after the pitch (technical report §2.6).",
       "v16_nested_choices.csv": "The configuration chosen in each outer fold of the nested cross-validation.",
       "v16_final_trials.csv": "Every trial of the final Optuna tuning run.",
       "v16_run_summary.json": "v16's run summary: the final settings, input importances, maximum-likelihood coefficients and the delivery-time coefficient.",
       "v16_pop_time_prior_season.csv": "The catcher's pop time from the same season against the season before.",
       "v16_base_stolen.csv": "Whether the base being stolen (second or third) matters once the other inputs are in (technical report §3.3).",
       "v16_base_slopes.csv": "Separate slopes for steals of second and third. Rejected.",
       "v16_recalibration.csv": "Ways to correct the drift in predicted rates from one season to the next (technical report §2.5).",
       "v16_score_leak_fix.csv": "A one-off record of v12 and v13 before and after the leaked score was removed.",
       "v16_score_audit_v12.csv": "A one-off audit of v12 with no score, the end-of-plate-appearance score, and a clean start-of-plate-appearance score.",
       "v16_score_audit_v13.csv": "The same one-off audit for v13.",
       "public_baselines.csv": "Published stolen-base models against this one, on the same attempts (technical report §5.2).",
       "public_ladder.csv": "What each input adds, one at a time, and why (technical report §3.1).",
       "public_seasons.csv": "The league's success rate and attempts per game, season by season (technical report §1.4).",
       "public_runner_level.csv": "Each model checked at the runner-season level (technical report §5.4).",
       "public_scenarios.csv": "Four real runner-seasons scored by each model.",
       "public_speed_by_season.csv": "Sprint speed against success, by season and pooled: the speed-only logistic fit with clustered p-values, the swing from the 10th to the 90th percentile, AUROC, the same for ground gained, and the runner-level correlation (technical report §4.4).",
       "public_powers_runner_effects.csv": "Powers et al.'s Figure 5 rebuilt on our steals of second: each runner's sprint speed, attempts, share safe, his own random effect and his combined effect from their model refit here (literature.py, part 4).",
       "public_speed_bins.csv": "For each season and half-foot-per-second speed bin: attempts, stolen bases, caught stealing, runners, and the share safe with a Wilson interval (technical report §4.4).",
       "paper_run_expectancy.csv": "Runs scored from each base-out state to the end of the half-inning, by season: the run-expectancy table (paper, Appendix A).",
       "paper_run_expectancy_by_count.csv": "Runs to the end of the half-inning by season, base-out state and count (288 states), from the cached Statcast games.",
       "paper_break_even.csv": "The success rate a steal of second or third must beat to gain runs, by outs (paper, Figure 2, Table A2).",
       "paper_break_even_by_count.csv": "The same break-even rate by base, outs and count, from the 288-state run expectancy of 2023-26 (paper, Limitations).",
       "paper_success_cross_validation.csv": "Choosing the success model: each candidate specification scored by five-fold cross-validation on 2023-25 only, per base (paper, Table C2).",
       "paper_decision_cross_validation.csv": "How the count enters the decision model, chosen by five-fold cross-validation on 2023-25 (paper, Table C4).",
       "paper_forward_test_all_models.csv": "The headline: every model fit on 2023-25 and scored on the same 2026 attempts, with AUROC (a runner-clustered interval, and by base), log loss, Brier score, calibration and the paired difference from v16 (paper, Table 2, Figure 4).",
       "paper_recalibration.csv": "The calibration fix: each model before and after rescaling by a slope fitted out of fold on 2023-25, scored on 2026 (paper §4.3).",
       "paper_roc_curves.csv": "The ROC curve of every model on 2026 (paper, Figure 4A).",
       "paper_calibration_all_models.csv": "Predicted against observed success in 2026, in bins, for every model (paper, Figure 4B).",
       "paper_success_fixed_effects.csv": "The success model's fixed effects for each base, 2023-26, with each input's 10th and 90th percentiles (paper, Table B1).",
       "paper_success_variance.csv": "How much runners, pitchers and catchers differ in the success model (the random-intercept standard deviations), with likelihood-ratio intervals (paper, Figure 9B, Table B3).",
       "paper_success_player_effects.csv": "Every player's shrunken effect in the success model: his skill once the jump and the pitch are accounted for.",
       "paper_ground.csv": "The ground a runner needs by release to clear each break-even rate, by base, outs and catcher, and the share of attempts that reach it (paper, Figure 6).",
       "paper_decision_fixed_effects.csv": "The decision model's fixed effects for each base (paper, Figure 5, Table B2). Rows with model = evaluation belong to the retired decision-plus-ground-gained model.",
       "paper_decision_variance.csv": "How much runners, pitchers and catchers differ in the decision model, with likelihood-ratio intervals (paper, Figure 9A, Table B3).",
       "paper_decision_player_effects.csv": "Every player's shrunken effect in the decision model (paper, Table 5).",
       "paper_decision_forward_test.csv": "The decision model's forecast test for each base, against simpler before-the-pitch models (its calibration is quoted in paper §4.3).",
       "paper_decision_calibration.csv": "Predicted against observed success in 2026 for the decision model, in bins, by base.",
       "paper_decision_value.csv": "Runs per attempt in 2026 by how far the decision model's prediction cleared the break-even bar, with go and hold totals (paper, Figure 10).",
       "paper_green_light.csv": "The 2027 green-light list: each recent runner's predicted success by outs, against an average and a tough battery (paper, Figure 11, Table 4).",
       "paper_mixed_model_check.csv": "Proof of the mixed-model code: the estimates recovered from 20 simulated data sets, and a cross-check against statsmodels (paper, Table C1).",
       "paper_speed_second_base.csv": "Sprint speed and steals of second, season by season: slope, p-value, swing, AUROC and the runner-level correlation (paper, Figure 7).",
       "paper_speed_bins.csv": "Steals of second by sprint-speed bin: stolen bases and caught stealing by season, success, runner-seasons and attempts per runner-season (paper, Table 3).",
       "paper_runner_speed.csv": "Runner-season speed against success: the correlation with and without Josh Naylor, binomial noise, reliability, the true spread and the corrected correlation (paper, Figure 8).",
       "paper_influence.csv": "Each input's weight in log-odds per standard deviation (indicators 0 to 1), in the decision and success models, by base (paper, Figure 5).",
       "paper_anatomy.csv": "The median steal of second: lead, ground gained, sprint speed, delivery time, pitch flight time and pop time (paper, Figure 1).",
       "paper_pop_time_choice.csv": "Steals of third: pop time to third against pop time to second in the decision model, on the same attempts (paper, Table C3)."}


# one README per results/ and figures/ folder: what the folder is and, where it has one, its headline number
SHELF_NOTE = {
    "1-Paper-GLMM": ("The paper (StealIQ_Paper.pdf, StealIQ_Figure_Discussion.pdf)",
                     "Per-base logistic mixed models (GLMMs) with runner, pitcher and catcher random intercepts. The success model "
                     "(inputs through the release of the pitch) is the best predictor of a steal; the decision model (pre-pitch "
                     "inputs only) makes the go / hold call against the break-even rate. Written by `stealiq.py decide success "
                     "popchoice paperfigs` (and `glmmcheck`), code in paper.py."),
    "2-v16-Logistic": ("v16 pooled logistic regression, the previous best",
                       "One logistic regression for both bases on sprint speed, lead at first move, ground gained, pop time, pitch "
                       "class and base; the tuned version adds splines and pairwise interactions chosen by Optuna in nested "
                       "cross-validation. Superseded by the success GLMM (paper, Table 2). Written by `stealiq.py v16 v16checks` "
                       "(research.py)."),
    "3-Engines-v12-v13": ("v12 and v13 gradient-boosting engines, kept for the record",
                          "v12 (success) and v13 (attempt decision): AUROC by feature block, validation splits, calibration. "
                          "Written by `stealiq.py v12 v13` (research.py)."),
    "4-Studies": ("Studies behind the archived technical report",
                  "Powers et al. replication and speed suppression, delivery time from video, pre-pitch inputs, game context, "
                  "learner choice, pitch type, jump speed, expected ground. Written by `stealiq.py powers prepitch needle context algo jump prior expground counts pitchloc disengage statcastcs` "
                  "(research.py)."),
    "5-Public-Baselines": ("Published models and league context",
                           "Published stolen-base models against this project, the input ladder, sprint speed season by season. "
                           "Written by `stealiq.py baselines speed` (research.py)."),
    "5-Live-Webapp": ("The live site: calculator, leaderboard and season metrics",
                      "What the public site shows: the steal-odds calculator, the season metrics (Steal+, Burst) and the "
                      "payload written into docs/index.html. Written by `python3 5-Live-Webapp/webapp.py`."),
}

FOLDERS = [   # the map that opens 0-Catalog.pdf
    ("1-Data-Ingestion", "Scrapes Baseball Savant and the MLB StatsAPI into committed raw tables and one meta table per season; "
     "times the pitcher's delivery from broadcast video (vision/).", "ingest.py, vision/delivery.py, data/meta/"),
    ("2-Data-Analysis", "The models and the paper: core.py (shared paths, loaders and models), paper.py (the paper's mixed "
     "models), research.py (the archived report's studies), stealiq.py (command line), and the build_*.py scripts that write "
     "the paper, this catalog and the analysis notebook.", "stealiq.py, StealIQ_Paper.ledger.md"),
    ("3-Presentations", "The SABR seminar prototype; the deck itself embeds broadcast video and stays on this machine.", "Saber_Prototype.pdf"),
    ("4-Archive", "Superseded code, reports, video-timing logs and outputs; on this machine only (gitignored).", "README.md"),
    ("5-Live-Webapp", "Builds the live site's calculator and leaderboard and writes them into docs/index.html.", "webapp.py, README.md"),
    ("docs", "The live site, served by GitHub Pages from this folder.", "index.html"),
]


def headline(shelf):
    """The folder's headline number, read from its own result files (empty when the folder has none)."""
    try:
        if shelf == "1-Paper-GLMM":
            F = pd.read_csv(res_path("paper_forward_test_all_models.csv")).set_index("model")
            s = F.loc[[m for m in F.index if m.startswith("Success GLMM")][0]]
            return (f"Success GLMM: AUROC {s.auroc:.3f} (95% CI {s.auroc_lo:.3f}-{s.auroc_hi:.3f}) on {int(s.n):,} attempts of 2026, "
                    f"fit on 2023-25; decision GLMM {F.loc['Decision GLMM: before the pitch only', 'auroc']:.3f}; v16 tuned "
                    f"{F.loc['v16 logistic (pooled, tuned on 2023-25)', 'auroc']:.3f} on the same attempts (paper_forward_test_all_models.csv).")
        if shelf == "2-v16-Logistic":
            M, W = pd.read_csv(res_path("v16_models.csv")).set_index("model"), pd.read_csv(res_path("v16_forward_test.csv")).set_index("model")
            return (f"v16: AUROC {M.loc['v16: Optuna-tuned (nested)', 'auroc']:.3f} cross-validated on 2023-26 (v16_models.csv); "
                    f"{W.loc['v16: + pitch type + base (default LR)', 'auroc']:.3f} default and "
                    f"{W.loc['v16 tuned on 2023-25 only', 'auroc']:.3f} tuned, fit on 2023-25 and scored on 2026 (v16_forward_test.csv).")
        if shelf == "5-Live-Webapp":
            C = pd.read_csv(res_path("calculator.csv")).set_index("term")
            return (f"Calculator: the success GLMM's fixed part, AUROC {C.loc['AUROC (fixed part)', 'beta']:.3f} on the 2026 forward test "
                    "(calculator.csv).")
    except (FileNotFoundError, KeyError, IndexError) as e:
        return f"(headline unavailable: {e!r})"
    return ""


def outputs(kind):
    """Every generated table (kind="results") or figure (kind="figures") on disk: the analysis shelves and the live site."""
    roots = [IQ.RESULTS if kind == "results" else IQ.FIGURES, IQ.WEBAPP / kind]
    return sorted(p for r in roots if r.exists() for p in r.rglob("*")
                  if p.is_file() and not p.name.startswith(".") and p.name != "README.md")


# The archived technical report predates the 18 October 2026 renames, so it cites these figures by their old names.
ARCHIVE_NAMES = {"Fig_add_delivery_beta.png": "Fig_study_delivery_time.png", "Fig_add_jump_decomp.png": "Fig_study_jump_decomposition.png",
                 "Fig_add_jump_runners.png": "Fig_study_jump_runners.png", "Fig_add_jump_tests.png": "Fig_study_jump_tests.png",
                 "Fig_add_needle.png": "Fig_study_pre_pitch_inputs.png", "Fig_add_prior_delivery.png": "Fig_study_prior_delivery.png",
                 "Fig_add_speed_suppression.png": "Fig_study_speed_suppression.png", "Fig_cmp_baselines.png": "Fig_public_baselines.png",
                 "Fig_cmp_ladder.png": "Fig_public_ladder.png", "Fig_cmp_league_rates.png": "Fig_public_league_rates.png",
                 "Fig_cmp_mediation.png": "Fig_public_mediation.png", "Fig_cmp_runner_level.png": "Fig_public_runner_level.png",
                 "Fig_cmp_scenarios.png": "Fig_public_scenarios.png", "Fig_cmp_separation.png": "Fig_public_separation.png",
                 "Fig_cmp_speed_by_season.png": "Fig_public_speed_by_season.png", "Fig_cmp_speed_vs_ground.png": "Fig_public_speed_vs_ground.png",
                 "Fig_cmp_timeline.png": "Fig_public_timeline.png", "Fig_v13_Attempt.png": "Fig_v13_attempt_decision.png",
                 "Fig_v15_Reliability.png": "Fig_v15_reliability.png"}


def figure_numbers():
    """Where each figure is shown: its number in the paper (read from build_paper.py), the notebook, the archived technical
    report (on this machine only) or the root README; "—" when nothing shows it."""
    rep = (REPO / "2-Data-Analysis/build_paper.py").read_text()
    used = {n: f"paper, Figure {k}" for n, k in re.findall(r'figure\("(Fig_[^"]+\.png)", (\d+)', rep)}
    def read(label, f):
        t = (REPO / f).read_text()
        for old, new in ARCHIVE_NAMES.items() if label.endswith("(archived)") else ():
            t = t.replace(old, new)
        return t
    shown = [(label, read(label, f)) for label, f in (("notebook", "2-Data-Analysis/build_notebook.py"),
             ("technical report (archived)", "4-Archive/code/report_technical_2026-10-06.py"), ("README", "README.md")) if (REPO / f).exists()]
    return {p.name: "; ".join(([used[p.name]] if p.name in used else []) + [label for label, t in shown if p.name in t]) or "—"
            for p in outputs("figures")}


def code_sources():
    """The code scanned for 'Used by', plus the notebook generator's output."""
    src = {k: (REPO / k).read_text() for k in CODE if (REPO / k).exists()}
    nb = REPO / "2-Data-Analysis" / "analysis.ipynb"
    return src, (nb.read_text() if nb.exists() else "")


def users(name, src, nbt):
    stem = name.split(".")[0]
    key = stem[:-2] if stem[-4:].isdigit() else stem          # meta_2023 -> 'meta_20': read through a glob
    u = [CODE[k] for k, s in src.items() if key in s]
    return ", ".join(sorted(set(u + (["analysis.ipynb"] if key in nbt else [])))) or "—"


def shape(p):
    try:
        if p.suffix == ".csv" or p.name.endswith(".csv.gz"):
            return f"{len(pd.read_csv(p, usecols=[0])):,} × {len(pd.read_csv(p, nrows=0).columns)}"
    except Exception:
        pass
    return "—"


DATA = [("1-Data-Ingestion/data/raw", "committed source tables"), ("1-Data-Ingestion/data/meta", "the per-season tables"),
        ("1-Data-Ingestion/data/delivery", "video delivery times")]


def shelf_readmes(fig_numbers):
    """README.md in every results/ and figures/ folder: what it is, its headline, and each file with its description."""
    for kind, root in (("results", IQ.RESULTS), ("figures", IQ.FIGURES)):
        for d in sorted(p for p in root.iterdir() if p.is_dir()) + [IQ.WEBAPP / kind]:
            if not d.exists():
                continue
            key = "5-Live-Webapp" if d.parent == IQ.WEBAPP else d.name
            title, what = SHELF_NOTE.get(key, (key, ""))
            L = [f"# {d.relative_to(REPO).as_posix()}: {title}", "", what, ""]
            h = headline(key)
            L += [f"**Headline.** {h}", ""] if h else []
            files = sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith(".") and p.name != "README.md")
            if kind == "results":
                L += ["| File | What it is |", "|---|---|"] + [f"| `{p.name}` | {RES.get(p.name, '')} |" for p in files]
            else:
                L += ["| Figure | Used in |", "|---|---|"] + [f"| `{p.name}` | {fig_numbers.get(p.name, '')} |" for p in files]
            (d / "README.md").write_text("\n".join(L) + "\n")
    print("wrote README.md in every results/ and figures/ folder")


def catalog():
    """CATALOG.md at the repository root (the same content as 0-Catalog.pdf, readable on GitHub)."""
    src, nbt = code_sources()
    L = ["# Catalog", "", "Every folder, data file, result and figure in the repository: what it is and which code uses it (found by "
         "scanning the code). Generated by `python3 2-Data-Analysis/build_catalog.py`; the same content as 0-Catalog.pdf.", "",
         "## The repository", "", "| Folder | What it holds | Start with |", "|---|---|---|"]
    L += [f"| `{a}/` | {b} | {c} |" for a, b, c in FOLDERS] + [""]
    TH = ["| File | Key | Rows × cols | Used by | What it is |", "|---|---|---|---|---|"]
    for folder, title in DATA:
        L += [f"## {folder}: {title}", ""] + TH
        for p in sorted((REPO / folder).glob("*")):
            if not p.name.startswith("."):
                k, d = DESC.get(p.name, ("", ""))
                L.append(f"| `{p.name}` | {k} | {shape(p)} | {users(p.name, src, nbt)} | {d} |")
        L.append("")
    L += ["## Results: written by stealiq.py (2-Data-Analysis/results/<shelf>) and webapp.py (5-Live-Webapp/results)", "",
          "| File | Rows × cols | What it is |", "|---|---|---|"]
    L += [f"| `{p.relative_to(REPO).as_posix()}` | {shape(p)} | {RES.get(p.name, '')} |" for p in outputs("results")]
    fn = figure_numbers()
    L += ["", "## Figures", "", "| Figure | Used in |", "|---|---|"]
    L += [f"| `{p.relative_to(REPO).as_posix()}` | {fn.get(p.name, '')} |" for p in outputs("figures")]
    (REPO / "CATALOG.md").write_text("\n".join(L) + "\n")
    print(f"wrote {REPO / 'CATALOG.md'} ({len(L)} lines)")
    shelf_readmes(fn)


def catalog_pdf():
    """0-Catalog.pdf at the repository root: the folder map, then every data file, result and figure, typeset like the paper."""
    import build_paper as BP
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import CondPageBreak, SimpleDocTemplate, Spacer
    # the long tables break across pages, so their headings are not kept with them; CondPageBreak keeps each heading
    # off the foot of a page instead
    H1 = ParagraphStyle("H1c", parent=BP.H1, keepWithNext=0)
    src, nbt = code_sources()
    st = [Spacer(1, 12), BP.para("Steal IQ: Catalog", BP.TITLE),
          BP.para("Every folder, data file, result and figure in the repository: what it is and which code uses it", BP.SUB),
          BP.para("1. The repository", BP.H1),
          BP.para("The folders are a research funnel: each stage reads only what the stage before it wrote. Results and figures "
                  "are rebuilt by the code and are not committed; this catalog lists them as they stand on disk, and is rebuilt "
                  "with them (python3 2-Data-Analysis/build_catalog.py)."),
          BP.table([["Folder", "What it holds", "Start with"]] + [[f"<b>{a}</b>", b, c] for a, b, c in FOLDERS], [1.25, 3.75, 1.5])]
    rows, groups = [["File", "Key", "Rows × cols", "Used by", "What it is"]], []
    for folder, title in DATA:
        groups.append(len(rows)); rows.append([f"{folder}: {title}", "", "", "", ""])
        for p in sorted((REPO / folder).glob("*")):
            if not p.name.startswith("."):
                k, d = DESC.get(p.name, ("", ""))
                rows.append([p.name, k, shape(p), users(p.name, src, nbt), d])
    st += [CondPageBreak(1.5 * inch), BP.para("2. Data", H1), *BP.table(rows, [1.6, 0.8, 0.8, 1.05, 2.25], groups=groups, keep=False)]
    rows, groups, last = [["File", "Rows × cols", "What it is"]], [], None
    for p in outputs("results"):
        shelf = p.parent.relative_to(REPO).as_posix()
        if shelf != last:
            groups.append(len(rows)); rows.append([shelf, "", ""]); last = shelf
        rows.append([p.name, shape(p), RES.get(p.name, "")])
    st += [CondPageBreak(1.5 * inch), BP.para("3. Results", H1), *BP.table(rows, [2.2, 0.75, 3.55], groups=groups, keep=False)]
    fn, rows, groups, last = figure_numbers(), [["Figure", "Used in"]], [], None
    for p in outputs("figures"):
        shelf = p.parent.relative_to(REPO).as_posix()
        if shelf != last:
            groups.append(len(rows)); rows.append([shelf, ""]); last = shelf
        rows.append([p.name, fn.get(p.name, "")])
    st += [CondPageBreak(1.5 * inch), BP.para("4. Figures", H1), *BP.table(rows, [3.6, 2.9], groups=groups, keep=False)]

    def footer(c, doc):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(BP.MUTED)
        c.drawString(1.0 * inch, 0.55 * inch, "Steal IQ: Catalog"); c.drawRightString(7.5 * inch, 0.55 * inch, str(doc.page))
        c.restoreState()
    out = REPO / "0-Catalog.pdf"
    SimpleDocTemplate(str(out), pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.85 * inch, bottomMargin=0.85 * inch,
                      title="Steal IQ: Catalog", author="Steal IQ").build(st, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {out}")


def main():
    catalog()
    catalog_pdf()


if __name__ == "__main__":
    main()
