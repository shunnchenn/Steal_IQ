#!/usr/bin/env python3
"""
build_paper.py — renders the paper (StealIQ_Paper.pdf) and its figure-by-figure discussion (StealIQ_Figure_Discussion.pdf)
from the files paper.py and ingest.py wrote, then refreshes the catalog (build_catalog.py). Every number in the two PDFs
is read from results/ or recomputed here from the same rows. The earlier technical report (27 pages, model ladder and
public-model comparisons) is archived at 4-Archive/reports/StealIQ_Technical_Report_2026-10-06.pdf.

Usage:  python3 build_paper.py       the two PDFs, then CATALOG.md, 0-Catalog.pdf and the folder READMEs
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stealiq as IQ
from stealiq import res_path, fig_path

REPO = IQ.ROOT.parent
PAPER, DISCUSSION = IQ.ROOT / "StealIQ_Paper.pdf", IQ.ROOT / "StealIQ_Figure_Discussion.pdf"
INK, MUTED, RULE = colors.HexColor("#111111"), colors.HexColor("#55544f"), colors.HexColor("#111111")

# ── type: serif body, sans headings, captions and tables (journal style) ──────────────────────────────────────────
TITLE = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=INK, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("Su", fontName="Helvetica", fontSize=11, leading=14, textColor=MUTED, alignment=TA_CENTER, spaceAfter=14)
H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=1)
H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=INK, spaceBefore=8, spaceAfter=3, keepWithNext=1)
P = ParagraphStyle("P", fontName="Times-Roman", fontSize=10.3, leading=13.8, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
ABS = ParagraphStyle("A", parent=P, fontSize=9.8, leading=13, leftIndent=24, rightIndent=24)
CAP = ParagraphStyle("C", fontName="Helvetica", fontSize=8.2, leading=10.6, textColor=INK, spaceBefore=3, spaceAfter=12)
CELL = ParagraphStyle("Ce", fontName="Helvetica", fontSize=7.8, leading=9.6, textColor=INK)
CELLB = ParagraphStyle("Cb", parent=CELL, fontName="Helvetica-Bold")
NOTE = ParagraphStyle("N", fontName="Helvetica", fontSize=7.4, leading=9.4, textColor=MUTED, spaceAfter=10)
BUL = ParagraphStyle("B", parent=P, leftIndent=13, bulletIndent=3, spaceAfter=3)
EQ = ParagraphStyle("E", parent=P, alignment=TA_CENTER, fontName="Times-Italic", spaceBefore=2, spaceAfter=8)
REF = ParagraphStyle("R", parent=P, fontSize=9.2, leading=11.8, leftIndent=14, firstLineIndent=-14, alignment=0)
WIDTH = 6.5   # text width (in): letter with 1-inch margins


def para(t, s=P): return Paragraph(t, s)
def bullets(items, s=BUL): return [Paragraph(t, s, bulletText="•") for t in items]
def pct(x, d=0): return f"{100 * x:.{d}f}%"
def pts(x, d=1, sign=True): return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def figure(name, n, caption, width=WIDTH):
    """A figure at the text width with its numbered caption, kept on one page."""
    path = fig_path(name); w, h = ImageReader(str(path)).getSize()
    return KeepTogether([Image(str(path), width=width * inch, height=width * inch * h / w),
                         para(f"<b>Figure {n}.</b> {caption}", CAP)])


def table(rows, widths, caption=None, note=None, bold_last=False, groups=(), keep=True):
    """Booktabs-style table: rules above and below the header and at the bottom, no shading. `groups`: row indices of
    group labels, set bold across the full width with a thin rule above, never left alone at the foot of a page.
    keep=False returns the flowables unwrapped, so a table longer than a page breaks across pages instead of jumping to the next."""
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if i == 0 or i in groups or (bold_last and i == len(rows) - 1) else CELL)
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, RULE), ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
                          + [("SPAN", (0, g), (-1, g)) for g in groups] + [("LINEABOVE", (0, g), (-1, g), 0.4, RULE) for g in groups if g > 1]
                          + [("NOSPLIT", (0, g), (-1, min(g + 1, len(rows) - 1))) for g in groups]))
    out = ([para(f"<b>Table {caption[0]}.</b> {caption[1]}", CAP)] if caption else []) + [t]
    if note:
        out.append(para(note, NOTE))
    else:
        out.append(Spacer(1, 10))
    return KeepTogether(out) if keep else out


# ── everything the paper quotes, loaded once ─────────────────────────────────────────────────────────────────────
class Data:
    def __init__(self):
        r = lambda n: pd.read_csv(res_path(n))
        self.break_even, self.decision_fixed, self.decision_variance = r("paper_break_even.csv"), r("paper_decision_fixed_effects.csv"), r("paper_decision_variance.csv")
        self.decision_players, self.decision_forward, self.decision_value = r("paper_decision_player_effects.csv"), r("paper_decision_forward_test.csv"), r("paper_decision_value.csv")
        self.green_light, self.model_check, self.speed_second_base = r("paper_green_light.csv"), r("paper_mixed_model_check.csv"), r("paper_speed_second_base.csv")
        self.forward_all = r("paper_forward_test_all_models.csv").set_index("model")
        self.success_fixed, self.success_variance = r("paper_success_fixed_effects.csv"), r("paper_success_variance.csv")
        self.ground_table, self.success_cross_validation = r("paper_ground.csv"), r("paper_success_cross_validation.csv")
        self.influence, self.speed_bins = r("paper_influence.csv"), r("paper_speed_bins.csv")
        self.runner_speed, self.anatomy = r("paper_runner_speed.csv").iloc[0], r("paper_anatomy.csv").iloc[0]
        self.pop_time_choice = r("paper_pop_time_choice.csv").set_index("input")
        self.decision_cross_validation, self.recalibration = r("paper_decision_cross_validation.csv"), r("paper_recalibration.csv").set_index("model")      # v005
        self.success_by_count, self.pitch_location = r("study_success_by_count.csv"), r("study_pitch_location.csv").set_index("model")
        a2 = IQ.success_rows("2B"); self.full_count_ground = a2.groupby("fc").gain_raw.mean()            # ground on 3-2 vs other counts
        self.success_label = next(m for m in self.forward_all.index if m.startswith("Success GLMM"))
        self.v16_label, self.v16_default_label = "v16 logistic (pooled, tuned on 2023-25)", "v16 logistic (pooled, default)"
        self.decision_label = "Decision GLMM: before the pitch only"
        self.seasons = r("public_seasons.csv").set_index("season")
        lg = pd.read_csv(IQ.RAW / "league_sb_rates.csv").set_index("season")
        self.games_played = int(lg.loc[2023:2026, "games"].sum())
        self.jump_tests, self.selection_effect = r("study_jump_tests.csv"), r("v13_selection_effect.csv").set_index("sprint_speed_all")
        self.v16_models = r("v16_models.csv").set_index("model")
        self.run_expectancy = IQ.re24_counts()
        m = IQ.load_meta(); self.attempts = m[m.result.isin(["SB", "CS"])]
        self.decision_rows = {b: IQ.dec_rows(b) for b in ["2B", "3B"]}
        self.success_rows = {b: IQ.success_rows(b) for b in ["2B", "3B"]}
        self.evaluation_rows_2b = IQ.dec_rows("2B", evaluation=True)
        self.delivery_gold = pd.read_csv(IQ.DELIVERY / "delivery_gold.csv")
        ok = self.delivery_gold[self.delivery_gold.qa == "PASS"]
        self.delivery_error_s = (((ok.release_frame - ok.lift_frame) - (ok.gold_release - ok.gold_lift)) / ok.fps).abs().mean()
        self.delivery_by_season = {s: pd.read_csv(f) for s, f in ((int(f.stem[-4:]), f) for f in sorted(IQ.DELIVERY.glob("delivery_20[0-9][0-9].csv")))}
        o = pd.read_csv(IQ.RAW / "Raw_Opportunities.csv.gz", usecols=["is_lhp", "attempt"])
        self.attempt_rate_by_hand = o.groupby("is_lhp").attempt.mean() * 100
        pe = self.decision_players[(self.decision_players.base == "2B") & (self.decision_players.model == "decision") & (self.decision_players.group == "pitcher")].set_index("id").effect
        ct = pd.concat(d[d.qa == "PASS"] for d in self.delivery_by_season.values()).groupby("pitcher_id").delivery_s.agg(["mean", "size"])
        ct = ct[ct["size"] >= 10].join(pe, how="inner")
        self.pitcher_time_r = (np.corrcoef(ct.effect, ct["mean"])[0, 1], len(ct))
        self.success_by_state = {}                                  # observed success by state: every tracked attempt in it
        for b in ("2B", "3B"):
            a = IQ.state_rows(b)
            c = (a.on_2b.isna() & a.on_3b.isna()) if b == "2B" else (a.on_1b.isna() & a.on_3b.isna())
            for o_ in [0, 1, 2]:
                d = a[c & (a.outs_when_up == o_)]
                self.success_by_state[(b, o_)] = (d.y.mean(), len(d))
        e = self.evaluation_rows_2b
        self.success_by_fifth = {k: e.groupby(pd.qcut(e[c], 5), observed=True).y.mean() for k, c in [("speed", "speed_raw"), ("gain", "gain_raw")]}
        self.naylor = self._naylor()

    def _naylor(self):
        """The player the introduction opens with: official 2025 totals, sprint-speed rank, and his tracked steals of
        second against every runner-season with ten or more."""
        rs = pd.read_csv(IQ.RAW / "Raw_Season.csv"); s = rs[(rs.player_name == "Josh Naylor") & (rs.season == 2025)].iloc[0]
        sp = pd.read_csv(IQ.RAW / "sprint_speed.csv"); s25 = sp[sp.season == 2025].sprint_speed_all
        t = self.attempts[(self.attempts.runner_name == "Josh Naylor") & (self.attempts.season == 2025)]
        g = self.evaluation_rows_2b.groupby(["runner_id", "season"]).agg(name=("runner_name", "first"), n=("y", "size"), safe=("y", "sum"),
                                                          lead=("lead_raw", "mean"), gain=("gain_raw", "mean")).reset_index()
        q = g[g.n >= 10]
        n25, n26 = (q[(q.name == "Josh Naylor") & (q.season == y)].iloc[0] for y in (2025, 2026))
        G = self.green_light[self.green_light.base == "2B"]; me = G[G.name == "Josh Naylor"].iloc[0]
        return dict(sb=int(s.SB), cs=int(s.CS), speed=s.sprint_speed, slower_than=(s25 > s.sprint_speed).mean(), timed=len(s25),
                    tracked=len(t), tracked_safe=int(t.y.sum()), n25=n25, n26=n26, seasons=len(q),
                    more_ground_25=(q.gain > n25.gain).mean(), most_ground_26=bool((q.gain <= n26.gain).all()),
                    gl=me, effect_rank=int((G.runner_effect > me.runner_effect).sum()) + 1, gl_n=len(G))

    # decision model
    def decision_term(self, base, term, model="decision"):
        return self.decision_fixed[(self.decision_fixed.base == base) & (self.decision_fixed.model == model) & (self.decision_fixed.term == term)].iloc[0]

    def decision_sigma(self, base, group, model="decision"):
        return self.decision_variance[(self.decision_variance.base == base) & (self.decision_variance.model == model) & (self.decision_variance.group == group)].iloc[0]

    def forward_row(self, base, model):
        return self.decision_forward[(self.decision_forward.base == base) & (self.decision_forward.model == model)].iloc[0]

    def value_row(self, base, label):
        return self.decision_value[(self.decision_value.base == base) & (self.decision_value.margin_pts == label)].iloc[0]

    def break_even_rate(self, base, outs):
        return self.break_even[(self.break_even.base == base) & (self.break_even.outs == outs)].iloc[0].breakeven

    def decision_swing(self, base, term):
        """Decision model: P at the 90th minus P at the 10th percentile of a continuous input (others at their averages),
        or 0 -> 1 for an indicator; with the coefficient's 95% CI."""
        r, b0 = self.decision_term(base, term), self.decision_term(base, "intercept").beta
        if term not in ("speed", "lead", "pop", "balls", "strikes"):
            return tuple(100 * (IQ.expit(b0 + r.beta + z * r.se) - IQ.expit(b0)) for z in (0, -1.96, 1.96))
        m = self.decision_rows[base][term + "_raw"].mean()
        return tuple(100 * (IQ.expit(b0 + (r.beta + z * r.se) * (r.p90 - m)) - IQ.expit(b0 + (r.beta + z * r.se) * (r.p10 - m)))
                     for z in (0, -1.96, 1.96))

    # success model
    def success_term(self, base, term):
        return self.success_fixed[(self.success_fixed.base == base) & (self.success_fixed.term == term)].iloc[0]

    def success_sigma(self, base, group):
        return self.success_variance[(self.success_variance.base == base) & (self.success_variance.group == group)].iloc[0]

    def success_swing(self, base, term):
        """Success model, same convention; ground gained includes its curvature (point estimate only for the CI ends)."""
        r, b0 = self.success_term(base, term), self.success_term(base, "intercept").beta
        if term in ("out1", "out2", "lhp", "rhb", "brk", "off", "inzone", "pout", "fc"):
            return tuple(100 * (IQ.expit(b0 + r.beta + z * r.se) - IQ.expit(b0)) for z in (0, -1.96, 1.96))
        a = self.success_rows[base]; m = (a[term + "_raw"] - a[term]).iloc[0]          # the centring constant of dec_rows
        lo_, hi_ = r.p10 - m, r.p90 - m
        if term == "gain":
            b2 = self.success_term(base, "gain2").beta if (self.success_fixed.term == "gain2").any() else 0.0
            eta = lambda bb, g: bb * g + b2 * g * g / 10
            return tuple(100 * (IQ.expit(b0 + eta(r.beta + z * r.se, hi_)) - IQ.expit(b0 + eta(r.beta + z * r.se, lo_))) for z in (0, -1.96, 1.96))
        return tuple(100 * (IQ.expit(b0 + (r.beta + z * r.se) * hi_) - IQ.expit(b0 + (r.beta + z * r.se) * lo_)) for z in (0, -1.96, 1.96))

    def ground(self, base, outs, catcher="average catcher"):
        return self.ground_table[(self.ground_table.base == base) & (self.ground_table.outs == outs) & (self.ground_table.catcher.str.startswith(catcher))].iloc[0]

    def weight(self, model, base, term):
        """An input's weight in Figure 5: log-odds per SD (indicators 0 to 1)."""
        return self.influence[(self.influence.model == model) & (self.influence.base == base) & (self.influence.term == term)].iloc[0]


# ── the findings, one per figure, with the discussion bullets (used by the paper and the companion PDF) ────────────
def findings(D):
    assert all(get("3B", g).lo == 0 for get in (D.decision_sigma, D.success_sigma) for g in ("runner", "pitcher", "catcher")), \
        "a steal-of-third SD interval now excludes zero: rewrite the variance finding and section 4.7"
    speed_by_season = D.speed_second_base
    bar_2b, bar_3b = ({o: D.break_even_rate(b, o) for o in range(3)} for b in ("2B", "3B"))        # break-even by outs
    safe_2b, safe_3b = ({o: D.success_by_state[(b, o)][0] for o in range(3)} for b in ("2B", "3B"))  # observed success
    by_speed_fifth, by_ground_fifth = D.success_by_fifth["speed"], D.success_by_fifth["gain"]
    ratio = D.selection_effect.loc["fastest", "attempt_pct"] / D.selection_effect.loc["slowest", "attempt_pct"]
    n_significant = int((speed_by_season.p < 0.05).sum())
    sd_runner_2b, sd_pitcher_2b, sd_catcher_2b = (D.decision_sigma("2B", g) for g in ("runner", "pitcher", "catcher"))
    success_sd_pitcher_2b = D.success_sigma("2B", "pitcher")
    sd_pitcher_3b, sd_catcher_3b, sd_runner_3b = (D.decision_sigma("3B", g) for g in ("pitcher", "catcher", "runner"))
    forward = D.forward_all
    success, v16 = forward.loc[D.success_label], forward.loc[D.v16_label]
    decision, speed_only = forward.loc[D.decision_label], forward.loc["Sprint speed only"]
    best_published = forward[forward.family == "published"].auroc.max()
    ground_2b_1out, ground_2b_1out_quick, ground_3b_2out = D.ground("2B", 1), D.ground("2B", 1, "quick"), D.ground("3B", 2)
    hold, go, top = D.value_row("2B", "hold (P < break-even)"), D.value_row("2B", "go (P >= break-even)"), D.value_row("2B", "> 10")
    green_2b = D.green_light[D.green_light.base == "2B"]; bar_1out = green_2b.be_1out.iloc[0]
    clear, tough = int((green_2b.p_1out >= bar_1out).sum()), int((green_2b.p_tough_1out >= bar_1out).sum())
    pop, lead, speed = D.decision_swing("2B", "pop"), D.decision_swing("2B", "lead"), D.decision_swing("2B", "speed")
    weight_ground, weight_height = D.weight("success", "2B", "gain"), D.weight("success", "2B", "hgt")
    weight_speed_decision, weight_speed_success = D.weight("decision", "2B", "speed"), D.weight("success", "2B", "speed")
    speed_bins = D.speed_bins; fast, slow = speed_bins.iloc[-1], speed_bins.iloc[:3]
    runner_speed = D.runner_speed; naylor = D.naylor
    return [
        dict(n=2, fig="Fig_paper_break_even.png", title="The bar each steal must clear",
             bluf=f"A steal of second pays above {pct(min(bar_2b.values()))}–{pct(max(bar_2b.values()))} success; a steal of third needs "
                  f"{pct(bar_3b[1])} with one out but {pct(bar_3b[2])} with two.",
             x=f"Steals of second clear the bar at every out count; steals of third with two outs barely break even ({pct(safe_3b[2], 1)} "
               f"against {pct(bar_3b[2], 1)}).",
             y=f"Break-even from 2023–26 run expectancy ({D.run_expectancy.n.sum():,} plate appearances); observed success {pct(safe_2b[0])}, "
               f"{pct(safe_2b[1])} and {pct(safe_2b[2])} on steals of second with first base only occupied.",
             z="Break-even computed for each base-out state from the RE24 table (equation 1); success measured in the same states.",
             use="Treat a two-out steal of third as a near coin toss in run value; reserve it for runners and batteries well above the bar."),
        dict(n=3, fig="Fig_paper_drivers.png", title="The jump decides; speed decides who runs",
             bluf=f"Ground gained during the delivery moves success {100 * (by_ground_fifth.iloc[-1] - by_ground_fifth.iloc[0]):.0f} points across its range; "
                  f"sprint speed moves it {100 * (by_speed_fifth.iloc[-1] - by_speed_fifth.iloc[0]):.0f}.",
             x="The ground a runner covers between the pitcher's first move and release is the main determinant of a steal of second.",
             y=f"Success {pct(by_ground_fifth.iloc[0])} in the bottom fifth of ground gained, {pct(by_ground_fifth.iloc[-1])} in the top; {pct(by_speed_fifth.iloc[0])} to "
               f"{pct(by_speed_fifth.iloc[-1])} across fifths of speed; the fastest fifth attempts {ratio:.0f}× as often as the slowest.",
             z="Success rates by fifths of each input on the same scale (95% Wilson intervals); attempt rates per opportunity.",
             use="Evaluate and coach the jump (secondary lead), not the sprint; speed tells you who will run, not who will be safe."),
        dict(n=4, fig="Fig_paper_prediction.png", title="How well a steal can be predicted",
             bluf=f"Given the ground gained and the pitch, the success model ranks 2026 steals at AUROC {success.auroc:.3f}, ahead of the "
                  f"v16 logistic ({v16.auroc:.3f}) and published specifications (at most {best_published:.3f}); before the pitch, the decision "
                  f"model reaches {decision.auroc:.3f}.",
             x=f"What separates a stolen base from a caught stealing is measured mainly during the delivery: the ground gained and the "
               f"pitch add {success.auroc - decision.auroc:.2f} of AUROC to the pre-pitch inputs.",
             y=f"{int(success.n):,} attempts of 2026: AUROC {success.auroc:.3f} (95% CI {success.auroc_lo:.3f}–{success.auroc_hi:.3f}); gain over v16 "
               f"{success.d_auroc_vs_v16_tuned:+.3f} (paired 95% CI {success.d_lo:+.3f} to {success.d_hi:+.3f}); sprint speed alone {speed_only.auroc:.3f}.",
             z="Every model fit on 2023–25 and applied once to the same 2026 attempts, the success model with each attempt's measured "
               "ground gained and pitch (type, speed and location); specification chosen by cross-validation on 2023–25; runner-clustered intervals.",
             use="Judge attempts and players after the fact with the success model; make the call with the pre-pitch model. The gap "
                 "between them is the value of the jump."),
        dict(n=5, fig="Fig_paper_influence.png", title="What moves the odds",
             bluf=f"Once the jump is known, one SD of ground gained multiplies the odds of success by {np.exp(weight_ground.per_sd):.1f}, a "
                  f"pitch one SD higher by {np.exp(weight_height.per_sd):.2f}; before the pitch, a full count weighs most.",
             x="Before the pitch a full count, the battery and the lead matter more than speed; during the delivery the jump "
               "dwarfs everything, and the pitch itself matters more than its type.",
             y=f"Steals of second, log-odds per SD: ground gained {weight_ground.per_sd:+.2f}; sprint speed {weight_speed_decision.per_sd:+.2f} before the pitch and "
               f"{weight_speed_success.per_sd:+.2f} given the ground; pop time worth {pop[0]:.1f} points from a quick to a slow catcher, lead "
               f"{lead[0]:.1f}, speed {speed[0]:.1f}.",
             z="Coefficients of the decision and success models times each input's standard deviation, with 95% confidence intervals.",
             use="Run on slow-popping catchers and not on a full count; ask for the extra foot of lead; then coach the jump, which "
                 "is worth more than everything else combined once the pitcher moves."),
        dict(n=6, fig="Fig_paper_ground.png", title="What it takes to be safe",
             bluf=f"A steal of second with one out needs about {ground_2b_1out.ground_needed_ft:.1f} ft of ground by release against an average "
                  f"catcher and {ground_2b_1out_quick.ground_needed_ft:.1f} ft against a quick one; a steal of third with two outs needs "
                  f"{ground_3b_2out.ground_needed_ft:.1f} ft.",
             x="The break-even rate translates into a ground target that runners and coaches can train and scout for.",
             y=f"{ground_2b_1out.share_reaching:.0%} of 2023–26 steals of second reached the one-out target against an average catcher; "
               f"{ground_2b_1out_quick.share_reaching:.0%} reached the target against a quick catcher.",
             z="Success model at the league average for runner, pitcher, count and pitch mix, one out, right-handed pitcher; the ground "
               "at which the predicted probability equals the break-even rate.",
             use="Send a runner when the ground expected against this pitcher and catcher clears the target; train the jump toward it."),
        dict(n=7, fig="Fig_paper_speed.png", title="Speed is significant, and small, every season",
             bluf=f"Speed is a significant predictor in {n_significant} of {len(speed_by_season)} seasons, yet it moves success only "
                  f"{speed_by_season.swing_pts.min():.1f}–{speed_by_season.swing_pts.max():.1f} points from slow to fast runners.",
             x="Both statements hold: the effect is real and small. The many attempts of fast runners make a small slope precise.",
             y=f"Speed-only logistic slope {speed_by_season.beta.min():.2f}–{speed_by_season.beta.max():.2f} per ft/s; AUROC {speed_by_season.auroc.min():.2f}–{speed_by_season.auroc.max():.2f}; "
               f"counts by speed and season in Table 3.",
             z="Season-by-season logistic regressions on steals of second with runner-clustered standard errors; 0.5 ft/s bins.",
             use="Answer to 'speed is significant': yes, and it is worth about five points of success; size a decision by points, not p-values."),
        dict(n=8, fig="Fig_paper_runners.png", title="Fast runners run more, not better",
             bluf=f"Runner-seasons at 30 ft/s and up average {fast.attempts_per_runner_season:.1f} attempts of second against "
                  f"{slow.attempts_per_runner_season.min():.1f}–{slow.attempts_per_runner_season.max():.1f} below 26.5 ft/s; among "
                  "regular base stealers, a runner's success rate barely depends on his speed.",
             x="Speed decides how often a runner is sent, not how often he is safe; the slowest regular base stealer is among the best.",
             y=f"r = {runner_speed.r:+.2f} between sprint speed and success across {int(runner_speed.runner_seasons)} runner-seasons with 10+ attempts; "
               f"allowing for sampling noise, speed accounts for about {100 * runner_speed.r_true ** 2:.0f}% of the true differences "
               f"(about {100 * runner_speed.true_sd:.0f} points SD); Naylor: {int(naylor['n25'].safe)} of {int(naylor['n25'].n)} and "
               f"{int(naylor['n26'].safe)} of {int(naylor['n26'].n)}.",
             z="Each runner-season's success rate against his season sprint speed; Spearman's correction for the binomial noise in "
               "a season's success rate.",
             use="Do not hand out green lights by sprint speed; judge runners by their jump and their record, shrunk for sample size."),
        dict(n=9, fig="Fig_paper_variance.png", title="Who controls the running game",
             bluf=f"On steals of second a runner one SD above average adds {sd_runner_2b.pp_plus_1sd:.1f} points, a pitcher "
                  f"{sd_pitcher_2b.pp_plus_1sd:.1f} and a catcher {sd_catcher_2b.pp_plus_1sd:.1f}; on steals of third no group's differences can yet be "
                  "told apart from chance.",
             x="Pitchers influence steals of second mostly through the ground they allow and the pitch they throw.",
             y=f"Pitcher SD {sd_pitcher_2b.sigma:.2f} before the pitch, {success_sd_pitcher_2b.sigma:.2f} (95% CI {success_sd_pitcher_2b.lo:.2f} to {success_sd_pitcher_2b.hi:.2f}) once ground gained and "
               f"pitch type are known; steals of third: pitcher {pts(sd_pitcher_3b.pp_plus_1sd)}, catcher {pts(sd_catcher_3b.pp_plus_1sd)}, runner "
               f"{pts(sd_runner_3b.pp_plus_1sd)} pts per SD, every 95% interval reaching zero.",
             z="Random-intercept standard deviations from the decision and success models with 95% likelihood-ratio intervals, "
               "converted to points at the league average.",
             use="Grade pitchers on time to the plate, hold and pitch mix (the ground they give up); on steals of third, lean on "
                 "measured inputs such as pop time and the lead rather than on player reputations."),
        dict(n=10, fig="Fig_paper_decision_value.png", title="The calls, scored on 2026",
             bluf=f"The {hold.n:.0f} steals of second the pre-pitch model would have held lost {abs(hold.total_runs):.0f} runs; the ones "
                  f"it would have sent gained {go.total_runs:.0f}.",
             x="The model separates paying from losing attempts among those teams actually made, and the margin over the bar predicts the payoff.",
             y=f"Hold: success {pct(hold.success, 1)} against a bar of {pct(hold.mean_be, 1)}, {hold.runs_per_attempt:+.3f} runs per attempt. "
               f"Clearing the bar by 10+ points: {top.runs_per_attempt:+.3f} runs per attempt ({top.n:.0f} attempts).",
             z="Each 2026 attempt marked go when P(safe) ≥ the state's break-even (RE24 from 2023–25), credited with the runs it produced.",
             use="Hold attempts the model scores below the bar; the payoff of an attempt grows with its margin over the bar."),
        dict(n=11, fig="Fig_paper_green_light.png", title="Who to send in 2027",
             bluf=f"Against an average battery {clear} of {len(green_2b)} regular base stealers clear the one-out bar; against a battery one SD "
                  f"tougher, {tough} do.",
             x="Who to send depends as much on the battery as on the runner: half the green lights turn red against the toughest batteries.",
             y=f"Predicted success on a steal of second with one out, from the 2023–26 pre-pitch model; break-even {pct(bar_1out)}; runners "
               f"with 10+ attempts in 2025–26; tiers in Table 4.",
             z="Runner's latest sprint speed and typical lead plus his random intercept; battery at the league average or one SD tougher.",
             use="Give a standing green light to runners who clear the bar even against tough batteries; make the rest battery-dependent."),
    ]


# ── the paper ────────────────────────────────────────────────────────────────────────────────────────────────────
def paper(D):
    seasons, speed_by_season, figure_findings = D.seasons, D.speed_second_base, findings(D)
    forward = D.forward_all
    success, v16, v16_default = forward.loc[D.success_label], forward.loc[D.v16_label], forward.loc[D.v16_default_label]
    decision, speed_only = forward.loc[D.decision_label], forward.loc["Sprint speed only"]
    published, powers = forward[forward.family == "published"], forward.loc["Powers et al. specification (lead, speed, arm), refit"]
    n_decision_2b, n_decision_3b = len(D.decision_rows["2B"]), len(D.decision_rows["3B"])
    attempts_2b, attempts_3b = (D.attempts.base == "2B").sum(), (D.attempts.base == "3B").sum()
    bar_2b, bar_3b = ({o: D.break_even_rate(b, o) for o in range(3)} for b in ("2B", "3B"))
    safe_2b, safe_3b = ({o: D.success_by_state[(b, o)][0] for o in range(3)} for b in ("2B", "3B"))
    games, plate_appearances = int(D.run_expectancy.groupby("season").games.first().sum()), int(D.run_expectancy.n.sum())
    timed = sum((d.qa == "PASS").sum() for d in D.delivery_by_season.values())                  # clips that passed QA
    clips = sum(len(d) for d in D.delivery_by_season.values())
    decision_2b, no_effects_2b = D.forward_row("2B", "decision GLMM"), D.forward_row("2B", "decision inputs, no player effects")
    decision_3b, no_effects_3b = D.forward_row("3B", "decision GLMM"), D.forward_row("3B", "decision inputs, no player effects")
    hold, go, top = D.value_row("2B", "hold (P < break-even)"), D.value_row("2B", "go (P >= break-even)"), D.value_row("2B", "> 10")
    top3 = D.value_row("3B", "> 10")
    green_2b = D.green_light[D.green_light.base == "2B"]; bar_1out = green_2b.be_1out.iloc[0]
    clear, tough = int((green_2b.p_1out >= bar_1out).sum()), int((green_2b.p_tough_1out >= bar_1out).sum())
    sd_runner_2b, sd_pitcher_2b, sd_catcher_2b = (D.decision_sigma("2B", g) for g in ("runner", "pitcher", "catcher"))
    success_sd_runner_2b, success_sd_pitcher_2b = D.success_sigma("2B", "runner"), D.success_sigma("2B", "pitcher")
    sd_pitcher_3b, sd_catcher_3b, sd_runner_3b = (D.decision_sigma("3B", g) for g in ("pitcher", "catcher", "runner"))
    pop, lead, speed, balls, rhb, lhp = (D.decision_swing("2B", t) for t in ("pop", "lead", "speed", "balls", "rhb", "lhp"))
    by_speed_fifth, by_ground_fifth = D.success_by_fifth["speed"], D.success_by_fifth["gain"]
    lefty_rate, righty_rate = D.attempt_rate_by_hand[1], D.attempt_rate_by_hand[0]
    model_check = D.model_check.set_index("param")
    ground_needed = {(b, o, c): D.ground(b, o, c) for b in ("2B", "3B") for o in range(3) for c in ("average", "quick", "slow")}
    v16_nested_auroc = D.v16_models.loc["v16: Optuna-tuned (nested)", "auroc"]
    anatomy, runner_speed, naylor, speed_bins = D.anatomy, D.runner_speed, D.naylor, D.speed_bins
    weight = lambda model, term: D.weight(model, "2B", term)
    r_ground_speed = D.jump_tests.set_index("item").loc["attempt: ground gained vs sprint speed", "value"]
    weights_2b = D.influence[(D.influence.model == "decision") & (D.influence.base == "2B")]
    measured_weights = weights_2b[weights_2b.term.isin(["speed", "lead", "pop", "balls", "strikes"])]
    assert measured_weights.loc[measured_weights.per_sd.abs().idxmax(), "term"] == "pop", \
        "pop time is no longer the top measured pre-pitch weight: rewrite 4.4"
    assert weights_2b.loc[weights_2b.per_sd.abs().idxmax(), "term"] == "fc", "the full count is no longer the top pre-pitch weight: rewrite 4.4"
    by_count = D.success_by_count[D.success_by_count.season == "2023-26"].set_index("count")
    full_count_pts = D.decision_swing("2B", "fc")
    other_counts = by_count.drop("3-2").success

    st = [Spacer(1, 18), para("StealIQ: When to Steal", TITLE),
          para("Predicting stolen-base success and the decision to run, 2023–2026", SUB),
          para("<b>Abstract.</b> Josh Naylor was one of the slowest runners in the major leagues in 2025, and he stole "
               f"{naylor['sb']} bases in {naylor['sb'] + naylor['cs']} attempts. He did it with his jump: by the time the pitch left the "
               "pitcher's hand he had gained more ground than almost any base stealer. We study every Statcast-tracked attempt to "
               f"steal second ({attempts_2b:,}) and third ({attempts_3b:,}) in 2023–26 with two logistic mixed models per base, each giving every "
               "runner, pitcher and catcher a random intercept. The <i>success model</i> uses everything measured by the release of "
               "the pitch. Fit on 2023–25 and applied to each 2026 attempt with its measured ground gained and pitch (type, speed and location), it ranks "
               f"the outcomes at AUROC {success.auroc:.3f} (95% CI {success.auroc_lo:.3f}–{success.auroc_hi:.3f}), ahead of our earlier pooled logistic "
               f"model ({v16.auroc:.3f}), published specifications refit to the same data ({published.auroc.min():.2f}–{published.auroc.max():.2f}) "
               f"and sprint speed alone ({speed_only.auroc:.2f}). The <i>decision model</i> uses only what is known before the pitch. It "
               f"ranks less well ({decision.auroc:.3f}) but is calibrated, so its probability can be set against the break-even rate of "
               "each base-out state from 2023–26 run expectancy; the "
               f"{hold.n / decision_2b.n_test:.0%} of 2026 steals of second it would have held lost {abs(hold.total_runs):.0f} runs. A steal of "
               f"second with one out needs about {ground_needed[('2B', 1, 'average')].ground_needed_ft:.1f} feet of ground by release. Against "
               f"an average battery {clear} of {len(green_2b)} regular base stealers clear the one-out break-even rate; against a tough one, "
               f"{tough} do.", ABS),
          para("<b>Keywords:</b> stolen bases; outcome prediction; break-even analysis; run expectancy (RE24); generalized linear "
               "mixed models; Statcast.", ABS),
          Spacer(1, 6)]

    st += [para("1. Introduction", H1),
           para(f"In 2025 Josh Naylor stole {naylor['sb']} bases and was caught {'twice' if naylor['cs'] == 2 else str(naylor['cs']) + ' times'}. "
                "He was among the slowest runners in "
                f"the major leagues: his sprint speed, {naylor['speed']:.1f} feet per second, was slower than {naylor['slower_than']:.0%} of "
                f"the {naylor['timed']} players Statcast timed that season. He did not take an unusually long lead either. On his "
                f"tracked steals of second he stood {naylor['n25'].lead:.1f} feet off first base when the pitcher moved, a little short "
                f"of the typical {anatomy.lead_ft:.1f}. What set him apart happened in the next second: by the time the pitch left the "
                f"pitcher's hand he had gained another {naylor['n25'].gain:.1f} feet, more than in all but "
                f"{max(1, round(100 * naylor['more_ground_25'])):.0f}% of the {naylor['seasons']} runner-seasons with ten or more attempts. "
                "He won the race in the part of it that sprint speed does not measure."),
           para("The 2023 rule changes (larger bases, a limit of two disengagements per plate appearance and the pitch timer) "
                f"brought the stolen base back. Attempts rose from {seasons.loc[2022, 'attempts_per_game']:.2f} per game in 2022 to "
                f"{seasons.loc[2023, 'attempts_per_game']:.2f} in 2023 and the league success rate from {seasons.loc[2022, 'success_pct']:.1f}% "
                f"to {seasons.loc[2023, 'success_pct']:.1f}%; by 2026 it had eased to {seasons.loc[2026, 'success_pct']:.1f}% on "
                f"{seasons.loc[2026, 'attempts_per_game']:.2f} attempts per game (Table 1)."),
           para("The usual shorthand for who should run is sprint speed, and it is not wrong: Powers et al. (2026) find sprint "
                "speed a significant predictor of success in a multilevel model of the running game. Naylor shows why it is not "
                "the whole story. A front office needs two things the shorthand does not give it: how well the outcome of an "
                "attempt can be predicted, and which attempts are worth making. An attempt is worth making when its chance of "
                "success clears the break-even rate of its base-out state (Tango et al., 2007), a bar that runs from "
                f"{pct(min(min(bar_2b.values()), min(bar_3b.values())))} to {pct(max(bar_3b.values()))} depending on the base and the outs."),
           para("We answer both questions for steals of second and third separately: a foot of lead off second is not a foot off "
                "first, and the throw and the bar differ. Each base gets two models. A success model uses everything measured by "
                "the release of the pitch, including the ground gained, and rates attempts and players after the fact. A decision "
                "model uses only what is known before the pitch and makes the call. The gap between them measures how much of a "
                "steal is decided after the runner commits. Section 2 defines every measurement and why it matters, Section 3 "
                "sets out the methods, Section 4 reports the findings, from the bar a steal must clear to a 2027 green-light list, "
                "and Section 5 turns them into decisions.")]

    rows = [["Season", "Attempts of 2nd", "Success, 2nd", "Attempts of 3rd", "Success, 3rd", "In models (2nd / 3rd)",
             "MLB attempts per game", "MLB success"]]
    for s_ in range(2023, 2027):
        d = D.attempts[D.attempts.season == s_]
        rows.append([str(s_), f"{(d.base == '2B').sum():,}", pct(d[d.base == '2B'].y.mean(), 1), f"{(d.base == '3B').sum():,}",
                     pct(d[d.base == '3B'].y.mean(), 1),
                     f"{(D.decision_rows['2B'].season == s_).sum():,} / {(D.decision_rows['3B'].season == s_).sum():,}",
                     f"{seasons.loc[s_, 'attempts_per_game']:.2f}", f"{seasons.loc[s_, 'success_pct']:.1f}%"])
    rows.append(["2023–26", f"{attempts_2b:,}", pct(D.attempts[D.attempts.base == '2B'].y.mean(), 1), f"{attempts_3b:,}", pct(D.attempts[D.attempts.base == '3B'].y.mean(), 1),
                 f"{n_decision_2b:,} / {n_decision_3b:,}", "", ""])
    st += [para("2. Data and measurements", H1), para("2.1 Attempts", H2),
           para("Baseball Savant's running-game data give every stolen-base attempt of 2023–26 that Statcast tracked, with the "
                "runner, pitcher and catcher involved and the runner's lead at the pitcher's first move and at release. We join "
                "each attempt to its Statcast pitch record (count, outs, base state, handedness, pitch type), the runner's season "
                f"sprint speed and the catcher's season pop time. Of {attempts_2b + attempts_3b:,} attempts, {attempts_2b:,} were steals of second and {attempts_3b:,} "
                f"of third; {n_decision_2b:,} and {n_decision_3b:,} have every input (the rest lack a lead measurement or a pop time). Run expectancy "
                f"comes from {plate_appearances:,} plate appearances in the {games:,} games of the same seasons with a tracked attempt "
                f"({games / D.games_played:.0%} of the {D.games_played:,} played)."),
           table(rows, [0.6, 0.85, 0.7, 0.85, 0.7, 1.05, 0.95, 0.8], caption=(1, "Stolen-base attempts by season and base."),
                 note="Attempts and success: Statcast-tracked attempts (stolen base or caught stealing). MLB columns: all regular-season "
                      "attempts (StatsAPI). Models use attempts with every input present.", bold_last=True),
           para("2.2 The race, and what we measure", H2),
           para("A steal is a race between two clocks (Figure 1). The runner's clock starts when the pitcher makes his first move, and "
                "by then he is already some feet off the base. While the pitcher delivers, the runner gains more ground; after the "
                "release he sprints the rest of the way. The defense's clock is the pitcher's delivery, the flight of the pitch and "
                f"the catcher's throw. In the typical steal of second the pitcher takes {anatomy.delivery_s:.2f} s to deliver, the pitch "
                f"about {anatomy.flight_s:.1f} s to arrive and the catcher {anatomy.pop_s:.2f} s to get the ball to second base, "
                f"{anatomy.defense_s:.1f} s in all; the runner starts {anatomy.lead_ft:.1f} feet off first, has gained {anatomy.gain_ft:.1f} feet by "
                f"the release and must sprint the last {anatomy.left_to_run_ft:.0f}. Every input in this paper measures, or shapes, one leg of "
                "that race."),
           figure("Fig_paper_anatomy.png", 1, "<b>Anatomy of a steal of second.</b> The median attempt of 2023–26, in seconds from "
                  "the pitcher's first move. Runner (blue): his lead at the first move, the ground he gains by the release, and the "
                  "distance left to sprint. Defense: the pitcher's delivery (measured from video), the flight of the pitch "
                  "(estimated from release speed and extension) and the catcher's pop time. Inputs known before the pitch (lead at "
                  "the first move, sprint speed, pop time, count, outs, handedness) enter both models; those measured during the "
                  "delivery (ground gained; the pitch's type, speed and location) enter only the success model."),
           para("<b>Lead at the pitcher's first move</b> (feet). The distance from the base to the runner's centre of mass when the "
                "pitcher makes his first movement, toward the plate or the base (Statcast's lead distance). It is the last "
                "distance the runner chooses before he commits, and it is known before the pitch: a foot more of lead is a foot "
                "less to run."),
           para("<b>Ground gained</b> (feet). The distance the runner covers between the pitcher's first move and the release of "
                "the pitch: his lead at release minus his lead at the first move (Baseball Savant's lead distance gained). It is "
                "the runner's jump, measured in feet, and two things set it: how quickly he reads the pitcher and gets going, and "
                "how long the pitcher takes to deliver, since a slow delivery hands the runner ground. Because it ends at the "
                "release, it says how far ahead the runner is at the moment the ball starts toward the catcher, which makes it "
                "the most direct measure tracking gives of how the race stands. It cannot be known before the pitch, because the "
                "runner earns it during the delivery, so it enters the success model only. The typical steal of second gains "
                f"{anatomy.gain_ft:.1f} feet; Naylor averaged {naylor['n25'].gain:.1f} in 2025."),
           para("<b>Sprint speed</b> (feet per second). The runner's speed in his fastest one-second window, averaged over the best "
                "two-thirds of his competitive runs that season (Statcast). It measures how fast he covers the distance left after "
                "the release, and it is a season number, the same for every attempt he makes that year."),
           para("<b>Catcher's pop time</b> (seconds). The time from the pitch reaching the catcher's mitt to the throw reaching the "
                "fielder at the base, averaged over the catcher's throws on steal attempts that season (Statcast). It is the "
                "defense's last leg. We use the pop time to the base being stolen, to second for steals of second and to third "
                "for steals of third; for steals of third it fits better than pop time to second (Appendix Table C3)."),
           para("<b>Count, outs and handedness.</b> The balls and strikes before the pitch, the outs, and the handedness of pitcher "
                "and batter, all known before the pitch. The count shapes which pitch is coming; the outs move the bar; a "
                "left-handed pitcher faces first base and can hold a runner there more closely; and a right-handed batter stands "
                "in the catcher's throwing lane to third. One count stands apart: steals of second on a full count (3-2) succeed "
                f"{by_count.loc['3-2', 'success']:.0%} of the time, against {other_counts.min():.0%}–{other_counts.max():.0%} at every other count "
                "(Appendix Table C5), so the full count can enter as its own indicator. How the count enters (balls and strikes as "
                "numbers, plus a full-count indicator, or all twelve counts) was chosen for each model by cross-validation."),
           para("<b>The pitch.</b> Its type: fastball (four-seam, sinker, cutter), breaking ball (slider, curveball, sweeper and the "
                "like) or offspeed pitch (changeup, splitter and the like), from Statcast's pitch classification. Its speed at "
                "release. And where it crosses the plate: its height, its distance away from the batter, whether it is in the strike "
                "zone (a fixed box 1.5–3.5 feet high and within 0.83 feet of the plate's centre), and whether it is high and away, "
                "where pitchouts go. A slower pitch takes longer to reach the catcher; where it arrives decides how quickly he can "
                "throw. The runner cannot know any of it before he goes, so it enters the success model only, as Statcast's own "
                "caught-stealing model does."),
           para("<b>Delivery time</b> (seconds). The pitcher's time from lifting his lead foot to releasing the ball, measured from "
                "broadcast video (Section 3.5). It is not a model input; it splits ground gained into the runner's part and the "
                "pitcher's part.")]

    st += [para("3. Methods", H1), para("3.1 The bar: break-even rates from RE24", H2),
           para("Run expectancy is the average number of runs a team scores from a given base-out state to the end of the inning. "
                "There are 24 such states, eight arrangements of runners by three out counts, and the table of their run "
                "expectancies, RE24, is the standard way to price a play that changes the state (Tango et al., 2007). We compute "
                "RE24 ourselves from the plate appearances of 2023–26 (innings 1–8, because an inning that can end on a walk-off "
                "is cut short; Appendix Table A1) rather than borrow a published table, so that the bar is set in the same run "
                "environment as the attempts it judges."),
           para("A steal attempt from state (b, o) leaves the team in (b′, o) if the runner is safe and in (b″, o + 1) if he is "
                "caught. With success probability p, going is worth p·RE(b′, o) + (1 − p)·RE(b″, o + 1) runs against RE(b, o) for "
                "staying, so it pays when"),
           para("p &gt; p* = [ RE(b, o) − RE(b″, o + 1) ] / [ RE(b′, o) − RE(b″, o + 1) ].        (1)", EQ),
           para(f"For a runner on first with one out, RE is {RE_(D, '1__', 1):.3f} now, {RE_(D, '_2_', 1):.3f} with a runner on "
                f"second and {RE_(D, '___', 2):.3f} with the bases empty and two outs, so p* = "
                f"{RE_(D, '1__', 1) - RE_(D, '___', 2):.3f} / {RE_(D, '_2_', 1) - RE_(D, '___', 2):.3f} = {pct(bar_2b[1], 1)}. We compute "
                "p* for every attempt's own state; a runner already standing on the target base moves up as in a double steal, "
                "and a third out ends the inning (RE = 0). Baseball Savant's run value credits every advance with about +0.2 runs "
                "and every out with −0.45, whatever the base or the outs, so it cannot give a bar that depends on the situation; "
                f"and the bar does depend on it, from {pct(min(min(bar_2b.values()), min(bar_3b.values())))} to {pct(max(bar_3b.values()))} "
                "(Section 4.1)."),
           para("3.2 Two models per base", H2),
           para("For each base we fit two logistic generalized linear mixed models (GLMMs) of the form"),
           para("logit P(safe) = β′x + u<sub>runner</sub> + u<sub>pitcher</sub> + u<sub>catcher</sub>,   "
                "u ~ N(0, σ²) for each group,", EQ),
           para("with crossed random intercepts for runner, pitcher and catcher, the structure of Powers et al. (2026). In the "
                "<i>decision model</i>, x holds what is known when the runner decides: sprint speed, lead at the first move, pop "
                "time, balls, strikes, outs and the handedness of pitcher and batter. The <i>success model</i> adds what the play "
                "measures by the release: ground gained, with a squared term for its curvature, and the pitch's type, speed and location. Its strongest "
                "input arrives after the runner has committed, so it rates attempts and players and sets targets; it never makes "
                "the call."),
           para("Why a mixed model. A player's random intercept is that player's estimated skill, shrunk toward the league average "
                "in proportion to how little the player has been seen: a runner who went five for five keeps little of that record, "
                "a runner seen eighty times keeps most of it. That shrinkage is what makes the player effects usable as skill "
                "estimates. A logistic regression without player terms ignores who is running; one with a dummy per player "
                "overfits the many players seen a handful of times."),
           para("3.3 Estimation and checks", H2),
           para("The models are fit by maximum likelihood with the Laplace approximation, the method of lme4's glmer (Bates et al., "
                "2015), implemented in Python with the rest of the analysis. The success model's specification was chosen among "
                "eight candidates (v16's inputs; adding the count, outs and handedness; adding the curvature in ground gained; and that "
                "last with a full-count indicator, with all twelve counts, with the pitch's speed, or with its speed and location) by "
                "five-fold cross-validated log-loss on 2023–25 "
                "attempts only (Appendix Table C2), and the decision model's form of the count the same way (Table C4); 2026 was not "
                "used. The success model chose the pitch's speed and location and kept the count as balls and strikes; the decision "
                "model added the full-count indicator. "
                "Refitting the "
                "decision model for steals of second to 20 data sets simulated from its own estimates recovers every fixed effect "
                f"within Monte Carlo error and the runner SD almost exactly ({model_check.loc['sigma runner', 'mean_est']:.3f} against "
                f"{model_check.loc['sigma runner', 'truth']:.3f}); the pitcher and catcher SDs come back 11–14% low, the known small-sample "
                "bias of maximum-likelihood variance estimates. An independent variational-Bayes fit (statsmodels) agrees to "
                "within 0.04 on every fixed effect and 0.012 on every SD (Appendix Table C1)."),
           para("3.4 How the models are tested", H2),
           para("Every model is fit on 2023–25 and scored once on the 2026 attempts that all of them can score; players first seen "
                f"in 2026 get a zero effect (they made {decision_2b.new_runners:.0%} of 2026 steals of second). Scoring the success model "
                "on 2026 means applying the 2023–25 fit to each 2026 attempt's own inputs, including the ground gained and the "
                "pitch (type, speed and location) measured on that attempt. It answers the question <i>given how the runner broke and what was thrown, how "
                "likely was he to be safe</i>, not <i>should he go</i>. Alongside our models we fit v16, this project's earlier pooled logistic "
                "regression (both bases in one model, with base as an input, at default and tuned settings), the specifications "
                "of Powers et al. (2026) and The Pitcher's Dilemma (42 Analytics), and sprint speed alone."),
           para("Three measures judge them. AUROC is the chance that a randomly chosen stolen base gets a higher predicted "
                "probability than a randomly chosen caught stealing (0.5 is a coin flip); it measures ranking, and we give it a "
                "runner-clustered bootstrap interval and a paired difference from v16. Log-loss measures whether the probabilities "
                "themselves are right, attempt by attempt. The calibration slope measures whether they can be taken at face value: "
                "at 1, a predicted 80% succeeds 80% of the time. The last matters most for the call, which compares a probability "
                "with a break-even rate. To score the calls, each 2026 attempt is marked <i>go</i> when the decision model's "
                "probability is at least the break-even rate of its state (RE24 from 2023–25 only) and <i>hold</i> otherwise, and "
                "credited with the runs it produced: RE after the outcome minus RE before. Only attempts that were made are "
                "observed, so this measures how well the model separates good attempts from bad among those teams chose; it "
                "cannot price attempts never made."),
           para("3.5 Delivery time from video", H2),
           para("Ground gained mixes the runner's jump with the pitcher's delivery, and a front office wants to know which one it "
                "is buying. Statcast does not publish delivery times pitch by pitch, so we measured them from the broadcast clip "
                "of every attempt: the time from the pitcher's lead foot leaving the ground to the ball leaving his hand, found by "
                "object detectors trained on broadcast baseball (BaseballCV) and a pose model (RTMPose; Jiang et al., 2023), "
                "behind a camera check that rejects clips that cut away during the delivery. Against 50 hand-labelled clips the "
                f"error averages {1000 * D.delivery_error_s:.0f} ms, and {timed:,} attempts ({timed / clips:.0%}) were timed. With the time "
                "known, ground gained splits into the runner's speed over the jump (ground divided by time) and the pitcher's time "
                "(Appendix D). Delivery time is not a model input because "
                f"{1 - timed / clips:.0%} of attempts lack it.")]

    st += [para("4. Results", H1), para("4.1 The bar each steal must clear", H2),
           para(f"For a steal of second with only first base occupied the bar is {pct(bar_2b[0])} with nobody out and {pct(bar_2b[1])} with "
                f"one or two (Figure 2A). Teams cleared it comfortably, succeeding {pct(safe_2b[0])}, {pct(safe_2b[1])} and {pct(safe_2b[2])} of the "
                f"time. A steal of third is a different play: the bar is {pct(bar_3b[0])} with nobody out, falls to {pct(bar_3b[1])} with one, "
                f"when a runner on third scores on so many more outs, and rises to {pct(bar_3b[2])} with two (Figure 2B). Teams cleared "
                f"the one-out bar by {100 * (safe_3b[1] - bar_3b[1]):.0f} points {two_out(safe_3b[2], bar_3b[2])} ({pct(safe_3b[2], 1)} against "
                f"{pct(bar_3b[2], 1)}): a two-out steal of third is close to break-even."),
           figure("Fig_paper_break_even.png", 2, "<b>The bar each steal must clear.</b> Break-even success rate from 2023–26 RE24 "
                  "(black) and observed success rate with 95% Wilson interval (blue), by out count, for steals of second with only "
                  "first base occupied (A) and steals of third with only second occupied (B)."),
           para("4.2 The jump decides; speed decides who runs", H2),
           para("Before any model, the raw rates make the case. Success on steals of second climbs from "
                f"{pct(by_ground_fifth.iloc[0])} in the bottom fifth of ground gained to {pct(by_ground_fifth.iloc[-1])} in the top fifth; across the fifths of "
                f"sprint speed it moves from {pct(by_speed_fifth.iloc[0])} to {pct(by_speed_fifth.iloc[-1])} (Figure 3A–B). Speed matters most before the "
                f"steal: the fastest fifth of runners attempts {D.selection_effect.loc['fastest', 'attempt_pct']:.1f} steals per 100 chances and "
                f"the slowest {D.selection_effect.loc['slowest', 'attempt_pct']:.1f} (Figure 3C). Speed decides who runs; the jump decides who is safe."),
           figure("Fig_paper_drivers.png", 3, "<b>The jump decides; speed decides who runs.</b> Success rate on steals of second by "
                  "fifths of sprint speed (A) and of ground gained between the pitcher's first move and release (B), on the same "
                  "scale, with 95% Wilson intervals at the median of each fifth. (C) Attempts per 100 opportunities by sprint-speed "
                  "fifth, every pitch with a runner on first and second base open, 2023–26."),
           para("4.3 How well a steal can be predicted", H2),
           para(f"Fit on 2023–25 and applied to the {int(success.n):,} attempts of 2026 with their measured ground gained and pitch (type, speed and location), "
                f"the success model ranks the outcomes at AUROC {success.auroc:.3f} (95% CI {success.auroc_lo:.3f}–{success.auroc_hi:.3f}; Figure 4A, "
                f"Table 2): a stolen base outranks a caught stealing {success.auroc:.0%} of the time. It improves on v16 ({v16.auroc:.3f} "
                f"tuned, {v16_default.auroc:.3f} at default settings) by {success.d_auroc_vs_v16_tuned:+.3f} (paired 95% CI {success.d_lo:+.3f} to "
                f"{success.d_hi:+.3f}) and lowers log-loss from {v16.log_loss:.3f} to {success.log_loss:.3f}. The gain comes from several "
                "changes at once (separate bases, player effects, the count and handedness, the curvature in ground gained, the pitch's "
                "speed and location) that "
                "this comparison does not separate. The published specifications, which do not use the ground gained on the "
                f"attempt itself, reach {published.auroc.min():.3f}–{published.auroc.max():.3f}, and sprint speed alone {speed_only.auroc:.3f}. The "
                f"success model is close to calibrated (slope {success.cal_slope:.2f}; Figure 4B). Rescaling each model's log-odds by a "
                "slope fitted to its 2023–25 out-of-fold predictions straightens the 2026 slope (success "
                f"{D.recalibration.loc['Success GLMM', 'cal_slope']:.2f} to {D.recalibration.loc['Success GLMM, recalibrated', 'cal_slope']:.2f}, decision "
                f"{D.recalibration.loc['Decision GLMM', 'cal_slope']:.2f} to {D.recalibration.loc['Decision GLMM, recalibrated', 'cal_slope']:.2f}) but "
                f"moves log-loss by less than 0.001, so both models are used as fitted."),
           para(f"The decision model, which sees only what is known before the pitch, reaches {decision.auroc:.3f}, against "
                f"{powers.auroc:.3f} for the Powers et al. specification, whose inputs are also known before the pitch. The gap of "
                f"{success.auroc - decision.auroc:.2f} to the success model is what arrives during the delivery: the jump and the pitch. That "
                "gap is why the call rests on calibration rather than ranking. On 2026 the decision model's probabilities can be "
                f"taken at face value (slope {decision_2b.cal_slope:.2f}, intercept {decision_2b.cal_intercept:+.2f} on steals of second), so they can "
                "be set directly against the break-even rate. Its player effects "
                + (f"help a little on steals of second (log-loss {decision_2b.log_loss:.3f} against {no_effects_2b.log_loss:.3f} without them)"
                   if decision_2b.log_loss < no_effects_2b.log_loss else f"do not help on steals of second (log-loss {decision_2b.log_loss:.3f} against {no_effects_2b.log_loss:.3f})")
                + (f" and not on steals of third ({decision_3b.log_loss:.3f} against {no_effects_3b.log_loss:.3f}), where {decision_3b.new_pitchers:.0%} of 2026 "
                   "attempts came against pitchers unseen in 2023–25." if decision_3b.log_loss >= no_effects_3b.log_loss else
                   f" and on steals of third ({decision_3b.log_loss:.3f} against {no_effects_3b.log_loss:.3f}).")),
           figure("Fig_paper_prediction.png", 4, "<b>How well a steal can be predicted.</b> (A) ROC curves on the 2026 attempts for "
                  "five of the models in Table 2, each fit on 2023–25, with AUROC in the legend. (B) Observed success rate against "
                  "predicted probability for the success model and v16, in tenths of predicted probability, with 95% Wilson "
                  "intervals; points on the diagonal are perfectly calibrated.")]
    rows = [["Model (fit on 2023–25, scored on 2026)", "AUROC (95% CI)", "2nd", "3rd", "Log-loss", "Calib. slope",
             "Δ AUROC vs v16 tuned (95% CI)"]]
    short_names = {"League success rate": "League success rate", "Sprint speed only": "Sprint speed only",
             "Powers et al. specification (lead, speed, arm), refit": "Powers et al. specification",
             "Pitcher's Dilemma specification (lead, speed, jump, pop), refit": "Pitcher's Dilemma specification",
             D.decision_label: "Decision GLMM, pre-pitch", D.v16_default_label: "v16 logistic, default", D.v16_label: "v16 logistic, tuned", D.success_label: "<b>Success GLMM</b>"}
    for m in ["League success rate", "Sprint speed only", "Powers et al. specification (lead, speed, arm), refit",
              "Pitcher's Dilemma specification (lead, speed, jump, pop), refit", D.decision_label, D.v16_default_label, D.v16_label, D.success_label]:
        r = forward.loc[m]; flat = r.auroc == 0.5
        rows.append([short_names[m], "0.500" if flat else f"{r.auroc:.3f} ({r.auroc_lo:.3f}–{r.auroc_hi:.3f})",
                     "—" if flat else f"{r.auroc_2b:.3f}", "—" if flat else f"{r.auroc_3b:.3f}", f"{r.log_loss:.3f}",
                     "—" if pd.isna(r.cal_slope) else f"{r.cal_slope:.2f}",
                     "—" if pd.isna(r.d_auroc_vs_v16_tuned) or m == D.v16_label else f"{r.d_auroc_vs_v16_tuned:+.3f} ({r.d_lo:+.3f} to {r.d_hi:+.3f})"])
    st.append(table(rows, [2.05, 1.15, 0.42, 0.42, 0.55, 0.5, 1.41], caption=(2, "Predicting 2026 steals from 2023–25."),
                    note=f"{int(success.n):,} attempts of 2026 that every model can score ({int(success.n_2b):,} of second, {int(success.n_3b):,} of third). "
                         "The success GLMM uses each attempt's measured ground gained and pitch (type, speed and location); v16 its ground gained and pitch type. AUROC intervals and paired "
                         "differences from 500 runner-clustered bootstrap resamples. Published specifications refit on 2023–25: Powers "
                         "et al. (lead, speed, catcher arm) and The Pitcher's Dilemma (lead, speed, season jump speed, pop time). v16: "
                         "pooled logistic regression on sprint speed, lead at first move, ground gained, pop time, pitch class and base; "
                         f"its cross-validated AUROC on 2023–26 is {v16_nested_auroc:.3f}."))

    st += [para("4.4 What moves the odds", H2),
           para("Figure 5 puts every input on one scale: the change in the log-odds of success for a one-standard-deviation "
                "increase, or from 0 to 1 for an indicator. Before the pitch (Figure 5A), one condition outweighs every input: a "
                f"full count costs a steal of second {abs(full_count_pts[0]):.0f} points of success ({weight('decision', 'fc').per_sd:+.2f}). "
                "Every 3-2 steal of second came with nobody or one out, and those runners had gained "
                f"{D.full_count_ground[0] - D.full_count_ground[1]:.1f} feet less ground by release ({D.full_count_ground[1]:.1f} against {D.full_count_ground[0]:.1f}), as "
                "runners going with the pitch rather than off a jump would; given the jump (Figure 5B) the count adds nothing. Of the "
                f"measured inputs, the catcher's pop time weighs most ({weight('decision', 'pop').per_sd:+.2f} per SD): a slow catcher at "
                "the 90th percentile gives up "
                f"{pop[0]:.1f} points of success over a quick one at the 10th. A long lead at the first move is worth "
                f"{lead[0]:.1f} points over a short one ({weight('decision', 'lead').per_sd:+.2f} per SD) and sprint speed "
                f"{speed[0]:.1f} ({weight('decision', 'speed').per_sd:+.2f}). With the full count apart, balls and strikes barely matter. A "
                f"right-handed batter adds {rhb[0]:.1f} points, for reasons these data do not show. Left-handed pitchers look easier "
                f"to run on ({pts(lhp[0])}), but this is selection: teams attempt {lefty_rate:.2f} steals per 100 pitches against "
                f"left-handers and {righty_rate:.2f} against right-handers, so the attempts they do make are the ones they like."),
           para("Given the jump and the pitch (Figure 5B), ground gained dwarfs everything: one standard deviation "
                f"({weight('success', 'gain').sd:.1f} feet) multiplies the odds of success by {np.exp(weight('success', 'gain').per_sd):.1f}. A "
                f"pitch one standard deviation higher ({weight('success', 'hgt').sd:.1f} feet) divides them by "
                f"{np.exp(-weight('success', 'hgt').per_sd):.2f}, a strike by {np.exp(-weight('success', 'inzone').per_sd):.2f} and one "
                f"standard deviation of pitch speed ({weight('success', 'velo').sd:.1f} mph) by {np.exp(-weight('success', 'velo').per_sd):.2f}: "
                "consistent with a fast, high strike reaching the catcher soonest and nearest where he throws from. With the speed and "
                "location known, "
                f"the pitch type adds little (breaking ball {np.exp(weight('success', 'brk').per_sd):.2f}, offspeed "
                f"{np.exp(weight('success', 'off').per_sd):.2f} against a fastball): breaking balls looked easier to run on because they are "
                "slower and lower. Sprint speed's weight rises from "
                f"{weight('decision', 'speed').per_sd:+.2f} to {weight('success', 'speed').per_sd:+.2f} per SD, because faster runners gain less "
                f"ground before release (r = {r_ground_speed:+.2f} across attempts): once the ground is held fixed, the direct benefit of "
                "speed appears. Appendix B gives every estimate."),
           figure("Fig_paper_influence.png", 5, "<b>What moves the odds.</b> Change in the log-odds of a successful steal for a "
                  "one-standard-deviation increase in each input (indicators: 0 to 1), with 95% confidence interval: (A) the "
                  "decision model, inputs known before the pitch; (B) the success model, which adds the inputs measured during the "
                  "delivery. Ground gained is shown at its average; its squared term makes it steeper above average. Filled: steals "
                  "of second; open: steals of third."),
           para("4.5 What it takes to be safe", H2),
           para("The success model turns the break-even rate into a target a runner can train for: the ground that must be covered "
                "by the release of the pitch for the attempt to pay (Figure 6). For a steal of second with one out against an "
                f"average catcher the target is {ground_needed[('2B', 1, 'average')].ground_needed_ft:.1f} ft; against a quick catcher (10th "
                f"percentile pop time) it rises to {ground_needed[('2B', 1, 'quick')].ground_needed_ft:.1f} ft and against a slow one it falls "
                f"to {ground_needed[('2B', 1, 'slow')].ground_needed_ft:.1f} ft. In 2023–26, {ground_needed[('2B', 1, 'average')].share_reaching:.0%} of "
                f"steals of second reached the average-catcher target but only {ground_needed[('2B', 1, 'quick')].share_reaching:.0%} reached "
                f"the quick-catcher one. A steal of third needs {ground_needed[('3B', 1, 'average')].ground_needed_ft:.1f} ft with one out and "
                f"{ground_needed[('3B', 2, 'average')].ground_needed_ft:.1f} ft with two."),
           figure("Fig_paper_ground.png", 6, "<b>What it takes to be safe.</b> Probability of success from the success model against "
                  "the ground gained between the pitcher's first move and release (drawn over its 5th to 95th percentile), steals of "
                  "second (A) and third (B) with one out, for an average runner, pitcher, count and pitch mix against a "
                  "right-handed pitcher: average catcher (blue), quick catcher (10th percentile pop time, grey dashed) and slow "
                  "catcher (90th percentile, grey dotted). Black dashed line: the one-out break-even rate; the marked point is the "
                  "ground needed against an average catcher.")]

    st += [para("4.6 Speed is significant, and small, every season", H2),
           para(f"On steals of second a speed-only logistic regression gives a positive slope in every season, significant at the 5% "
                f"level in {int((speed_by_season.p < 0.05).sum())} of {len(speed_by_season)} (Figure 7B). Significance reflects the sample size, not the size of "
                f"the effect: from the 10th to the 90th percentile of speed (about {speed_by_season.speed_p10.mean():.1f} to {speed_by_season.speed_p90.mean():.1f} "
                f"ft/s) predicted success rises by {speed_by_season.swing_pts.min():.1f}–{speed_by_season.swing_pts.max():.1f} points, and speed alone ranks "
                f"attempts barely better than a coin flip (AUROC {speed_by_season.auroc.min():.2f}–{speed_by_season.auroc.max():.2f}). Figure 7A and Table 3 "
                "show why the slope is precise although flat: fast runners make most of the attempts."),
           figure("Fig_paper_speed.png", 7, "<b>Speed is significant, and small, every season.</b> Steals of second, 2023–2026. (A) "
                  "Attempts per 0.5 ft/s of sprint speed, stolen bases (blue) and caught stealing (orange) stacked. (B) Success rate "
                  "per bin with 95% Wilson interval (open circles: fewer than 20 attempts) and a logistic regression on speed alone "
                  "with its 95% band (runner-clustered; a straight line on the log-odds scale). Both panels pool every attempt in a "
                  "bin; runner by runner, see Figure 8. Dashed: the break-even rate.")]
    cols = [c for c in speed_bins.columns if c.startswith("sb_")]
    rows = [["Sprint speed (ft/s)"] + [c[3:] for c in cols] + ["2023–26", "Success", "Runner-<br/>seasons", "Attempts per runner-season"]]
    for _, r in speed_bins.iterrows():
        rows.append([r["bin"]] + [f"{int(r[c])}–{int(r['cs_' + c[3:]])}" for c in cols]
                    + [f"{int(r.sb):,}–{int(r.cs):,}", pct(r.success, 1), f"{int(r.runner_seasons):,}", f"{r.attempts_per_runner_season:.1f}"])
    total_sb, total_cs, total_runner_seasons = int(speed_bins.sb.sum()), int(speed_bins.cs.sum()), int(speed_bins.runner_seasons.sum())
    rows.append(["All"] + [f"{int(speed_bins[c].sum()):,}–{int(speed_bins['cs_' + c[3:]].sum()):,}" for c in cols]
                + [f"{total_sb:,}–{total_cs:,}", pct(total_sb / (total_sb + total_cs), 1), f"{total_runner_seasons:,}", f"{(total_sb + total_cs) / total_runner_seasons:.1f}"])
    st.append(table(rows, [0.8, 0.68, 0.68, 0.68, 0.68, 0.85, 0.55, 0.65, 0.93], caption=(3, "Steals of second by the runner's sprint "
                    "speed, 2023–26: stolen bases–caught stealing by season."),
                    note="Sprint speed: the runner's Statcast sprint speed that season, in 0.5 ft/s bins with the sparse tails merged. "
                         "A runner-season is one runner in one season; attempts per runner-season count his tracked steals of second.",
                    bold_last=True))
    middle_bins = speed_bins.set_index("bin").loc[["26.5–26.9", "27.0–27.4", "27.5–27.9"]].success
    st += [para(f"Fast runners run more: runner-seasons at 30 ft/s and up averaged {speed_bins.iloc[-1].attempts_per_runner_season:.1f} "
                f"attempts of second, against {speed_bins.iloc[:3].attempts_per_runner_season.min():.1f}–"
                f"{speed_bins.iloc[:3].attempts_per_runner_season.max():.1f} below 26.5 ft/s (Table 3). Pooled over every attempt, success "
                f"also rises with speed, from {pct(middle_bins.min())}–{pct(middle_bins.max())} between 26.5 and 27.9 ft/s to "
                f"{pct(speed_bins.iloc[-1].success)} at 30 and up. But among regular base stealers speed barely separates one runner from "
                f"another: across the {int(runner_speed.runner_seasons)} runner-seasons with ten or more attempts, success rate and sprint "
                f"speed are nearly uncorrelated (r = {runner_speed.r:+.2f}; {runner_speed.r_without_naylor:+.2f} without Naylor's two seasons; Figure 8). "
                "A season's success rate over 10 to 60 attempts is noisy, but noise does not explain the result: after removing "
                f"the binomial sampling noise, these runner-seasons truly differ by about {100 * runner_speed.true_sd:.0f} points of success "
                f"(SD), and speed accounts for about {100 * runner_speed.r_true ** 2:.0f}% of that spread ({100 * runner_speed.r_true_without_naylor ** 2:.0f}% "
                "without Naylor). Naylor sits at the far left of Figure 8 and near "
                f"its top: {int(naylor['n25'].safe)} of {int(naylor['n25'].n)} in 2025 and {int(naylor['n26'].safe)} of {int(naylor['n26'].n)} in "
                f"2026, when his {naylor['n26'].gain:.1f} feet gained per attempt was the most of any runner-season."),
           figure("Fig_paper_runners.png", 8, "<b>Fast runners run more, not better.</b> Each dot is one runner's season of steals "
                  "of second (10 or more attempts), success rate against his sprint speed that season; dot area shows attempts. "
                  "Line: logistic regression on speed alone, every attempt 2023–26. Dashed: the break-even rate."),
           para("4.7 Who controls the running game", H2),
           para("The random intercepts measure how much players differ once the measured inputs are accounted for (Figure 9). Before "
                f"the pitch, on steals of second, a runner one standard deviation better than average adds {sd_runner_2b.pp_plus_1sd:.1f} "
                f"points, a pitcher {sd_pitcher_2b.pp_plus_1sd:.1f} and a catcher {sd_catcher_2b.pp_plus_1sd:.1f}: the runner's is the largest single "
                f"effect, and the pitcher and catcher together matter about as much (combined SD {np.hypot(sd_pitcher_2b.sigma, sd_catcher_2b.sigma):.3f} "
                f"against {sd_runner_2b.sigma:.3f} for runners). The success model shows where the pitcher's influence comes from. Once the "
                f"ground gained and the pitch are known, the pitcher SD falls from {sd_pitcher_2b.sigma:.2f} to {success_sd_pitcher_2b.sigma:.2f} on the log-odds "
                f"scale (95% CI {success_sd_pitcher_2b.lo:.2f} to {success_sd_pitcher_2b.hi:.2f}), a fall of {1 - (success_sd_pitcher_2b.sigma / sd_pitcher_2b.sigma) ** 2:.0%} in the estimated "
                "pitcher variance: most of a pitcher's influence on steals of second runs through the ground he allows and the "
                f"pitch he throws. The runner SD {'rises' if success_sd_runner_2b.sigma > sd_runner_2b.sigma else 'falls'} from {sd_runner_2b.sigma:.2f} to "
                f"{success_sd_runner_2b.sigma:.2f}: with the jump held fixed, runners still differ. On steals of third the point estimates favour "
                f"the battery, pitchers ({pts(sd_pitcher_3b.pp_plus_1sd)}) and catchers ({pts(sd_catcher_3b.pp_plus_1sd)}) against runners "
                f"({pts(sd_runner_3b.pp_plus_1sd)}), but with {n_decision_3b:,} attempts spread over {int(sd_pitcher_3b.levels):,} pitchers, {int(sd_catcher_3b.levels):,} "
                f"catchers and {int(sd_runner_3b.levels):,} runners, every 95% interval reaches zero in both models (Appendix Table B3): no "
                "group's differences on steals of third can yet be told apart from chance."),
           figure("Fig_paper_variance.png", 9, "<b>Who controls the running game.</b> Gain in the probability of success from a "
                  "player one standard deviation above average, with 95% likelihood-ratio interval: (A) before the pitch, decision "
                  "model; (B) given the ground gained and the pitch, success model. Filled: steals of second; open: steals of third."),
           para("4.8 The calls, scored on 2026", H2),
           para(f"Of {int(decision_2b.n_test):,} steals of second in 2026, the decision model would have held {hold.n:.0f} "
                f"({hold.n / decision_2b.n_test:.0%}), those it scored below the break-even rate of their state. They succeeded "
                f"{pct(hold.success, 1)} of the time against a bar of {pct(hold.mean_be, 1)} and cost "
                f"{abs(hold.runs_per_attempt):.3f} runs each, {abs(hold.total_runs):.1f} runs in all (Figure 10A). The attempts it "
                f"would have sent gained {go.runs_per_attempt:.3f} runs each, {go.total_runs:.1f} in all, and the further the "
                f"model's probability cleared the bar the more an attempt paid: {top.runs_per_attempt:+.3f} runs per attempt when "
                f"it cleared it by more than ten points ({top.n:,.0f} attempts). On steals of third the calls are less informative "
                "(Figure 10B): the samples are small, and only the attempts scored more than ten points above the bar clearly paid "
                f"({top3.runs_per_attempt:+.2f} runs each, {top3.n:.0f} attempts)."),
           figure("Fig_paper_decision_value.png", 10, "<b>The calls, scored on 2026.</b> Runs gained per attempt (RE24 after the "
                  "outcome minus before, with 95% interval) by how far the decision model's probability, fit on 2023–25, cleared "
                  "the break-even rate of each attempt's state. Orange: attempts the model would have held; blue: attempts it would "
                  "have sent."),
           para("4.9 Who to send in 2027", H2),
           para("Applying the 2023–26 decision model to every runner with ten or more attempts of second in 2025–26 gives the "
                "green-light list for 2027 (Figure 11). Each runner's predicted success with one out is set against the one-out "
                f"break-even rate, {pct(bar_1out, 1)}, twice: against an average pitcher and catcher, and against a pitcher and catcher "
                "each one standard deviation harder to run on. That sorts the runners into three calls (Table 4). Of the "
                f"{len(green_2b)}, {tough} clear the bar even against the tough battery: a standing green light. Another {clear - tough} "
                "clear it only against an average battery: their green light depends on who is pitching and catching. The other "
                f"{len(green_2b) - clear}, mostly slower runners with short leads, fall short even against an average battery. Table 5 lists the pitchers and "
                "catchers who move the bar most."),
           figure("Fig_paper_green_light.png", 11, "<b>Who to send in 2027.</b> Predicted success on a steal of second against an "
                  "average pitcher and catcher with one out, from the 2023–26 decision model, for every runner with ten or more "
                  "attempts of second in 2025–26, against sprint speed; marker size shows attempts. Dashed: the one-out break-even "
                  "rate.")]
    always_go, depends, never_go = green_2b[green_2b.p_tough_1out >= bar_1out], green_2b[(green_2b.p_1out >= bar_1out) & (green_2b.p_tough_1out < bar_1out)], green_2b[green_2b.p_1out < bar_1out]
    examples = lambda d: "; ".join(f"{r_['name']} ({r_.attempts_2025_26:.0f}: {100 * (r_.p_1out - bar_1out):+.1f} / {100 * (r_.p_tough_1out - bar_1out):+.1f})"
                             for _, r_ in d.sort_values("attempts_2025_26", ascending=False).head(4).iterrows())
    rows = [["Call", "Rule", "Runners", "Most active runners (attempts 2025–26: points above the bar against an average / a "
             "tough battery)"],
            ["<b>Green light</b>", "Clears the bar even against a tough battery", f"{len(always_go)}", examples(always_go)],
            ["<b>Battery-dependent</b>", "Clears it against an average battery only", f"{len(depends)}", examples(depends)],
            ["<b>Hold</b>", "Falls short even against an average battery", f"{len(never_go)}", examples(never_go)]]
    st.append(table(rows, [1.2, 1.35, 0.62, 3.33], caption=(4, f"The 2027 green-light list for steals of second: three calls, with "
                    f"one out (break-even {pct(bar_1out, 1)})."),
                    note="Points above the bar: the decision model's predicted probability of success, with the runner's latest sprint "
                         f"speed, his typical lead and his random intercept, minus {pct(bar_1out, 1)}. Average battery: a league-average "
                         "pitcher and catcher; tough battery: each one "
                         "standard deviation harder to run on (about the 84th percentile). The full list is "
                         "results/1-Paper-GLMM/paper_green_light.csv."))
    players_2b = D.decision_players[(D.decision_players.base == "2B") & (D.decision_players.model == "decision")]
    a = D.decision_rows["2B"]; beta_pop = D.decision_term("2B", "pop").beta; b0 = D.decision_term("2B", "intercept").beta
    cpop = a.groupby("catcher_id")["pop"].mean()
    catchers = players_2b[(players_2b.group == "catcher") & (players_2b.attempts >= 50)].copy()
    catchers["total"] = 100 * (IQ.expit(b0 + beta_pop * catchers.id.map(cpop) + catchers.effect) - IQ.expit(b0))
    pitchers = players_2b[(players_2b.group == "pitcher") & (players_2b.attempts >= 30)].copy()
    rows, groups = [["Easiest to run on", "Attempts", "Pts", "Hardest to run on", "Attempts", "Pts"]], []
    for lab, d, col in [("Pitchers, 30+ attempts against (random intercept)", pitchers, "pp_vs_avg"),
                        ("Catchers, 50+ attempts against (pop time plus random intercept)", catchers, "total")]:
        groups.append(len(rows)); rows.append([lab, "", "", "", "", ""])
        for (_, x), (_, y) in zip(d.nlargest(5, col).iterrows(), d.nsmallest(5, col).iterrows()):
            rows.append([x["name"], f"{x.attempts:.0f}", pts(x[col]), y["name"], f"{y.attempts:.0f}", pts(y[col])])
    st.append(table(rows, [1.9, 0.6, 0.5, 1.9, 0.6, 0.5], groups=groups, caption=(5, "Batteries on steals of second, 2023–26: change in "
                    "the probability of success against an average runner, in points."),
                    note="Shrunk estimates from the decision model."))

    st += [para("5. Discussion", H1),
           para("Each finding answers a question a front office asks before a series. The bullets give the bottom line of each "
                "figure and what to do with it; the companion document gives each figure with its full evidence.")]
    for f in figure_findings:
        st += bullets([f"<b>Figure {f['n']}, {f['title'].lower()}.</b> {f['bluf']} <i>Use:</i> {f['use']}"])
    st += [para("Taken together, the results separate two jobs that are often run together. Predicting whether a steal succeeds "
                "is largely a matter of measuring the jump: with the ground gained and the pitch in hand, a mixed model with player "
                f"effects reaches AUROC {success.auroc:.2f} a season ahead, better than the pooled and published models tested here. "
                "Deciding whether to run is a matter of the matchup: the lead the runner can take, the catcher behind the plate, the "
                "pitcher's time to the plate and the count, set against a bar that differs by base and by outs. A decision model "
                "built only on those pre-pitch facts is calibrated a season ahead, and the attempts it would have held in 2026 were "
                "the ones that lost runs.")]

    st += [para("6. Limitations", H1)] + bullets([
        "The success model uses the ground gained and the pitch, which arrive after the runner commits. It is for evaluating "
        "attempts and players and for setting targets; using it as a pre-pitch forecast would overstate what can be known.",
        "Only attempts that were made are observed. The value of the calls is measured among attempts teams chose; extending the "
        "model to every pitch with a runner on base needs each runner's lead on every pitch, which the public data do not give.",
        "Disengagements and pickoff attempts, the focus of Powers et al. (2026), are not yet inputs; they shape the lead the "
        "runner can take and belong in the next version.",
        "Sprint speed and pop time are season averages, and the lead at the first move is partly the pitcher's doing (the hold) "
        "as well as the runner's choice.",
        "The bar is set by run expectancy. Late in close games the break-even rate should come from win expectancy instead. RE24 "
        f"is computed from the {games / D.games_played:.0%} of games with a tracked attempt and has not been checked against "
        "every game. A bar that also depends on the count (288-state run expectancy) changes little: on 2026 steals of second "
        f"the attempts sent under it gained {D.value_row('2B', 'go (count bar)').total_runs:.1f} runs against "
        f"{D.value_row('2B', 'go (base-out bar)').total_runs:.1f} under the base-out bar, and its rarer states are too sparse to estimate "
        "well, so the paper keeps the base-out bar.",
        "Steals of third are fewer than a fifth of attempts; no group's player effects there can yet be distinguished from zero, "
        "and the value of the calls is uncertain.",
        "Maximum-likelihood variance components are slightly low for groups with few observations each (Appendix C), so the "
        "spread among pitchers and catchers is, if anything, understated."])
    naylor_row = naylor["gl"]
    st += [para("7. Conclusion", H1),
           para("A stolen base pays when its chance of success clears the break-even rate of its situation, and that chance is "
                "decided mostly in the second between the pitcher's first move and his release. Measured there, with each runner, "
                f"pitcher and catcher given his own effect, the outcome of a steal can be ranked a season ahead at AUROC "
                f"{success.auroc:.2f}, better than the pooled and published models tested here. Before the pitch the same question can "
                f"be answered only to {decision.auroc:.2f}, but honestly enough to separate the 2026 attempts that gained runs from those "
                "that lost them. Josh Naylor is the paper in one player: the slowest legs on the list, the most ground gained, and "
                "a decision model that cannot see his jump before the pitch but has learned it, rating him "
                f"{ordinal(naylor['effect_rank'])} of {naylor['gl_n']} runners. With his speed and his lead it still puts him at only "
                f"{pct(naylor_row.p_1out, 1)} with one out against an average battery ({pct(naylor_row.p_tough_1out, 1)} against a tough one): a "
                "green light that depends on who is pitching and catching."),
           para("References", H1)]
    st += [para(r, REF) for r in [
        "42 Analytics. The Pitcher's Dilemma (stolen-base success model).",
        "BaseballCV: computer vision models for baseball broadcast video. github.com/dylandru/BaseballCV.",
        "Bates, D., Mächler, M., Bolker, B., &amp; Walker, S. (2015). Fitting linear mixed-effects models using lme4. "
        "<i>Journal of Statistical Software</i>, 67(1), 1–48.",
        "Jiang, T., Lu, P., Zhang, L., et al. (2023). RTMPose: real-time multi-person pose estimation based on MMPose. arXiv:2303.07399.",
        "MLB Advanced Media. Baseball Savant: basestealing run value and running game leaderboards, sprint speed, catcher pop "
        "time and Statcast search. baseballsavant.mlb.com.",
        "MLB Advanced Media. Statcast glossary: lead distance, pop time, sprint speed. mlb.com/glossary/statcast.",
        "Powers, S., et al. (2026). Strategies under a pickoff limit in baseball: a zero-sum sequential game with multilevel models. "
        "arXiv:2601.15608.",
        "Tango, T. M., Lichtman, M. G., &amp; Dolphin, A. E. (2007). <i>The Book: Playing the Percentages in Baseball</i>. Potomac Books."]]
    st.append(PageBreak())
    return st + appendix(D)


def RE_(D, state, outs):
    """RE24 for one base-out state, 2023-26 (Appendix Table A1)."""
    return IQ.re24(range(2023, 2027))[(state, outs)]


def two_out(obs, bar):
    """How the observed two-out success rate stands against its bar, in words."""
    d = 100 * (obs - bar)
    return (f"but the two-out bar by only {d:.0f} point{'' if round(d) == 1 else 's'}" if d >= 0.5 else
            "but only matched the two-out bar" if d > -0.5 else f"but fell {abs(d):.0f} points short of the two-out bar")


def ordinal(k):
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(k, f"{k}th")


def appendix(D):
    st = [para("Appendix A. Run expectancy and break-even rates", H1)]
    RE = IQ.re24(range(2023, 2027)); n = D.run_expectancy.groupby(["state", "outs"]).n.sum()
    order = ["___", "1__", "_2_", "__3", "12_", "1_3", "_23", "123"]
    name = {"___": "Bases empty", "1__": "First", "_2_": "Second", "__3": "Third", "12_": "First and second",
            "1_3": "First and third", "_23": "Second and third", "123": "Loaded"}
    rows = [["Runners on", "0 outs", "1 out", "2 outs", "Plate appearances"]]
    for s in order:
        rows.append([name[s]] + [f"{RE[(s, o)]:.3f}" for o in range(3)] + [f"{sum(n[(s, o)] for o in range(3)):,}"])
    st.append(table(rows, [1.6, 0.9, 0.9, 0.9, 1.3], caption=("A1", "Run expectancy (RE24) to the end of the half-inning, 2023–26."),
                    note="Runs scored from the start of each plate appearance to the end of its half-inning, innings 1–8 (later "
                         "innings can end on a walk-off), Statcast pitch data of every game with a tracked attempt."))
    rows = [["Attempt", "Outs", "RE now", "RE if safe", "RE if caught", "Break-even"]]
    for _, r in D.break_even.iterrows():
        rows.append(["Steal of second (first only)" if r.base == "2B" else "Steal of third (second only)", str(r.outs),
                     f"{r.re_now:.3f}", f"{r.re_sb:.3f}", f"{r.re_cs:.3f}", pct(r.breakeven, 1)])
    st.append(table(rows, [2.1, 0.5, 0.8, 0.9, 0.9, 0.9], caption=("A2", "Break-even success rates (equation 1).")))

    st += [para("Appendix B. Model estimates", H1)]
    unit = {"speed": "sprint speed (ft/s)", "lead": "lead at first move (ft)", "pop": "catcher pop time (0.1 s)", "balls": "balls (each)",
            "strikes": "strikes (each)", "out1": "one out (vs none)", "out2": "two outs (vs none)", "lhp": "left-handed pitcher",
            "rhb": "right-handed batter", "gain": "ground gained to release (ft)", "gain2": "ground gained squared ÷ 10",
            "brk": "breaking ball (vs fastball)", "off": "offspeed pitch (vs fastball)", "fc": "full count, 3-2 (vs other counts)",
            "velo": "pitch speed (mph)", "hgt": "pitch height (ft)", "away": "pitch away from the batter (ft)",
            "inzone": "pitch in the strike zone", "pout": "pitch high and away (pitchout corner)"}
    rows = [["Input (unit)", "2nd: β (SE)", "2nd: change, pts (95% CI)", "3rd: β (SE)", "3rd: change, pts (95% CI)"]]
    terms = [t for t in D.success_fixed[D.success_fixed.base == "2B"].term if t != "intercept"]
    for t in ["gain", "gain2", "brk", "off"] + [t for t in terms if t not in ("gain", "gain2", "brk", "off")]:
        cells = [unit[t]]
        for b in ("2B", "3B"):
            r = D.success_term(b, t)
            if t == "gain2":
                cells += [f"{r.beta:+.3f} ({r.se:.3f})", "(curvature)"]
            else:
                m_, lo_, hi_ = D.success_swing(b, t)
                cells += [f"{r.beta:+.3f} ({r.se:.3f})", f"{m_:+.1f}" + ("" if t == "gain" else f" ({lo_:+.1f} to {hi_:+.1f})")]
        rows.append(cells)
    st.append(table(rows, [1.75, 0.95, 1.4, 0.95, 1.4], caption=("B1", "Success model estimates by base (2023–26)."),
                    note="Log-odds coefficients with standard errors. Changes in points: probability at the 90th minus the 10th percentile "
                         "of a continuous input (others at their averages), or 0 to 1 for an indicator; the ground-gained change includes "
                         "the squared term. Pop time is to second for steals of second and to third for steals of third. Steals of second "
                         f"n = {len(D.success_rows['2B']):,}; steals of third n = {len(D.success_rows['3B']):,}."))
    rows = [["Input (unit)", "2nd: β (SE)", "2nd: change, pts (95% CI)", "3rd: β (SE)", "3rd: change, pts (95% CI)"]]
    for t in IQ.DEC_FIXED:
        cells = [unit[t]]
        for b in ("2B", "3B"):
            r = D.decision_term(b, t); m, lo, hi = D.decision_swing(b, t)
            cells += [f"{r.beta:+.3f} ({r.se:.3f})", f"{m:+.1f} ({lo:+.1f} to {hi:+.1f})"]
        rows.append(cells)
    st.append(table(rows, [1.75, 0.95, 1.4, 0.95, 1.4], caption=("B2", "Decision model estimates by base (2023–26)."),
                    note="Same conventions as Table B1. Steals of second n = "
                         f"{len(D.decision_rows['2B']):,}; steals of third n = {len(D.decision_rows['3B']):,}."))
    rows = [["Model", "Group", "2nd: SD (95% CI)", "2nd: pts/SD", "3rd: SD (95% CI)", "3rd: pts/SD"]]
    fmt = lambda r: f"{r.sigma:.3f} ({r.lo:.3f}–{r.hi:.3f})"
    for model, get in [("Decision", lambda b, g: D.decision_sigma(b, g)), ("Success", lambda b, g: D.success_sigma(b, g))]:
        for g in ("runner", "pitcher", "catcher"):
            r2, r3 = get("2B", g), get("3B", g)
            rows.append([model, f"{g}s ({int(r2.levels):,} / {int(r3.levels):,})", fmt(r2), pts(r2.pp_plus_1sd), fmt(r3), pts(r3.pp_plus_1sd)])
    st.append(table(rows, [0.75, 1.55, 1.25, 0.85, 1.25, 0.85], caption=("B3", "Random-intercept standard deviations (log-odds scale)."),
                    note="95% likelihood-ratio intervals (each SD varied with the others at their estimates). Players in parentheses: "
                         "second / third."))

    st += [para("Appendix C. Checking and tuning the models", H1),
           para("The fitting code was checked in two ways before use. First, 20 data sets were simulated from the fitted decision "
                "model for steals of second, with the same players and inputs and fresh random effects, and each was refit. Second, "
                "the same model was fit to the real data by an independent method, statsmodels' variational Bayes. Table C1 "
                "compares them. A fixed effect is recovered when its mean estimate lies within about two Monte Carlo standard errors "
                "of the truth; the variance components show the downward bias expected of maximum likelihood with many small groups "
                "(the pitchers average under ten attempts each).")]
    lab = {"intercept": "intercept", **{k: IQ.TERM_LABEL[k] for k in IQ.DEC_FIXED},
           "sigma runner": "SD, runner intercepts", "sigma pitcher": "SD, pitcher intercepts", "sigma catcher": "SD, catcher intercepts"}
    rows = [["Parameter", "Truth (fit)", "Mean of 20 refits", "SD of refits", "Bias (MC s.e.)", "Variational Bayes"]]
    for _, r in D.model_check.iterrows():
        rows.append([lab[r.param], f"{r.truth:+.4f}", f"{r.mean_est:+.4f}", f"{r.sd_est:.4f}", f"{r.bias_in_sd:+.2f}", f"{r.statsmodels_vb:+.4f}"])
    st.append(table(rows, [1.95, 0.85, 1.05, 0.85, 0.85, 0.95], caption=("C1", "Recovery and cross-check, decision model for steals of second.")))
    rows = [["Specification (success model)", "2nd: log-loss", "2nd: AUROC", "3rd: log-loss", "3rd: AUROC", "Pooled log-loss", "Chosen"]]
    for spec in IQ.SUCCESS_SPECS:
        r2 = D.success_cross_validation[(D.success_cross_validation.spec == spec) & (D.success_cross_validation.base == "2B")].iloc[0]; r3 = D.success_cross_validation[(D.success_cross_validation.spec == spec) & (D.success_cross_validation.base == "3B")].iloc[0]
        rows.append([spec, f"{r2.log_loss:.4f}", f"{r2.auroc:.4f}", f"{r3.log_loss:.4f}", f"{r3.auroc:.4f}", f"{r2.pooled_log_loss:.4f}",
                     "yes" if r2.chosen else ""])
    st.append(table(rows, [2.0, 0.75, 0.75, 0.75, 0.75, 0.85, 0.6], caption=("C2", "Choosing the success model: five-fold cross-validation "
                    "on 2023–25 only."), note="The specification with the lowest pooled log-loss was chosen before 2026 was scored."))
    pc3, pc2 = D.pop_time_choice.loc["pop time to third"], D.pop_time_choice.loc["pop time to second"]
    rows = [["Pop time in the steal-of-third decision model", "Attempts", "Deviance", "β per 0.1 s (SE)"],
            ["To third (used)", f"{int(pc3.n):,}", f"{pc3.deviance:.1f}", f"{pc3.beta:+.3f} ({pc3.se:.3f})"],
            ["To second", f"{int(pc2.n):,}", f"{pc2.deviance:.1f}", f"{pc2.beta:+.3f} ({pc2.se:.3f})"]]
    st.append(table(rows, [3.0, 0.9, 0.9, 1.3], caption=("C3", "Which pop time to use for steals of third."),
                    note=f"Same attempts (those with both measures) and the same number of parameters, so the lower deviance fits better: "
                         f"pop time to third by {pc2.deviance - pc3.deviance:.1f}."))
    rows = [["How the count enters (decision model)", "2nd: log-loss", "2nd: AUROC", "3rd: log-loss", "3rd: AUROC", "Pooled log-loss", "Chosen"]]
    for spec in IQ.DEC_SPECS:
        r2 = D.decision_cross_validation[(D.decision_cross_validation.spec == spec) & (D.decision_cross_validation.base == "2B")].iloc[0]; r3 = D.decision_cross_validation[(D.decision_cross_validation.spec == spec) & (D.decision_cross_validation.base == "3B")].iloc[0]
        rows.append([spec, f"{r2.log_loss:.4f}", f"{r2.auroc:.4f}", f"{r3.log_loss:.4f}", f"{r3.auroc:.4f}", f"{r2.pooled_log_loss:.4f}",
                     "yes" if r2.chosen else ""])
    st.append(table(rows, [2.0, 0.75, 0.75, 0.75, 0.75, 0.85, 0.6], caption=("C4", "How the count enters the decision model: five-fold "
                    "cross-validation on 2023–25 only.")))
    C = D.success_by_count[D.success_by_count.season == "2023-26"]
    rows = [["Count", "Attempts", "Share", "Stolen", "Caught", "Success (95% CI)"]] + [
        [r["count"], f"{r.attempts:,}", f"{r.share:.1%}", f"{r.sb:,}", f"{r.cs:,}", f"{r.success:.1%} ({r.lo:.1%}–{r.hi:.1%})"]
        for _, r in C.iterrows()]
    st.append(table(rows, [0.8, 0.9, 0.8, 0.8, 0.8, 1.7], caption=("C5", "Steals of second by the count before the pitch, 2023–26."),
                    note="Every tracked attempt with a known count; Wilson intervals. No 3-2 steal of second came with two outs."))

    timed = {s: ((d.qa == "PASS").sum(), len(d)) for s, d in D.delivery_by_season.items()}
    T = D.jump_tests.set_index(["test", "item"])
    st += [para("Appendix D. Delivery time from video", H1),
           para("Section 3.5 describes the measurement. Coverage by season: " + "; ".join(f"{s}: {k:,} of {n:,} ({k / n:.0%})" for s, (k, n) in timed.items()) + ". "
                "Splitting ground gained into the runner's jump speed and the pitcher's time shows the runner supplies about "
                f"{100 * T.loc[('decomposition', 'runner jump speed share of log ground-gained variance'), 'value']:.0f}% of the "
                "variance in ground gained; jump speed is a stable runner trait (split-half reliability "
                f"{T.loc[('split_half_reliability', 'runner jump speed'), 'value']:.2f}). The timing offset between Statcast's first "
                f"move and the video's lift-off is {T.loc[('setup', 'first-move to lift-off offset delta (s)'), 'value']:+.3f} s, "
                f"statistically zero. Pitchers' random intercepts in the decision model partly reflect their measured delivery "
                f"times (r = {D.pitcher_time_r[0]:+.2f} for the {D.pitcher_time_r[1]} pitchers with ten or more timed clips: slower "
                "deliveries are easier to run on); the rest is the hold, the pickoff move and noise."),
           para("Appendix E. Reproduce", H1),
           para("From the repository root: <font face='Courier'>python3 1-Data-Ingestion/ingest.py meta</font> (the per-season tables), "
                "<font face='Courier'>python3 2-Data-Analysis/stealiq.py decisioncv decide success recal counts pitchloc popchoice "
                "paperfigs</font> (models, the forward test, the count and pitch studies and figures, about 15 minutes), "
                "<font face='Courier'>python3 2-Data-Analysis/"
                "stealiq.py glmmcheck</font> (Table C1, up to an hour), and <font face='Courier'>python3 2-Data-Analysis/build_paper.py</font> (this paper, "
                "the figure discussion and CATALOG.md). Results and figures for this paper are in <i>results/1-Paper-GLMM</i> and "
                "<i>figures/1-Paper-GLMM</i>.")]
    return st


# ── the companion: one page per figure, with BLUF and XYZ bullets ─────────────────────────────────────────────────
def discussion(D):
    st = [Spacer(1, 10), para("StealIQ: When to Steal — figure by figure", TITLE),
          para("A discussion section for the paper, one figure per page, numbered as in the paper. Each figure has its bottom line "
               "(BLUF) and three bullets in Google's XYZ form: what is now true (X), the evidence that shows it (Y) and how it was "
               "shown (Z), followed by what a front office does with it.", SUB)]
    for f in findings(D):
        path = fig_path(f["fig"]); w_, h = ImageReader(str(path)).getSize()
        width = min(WIDTH, 5.4 * w_ / h)                  # tall figures shrink so the bullets stay on the page
        st += [para(f"Figure {f['n']}. {f['title']}", H1), Image(str(path), width=width * inch, height=width * inch * h / w_), Spacer(1, 6),
               para(f"<b>BLUF.</b> {f['bluf']}")]
        st += bullets([f"<b>X — what is true.</b> {f['x']}", f"<b>Y — the evidence.</b> {f['y']}", f"<b>Z — how it was shown.</b> {f['z']}",
                       f"<b>Front office.</b> {f['use']}"])
        st.append(PageBreak())
    return st[:-1]                                         # no blank page after the last figure


def build():
    D = Data()

    def footer(c, doc):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(MUTED)
        c.drawString(1.0 * inch, 0.55 * inch, "StealIQ: When to Steal"); c.drawRightString(7.5 * inch, 0.55 * inch, str(doc.page))
        c.restoreState()
    for out, story, title in [(PAPER, paper(D), "StealIQ: When to Steal"), (DISCUSSION, discussion(D), "StealIQ: figure by figure")]:
        SimpleDocTemplate(str(out), pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.85 * inch,
                          bottomMargin=0.85 * inch, title=title, author="StealIQ").build(story, onFirstPage=footer, onLaterPages=footer)
        print(f"wrote {out}")


if __name__ == "__main__":
    build()
    import build_catalog
    build_catalog.main()
