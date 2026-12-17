#!/usr/bin/env python3
"""
literature.py — the numbers behind LITERATURE.md: published stolen-base models set against this project's data.

  1. Powers, Ramani, Hahn & Schaefer (2026, arXiv 2601.15608 v2) refit on our steals of second, 2023-26, with their
     filters and centring (github.com/jfhahn2/pickoff-game-theory, wrangle_data.R and estimate_runner_outcome_model.R):
     runner on first only, no 3-2 two-out counts, runners with 3+ attempts; lead - 10, sprint speed - 27, arm - 80;
     season factor; random intercepts for runner, pitcher and catcher. Then the same model + ground gained by release.
  2. Both fit on 2023-25 and scored on the paper's 2026 forward-test attempts (player effects for returning players),
     next to the rows of paper_forward_test_all_models.csv, as AUROC and deviance explained (1 - log-loss / league-rate log-loss).
  3. Every model's weights in log-odds per SD of each input on our steals of second.
  4. Their Figure 5 (right panel) rebuilt: each runner's sprint speed against his combined effect (speed weight x speed
     + his random effect) from the refit in 1, with the R-squared by how many attempts the runner has. Writes
     public_powers_runner_effects.csv and Fig_public_powers_runner_effects.png.

Usage:  python3 literature.py        (~3 minutes; prints 1-4, writes only the two files of 4)
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
import paper as P
from core import baseline_rows, res_path, fig_path

YEARS = ["y2024", "y2025", "y2026"]
SPECS = {"Powers spec (lead, speed, arm)": ["lead_c", "speed_c", "arm_c"],
         "+ ground gained": ["lead_c", "speed_c", "arm_c", "gain_c"]}


def powers_rows(base):
    a = P.success_rows(base)
    a = a[a.arm.notna()].copy()
    a["lead_c"], a["speed_c"], a["arm_c"], a["gain_c"] = a.lead_raw - 10, a.speed_raw - 27, a.arm - 80, a.gain_raw - 10
    for s in (2024, 2025, 2026):
        a[f"y{s}"] = (a.season == s).astype(float)
    return a


def powers_filters(a):
    auto = (a.balls_raw == 3) & (a.strikes_raw == 2) & (a.outs_when_up == 2)
    a = a[a.on_2b.isna() & a.on_3b.isna() & ~auto]
    return a[a.groupby("runner_id").y.transform("size") >= 3].reset_index(drop=True)


def fit(a, terms):
    X, codes, lev = P.design(a, terms)
    return P.GLMM(X, codes, a.y.values).fit(), lev


def main():
    t0 = time.time()
    a = powers_filters(powers_rows("2B")); fits, models = {}, {}
    print(f"1. Steals of second after Powers' filters: {len(a):,} (success {a.y.mean():.3f})")
    for name, terms in SPECS.items():
        m, lev = fit(a, YEARS + terms); models[name] = m, lev; fits[name] = dict(zip(["intercept"] + YEARS + terms, m.beta))
        print(f"   {name}: " + ", ".join(f"{t} {b:+.3f} (SE {s:.3f})" for t, b, s in zip(["intercept"] + YEARS + terms, m.beta, m.se)
                                        if t not in YEARS) + " | SD runner/pitcher/catcher " + "/".join(f"{s:.3f}" for s in m.sigma))

    F = pd.read_csv(res_path("paper_forward_test_all_models.csv")).set_index("model"); ll0 = F.loc["League success rate", "log_loss"]
    scored = []
    for base in ["2B", "3B"]:
        b = powers_rows(base); tr, te = b[b.season <= 2025], b[b.season == 2026].copy()
        for name, terms in SPECS.items():
            m, lev = fit(tr, terms); Xte, cte, _ = P.design(te, terms, lev)
            te[name] = m.predict(Xte, cte)
        scored.append(te)
    C = pd.concat(scored); C = C[C.catcher_pop_2b.notna()]           # arm already required: the paper's common rows
    print(f"2. Forward test, {len(C):,} attempts of 2026 (AUROC, deviance explained)")
    for name in SPECS:
        p = np.clip(C[name].values, 1e-6, 1 - 1e-6)
        print(f"   {name} GLMM, new: {roc_auc_score(C.y, p):.4f}, {1 - log_loss(C.y, p) / ll0:.3f}")
    for model, r in F.iterrows():
        print(f"   {model}: {r.auroc:.4f}, {1 - r.log_loss / ll0:.3f}")

    s2 = P.success_rows("2B")
    sd = dict(lead=s2.lead_raw.std(), speed=s2.speed_raw.std(), arm=s2.arm.std(), pop=(s2.pop_raw / 10).std(),
              gain=s2.gain_raw.std(), jump=baseline_rows().jump_speed.std())
    D = pd.read_csv(res_path("paper_decision_fixed_effects.csv")); D = D[(D.base == "2B") & (D.model == "decision")].set_index("term").beta
    S = pd.read_csv(res_path("paper_success_fixed_effects.csv")); S = S[S.base == "2B"].set_index("term").beta
    PW, PG = fits["Powers spec (lead, speed, arm)"], fits["+ ground gained"]
    W = {"Powers et al. v2 (published)": dict(lead=0.14, speed=0.18, arm=-0.06),
         "Powers spec, refit here": dict(lead=PW["lead_c"], speed=PW["speed_c"], arm=PW["arm_c"]),
         "Pitcher's Dilemma generic (published)": dict(lead=0.2356, speed=0.2047, pop=1.5094, jump=0.4583),
         "Whitney-Epstein et al. 2025 (published)": dict(lead=0.0769, speed=0.0770, pop=5.2134),
         "StealIQ decision GLMM": dict(lead=D["lead"], speed=D["speed"], pop=10 * D["pop"]),
         "Powers spec + ground gained": dict(lead=PG["lead_c"], speed=PG["speed_c"], arm=PG["arm_c"], gain=PG["gain_c"]),
         "StealIQ success GLMM": dict(lead=S["lead"], speed=S["speed"], pop=10 * S["pop"], gain=S["gain"])}
    T = pd.DataFrame({k: {i: v * sd[i] for i, v in w.items()} for k, w in W.items()}).T.reindex(columns=list(sd))
    print("3. SDs on our steals of second: " + ", ".join(f"{k} {v:.3f}" for k, v in sd.items()))
    print("   log-odds per SD (per-unit weight x our SD; pop per second, so the SD is in seconds):")
    print(T.round(2).to_string())
    runner_effects(a, *models["Powers spec (lead, speed, arm)"])
    print(f"done in {time.time() - t0:.0f} s")


def runner_effects(a, m, lev):
    """Powers et al.'s Figure 5 on our data. A runner's combined effect is the speed weight times his sprint speed (centred
    on the runners' average) plus his random effect, which the model shrinks toward zero when he has few attempts. So the
    R-squared against speed is high for runners the model knows little about and falls as attempts grow."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    terms = YEARS + SPECS["Powers spec (lead, speed, arm)"]
    b_speed, sigma_runner = m.beta[1 + terms.index("speed_c")], np.exp(m.logsig[0])   # runner block is first in P.GROUPS
    R = a.groupby("runner_id").agg(speed=("speed_raw", "mean"), attempts=("y", "size"), safe=("y", "mean")).loc[lev["runner_id"]]
    R["own_effect"] = sigma_runner * m.v[:m.sizes[0]]
    R["combined_effect"] = b_speed * (R.speed - R.speed.mean()) + R.own_effect
    r2 = lambda d: np.corrcoef(d.speed, d.combined_effect)[0, 1] ** 2
    r_attempt = np.corrcoef(a.speed_raw, a.y)[0, 1]
    print(f"4. Figure 5 rebuilt: {len(R)} runners, R-squared {r2(R):.2f} (Powers: 0.84); per attempt r(speed, safe) {r_attempt:.3f}")
    print(f"   spread of runners' own effects {R.own_effect.std():.3f} against the model's {sigma_runner:.3f} (shrinkage)")
    for lo, hi in [(3, 9), (10, 29), (30, 10**6)]:
        d = R[R.attempts.between(lo, hi)]
        print(f"   runners with {lo}{'+' if hi > 999 else f'-{hi}'} attempts: {len(d)}, own-effect spread {d.own_effect.std():.3f}, R-squared {r2(d):.2f}")
    R.round(4).to_csv(res_path("public_powers_runner_effects.csv"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=170)
    ax[0].scatter(R.speed, R.combined_effect, s=14, alpha=.55, color="#2A78D6", lw=0)
    ax[0].set(title="Runner Effects on Our Data, 2023-26", xlabel="Sprint speed (ft/s)", ylabel="Effect on log-odds of a stolen base")
    ax[0].text(.03, .95, f"{len(R)} runners\nR² = {r2(R):.2f} (Powers et al.: 0.84)", transform=ax[0].transAxes, va="top")
    tenths = a.groupby(pd.qcut(a.speed_raw, 10), observed=True).agg(speed=("speed_raw", "mean"), safe=("y", "mean"))
    jitter = np.random.default_rng(0).uniform(-.08, .08, len(a))
    ax[1].scatter(a.speed_raw, a.y + jitter, s=3, alpha=.08, color="#888888", lw=0)
    ax[1].plot(tenths.speed, tenths.safe, "o-", color="#EB6834")
    ax[1].set(title="Same Data, One Dot per Attempt", xlabel="Sprint speed (ft/s)", ylabel="Safe (1) or out (0)", yticks=[0, .25, .5, .75, 1])
    ax[1].text(.03, .62, f"{len(a):,} attempts\nr = {r_attempt:.2f}\norange: share safe\nin each tenth of speed", transform=ax[1].transAxes, va="top")
    for x in ax:
        x.grid(alpha=.25); x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(fig_path("Fig_public_powers_runner_effects.png")); plt.close(fig)


if __name__ == "__main__":
    main()
