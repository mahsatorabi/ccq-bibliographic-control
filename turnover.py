"""Topic turnover around code transitions (RQ3 / methods 4.4).

Tests whether the annual topic mix of CCQ shifts abruptly at the three
code-transition boundaries -- FRBR (1998), RDA (2010), entity/BIBFRAME
(2016) -- or accretes smoothly.

Metrics:
  * flux_t     Jensen-Shannon divergence between consecutive annual topic
               mixes (JSD(mix_t, mix_{t+1})). Boundary fluxes are the
               JSDs spanning 1997->98, 2009->10, 2015->16.
  * window JSD JSD between the 5-year mean mix before and after a year.
               Observed at each transition year; compared against a
               permutation null of 1000 random non-transition centres.
  * cumulative JSD from the 1981-85 baseline, showing the shape of change
               (steps at transitions = punctuated; smooth ramp = accretive).

Verdict: transitions are "punctuated" if (a) boundary flux significantly
exceeds non-boundary flux (Mann-Whitney U) AND (b) the transition-window
JSD exceeds the permutation null at p<0.05.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu

PREPROCESSED = Path(__file__).parent / "preprocessed"
TRANSITIONS = {1998: "FRBR", 2010: "RDA", 2016: "entity"}
WINDOW = 5
N_NULL = 1000
RANDOM_SEED = 42


def jsd(a, b):
    """Jensen-Shannon distance in [0, 1]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a /= a.sum()
    b /= b.sum()
    return float(jensenshannon(a, b))


def mix_table():
    ann = pd.read_csv(PREPROCESSED / "annual_topic_prevalence.csv")
    topic_cols = [c for c in ann.columns if str(c).isdigit()]
    ann = ann.sort_values("Year").reset_index(drop=True)
    mix = ann[topic_cols].values.astype(float)
    mix /= mix.sum(axis=1, keepdims=True)
    return ann["Year"].astype(int).values, mix, topic_cols


def main():
    years, mix, tcols = mix_table()
    k = mix.shape[1]
    print(f"Topic-mix turnover, {years.min()}-{years.max()}, K={k}.")

    # --- year-over-year flux ------------------------------------------------
    flux = np.array([jsd(mix[i], mix[i + 1]) for i in range(len(years) - 1)])
    flux_years = years[:-1]  # flux[t] connects years[t] -> years[t+1]

    boundary_mask = np.isin(flux_years, [t - 1 for t in TRANSITIONS])
    bflux = flux[boundary_mask]
    nflux = flux[~boundary_mask]
    u, p_mw = mannwhitneyu(bflux, nflux, alternative="greater")
    d_mean = (bflux.mean() - nflux.mean()) / nflux.std(ddof=1)

    # --- transition-window JSD vs permutation null --------------------------
    yr = years
    centre_min, centre_max = int(yr.min()) + WINDOW, int(yr.max()) - WINDOW
    candidates = [c for c in range(centre_min, centre_max + 1)
                  if c not in TRANSITIONS]
    rng = np.random.RandomState(RANDOM_SEED)
    null = []
    for _ in range(N_NULL):
        c = int(rng.choice(candidates))
        pre = mix[(yr >= c - WINDOW + 1) & (yr <= c)]
        post = mix[(yr > c) & (yr <= c + WINDOW)]
        null.append(jsd(pre.mean(axis=0), post.mean(axis=0)))
    null = np.array(null)

    print("\n== Annual flux (JSD year-over-year) ==")
    print(f"  mean boundary flux : {bflux.mean():.4f}  "
          f"(n={len(bflux)}, fluxes at {[t-1 for t in TRANSITIONS]})")
    print(f"  mean other flux    : {nflux.mean():.4f}  (n={len(nflux)})")
    print(f"  Mann-Whitney U p   : {p_mw:.4f}  Cohen's d = {d_mean:+.3f}")
    top = np.argsort(flux)[::-1][:5]
    print("  top-5 flux years   : "
          + ", ".join(f"{flux_years[i]}->{flux_years[i]+1} ({flux[i]:.3f})"
                      for i in top))

    print("\n== Transition windows (5-yr pre/post, vs permutation null) ==")
    window_rows = []
    for t, label in TRANSITIONS.items():
        pre = mix[(yr >= t - WINDOW + 1) & (yr <= t)]
        post = mix[(yr > t) & (yr <= t + WINDOW)]
        obs = jsd(pre.mean(axis=0), post.mean(axis=0))
        p_emp = (1 + (null >= obs).sum()) / (1 + len(null))
        window_rows.append({"transition_year": t, "code": label,
                            "window_jsd": round(obs, 4),
                            "perm_p": round(p_emp, 4),
                            "null_mean": round(float(null.mean()), 4),
                            "null_p95": round(float(np.quantile(null, 0.95)), 4)})
        print(f"  {label:<12} ({t})  JSD={obs:.4f}  perm-p={p_emp:.4f}  "
              f"null 95th pct={np.quantile(null, 0.95):.4f}")

    # --- cumulative divergence from 1981-85 baseline -----------------------
    base = mix[:WINDOW].mean(axis=0)
    cum = np.array([jsd(base, mix[i]) for i in range(len(years))])
    cum_pd = pd.DataFrame({"Year": years, "cumulative_jsd_from_baseline": cum})
    cum_pd.to_csv(PREPROCESSED / "turnover_cumulative.csv",
                  index=False, encoding="utf-8-sig")

    # --- topic-level movers across each transition --------------------------
    print("\n== Largest topic shifts per transition (mean prevalence delta) ==")
    mover_rows = []
    for t, label in TRANSITIONS.items():
        pre = mix[(yr >= t - WINDOW + 1) & (yr <= t)].mean(axis=0)
        post = mix[(yr > t) & (yr <= t + WINDOW)].mean(axis=0)
        delta = post - pre
        for i in np.argsort(np.abs(delta))[::-1][:3]:
            mover_rows.append({
                "transition_year": t, "code": label, "topic": int(tcols[i]),
                "delta_prevalence": round(float(delta[i]), 4),
                "pre": round(float(pre[i]), 4), "post": round(float(post[i]), 4),
            })
            print(f"  {label:<12}  T{tcols[i]}  {delta[i]:+.4f} "
                  f"({pre[i]:.3f} -> {post[i]:.3f})")
    pd.DataFrame(window_rows).to_csv(
        PREPROCESSED / "turnover_transitions.csv", index=False,
        encoding="utf-8-sig")
    pd.DataFrame(mover_rows).to_csv(
        PREPROCESSED / "turnover_topic_movers.csv", index=False,
        encoding="utf-8-sig")

    # --- verdict --------------------------------------------------------------
    punctuated = p_mw < 0.05 and all(w["perm_p"] < 0.05 for w in window_rows)
    verdict = ("punctuated" if punctuated else
               ("mixed" if p_mw < 0.05 else "accretive"))
    print(f"\n== VERDICT ==\n"
          f"  Boundary flux vs other flux: p={p_mw:.4f}\n"
          f"  All transition windows beat null: "
          f"{all(w['perm_p'] < 0.05 for w in window_rows)}\n"
          f"  Overall: topic-mix change is {verdict} around code transitions.")
    with open(PREPROCESSED / "turnover_verdict.txt", "w", encoding="utf-8") as f:
        f.write(f"transition_flux_p={p_mw:.4f}\n"
                f"window_perm_ps={[w['perm_p'] for w in window_rows]}\n"
                f"verdict={verdict}\n")

    # --- figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7),
                                   gridspec_kw={"height_ratios": [2, 1]})
    for t in range(k):
        ax1.plot(years, mix[:, t], lw=1.5, label=f"T{t}")
    for ty, lab in TRANSITIONS.items():
        ax1.axvline(ty, color="#d95f0e", ls="--", lw=1.4, alpha=0.8)
        ax1.text(ty, 1.01, lab, ha="center", fontsize=9, color="#d95f0e")
    ax1.set_ylabel("topic mix (mean theta)")
    ax1.set_title("Topic mix by year (dashed: code transitions)")
    ax1.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax1.grid(alpha=0.3)
    ax1.set_xlim(years.min(), years.max())

    colors = ["#d95f0e" if b else "#9ecae1" for b in boundary_mask]
    ax2.bar(flux_years, flux, color=colors, width=1)
    for ty in TRANSITIONS:
        ax2.axvline(ty, color="#d95f0e", ls="--", lw=1.2, alpha=0.8)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("year-over-year JSD flux")
    ax2.set_title("Topic-mix flux (orange bars span code transitions)")
    ax2.grid(alpha=0.3)
    ax2.set_xlim(years.min(), years.max())

    fig.tight_layout()
    fig.savefig(PREPROCESSED / "turnover_plot.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved turnover_transitions.csv, turnover_topic_movers.csv, "
          f"turnover_cumulative.csv, turnover_verdict.txt, turnover_plot.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
