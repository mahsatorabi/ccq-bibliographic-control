"""Topic life-cycles for the CCQ corpus (RQ2 / methods 4.4).

Classifies each LDA topic into a life-cycle stage -- emerging, maturing,
declining, revived, dead (or "transitional") -- using the four ERA means of
topic prevalence (pre-FRBR / FRBR / RDA / entity). Era means are robust to
the noisy thin-year annual estimates (e.g. 2026 has only 10 records); the
smoothed annual trajectory is retained for plotting.

Rule set (p0..p3 = prevalence in pre-FRBR, FRBR, RDA, entity eras;
applied in priority order):
  emerging    strictly rising across eras (p0<p1<p2<p3, p3 is the max)
              with growth factor p3/p0 >= 2.
  dead        peaked in the first two eras and collapsed to <15% of its
              peak, below where it started.
  revived     strong early presence (>40% of peak), a mid-career trough
              below half its peak, and a later recovery (>50% of peak).
  declining   current prevalence has fallen below 70% of its peak and is
              below the era-mean at the peak.
  maturing    current prevalence still holds >60% of its peak.
  transitional otherwise.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREPROCESSED = Path(__file__).parent / "preprocessed"
ERA_ORDER = ["pre-FRBR", "FRBR", "RDA", "entity"]
TRANSITION_YEARS = [1998, 2010, 2016]


def stage_of(p: np.ndarray) -> tuple:
    """Classify one topic's era-prevalence vector. Returns (stage, rationale)."""
    peak, peak_era = float(p.max()), int(p.argmax())
    p0, p1, p2, p3 = map(float, p)

    if peak <= 0:
        return "transitional", "never present"

    if p0 < p1 < p2 < p3 and p3 == peak and p3 / p0 >= 2.0:
        return "emerging", (f"rose {p0:.3f} -> {p3:.3f} "
                            f"({p3 / p0:.1f}x) across eras")

    if peak_era <= 1 and p3 < 0.15 * peak and p3 < p0:
        return "dead", f"peaked in {ERA_ORDER[peak_era]} era, collapsed to {p3:.3f}"

    mid_trough = min(float(p[1]), float(p[2]))
    if p0 > 0.4 * peak and mid_trough < 0.5 * peak and p3 > 0.5 * peak:
        return "revived", (f"early {p0:.3f}, trough {mid_trough:.3f}, "
                           f"recovered to {p3:.3f}")

    if p3 < 0.7 * peak and p3 < float(p[peak_era]):
        return "declining", f"peak {peak:.3f} in {ERA_ORDER[peak_era]}, now {p3:.3f}"

    if p3 > 0.6 * peak:
        return "maturing", f"sustained {p0:.3f} -> {p3:.3f} (peak {peak:.3f})"

    return "transitional", f"peak {peak:.3f}, early {p0:.3f}, late {p3:.3f}"


def main():
    outdir = PREPROCESSED
    ann = pd.read_csv(outdir / "annual_topic_prevalence.csv")
    era = pd.read_csv(outdir / "era_topic_prevalence.csv").set_index("Era")
    terms = pd.read_csv(outdir / "topic_terms.csv")
    years = ann["Year"].astype(int).values

    topic_cols = [c for c in ann.columns if str(c).isdigit()]
    k = len(topic_cols)

    label = {}
    for t in range(k):
        top = (terms[terms["topic"] == t]
               .sort_values("weight", ascending=False)
               .head(4)["term"].tolist())
        label[t] = " ".join(top)

    rows = []
    traj = pd.DataFrame({"Year": years})
    for t in topic_cols:
        s = pd.Series(ann[str(t)].values, index=range(len(years)))
        s = s.rolling(3, center=True, min_periods=1).mean()
        p = np.array([era.loc[e, str(t)] for e in ERA_ORDER])
        stage, why = stage_of(p)
        peak_year = int(years[s.idxmax()])
        rows.append({
            "topic": int(t),
            "label": label[int(t)],
            "stage": stage,
            "peak_year": peak_year,
            "peak_prevalence": round(float(s.max()), 4),
            **{f"era_{e}": round(float(era.loc[e, str(t)]), 4) for e in ERA_ORDER},
            "slope_per_yr": round(float(np.polyfit(years, s.values, 1)[0]), 5),
            "rationale": why,
        })
        traj[f"T{t}"] = s.values

    out = pd.DataFrame(rows).sort_values("stage", kind="stable")
    out.to_csv(outdir / "topic_lifecycles.csv", index=False, encoding="utf-8-sig")
    traj.to_csv(outdir / "topic_trajectories_smoothed.csv",
                index=False, encoding="utf-8-sig")

    print("==================== TOPIC LIFE-CYCLES ====================")
    for r in out.itertuples():
        print(f"  T{r.topic:>2} [{r.stage:>12}] peak {r.peak_year} "
              f"({r.peak_prevalence:.3f})  {r.label}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for t in range(k):
        ax = axes[t // 3, t % 3]
        ax.plot(years, ann[str(t)], color="#9ecae1", lw=0.8,
                label="raw annual prevalence")
        ax.plot(years, traj[f"T{t}"], color="#2c7fb8", lw=2,
                label="smoothed (3-yr)")
        for ty in TRANSITION_YEARS:
            ax.axvline(ty, color="#d95f0e", ls=":", lw=1, alpha=0.7)
        stage = out.loc[out["topic"] == t, "stage"].iloc[0]
        ax.set_title(f"T{t} ({stage})\n{label[t]}", fontsize=9)
        ax.grid(alpha=0.3)
        if t == 0:
            ax.legend(fontsize=8)
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    fig.suptitle("Topic life-cycles in Cataloging & Classification Quarterly, "
                 "1981-2026 (dotted lines: FRBR 1998, RDA 2010, entity 2016)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(outdir / "topic_lifecycles.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved topic_lifecycles.csv, topic_trajectories_smoothed.csv, "
          f"topic_lifecycles.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
