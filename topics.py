"""Diachronic topic modeling for the CCQ corpus (RQ1 / methods 4.3).

Fits gensim LDA models over a range of topic counts K, selects K by
coherence (c_v, with u_mass as a robustness check), refits the final
model at the chosen K, and exports:

  topics_sweep.csv            K x metric sweep table (also JSON)
  topics_coherence.png        coherence-vs-K plot
  lda_model.gensim            final LDA model
  theta.pkl                   doc-topic matrix (n_kept x K, aligned to corpus order)
  topic_terms.csv             top-N terms per topic with weights
  doc_topics.csv              per-doc dominant topic + full proportions + metadata
  annual_topic_prevalence.csv     year x K topic prevalence (feeds life-cycles/turnover)
  era_topic_prevalence.csv        era x K topic prevalence

Notes on design:
  - The manuscript specifies "STM/LDA, K by coherence". R/STM is not
    installed on this machine, so we use LDA (gensim, fully deterministic
    with a fixed random_state) as the topic model of record.
  - Alignment: bow.pkl, corpus_bigrams.pkl and the kept rows of
    ccq_preprocessed.csv share the same row order (see preprocess.py).
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from gensim import matutils
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from scipy import sparse

RANDOM_SEED = 42
PREPROCESSED = Path(__file__).parent / "preprocessed"
DEFAULT_OUTDIR = PREPROCESSED

TOP_N = 20
PASSES_SWEEP = 20
PASSES_FINAL = 100
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)


def load_corpus(outdir: Path):
    """Load BOW, dictionary, bigram token lists and metadata in aligned order.

    Returns (bow, corpus, dictionary, bigrams, meta) where `bow` is the CSR
    matrix and `corpus` is a re-iterable gensim Sparse2Corpus view of the same
    data (required by LdaModel/CoherenceModel).
    """
    with open(outdir / "bow.pkl", "rb") as f:
        bow = pickle.load(f)
    dictionary = Dictionary.load(str(outdir / "dictionary.gensim"))
    with open(outdir / "corpus_bigrams.pkl", "rb") as f:
        bigrams = pickle.load(f)
    meta = pd.read_csv(outdir / "ccq_preprocessed.csv", encoding="utf-8-sig")
    meta = meta[meta["kept"]].reset_index(drop=True)

    assert len(bigrams) == bow.shape[0] == len(meta), (
        "Alignment mismatch between corpus, BOW and metadata.")
    assert isinstance(bow, sparse.csr_matrix)
    corpus = matutils.Sparse2Corpus(bow, documents_columns=False)
    return bow, corpus, dictionary, bigrams, meta


def sweep_coherence(corpus, dictionary, bigrams, ks, outdir: Path, top_n=TOP_N):
    """Fit LDA at each K and return a table of coherence / perplexity metrics.

    Resumes from topics_sweep.csv if present (K values already computed are
    skipped), so the sweep can be interrupted and continued.
    """
    path = outdir / "topics_sweep.csv"
    rows = []
    if path.exists():
        rows = pd.read_csv(path).to_dict("records")
    done = {r["K"] for r in rows}
    for k in ks:
        if k in done:
            print(f"  K={k:>3}  (already computed, skipping)")
            continue
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=RANDOM_SEED,
            passes=PASSES_SWEEP,
            iterations=100,
        )
        cm_cv = CoherenceModel(
            model=model, texts=bigrams, dictionary=dictionary,
            coherence="c_v", topn=top_n, processes=N_WORKERS,
        )
        cm_um = CoherenceModel(
            model=model, corpus=corpus, dictionary=dictionary,
            coherence="u_mass", topn=top_n, processes=N_WORKERS,
        )
        c_v = cm_cv.get_coherence()
        u_mass = cm_um.get_coherence()
        pp = model.log_perplexity(corpus)
        rows.append({"K": int(k), "c_v": float(c_v), "u_mass": float(u_mass),
                     "log_perplexity": float(pp)})
        print(f"  K={k:>3}  c_v={c_v:.3f}  u_mass={u_mass:.3f}  "
              f"log_ppx={pp:.1f}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)

    sweep = pd.DataFrame(rows)
    sweep.to_json(outdir / "topics_sweep.json", orient="records", indent=2)
    return sweep


def choose_k(sweep: pd.DataFrame) -> int:
    """Select K. Use max c_v; tie-break toward the higher K only if within
    2% of the max (a smoother, more interpretable solution)."""
    best = sweep.loc[sweep["c_v"].idxmax()]
    k_max, cv_max = int(best["K"]), float(best["c_v"])
    candidates = sweep.loc[sweep["c_v"] >= 0.98 * cv_max, "K"]
    k_choice = int(candidates.max())
    print(f"\n  c_v max at K={k_max} ({cv_max:.3f}); chosen K={k_choice} "
          f"(largest K within 2% of max).")
    return k_choice


def plot_sweep(sweep: pd.DataFrame, chosen_k: int, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(sweep["K"], sweep["c_v"], "o-", color="#2c7fb8", label="c_v coherence")
    ax1.axvline(chosen_k, color="#d95f0e", ls="--", lw=1.2,
                label=f"chosen K={chosen_k}")
    ax1.set_xlabel("Number of topics (K)")
    ax1.set_ylabel("c_v coherence", color="#2c7fb8")
    ax1.tick_params(axis="y", labelcolor="#2c7fb8")

    ax2 = ax1.twinx()
    ax2.plot(sweep["K"], sweep["u_mass"], "s-", color="#31a354", alpha=0.7,
             label="u_mass coherence")
    ax2.set_ylabel("u_mass coherence", color="#31a354")
    ax2.tick_params(axis="y", labelcolor="#31a354")

    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "topics_coherence.png", dpi=150)
    plt.close(fig)


def fit_final(corpus, dictionary, k, outdir: Path):
    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=RANDOM_SEED,
        passes=PASSES_FINAL,
        iterations=200,
    )
    model.save(str(outdir / "lda_model.gensim"))
    print(f"  Final model K={k} saved (log_perplexity="
          f"{model.log_perplexity(corpus):.1f}).")
    return model


def build_topic_terms(model, dictionary, top_n=TOP_N):
    """Return DataFrame of top terms per topic."""
    rows = []
    for t in range(model.num_topics):
        for term, weight in model.show_topic(t, topn=top_n):
            rows.append({"topic": t, "term": term, "weight": float(weight)})
    return pd.DataFrame(rows)


def export_doc_and_prevalence(model, corpus, meta, outdir: Path):
    """Doc-topic proportions, dominant topic, and annual/era prevalence."""
    n = len(meta)
    k = model.num_topics
    theta = np.zeros((n, k))
    for i, probs in enumerate(model.get_document_topics(corpus, minimum_probability=0.0)):
        for t, p in probs:
            theta[i, t] = p
    with open(outdir / "theta.pkl", "wb") as f:
        pickle.dump(theta, f)

    dom = np.argmax(theta, axis=1)
    dom_share = theta[np.arange(n), dom]

    doc_topics = meta.copy()
    for t in range(k):
        doc_topics[f"t{t}"] = theta[:, t]
    doc_topics["dominant_topic"] = dom
    doc_topics["dominant_share"] = dom_share
    doc_topics.to_csv(outdir / "doc_topics.csv", index=False, encoding="utf-8-sig")

    year_prev = (pd.DataFrame(theta, index=meta["Year"].astype(int))
                 .groupby(level=0).mean())
    year_prev.index.name = "Year"
    year_prev.to_csv(outdir / "annual_topic_prevalence.csv", encoding="utf-8-sig")

    era_prev = (pd.DataFrame(theta, index=meta["Era"])
                .groupby(level=0).mean())
    era_prev.index.name = "Era"
    era_prev.to_csv(outdir / "era_topic_prevalence.csv", encoding="utf-8-sig")

    print(f"  Theta {theta.shape} saved; dominant-topic coverage "
          f"mean={dom_share.mean():.3f}.")
    return doc_topics


def main():
    ap = argparse.ArgumentParser(description="LDA topic modeling for CCQ corpus.")
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                    help="Preprocessed/analysis output directory.")
    ap.add_argument("--k", type=int, default=None,
                    help="Skip the sweep and fit directly at this K.")
    ap.add_argument("--min-k", type=int, default=5)
    ap.add_argument("--max-k", type=int, default=40)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()

    outdir = args.outdir
    bow, corpus, dictionary, bigrams, meta = load_corpus(outdir)
    print(f"Corpus: {bow.shape[0]} docs x {bow.shape[1]} vocab.")

    if args.k:
        k = args.k
        print(f"Fitting final model directly at K={k} ...")
    else:
        ks = list(range(args.min_k, args.max_k + 1, args.step))
        print(f"Coherence sweep over K in {ks} ...")
        sweep = sweep_coherence(corpus, dictionary, bigrams, ks, outdir=outdir)
        k = choose_k(sweep)
        plot_sweep(sweep, k, outdir)

    model = fit_final(corpus, dictionary, k, outdir)

    terms = build_topic_terms(model, dictionary)
    terms.to_csv(outdir / "topic_terms.csv", index=False, encoding="utf-8-sig")

    doc_topics = export_doc_and_prevalence(model, corpus, meta, outdir)

    report = {
        "chosen_k": int(k),
        "n_docs": int(bow.shape[0]),
        "topics": []
    }
    for t in range(k):
        words = doc_topics.groupby("dominant_topic").size()
        share = words.get(t, 0) / len(doc_topics)
        top = ", ".join(f"{term}:{w:.3f}"
                        for term, w in model.show_topic(t, topn=10))
        report["topics"].append({"topic": t, "doc_share": round(float(share), 4),
                                 "top_terms": top})
    with open(outdir / "topics_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n==================== TOPIC REPORT ====================")
    for t in report["topics"]:
        print(f"  T{t['topic']:>2} ({t['doc_share']*100:5.1f}%)  {t['top_terms']}")


if __name__ == "__main__":
    main()
