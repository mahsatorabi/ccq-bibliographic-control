"""Conceptual drift of core concepts (methods 4.5).

Measures how the *usage context* of core bibliographic concepts changed
across the four eras using a Hamilton-style shared-context co-occurrence
model (robust at our corpus size, where per-era word2vec would be too
sparse).

For each era we build a vocab x vocab co-occurrence matrix (window +/-5,
tokens already bigram-augmented), convert rows to positive-PMI context
distributions, and record the cosine similarity between each core term
and a fixed reference lexicon. Drift for a term = the mean absolute
change in these associations across the era sequence (pre-FRBR -> FRBR
-> RDA -> entity), plus the early-vs-late difference.

Outputs:
  conceptual_drift.csv      per core term: drift score + era association table
  conceptual_drift.json     machine-readable summary + per-era neighbors
  conceptual_drift.png      association curves for selected core terms
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PREPROCESSED = Path(__file__).parent / "preprocessed"
ERA_ORDER = ["pre-FRBR", "FRBR", "RDA", "entity"]
WINDOW = 5
VOCAB_SIZE = 800
MIN_ERA_COUNT = 3

CORE_TERMS = [
    "cataloging", "catalog", "metadata", "authority", "authority_control",
    "record", "bibliographic_record", "resource", "user", "classification",
    "subject_heading", "education", "rule", "map", "thesaurus", "linked_data",
    "digital", "online_catalog", "semantic_web", "library",
]

REFERENCES = [
    "digital", "online", "web", "link", "linked", "semantic", "automat",
    "electronic", "access", "standard", "quality", "cooperative", "web",
    "international", "workflow", "management", "model", "entity", "xml",
    "rdf", "marc", "rda", "frbr", "card", "machine", "network", "user",
    "open", "library", "research", "community",
]


def build_vocab(docs):
    counter = Counter(t for doc in docs for t in doc)
    return [w for w, _ in counter.most_common(VOCAB_SIZE)], counter


def cooccurrence_matrix(docs, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    mat = np.zeros((n, n))
    for doc in docs:
        for i, w in enumerate(doc):
            if w not in idx:
                continue
            wi = idx[w]
            lo, hi = max(0, i - WINDOW), min(len(doc), i + WINDOW + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                c = doc[j]
                if c in idx:
                    mat[wi, idx[c]] += 1
    return mat


def ppmi(mat):
    n = mat.sum()
    row_sum = mat.sum(axis=1, keepdims=True)
    col_sum = mat.sum(axis=0, keepdims=True)
    expected = row_sum * col_sum / n
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((mat + 1e-9) / (expected + 1e-9))
    pmi[np.isneginf(pmi)] = 0
    return np.maximum(pmi, 0.0)


def row_cos(mat, wi, ri):
    a, b = mat[wi], mat[ri]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(PREPROCESSED / "corpus_bigrams.pkl", "rb") as f:
        docs = pickle_load(f)
    meta = pd.read_csv(PREPROCESSED / "ccq_preprocessed.csv", encoding="utf-8-sig")
    meta = meta[meta["kept"]].reset_index(drop=True)
    assert len(docs) == len(meta)

    vocab, counter = build_vocab(docs)
    vset = set(vocab)

    core = [w for w in CORE_TERMS if w in vset and counter[w] >= MIN_ERA_COUNT]
    refs = [w for w in REFERENCES if w in vset and counter[w] >= MIN_ERA_COUNT]
    refs = sorted(set(refs + core))
    print(f"Vocab {len(vocab)}; core terms {len(core)}; references {len(refs)}.")

    # era-level co-occurrence
    era_matrices = {}
    for era in ERA_ORDER:
        mask = meta["Era"].values == era
        era_matrices[era] = ppmi(cooccurrence_matrix(
            [d for d, m in zip(docs, mask) if m], vocab))

    # per-term association tables
    assoc = {w: {} for w in core}
    for w in core:
        wi = vocab.index(w)
        for r in refs:
            if r == w:
                continue
            ri = vocab.index(r)
            assoc[w][r] = [row_cos(era_matrices[e], wi, ri) for e in ERA_ORDER]

    # drift scores
    rows = []
    for w in core:
        arr = np.array([assoc[w][r] for r in assoc[w]])
        seq = np.abs(np.diff(arr, axis=1)).mean(axis=1).mean()
        early_late = np.abs(arr[:, 0] - arr[:, -1]).mean()
        top_change = sorted(
            ((r, float(abs(assoc[w][r][-1] - assoc[w][r][0])))
             for r in assoc[w]),
            key=lambda x: -x[1])[:3]
        rows.append({
            "term": w,
            "seq_drift": round(float(seq), 4),
            "early_vs_late_drift": round(float(early_late), 4),
            "top_assoc_changes": "; ".join(f"{r} ({d:.3f})" for r, d in top_change),
        })
    drift = pd.DataFrame(rows).sort_values("early_vs_late_drift",
                                           ascending=False)
    drift.to_csv(PREPROCESSED / "conceptual_drift.csv", index=False,
                 encoding="utf-8-sig")
    print("\n==================== CONCEPTUAL DRIFT ====================")
    print(drift.to_string(index=False))

    # per-era top associations for the 6 most drifting terms
    neighbors = {}
    for w in drift.head(6)["term"]:
        wi = vocab.index(w)
        for era in ERA_ORDER:
            sims = []
            for r in refs:
                if r == w:
                    continue
                sims.append((r, row_cos(era_matrices[era], wi,
                                        vocab.index(r))))
            sims.sort(key=lambda x: -x[1])
            neighbors.setdefault(w, {})[era] = [
                f"{r} ({s:.2f})" for r, s in sims[:5]]
    print("\n== Nearest associations by era (top-drift terms) ==")
    for w, eras in neighbors.items():
        print(f"  {w}:")
        for e in ERA_ORDER:
            print(f"    {e:<9} " + " | ".join(eras[e]))

    # machine-readable summary
    assoc_export = {w: {r: assoc[w][r] for r in assoc[w]}
                    for w in core}
    with open(PREPROCESSED / "conceptual_drift.json", "w",
              encoding="utf-8") as f:
        json.dump({
            "vocab_size": len(vocab),
            "core_terms": core,
            "references": refs,
            "drift": rows,
            "era_order": ERA_ORDER,
            "associations": assoc_export,
            "neighbors": neighbors,
        }, f, indent=2, default=str)

    # figure: association curves for selected core terms
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panel = [("cataloging", ["digital", "online", "card", "machine", "link"]),
             ("metadata", ["standard", "element", "link", "xml", "quality"]),
             ("authority", ["control", "record", "quality", "cooperative",
                            "frbr"]),
             ("record", ["bibliographic", "electronic", "digital", "marc",
                         "rda"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    x = np.arange(len(ERA_ORDER))
    for ax, (term, sel) in zip(axes.ravel(), panel):
        if term not in assoc:
            continue
        for r in sel:
            if r in assoc[term]:
                ax.plot(x, assoc[term][r], "o-", lw=2, label=r)
        ax.set_xticks(x)
        ax.set_xticklabels(ERA_ORDER, rotation=30, ha="right")
        ax.set_title(f"Association of '{term}' with key references")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.0)
    fig.suptitle("Conceptual drift of core bibliographic concepts across eras",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PREPROCESSED / "conceptual_drift.png", dpi=150)
    plt.close(fig)
    print("\nSaved conceptual_drift.csv, conceptual_drift.json, "
          "conceptual_drift.png")


def pickle_load(f):
    import pickle
    return pickle.load(f)


if __name__ == "__main__":
    main()
