"""Era classifier: discourse distinctiveness (RQ4a / methods 4.6).

A classifier that predicts a paper's decade (primary) or era (secondary)
from its tokenized text. Cross-validated accuracy / macro-F1 above the
chance level quantifies how distinctive each period's discourse is --
high accuracy means era-bound discourse, near-chance accuracy means a
stable, accretive vocabulary.

  - Features: TF-IDF over the preprocessed bigram tokens (kept docs only).
  - Models:   LinearSVC (balanced) and MultinomialNB, 5-fold stratified CV.
  - Reports macro-F1 and balanced accuracy, per-class F1, a confusion
    matrix, and a permutation-based chance/null distribution (macro-F1).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

PREPROCESSED = Path(__file__).parent / "preprocessed"
N_FOLDS = 5
N_PERM = 100
RANDOM_SEED = 42


def build_data(target: str):
    meta = pd.read_csv(PREPROCESSED / "ccq_preprocessed.csv", encoding="utf-8-sig")
    meta = meta[meta["kept"]].reset_index(drop=True)
    X = meta["tokens"].astype(str).tolist()
    y = meta[target].astype(str).tolist()
    return X, y


def run_cv(X, y, model, classes):
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    accs, baccs, macro_f1s, per_class = [], [], [], []
    pred_agg, y_agg = [], []
    for tr, te in skf.split(X, y):
        tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                                lowercase=False, sublinear_tf=True,
                                min_df=2, max_df=0.95)
        Xtr = tfidf.fit_transform([X[i] for i in tr])
        Xte = tfidf.transform([X[i] for i in te])
        clf = model
        clf.fit(Xtr, np.array(y)[tr])
        pred = clf.predict(Xte)
        yte = np.array(y)[te]
        accs.append((pred == yte).mean())
        baccs.append(balanced_accuracy_score(yte, pred))
        macro_f1s.append(f1_score(yte, pred, labels=classes,
                                  average="macro", zero_division=0))
        per_class.append(
            f1_score(yte, pred, labels=classes, average=None, zero_division=0))
        pred_agg.extend(pred)
        y_agg.extend(yte)
    return (np.mean(accs), np.std(accs), np.mean(baccs), np.mean(macro_f1s),
            np.mean(per_class, axis=0), pred_agg, y_agg)


def permutation_null(X, y, classes, n=N_PERM):
    rng = np.random.RandomState(RANDOM_SEED)
    ys = np.array(y)
    nulls = []
    for _ in range(n):
        yperm = rng.permutation(ys)
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        f1s = []
        for tr, te in skf.split(X, yperm):
            tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                                    lowercase=False, sublinear_tf=True,
                                    min_df=2, max_df=0.95)
            Xtr = tfidf.fit_transform([X[i] for i in tr])
            Xte = tfidf.transform([X[i] for i in te])
            clf = LinearSVC(class_weight="balanced", max_iter=5000)
            clf.fit(Xtr, yperm[tr])
            yte = yperm[te]
            f1s.append(f1_score(yte, clf.predict(Xte), labels=classes,
                                average="macro", zero_division=0))
        nulls.append(np.mean(f1s))
    return np.array(nulls)


def run_analysis(target: str, title: str):
    X, y = build_data(target)
    classes = sorted(set(y))
    print(f"\n========== {title} (target: {target}) ==========")
    print(f"  n={len(y)}  classes={classes}  "
          f"distribution={dict(Counter(y))}")

    for name, model in [("LinearSVC", LinearSVC(class_weight="balanced",
                                                max_iter=5000)),
                        ("LogReg", LogisticRegression(max_iter=3000,
                                                      class_weight="balanced"))]:
        acc_m, acc_s, bacc, mf1, pclass, pred_agg, y_agg = run_cv(
            X, y, model, classes)
        chance = 1 / len(classes)
        print(f"\n  [{name}] acc={acc_m:.3f} (+/-{acc_s:.3f})  "
              f"balanced_acc={bacc:.3f}  macro-F1={mf1:.3f}  "
              f"(chance={chance:.2f})")
        for c, f in zip(classes, pclass):
            print(f"      {c:<8} F1={f:.3f}")

        if name == "LinearSVC":
            best = (name, acc_m, bacc, mf1, pclass, pred_agg, y_agg)

    # permutation null for the best model
    nulls = permutation_null(X, y, classes)
    p_emp = (1 + (nulls >= best[3]).sum()) / (1 + len(nulls))
    print(f"  Permutation null macro-F1: mean={nulls.mean():.3f} "
          f"p95={np.quantile(nulls, 0.95):.3f}  empirical p={p_emp:.4f}")

    # confusion matrix from aggregated test predictions
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap
    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    ConfusionMatrixDisplay.from_predictions(
        best[5], best[6], labels=classes, normalize="true", ax=ax,
        cmap="Blues", values_format=".2f")
    wrapped = textwrap.fill(
        f"Discourse distinctiveness: {title} (macro-F1={best[3]:.2f})",
        width=42,
    )
    ax.set_title(wrapped, fontsize=11, pad=10)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fname = f"classifier_{target}.png"
    fig.savefig(PREPROCESSED / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)

    report = {
        "target": target,
        "title": title,
        "n": int(len(y)),
        "classes": classes,
        "class_distribution": {k: v for k, v in Counter(y).items()},
        "chance_accuracy": round(1 / len(classes), 4),
        "model": best[0],
        "accuracy": round(float(best[1]), 4),
        "balanced_accuracy": round(float(best[2]), 4),
        "macro_f1": round(float(best[3]), 4),
        "permutation_null_mean": round(float(nulls.mean()), 4),
        "permutation_p": round(float(p_emp), 4),
        "per_class_f1": {c: round(float(f), 4)
                         for c, f in zip(classes, best[4])},
        "figure": fname,
    }
    with open(PREPROCESSED / f"classifier_{target}_report.json",
              "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run_analysis("Decade", "Decade classifier (discourse distinctiveness)")
    run_analysis("Era", "Era classifier (discourse distinctiveness)")


if __name__ == "__main__":
    main()
