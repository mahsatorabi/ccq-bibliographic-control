"""Citation impact model (RQ4b / methods 4.7).

Predicts a paper's citation impact (log citations) from its topic mix,
textual signals and structural features using gradient boosting (XGBoost),
then explains the predictions with SHAP to identify which topics and
language features maximize impact.

Model A (primary):    LogCited ~ topic mix + textual + structural, with Year
                      as a control for citation age.
Model B (sensitivity):LogCited residualized on Year first; topic effects are
                      then age-adjusted directly.

Outputs:
  citations_report.json   CV metrics + SHAP global importance + topic ranking
  citations_shap.png      SHAP beeswarm + bar plots
  citations_permutation.json (optional feature importances)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

PREPROCESSED = Path(__file__).parent / "preprocessed"
DATA_CSV = Path(__file__).parent / "data.csv"
K_TOPICS = 9
N_FOLDS = 5
RANDOM_SEED = 42


def load_features():
    df = pd.read_csv(PREPROCESSED / "doc_topics.csv", encoding="utf-8-sig")
    raw = pd.read_csv(DATA_CSV, encoding="utf-8-sig", low_memory=False)
    kw = raw[["EID", "Author Keywords"]].drop_duplicates("EID")
    df = df.merge(kw, on="EID", how="left")

    def count_sep(s):
        s = str(s)
        return 0 if not s.strip() else len(s.split(";"))

    df["n_authors"] = df["Authors"].fillna("").apply(count_sep)
    df["n_affiliations"] = df["Affiliations"].fillna("").apply(count_sep)
    df["n_keywords"] = df["Author Keywords"].fillna("").apply(count_sep)
    df["n_chars"] = df["clean_text"].fillna("").str.len()
    df["ttr"] = df["tokens"].fillna("").apply(
        lambda s: (len(set(s.split())) / len(s.split())) if s.split() else 0)

    topic_cols = [f"t{i}" for i in range(K_TOPICS)]
    structural = ["Year", "n_tokens", "n_chars", "ttr", "n_authors",
                  "n_affiliations", "n_keywords"]
    df = pd.get_dummies(df, columns=["Doc Type"], prefix="type")
    type_cols = [c for c in df.columns if c.startswith("type_")]
    feats = topic_cols + structural + type_cols
    df["LogCited"] = df["LogCited"].fillna(0.0)
    return df, topic_cols, structural, type_cols, feats


def cv_eval(X, y, feats, year=None, residualize=False):
    """5-fold CV of XGBoost on log-citations; returns metrics + out-of-fold preds."""
    Xf = X[feats].copy()
    yv = y.values
    if residualize:
        c = np.polyfit(year.values, yv, 1)
        yv = yv - (c[0] * year.values + c[1])
    kf = KFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    r2s, rmses, oof = [], [], np.zeros(len(yv))
    for tr, te in kf.split(Xf):
        model = xgb.XGBRegressor(n_estimators=400, max_depth=3,
                                 learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, random_state=RANDOM_SEED,
                                 eval_metric="rmse", verbosity=0)
        model.fit(Xf.iloc[tr], yv[tr])
        p = model.predict(Xf.iloc[te])
        oof[te] = p
        r2s.append(r2_score(yv[te], p))
        rmses.append(np.sqrt(mean_squared_error(yv[te], p)))
    rho = spearmanr(yv, oof).statistic
    return np.mean(r2s), np.mean(rmses), rho, model


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df, topic_cols, structural, type_cols, feats = load_features()
    print(f"Citation model on {len(df)} papers; {len(feats)} features.")

    y = df["LogCited"]
    print("\n== Model A: LogCited ~ all features (Year as control) ==")
    r2a, rmse_a, rho_a, _ = cv_eval(df, y, feats, residualize=False)
    print(f"  R2={r2a:.3f}  RMSE(log)={rmse_a:.3f}  Spearman={rho_a:.3f}")

    print("\n== Model B: age-residualized LogCited (Year removed) ==")
    feats_b = [f for f in feats if f != "Year"]
    r2b, rmse_b, rho_b, _ = cv_eval(df, y, feats_b, year=df["Year"],
                                    residualize=True)
    print(f"  R2={r2b:.3f}  RMSE(log)={rmse_b:.3f}  Spearman={rho_b:.3f}")

    # --- final model + SHAP (Model A, full data) ---------------------------
    Xf = df[feats].copy()
    model = xgb.XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=RANDOM_SEED, eval_metric="rmse",
                             verbosity=0)
    model.fit(Xf, y)
    model.save_model(str(PREPROCESSED / "citation_model.json"))

    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xf)

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    print("\n== SHAP global importance (top 15) ==")
    for i in order[:15]:
        print(f"  {Xf.columns[i]:<22} {mean_abs[i]:.4f}")

    topic_impact = pd.DataFrame({
        "topic": topic_cols,
        "mean_shap": np.abs(sv[:, :K_TOPICS]).mean(axis=0),
        "mean_shap_signed": sv[:, :K_TOPICS].mean(axis=0),
    }).sort_values("mean_shap", ascending=False)
    print("\n== Topic impact on citations (SHAP, controlling for covariates) ==")
    print(topic_impact.to_string(index=False))

    rho_topic = {t: round(float(spearmanr(df[t], y).statistic), 4)
                 for t in topic_cols}
    print("\n== Raw Spearman correlation topic prevalence ~ LogCited ==")
    print({k: v for k, v in sorted(rho_topic.items(), key=lambda x: -x[1])})

    # --- figure: SHAP beeswarm + bar ----------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8.5, 6))
    shap.summary_plot(sv, Xf, show=False, max_display=14)
    plt.tight_layout()
    plt.savefig(PREPROCESSED / "citations_shap_beeswarm.png", dpi=150)
    plt.close()
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, Xf, plot_type="bar", show=False, max_display=14)
    plt.tight_layout()
    plt.savefig(PREPROCESSED / "citations_shap_bar.png", dpi=150)
    plt.close()

    report = {
        "n_papers": int(len(df)),
        "n_features": int(len(feats)),
        "model_a": {"r2": round(float(r2a), 4), "rmse": round(float(rmse_a), 4),
                    "spearman": round(float(rho_a), 4)},
        "model_b_age_residualized": {"r2": round(float(r2b), 4),
                                     "rmse": round(float(rmse_b), 4),
                                     "spearman": round(float(rho_b), 4)},
        "shap_global_importance": {Xf.columns[i]: round(float(mean_abs[i]), 4)
                                   for i in order},
        "topic_impact": topic_impact.to_dict("records"),
        "topic_raw_spearman": rho_topic,
    }
    with open(PREPROCESSED / "citations_report.json", "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved citation_model.json, citations_report.json, "
          "citations_shap_beeswarm.png, citations_shap_bar.png")


if __name__ == "__main__":
    main()
