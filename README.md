# Forty-five years of bibliographic control: topics, conceptual drift, and impact in Cataloging & Classification Quarterly

Reproducible scripts and data for the computational study of the entire
*Cataloging & Classification Quarterly* (CCQ) archive (1981-2026).

The pipeline analyses how the field's discourse evolved across three major
bibliographic-control code transitions -- FRBR (1998), RDA (2010), and
BIBFRAME 2.0 / entity-based data (2016) -- using topic modelling, topic
life-cycle and turnover analysis, conceptual-drift analysis based on a
PPMI shared-context model, era/decade discourse classification, and a
gradient-boosting citation-impact model interpreted with SHAP.

## Repository structure

| File               | Purpose                                                        |
|--------------------|----------------------------------------------------------------|
| `data.csv`         | Scopus export of CCQ records (title, abstract, keywords, year, citations, DOI, ...) |
| `preprocess.py`    | Corpus cleaning, lemmatisation (spaCy), bigram building (gensim), dictionary/bow export |
| `topics.py`        | Diachronic LDA topic modelling with coherence-based model selection (RQ1) |
| `lifecycles.py`    | Topic life-cycle staging from era-mean prevalence (RQ2)        |
| `turnover.py`      | Topic-mix flux and windowed Jensen-Shannon distance around code transitions (RQ3) |
| `drift.py`         | Conceptual drift of core concepts via shared-context PPMI (RQ4) |
| `eraclassifier.py` | Era/decade discourse-distinctiveness classifier (RQ4a)         |
| `citations.py`     | Gradient-boosting (XGBoost) citation-impact model + TreeSHAP explanations (RQ4b) |

All scripts write their outputs into `./preprocessed`. All random factors
are seeded at 42.

## Data

`data.csv` is the Scopus bibliographic export used for the study
(exported 10 June 2026). Records are included regardless of language,
document type, or publication year; corpus composition and the four
analytical eras are documented in the manuscript (Tables 1-2).

## Requirements

- Python 3.11
- Install Python packages from `requirements.txt`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

- **XGBoost / OpenMP:** `xgboost` needs a system OpenMP runtime in addition to
  the Python package (for example, `libomp` via Homebrew on macOS, or a Visual
  C++ / OpenMP redistributable on Windows). Without it, `import xgboost` may fail
  even after a successful `pip install`.
- Data: `data.csv` in the repository root

## Pipeline

Run in order; each script depends on the outputs of the previous one:

```bash
python preprocess.py
python topics.py
python lifecycles.py
python turnover.py
python drift.py
python eraclassifier.py
python citations.py
```

## Archive

Public release: https://doi.org/10.5281/zenodo.23543365

## License

Reuse of the analysis scripts is permitted with attribution to the authors.
The underlying Scopus data remains subject to Elsevier's export terms of use.

## Related publication

Torabi, Sangari & Baghmohammad. *Forty-five years of bibliographic control:
topics, conceptual drift, and impact in Cataloging & Classification
Quarterly.* Forthcoming in *Cataloging & Classification Quarterly*.