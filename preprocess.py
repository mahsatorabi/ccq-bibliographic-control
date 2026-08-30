"""Preprocessing pipeline for the CCQ (Cataloging & Classification Quarterly) corpus.

Loads the Scopus export (data.csv), cleans and normalizes the text fields,
builds a lemmatized, bigram-augmented, bag-of-words ready corpus for
diachronic topic modeling (LDA/STM) and keeps full cleaned text for
embedding-based conceptual-drift analyses.

Outputs (written to --outdir, default ./preprocessed):
  ccq_preprocessed.csv   one row per paper + tokens + clean_text
  corpus_tokens.pkl      list of token lists (lemmatized, no bigrams)
  corpus_bigrams.pkl     list of token lists (bigram-augmented)
  bow.pkl                sparse bag-of-words matrix
  dictionary.gensim      gensim Dictionary
  preprocessing_report.json
"""

import argparse
import html
import json
import pickle
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import spacy
from gensim.corpora import Dictionary
from gensim.models import Phrases
from gensim.models.phrases import Phraser
from scipy.sparse import csr_matrix

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

DEFAULT_DATA_PATH = Path(__file__).parent / "data.csv"
DEFAULT_OUTDIR = Path(__file__).parent / "preprocessed"

NO_ABSTRACT_MARKERS = ["[no abstract available]", "no abstract available", "n/a"]

KEEP_POS = {"NOUN", "PROPN", "ADJ", "VERB"}

# Obvious OCR/scanner typos present in the Scopus export.
TYPO_MAP = {
    "suthority": "authority",
    "atalog": "catalog",
    "abstarct": "abstract",
    "usercreated": "user_created",
    "machinereadable": "machine_readable",
    "relatedwork": "related_work",
}

ACRONYMS = {
    "aacr2", "rda", "frbr", "frad", "frbroo", "bibframe", "marc", "marc21",
    "usmarc", "unimarc", "lccn", "lccs", "lcsh", "lcs", "ddc", "oclc",
    "isbn", "issn", "doi", "uri", "url", "html", "xml", "json", "sql",
    "owl", "rdf", "rdfs", "skos", "sparql", "z3950", "mads", "mods",
    "dublin", "dc", "ltg", "isbd", "frbr", "ccq", "lcs", "ltf",
}

ACADEMIC_STOPWORDS = set("""
    abstract abstractly abstracts aim aimed aiming aims analysis analyses
    analyze analyzed analyzes analyzing approach approaches assess assessed
    article articles author authors available background based behind
    call calls case cases chapter chapters context contexts currently
    data dataset datasets describe described describes describing design
    designed designed designed designs develop developed developing development
    developments different discussed discusses discussing discussion discussions
    document documents effect effects example examples examine examined
    examines examining explore explored explores exploring field fields
    findings first focus focused focuses
    focusing former found four general generally group groups high higher
    however including include includes included indeed identify identified
    identifies identifying important important important includes including
    increase increased increases increasing indicate indicated indicates
    indicating insight insights introduce introduced introduces introducing
    introduction investigate investigated investigates investigating investigation
    investigations journal journals large last less main make makes making
    many may might model models much new now number numbers overall
    paper papers part parts particular particularly present presented
    presenting presents previous prior provide provided provides providing
    purpose purposes recent recently regard regarding related relating
    relatively relevant research result results role roles several should
    show showed showing shows significant significantly similar small
    specific study studying studies such suggest suggested suggesting
    suggests survey surveyed surveying surveys take taken takes taking
    tend tends three though throughout thus today together toward towards
    traditional two typically understand understanding use used useful
    uses using various way ways well whether within without work worked
    working works would years year
""".split())

MIN_TOKENS_PER_DOC = 5          # drop docs shorter than this (post BOW filter)
NO_BELOW = 5                    # drop tokens occurring in fewer than N docs
NO_ABOVE = 0.50                 # drop tokens occurring in more than 50% of docs
KEEP_N = 50_000                 # cap vocabulary size
BIGRAM_MIN_COUNT = 5
BIGRAM_THRESHOLD = 10.0
RANDOM_SEED = 42


# ----------------------------------------------------------------------------
# Text cleaning
# ----------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"(?:https?://|www\.|ftp://)\S+", re.IGNORECASE)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_COPYRIGHT_RE = re.compile(r"\bc\s?20\d{2}\b|\u00a9\s?20\d{2}\b", re.IGNORECASE)
# Everything from the first copyright/footer marker onward is boilerplate.
_FOOTER_TRUNC_RE = re.compile(
    r"\u00a9.*$"
    r"|copyright\s+(?:\(c\)\s*)?by the haworth press.*$"
    r"|copyright\s+taylor\s+&?\s*francis.*$"
    r"|by the haworth press.*$",
    re.IGNORECASE | re.DOTALL,
)
# Publisher / document-delivery boilerplate that precedes the copyright mark.
_PUBLISHER_BOILERPLATE_RE = re.compile(
    r"\barticle\s*copies[^.]*?1-800[\w-]*"
    r"|(?:article|arricle|articl)[^.]*?haworth[\s-]*document[\s-]*delivery[\s-]*service[^.]*?(?:1-800[\w-]*)?"
    r"|1-800[\w-]*"
    r"|getinfo@[a-z0-9.\s]*?com"
    r"|e[- ]?mail\s*address(?:es)?\s*:?\s*<[^>]*>"
    r"|e[- ]?mail\s*address(?:es)?\s*:?"
    r"|website\s*:?\s*<[^>]*>"
    r"|website\s*:?"
    r"|published with license by taylor &? (?:francis|and francis) group,?\s*(?:llc\.?|ltd\.?|inc\.?)?"
    r"|the author\(s\)\.?"
    r"|all rights reserved\.?"
    r"|\bcopyright\b"
    r"|[\[\]]",
    re.IGNORECASE,
)
_PAGE_RANGE_RE = re.compile(r"\bpp\.?\s?\d+[-\u2013]\d+\b|\bp\.\s?\d+\b")
_NON_TOKEN_RE = re.compile(r"[^\w\s-]|_")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LEADING_TRAIL_RE = re.compile(r"^[\s\-.,;:!?()\[\]{}<>'\"`~&*#@|/\\+=\u2019\u201c\u201d]+|[\s\-.,;:!?()\[\]{}<>'\"`~&*#@|/\\+=\u2019\u201c\u201d]+$")


def normalize_unicode(text: str) -> str:
    """NFKC normalize: folds curly quotes/dashes to ASCII, ligatures, etc."""
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFKC", text)


def clean_text(text: str) -> str:
    """Domain-aware text cleaning producing a single normalized line."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if text.lower().strip() in NO_ABSTRACT_MARKERS:
        return ""
    text = html.unescape(text)
    text = normalize_unicode(text)
    text = re.sub(r"\babstarct\b", "abstract", text, flags=re.IGNORECASE)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _DOI_RE.sub(" ", text)
    # Truncate publisher footers at the first copyright/footer marker.
    # Must run BEFORE _COPYRIGHT_RE, which would destroy the © anchor.
    text = _FOOTER_TRUNC_RE.sub(" ", text)
    text = _PUBLISHER_BOILERPLATE_RE.sub(" ", text)
    text = _COPYRIGHT_RE.sub(" ", text)
    text = _PAGE_RANGE_RE.sub(" ", text)
    # Remove any bracket remnants left by the email/website rules.
    text = _HTML_TAG_RE.sub(" ", text)
    text = _LEADING_TRAIL_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


# ----------------------------------------------------------------------------
# Tokenization / lemmatization (spaCy)
# ----------------------------------------------------------------------------

class LemmaTokenizer:
    """Lemmatize + filter a batch of cleaned texts with spaCy."""

    def __init__(self, nlp: spacy.language.Language, keep_pos: set, extra_stopwords: set):
        self.nlp = nlp
        self.keep_pos = keep_pos
        self.stopwords = nlp.Defaults.stop_words | extra_stopwords

    def _is_keepable(self, tok) -> bool:
        if tok.is_stop or tok.is_punct or tok.is_space:
            return False
        text = tok.text
        if text in self.stopwords:
            return False
        # keep words and hyphenated compounds; keep digits only if part of an acronym-ish token
        if not re.fullmatch(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text):
            return False
        if text.isdigit():
            return False
        if len(text) < 2 and text not in ACRONYMS:
            return False
        # single letters that are not meaningful acronyms
        if len(text) == 1 and text not in ACRONYMS:
            return False
        if text in ACRONYMS:
            return True
        if tok.pos_ not in self.keep_pos:
            return False
        lemma = tok.lemma_.strip()
        if not lemma or lemma in self.stopwords or lemma.isdigit():
            return False
        return True

    def transform(self, docs):
        """Yield list of tokens per doc."""
        for doc in self.nlp.pipe(docs, batch_size=64, n_process=1):
            tokens = []
            for tok in doc:
                if not self._is_keepable(tok):
                    continue
                token = tok.lemma_.lower()
                if tok.text in ACRONYMS:
                    token = tok.text.lower()
                elif token in TYPO_MAP:
                    token = TYPO_MAP[token]
                tokens.append(token)
            yield tokens


def build_phraser(token_lists, min_count: int, threshold: float):
    """Build and apply a bigram Phraser (gensim Phrases), applied twice."""
    phrases = Phrases(token_lists, min_count=min_count, threshold=threshold)
    phraser = Phraser(phrases)
    bigram = [phraser[doc] for doc in token_lists]
    phrases2 = Phrases(bigram, min_count=min_count, threshold=threshold)
    phraser2 = Phraser(phrases2)
    bigram2 = [phraser2[doc] for doc in bigram]
    return bigram2


# ----------------------------------------------------------------------------
# Metadata engineering
# ----------------------------------------------------------------------------

def era_of(year: int) -> str:
    if year <= 1997:
        return "pre-FRBR"
    if year <= 2009:
        return "FRBR"
    if year <= 2015:
        return "RDA"
    return "entity"


def decade_of(year: int) -> str:
    return f"{year // 10 * 10}s"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df = df.drop_duplicates(subset=["EID"], keep="first").copy()
    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Preprocess CCQ Scopus corpus for topic modeling.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to Scopus CSV export.")
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output directory.")
    ap.add_argument("--limit", type=int, default=None, help="Process only first N rows (for testing).")
    ap.add_argument("--keep-pos", action="store_true",
                    help="Keep the default POS filter (NOUN/PROPN/ADJ/VERB).")
    ap.add_argument("--no-bigrams", action="store_true", help="Skip bigram construction.")
    args = ap.parse_args()

    rng = np.random.RandomState(RANDOM_SEED)
    args.outdir.mkdir(parents=True, exist_ok=True)

    # --- load ---------------------------------------------------------------
    df = load_data(args.data)
    if args.limit:
        df = df.head(args.limit).copy()

    # --- metadata cleanup ---------------------------------------------------
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["Cited by"] = pd.to_numeric(df["Cited by"], errors="coerce").fillna(0).astype(int)
    df["Doc Type"] = df["Document Type"].str.strip()
    df["Decade"] = df["Year"].apply(decade_of)
    df["Era"] = df["Year"].apply(lambda y: era_of(int(y)) if pd.notna(y) else "unknown")
    df["LogCited"] = np.log1p(df["Cited by"])

    # --- corpus construction ------------------------------------------------
    def build_corpus_text(row) -> str:
        parts = []
        if isinstance(row["Title"], str) and row["Title"].strip():
            parts.append(clean_text(row["Title"]))
        if isinstance(row["Abstract"], str) and row["Abstract"].strip():
            parts.append(clean_text(row["Abstract"]))
        if isinstance(row["Author Keywords"], str) and row["Author Keywords"].strip():
            kw = row["Author Keywords"].replace(";", " ").replace("|", " ")
            parts.append(clean_text(kw))
        return " ".join(p for p in parts if p)

    df["raw_text"] = df.apply(build_corpus_text, axis=1)
    df["HasAbstract"] = ~df["Abstract"].fillna("").str.lower().str.strip().isin(NO_ABSTRACT_MARKERS)
    df["HasKeywords"] = df["Author Keywords"].notna() & df["Author Keywords"].str.strip().ne("")

    # --- tokenize -----------------------------------------------------------
    print("[1/5] Loading spaCy model ...")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    tokenizer = LemmaTokenizer(nlp, keep_pos=KEEP_POS, extra_stopwords=ACADEMIC_STOPWORDS)

    print(f"[2/5] Tokenizing {len(df)} documents ...")
    token_lists = list(tokenizer.transform(df["raw_text"].tolist()))

    # --- bigrams ------------------------------------------------------------
    if args.no_bigrams:
        bigram_lists = [list(t) for t in token_lists]
    else:
        print("[3/5] Building bigrams ...")
        bigram_lists = build_phraser(token_lists, BIGRAM_MIN_COUNT, BIGRAM_THRESHOLD)

    # --- dictionary / BOW ---------------------------------------------------
    print("[4/5] Building dictionary and BOW ...")
    dictionary = Dictionary(bigram_lists)
    vocab_raw = len(dictionary)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=KEEP_N)
    dictionary.compactify()

    valid = []
    bow_rows, bow_cols, bow_vals = [], [], []
    kept_doc_ids = []
    for i, doc in enumerate(bigram_lists):
        bow = dictionary.doc2bow(doc)
        n_tokens = sum(cnt for _, cnt in bow)
        if n_tokens < MIN_TOKENS_PER_DOC:
            continue
        kept_doc_ids.append(i)
        for col, val in bow:
            bow_rows.append(len(kept_doc_ids) - 1)
            bow_cols.append(col)
            bow_vals.append(val)
        valid.append(doc)

    bow = csr_matrix((bow_vals, (bow_rows, bow_cols)),
                     shape=(len(kept_doc_ids), len(dictionary)),
                     dtype=np.float64)

    # --- assemble output dataframe ------------------------------------------
    out = df.copy()
    out["kept"] = False
    out.loc[df.index[kept_doc_ids], "kept"] = True
    out.loc[df.index[kept_doc_ids], "n_tokens"] = [len(d) for d in valid]
    out.loc[df.index[kept_doc_ids], "tokens"] = [" ".join(d) for d in valid]
    out["clean_text"] = out["raw_text"]
    out.loc[~out["kept"], "n_tokens"] = 0
    out.loc[~out["kept"], "tokens"] = ""

    cols = [
        "EID", "Title", "Year", "Decade", "Era", "Doc Type", "Cited by",
        "LogCited", "HasAbstract", "HasKeywords", "kept", "n_tokens", "tokens",
        "clean_text", "DOI", "Authors", "Affiliations",
    ]
    out = out[[c for c in cols if c in out.columns]]

    print(f"[5/5] Saving outputs to {args.outdir} ...")
    out.to_csv(args.outdir / "ccq_preprocessed.csv", index=False, encoding="utf-8-sig")
    with open(args.outdir / "corpus_tokens.pkl", "wb") as f:
        pickle.dump([list(t) for t in token_lists], f)
    with open(args.outdir / "corpus_bigrams.pkl", "wb") as f:
        pickle.dump(valid, f)
    with open(args.outdir / "bow.pkl", "wb") as f:
        pickle.dump(bow, f)
    dictionary.save(str(args.outdir / "dictionary.gensim"))

    # --- report ---------------------------------------------------------------
    vocab_size = len(dictionary)
    token_counter = Counter(t for doc in valid for t in doc)
    report = {
        "n_input_rows": len(df),
        "n_docs_kept": len(valid),
        "n_docs_dropped": len(df) - len(valid),
        "n_docs_with_abstract": int(out["HasAbstract"].sum()),
        "n_docs_with_keywords": int(out["HasKeywords"].sum()),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "n_tokens_total": int(sum(len(d) for d in valid)),
        "mean_tokens_per_doc": round(float(np.mean([len(d) for d in valid])), 2),
        "median_tokens_per_doc": int(np.median([len(d) for d in valid])),
        "vocab_size_raw": vocab_raw,
        "vocab_size_filtered": vocab_size,
        "n_bigrams_in_vocab": int(sum(1 for t in dictionary.token2id if "_" in t)),
        "docs_per_decade": out["Decade"].value_counts().sort_index().to_dict(),
        "docs_per_era": out["Era"].value_counts().to_dict(),
        "top30_tokens": token_counter.most_common(30),
    }
    with open(args.outdir / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n==================== PREPROCESSING REPORT ====================")
    print(f"  Input rows            : {report['n_input_rows']}")
    print(f"  Docs kept / dropped   : {report['n_docs_kept']} / {report['n_docs_dropped']}")
    print(f"  Year range            : {report['year_min']}-{report['year_max']}")
    print(f"  With abstract         : {report['n_docs_with_abstract']}")
    print(f"  With author keywords  : {report['n_docs_with_keywords']}")
    print(f"  Tokens total / mean   : {report['n_tokens_total']} / {report['mean_tokens_per_doc']}")
    print(f"  Vocab (raw -> filtered): {report['vocab_size_raw']} -> {report['vocab_size_filtered']} ({report['n_bigrams_in_vocab']} bigrams)")
    print("  Docs per era          : " + ", ".join(f"{k}={v}" for k, v in report["docs_per_era"].items()))
    print("  Docs per decade       : " + ", ".join(f"{k}={v}" for k, v in report["docs_per_decade"].items()))
    print("  Top 30 tokens:")
    for tok, cnt in report["top30_tokens"]:
        print(f"    {tok:<28} {cnt}")
    print("==============================================================\n")


if __name__ == "__main__":
    main()
