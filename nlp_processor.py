"""Natural Language Processing utilities using NLTK (100% offline-safe)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from nltk.stem import PorterStemmer
from nltk.tokenize import TreebankWordTokenizer

_TOKENIZER = TreebankWordTokenizer()
_STEMMER = PorterStemmer()

# Stopwords that do not carry SQL structural meaning.
# Words like 'from', 'by', 'in', 'all', 'and', 'or', 'not', 'between',
# 'above', 'below', 'each', 'per', 'top', 'first', 'more', 'less', 'than'
# are intentionally preserved because entity extraction relies on them.
_BASE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "please",
        "could",
        "would",
        "can",
        "you",
        "me",
        "my",
        "i",
        "we",
        "us",
        "tell",
        "give",
        "provide",
        "want",
        "need",
        "to",
        "of",
        "for",
        "that",
        "this",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "there",
        "are",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "database",
        "table",
        "records",
        "record",
        "rows",
        "row",
        "data",
        "entries",
        "entry",
    }
)

_RAW_SQL_PATTERN = re.compile(
    r"^\s*(?:SELECT\s+.+\s+FROM\b|INSERT\s+INTO\b|UPDATE\s+\w+\s+SET\b|DELETE\s+FROM\b|DROP\s+(?:TABLE|DATABASE|INDEX|VIEW)\b|ALTER\s+TABLE\b|CREATE\s+(?:TABLE|INDEX|VIEW)\b|PRAGMA\b|ATTACH\b|DETACH\b|VACUUM\b|REPLACE\s+INTO\b)",
    re.IGNORECASE,
)
_SQL_INJECTION_MARKER_PATTERN = re.compile(
    r"(?:;\s*(?:SELECT|DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|PRAGMA)\b|--|/\*|\*/|\bUNION\s+SELECT\b|\bOR\s+1\s*=\s*1\b)",
    re.IGNORECASE,
)


@dataclass
class ProcessedText:
    raw_text: str
    normalized_text: str
    tokens: list[str] = field(default_factory=list)
    lower_tokens: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    quoted_strings: list[str] = field(default_factory=list)
    looks_like_raw_sql: bool = False
    has_sql_injection_markers: bool = False


def normalize_text(text: str) -> str:
    """Normalize whitespace, smart quotes, and punctuation spacing."""
    if not text:
        return ""
    cleaned = text.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def stem_word(word: str) -> str:
    """Return the Porter stem of a lowercase word."""
    return _STEMMER.stem(word.lower())


def singularize(word: str) -> str:
    """Simple English singularization helper for table/column matching."""
    w = word.lower().strip()
    if len(w) <= 2:
        return w
    if w.endswith("ies") and len(w) > 3:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def process_query(text: str) -> ProcessedText:
    """Run the modular offline NLP pipeline on a user question."""
    normalized = normalize_text(text)
    if not normalized:
        return ProcessedText(raw_text=text, normalized_text="")

    quoted_strings = re.findall(r"""(['"])(.*?)\1""", normalized)
    extracted_quotes = [q[1] for q in quoted_strings]

    # Tokenize with NLTK's TreebankWordTokenizer (no external corpus required).
    raw_tokens = _TOKENIZER.tokenize(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        stripped = tok.strip(".,?!;:")
        if stripped:
            tokens.append(stripped)

    lower_tokens = [t.lower() for t in tokens]
    stems = [_STEMMER.stem(t) for t in lower_tokens]
    keywords = [t for t in lower_tokens if t not in _BASE_STOPWORDS and len(t) > 1]

    looks_like_raw_sql = bool(_RAW_SQL_PATTERN.search(normalized))
    has_injection = bool(_SQL_INJECTION_MARKER_PATTERN.search(normalized))

    return ProcessedText(
        raw_text=text,
        normalized_text=normalized,
        tokens=tokens,
        lower_tokens=lower_tokens,
        stems=stems,
        keywords=keywords,
        quoted_strings=extracted_quotes,
        looks_like_raw_sql=looks_like_raw_sql,
        has_sql_injection_markers=has_injection,
    )
