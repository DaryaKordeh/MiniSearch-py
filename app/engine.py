"""A small search engine: inverted index with TF-IDF and BM25 ranking."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

TOKEN_PATTERN = re.compile(r"[^\W_]+")
DIACRITICS = re.compile("[\u064b-\u065f\u0670]")
# Unify Arabic and Persian letter forms, and drop the zero-width non-joiner.
CHAR_MAP = str.maketrans({"ي": "ی", "ك": "ک", "\u200c": None})
STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to "
    "what with و در به از که را با این آن است برای".split()
)


def tokenize(text: str) -> list[str]:
    """Normalize English/Persian text and split it into searchable terms."""
    text = DIACRITICS.sub("", text.lower().translate(CHAR_MAP))
    return [token for token in TOKEN_PATTERN.findall(text) if token not in STOPWORDS]


@dataclass(frozen=True)
class Document:
    id: int
    title: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float
    term_scores: dict[str, float]  # how much each query term added to the score


class SearchEngine:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: dict[int, Document] = {}
        self._index: defaultdict[str, dict[int, int]] = defaultdict(dict)
        self._lengths: dict[int, int] = {}

    def add(self, document: Document) -> None:
        if document.id in self.documents:
            raise ValueError(f"Duplicate document id: {document.id}")
        counts = Counter(tokenize(f"{document.title} {document.text}"))
        self.documents[document.id] = document
        self._lengths[document.id] = sum(counts.values())
        for term, frequency in counts.items():
            self._index[term][document.id] = frequency

    def search(self, query: str, method: str = "bm25", top_k: int = 5) -> list[SearchResult]:
        scorers = {"bm25": self._bm25, "tfidf": self._tfidf}
        if method not in scorers:
            raise ValueError(f"Unknown ranking method: {method}")

        # Only terms that exist in the index can contribute to a score.
        terms = Counter(t for t in tokenize(query) if t in self._index)
        if not terms:
            return []

        contributions = scorers[method](terms)
        results = [
            SearchResult(self.documents[doc_id], sum(parts.values()), parts)
            for doc_id, parts in contributions.items()
        ]
        results.sort(key=lambda r: (-r.score, r.document.id))
        return results[:top_k]

    def _bm25(self, terms: Counter) -> dict[int, dict[str, float]]:
        total = len(self.documents)
        average_length = sum(self._lengths.values()) / total
        scores: defaultdict[int, dict[str, float]] = defaultdict(dict)

        for term in terms:
            postings = self._index[term]
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, tf in postings.items():
                length_norm = 1 - self.b + self.b * self._lengths[doc_id] / average_length
                scores[doc_id][term] = idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        return scores

    def _tfidf(self, terms: Counter) -> dict[int, dict[str, float]]:
        """Cosine similarity between TF-IDF vectors of the query and documents."""
        total = len(self.documents)
        idf = {
            term: math.log((1 + total) / (1 + len(postings))) + 1
            for term, postings in self._index.items()
        }
        squared_norms: defaultdict[int, float] = defaultdict(float)
        for term, postings in self._index.items():
            for doc_id, tf in postings.items():
                squared_norms[doc_id] += (tf * idf[term]) ** 2

        query_weights = {term: count * idf[term] for term, count in terms.items()}
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        scores: defaultdict[int, dict[str, float]] = defaultdict(dict)

        for term, query_weight in query_weights.items():
            for doc_id, tf in self._index[term].items():
                norm = query_norm * math.sqrt(squared_norms[doc_id])
                scores[doc_id][term] = query_weight * tf * idf[term] / norm
        return scores
