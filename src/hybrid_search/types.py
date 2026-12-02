from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Language = Literal["ja", "en"]
SearchMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    lang: Language


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    lang: Language


@dataclass
class EvalDataset:
    """One retrieval problem.

    `qrels` maps query id to document id to a positive gain. Unjudged documents
    are absent and count as gain 0. `candidates`, when set, restricts each
    query to that id list (JQaRA's official 100-passage pool, or MIRACL's
    judged passages).
    """

    name: str
    documents: list[Document]
    queries: list[Query]
    qrels: dict[str, dict[str, int]]
    note: str
    candidates: dict[str, list[str]] | None = None
    stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    title: str
    text: str
    lang: str


@dataclass(frozen=True)
class SearchResponse:
    hits: list[SearchHit]
    lang: str
    mode: str
    elapsed_ms: float
    engine_took_ms: int
