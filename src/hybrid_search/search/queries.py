from __future__ import annotations

from hybrid_search.language import lexical_field
from hybrid_search.types import Language


def _source_filter() -> dict:
    return {"excludes": ["embedding", "text_ja", "text_en"]}


def _lexical_clause(query: str, lang: Language, candidate_ids: list[str] | None) -> dict:
    match = {"match": {lexical_field(lang): {"query": query}}}
    if not candidate_ids:
        return match
    return {"bool": {"must": [match], "filter": [{"ids": {"values": candidate_ids}}]}}


def _knn_clause(
    vector: list[float],
    k: int,
    ef_search: int,
    candidate_ids: list[str] | None,
) -> dict:
    knn_body: dict = {
        "vector": vector,
        "k": k,
        "method_parameters": {"ef_search": ef_search},
    }
    if candidate_ids:
        knn_body["filter"] = {"ids": {"values": candidate_ids}}
    return {"knn": {"embedding": knn_body}}


def build_bm25_body(
    query: str, lang: Language, depth: int, candidate_ids: list[str] | None
) -> dict:
    return {
        "size": depth,
        "_source": _source_filter(),
        "query": _lexical_clause(query, lang, candidate_ids),
    }


def build_vector_body(
    vector: list[float],
    depth: int,
    ef_search: int,
    candidate_ids: list[str] | None,
) -> dict:
    return {
        "size": depth,
        "_source": _source_filter(),
        "query": _knn_clause(vector, depth, ef_search, candidate_ids),
    }


def build_hybrid_body(
    query: str,
    lang: Language,
    vector: list[float],
    depth: int,
    ef_search: int,
    candidate_ids: list[str] | None,
) -> dict:
    """Hybrid query body. Rank fusion is the search pipeline, not this JSON."""
    return {
        "size": depth,
        "_source": _source_filter(),
        "query": {
            "hybrid": {
                "pagination_depth": depth,
                "queries": [
                    _lexical_clause(query, lang, candidate_ids),
                    _knn_clause(vector, depth, ef_search, candidate_ids),
                ],
            }
        },
    }
