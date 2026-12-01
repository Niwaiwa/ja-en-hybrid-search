from __future__ import annotations

from hybrid_search.tokens import tokens
from hybrid_search.types import SearchHit


class OverlapReranker:
    """Lexical-overlap stand-in used when the cross-encoder is not downloaded.

    The score is a count of query token hits in the document, divided by
    sqrt(|query tokens|). It only checks that the rerank stage reorders the
    hybrid list. It is not bge-reranker-v2-m3.
    """

    provider = "overlap"
    name = "overlap"

    def rerank(self, query: str, hits: list[SearchHit], depth: int) -> list[SearchHit]:
        if depth <= 0 or not hits:
            return list(hits)
        head = list(hits[:depth])
        tail = list(hits[depth:])
        query_tokens = tokens(query)
        query_set = set(query_tokens)
        denom = len(query_set) ** 0.5 or 1.0
        scored: list[SearchHit] = []
        for hit in head:
            doc_tokens = tokens(f"{hit.title}\n{hit.text}")
            overlap = sum(1 for tok in doc_tokens if tok in query_set)
            scored.append(
                SearchHit(
                    doc_id=hit.doc_id,
                    score=overlap / denom,
                    title=hit.title,
                    text=hit.text,
                    lang=hit.lang,
                )
            )
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored + tail
