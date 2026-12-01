from __future__ import annotations

import time
from typing import Protocol

from hybrid_search.config import SearchConfig
from hybrid_search.language import detect_lang
from hybrid_search.search.queries import build_bm25_body, build_hybrid_body, build_vector_body
from hybrid_search.types import SearchHit, SearchMode, SearchResponse


class Embedder(Protocol):
    def embed_queries(self, queries: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit], depth: int) -> list[SearchHit]: ...


class SearchBackend(Protocol):
    def search(
        self,
        index: str,
        body: dict,
        pipeline: str | None,
    ) -> tuple[list[SearchHit], int]: ...


class SearchService:
    def __init__(
        self,
        backend: SearchBackend,
        embedder: Embedder | None,
        reranker: Reranker,
        search: SearchConfig,
        pipeline_name: str,
    ) -> None:
        self.backend = backend
        self.embedder = embedder
        self.reranker = reranker
        self.search_config = search
        self.pipeline_name = pipeline_name

    def search(
        self,
        *,
        index: str,
        query: str,
        mode: SearchMode,
        lang: str = "auto",
        limit: int | None = None,
        candidate_ids: list[str] | None = None,
    ) -> SearchResponse:
        resolved = detect_lang(query) if lang == "auto" else lang
        if resolved not in {"ja", "en"}:
            raise ValueError(f"unsupported language: {resolved}")
        depth = self.search_config.retrieval_depth
        returned = self.search_config.page_size if limit is None else limit
        started = time.perf_counter()
        hits, engine_took = self._retrieve(
            index=index,
            query=query,
            mode=mode,
            lang=resolved,  # type: ignore[arg-type]
            depth=depth,
            candidate_ids=candidate_ids,
        )
        if mode == "hybrid_rerank":
            hits = self.reranker.rerank(query, hits, self.search_config.rerank_depth)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return SearchResponse(
            hits=hits[:returned],
            lang=resolved,
            mode=mode,
            elapsed_ms=elapsed_ms,
            engine_took_ms=engine_took,
        )

    def _retrieve(
        self,
        *,
        index: str,
        query: str,
        mode: SearchMode,
        lang: str,
        depth: int,
        candidate_ids: list[str] | None,
    ) -> tuple[list[SearchHit], int]:
        if mode == "bm25":
            body = build_bm25_body(query, lang, depth, candidate_ids)  # type: ignore[arg-type]
            return self.backend.search(index, body, pipeline=None)
        vector = self._query_vector(query)
        if mode == "vector":
            body = build_vector_body(vector, depth, self.search_config.ef_search, candidate_ids)
            return self.backend.search(index, body, pipeline=None)
        if mode in {"hybrid", "hybrid_rerank"}:
            body = build_hybrid_body(
                query,
                lang,  # type: ignore[arg-type]
                vector,
                depth,
                self.search_config.ef_search,
                candidate_ids,
            )
            return self.backend.search(index, body, pipeline=self.pipeline_name)
        raise ValueError(f"unsupported search mode: {mode}")

    def _query_vector(self, query: str) -> list[float]:
        if self.embedder is None:
            raise RuntimeError(f"mode requires an embedder, query={query!r}")
        vectors = self.embedder.embed_queries([query])
        if len(vectors) != 1:
            raise RuntimeError("embedder returned an unexpected number of vectors")
        return vectors[0]
