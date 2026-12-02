from __future__ import annotations

from hybrid_search.embeddings.sentence_transformer import resolve_device
from hybrid_search.types import SearchHit


class BgeReranker:
    """Cross-encoder rerank over the head of an already fused list.

    Scores are the CrossEncoder output. With num_labels=1, sentence-transformers
    applies a sigmoid by default, so the value is in 0..1 rather than a raw logit.
    These scores are not on the RRF scale.
    """

    provider = "bge"

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
    ) -> None:
        if model_id != "BAAI/bge-reranker-v2-m3":
            raise ValueError(
                f"this reranker class is pinned to BAAI/bge-reranker-v2-m3; got {model_id}"
            )
        self.model_id = model_id
        self.name = "bge-reranker-v2-m3"
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise SystemExit(
                "sentence-transformers is not installed. Run: pip install -e '.[models]'"
            ) from exc
        self._model = CrossEncoder(
            self.model_id,
            device=self.device,
            max_length=self.max_length,
        )
        return self._model

    def rerank(self, query: str, hits: list[SearchHit], depth: int) -> list[SearchHit]:
        if depth <= 0 or not hits:
            return list(hits)
        head = list(hits[:depth])
        tail = list(hits[depth:])
        pairs = [(query, f"{hit.title}\n{hit.text}".strip()) for hit in head]
        scores = self._load().predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        rescored = [
            SearchHit(
                doc_id=hit.doc_id,
                score=float(scores[index]),
                title=hit.title,
                text=hit.text,
                lang=hit.lang,
            )
            for index, hit in enumerate(head)
        ]
        rescored.sort(key=lambda hit: hit.score, reverse=True)
        return rescored + tail


def build_reranker(spec):
    if spec.provider == "overlap":
        from hybrid_search.rerank.overlap import OverlapReranker

        return OverlapReranker()
    if spec.provider == "bge":
        return BgeReranker(
            model_id=spec.model_id,
            device=spec.device,
            batch_size=spec.batch_size,
            max_length=spec.max_length,
        )
    raise ValueError(f"unsupported reranker provider: {spec.provider}")
