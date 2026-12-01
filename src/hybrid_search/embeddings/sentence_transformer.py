from __future__ import annotations

import sys

from hybrid_search.embeddings.hashing import HashingEmbedder


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEmbedder:
    """Sentence Transformers backend for BGE-M3 and EmbeddingGemma.

    Prompt text is applied here, then `encode(..., prompt="")` so a model card
    default prompt is not prepended a second time. EmbeddingGemma activations
    are left at the library default (float32). Do not cast this model to float16.
    """

    provider = "sentence_transformers"
    _GEMMA_DIMS = frozenset({128, 256, 512, 768})

    def __init__(
        self,
        name: str,
        model_id: str,
        dimension: int,
        prompt_style: str,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
        normalize: bool = True,
    ) -> None:
        self._validate(model_id, dimension, prompt_style)
        self.name = name
        self.model_id = model_id
        self.dimension = dimension
        self.prompt_style = prompt_style
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.normalize = normalize
        self._model = None

    @classmethod
    def _validate(cls, model_id: str, dimension: int, prompt_style: str) -> None:
        if prompt_style not in {"none", "embeddinggemma"}:
            raise ValueError(f"unsupported prompt_style: {prompt_style}")
        if model_id == "BAAI/bge-m3" and dimension != 1024:
            raise ValueError("BAAI/bge-m3 dense vectors are 1024-dimensional")
        if model_id == "google/embeddinggemma-300m":
            if prompt_style != "embeddinggemma":
                raise ValueError("google/embeddinggemma-300m requires prompt_style embeddinggemma")
            if dimension not in cls._GEMMA_DIMS:
                raise ValueError(
                    "google/embeddinggemma-300m dimensions must be one of 768, 512, 256, 128"
                )
        if dimension < 2:
            raise ValueError("dimension must be >= 2")

    def embed_documents(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        formatted = [self._format_document(title, text) for title, text in pairs]
        return self._encode(formatted)

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return self._encode([self._format_query(query) for query in queries])

    def _format_query(self, query: str) -> str:
        if self.prompt_style == "embeddinggemma":
            return f"task: search result | query: {query}"
        return query

    def _format_document(self, title: str, text: str) -> str:
        title = title.strip()
        text = text.strip()
        if self.prompt_style == "embeddinggemma":
            return f"title: {title or 'none'} | text: {text}"
        if title and text:
            return f"{title}\n{text}"
        return title or text or " "

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit(
                "sentence-transformers is not installed. Run: pip install -e '.[models]'"
            ) from exc
        try:
            model = SentenceTransformer(self.model_id, device=self.device)
        except Exception as exc:
            self._raise_load_error(exc)
        if self.max_length:
            model.max_seq_length = self.max_length
        self._model = model
        return model

    def _raise_load_error(self, exc: Exception) -> None:
        message = str(exc).lower()
        gated = "gated" in message or "401" in message or "restricted" in message
        if gated:
            hint = ""
            if "embeddinggemma" in self.model_id:
                hint = (
                    " google/embeddinggemma-300m is gated under the Gemma license: "
                    "open https://huggingface.co/google/embeddinggemma-300m , accept the "
                    "terms, then set HF_TOKEN or run `hf auth login`."
                )
            print(f"Could not load {self.model_id}.{hint} Original error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        raise exc

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        matrix = model.encode(
            texts,
            prompt="",
            batch_size=self.batch_size,
            normalize_embeddings=False,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if matrix.ndim != 2:
            raise RuntimeError(f"expected a 2D embedding matrix, got shape {matrix.shape}")
        if matrix.shape[1] < self.dimension:
            raise RuntimeError(
                f"{self.model_id} returned dimension {matrix.shape[1]}, "
                f"config asks for {self.dimension}"
            )
        if matrix.shape[1] != self.dimension:
            matrix = matrix[:, : self.dimension]
        if self.normalize:
            import numpy as np

            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms
        return [[float(value) for value in row] for row in matrix]


def build_embedder(spec) -> HashingEmbedder | SentenceTransformerEmbedder:
    if spec.provider == "hashing":
        return HashingEmbedder(name=spec.name, dimension=spec.dimension, seed=spec.seed)
    if spec.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(
            name=spec.name,
            model_id=spec.model_id,
            dimension=spec.dimension,
            prompt_style=spec.prompt_style,
            device=spec.device,
            batch_size=spec.batch_size,
            max_length=spec.max_length,
            normalize=spec.normalize,
        )
    raise ValueError(f"unsupported embedder provider: {spec.provider}")
