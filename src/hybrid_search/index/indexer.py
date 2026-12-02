from __future__ import annotations

import logging

from hybrid_search.config import AppConfig
from hybrid_search.index.client import OpenSearchBackend
from hybrid_search.index.mappings import build_index_body, make_index_name
from hybrid_search.language import lexical_field
from hybrid_search.types import Document, EvalDataset

logger = logging.getLogger(__name__)


def lexical_source(document: Document) -> str:
    parts = [document.title.strip(), document.text.strip()]
    return "\n".join(part for part in parts if part)


def index_dataset(
    backend: OpenSearchBackend,
    dataset: EvalDataset,
    embedder,
    config: AppConfig,
    *,
    recreate: bool,
) -> str:
    name = make_index_name(config.opensearch.index_prefix, dataset.name, embedder.name)
    body = build_index_body(embedder.dimension, config.opensearch)
    if backend.index_exists(name) and not recreate:
        existing = backend.vector_dimension(name)
        if existing != embedder.dimension:
            raise SystemExit(
                f"index {name} has dimension {existing}, embedder {embedder.name} "
                f"needs {embedder.dimension}. Re-run with --recreate."
            )
    else:
        backend.create_index(name, body, recreate=recreate)

    batch_size = config.opensearch.bulk_size
    documents = dataset.documents
    logger.info(
        "indexing %s docs into %s with embedder %s",
        len(documents),
        name,
        embedder.name,
    )
    for start in range(0, len(documents), batch_size):
        chunk = documents[start : start + batch_size]
        vectors = embedder.embed_documents([(doc.title, doc.text) for doc in chunk])
        if len(vectors) != len(chunk):
            raise RuntimeError("embedder returned a different number of vectors than documents")
        actions = [
            _action(name, document, vector) for document, vector in zip(chunk, vectors, strict=True)
        ]
        backend.bulk(actions)
        logger.info(
            "indexed %s/%s into %s", min(start + batch_size, len(documents)), len(documents), name
        )
    backend.refresh(name)
    return name


def _action(index: str, document: Document, vector: list[float]) -> dict:
    source = {
        "doc_id": document.doc_id,
        "title": document.title,
        "text": document.text,
        "lang": document.lang,
        "embedding": vector,
        lexical_field(document.lang): lexical_source(document),
    }
    return {"_index": index, "_id": document.doc_id, "_source": source}
