from __future__ import annotations

import json
from pathlib import Path

from hybrid_search.ingest.assemble import parse_qrels
from hybrid_search.types import Document, EvalDataset, Query


def load_sample(path: Path, name: str) -> EvalDataset:
    documents = [_document(row) for row in _read_jsonl(path / "docs.jsonl")]
    queries = [_query(row) for row in _read_jsonl(path / "queries.jsonl")]
    qrels = parse_qrels((path / "qrels.tsv").read_text(encoding="utf-8"))
    doc_ids = {document.doc_id for document in documents}
    query_ids = {query.query_id for query in queries}
    missing_docs = sorted(
        doc_id for rels in qrels.values() for doc_id in rels if doc_id not in doc_ids
    )
    missing_queries = sorted(qid for qid in qrels if qid not in query_ids)
    if missing_docs or missing_queries:
        raise ValueError(
            f"sample qrels point at unknown ids, docs={missing_docs}, queries={missing_queries}"
        )
    for query in queries:
        positives = {
            doc_id: rel for doc_id, rel in qrels.get(query.query_id, {}).items() if rel > 0
        }
        if not positives:
            raise ValueError(f"sample query {query.query_id} has no positive qrel")
        qrels[query.query_id] = positives
    return EvalDataset(
        name=name,
        documents=documents,
        queries=queries,
        qrels=qrels,
        note=(
            "Hand-written Japanese/English sample committed in the repository. "
            "It checks that indexing, Sudachi, RRF, reranking, and the metrics "
            "harness run. It is not JQaRA or MIRACL, and hashing embeddings are "
            "not a semantic model."
        ),
        candidates=None,
        stats={"documents": len(documents), "queries": len(queries)},
    )


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        rows.append(row)
    return rows


def _document(row: dict) -> Document:
    lang = row["lang"]
    if lang not in {"ja", "en"}:
        raise ValueError(f"unsupported sample lang: {lang}")
    return Document(
        doc_id=str(row["doc_id"]),
        title=str(row["title"]),
        text=str(row["text"]),
        lang=lang,
    )


def _query(row: dict) -> Query:
    lang = row["lang"]
    if lang not in {"ja", "en"}:
        raise ValueError(f"unsupported sample lang: {lang}")
    return Query(query_id=str(row["query_id"]), text=str(row["text"]), lang=lang)
