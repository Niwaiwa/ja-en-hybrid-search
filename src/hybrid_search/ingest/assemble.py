from __future__ import annotations

from collections.abc import Iterable

from hybrid_search.types import Document, EvalDataset, Language, Query


def dataset_from_jqara_rows(
    rows: Iterable[dict],
    *,
    name: str,
    split: str,
    protocol: str,
    max_queries: int | None,
    max_docs: int | None,
) -> EvalDataset:
    """Build a JQaRA retrieval set from flat HF rows.

    Questions are kept whole: a question's candidate passages are never split
    across the max_docs budget. The first question is kept even if it alone
    exceeds max_docs.
    """
    grouped: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        qid = str(row["q_id"])
        bucket = grouped.get(qid)
        if bucket is None:
            bucket = {"question": str(row["question"]), "rows": []}
            grouped[qid] = bucket
            order.append(qid)
        bucket["rows"].append(row)

    chosen: list[str] = []
    documents: dict[str, Document] = {}
    for qid in order:
        if max_queries is not None and len(chosen) >= max_queries:
            break
        new_ids = [
            str(row["passage_row_id"])
            for row in grouped[qid]["rows"]
            if str(row["passage_row_id"]) not in documents
        ]
        if max_docs is not None and chosen and len(documents) + len(set(new_ids)) > max_docs:
            break
        for row in grouped[qid]["rows"]:
            doc_id = str(row["passage_row_id"])
            if doc_id not in documents:
                documents[doc_id] = Document(
                    doc_id=doc_id,
                    title=str(row.get("title") or ""),
                    text=str(row.get("text") or ""),
                    lang="ja",
                )
        chosen.append(qid)

    queries: list[Query] = []
    qrels: dict[str, dict[str, int]] = {}
    candidates: dict[str, list[str]] = {}
    dropped_without_positive = 0
    for qid in chosen:
        rels: dict[str, int] = {}
        cand: list[str] = []
        for row in grouped[qid]["rows"]:
            doc_id = str(row["passage_row_id"])
            cand.append(doc_id)
            label = int(row["label"])
            if label > 0:
                rels[doc_id] = max(rels.get(doc_id, 0), label)
        if not rels:
            dropped_without_positive += 1
            continue
        queries.append(Query(query_id=qid, text=str(grouped[qid]["question"]), lang="ja"))
        qrels[qid] = rels
        candidates[qid] = cand

    note = (
        f"JQaRA split={split} protocol={protocol}. The corpus is the union of candidate "
        "passages attached to the selected questions, not the full Japanese Wikipedia "
        "(about 5.6M passages). Official JQaRA nDCG@10 reranks the per-question pool "
        "(about 100 passages on test, about 50 on dev); set protocol=candidate_pool for "
        "that setup. protocol=pooled searches the union and is not comparable to the "
        "published number. The pools were mined with several embedding models, including "
        "BAAI/bge-m3, so the candidate set is biased toward those models."
    )
    return EvalDataset(
        name=name,
        documents=list(documents.values()),
        queries=queries,
        qrels=qrels,
        note=note,
        candidates=candidates if protocol == "candidate_pool" else None,
        stats={
            "documents": len(documents),
            "queries": len(queries),
            "dropped_without_positive": dropped_without_positive,
        },
    )


def dataset_from_miracl_parts(
    topics: list[tuple[str, str]],
    qrels: dict[str, dict[str, int]],
    passages: Iterable[dict],
    *,
    name: str,
    lang: Language,
    protocol: str,
    max_queries: int | None,
    max_docs: int | None,
    max_scan_passages: int | None,
) -> EvalDataset:
    """Build a MIRACL subset.

    Relevant passage ids are injected when the scan sees them. Extra passages
    fill `max_docs` only for protocol=pooled. Queries with no indexed relevant
    passage are dropped. Unindexed relevants are removed from that query's qrels
    so recall is conditional on the subsample. This is not full-corpus MIRACL.
    """
    selected = list(topics if max_queries is None else topics[:max_queries])
    selected_ids = {qid for qid, _ in selected}
    relevant: dict[str, dict[str, int]] = {}
    judged: dict[str, list[str]] = {}
    must_find: set[str] = set()
    for qid, _text in selected:
        rels = qrels.get(qid, {})
        relevant[qid] = {doc_id: rel for doc_id, rel in rels.items() if rel > 0}
        judged[qid] = list(rels)
        if protocol == "candidate_pool":
            must_find.update(rels)
        else:
            must_find.update(relevant[qid])

    found: dict[str, Document] = {}
    filler: list[Document] = []
    scanned = 0
    for passage in passages:
        scanned += 1
        doc_id = str(passage["docid"])
        document = Document(
            doc_id=doc_id,
            title=str(passage.get("title") or ""),
            text=str(passage.get("text") or ""),
            lang=lang,
        )
        if doc_id in must_find and doc_id not in found:
            found[doc_id] = document
        elif protocol == "pooled" and (max_docs is None or len(filler) < max_docs):
            filler.append(document)
        scan_done = max_scan_passages is not None and scanned >= max_scan_passages
        found_all = must_find.issubset(found)
        filler_done = protocol == "candidate_pool" or max_docs is None or len(filler) >= max_docs
        if scan_done or (found_all and filler_done):
            break

    documents: list[Document] = []
    seen: set[str] = set()
    for document in found.values():
        documents.append(document)
        seen.add(document.doc_id)
    if protocol == "pooled":
        for document in filler:
            if document.doc_id in seen:
                continue
            if max_docs is not None and len(documents) >= max_docs:
                break
            documents.append(document)
            seen.add(document.doc_id)
    indexed = {document.doc_id for document in documents}

    queries: list[Query] = []
    final_qrels: dict[str, dict[str, int]] = {}
    candidates: dict[str, list[str]] = {}
    dropped_queries = 0
    dropped_relevants = 0
    for qid, text in selected:
        if qid not in selected_ids:
            continue
        kept = {doc_id: rel for doc_id, rel in relevant[qid].items() if doc_id in indexed}
        dropped_relevants += len(relevant[qid]) - len(kept)
        if not kept:
            dropped_queries += 1
            continue
        queries.append(Query(query_id=qid, text=text, lang=lang))
        final_qrels[qid] = kept
        if protocol == "candidate_pool":
            pool = [doc_id for doc_id in judged[qid] if doc_id in indexed]
            for doc_id in kept:
                if doc_id not in pool:
                    pool.append(doc_id)
            candidates[qid] = pool

    note = (
        f"MIRACL lang={lang} protocol={protocol}. Relevance-injected subsample of "
        "miracl/miracl-corpus, not the official full-corpus task "
        f"(ja about 7.0M passages, en about 32.9M). scanned_passages={scanned}, "
        f"indexed_documents={len(documents)}, evaluated_queries={len(queries)}, "
        f"dropped_queries_without_indexed_relevant={dropped_queries}, "
        f"dropped_unindexed_relevants={dropped_relevants}."
    )
    return EvalDataset(
        name=name,
        documents=documents,
        queries=queries,
        qrels=final_qrels,
        note=note,
        candidates=candidates if protocol == "candidate_pool" else None,
        stats={
            "documents": len(documents),
            "queries": len(queries),
            "scanned_passages": scanned,
            "dropped_queries": dropped_queries,
            "dropped_unindexed_relevants": dropped_relevants,
        },
    )


def parse_topics(text: str) -> list[tuple[str, str]]:
    topics: list[tuple[str, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if "\t" not in line:
            raise ValueError(f"topic line {line_number} has no tab")
        qid, query = line.split("\t", 1)
        topics.append((qid, query))
    return topics


def parse_qrels(text: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        columns = line.split("\t") if "\t" in line else line.split()
        if len(columns) < 4:
            raise ValueError(f"qrel line {line_number} needs at least 4 columns")
        qid, doc_id, relevance = columns[0], columns[-2], columns[-1]
        qrels.setdefault(qid, {})[doc_id] = int(relevance)
    return qrels
