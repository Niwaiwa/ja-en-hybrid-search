from __future__ import annotations

from dataclasses import asdict, dataclass

from hybrid_search.config import AppConfig
from hybrid_search.eval.metrics import mean, ndcg_at_k, percentile, recall_at_k
from hybrid_search.index.mappings import make_index_name
from hybrid_search.search.service import SearchService
from hybrid_search.types import EvalDataset, SearchMode


@dataclass
class MetricRow:
    dataset: str
    embedder: str
    method: str
    ndcg_at_10: float
    recall_at_10: float
    recall_at_100: float
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    queries: int
    skipped_queries: int

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_method(
    service: SearchService,
    dataset: EvalDataset,
    *,
    index: str,
    embedder_name: str,
    mode: SearchMode,
) -> MetricRow:
    ndcg_values: list[float] = []
    recall10_values: list[float] = []
    recall100_values: list[float] = []
    latencies: list[float] = []
    skipped = 0
    for query in dataset.queries:
        qrels = {
            doc_id: rel for doc_id, rel in dataset.qrels.get(query.query_id, {}).items() if rel > 0
        }
        if not qrels:
            skipped += 1
            continue
        candidates = None
        if dataset.candidates is not None:
            candidates = list(dataset.candidates.get(query.query_id, []))
        response = service.search(
            index=index,
            query=query.text,
            mode=mode,
            lang=query.lang,
            limit=service.search_config.retrieval_depth,
            candidate_ids=candidates,
        )
        ranked = [hit.doc_id for hit in response.hits]
        ndcg_values.append(ndcg_at_k(ranked, qrels, 10))
        recall10_values.append(recall_at_k(ranked, qrels, 10))
        recall100_values.append(recall_at_k(ranked, qrels, 100))
        latencies.append(response.elapsed_ms)
    return MetricRow(
        dataset=dataset.name,
        embedder=embedder_name,
        method=mode,
        ndcg_at_10=mean(ndcg_values),
        recall_at_10=mean(recall10_values),
        recall_at_100=mean(recall100_values),
        latency_ms_mean=mean(latencies),
        latency_ms_p50=percentile(latencies, 0.50),
        latency_ms_p95=percentile(latencies, 0.95),
        queries=len(ndcg_values),
        skipped_queries=skipped,
    )


def lexical_index_name(config: AppConfig, dataset_name: str) -> str:
    """BM25 is read from the first embedder's index.

    Lexical fields do not depend on the embedding model. Every embedder index
    for a dataset is built from the same documents and the same analyzers.
    """
    return make_index_name(config.opensearch.index_prefix, dataset_name, config.embedders[0].name)


def format_markdown(rows: list[MetricRow]) -> str:
    header = (
        "| dataset | embedder | method | nDCG@10 | R@10 | R@100 "
        "| mean ms | p50 ms | p95 ms | queries |"
    )
    rule = "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, rule]
    for row in rows:
        lines.append(
            "| {dataset} | {embedder} | {method} | {ndcg_at_10:.4f} | {recall_at_10:.4f} | "
            "{recall_at_100:.4f} | {latency_ms_mean:.1f} | {latency_ms_p50:.1f} | "
            "{latency_ms_p95:.1f} | {queries} |".format(**row.as_dict())
        )
    return "\n".join(lines)
