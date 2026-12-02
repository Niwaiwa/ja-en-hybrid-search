from hybrid_search.config import load_config
from hybrid_search.ingest.assemble import (
    dataset_from_jqara_rows,
    dataset_from_miracl_parts,
    parse_qrels,
    parse_topics,
)
from hybrid_search.ingest.sample import load_sample
from hybrid_search.language import detect_lang
from hybrid_search.search.service import SearchService
from hybrid_search.types import SearchHit


def test_sample_qrels_resolve_and_languages_match_the_text() -> None:
    dataset = load_sample(load_config("config/sample.yaml").datasets[0].path, "sample")
    assert len(dataset.documents) == 22
    assert len(dataset.queries) == 10
    assert dataset.qrels["q-ja-models"].keys() == {"ja-bge", "ja-gemma"}
    for query in dataset.queries:
        assert detect_lang(query.text) == query.lang


def test_jqara_keeps_questions_whole() -> None:
    rows = [
        _jqara("q1", "p1", 1),
        _jqara("q1", "p2", 0),
        _jqara("q2", "p3", 1),
        _jqara("q2", "p4", 1),
        _jqara("q3", "p5", 0),
    ]
    limited = dataset_from_jqara_rows(
        rows,
        name="jqara",
        split="dev",
        protocol="pooled",
        max_queries=10,
        max_docs=3,
    )
    assert [query.query_id for query in limited.queries] == ["q1"]
    assert {doc.doc_id for doc in limited.documents} == {"p1", "p2"}

    forced = dataset_from_jqara_rows(
        rows,
        name="jqara",
        split="dev",
        protocol="candidate_pool",
        max_queries=1,
        max_docs=1,
    )
    assert [query.query_id for query in forced.queries] == ["q1"]
    assert forced.candidates == {"q1": ["p1", "p2"]}
    assert "BAAI/bge-m3" in forced.note


def test_miracl_subsample_drops_queries_whose_relevants_were_not_scanned() -> None:
    topics = parse_topics("1\tfirst question\n2\tsecond question\n")
    qrels = parse_qrels("1\tQ0\tdoc-a\t1\n1\tQ0\tdoc-b\t0\n2\tQ0\tdoc-z\t1\n")
    passages = [
        {"docid": "doc-a", "title": "A", "text": "alpha"},
        {"docid": "filler-1", "title": "F", "text": "fill"},
        {"docid": "filler-2", "title": "F2", "text": "fill2"},
    ]
    dataset = dataset_from_miracl_parts(
        topics,
        qrels,
        passages,
        name="miracl-en",
        lang="en",
        protocol="pooled",
        max_queries=2,
        max_docs=2,
        max_scan_passages=3,
    )
    assert [query.query_id for query in dataset.queries] == ["1"]
    assert dataset.qrels["1"] == {"doc-a": 1}
    assert dataset.stats["dropped_queries"] == 1
    assert "not the official" in dataset.note
    assert len(dataset.documents) == 2


def test_service_reranks_only_after_the_opensearch_hybrid_call() -> None:
    class Backend:
        def __init__(self) -> None:
            self.pipelines: list = []

        def search(self, index: str, body: dict, pipeline: str | None):
            self.pipelines.append(pipeline)
            return [
                SearchHit("pasta", 3.0, "Pasta", "salted water", "en"),
                SearchHit("rrf", 1.0, "RRF", "rank constant 60", "en"),
            ], 4

    class Embedder:
        def embed_queries(self, queries: list[str]) -> list[list[float]]:
            return [[0.0, 1.0] for _ in queries]

    from hybrid_search.rerank.overlap import OverlapReranker

    config = load_config("config/sample.yaml")
    backend = Backend()
    service = SearchService(
        backend=backend,
        embedder=Embedder(),
        reranker=OverlapReranker(),
        search=config.search,
        pipeline_name=config.opensearch.pipeline_name,
    )
    response = service.search(index="idx", query="rank constant", mode="hybrid_rerank", lang="en")
    assert backend.pipelines == ["hybrid-rrf"]
    assert response.hits[0].doc_id == "rrf"
    bm25 = service.search(index="idx", query="rank constant", mode="bm25", lang="en", limit=1)
    assert backend.pipelines[-1] is None
    assert len(bm25.hits) == 1


def _jqara(qid: str, doc_id: str, label: int) -> dict:
    return {
        "q_id": qid,
        "question": f"質問 {qid}",
        "passage_row_id": doc_id,
        "label": label,
        "title": doc_id,
        "text": "本文",
    }
