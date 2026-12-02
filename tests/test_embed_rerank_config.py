import math

import pytest

from hybrid_search.config import load_config
from hybrid_search.embeddings.hashing import HashingEmbedder
from hybrid_search.embeddings.sentence_transformer import SentenceTransformerEmbedder
from hybrid_search.rerank.bge import BgeReranker
from hybrid_search.rerank.overlap import OverlapReranker
from hybrid_search.types import SearchHit


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder("hashing", dimension=64, seed=2026)
    first = embedder.embed_documents([("タイトル", "本文")])[0]
    second = embedder.embed_documents([("タイトル", "本文")])[0]
    query = embedder.embed_queries(["タイトル"])[0]
    assert first == second
    assert len(first) == 64
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-6)
    assert first != query


def test_known_model_dimensions_are_rejected_when_wrong() -> None:
    with pytest.raises(ValueError, match="1024"):
        SentenceTransformerEmbedder(
            "bge-m3",
            "BAAI/bge-m3",
            dimension=768,
            prompt_style="none",
        )
    with pytest.raises(ValueError, match="prompt_style"):
        SentenceTransformerEmbedder(
            "gemma",
            "google/embeddinggemma-300m",
            dimension=768,
            prompt_style="none",
        )
    gemma = SentenceTransformerEmbedder(
        "gemma",
        "google/embeddinggemma-300m",
        dimension=256,
        prompt_style="embeddinggemma",
    )
    assert gemma._format_query("赤い惑星") == "task: search result | query: 赤い惑星"
    assert gemma._format_document("火星", "赤い") == "title: 火星 | text: 赤い"
    bge = SentenceTransformerEmbedder("bge", "BAAI/bge-m3", 1024, "none")
    assert bge._format_document("題", "本文") == "題\n本文"


def test_overlap_reranker_moves_the_lexical_match_up_and_keeps_the_tail() -> None:
    hits = [
        SearchHit("pasta", 10.0, "Pasta", "salted water and sauce", "en"),
        SearchHit("rrf", 1.0, "Reciprocal rank fusion", "rank constant is 60", "en"),
        SearchHit("tail", 0.1, "Tail", "kept in place", "en"),
    ]
    reranked = OverlapReranker().rerank("rank constant", hits, depth=2)
    assert [hit.doc_id for hit in reranked] == ["rrf", "pasta", "tail"]
    assert reranked[0].score > reranked[1].score


def test_bge_reranker_id_is_pinned() -> None:
    reranker = BgeReranker()
    assert reranker.model_id == "BAAI/bge-reranker-v2-m3"
    with pytest.raises(ValueError):
        BgeReranker(model_id="BAAI/bge-reranker-large")


def test_configs_match_verified_model_and_dataset_ids() -> None:
    sample = load_config("config/sample.yaml")
    assert sample.embedders[0].provider == "hashing"
    assert sample.reranker.provider == "overlap"
    assert sample.datasets[0].kind == "sample"
    assert sample.search.rerank_depth == 50
    assert sample.search.retrieval_depth == 100

    full = load_config("config/full.yaml")
    by_name = {spec.name: spec for spec in full.embedders}
    assert by_name["bge-m3"].model_id == "BAAI/bge-m3"
    assert by_name["bge-m3"].dimension == 1024
    assert by_name["embeddinggemma"].model_id == "google/embeddinggemma-300m"
    assert by_name["embeddinggemma"].dimension == 768
    assert by_name["embeddinggemma"].prompt_style == "embeddinggemma"
    assert full.reranker.model_id == "BAAI/bge-reranker-v2-m3"
    kinds = {(spec.kind, spec.lang, spec.max_docs) for spec in full.datasets}
    assert ("jqara", "ja", 100000) in kinds
    assert ("miracl", "ja", 100000) in kinds
    assert ("miracl", "en", 100000) in kinds

    quick = load_config("config/quick.yaml")
    assert all(spec.max_docs is not None and spec.max_docs <= 2000 for spec in quick.datasets)


def test_verify_certs_defaults_false_and_env_overrides(monkeypatch) -> None:
    monkeypatch.delenv("OPENSEARCH_VERIFY_CERTS", raising=False)
    assert load_config("config/sample.yaml").opensearch.verify_certs is False
    monkeypatch.setenv("OPENSEARCH_VERIFY_CERTS", "true")
    assert load_config("config/sample.yaml").opensearch.verify_certs is True
    monkeypatch.setenv("OPENSEARCH_VERIFY_CERTS", "no")
    assert load_config("config/full.yaml").opensearch.verify_certs is False
    monkeypatch.setenv("OPENSEARCH_VERIFY_CERTS", "maybe")
    with pytest.raises(ValueError, match="OPENSEARCH_VERIFY_CERTS"):
        load_config("config/sample.yaml")


def test_config_rejects_unknown_keys(tmp_path) -> None:
    text = tmp_path / "bad.yaml"
    source = load_config("config/sample.yaml").path.read_text(encoding="utf-8")
    text.write_text(
        source.replace("results_dir: results\n", "results_dir: results\nextra: 1\n"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extra"):
        load_config(text)
