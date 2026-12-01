import json

from hybrid_search.config import load_config
from hybrid_search.index.mappings import build_index_body, make_index_name
from hybrid_search.search.pipeline import build_rrf_pipeline, load_pipeline_template
from hybrid_search.search.queries import build_bm25_body, build_hybrid_body, build_vector_body


def test_pipeline_template_is_builtin_rrf() -> None:
    body = load_pipeline_template()
    processor = body["phase_results_processors"][0]["score-ranker-processor"]
    assert processor["combination"]["technique"] == "rrf"
    assert processor["combination"]["rank_constant"] == 60
    assert list(body["phase_results_processors"][0]) == ["score-ranker-processor"]


def test_rank_constant_override_does_not_change_technique() -> None:
    body = build_rrf_pipeline(40)
    combination = body["phase_results_processors"][0]["score-ranker-processor"]["combination"]
    assert combination["technique"] == "rrf"
    assert combination["rank_constant"] == 40
    assert (
        load_pipeline_template()["phase_results_processors"][0]["score-ranker-processor"][
            "combination"
        ]["rank_constant"]
        == 60
    )


def test_hybrid_body_delegates_fusion_to_the_pipeline() -> None:
    body = build_hybrid_body("query", "ja", [0.1, 0.2], 100, 128, None)
    assert body["size"] == 100
    assert body["query"]["hybrid"]["pagination_depth"] == 100
    knn = body["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert knn["k"] == 100
    assert knn["method_parameters"]["ef_search"] == 128
    assert "text_ja" in body["query"]["hybrid"]["queries"][0]["match"]
    encoded = json.dumps(body)
    assert "score-ranker-processor" not in encoded
    assert "rank_constant" not in encoded


def test_candidate_pool_filter_is_inside_each_clause() -> None:
    body = build_hybrid_body("shoes", "en", [0.2, 0.3], 10, 16, ["d1", "d2"])
    lexical = body["query"]["hybrid"]["queries"][0]
    vector = body["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert lexical["bool"]["filter"] == [{"ids": {"values": ["d1", "d2"]}}]
    assert vector["filter"] == {"ids": {"values": ["d1", "d2"]}}
    bm25 = build_bm25_body("shoes", "en", 10, ["d1"])
    assert bm25["query"]["bool"]["must"][0]["match"]["text_en"]["query"] == "shoes"
    vector_only = build_vector_body([0.1], 10, 16, None)
    assert "filter" not in vector_only["query"]["knn"]["embedding"]


def test_mapping_uses_sudachi_and_english_in_one_index() -> None:
    config = load_config("config/sample.yaml")
    body = build_index_body(64, config.opensearch)
    analysis = body["settings"]["analysis"]
    assert analysis["tokenizer"]["sudachi_tokenizer"]["split_mode"] == "C"
    assert analysis["filter"]["sudachi_search_split"] == {"type": "sudachi_split", "mode": "search"}
    assert analysis["analyzer"]["ja_sudachi"]["filter"][0] == "sudachi_search_split"
    properties = body["mappings"]["properties"]
    assert properties["text_ja"]["analyzer"] == "ja_sudachi"
    assert properties["text_en"]["analyzer"] == "english"
    embedding = properties["embedding"]
    assert embedding["dimension"] == 64
    assert embedding["method"]["engine"] == "lucene"
    assert embedding["method"]["space_type"] == "cosinesimil"
    assert body["settings"]["index"]["number_of_shards"] == 1
    assert make_index_name("Hybrid", "JQaRA dev", "BGE M3") == "hybrid-jqara-dev-bge-m3"
