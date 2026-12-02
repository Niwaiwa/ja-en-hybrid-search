import os

import pytest

from hybrid_search.config import load_config
from hybrid_search.embeddings.hashing import HashingEmbedder
from hybrid_search.index.client import OpenSearchBackend
from hybrid_search.index.indexer import index_dataset
from hybrid_search.ingest.sample import load_sample
from hybrid_search.rerank.overlap import OverlapReranker
from hybrid_search.search.pipeline import build_rrf_pipeline
from hybrid_search.search.service import SearchService

pytestmark = pytest.mark.integration


@pytest.fixture
def backend():
    url = os.environ.get("OPENSEARCH_URL")
    if not url:
        pytest.skip("OPENSEARCH_URL is not set")
    config = load_config("config/sample.yaml")
    host = url.removeprefix("http://").removeprefix("https://").split(":")[0]
    port = int(url.rsplit(":", 1)[-1])
    os_config = config.opensearch
    patched = type(os_config)(**{**os_config.__dict__, "host": host, "port": port})
    client = OpenSearchBackend(patched)
    client.wait_until_ready(timeout_sec=30)
    return client, config


def test_sudachi_plugin_hybrid_and_rerank_on_sample(backend) -> None:
    client, config = backend
    names = client.plugin_names()
    assert any("sudachi" in name for name in names), names
    client.put_pipeline(
        config.opensearch.pipeline_name, build_rrf_pipeline(config.search.rank_constant)
    )
    dataset = load_sample(config.datasets[0].path, "itest")
    embedder = HashingEmbedder("itest", dimension=32, seed=7)
    # Index into a dedicated name by using a throwaway config prefix.
    from dataclasses import replace

    from hybrid_search.config import AppConfig

    it_config = AppConfig(
        path=config.path,
        repo_root=config.repo_root,
        opensearch=replace(config.opensearch, index_prefix="itest"),
        search=config.search,
        embedders=config.embedders,
        reranker=config.reranker,
        datasets=config.datasets,
        results_dir=config.results_dir,
    )
    try:
        index = index_dataset(client, dataset, embedder, it_config, recreate=True)
        tokens = client.analyze(index, "ja_sudachi", "関西国際空港")
        assert "関西国際空港" in tokens
        assert len(tokens) >= 2
        english = client.analyze(index, "english", "running shoes")
        assert "shoe" in english
        service = SearchService(
            backend=client,
            embedder=embedder,
            reranker=OverlapReranker(),
            search=config.search,
            pipeline_name=config.opensearch.pipeline_name,
        )
        bm25 = service.search(
            index=index,
            query="Sudachi の分割モード",
            mode="bm25",
            lang="ja",
            limit=5,
        )
        assert bm25.hits
        assert bm25.hits[0].doc_id == "ja-sudachi-modes"
        hybrid = service.search(
            index=index,
            query="default reciprocal rank fusion rank constant",
            mode="hybrid_rerank",
            lang="en",
            limit=5,
        )
        assert hybrid.hits
        assert any(hit.doc_id == "en-rrf" for hit in hybrid.hits)
    finally:
        from hybrid_search.index.mappings import make_index_name

        client.delete_index(make_index_name("itest", "itest", "itest"))
