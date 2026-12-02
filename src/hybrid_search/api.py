from hybrid_search.config import AppConfig
from hybrid_search.embeddings.sentence_transformer import build_embedder
from hybrid_search.index.client import OpenSearchBackend
from hybrid_search.index.mappings import make_index_name
from hybrid_search.rerank.bge import build_reranker
from hybrid_search.search.service import SearchService


def serve(
    config: AppConfig,
    *,
    host: str,
    port: int,
    embedder_name: str | None,
    dataset_name: str | None,
) -> None:
    try:
        import uvicorn
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise SystemExit("FastAPI is not installed. Run: pip install -e '.[api]'") from exc

    spec = config.embedders[0]
    if embedder_name is not None:
        matches = [item for item in config.embedders if item.name == embedder_name]
        if not matches:
            raise SystemExit(f"unknown embedder {embedder_name}")
        spec = matches[0]
    dataset = dataset_name or config.datasets[0].name
    index = make_index_name(config.opensearch.index_prefix, dataset, spec.name)
    backend = OpenSearchBackend(config.opensearch)
    embedder = build_embedder(spec)
    service = SearchService(
        backend=backend,
        embedder=embedder,
        reranker=build_reranker(config.reranker),
        search=config.search,
        pipeline_name=config.opensearch.pipeline_name,
    )

    class SearchRequest(BaseModel):
        query: str
        mode: str = "hybrid_rerank"
        lang: str = "auto"
        size: int = Field(default=config.search.page_size, ge=1, le=config.search.retrieval_depth)

    app = FastAPI(title="ja-en-hybrid-search", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        try:
            ready = bool(backend.client.ping())
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if not ready:
            raise HTTPException(status_code=503, detail="opensearch ping failed")
        return {"status": "ok", "index": index, "embedder": spec.name}

    @app.post("/search")
    def search(request: SearchRequest) -> dict:
        if request.mode not in {"bm25", "vector", "hybrid", "hybrid_rerank"}:
            raise HTTPException(status_code=400, detail="unsupported mode")
        if request.lang not in {"auto", "ja", "en"}:
            raise HTTPException(status_code=400, detail="unsupported lang")
        target = index
        if request.mode == "bm25":
            target = make_index_name(
                config.opensearch.index_prefix,
                dataset,
                config.embedders[0].name,
            )
        response = service.search(
            index=target,
            query=request.query,
            mode=request.mode,  # type: ignore[arg-type]
            lang=request.lang,
            limit=request.size,
        )
        return {
            "query": request.query,
            "lang": response.lang,
            "mode": response.mode,
            "elapsed_ms": round(response.elapsed_ms, 2),
            "engine_took_ms": response.engine_took_ms,
            "hits": [
                {
                    "doc_id": hit.doc_id,
                    "score": hit.score,
                    "title": hit.title,
                    "text": hit.text,
                    "lang": hit.lang,
                }
                for hit in response.hits
            ],
        }

    uvicorn.run(app, host=host, port=port)
