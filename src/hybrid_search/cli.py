from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from hybrid_search.config import AppConfig, load_config
from hybrid_search.embeddings.sentence_transformer import build_embedder
from hybrid_search.eval.runner import evaluate_method, format_markdown, lexical_index_name
from hybrid_search.index.client import OpenSearchBackend
from hybrid_search.index.indexer import index_dataset
from hybrid_search.index.mappings import build_index_body, make_index_name
from hybrid_search.ingest.load import load_dataset
from hybrid_search.rerank.bge import build_reranker
from hybrid_search.search.pipeline import build_rrf_pipeline
from hybrid_search.search.service import SearchService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hybrid-search")
    sub = parser.add_subparsers(dest="command", required=True)

    index_parser = sub.add_parser("index", help="embed and index every dataset in the config")
    _add_config(index_parser)
    index_parser.add_argument("--recreate", action="store_true")

    eval_parser = sub.add_parser("eval", help="run BM25, vector, hybrid, and hybrid+rerank")
    _add_config(eval_parser)
    eval_parser.add_argument("--output", default=None)

    search_parser = sub.add_parser("search", help="run one query")
    _add_config(search_parser)
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument(
        "--mode",
        choices=["bm25", "vector", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    search_parser.add_argument("--lang", choices=["auto", "ja", "en"], default="auto")
    search_parser.add_argument("--embedder", default=None)
    search_parser.add_argument("--dataset", default=None)
    search_parser.add_argument("--size", type=int, default=None)

    analyze_parser = sub.add_parser("analyze", help="run an analyzer against OpenSearch")
    _add_config(analyze_parser)
    analyze_parser.add_argument("--text", required=True)
    analyze_parser.add_argument("--lang", choices=["ja", "en"], default="ja")
    analyze_parser.add_argument("--embedder", default=None)

    serve_parser = sub.add_parser("serve", help="HTTP search API")
    _add_config(serve_parser)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--embedder", default=None)
    serve_parser.add_argument("--dataset", default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    if args.command == "index":
        command_index(config, recreate=args.recreate)
    elif args.command == "eval":
        command_eval(config, output=args.output)
    elif args.command == "search":
        command_search(config, args)
    elif args.command == "analyze":
        command_analyze(config, args)
    elif args.command == "serve":
        command_serve(config, args)
    else:
        raise AssertionError(args.command)


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True)


def _backend(config: AppConfig) -> OpenSearchBackend:
    backend = OpenSearchBackend(config.opensearch)
    backend.wait_until_ready()
    return backend


def _install_pipeline(backend: OpenSearchBackend, config: AppConfig) -> None:
    body = build_rrf_pipeline(config.search.rank_constant)
    backend.put_pipeline(config.opensearch.pipeline_name, body)
    logging.info("installed search pipeline %s", config.opensearch.pipeline_name)


def command_index(config: AppConfig, *, recreate: bool) -> None:
    backend = _backend(config)
    _install_pipeline(backend, config)
    for spec in config.datasets:
        dataset = load_dataset(spec)
        logging.info(
            "loaded %s documents=%s queries=%s",
            dataset.name,
            len(dataset.documents),
            len(dataset.queries),
        )
        for embedder_spec in config.embedders:
            embedder = build_embedder(embedder_spec)
            index_dataset(backend, dataset, embedder, config, recreate=recreate)


def command_eval(config: AppConfig, *, output: str | None) -> None:
    backend = _backend(config)
    _install_pipeline(backend, config)
    reranker = build_reranker(config.reranker)
    rows = []
    dataset_meta = []
    for spec in config.datasets:
        dataset = load_dataset(spec)
        dataset_meta.append(
            {
                "name": dataset.name,
                "documents": len(dataset.documents),
                "queries": len(dataset.queries),
                "note": dataset.note,
                "stats": dataset.stats,
            }
        )
        lexical_index = lexical_index_name(config, dataset.name)
        if not backend.index_exists(lexical_index):
            raise SystemExit(
                f"missing index {lexical_index}. Run: python -m hybrid_search index "
                f"--config {config.path} --recreate"
            )
        lexical_service = SearchService(
            backend=backend,
            embedder=None,
            reranker=reranker,
            search=config.search,
            pipeline_name=config.opensearch.pipeline_name,
        )
        rows.append(
            evaluate_method(
                lexical_service,
                dataset,
                index=lexical_index,
                embedder_name="lexical",
                mode="bm25",
            )
        )
        for embedder_spec in config.embedders:
            embedder = build_embedder(embedder_spec)
            index = make_index_name(config.opensearch.index_prefix, dataset.name, embedder.name)
            if not backend.index_exists(index):
                raise SystemExit(f"missing index {index}")
            service = SearchService(
                backend=backend,
                embedder=embedder,
                reranker=reranker,
                search=config.search,
                pipeline_name=config.opensearch.pipeline_name,
            )
            for mode in ("vector", "hybrid", "hybrid_rerank"):
                rows.append(
                    evaluate_method(
                        service,
                        dataset,
                        index=index,
                        embedder_name=embedder.name,
                        mode=mode,  # type: ignore[arg-type]
                    )
                )
    markdown = format_markdown(rows)
    print(markdown)
    for item in dataset_meta:
        print(f"\n# {item['name']}\n{item['note']}")
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": str(config.path),
        "label": (
            "Measured by this process on the configured OpenSearch. "
            "Do not compare hashing or overlap rows with published BGE or MIRACL numbers."
        ),
        "search": {
            "retrieval_depth": config.search.retrieval_depth,
            "rerank_depth": config.search.rerank_depth,
            "rank_constant": config.search.rank_constant,
            "page_size": config.search.page_size,
        },
        "embedders": [
            {
                "name": spec.name,
                "provider": spec.provider,
                "model_id": spec.model_id,
                "dimension": spec.dimension,
                "prompt_style": spec.prompt_style,
            }
            for spec in config.embedders
        ],
        "reranker": {
            "provider": config.reranker.provider,
            "model_id": config.reranker.model_id,
        },
        "datasets": dataset_meta,
        "rows": [row.as_dict() for row in rows],
    }
    config.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = Path(output) if output else config.results_dir / f"{config.path.stem}-{stamp}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {dest}")


def command_search(config: AppConfig, args: argparse.Namespace) -> None:
    backend = _backend(config)
    dataset_name = args.dataset or config.datasets[0].name
    embedder = build_embedder(_select_embedder(config, args.embedder))
    reranker = build_reranker(config.reranker)
    index = make_index_name(config.opensearch.index_prefix, dataset_name, embedder.name)
    if args.mode == "bm25":
        index = lexical_index_name(config, dataset_name)
    service = SearchService(
        backend=backend,
        embedder=None if args.mode == "bm25" else embedder,
        reranker=reranker,
        search=config.search,
        pipeline_name=config.opensearch.pipeline_name,
    )
    response = service.search(
        index=index,
        query=args.query,
        mode=args.mode,
        lang=args.lang,
        limit=args.size,
    )
    print(
        json.dumps(
            {
                "lang": response.lang,
                "mode": response.mode,
                "elapsed_ms": round(response.elapsed_ms, 2),
                "engine_took_ms": response.engine_took_ms,
                "hits": [
                    {
                        "doc_id": hit.doc_id,
                        "score": hit.score,
                        "title": hit.title,
                        "lang": hit.lang,
                    }
                    for hit in response.hits
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def command_analyze(config: AppConfig, args: argparse.Namespace) -> None:
    backend = _backend(config)
    embedder_spec = _select_embedder(config, args.embedder)
    dataset_name = config.datasets[0].name
    index = make_index_name(config.opensearch.index_prefix, dataset_name, embedder_spec.name)
    if not backend.index_exists(index):
        backend.create_index(
            index,
            build_index_body(embedder_spec.dimension, config.opensearch),
            recreate=False,
        )
    analyzer = "ja_sudachi" if args.lang == "ja" else "english"
    tokens = backend.analyze(index, analyzer, args.text)
    print(json.dumps({"analyzer": analyzer, "tokens": tokens}, ensure_ascii=False, indent=2))


def command_serve(config: AppConfig, args: argparse.Namespace) -> None:
    from hybrid_search.api import serve

    serve(
        config,
        host=args.host,
        port=args.port,
        embedder_name=args.embedder,
        dataset_name=args.dataset,
    )


def _select_embedder(config: AppConfig, name: str | None):
    if name is None:
        return config.embedders[0]
    matches = [spec for spec in config.embedders if spec.name == name]
    if not matches:
        known = ", ".join(spec.name for spec in config.embedders)
        raise SystemExit(f"unknown embedder {name}. choices: {known}")
    return matches[0]
