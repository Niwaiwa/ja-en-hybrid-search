from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from hybrid_search.types import Language

ProtocolName = Literal["pooled", "candidate_pool"]
EmbedderProvider = Literal["hashing", "sentence_transformers"]
RerankerProvider = Literal["overlap", "bge"]
PromptStyle = Literal["none", "embeddinggemma"]


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd()


def _expect_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping")
    return value


def _require(data: dict[str, Any], keys: set[str], where: str) -> None:
    missing = sorted(keys - set(data))
    extra = sorted(set(data) - keys)
    if missing or extra:
        raise ValueError(f"{where} keys mismatch, missing={missing}, extra={extra}")


@dataclass(frozen=True)
class OpenSearchConfig:
    host: str
    port: int
    use_ssl: bool
    verify_certs: bool
    username: str
    password: str
    index_prefix: str
    pipeline_name: str
    request_timeout_sec: int
    bulk_size: int
    number_of_shards: int
    number_of_replicas: int
    hnsw_m: int
    ef_construction: int
    sudachi_resources_path: str
    sudachi_system_dict: str


@dataclass(frozen=True)
class SearchConfig:
    retrieval_depth: int
    rerank_depth: int
    page_size: int
    rank_constant: int
    ef_search: int


@dataclass(frozen=True)
class EmbedderSpec:
    name: str
    provider: EmbedderProvider
    dimension: int
    seed: int
    model_id: str
    prompt_style: PromptStyle
    device: str
    batch_size: int
    max_length: int
    normalize: bool


@dataclass(frozen=True)
class RerankerSpec:
    provider: RerankerProvider
    model_id: str
    device: str
    batch_size: int
    max_length: int


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    kind: Literal["sample", "jqara", "miracl"]
    protocol: ProtocolName
    path: Path | None
    split: str
    lang: Language | None
    max_queries: int | None
    max_docs: int | None
    max_scan_passages: int | None
    cache_dir: Path


@dataclass(frozen=True)
class AppConfig:
    path: Path
    repo_root: Path
    opensearch: OpenSearchConfig
    search: SearchConfig
    embedders: list[EmbedderSpec]
    reranker: RerankerSpec
    datasets: list[DatasetSpec]
    results_dir: Path


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = _expect_mapping(raw, "config")
    _require(
        data,
        {"opensearch", "search", "embedders", "reranker", "datasets", "results_dir"},
        "config",
    )
    repo_root = find_repo_root(config_path.parent)
    results_dir = _resolve(repo_root, str(data["results_dir"]))
    return AppConfig(
        path=config_path,
        repo_root=repo_root,
        opensearch=_apply_verify_certs_override(
            _load_opensearch(_expect_mapping(data["opensearch"], "opensearch"))
        ),
        search=_load_search(_expect_mapping(data["search"], "search")),
        embedders=_load_embedders(data["embedders"]),
        reranker=_load_reranker(_expect_mapping(data["reranker"], "reranker")),
        datasets=_load_datasets(data["datasets"], repo_root),
        results_dir=results_dir,
    )


def _apply_verify_certs_override(config: OpenSearchConfig) -> OpenSearchConfig:
    raw = os.environ.get("OPENSEARCH_VERIFY_CERTS")
    if raw is None or raw.strip() == "":
        return config
    return replace(config, verify_certs=_parse_bool(raw, "OPENSEARCH_VERIFY_CERTS"))


def _parse_bool(value: str, where: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{where} must be true or false, got {value!r}")


def _resolve(repo_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def _load_opensearch(data: dict[str, Any]) -> OpenSearchConfig:
    _require(
        data,
        {
            "host",
            "port",
            "use_ssl",
            "verify_certs",
            "username",
            "password",
            "index_prefix",
            "pipeline_name",
            "request_timeout_sec",
            "bulk_size",
            "number_of_shards",
            "number_of_replicas",
            "hnsw_m",
            "ef_construction",
            "sudachi_resources_path",
            "sudachi_system_dict",
        },
        "opensearch",
    )
    return OpenSearchConfig(
        host=str(data["host"]),
        port=int(data["port"]),
        use_ssl=bool(data["use_ssl"]),
        verify_certs=bool(data["verify_certs"]),
        username=str(data["username"]),
        password=str(data["password"]),
        index_prefix=str(data["index_prefix"]),
        pipeline_name=str(data["pipeline_name"]),
        request_timeout_sec=int(data["request_timeout_sec"]),
        bulk_size=int(data["bulk_size"]),
        number_of_shards=int(data["number_of_shards"]),
        number_of_replicas=int(data["number_of_replicas"]),
        hnsw_m=int(data["hnsw_m"]),
        ef_construction=int(data["ef_construction"]),
        sudachi_resources_path=str(data["sudachi_resources_path"]),
        sudachi_system_dict=str(data["sudachi_system_dict"]),
    )


def _load_search(data: dict[str, Any]) -> SearchConfig:
    _require(
        data,
        {"retrieval_depth", "rerank_depth", "page_size", "rank_constant", "ef_search"},
        "search",
    )
    search = SearchConfig(
        retrieval_depth=int(data["retrieval_depth"]),
        rerank_depth=int(data["rerank_depth"]),
        page_size=int(data["page_size"]),
        rank_constant=int(data["rank_constant"]),
        ef_search=int(data["ef_search"]),
    )
    if search.retrieval_depth < 1:
        raise ValueError("search.retrieval_depth must be >= 1")
    if not 0 <= search.rerank_depth <= search.retrieval_depth:
        raise ValueError("search.rerank_depth must be between 0 and retrieval_depth")
    if not 1 <= search.page_size <= search.retrieval_depth:
        raise ValueError("search.page_size must be between 1 and retrieval_depth")
    if not 1 <= search.rank_constant <= 10000:
        raise ValueError("search.rank_constant must be in [1, 10000]")
    return search


def _load_embedders(value: Any) -> list[EmbedderSpec]:
    if not isinstance(value, list) or not value:
        raise ValueError("embedders must be a non-empty list")
    specs: list[EmbedderSpec] = []
    names: set[str] = set()
    for index, item in enumerate(value):
        data = _expect_mapping(item, f"embedders[{index}]")
        _require(
            data,
            {
                "name",
                "provider",
                "dimension",
                "seed",
                "model_id",
                "prompt_style",
                "device",
                "batch_size",
                "max_length",
                "normalize",
            },
            f"embedders[{index}]",
        )
        name = str(data["name"])
        if name in names:
            raise ValueError(f"duplicate embedder name: {name}")
        names.add(name)
        provider = str(data["provider"])
        if provider not in {"hashing", "sentence_transformers"}:
            raise ValueError(f"unsupported embedder provider: {provider}")
        prompt_style = str(data["prompt_style"])
        if prompt_style not in {"none", "embeddinggemma"}:
            raise ValueError(f"unsupported prompt_style: {prompt_style}")
        specs.append(
            EmbedderSpec(
                name=name,
                provider=provider,  # type: ignore[arg-type]
                dimension=int(data["dimension"]),
                seed=int(data["seed"]),
                model_id=str(data["model_id"]),
                prompt_style=prompt_style,  # type: ignore[arg-type]
                device=str(data["device"]),
                batch_size=int(data["batch_size"]),
                max_length=int(data["max_length"]),
                normalize=bool(data["normalize"]),
            )
        )
    return specs


def _load_reranker(data: dict[str, Any]) -> RerankerSpec:
    _require(
        data,
        {"provider", "model_id", "device", "batch_size", "max_length"},
        "reranker",
    )
    provider = str(data["provider"])
    if provider not in {"overlap", "bge"}:
        raise ValueError(f"unsupported reranker provider: {provider}")
    model_id = str(data["model_id"])
    if provider == "bge" and model_id != "BAAI/bge-reranker-v2-m3":
        raise ValueError("reranker.provider bge requires model_id BAAI/bge-reranker-v2-m3")
    return RerankerSpec(
        provider=provider,  # type: ignore[arg-type]
        model_id=model_id,
        device=str(data["device"]),
        batch_size=int(data["batch_size"]),
        max_length=int(data["max_length"]),
    )


def _load_datasets(value: Any, repo_root: Path) -> list[DatasetSpec]:
    if not isinstance(value, list) or not value:
        raise ValueError("datasets must be a non-empty list")
    specs: list[DatasetSpec] = []
    for index, item in enumerate(value):
        data = _expect_mapping(item, f"datasets[{index}]")
        _require(
            data,
            {
                "name",
                "kind",
                "protocol",
                "path",
                "split",
                "lang",
                "max_queries",
                "max_docs",
                "max_scan_passages",
                "cache_dir",
            },
            f"datasets[{index}]",
        )
        kind = str(data["kind"])
        if kind not in {"sample", "jqara", "miracl"}:
            raise ValueError(f"unsupported dataset kind: {kind}")
        protocol = str(data["protocol"])
        if protocol not in {"pooled", "candidate_pool"}:
            raise ValueError(f"unsupported protocol: {protocol}")
        lang = data["lang"]
        if lang is not None and lang not in {"ja", "en"}:
            raise ValueError(f"unsupported dataset lang: {lang}")
        if kind == "miracl" and lang not in {"ja", "en"}:
            raise ValueError("miracl datasets require lang ja or en")
        if kind == "sample" and not data["path"]:
            raise ValueError("sample datasets require path")
        path = _resolve(repo_root, str(data["path"])) if data["path"] else None
        specs.append(
            DatasetSpec(
                name=str(data["name"]),
                kind=kind,  # type: ignore[arg-type]
                protocol=protocol,  # type: ignore[arg-type]
                path=path,
                split=str(data["split"]),
                lang=lang,
                max_queries=_optional_int(data["max_queries"]),
                max_docs=_optional_int(data["max_docs"]),
                max_scan_passages=_optional_int(data["max_scan_passages"]),
                cache_dir=_resolve(repo_root, str(data["cache_dir"])),
            )
        )
    return specs


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)
