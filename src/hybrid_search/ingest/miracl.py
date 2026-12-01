from __future__ import annotations

import gzip
import json
from pathlib import Path

from hybrid_search.config import DatasetSpec
from hybrid_search.ingest.assemble import (
    dataset_from_miracl_parts,
    parse_qrels,
    parse_topics,
)
from hybrid_search.ingest.download import cached_download, huggingface_file_names, read_text
from hybrid_search.types import EvalDataset, Language


def load_miracl(spec: DatasetSpec) -> EvalDataset:
    if spec.lang not in {"ja", "en"}:
        raise ValueError("miracl lang must be ja or en")
    if spec.split != "dev":
        raise ValueError(
            "only the MIRACL dev split is loaded; test labels are not in the public qrels used here"
        )
    lang: Language = spec.lang
    topics_name = f"topics.miracl-v1.0-{lang}-dev.tsv"
    qrels_name = f"qrels.miracl-v1.0-{lang}-dev.tsv"
    topics_url = (
        "https://huggingface.co/datasets/miracl/miracl/resolve/main/"
        f"miracl-v1.0-{lang}/topics/{topics_name}"
    )
    qrels_url = (
        "https://huggingface.co/datasets/miracl/miracl/resolve/main/"
        f"miracl-v1.0-{lang}/qrels/{qrels_name}"
    )
    topics = parse_topics(read_text(topics_url, spec.cache_dir / "miracl" / topics_name))
    qrels = parse_qrels(read_text(qrels_url, spec.cache_dir / "miracl" / qrels_name))
    return dataset_from_miracl_parts(
        topics,
        qrels,
        _iter_passages(lang, spec),
        name=spec.name,
        lang=lang,
        protocol=spec.protocol,
        max_queries=spec.max_queries,
        max_docs=spec.max_docs,
        max_scan_passages=spec.max_scan_passages,
    )


def _iter_passages(lang: Language, spec: DatasetSpec):
    prefix = f"miracl-corpus-v1.0-{lang}/docs-"
    names = sorted(
        name
        for name in huggingface_file_names("miracl/miracl-corpus")
        if name.startswith(prefix) and name.endswith(".jsonl.gz")
    )
    if not names:
        raise RuntimeError(f"no MIRACL corpus shards found for {lang}")
    for name in names:
        url = f"https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/{name}"
        dest = spec.cache_dir / "miracl-corpus" / lang / Path(name).name
        path = cached_download(url, dest)
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "docid" not in row:
                    raise ValueError(
                        "MIRACL passage is missing docid; keys=" + ",".join(sorted(row))
                    )
                yield row
