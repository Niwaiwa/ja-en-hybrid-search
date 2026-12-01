from __future__ import annotations

from pathlib import Path

from hybrid_search.config import DatasetSpec
from hybrid_search.ingest.assemble import dataset_from_jqara_rows
from hybrid_search.ingest.download import cached_download
from hybrid_search.types import EvalDataset

_PARQUET = {
    "dev": "data/dev-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
    "unused": "data/unused-00000-of-00001.parquet",
}


def load_jqara(spec: DatasetSpec) -> EvalDataset:
    if spec.split not in _PARQUET:
        raise ValueError("JQaRA split must be dev, test, or unused")
    filename = _PARQUET[spec.split]
    url = f"https://huggingface.co/datasets/hotchpotch/JQaRA/resolve/main/{filename}"
    dest = spec.cache_dir / "jqara" / Path(filename).name
    path = cached_download(url, dest)
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is not installed. Run: pip install -e '.[eval]'") from exc
    table = pq.read_table(
        path,
        columns=["q_id", "passage_row_id", "label", "text", "title", "question"],
    )
    return dataset_from_jqara_rows(
        table.to_pylist(),
        name=spec.name,
        split=spec.split,
        protocol=spec.protocol,
        max_queries=spec.max_queries,
        max_docs=spec.max_docs,
    )
