from __future__ import annotations

from hybrid_search.config import DatasetSpec
from hybrid_search.types import EvalDataset


def load_dataset(spec: DatasetSpec) -> EvalDataset:
    if spec.kind == "sample":
        if spec.path is None:
            raise ValueError("sample dataset is missing path")
        from hybrid_search.ingest.sample import load_sample

        return load_sample(spec.path, spec.name)
    if spec.kind == "jqara":
        from hybrid_search.ingest.jqara import load_jqara

        return load_jqara(spec)
    if spec.kind == "miracl":
        from hybrid_search.ingest.miracl import load_miracl

        return load_miracl(spec)
    raise ValueError(f"unsupported dataset kind: {spec.kind}")
