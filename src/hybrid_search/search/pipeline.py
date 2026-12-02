from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


def pipeline_template_path() -> Path:
    return Path(__file__).resolve().parents[1] / "resources" / "rrf_pipeline.json"


@lru_cache(maxsize=1)
def load_pipeline_template() -> dict:
    return json.loads(pipeline_template_path().read_text(encoding="utf-8"))


def build_rrf_pipeline(rank_constant: int) -> dict:
    """Return the OpenSearch search-pipeline body.

    Combination stays `technique: rrf` inside `score-ranker-processor`.
    This function only fills the rank constant from config.
    """
    if not 1 <= rank_constant <= 10000:
        raise ValueError("rank_constant must be in [1, 10000]")
    body = json.loads(json.dumps(load_pipeline_template()))
    combination = body["phase_results_processors"][0]["score-ranker-processor"]["combination"]
    if combination.get("technique") != "rrf":
        raise ValueError("pipeline template must use technique rrf")
    combination["rank_constant"] = rank_constant
    return body
