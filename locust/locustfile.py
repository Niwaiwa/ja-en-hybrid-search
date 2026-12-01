"""Gradual load test for the search API.

Run after `python -m hybrid_search serve --config config/sample.yaml`:

    locust -f locust/locustfile.py --headless --host http://localhost:8000

Locust prints failure rate and latency percentiles. The shape below ramps
users instead of starting at the peak. A LoadTestShape ignores `-u` / `-r`.
"""

from __future__ import annotations

import random

from locust import HttpUser, LoadTestShape, between, task

QUERIES = [
    "Sudachi の分割モード",
    "RRF で BM25 とベクトルを融合する",
    "再ランキングは上位何件か",
    "reciprocal rank fusion rank constant",
    "english analyzer stemming",
    "lucene hnsw cosine",
]


class SearchUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task
    def search(self) -> None:
        query = random.choice(QUERIES)
        self.client.post(
            "/search",
            json={"query": query, "mode": "hybrid", "lang": "auto", "size": 5},
            name="/search",
        )


class GradualRamp(LoadTestShape):
    """Reach 5, then 15, then 30 users, and stop after two minutes."""

    stages = (
        (30, 5, 1),
        (70, 15, 1),
        (120, 30, 2),
    )

    def tick(self) -> tuple[int, float] | None:
        run_time = self.get_run_time()
        for duration, users, spawn_rate in self.stages:
            if run_time < duration:
                return users, spawn_rate
        return None
