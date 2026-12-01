from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def dcg(gains: Sequence[float], k: int) -> float:
    total = 0.0
    for index, gain in enumerate(gains[:k]):
        total += (2.0**gain - 1.0) / math.log2(index + 2)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    gains: list[float] = []
    seen: set[str] = set()
    for doc_id in ranked_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        gains.append(float(qrels.get(doc_id, 0)))
        if len(gains) >= k:
            break
    ideal = sorted((float(rel) for rel in qrels.values() if rel > 0), reverse=True)
    ideal_dcg = dcg(ideal, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg(gains, k) / ideal_dcg


def recall_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    seen: list[str] = []
    for doc_id in ranked_ids:
        if doc_id in seen:
            continue
        seen.append(doc_id)
        if len(seen) >= k:
            break
    hits = sum(1 for doc_id in seen if doc_id in relevant)
    return hits / len(relevant)


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))
