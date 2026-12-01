from __future__ import annotations

import re

from hybrid_search.config import OpenSearchConfig


def make_index_name(prefix: str, dataset: str, embedder: str) -> str:
    raw = f"{prefix}-{dataset}-{embedder}".lower()
    safe = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-")
    if not safe:
        raise ValueError("index name is empty")
    return safe[:200]


def build_index_body(dimension: int, opensearch: OpenSearchConfig) -> dict:
    """One index, per-language lexical fields, one shared k-NN field.

    A hybrid query with the score-ranker processor is single-index, so Japanese
    and English stay in separate analyzed fields instead of separate indices.
    """
    if dimension < 2:
        raise ValueError("knn dimension must be >= 2")
    system_dict = opensearch.sudachi_system_dict.replace('"', "")
    additional = f'{{"systemDict":"{system_dict}"}}'
    return {
        "settings": {
            "index": {
                "knn": True,
                "number_of_shards": opensearch.number_of_shards,
                "number_of_replicas": opensearch.number_of_replicas,
                "knn.algo_param.ef_search": 100,
            },
            "analysis": {
                "tokenizer": {
                    "sudachi_tokenizer": {
                        "type": "sudachi_tokenizer",
                        "split_mode": "C",
                        "discard_punctuation": True,
                        "resources_path": opensearch.sudachi_resources_path,
                        "additional_settings": additional,
                    }
                },
                "filter": {
                    "sudachi_search_split": {
                        "type": "sudachi_split",
                        "mode": "search",
                    },
                    "sudachi_pos_filter": {
                        "type": "sudachi_part_of_speech",
                        "stoptags": ["助詞", "助動詞", "補助記号"],
                    },
                },
                "analyzer": {
                    "ja_sudachi": {
                        "type": "custom",
                        "tokenizer": "sudachi_tokenizer",
                        "filter": [
                            "sudachi_search_split",
                            "sudachi_baseform",
                            "sudachi_normalizedform",
                            "sudachi_pos_filter",
                            "sudachi_ja_stop",
                            "lowercase",
                        ],
                    }
                },
            },
        },
        "mappings": {
            "_source": {"excludes": ["embedding", "text_ja", "text_en"]},
            "properties": {
                "doc_id": {"type": "keyword"},
                "lang": {"type": "keyword"},
                "title": {"type": "text", "index": False},
                "text": {"type": "text", "index": False},
                "text_ja": {"type": "text", "analyzer": "ja_sudachi"},
                "text_en": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dimension,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene",
                        "parameters": {
                            "ef_construction": opensearch.ef_construction,
                            "m": opensearch.hnsw_m,
                        },
                    },
                },
            },
        },
    }
