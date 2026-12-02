from __future__ import annotations

import time

from opensearchpy import OpenSearch

from hybrid_search.config import OpenSearchConfig
from hybrid_search.types import SearchHit


class OpenSearchBackend:
    def __init__(self, config: OpenSearchConfig) -> None:
        auth = None
        if config.username:
            auth = (config.username, config.password)
        self.client = OpenSearch(
            hosts=[{"host": config.host, "port": config.port}],
            http_auth=auth,
            use_ssl=config.use_ssl,
            verify_certs=config.verify_certs,
            ssl_show_warn=not config.verify_certs,
            timeout=config.request_timeout_sec,
        )

    def wait_until_ready(self, timeout_sec: float = 120) -> None:
        deadline = time.monotonic() + timeout_sec
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                if self.client.ping():
                    return
            except Exception as exc:
                last_error = exc
            time.sleep(2)
        raise TimeoutError(f"OpenSearch did not become ready: {last_error}")

    def put_pipeline(self, name: str, body: dict) -> None:
        self.client.transport.perform_request("PUT", f"/_search/pipeline/{name}", body=body)

    def index_exists(self, name: str) -> bool:
        return bool(self.client.indices.exists(index=name))

    def delete_index(self, name: str) -> None:
        if self.index_exists(name):
            self.client.indices.delete(index=name)

    def create_index(self, name: str, body: dict, recreate: bool) -> None:
        if self.index_exists(name) and recreate:
            self.client.indices.delete(index=name)
        if not self.index_exists(name):
            self.client.indices.create(index=name, body=body)

    def vector_dimension(self, name: str) -> int | None:
        mapping = self.client.indices.get_mapping(index=name)
        for payload in mapping.values():
            embedding = payload.get("mappings", {}).get("properties", {}).get("embedding", {})
            if "dimension" in embedding:
                return int(embedding["dimension"])
        return None

    def bulk(self, actions: list[dict]) -> None:
        from opensearchpy.helpers import bulk

        bulk(self.client, actions, refresh=False, raise_on_error=True)

    def refresh(self, name: str) -> None:
        self.client.indices.refresh(index=name)

    def search(
        self,
        index: str,
        body: dict,
        pipeline: str | None,
    ) -> tuple[list[SearchHit], int]:
        params = {"search_pipeline": pipeline} if pipeline else None
        response = self.client.transport.perform_request(
            "POST",
            f"/{index}/_search",
            params=params,
            body=body,
        )
        hits: list[SearchHit] = []
        for hit in response["hits"]["hits"]:
            source = hit.get("_source") or {}
            hits.append(
                SearchHit(
                    doc_id=str(hit["_id"]),
                    score=float(hit.get("_score") or 0.0),
                    title=str(source.get("title") or ""),
                    text=str(source.get("text") or ""),
                    lang=str(source.get("lang") or ""),
                )
            )
        return hits, int(response.get("took") or 0)

    def analyze(self, index: str, analyzer: str, text: str) -> list[str]:
        response = self.client.indices.analyze(
            index=index, body={"analyzer": analyzer, "text": text}
        )
        return [str(token["token"]) for token in response["tokens"]]

    def plugin_names(self) -> list[str]:
        rows = self.client.cat.plugins(format="json")
        return [str(row.get("component") or "") for row in rows]
