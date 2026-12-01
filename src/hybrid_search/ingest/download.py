from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path


def cached_download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ja-en-hybrid-search/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp.replace(dest)
    return dest


def read_text(url: str, dest: Path) -> str:
    return cached_download(url, dest).read_text(encoding="utf-8")


def huggingface_file_names(repo_id: str) -> list[str]:
    request = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{repo_id}",
        headers={"User-Agent": "ja-en-hybrid-search/0.1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    return [str(item["rfilename"]) for item in payload.get("siblings", [])]
