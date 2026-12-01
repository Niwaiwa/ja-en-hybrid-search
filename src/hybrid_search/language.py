from __future__ import annotations

import re

from hybrid_search.types import Language

# Hiragana, katakana, and CJK unified ideographs. A single such character is
# enough to route the query at the Japanese analyzer. Mixed text ("OpenSearch の
# k-NN") is treated as Japanese because the lexical signal we need is Sudachi.
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def detect_lang(text: str) -> Language:
    if _JAPANESE.search(text):
        return "ja"
    return "en"


def lexical_field(lang: Language) -> str:
    if lang == "ja":
        return "text_ja"
    if lang == "en":
        return "text_en"
    raise ValueError(f"unsupported language: {lang}")
