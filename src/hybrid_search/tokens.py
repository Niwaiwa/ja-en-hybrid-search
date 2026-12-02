from __future__ import annotations

import re

# Latin/number words stay whole. Each kana or kanji character is its own token,
# and consecutive CJK characters also emit a bigram so overlap and the hashing
# embedder have a slightly wider feature than unigrams.
_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u3040-\u30ff\u3400-\u9fff]")


def tokens(text: str) -> list[str]:
    raw = _TOKEN.findall(text.lower())
    out: list[str] = []
    cjk: list[str] = []

    def flush() -> None:
        nonlocal cjk
        if len(cjk) >= 2:
            out.extend(left + right for left, right in zip(cjk, cjk[1:], strict=False))
        cjk = []

    for tok in raw:
        if len(tok) == 1 and ord(tok) > 127:
            cjk.append(tok)
            out.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return out or ["<empty>"]
