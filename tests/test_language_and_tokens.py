from hybrid_search.language import detect_lang, lexical_field
from hybrid_search.tokens import tokens


def test_language_detection() -> None:
    assert detect_lang("東京の検索") == "ja"
    assert detect_lang("OpenSearch の k-NN") == "ja"
    assert detect_lang("hybrid search") == "en"
    assert detect_lang("") == "en"
    assert lexical_field("ja") == "text_ja"
    assert lexical_field("en") == "text_en"


def test_tokens_keep_latin_words_and_cjk_bigrams() -> None:
    assert "sudachi" in tokens("Sudachi 分割")
    assert "分割" in tokens("Sudachi 分割")
    assert tokens("") == ["<empty>"]
