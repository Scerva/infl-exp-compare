from src.text.clean import normalize_text


def test_normalize_text_collapses_whitespace():
    assert normalize_text("Hello   World") == "Hello World"


def test_normalize_text_collapses_blank_lines():
    assert normalize_text("line1\n\n\n\nline2") == "line1\n\nline2"


def test_normalize_text_strips_leading_trailing_whitespace():
    assert normalize_text("  hello  ") == "hello"


def test_normalize_text_empty_string():
    assert normalize_text("") == ""
    assert normalize_text(None) == ""


def test_normalize_text_is_idempotent():
    text = "Some   text\n\n\nwith   spacing"
    once = normalize_text(text)
    twice = normalize_text(once)
    assert once == twice
