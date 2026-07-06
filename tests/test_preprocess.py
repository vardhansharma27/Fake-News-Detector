from backend.preprocess import combine_title_text, strip_source_cues, wordopt


def test_wordopt_lowercases_and_removes_urls():
    text = "HELLO https://example.com WORLD"
    result = wordopt(text)
    assert "hello" in result
    assert "https" not in result


def test_wordopt_removes_newlines():
    assert "\n" not in wordopt("line one\nline two")


def test_combine_title_text():
    combined = combine_title_text("Breaking News", "Article body here.")
    assert combined == "Breaking News Article body here."


def test_wordopt_handles_non_string():
    assert wordopt(12345) == ""


def test_strip_source_cues_removes_reuters_byline():
    text = "WASHINGTON (Reuters) - The Pentagon said on Friday that policy changed."
    cleaned = strip_source_cues(text)
    assert "reuters" not in cleaned.lower()
    assert "Pentagon" in cleaned
