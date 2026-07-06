import re

# Agency / byline cues common in genuine political wire copy.
SOURCE_CUE_PATTERNS = [
    r"\b(?:washington|new york|london|beijing|moscow|paris|berlin)\s*\([^)]*reuters[^)]*\)\s*-?\s*",
    r"\([^)]*reuters[^)]*\)\s*-?\s*",
    r"\breuters\s*[-:]\s*",
    r"\b\(reuters\)\b",
    r"\breuters\b",
    r"\bassociated press\b",
    r"\b\bap\b\s*[-:]\s*",
    r"\bby\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b",
]


def wordopt(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d", "", text)
    text = re.sub(r"\n", "", text)
    return text


def combine_title_text(title, text):
    title = "" if not isinstance(title, str) else title
    text = "" if not isinstance(text, str) else text
    return f"{title} {text}".strip()


def strip_source_cues(text):
    """Remove agency bylines / wire-service cues used in style-leakage analysis."""
    if not isinstance(text, str):
        text = str(text)

    cleaned = text
    for pattern in SOURCE_CUE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
