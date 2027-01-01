"""Map a raw model answer to a label. 1 = positive, 0 = negative, None = invalid (never guessed)."""
import re


def parse_answer(text):
    words = re.findall(r"[a-z]+", text.lower())
    has_pos = "positive" in words
    has_neg = "negative" in words
    if has_pos == has_neg:   # both or neither: ambiguous
        return None
    return 1 if has_pos else 0
