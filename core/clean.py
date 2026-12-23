import re


def is_junk(text):
    """True for chunks that are not useful text: very short, symbols, references."""
    words = text.split()
    if len(words) < 40:
        return True
    letters = sum(ch.isalpha() for ch in text)
    if letters / max(1, len(text)) < 0.6:  # mostly numbers and symbols
        return True
    numbered = len(re.findall(r"\[\d+\]", text))
    years = len(re.findall(r"\b(?:19|20)\d\d\b", text))
    if numbered >= 5 or years >= 6:  # looks like a reference list
        return True
    return False
