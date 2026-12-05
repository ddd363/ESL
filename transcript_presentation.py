"""Display-only sentence formatting for Chrome's canonical transcript segments."""

from itertools import groupby
import re
from typing import NamedTuple

TITLES = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st"}
ABBREVIATIONS = TITLES | {"e.g", "i.e", "etc", "vs", "a.m", "p.m"}
CLOSERS = "\"'”’)]}"
PARAGRAPH_WORDS = 34
CLAUSE_WRAP_WORDS = 48
MAX_PARAGRAPH_WORDS = 64
INITIAL = re.compile(r"^[^\w]*([^\W\d_])")
INITIALS = re.compile(r"(?:[a-z]\.){1,4}\Z", re.IGNORECASE)


class _Token(NamedTuple):
    word: str
    mark: str
    segment: int
    offset: int


class Fragment(NamedTuple):
    segment: int
    offset: int
    text: str


def _tokens(turn, index):
    raw = str(turn.get("raw_text", turn.get("text")) or "").split()
    display = str(turn.get("text") or "").split()
    aligned = turn.get("punctuation") == "local_restoration" and len(raw) == len(display)
    if aligned:
        for original, formatted in zip(raw, display):
            if formatted != original and not (original[-1].isalnum() and formatted[:-1] == original and formatted[-1] in ".,?"):
                aligned = False
                break
    return [
        _Token(word, display[offset][len(word):] if aligned else "", index, offset)
        for offset, word in enumerate(raw)
    ]


def _base(word):
    return word.strip("\"'“”‘’").rstrip(".,?!;:").casefold()


def _display_word(token, previous, following):
    word, mark = token.word, token.mark
    if mark and following:
        # Filter added model artifacts such as "I, think", "Where, did", and "Mr. Wong".
        stem, next_word = _base(word), _base(following)
        if (stem in ABBREVIATIONS
                or (stem == "i" and next_word != "i" and _base(previous) not in {"do", "did", "can", "than"})
                or (mark == "," and stem in {"where", "what", "why", "when", "who", "how"}
                    and next_word in {"is", "are", "was", "were", "did", "do", "does", "can", "could", "would", "should"})):
            mark = ""
    return word + mark


def _sentence_end(word):
    tail = word.rstrip(CLOSERS)
    if tail.endswith(("?", "!", "…")):
        return True
    if not tail.endswith("."):
        return False
    bare = tail.lstrip("\"'“‘([{").casefold()
    return bare[:-1] not in ABBREVIATIONS and not INITIALS.fullmatch(bare)


def _capitalize(word):
    match = INITIAL.match(word)
    if match:
        letter = match[1].upper()
        if len(letter) == 1:
            return word[:match.start(1)] + letter + word[match.end(1):]
    return word


def speaker_paragraphs(turns, *, sentence_start=True):
    """Lay out consecutive turns from one speaker, retaining their original token positions."""
    tokens = [token for index, turn in turns for token in _tokens(turn, index)]
    paragraph = []
    for index, token in enumerate(tokens):
        previous = tokens[index - 1].word if index else ""
        following = tokens[index + 1].word if index + 1 < len(tokens) else ""
        word = _display_word(token, previous, following)
        if sentence_start:
            word = _capitalize(word)
        end = _sentence_end(word)
        if any(char.isalnum() for char in token.word) or end:
            sentence_start = end
        paragraph.append((token, word))
        length = len(paragraph)
        if (length >= MAX_PARAGRAPH_WORDS
                or (length >= PARAGRAPH_WORDS and end)
                or (length >= CLAUSE_WRAP_WORDS and word.rstrip(CLOSERS).endswith((",", ";", ":")))):
            yield _fragments(paragraph)
            paragraph = []
    if paragraph:
        yield _fragments(paragraph)


def _fragments(paragraph):
    result = []
    for segment, group in groupby(paragraph, key=lambda pair: pair[0].segment):
        words = list(group)
        result.append(Fragment(segment, words[0][0].offset, " ".join(word for _, word in words)))
    return result
