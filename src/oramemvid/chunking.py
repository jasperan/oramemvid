"""Cutting text into frames so that an edit changes only the frames around it.

Packing paragraphs from the top would move every later cut when an early paragraph grows. Here each
cut is chosen by the text that follows it. Paragraph breaks before a heading go first, so a section
stays with its title; among equals, the break whose next characters have the smallest hash wins. Both
sides are cut again until every piece is short enough. An edit elsewhere rarely changes a choice, so
untouched paragraphs end up in the same pieces as before.
"""

import re

from oramemvid.ledger import sha256_text

_BREAKS = (
    re.compile(r"\n(?:[^\S\n]*\n)+"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])[\"')\]]*\s+|(?<=[。！？])"),
)
# A Markdown or wiki heading, or a line with a rule under it.
_HEADING = re.compile(r"#{1,6} |={2,6}[^=]|[^\n]{1,200}\n([=\-~`^])\1{2,}")
_WORD = re.compile(r"\S+")
_NOT_A_WORD = re.compile(r"\W")
_SHORTEST_SIDE = 40
_HASHED_CHARS = 64


def validate_chunking(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def _cut_at_break(text: str) -> list[str] | None:
    """Cut once between paragraphs, else between lines, else between sentences.

    Both sides keep 40 words, or a quarter of a short text, so no cut leaves a tiny piece.
    """
    total = len(text.split())
    shortest = max(1, min(_SHORTEST_SIDE, total // 4))
    for pattern in _BREAKS:
        cuts, words, counted = [], 0, 0
        for match in pattern.finditer(text):
            position = match.end()
            words += len(text[counted:position].split())
            counted = position
            if shortest <= words <= total - shortest:
                following = sha256_text(text[position:position + _HASHED_CHARS])
                cuts.append((
                    not _HEADING.match(text, position), following, abs(2 * words - total), position,
                ))
        if cuts:
            *_, cut = min(cuts)
            return [text[:cut].rstrip(), text[cut:].rstrip()]
    return None


def _cut_at_words(text: str, size: int, overlap: int) -> list[str]:
    """Windows of ``size`` words that share ``overlap`` words with the window before."""
    words = [match.span() for match in _WORD.finditer(text)]
    last = max(len(words) - overlap, 1)
    return [
        text[words[start][0]:words[min(start + size, len(words)) - 1][1]]
        for start in range(0, last, size - overlap)
    ]


def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[str]:
    """Cut text into pieces of at most ``chunk_size`` words, each a verbatim part of it.

    Neighbours share ``chunk_overlap`` words only where a sentence longer than a whole piece has to
    be cut between words. Cuts between paragraphs, lines and sentences share nothing.
    """
    validate_chunking(chunk_size, chunk_overlap)
    chunks, pending = [], [text.strip()]
    while pending:
        piece = pending.pop()
        if len(piece.split()) <= chunk_size:
            chunks += [piece] if piece else []
        elif halves := _cut_at_break(piece):
            pending += reversed(halves)
        else:
            chunks += _cut_at_words(piece, chunk_size, chunk_overlap)
    return chunks


def cut_in_two(text: str, overlap: int = 0) -> list[str]:
    """Cut a text once: at a break when it has one, else in the middle.

    Halves cut between words share ``overlap`` words, unless the text is short: dense text is halved
    many times and would be stored many times. A single word is cut after the punctuation closest
    to its middle, if there is any near it.
    """
    if halves := _cut_at_break(text):
        return halves
    words = [match.span() for match in _WORD.finditer(text)]
    if len(words) > 1:
        middle, shared = len(words) // 2, overlap if len(words) >= 4 * overlap else 0
        start = middle - shared // 2
        return [text[words[0][0]:words[start + shared - 1][1]], text[words[start][0]:words[-1][1]]]
    word = text.strip()
    middle, margin = len(word) // 2, max(1, len(word) // 4)
    marks = (mark.end() for mark in _NOT_A_WORD.finditer(word, margin, len(word) - margin))
    cut = min(marks, key=lambda position: abs(position - middle), default=middle)
    return [word[:cut], word[cut:]]
