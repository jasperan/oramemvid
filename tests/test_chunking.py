import random
import re

import pytest

from oramemvid.chunking import chunk_text, cut_in_two
from oramemvid.ingest import extract_text

_random = random.Random(11)
_VOCABULARY = [f"{a}{b}" for a in ("har", "led", "tide", "fro", "mar") for b in ("bour", "ger", "mark", "st", "ket")]


def _sentence(words):
    return " ".join(_random.choice(_VOCABULARY) for _ in range(words)).capitalize() + "."


def _paragraph():
    return " ".join(_sentence(_random.randint(5, 20)) for _ in range(_random.randint(1, 6)))


PARAGRAPHS = [_paragraph() for _ in range(120)]
TEXT = "\n\n".join(PARAGRAPHS)


def _one_space(text):
    return " ".join(text.split())


def test_pieces_are_whole_paragraphs_and_keep_their_breaks():
    chunks = chunk_text(TEXT, 200, 20)
    assert "\n\n".join(chunks) == TEXT
    assert all(len(chunk.split()) <= 200 for chunk in chunks)
    assert min(len(chunk.split()) for chunk in chunks) >= 40


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: ["A new first paragraph.", *p],
        lambda p: [p[0], p[1] + " One more sentence.", *p[2:]],
        lambda p: [p[0], *p[2:]],
        lambda p: [*p[:3], *(_paragraph() for _ in range(5)), *p[3:]],
    ],
    ids=["add", "extend", "remove", "add five"],
)
def test_an_early_edit_leaves_later_pieces_alone(edit):
    before = chunk_text(TEXT, 200, 20)
    after = chunk_text("\n\n".join(edit(PARAGRAPHS)), 200, 20)
    assert len(set(after) - set(before)) <= 5
    assert after[len(after) // 2:] == before[-(len(after) - len(after) // 2):]


def test_a_text_of_one_piece_is_kept_as_it_is():
    assert chunk_text("  one\n\n  two\tthree \n") == ["one\n\n  two\tthree"]
    assert chunk_text(" \n ") == []


def test_long_paragraphs_are_cut_at_lines_then_sentences_then_words():
    lines = "\n".join("  " + " ".join(["row"] * 9 + [str(n)]) for n in range(40))
    assert set("\n".join(chunk_text(lines, 100, 10)).split("\n")) == set(lines.strip().split("\n")) | {
        line for line in lines.split("\n")[1:]
    }
    sentences = " ".join(_sentence(15) for _ in range(40))
    chunks = chunk_text(sentences, 100, 10)
    assert _one_space(" ".join(chunks)) == sentences
    assert all(chunk.endswith(".") for chunk in chunks)
    words = " ".join(f"w{n}" for n in range(25))
    assert [chunk.split() for chunk in chunk_text(words, 10, 3)] == [
        words.split()[start:start + 10] for start in (0, 7, 14, 21)
    ]


@pytest.mark.parametrize("title", ["## Part {}", "== Part {} ==", "Part {}\n------"])
def test_sections_start_with_their_heading(title):
    sections = ["\n\n".join([title.format(n), _sentence(30), _sentence(30)]) for n in range(20)]
    chunks = chunk_text("\n\n".join(sections), 100, 10)
    starts = {title.format(n) for n in range(20)}
    assert all(any(chunk.startswith(start) for start in starts) for chunk in chunks)


def test_only_a_cut_between_words_repeats_words():
    text = "\n\n".join([_paragraph(), " ".join(f"w{n}" for n in range(150)), *PARAGRAPHS[:5]])
    words = [word for chunk in chunk_text(text, 100, 20) for word in chunk.split()]
    repeated = {word for word in words if re.fullmatch(r"w\d+", word) and words.count(word) > 1}
    assert repeated
    assert len(words) == len(text.split()) + len(repeated)


def test_windows_line_ends_and_spaces_on_blank_lines_are_paragraph_breaks():
    for blank in ("\r\n\r\n", "\n \t\n", "\n\n\n\n"):
        chunks = chunk_text(blank.join(PARAGRAPHS), 200, 20)
        assert len(chunks) > 10
        assert blank.join(chunks) == blank.join(PARAGRAPHS)


def test_equal_paragraphs_are_cut_evenly():
    chunks = chunk_text("\n\n".join(["same words again and again"] * 20_000), 100, 10)
    assert {len(chunk.split()) for chunk in chunks} <= set(range(40, 101))


def test_a_rejected_piece_is_cut_at_its_paragraphs_too():
    left, right = cut_in_two("\n\n".join(PARAGRAPHS[:10]), overlap=10)
    assert "\n\n".join([left, right]) == "\n\n".join(PARAGRAPHS[:10])


# --- Extracted files ---


def test_pdf_paragraphs_are_separated_by_blank_lines(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "two.pdf"
    doc = pymupdf.open()
    for page_text in (("First paragraph\nwraps here.", "Second paragraph."), ("Next page.",)):
        page = doc.new_page()
        for n, text in enumerate(page_text):
            page.insert_text((72, 100 + 120 * n), text)
    doc.save(path)
    assert extract_text(str(path)) == "First paragraph\nwraps here.\n\nSecond paragraph.\n\nNext page."


def test_docx_paragraphs_are_separated_by_blank_lines(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "two.docx"
    doc = docx.Document()
    for text in ("First.", "", "Second\nline."):
        doc.add_paragraph(text)
    doc.save(path)
    assert extract_text(str(path)) == "First.\n\nSecond\nline."


def test_xlsx_rows_are_lines_and_sheets_are_paragraphs(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "two.xlsx"
    book = openpyxl.Workbook()
    book.active.append(["city", "ships"])
    book.active.append(["Porto", 3])
    book.create_sheet("empty")
    book.create_sheet("more").append(["Lisbon", None, 5])
    book.save(path)
    assert extract_text(str(path)) == "city | ships\nPorto | 3\n\nLisbon | 5"


def test_pptx_shapes_are_lines_and_slides_are_paragraphs(tmp_path):
    pptx = pytest.importorskip("pptx")
    path = tmp_path / "two.pptx"
    deck = pptx.Presentation()
    for title, body in (("Plan", "one\ntwo\vstill two"), ("Next", "three")):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    deck.save(path)
    assert extract_text(str(path)) == "Plan\none\ntwo\nstill two\n\nNext\nthree"
