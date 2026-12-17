"""
Chunking (modules/text_processing): every chunk fits RAG_CHUNK_SIZE — overlap
included, so a dense OCR table never pushes a chunk past the embedding model's
token limit — no line is lost or reordered, a page that cleaning emptied on
purpose indexes nothing, and cleaning stays linear on long header-heavy pages.

Pure text processing: no models, no app.
"""

from __future__ import annotations

import copy
import random
import time

import pytest

import config
from modules import text_processing as tp

DEVANAGARI = "पॉलिसी क्रमांक समाप्ती तारीख विमा रक्कम नूतनीकरण"
TAMIL = "காப்பீட்டு எண் காலாவதி தேதி தொகை"


def chunk(text: str) -> list[str]:
    return tp._chunk_lines(text.splitlines())


def assert_lines_in_order(lines: list[str], chunks: list[str], size: int | None = None) -> None:
    """Every non-blank line appears whole in the chunks, each after the one
    before it (overlap repeats a line in the next chunk; the search simply moves
    forward, so a repeat never counts as a line out of order). A line longer than
    `size` is split mid-line by design, so for it every word must appear, in order."""
    chunk_index, offset = 0, 0
    for line in lines:
        needle = line.strip()
        if not needle:
            continue
        for piece in (needle.split() if size and len(needle) > size else [needle]):
            while chunk_index < len(chunks):
                found = chunks[chunk_index].find(piece, offset)
                if found >= 0:
                    offset = found + len(piece)
                    break
                chunk_index, offset = chunk_index + 1, 0
            else:
                pytest.fail(f"line lost or out of order: {piece[:60]!r}")


def generated_page(rng: random.Random, size: int) -> list[str]:
    """Lines up to the chunk size (some exactly the size), a few longer than it
    (made of unique words: the splitter cuts them between words), runs of blank
    lines, indented lines and Indic text. Every line starts with a unique tag, so
    the in-order check can't be fooled by two equal lines."""
    lines: list[str] = []
    for n in range(rng.randint(1, 120)):
        roll = rng.random()
        if roll < 0.15:
            lines.extend([""] * rng.randint(1, 5))
            continue
        tag = f"L{n:04d} "
        if roll < 0.18:
            words, length = [], len(tag)
            target = rng.randint(size + 1, 3 * size)
            while length < target:
                words.append(f"w{n}x{len(words)}")
                length += len(words[-1]) + 1
            lines.append(tag + " ".join(words))
            continue
        if roll < 0.20:
            length = size
        elif roll < 0.60:
            length = rng.randint(len(tag), min(size, 120))
        else:
            length = rng.randint(len(tag), size)
        alphabet = rng.choice(["abcdef ghij klm ", DEVANAGARI + " ", TAMIL + " ", "Rs. 6,45,000 | "])
        body = (alphabet * (length // len(alphabet) + 1))[:length - len(tag)]
        line = (tag + body).rstrip() or tag.strip()
        lines.append(("   " + line)[:size] if rng.random() < 0.1 else line)
    return lines


# --------------------------------------------------------------------------- #
# Size bound
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("size, overlap", [(None, None), (300, 120), (160, 150)])
def test_no_chunk_is_longer_than_the_chunk_size(monkeypatch, size, overlap):
    if size:
        monkeypatch.setattr(config, "RAG_CHUNK_SIZE", size)
        monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", overlap)
    size = config.RAG_CHUNK_SIZE
    rng = random.Random(20261014 + size)
    for _ in range(200):
        lines = generated_page(rng, size)
        chunks = tp._chunk_lines(lines)
        assert all(0 < len(c) <= size for c in chunks), max(map(len, chunks))
        assert_lines_in_order(lines, chunks, size)


def test_the_carried_overlap_gives_way_to_the_incoming_line(monkeypatch):
    # Before the fix: the 100-char line was carried as overlap and the 990-char
    # line appended after it, giving a 1091-character chunk.
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 150)
    a, b, c = "A" * 850, "B" * 100, "C" * 990
    assert chunk("\n".join([a, b, c])) == [f"{a}\n{b}", c]


def test_only_the_oldest_carried_lines_are_dropped(monkeypatch):
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 150)
    a, b, c, d = "A" * 800, "B" * 60, "C" * 60, "D" * 900
    # Overlap would be b + c (122 chars); with d only c still fits.
    assert chunk("\n".join([a, b, c, d])) == [f"{a}\n{b}\n{c}", f"{c}\n{d}"]


def test_overlap_is_still_carried_when_it_fits(monkeypatch):
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 150)
    a, b, c = "A" * 850, "B" * 100, "C" * 500
    assert chunk("\n".join([a, b, c])) == [f"{a}\n{b}", f"{b}\n{c}"]


def test_blank_lines_inside_a_chunk_count_towards_its_size(monkeypatch):
    # Uncounted, the two kept blank lines made this one 1001-character chunk.
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 150)
    a, b, c = "A" * 100, "B" * 100, "C" * 797
    assert chunk("\n".join([a, "", b, "", c])) == [f"{a}\n\n{b}", c]


def test_a_run_of_blank_lines_is_kept_as_one(monkeypatch):
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    assert chunk("first\n\n\n\n\nsecond\n   \n\t\nthird") == ["first\n\nsecond\n\nthird"]


def test_lines_of_exactly_the_chunk_size_stay_whole(monkeypatch):
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 1000)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 150)
    lines = [ch * 1000 for ch in "ABC"]
    assert chunk("\n".join(lines)) == lines
    assert chunk("\n\n".join(lines)) == lines


def test_a_page_with_no_newlines_is_split_within_the_size():
    size = config.RAG_CHUNK_SIZE
    words = [f"w{n:05d}" for n in range(size)]        # ~7 chunk sizes of text, one line
    chunks = chunk(" ".join(words))
    assert len(chunks) > 1
    assert all(len(c) <= size for c in chunks)
    assert_lines_in_order(words, chunks)

    indic = (DEVANAGARI + " ") * (3 * size // len(DEVANAGARI))
    chunks = chunk(indic)
    assert all(len(c) <= size for c in chunks)
    assert set(" ".join(chunks).split()) == set(DEVANAGARI.split())


def test_short_text_is_one_chunk_and_blank_text_is_none():
    assert chunk("Policy Number: MSI/1234/5678\nExpiry Date: 09-Feb-2027") == [
        "Policy Number: MSI/1234/5678\nExpiry Date: 09-Feb-2027"]
    assert chunk("") == []
    assert chunk("\n\n   \n") == []


# --------------------------------------------------------------------------- #
# chunk_pages
# --------------------------------------------------------------------------- #

def test_an_empty_clean_text_page_gives_no_chunks():
    pages = [{"page_number": 1, "text": "Adobe Stock  Adobe Stock\ndobe Stoc", "clean_text": ""},
             {"page_number": 2, "text": "raw two", "clean_text": "Expiry Date: 09-Feb-2027"}]
    chunks = tp.chunk_pages(pages, "doc", "policy.pdf", "Insurance")
    assert [c["text"] for c in chunks] == ["Expiry Date: 09-Feb-2027"]
    assert chunks[0]["page_number"] == 2
    assert "Adobe" not in " ".join(c["embed_text"] for c in chunks)


def test_a_page_without_clean_text_uses_its_text():
    pages = [{"page_number": 1, "text": "Policy Number: MSI/1234/5678"},
             {"page_number": 2, "text": None},
             {"page_number": 3, "clean_text": None, "text": "never indexed"}]
    chunks = tp.chunk_pages(pages, "doc", "policy.pdf", "Insurance")
    assert [c["text"] for c in chunks] == ["Policy Number: MSI/1234/5678"]


def test_a_watermark_only_page_indexes_nothing():
    # The page that motivated the clean_text fix: cleaning removes the overlay.
    overlay = "\n".join(["Adobe Stock      Adobe Stock      Adobe Stock"] * 3
                        + ["dobe Stoc      Ado e St"] * 2)
    pages = tp.clean_pages([{"page_number": 1, "text": overlay}])
    assert pages[0]["clean_text"] == ""
    assert tp.chunk_pages(pages, "doc", "photo.jpg", "Other") == []


def test_chunk_ids_are_unique_and_sequential_across_pages(monkeypatch):
    monkeypatch.setattr(config, "RAG_CHUNK_SIZE", 200)
    monkeypatch.setattr(config, "RAG_CHUNK_OVERLAP", 50)
    pages = [{"page_number": n, "clean_text": "\n".join(f"Page {n} line {i} " + "x" * 40 for i in range(12))}
             for n in (1, 2, 3)]
    pages.insert(1, {"page_number": 9, "clean_text": ""})
    chunks = tp.chunk_pages(pages, "abc123", "file.pdf", "Bank")
    ids = [c["chunk_id"] for c in chunks]
    assert len(chunks) > 3
    assert ids == [f"abc123_{n:03d}" for n in range(1, len(chunks) + 1)]
    assert [c["page_number"] for c in chunks] == sorted(c["page_number"] for c in chunks)
    assert {c["page_number"] for c in chunks} == {1, 2, 3}


def test_the_embed_text_header_format_is_unchanged():
    pages = [{"page_number": 4, "clean_text": "Expiry Date: 09-Feb-2027"}, {"clean_text": "Rs. 6,45,000"}]
    chunks = tp.chunk_pages(pages, "d1", "Car Policy.pdf", "Insurance")
    assert chunks == [
        {"chunk_id": "d1_001", "text": "Expiry Date: 09-Feb-2027", "page_number": 4,
         "embed_text": "Document: Car Policy.pdf | Category: Insurance | Page 4\nExpiry Date: 09-Feb-2027"},
        {"chunk_id": "d1_002", "text": "Rs. 6,45,000", "page_number": 1,
         "embed_text": "Document: Car Policy.pdf | Category: Insurance | Page 1\nRs. 6,45,000"},
    ]


# --------------------------------------------------------------------------- #
# clean_pages
# --------------------------------------------------------------------------- #

TABLE_PAGES = [
    {"page_number": 1, "text": (
        "Motor Insurance Policy\n"
        "Policy Number      MSI/1234/5678\n"
        "\n"
        "Cover              Included      Limit\n"
        "Own damage         Yes           Up to IDV\n"
        "Third party        Yes           Unlimited\n")},
    {"page_number": 2, "text": (
        "\n"
        "Roadside assistance   Yes        Unlimited within 100 km\n"
        "Engine protection     No\n"
        "Expiry Date        09-Feb-2027\n"
        "\n"
        "NAME  John Smith  AGE  34\n")},
]


def test_clean_pages_output_on_a_table_spanning_a_page_break():
    pages = tp.clean_pages(copy.deepcopy(TABLE_PAGES))
    assert [p["clean_text"] for p in pages] == [
        "Motor Insurance Policy\n"
        "Policy Number: MSI/1234/5678\n"
        "\n"
        "Cover | Included | Limit\n"
        "Own damage — Included: Yes; Limit: Up to IDV\n"
        "Third party — Included: Yes; Limit: Unlimited",
        "Roadside assistance — Included: Yes; Limit: Unlimited within 100 km\n"
        "Engine protection — Included: No\n"
        "Expiry Date: 09-Feb-2027\n"
        "\n"
        "NAME: John Smith; AGE: 34",
    ]
    assert [p["text"] for p in pages] == [p["text"] for p in TABLE_PAGES]   # raw text untouched


def test_a_long_header_heavy_page_is_cleaned_in_linear_time():
    # Every other line looks like a table header, so each one looks ahead for the
    # next row; that look-ahead used to copy the rest of the page every time.
    # Measured as SCALING, not a wall-clock budget (which fails on a busy machine):
    # a page 8x longer takes ~8x as long when linear, ~20x+ when quadratic.
    def best_time(lines: int) -> float:
        best = float("inf")
        for _ in range(3):
            page = {"page_number": 1, "text": "\n\n".join(["Item   Qty   Price   Notes"] * lines)}
            started = time.perf_counter()
            tp.clean_pages([page])
            best = min(best, time.perf_counter() - started)
        # The last one has no row after it, so it is read as label/value pairs instead.
        assert page["clean_text"].count("Item | Qty | Price | Notes") == lines - 1
        assert page["clean_text"].endswith("\n\nItem: Qty; Price: Notes")
        return best

    small, large = best_time(2_000), best_time(16_000)
    assert large < 14 * small + 0.05, f"{small:.3f}s -> {large:.3f}s"
