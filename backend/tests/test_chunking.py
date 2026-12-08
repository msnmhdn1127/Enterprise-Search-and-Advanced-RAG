import pytest

from app.embeddings.base import HashEmbedder
from app.ingestion.chunking import (
    FixedChunker,
    MarkdownChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    section_for,
)

TEXT = (
    "# Onboarding\n\nNew hires get a laptop on day one. IT sets up accounts within two hours.\n\n"
    "## VPN\n\nThe VPN uses WireGuard. Request access through the IT portal. Tokens rotate every 90 days.\n\n"
    "## Expenses\n\nSubmit expenses in Expensify within 30 days. Receipts are required above 25 dollars. "
    "Travel must be pre-approved by your manager. " * 3
)


@pytest.mark.parametrize("cls", [FixedChunker, RecursiveChunker, SentenceChunker, MarkdownChunker])
def test_chunks_respect_size_and_cover_text(cls):
    chunks = cls(200, 30).split(TEXT)
    assert chunks
    for c in chunks:
        assert len(c.text) <= 260, (cls.__name__, len(c.text))
        assert TEXT[c.start : c.start + 20] == c.text[:20]  # offsets map back to source
    joined = " ".join(c.text for c in chunks)
    for word in ("WireGuard", "Expensify", "laptop"):
        assert word in joined


def test_recursive_overlap_is_bounded():
    chunks = RecursiveChunker(120, 40).split(TEXT)
    for a, b in zip(chunks, chunks[1:], strict=False):
        overlap = (a.start + len(a.text)) - b.start
        assert overlap <= 60


def test_markdown_keeps_heading_path():
    chunks = MarkdownChunker(400, 0).split(TEXT)
    vpn = next(c for c in chunks if "WireGuard" in c.text)
    assert vpn.heading == "Onboarding > VPN"


def test_semantic_chunker_runs():
    chunks = SemanticChunker(200, 0, HashEmbedder()._encode).split(TEXT)
    assert len(chunks) >= 2


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        FixedChunker(100, 100)


def test_section_lookup():
    sections = [(0, "page 1"), (100, "page 2")]
    assert section_for(50, sections) == "page 1"
    assert section_for(150, sections) == "page 2"
    assert section_for(5, []) is None
