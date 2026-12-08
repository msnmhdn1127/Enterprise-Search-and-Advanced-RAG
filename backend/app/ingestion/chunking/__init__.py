"""Chunking strategies.

All strategies return ``TextSpan``s that keep their start offset in the source text, so each chunk can be
mapped back to a page or section for citations.

=========  =====================================================================================
fixed      fixed-size character windows with overlap, snapped to whitespace
recursive  split on paragraph, line, sentence, word boundaries in that order; pack up to size
sentence   pack whole sentences up to size; overlap by trailing sentences
semantic   break between sentences where embedding similarity drops (topic shift)
markdown   split on headings first, then recursive inside each section; heading path kept
=========  =====================================================================================
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from app.core.config import Settings


@dataclass
class TextSpan:
    text: str
    start: int
    heading: str | None = None


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


def split_sentences(text: str) -> list[TextSpan]:
    spans, pos = [], 0
    for m in _SENT.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            spans.append(TextSpan(seg.strip(), pos + (len(seg) - len(seg.lstrip()))))
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        spans.append(TextSpan(tail.strip(), pos + (len(tail) - len(tail.lstrip()))))
    return spans


class Chunker(ABC):
    name: str

    def __init__(self, size: int = 512, overlap: int = 64):
        if overlap >= size:
            raise ValueError("chunk overlap must be smaller than chunk size")
        self.size, self.overlap = size, overlap

    @abstractmethod
    def split(self, text: str) -> list[TextSpan]: ...


class FixedChunker(Chunker):
    name = "fixed"

    def split(self, text: str) -> list[TextSpan]:
        out, start, n = [], 0, len(text)
        while start < n:
            end = min(start + self.size, n)
            if end < n:
                ws = text.rfind(" ", start + self.size // 2, end)
                end = ws if ws > start else end
            piece = text[start:end].strip()
            if piece:
                out.append(TextSpan(piece, start))
            if end >= n:
                break
            nxt = max(end - self.overlap, start + 1)
            ws = text.find(" ", nxt, end)
            start = ws + 1 if ws != -1 else nxt
        return out


class RecursiveChunker(Chunker):
    name = "recursive"
    separators = ("\n\n", "\n", ". ", " ")

    def _pieces(self, text: str, offset: int, level: int) -> list[TextSpan]:
        if len(text) <= self.size or level >= len(self.separators):
            if len(text) <= self.size:
                return [TextSpan(text, offset)]
            return [TextSpan(s.text, offset + s.start) for s in FixedChunker(self.size, 0).split(text)]
        sep = self.separators[level]
        out, pos = [], 0
        for part in text.split(sep):
            if part:
                out.extend(self._pieces(part, offset + pos, level + 1))
            pos += len(part) + len(sep)
        return out

    def split(self, text: str) -> list[TextSpan]:
        pieces = [p for p in self._pieces(text, 0, 0) if p.text.strip()]
        out: list[TextSpan] = []
        cur: list[TextSpan] = []

        def end_of(span: TextSpan) -> int:
            return span.start + len(span.text)

        def emit() -> None:
            seg = text[cur[0].start : end_of(cur[-1])]
            out.append(TextSpan(seg.strip(), cur[0].start + (len(seg) - len(seg.lstrip()))))

        for p in pieces:
            if cur and end_of(p) - cur[0].start > self.size:
                emit()
                # keep trailing pieces as overlap, as long as they fit the overlap budget and the new chunk
                while cur and (end_of(cur[-1]) - cur[0].start > self.overlap or end_of(p) - cur[0].start > self.size):
                    cur.pop(0)
            cur.append(p)
        if cur:
            emit()
        return out


class SentenceChunker(Chunker):
    name = "sentence"

    def split(self, text: str) -> list[TextSpan]:
        sents = split_sentences(text)
        out, group = [], []
        for s in sents:
            if group and (s.start + len(s.text) - group[0].start) > self.size:
                out.append(group)
                tail, total = [], 0
                for g in reversed(group):
                    if total + len(g.text) > self.overlap:
                        break
                    tail.insert(0, g)
                    total += len(g.text)
                group = tail
            group.append(s)
        if group:
            out.append(group)
        return [TextSpan(text[g[0].start : g[-1].start + len(g[-1].text)], g[0].start) for g in out]


class SemanticChunker(Chunker):
    """Greg Kamradt-style semantic chunking: cut where adjacent-sentence similarity is in the lowest
    ``breakpoint_percentile`` of the document, never exceeding ``size``."""

    name = "semantic"

    def __init__(self, size: int, overlap: int, encode, breakpoint_percentile: float = 20.0):
        super().__init__(size, overlap)
        self.encode = encode
        self.pct = breakpoint_percentile

    def split(self, text: str) -> list[TextSpan]:
        sents = split_sentences(text)
        if len(sents) <= 2:
            return [TextSpan(text.strip(), 0)] if text.strip() else []
        vecs = np.asarray(self.encode([s.text for s in sents]))
        sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
        threshold = float(np.percentile(sims, self.pct))
        out, start_i = [], 0
        for i in range(1, len(sents)):
            span_len = sents[i].start + len(sents[i].text) - sents[start_i].start
            if sims[i - 1] <= threshold or span_len > self.size:
                out.append((start_i, i - 1))
                start_i = i
        out.append((start_i, len(sents) - 1))
        spans = []
        for a, b in out:
            seg = text[sents[a].start : sents[b].start + len(sents[b].text)]
            if len(seg) > self.size * 2:  # a single run-on section: fall back to recursive
                spans.extend(
                    TextSpan(s.text, sents[a].start + s.start)
                    for s in RecursiveChunker(self.size, self.overlap).split(seg)
                )
            else:
                spans.append(TextSpan(seg, sents[a].start))
        return spans


class MarkdownChunker(Chunker):
    name = "markdown"
    _H = re.compile(r"^(#{1,6}) (.+)$", re.M)

    def split(self, text: str) -> list[TextSpan]:
        heads = list(self._H.finditer(text))
        bounds = [(0, None, 0)] + [(m.start(), m.group(2).strip(), len(m.group(1))) for m in heads]
        inner = RecursiveChunker(self.size, self.overlap)
        out: list[TextSpan] = []
        path: list[tuple[int, str]] = []
        for i, (start, title, level) in enumerate(bounds):
            end = bounds[i + 1][0] if i + 1 < len(bounds) else len(text)
            if title is not None:
                path = [p for p in path if p[0] < level] + [(level, title)]
            body = text[start:end]
            heading = " > ".join(t for _, t in path) or None
            for s in inner.split(body):
                out.append(TextSpan(s.text, start + s.start, heading))
        return out


def section_for(offset: int, sections: list[tuple[int, str]]) -> str | None:
    if not sections:
        return None
    offs = [o for o, _ in sections]
    i = bisect_right(offs, offset) - 1
    return sections[i][1] if i >= 0 else None


def build_chunker(settings: Settings, name: str | None = None, encode=None) -> Chunker:
    name = name or settings.chunker
    size, ov = settings.chunk_size, settings.chunk_overlap
    if name == "fixed":
        return FixedChunker(size, ov)
    if name == "recursive":
        return RecursiveChunker(size, ov)
    if name == "sentence":
        return SentenceChunker(size, ov)
    if name == "markdown":
        return MarkdownChunker(size, ov)
    if name == "semantic":
        if encode is None:
            raise ValueError("semantic chunking needs an embedder")
        return SemanticChunker(size, ov, encode)
    raise ValueError(f"unknown chunker {name!r}")
