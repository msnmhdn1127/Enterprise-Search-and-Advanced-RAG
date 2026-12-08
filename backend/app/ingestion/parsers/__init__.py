"""File parsers: bytes in, normalized text plus structure out.

Headings are emitted as Markdown (``# Title``) so the markdown-aware chunker can split on them,
and page or heading offsets are kept in ``sections`` so citations can point at a page or section.
"""

from __future__ import annotations

import email
import email.policy
import io
import re
from dataclasses import dataclass, field
from pathlib import PurePath


@dataclass
class ParsedDocument:
    text: str
    title: str | None = None
    sections: list[tuple[int, str]] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class UnsupportedFormat(ValueError):
    pass


_WS = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def parse_pdf(data: bytes) -> ParsedDocument:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts, sections, offset = [], [], 0
    for i, page in enumerate(reader.pages, start=1):
        txt = clean(page.extract_text() or "")
        if not txt:
            continue
        sections.append((offset, f"page {i}"))
        parts.append(txt)
        offset += len(txt) + 2
    meta = reader.metadata or {}
    title = (meta.get("/Title") or "").strip() or None
    return ParsedDocument(
        "\n\n".join(parts), title, sections, {"pages": len(reader.pages), "author": meta.get("/Author")}
    )


def parse_docx(data: bytes) -> ParsedDocument:
    import docx

    d = docx.Document(io.BytesIO(data))
    lines: list[str] = []
    sections: list[tuple[int, str]] = []
    offset = 0
    title = (d.core_properties.title or "").strip() or None
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = docx.text.paragraph.Paragraph(block, d)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading") or style == "title":
                level = int(style.split()[-1]) if style.split()[-1].isdigit() else 1
                sections.append((offset, txt))
                title = title or txt
                txt = "#" * min(level, 6) + " " + txt
            lines.append(txt)
            offset += len(txt) + 2
        elif tag == "tbl":
            t = docx.table.Table(block, d)
            rows = [" | ".join(c.text.strip() for c in r.cells) for r in t.rows]
            txt = "\n".join(rows)
            lines.append(txt)
            offset += len(txt) + 2
    return ParsedDocument(clean("\n\n".join(lines)), title, sections, {"author": d.core_properties.author})


def parse_html(data: bytes | str) -> ParsedDocument:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    for level in range(1, 7):
        for h in soup.find_all(f"h{level}"):
            h.replace_with(f"\n\n{'#' * level} {h.get_text(' ', strip=True)}\n\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for br in soup.find_all(["br", "p", "div", "tr"]):
        br.insert_after("\n")
    body = soup.body or soup
    text = clean(body.get_text())
    sections = [(m.start(), m.group(2)) for m in re.finditer(r"^(#{1,6}) (.+)$", text, re.M)]
    return ParsedDocument(text, title, sections)


def parse_text(data: bytes) -> ParsedDocument:
    text = clean(data.decode("utf-8", errors="replace"))
    sections = [(m.start(), m.group(2)) for m in re.finditer(r"^(#{1,6}) (.+)$", text, re.M)]
    first = next((s for _, s in sections), None)
    return ParsedDocument(text, first, sections)


def parse_email(data: bytes) -> ParsedDocument:
    msg = email.message_from_bytes(data, policy=email.policy.default)
    body = msg.get_body(preferencelist=("plain", "html"))
    content = body.get_content() if body is not None else ""
    if body is not None and body.get_content_type() == "text/html":
        content = parse_html(content).text
    header = f"From: {msg['from']}\nTo: {msg['to']}\nDate: {msg['date']}\nSubject: {msg['subject']}"
    return ParsedDocument(
        clean(header + "\n\n" + content),
        str(msg["subject"] or "") or None,
        [],
        {"from": str(msg["from"] or ""), "to": str(msg["to"] or ""), "date": str(msg["date"] or "")},
    )


_BY_EXT = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".html": parse_html,
    ".htm": parse_html,
    ".txt": parse_text,
    ".md": parse_text,
    ".markdown": parse_text,
    ".eml": parse_email,
}

MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".eml": "message/rfc822",
}


def parse_file(filename: str, data: bytes) -> ParsedDocument:
    ext = PurePath(filename).suffix.lower()
    parser = _BY_EXT.get(ext)
    if parser is None:
        raise UnsupportedFormat(f"unsupported file type {ext or filename!r}; supported: {sorted(_BY_EXT)}")
    doc = parser(data)
    if not doc.title:
        doc.title = PurePath(filename).stem
    return doc
