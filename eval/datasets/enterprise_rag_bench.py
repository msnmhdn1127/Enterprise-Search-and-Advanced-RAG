"""EnterpriseRAG-Bench loader (https://github.com/onyx-dot-app/EnterpriseRAG-Bench, MIT).

Two input layouts are supported:

* the **repository checkout**: ``generated_data/uuid_index.json`` maps ``dsid_*`` ids to JSON files under
  ``generated_data/sources/<source>/...``; each JSON names its title field and content fields;
* the **exported release**: ``.txt`` files named ``dsid_<hex>_<name>.txt`` whose first line is the title.

Documents become ``SourceDocument``s with ``source="bench:<source_type>"`` and the dataset id kept in
``metadata["dsid"]``, which is what retrieval metrics compare against ``expected_doc_ids``.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from app.models.domain import SourceDocument

DSID = re.compile(r"(dsid_[0-9a-f]{32})")


@dataclass
class Question:
    question_id: str
    question_type: str
    question: str
    expected_doc_ids: list[str]
    gold_answer: str
    answer_facts: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)


def load_questions(path: str | Path, types: list[str] | None = None, limit: int | None = None) -> list[Question]:
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if types and d["question_type"] not in types:
                continue
            out.append(
                Question(
                    question_id=d["question_id"],
                    question_type=d["question_type"],
                    question=d["question"],
                    expected_doc_ids=d.get("expected_doc_ids") or [],
                    gold_answer=d.get("gold_answer", ""),
                    answer_facts=d.get("answer_facts") or [],
                    source_types=d.get("source_types") or [],
                )
            )
    return out[:limit] if limit else out


def _json_doc(path: Path, rel: str, dsid: str) -> SourceDocument | None:
    try:
        data = json.loads(path.read_text())
        title = str(data[data["title_field_name"]])
        parts = []
        for name in data["content_field_names"]:
            v = data[name]
            parts.append("\n".join(map(str, v)) if isinstance(v, list) else str(v))
    except (KeyError, ValueError, OSError):
        return None
    source = rel.split("/", 1)[0]
    meta = {
        k: v
        for k, v in data.items()
        if isinstance(v, str | int | float) and k not in data["content_field_names"] and len(str(v)) < 200
    }
    meta.update({"dsid": dsid, "path": rel})
    return SourceDocument(
        source=f"bench:{source}",
        source_id=dsid,
        title=title,
        text="\n\n".join(parts),
        uri=rel,
        acl=["public"],
        tags=[source],
        metadata=meta,
    )


def _txt_doc(path: Path) -> SourceDocument | None:
    m = DSID.search(path.name)
    if not m:
        return None
    text = path.read_text(errors="replace")
    title, _, body = text.partition("\n")
    source = path.parent.name
    return SourceDocument(
        source=f"bench:{source}",
        source_id=m.group(1),
        title=title.strip(),
        text=body.strip(),
        uri=str(path.name),
        acl=["public"],
        tags=[source],
        metadata={"dsid": m.group(1), "path": path.name},
    )


class Corpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        index = self.root / "generated_data" / "uuid_index.json"
        if index.exists():
            self.layout = "repo"
            self.index: dict[str, str] = json.loads(index.read_text())
        else:
            self.layout = "txt"
            self.index = {}
            for p in self.root.rglob("*.txt"):
                m = DSID.search(p.name)
                if m:
                    self.index[m.group(1)] = str(p.relative_to(self.root))
        if not self.index:
            raise FileNotFoundError(f"no EnterpriseRAG-Bench documents found under {self.root}")

    def __len__(self) -> int:
        return len(self.index)

    def load(self, dsid: str) -> SourceDocument | None:
        rel = self.index.get(dsid)
        if rel is None:
            return None
        if self.layout == "repo":
            return _json_doc(self.root / "generated_data" / "sources" / rel, rel, dsid)
        return _txt_doc(self.root / rel)

    def sample_ids(self, questions: list[Question], size: int | None, seed: int = 13) -> list[str]:
        """All gold documents of the selected questions, plus random distractors up to ``size``.

        ``size=None`` means the full corpus. Distractors are drawn per source in proportion to the corpus,
        so the source mix of a subset matches the full benchmark.
        """
        gold = {d for q in questions for d in q.expected_doc_ids if d in self.index}
        if size is None or size >= len(self.index):
            return sorted(self.index)
        rng = random.Random(seed)
        rest = [d for d in self.index if d not in gold]
        rng.shuffle(rest)
        return sorted(gold) + rest[: max(0, size - len(gold))]

    def iter_docs(self, ids: list[str]) -> Iterator[SourceDocument]:
        for dsid in ids:
            doc = self.load(dsid)
            if doc is not None and doc.text.strip():
                yield doc
