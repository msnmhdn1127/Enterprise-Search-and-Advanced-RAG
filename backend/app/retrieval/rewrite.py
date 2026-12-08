"""Query rewriting.

* ``claude``: resolves follow-ups against conversation history into a standalone query, and adds up to
  two paraphrases for multi-query retrieval (results of all variants are fused with RRF).
* ``heuristic``: no LLM; prepends the previous user turn when the query looks like a follow-up.
* ``none``: the query as typed.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.telemetry import stage

log = logging.getLogger(__name__)


@dataclass
class RewrittenQuery:
    original: str
    standalone: str
    variants: list[str] = field(default_factory=list)

    @property
    def all_queries(self) -> list[str]:
        seen, out = set(), []
        for q in [self.standalone, *self.variants]:
            key = q.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(q.strip())
        return out


class QueryRewriter(ABC):
    @abstractmethod
    async def rewrite(self, query: str, history: list[dict]) -> RewrittenQuery: ...


class NoRewriter(QueryRewriter):
    async def rewrite(self, query, history):
        return RewrittenQuery(query, query)


_FOLLOWUP = re.compile(r"\b(it|its|they|them|their|this|that|those|these|he|she|there|same)\b", re.I)


class HeuristicRewriter(QueryRewriter):
    async def rewrite(self, query, history):
        prev = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
        if prev and (len(query.split()) <= 6 or _FOLLOWUP.search(query)):
            return RewrittenQuery(query, f"{prev} {query}")
        return RewrittenQuery(query, query)


class _Rewrite(BaseModel):
    standalone_query: str = Field(description="The question rewritten to be fully understandable on its own")
    alternative_queries: list[str] = Field(
        default_factory=list, description="Up to two rephrasings using different likely keywords"
    )


REWRITE_SYSTEM = """You rewrite search queries for an enterprise knowledge search engine that indexes \
documents, Jira tickets, Confluence pages, Slack messages and emails.

Given the conversation so far and the latest user question:
1. Write standalone_query: the latest question rewritten so it can be understood without the conversation. \
Resolve pronouns and references. Keep names, ticket ids, product names and quoted phrases exactly as written. \
Do not answer the question or add facts.
2. Write up to two alternative_queries that phrase the same need with different keywords someone in the \
company would likely have used (for example an acronym expanded, or a synonym). Leave the list empty if the \
question is already precise, such as a lookup of a specific id."""


class ClaudeRewriter(QueryRewriter):
    def __init__(self, settings: Settings):
        self.settings = settings

    async def rewrite(self, query, history):
        from app.generation.llm import get_client, record_usage

        convo = "\n".join(f"{m['role']}: {m['content'][:1000]}" for m in history[-6:])
        prompt = (
            f"<conversation>\n{convo or '(none)'}\n</conversation>\n\n<latest_question>\n{query}\n</latest_question>"
        )
        try:
            with stage("rewrite.llm"):
                resp = await get_client().messages.parse(
                    model=self.settings.rewriter_model,
                    max_tokens=1024,
                    system=REWRITE_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=_Rewrite,
                    output_config={"effort": self.settings.rewriter_effort},
                )
            record_usage(resp.usage)
            parsed = resp.parsed_output
            if parsed is None:
                return RewrittenQuery(query, query)
            return RewrittenQuery(query, parsed.standalone_query or query, parsed.alternative_queries[:2])
        except Exception as e:  # rewriting must never break search
            log.warning("query rewrite failed, using original query: %s", e)
            return RewrittenQuery(query, query)


def build_rewriter(settings: Settings) -> QueryRewriter:
    return {
        "none": NoRewriter,
        "heuristic": HeuristicRewriter,
        "claude": lambda: ClaudeRewriter(settings),
    }[settings.query_rewriter]()
