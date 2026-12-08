import pytest

from app.core.config import Settings
from app.embeddings.base import HashEmbedder
from app.models.domain import Chunk, MetadataFilter, ScoredChunk
from app.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion
from app.retrieval.rerank import LexicalReranker, NoReranker
from app.retrieval.rewrite import HeuristicRewriter, NoRewriter
from app.retrieval.search import SearchService
from app.stores.memory import MemoryKeywordStore, MemoryVectorStore


def mk(i, text, acl=("public",), source="upload", tags=(), created=None, author=None):
    return Chunk(
        id=f"d{i}:0",
        document_id=f"d{i}",
        index=0,
        text=text,
        title=f"Doc {i}",
        source=source,
        acl=list(acl),
        tags=list(tags),
        created_at=created,
        author=author,
    )


CORPUS = [
    mk(1, "The VPN uses WireGuard and tokens rotate every 90 days.", tags=["it"]),
    mk(2, "Quarterly sales targets for EMEA were raised by 12 percent.", acl=["group:sales"], source="slack"),
    mk(
        3,
        "Ticket PLAT-1423: database failover runbook for Postgres.",
        acl=["group:engineering"],
        source="jira",
        created=1_700_000_000,
    ),
    mk(4, "Expense reports must be filed within 30 days with receipts.", tags=["finance"], author="cfo"),
]


@pytest.fixture
async def service():
    emb = HashEmbedder()
    vs, ks = MemoryVectorStore(), MemoryKeywordStore()
    await vs.upsert(CORPUS, await emb.embed_documents([c.text for c in CORPUS]))
    await ks.index(CORPUS)
    s = Settings(retriever="hybrid", candidate_k=10, top_k=3)
    return SearchService(s, emb, vs, ks, NoRewriter(), NoReranker())


def ids(hits):
    return [h.chunk.document_id for h in hits]


async def test_hybrid_finds_exact_ticket_id(service):
    r = await service.search("PLAT-1423", acl=["public", "group:engineering"])
    assert ids(r.hits)[0] == "d3"


async def test_acl_filter_is_applied_in_every_engine(service):
    for mode in ("dense", "keyword", "hybrid"):
        r = await service.search("database failover runbook PLAT-1423", acl=["public"], retriever=mode)
        assert "d3" not in ids(r.hits), mode
        r = await service.search("EMEA sales targets", acl=["public", "group:engineering"], retriever=mode)
        assert "d2" not in ids(r.hits), mode


async def test_metadata_filters(service):
    acl = ["public", "group:sales", "group:engineering"]
    r = await service.search("targets runbook vpn", acl, MetadataFilter(sources=["slack"]))
    assert set(ids(r.hits)) == {"d2"}
    r = await service.search("reports vpn", acl, MetadataFilter(tags=["finance"]))
    assert set(ids(r.hits)) == {"d4"}
    r = await service.search("expense", acl, MetadataFilter(authors=["cfo"]))
    assert ids(r.hits) == ["d4"]


def test_rrf_rewards_agreement():
    a, b, c = (ScoredChunk(mk(i, "x"), 1.0) for i in (1, 2, 3))
    fused = reciprocal_rank_fusion({"dense": [a, b], "keyword": [b, c]})
    assert fused[0].chunk.id == b.chunk.id
    assert fused[0].ranks == {"dense": 2, "keyword": 1}


def test_weighted_fusion_normalizes():
    a, b = ScoredChunk(mk(1, "x"), 100.0), ScoredChunk(mk(2, "x"), 50.0)
    c, d = ScoredChunk(mk(2, "x"), 0.9), ScoredChunk(mk(1, "x"), 0.1)
    fused = weighted_fusion({"dense": [a, b], "keyword": [c, d]}, {"dense": 0.5, "keyword": 0.5})
    assert {f.chunk.id for f in fused} == {"d1:0", "d2:0"}
    assert all(0 <= f.score <= 1 for f in fused)


async def test_lexical_reranker_prefers_coverage():
    hits = [ScoredChunk(mk(1, "unrelated words here"), 1.0), ScoredChunk(mk(2, "vpn token rotation"), 0.9)]
    out = await LexicalReranker().rerank("vpn token rotation", hits, 2)
    assert out[0].chunk.id == "d2:0"


async def test_heuristic_rewriter_resolves_followup():
    rq = await HeuristicRewriter().rewrite("what about it?", [{"role": "user", "content": "VPN token rotation"}])
    assert "VPN" in rq.standalone


async def test_bm25_update_replaces_old_terms():
    ks = MemoryKeywordStore()
    await ks.index([mk(1, "alpha beta")])
    await ks.index([mk(1, "gamma delta")])
    assert await ks.search("alpha", 5, None, None) == []
    assert ids(await ks.search("gamma", 5, None, None)) == ["d1"]
