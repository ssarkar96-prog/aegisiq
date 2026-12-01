import numpy as np

from aegisiq.ingestion.loader import chunk_document, parse_markdown
from aegisiq.retrieval.embeddings import HashingEmbedder
from aegisiq.retrieval.retriever import BM25, SearchFilters
from aegisiq.schemas import Document


def test_front_matter_parsing():
    doc = parse_markdown("---\ndoc_id: D1\ntitle: T\ndoc_type: memo\ndate: 2025-01-01\nregion: EMEA\n---\n# T\n\nBody.", "x")
    assert (doc.doc_id, doc.region, doc.text) == ("D1", "EMEA", "Body.")


def test_chunking_respects_size_and_keeps_metadata():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    doc = Document(doc_id="D", title="T", doc_type="memo", date="2025-01-01", region="APAC", text=text)
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 + 60 for c in chunks)
    assert all(c.metadata["region"] == "APAC" and c.chunk_id.startswith("D#c") for c in chunks)


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed(["revenue declined in EMEA"]), e.embed(["revenue declined in EMEA"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    sim_related = float(e.embed(["EMEA revenue decline"])[0] @ a[0])
    sim_unrelated = float(e.embed(["parental leave weeks"])[0] @ a[0])
    assert sim_related > sim_unrelated


def test_bm25_ranks_exact_match_first():
    bm = BM25()
    bm.fit(["the flood at memphis", "travel policy per diem", "cloud suite release notes"])
    scores = bm.scores("memphis flood")
    assert scores.index(max(scores)) == 0


def test_retriever_finds_specific_document(svc):
    hits = svc.retriever.search("Project Lantern brand campaign approval", k=3)
    assert any("Lantern" in h.chunk.title for h in hits)
    assert 0 < hits[0].score <= 1


def test_metadata_prior_prefers_requested_region(svc):
    q = "Travel and Expense Policy meal per diem"
    for region in ("EMEA", "LATAM"):
        top = svc.retriever.search(q, k=1, filters=SearchFilters(regions=[region]))[0]
        assert top.chunk.metadata["region"] == region


def test_one_chunk_per_document_by_default(svc):
    hits = svc.retriever.search("budget review", k=10)
    assert len({h.chunk.doc_id for h in hits}) == len(hits)
