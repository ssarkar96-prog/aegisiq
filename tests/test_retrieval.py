import json

import numpy as np
import pytest

from aegisiq.config import Settings
from aegisiq.ingestion.loader import chunk_document, load_documents
from aegisiq.retrieval.embeddings import HashingEmbedder
from aegisiq.retrieval.glossary import expand_query
from aegisiq.retrieval.rerank import IdfTable, LexicalReranker, fuzzy_in
from aegisiq.retrieval.retriever import BM25, HybridRetriever, SearchFilters
from aegisiq.schemas import Chunk, Document


def test_hashing_embedder():
    e = HashingEmbedder()
    a = e.embed(["Mumbai Indians beat Chennai"])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    assert float(e.embed(["Mumbai beat Chennai"])[0] @ a[0]) > float(e.embed(["purple cap wickets"])[0] @ a[0])


def test_bm25_prefers_exact_terms():
    bm = BM25()
    bm.fit(["Bumrah took 5 wickets", "Kohli scored a hundred", "rain stopped play"])
    s = bm.scores("Kohli hundred")
    assert s.index(max(s)) == 1


def test_glossary_and_fuzzy():
    assert "player of the match" in expand_query("Who was man of the match?")
    assert fuzzy_in("qualifi", {"qualify"}) and not fuzzy_in("plant", {"planning"})


def test_chunking_keeps_metadata():
    d = Document(doc_id="D", title="T", doc_type="match_report", date="2020-01-01", season=2020, teams=["A", "B"],
                 text="\n\n".join("para " + "word " * 60 for _ in range(6)))
    chunks = chunk_document(d, 300, 50)
    assert len(chunks) > 2 and all(c.metadata["teams"] == ["A", "B"] for c in chunks)


def test_doc_type_and_season_priors(svc):
    hits = svc.retriever.search("Mumbai Indians IPL 2022 season", k=3,
                                filters=SearchFilters(teams=["Mumbai Indians"], season_from=2022, season_to=2022,
                                                      doc_types=["team_season"]))
    assert hits[0].chunk.doc_id == "T2022-MI"


def test_access_control(tmp_path):
    s = Settings(data_dir=tmp_path, embedding_backend="hashing", vector_backend="memory", reranker="lexical")
    r = HybridRetriever(s)
    r.index_documents([
        Document(doc_id="pub", title="Public note", doc_type="note", date="2020-01-01", text="Kohli scored runs."),
        Document(doc_id="sec", title="Selector notes", doc_type="note", date="2020-01-01", access=["selectors"],
                 text="Kohli selection notes and runs."),
    ])
    ids = lambda g: {h.chunk.doc_id for h in r.search("Kohli runs", k=5, groups=g)}  # noqa: E731
    assert ids(None) == {"pub", "sec"} and ids({"fans"}) == {"pub"} and ids({"selectors"}) == {"pub", "sec"}
    assert r.get_document("sec", {"fans"}) is None


def test_incremental_embedding_cache(tmp_path, settings):
    s = Settings(data_dir=tmp_path, embedding_backend="hashing", vector_backend="memory", reranker="lexical")
    s.docs_dir.mkdir(parents=True)
    for p in sorted(settings.docs_dir.glob("S*.md"))[:5]:
        (s.docs_dir / p.name).write_text(p.read_text())
    r = HybridRetriever(s)
    r.index_folder()
    assert r.last_index_stats["embedded"] == r.last_index_stats["chunks"]
    r2 = HybridRetriever(s)
    r2.index_folder()
    assert r2.last_index_stats["embedded"] == 0


def test_lexical_reranker():
    chunks = [Chunk(chunk_id="a#c0", doc_id="a", title="x", text="Kohli batted. Bumrah bowled."),
              Chunk(chunk_id="b#c0", doc_id="b", title="x", text="Kohli scored 973 runs in 2016.")]
    s = LexicalReranker(IdfTable({}, 1)).score("Kohli runs 2016", chunks)
    assert s[1] > s[0]


def test_binary_loaders(tmp_path):
    pytest.importorskip("pypdf"), pytest.importorskip("docx"), pytest.importorskip("openpyxl")
    pytest.importorskip("reportlab")
    import docx
    from openpyxl import Workbook
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(tmp_path / "scout.pdf"))
    c.drawString(72, 720, "Scouting report: the left-arm quick swings it late.")
    c.save()
    (tmp_path / "scout.pdf.meta.json").write_text(json.dumps({"title": "Scouting report", "access": ["selectors"]}))
    d = docx.Document()
    d.add_paragraph("Net session notes for Chepauk.")
    d.save(str(tmp_path / "nets.docx"))
    wb = Workbook()
    wb.active.append(["player", "runs"])
    wb.active.append(["Kohli", 973])
    wb.save(str(tmp_path / "runs.xlsx"))
    docs = {d.title: d for d in load_documents(tmp_path)}
    assert docs["Scouting report"].access == ["selectors"] and "swings" in docs["Scouting report"].text
    assert "Chepauk" in docs["nets"].text and "player: Kohli; runs: 973" in docs["runs"].text
