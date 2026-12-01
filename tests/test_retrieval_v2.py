import json

import numpy as np
import pytest

from aegisiq.config import Settings
from aegisiq.ingestion.loader import load_documents
from aegisiq.retrieval.glossary import expand_query
from aegisiq.retrieval.rerank import IdfTable, LexicalReranker, fuzzy_in
from aegisiq.retrieval.retriever import BM25, HybridRetriever
from aegisiq.schemas import Chunk, Document


def test_inverted_bm25_matches_bruteforce():
    import math
    from collections import Counter

    from aegisiq.text import content_tokens, stem

    texts = ["flood at memphis center", "travel per diem policy", "memphis memphis freight costs", "cloud release"]
    bm = BM25()
    bm.fit(texts)
    q = "memphis flood"
    docs = [Counter(stem(t) for t in content_tokens(x)) for x in texts]
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    expected = []
    for d in docs:
        s = 0.0
        for term in {stem(t) for t in content_tokens(q)}:
            df = sum(term in x for x in docs)
            if d.get(term):
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                tf, dl = d[term], sum(d.values())
                s += idf * tf * 2.4 / (tf + 1.4 * (0.25 + 0.75 * dl / avg))
        expected.append(s)
    assert bm.scores(q) == pytest.approx(expected)


def test_glossary_expansion_and_fuzzy_matching():
    assert "parental leave" in expand_query("How many weeks off do new parents get?")
    assert fuzzy_in("parent", {"parental"}) and fuzzy_in("scan", {"scanner"}) and not fuzzy_in("plant", {"planning"})


def test_lexical_reranker_prefers_co_occurrence():
    chunks = [Chunk(chunk_id="a#c0", doc_id="a", title="Policy", text="Meals are covered. Hotels are capped."),
              Chunk(chunk_id="b#c0", doc_id="b", title="Policy", text="The daily meal per diem is USD 80.")]
    scores = LexicalReranker(IdfTable({}, 1)).score("daily meal per diem", chunks)
    assert scores[1] > scores[0]


def test_embedding_cache_makes_reindex_incremental(tmp_path, settings):
    s = Settings(data_dir=tmp_path, embedding_backend="hashing", vector_backend="memory")
    s.docs_dir.mkdir(parents=True)
    for p in list(settings.docs_dir.glob("*.md"))[:20]:
        (s.docs_dir / p.name).write_text(p.read_text())
    r = HybridRetriever(s)
    r.index_folder()
    assert r.last_index_stats["embedded"] == r.last_index_stats["chunks"]
    r2 = HybridRetriever(s)  # fresh process, same disk cache
    r2.index_folder()
    assert r2.last_index_stats["embedded"] == 0
    (s.docs_dir / "NEW.md").write_text("---\ndoc_id: NEW\ntitle: New memo\ndate: 2025-01-01\n---\nBrand new text.")
    r2.index_folder()
    assert r2.last_index_stats["embedded"] == 1


def test_access_control_filters_documents(svc):
    memo = next(d for d in svc.retriever.documents.values() if d.title == "Pricing Council Charter")
    assert memo.access == ["executive"]
    q = "Who approves discount bands deeper than 20%?"
    ids = lambda groups: [h.chunk.doc_id for h in svc.retriever.search(q, k=5, groups=groups)]  # noqa: E731
    assert memo.doc_id in ids(None) and memo.doc_id in ids({"executive"})
    assert memo.doc_id not in ids({"sales"})
    assert svc.retriever.get_document(memo.doc_id, {"sales"}) is None
    r = svc.ask(q, groups={"sales"})
    assert all(e.metadata.get("doc_id") != memo.doc_id for e in r.evidence)


def test_binary_loaders(tmp_path):
    pytest.importorskip("pypdf"), pytest.importorskip("docx"), pytest.importorskip("openpyxl")
    pytest.importorskip("reportlab")
    import docx
    from openpyxl import Workbook
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(tmp_path / "board.pdf"))
    c.drawString(72, 720, "Board minutes: the board approved the Orion expansion.")
    c.save()
    (tmp_path / "board.pdf.meta.json").write_text(json.dumps({"title": "Board minutes", "access": ["executive"]}))
    d = docx.Document()
    d.add_paragraph("Warehouse checklist for the Nashville site.")
    d.save(str(tmp_path / "checklist.docx"))
    wb = Workbook()
    wb.active.append(["vendor", "amount"])
    wb.active.append(["Atlas Freight", 1200])
    wb.save(str(tmp_path / "vendors.xlsx"))
    (tmp_path / "kpis.csv").write_text("kpi,value\nNPS,61\n")

    docs = {d.title: d for d in load_documents(tmp_path)}
    assert "Orion" in docs["Board minutes"].text and docs["Board minutes"].access == ["executive"]
    assert "Nashville" in docs["checklist"].text
    assert "vendor: Atlas Freight; amount: 1200" in docs["vendors"].text
    assert "kpi: NPS; value: 61" in docs["kpis"].text
