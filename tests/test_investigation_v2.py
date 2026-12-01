from aegisiq.agents.investigation import InvestigationWorkflow


def test_negated_cues_do_not_count():
    toks = InvestigationWorkflow._cue_tokens("The issue is pricing currency and billing, not demand. Churn rose.")
    assert "demand" not in toks and "billing" in toks and "churn" in toks
    assert "cloud" not in InvestigationWorkflow._cue_tokens("Cloud Suite revenue fell")


def test_impact_check_reconciles_documented_amounts(svc):
    ops = svc.investigate("exp-north-america-operations-2025-09")
    it = svc.investigate("exp-north-america-it-2024-11")
    lantern = svc.investigate("exp-apac-marketing-2025-03")
    assert 80 <= ops.impact_check.coverage_pct <= 120  # USD 1.4M + 0.9M vs observed gap
    assert 80 <= it.impact_check.coverage_pct <= 120
    assert lantern.impact_check.coverage_pct > 150 and "exceed" in lantern.impact_check.note
    assert ops.validation.grounding_score == 1.0


def test_revenue_drivers_without_amounts_are_flagged_unquantified(svc):
    r = svc.investigate("rev-emea-cloud-suite-2025-07")
    assert r.impact_check.coverage_pct is None and "not quantified" in r.impact_check.note


def test_unexplained_evidence_is_surfaced(svc, settings):
    from aegisiq.schemas import Document

    docs = list(svc.retriever.documents.values()) + [Document(
        doc_id="X-1", title="North America Operations note — September 2025", doc_type="memo", date="2025-09-20",
        region="North America", department="Operations",
        text="North America Operations expenses in September 2025 included a one-off relocation of the Phoenix "
             "assembly line, approved by the COO.")]
    svc.retriever.index_documents(docs)
    try:
        r = svc.investigate("exp-north-america-operations-2025-09")
        titles = {e.evidence_id: e.title for e in r.evidence}
        assert any("Phoenix" in svc.retriever.documents[e.metadata["doc_id"]].text
                   for e in r.evidence if e.evidence_id in r.unexplained_evidence)
        assert titles
    finally:
        svc.retriever.index_documents(docs[:-1])
