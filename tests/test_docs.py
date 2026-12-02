from collections import Counter

from aegisiq.ingestion.loader import load_documents


def test_document_mix(svc):
    kinds = Counter(d.doc_type for d in svc.retriever.documents.values())
    assert kinds["match_report"] >= 1200 and kinds["season_review"] >= 18
    assert kinds["team_season"] > 100 and kinds["player_profile"] > 100 and kinds["about"] == 1


def test_final_report_content(svc):
    final = next(d for d in svc.retriever.documents.values() if d.title.startswith("IPL 2019 Final"))
    assert "Mumbai Indians beat Chennai Super Kings by 1 run." in final.text
    assert "Player of the match: Jasprit Bumrah" in final.text
    assert final.season == 2019 and set(final.teams) == {"Mumbai Indians", "Chennai Super Kings"}


def test_front_matter_roundtrip(settings):
    docs = {d.doc_id: d for d in load_documents(settings.docs_dir)}
    d = docs["S2016"]
    assert d.season == 2016 and "Virat Kohli" in d.players and d.doc_type == "season_review"
