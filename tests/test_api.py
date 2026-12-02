import json
import time

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aegisiq.api import main as api  # noqa: E402
from aegisiq.api.security import FeedbackLog, KeyStore, QueryLog, RateLimiter  # noqa: E402
from aegisiq.service import get_service  # noqa: E402

KEYS = {
    "k-admin": {"user": "ada", "role": "admin"},
    "k-analyst": {"user": "ann", "role": "analyst", "groups": ["finance"]},
    "k-viewer": {"user": "vic", "role": "viewer", "groups": ["sales"]},
    "k-exec": {"user": "eve", "role": "viewer", "groups": ["executive"]},
}


@pytest.fixture(scope="module")
def client(svc):
    api.app.dependency_overrides[get_service] = lambda: svc
    api.app.state.query_log = QueryLog(None)  # don't write log files during tests
    api.app.state.feedback = FeedbackLog(None)
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides.clear()


@pytest.fixture
def secured():
    old = api.app.state.keys, api.app.state.limiter
    api.app.state.keys, api.app.state.limiter = KeyStore(json.dumps(KEYS)), RateLimiter(1000)
    yield
    api.app.state.keys, api.app.state.limiter = old


def H(key):
    return {"X-API-Key": key}


# ----------------------------------------------------------------------------- dev mode (no keys configured)
def test_health_dev_mode(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] >= 1500 and body["anomalies"] > 50 and body["matches"] >= 1200
    assert body["auth"] == "disabled" and "validator" in body and "reranker" in body


def test_query_endpoint(client):
    r = client.post("/query", json={"question": "How many runs did Virat Kohli score in 2016?"},
                    headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.json()["intent"] == "data" and r.json()["validation"]["passed"]
    assert r.headers["X-Request-ID"] == "abc123" and "X-Process-Time-Ms" in r.headers


def test_query_validation_error(client):
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_anomalies_and_investigation(client):
    anomalies = client.get("/anomalies").json()
    assert len(anomalies) > 50
    r = client.post("/investigate/team-mumbai-indians-2022-slump")
    assert r.status_code == 200 and r.json()["validation"]["grounding_score"] == 1.0
    assert r.json()["key_matches"]
    assert client.post("/investigate/nope").status_code == 404


def test_documents_stats_sql(client):
    assert client.get("/documents/S2016").json()["doc_id"] == "S2016"
    assert client.get("/documents/NOPE").status_code == 404
    assert client.get("/ipl-stats", params={"q": "Kohli runs in 2016"}).json()["value"] == 973
    assert client.post("/sql", json={"sql": "DELETE FROM matches"}).status_code == 400


def test_ui_served(client):
    html = client.get("/").text
    assert "What would you like to know about the IPL?" in html
    # link previews need an absolute image address, filled in from the request
    assert '<meta property="og:image" content="http://testserver/static/og-image.png"' in html
    assert "{{BASE_URL}}" not in client.get("/seasons/2016").text
    proxied = client.get("/", headers={"x-forwarded-proto": "https", "host": "aegisiq.example"}).text
    assert 'content="https://aegisiq.example/static/og-image.png"' in proxied


def test_icons_and_uptime_checks(client):
    ico = client.get("/favicon.ico")
    assert ico.status_code == 200 and ico.headers["content-type"] == "image/x-icon"
    assert client.get("/static/og-image.png").status_code == 200
    assert client.get("/static/apple-touch-icon.png").status_code == 200
    for path in ("/", "/health", "/seasons"):  # uptime monitors may send HEAD instead of GET
        assert client.head(path).status_code == 200


# ----------------------------------------------------------------------------- authentication & roles
def test_missing_or_bad_key_is_rejected(client, secured):
    assert client.post("/query", json={"question": "Who won IPL 2019?"}).status_code == 401
    assert client.get("/anomalies", headers=H("wrong")).status_code == 401


def test_roles(client, secured):
    q = {"question": "Who won IPL 2019?"}
    assert client.post("/query", json=q, headers=H("k-viewer")).status_code == 200
    assert client.post("/sql", json={"sql": "SELECT 1 AS x"}, headers=H("k-viewer")).status_code == 403
    assert client.post("/sql", json={"sql": "SELECT 1 AS x"}, headers=H("k-analyst")).json()["rows"] == [{"x": 1}]
    assert client.post("/ingest", headers=H("k-analyst")).status_code == 403
    assert client.post("/ingest", headers=H("k-admin")).status_code == 200
    assert client.get("/me", headers=H("k-analyst")).json() == {"user": "ann", "role": "analyst", "groups": ["finance"]}


def test_document_access_control(client, secured, svc):
    from aegisiq.schemas import Document

    docs = list(svc.retriever.documents.values())
    secret = Document(doc_id="SEL-1", title="Selector notes", doc_type="note", date="2026-01-01",
                      access=["executive"], text="Selector notes: Virat Kohli fitness and form review.")
    svc.retriever.index_documents(docs + [secret])
    try:
        assert client.get("/documents/SEL-1", headers=H("k-viewer")).status_code == 404  # no existence leak
        assert client.get("/documents/SEL-1", headers=H("k-exec")).status_code == 200
        assert client.get("/documents/SEL-1", headers=H("k-admin")).status_code == 200
    finally:
        svc.retriever.index_documents(docs)


def test_rate_limit(client, secured):
    api.app.state.limiter = RateLimiter(2)
    codes = [client.get("/anomalies", headers=H("k-viewer")).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_background_evaluation_job(client, secured):
    r = client.post("/evaluate", json={"suite": "hard", "split": "test"}, headers=H("k-admin"))
    assert r.status_code == 202
    job = r.json()["job_id"]
    for _ in range(120):
        status = client.get(f"/evaluate/{job}", headers=H("k-admin")).json()
        if status["status"] != "running":
            break
        time.sleep(0.5)
    assert status["status"] == "done", status
    assert status["result"]["metrics"]["overall"] >= 0.85
    assert client.post("/evaluate", json={}, headers=H("k-viewer")).status_code == 403


def test_usage(client, secured):
    client.post("/query", json={"question": "Who won IPL 2019?"}, headers=H("k-viewer"))
    s = client.get("/usage", headers=H("k-analyst")).json()
    assert s["queries"] >= 1 and "abstention_rate" in s


def test_season_pages_and_api(client):
    assert client.get("/seasons").status_code == 200 and "season.js" in client.get("/seasons/2016").text
    index = client.get("/api/seasons").json()
    assert index[0]["season"] >= index[-1]["season"] and any(s["season"] == 2016 for s in index)
    d = client.get("/api/seasons/2016").json()
    assert d["champion"] == "Sunrisers Hyderabad" and d["final"]["label"] == "Final"
    caps = {a["key"]: a for a in d["awards"]}
    assert caps["orange_cap"]["player"] == "Virat Kohli" and caps["orange_cap"]["value"] == "973 runs"
    assert len(d["matches"]) == 60 and len(d["table"]) == 8
    assert client.get("/api/seasons/1999").status_code == 404


def test_feedback(client, secured):
    r = client.post("/feedback", json={"question": "Kohli runs in 2016", "rating": "down", "comment": "wrong"},
                    headers=H("k-viewer"))
    assert r.status_code == 201
    assert client.post("/feedback", json={"question": "x", "rating": "meh"}, headers=H("k-viewer")).status_code == 422
    assert client.get("/feedback", headers=H("k-viewer")).status_code == 403
    summary = client.get("/feedback", headers=H("k-analyst")).json()
    assert summary["counts"]["down"] >= 1 and summary["recent"][0]["comment"] == "wrong"
