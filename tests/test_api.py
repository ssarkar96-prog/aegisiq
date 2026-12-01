import json
import time

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aegisiq.api import main as api  # noqa: E402
from aegisiq.api.security import KeyStore, QueryLog, RateLimiter  # noqa: E402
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
    assert body["status"] == "ok" and body["documents"] >= 200 and body["anomalies"] == 5
    assert body["auth"] == "disabled" and "validator" in body and "reranker" in body


def test_query_endpoint(client):
    r = client.post("/query", json={"question": "What was total revenue for EMEA in Q3 2025?"},
                    headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.json()["intent"] == "data" and r.json()["validation"]["passed"]
    assert r.headers["X-Request-ID"] == "abc123" and "X-Process-Time-Ms" in r.headers


def test_query_validation_error(client):
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_anomalies_and_investigation(client):
    anomalies = client.get("/anomalies").json()
    assert len(anomalies) == 5
    r = client.post(f"/investigate/{anomalies[0]['anomaly_id']}")
    assert r.status_code == 200 and r.json()["validation"]["grounding_score"] == 1.0
    assert "impact_check" in r.json()
    assert client.post("/investigate/nope").status_code == 404


def test_documents_metrics_sql(client):
    assert client.get("/documents/DOC-0001").json()["doc_id"] == "DOC-0001"
    assert client.get("/documents/NOPE").status_code == 404
    m = client.get("/metrics/revenue", params={"region": "EMEA", "start": "2025-01", "end": "2025-03"}).json()
    assert m["total"] > 0
    assert client.get("/metrics/profit").status_code == 422
    assert client.post("/sql", json={"sql": "DELETE FROM revenue"}).status_code == 400


def test_ui_served(client):
    assert "AegisIQ" in client.get("/").text


# ----------------------------------------------------------------------------- authentication & roles
def test_missing_or_bad_key_is_rejected(client, secured):
    assert client.post("/query", json={"question": "What is Project Lantern?"}).status_code == 401
    assert client.get("/anomalies", headers=H("wrong")).status_code == 401


def test_roles(client, secured):
    q = {"question": "What is Project Lantern?"}
    assert client.post("/query", json=q, headers=H("k-viewer")).status_code == 200
    assert client.post("/sql", json={"sql": "SELECT 1 AS x"}, headers=H("k-viewer")).status_code == 403
    assert client.post("/sql", json={"sql": "SELECT 1 AS x"}, headers=H("k-analyst")).json()["rows"] == [{"x": 1}]
    assert client.post("/ingest", headers=H("k-analyst")).status_code == 403
    assert client.post("/ingest", headers=H("k-admin")).status_code == 200
    assert client.get("/me", headers=H("k-analyst")).json() == {"user": "ann", "role": "analyst", "groups": ["finance"]}


def test_document_access_control(client, secured, svc):
    memo = next(d.doc_id for d in svc.retriever.documents.values() if d.title == "Pricing Council Charter")
    assert client.get(f"/documents/{memo}", headers=H("k-viewer")).status_code == 404  # no existence leak
    assert client.get(f"/documents/{memo}", headers=H("k-exec")).status_code == 200
    assert client.get(f"/documents/{memo}", headers=H("k-admin")).status_code == 200
    q = {"question": "Who approves discount bands deeper than 20%?"}
    seen = lambda key: [e["metadata"].get("doc_id") for e in  # noqa: E731
                        client.post("/query", json=q, headers=H(key)).json()["evidence"]]
    assert memo not in seen("k-viewer") and memo in seen("k-exec")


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


def test_stats(client, secured):
    client.post("/query", json={"question": "What is Project Lantern?"}, headers=H("k-viewer"))
    s = client.get("/stats", headers=H("k-analyst")).json()
    assert s["queries"] >= 1 and "abstention_rate" in s
