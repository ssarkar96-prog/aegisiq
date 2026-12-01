import asyncio
import json

import pytest

pytest.importorskip("mcp")

import aegisiq.mcp_server as server  # noqa: E402


@pytest.fixture(autouse=True)
def _use_test_service(svc, monkeypatch):
    monkeypatch.setattr(server, "get_service", lambda: svc)


def _text(result):
    if isinstance(result, tuple):  # mcp 1.x returns (content, structured)
        result = result[0]
    content = getattr(result, "content", result)
    return content[0].text


def test_tools_registered():
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert {"ask_question", "search_documents", "query_metric", "list_anomalies", "investigate_anomaly",
            "run_sql"} <= names


def test_ask_and_sql_guard():
    out = json.loads(_text(asyncio.run(server.mcp.call_tool("ask_question", {"question": "What is Project Lantern?"}))))
    assert out["grounding"] == 1.0 and out["evidence"]
    err = json.loads(_text(asyncio.run(server.mcp.call_tool("run_sql", {"sql": "DROP TABLE revenue"}))))
    assert "error" in err
