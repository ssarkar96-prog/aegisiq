"""MCP server exposing AegisIQ tools to any MCP client (Claude Desktop, IDEs, other agents).

    python -m aegisiq.mcp_server                 # stdio transport
    python -m aegisiq.mcp_server --http          # streamable HTTP on :8001

Works with the ``mcp`` Python SDK v2 (``MCPServer``) and v1 (``FastMCP``).
"""

from __future__ import annotations

import argparse
import json

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore

from aegisiq.service import get_service

mcp = _Server(
    name="aegisiq",
    instructions="Evidence-grounded IPL cricket intelligence (2008 onwards, Cricsheet data). Use ask_question for "
                 "natural-language questions, list_anomalies + investigate_anomaly for 'why did X happen' analysis, "
                 "and search_documents / ipl_stats / run_sql for raw evidence. Always cite evidence ids.",
)


@mcp.tool()
def ask_question(question: str) -> str:
    """Answer a business question with cited, validated evidence (documents + SQL)."""
    r = get_service().ask(question)
    return json.dumps({"answer": r.answer, "confidence": r.confidence, "intent": r.intent.value,
                       "grounding": r.validation.grounding_score,
                       "evidence": [{"id": e.evidence_id, "title": e.title, "ref": e.ref} for e in r.evidence]})


@mcp.tool()
def search_documents(query: str, k: int = 5, team: str | None = None, season: int | None = None) -> str:
    """Hybrid search over IPL match reports, season reviews, team seasons and player profiles."""
    hits = get_service().tools.search_documents(query, k=k, teams=[team] if team else None, season_from=season,
                                                 season_to=season)
    return json.dumps(hits, default=str)


@mcp.tool()
def ipl_stats(question: str) -> str:
    """Answer an IPL stats question from the database, e.g. 'Kohli runs in 2016', 'most wickets at Wankhede'."""
    return json.dumps(get_service().tools.stats(question), default=str)


@mcp.tool()
def list_anomalies() -> str:
    """Team and player seasons that stand out against their own previous seasons."""
    return json.dumps(get_service().tools.list_anomalies(), default=str)


@mcp.tool()
def investigate_anomaly(anomaly_id: str) -> str:
    """Run the automated 'why' investigation for an anomaly id from list_anomalies."""
    report = get_service().investigate(anomaly_id)
    if report is None:
        return json.dumps({"error": f"unknown anomaly {anomaly_id}"})
    return report.model_dump_json(include={"narrative", "confidence", "hypotheses", "key_matches", "evidence",
                                           "validation"})


@mcp.tool()
def run_sql(sql: str) -> str:
    """Read-only SQL over matches, deliveries, batting, bowling, team_innings, standings, champions, appearances.
    Players use Cricsheet names, e.g. 'V Kohli'."""
    try:
        return json.dumps(get_service().tools.run_sql(sql), default=str)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    args = parser.parse_args()
    mcp.run(transport="streamable-http" if args.http else "stdio")


if __name__ == "__main__":
    main()
