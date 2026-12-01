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
    instructions="Evidence-grounded enterprise intelligence. Use ask_question for natural-language questions, "
                 "list_anomalies + investigate_anomaly for root-cause analysis, and search_documents / "
                 "query_metric / run_sql for raw evidence. Always cite evidence ids in your answers.",
)


@mcp.tool()
def ask_question(question: str) -> str:
    """Answer a business question with cited, validated evidence (documents + SQL)."""
    r = get_service().ask(question)
    return json.dumps({"answer": r.answer, "confidence": r.confidence, "intent": r.intent.value,
                       "grounding": r.validation.grounding_score,
                       "evidence": [{"id": e.evidence_id, "title": e.title, "ref": e.ref} for e in r.evidence]})


@mcp.tool()
def search_documents(query: str, k: int = 5, region: str | None = None) -> str:
    """Hybrid (dense + BM25) search over enterprise documents."""
    hits = get_service().tools.search_documents(query, k=k, regions=[region] if region else None)
    return json.dumps(hits, default=str)


@mcp.tool()
def query_metric(metric: str, region: str | None = None, subject: str | None = None, start: str | None = None,
                 end: str | None = None, group_by: str | None = None) -> str:
    """Aggregate revenue | expenses | units | gross_margin. Months are YYYY-MM; group_by is comma-separated."""
    result = get_service().tools.query_metric(
        metric, [region] if region else None, [subject] if subject else None, start, end,
        [g.strip() for g in group_by.split(",")] if group_by else None)
    return json.dumps(result, default=str)


@mcp.tool()
def list_anomalies() -> str:
    """List detected revenue declines and expense spikes."""
    return json.dumps(get_service().tools.list_anomalies(), default=str)


@mcp.tool()
def investigate_anomaly(anomaly_id: str) -> str:
    """Run the automated root-cause investigation for an anomaly id from list_anomalies."""
    report = get_service().investigate(anomaly_id)
    if report is None:
        return json.dumps({"error": f"unknown anomaly {anomaly_id}"})
    return report.model_dump_json(include={"narrative", "confidence", "hypotheses", "evidence", "validation"})


@mcp.tool()
def run_sql(sql: str) -> str:
    """Read-only SQL over revenue(month, region, product, revenue, units, cogs) and
    expenses(month, region, department, amount)."""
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
