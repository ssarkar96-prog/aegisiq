"""FastAPI application.

    uvicorn aegisiq.api.main:app --reload

Authentication: send ``X-API-Key``. Keys, roles and access groups come from ``AEGIS_API_KEYS``
(see ``aegisiq/api/security.py``). Without keys configured the API runs in development mode.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from aegisiq import __version__
from aegisiq.api.security import Identity, KeyStore, QueryLog, RateLimiter
from aegisiq.config import get_settings
from aegisiq.schemas import Anomaly, Document, InvestigationReport, QueryRequest, QueryResponse
from aegisiq.service import AegisIQ, get_service

log = logging.getLogger("aegisiq.api")
STATIC = Path(__file__).parent / "static"
settings = get_settings()

app = FastAPI(
    title="AegisIQ",
    version=__version__,
    description="Evidence-grounded enterprise intelligence: document RAG + structured-data analysis + "
                "automated anomaly investigation, with every claim validated against cited evidence.",
)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")

app.state.keys = KeyStore(settings.api_keys)
app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
app.state.query_log = QueryLog(settings.data_dir / "logs" / "queries.jsonl" if settings.log_queries else None)
app.state.jobs = {}
if not app.state.keys.enabled:
    log.warning("AEGIS_API_KEYS not set: running in DEVELOPMENT mode without authentication")


class SqlRequest(BaseModel):
    sql: str


class EvalRequest(BaseModel):
    suite: str = "standard"  # standard | hard
    split: str = "all"


# ----------------------------------------------------------------------------- dependencies
def identity(request: Request, x_api_key: str | None = Header(default=None)) -> Identity:
    who = request.app.state.keys.resolve(x_api_key)
    if who is None:
        raise HTTPException(401, "Missing or invalid API key (send X-API-Key)")
    if not request.app.state.limiter.allow(who.user):
        raise HTTPException(429, "Rate limit exceeded")
    request.state.user = who.user
    return who


def require(role: str):
    def dep(who: Identity = Depends(identity)) -> Identity:
        if not who.has_role(role):
            raise HTTPException(403, f"Requires role '{role}' (you are '{who.role}')")
        return who
    return dep


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


# ----------------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(svc: AegisIQ = Depends(get_service)) -> dict:
    return {"status": "ok", "version": __version__, "auth": "api-key" if app.state.keys.enabled else "disabled",
            **svc.status()}


@app.get("/me")
def me(who: Identity = Depends(identity)) -> dict:
    return {"user": who.user, "role": who.role, "groups": sorted(who.groups)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request, who: Identity = Depends(require("viewer")),
          svc: AegisIQ = Depends(get_service)) -> QueryResponse:
    start = time.perf_counter()
    r = svc.ask(req.question, req.top_k, groups=who.access_groups)
    app.state.query_log.record({
        "ts": time.time(), "request_id": request.state.request_id, "user": who.user, "question": req.question,
        "intent": r.intent.value, "confidence": r.confidence, "abstained": r.abstained,
        "grounding": r.validation.grounding_score, "evidence": [e.ref for e in r.evidence],
        "latency_ms": round((time.perf_counter() - start) * 1000, 1)})
    return r


@app.get("/anomalies", response_model=list[Anomaly])
def anomalies(_: Identity = Depends(require("viewer")), svc: AegisIQ = Depends(get_service)) -> list[Anomaly]:
    return svc.detector.detect()


@app.post("/investigate/{anomaly_id}", response_model=InvestigationReport)
def investigate(anomaly_id: str, who: Identity = Depends(require("viewer")),
                svc: AegisIQ = Depends(get_service)) -> InvestigationReport:
    report = svc.investigate(anomaly_id, groups=who.access_groups)
    if report is None:
        raise HTTPException(404, f"Unknown anomaly {anomaly_id!r}")
    return report


@app.get("/documents/{doc_id}", response_model=Document)
def document(doc_id: str, who: Identity = Depends(require("viewer")), svc: AegisIQ = Depends(get_service)) -> Document:
    doc = svc.retriever.get_document(doc_id, who.access_groups)
    if doc is None:  # unknown and forbidden look the same: don't leak existence
        raise HTTPException(404, f"Unknown document {doc_id!r}")
    return doc


@app.get("/metrics/{metric}")
def metric(
    metric: str,
    region: list[str] = Query(default=[]),
    subject: list[str] = Query(default=[]),
    start: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    end: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    group_by: list[str] = Query(default=[]),
    _: Identity = Depends(require("analyst")),
    svc: AegisIQ = Depends(get_service),
) -> dict:
    try:
        return svc.tools.query_metric(metric, region, subject, start, end, group_by)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/sql")
def sql(req: SqlRequest, _: Identity = Depends(require("analyst")), svc: AegisIQ = Depends(get_service)) -> dict:
    """Read-only SQL (writes are rejected by a SQLite authorizer)."""
    try:
        return {"rows": svc.tools.run_sql(req.sql)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/ingest")
def ingest(_: Identity = Depends(require("admin")), svc: AegisIQ = Depends(get_service)) -> dict:
    """Re-index the document folder (only new/changed chunks are re-embedded) and refresh anomalies."""
    status = svc.ingest()
    return {**status, "index": svc.retriever.last_index_stats}


@app.get("/stats")
def stats(_: Identity = Depends(require("analyst"))) -> dict:
    return app.state.query_log.stats()


@app.post("/evaluate", status_code=202)
def evaluate(req: EvalRequest, _: Identity = Depends(require("admin")), svc: AegisIQ = Depends(get_service)) -> dict:
    """Start an evaluation run in the background; poll GET /evaluate/{job_id}."""
    job_id = uuid.uuid4().hex[:10]
    app.state.jobs[job_id] = {"status": "running", "suite": req.suite, "started": time.time()}

    def work():
        try:
            if req.suite == "hard":
                from aegisiq.evaluation.hard_eval import evaluate_hard

                rep = evaluate_hard(svc, req.split)
                result = {"metrics": rep["metrics"], "cases": rep["cases"]}
            else:
                from aegisiq.evaluation.run_eval import evaluate as run, load_cases

                rep = run(svc, load_cases(svc.settings.eval_path))
                result = {"metrics": rep["metrics"], "gate": rep["gate"], "passed": rep["passed"]}
            app.state.jobs[job_id].update(status="done", result=result)
        except Exception as exc:  # surfaced to the client, not swallowed
            app.state.jobs[job_id].update(status="failed", error=str(exc))

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/evaluate/{job_id}")
def evaluation_status(job_id: str, _: Identity = Depends(require("admin"))) -> dict:
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error (request %s)", getattr(request.state, "request_id", "?"))
    return JSONResponse(status_code=500, content={"detail": "Internal error",
                                                  "request_id": getattr(request.state, "request_id", None)})
