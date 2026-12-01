# AegisIQ — Evidence-Grounded Enterprise Intelligence Platform

> **v2:** see [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md) for the changes, the hard and blind evaluation
> suites, and before/after results. On a blind held-out set: overall accuracy went from 42% to **80%**, wrong
> refusals from 44% to **8%**, and adversarial-claim detection from 31% to **63%** (heuristics only; NLI not yet measured).

AegisIQ answers business questions by combining **document RAG** with **structured-data analysis**.
Every sentence it produces cites its evidence (`[E1]`, `[E2]`, …) and is **validated** against that
evidence before it is returned. When it detects a business anomaly (a revenue decline or an expense
spike), it runs an **automated investigation**: it quantifies the impact, checks whether the change is
isolated, tests competing root-cause hypotheses against documents, and writes a grounded narrative.

**Stack:** Python · LangChain · LangGraph · RAG · MCP · FastAPI · Pydantic · Qdrant · SQLite ·
Sentence Transformers · Hugging Face · PyTorch · Docker · pytest · HTML/CSS/JavaScript

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        D[(208 documents<br/>markdown + front matter)]
        S[(SQLite<br/>revenue · expenses)]
    end
    subgraph Retrieval
        C[Chunker] --> E[Sentence-Transformers<br/>embeddings]
        E --> Q[(Qdrant)]
        C --> B[BM25]
        Q & B --> H[Hybrid retriever<br/>RRF + metadata priors]
    end
    subgraph Analytics
        S --> AD[Anomaly detector<br/>robust z / clean baseline]
    end
    subgraph Agents[LangGraph workflows]
        U[understand] -->|document| R[retrieve] --> AS[assess answerability]
        U -->|data| QD[query_data]
        U -->|why?| INV[investigate]
        AS --> SY[synthesize] --> V[validate] -->|ungrounded| RP[repair] --> V
        AS -->|insufficient| AB[abstain]
        INV --> IW[[quantify → scope → hypothesize →<br/>gather evidence → score → synthesize → validate]]
    end
    D --> C
    H --> R & IW
    S --> QD & IW
    AD --> INV
    Agents --> API[FastAPI + Web UI]
    Agents --> MCP[MCP server]
```

### The two workflows

**Question answering** (`aegisiq/agents/graph.py`):

| Node | What it does |
|---|---|
| `understand` | Deterministic NLU: intent (`document` / `data` / `hybrid`) plus regions, products, departments, period and metric |
| `retrieve` | Hybrid dense + BM25 search with Reciprocal Rank Fusion and soft metadata priors |
| `query_data` | Whitelisted, parameterised SQL aggregation, returned as citable data evidence |
| `investigate` | "Why" questions are matched to a detected anomaly and handed to the investigation workflow |
| `assess` | Answerability gate: abstains unless one evidence item covers the question's named terms |
| `synthesize` | Extractive (default, can't hallucinate) or any LangChain chat model (`AEGIS_LLM_MODEL`) |
| `validate` → `repair` | Claim-level validation; ungrounded claims are stripped (a cycle in the graph) |

**Anomaly investigation** (`aegisiq/agents/investigation.py`):
`quantify → scope → hypothesize → gather_evidence → score_hypotheses → synthesize → validate`

* **quantify**: impact against a clean baseline, plus a monthly series (SQL evidence)
* **scope**: is the change isolated? Compares sibling products/departments with the prior window
* **hypothesize**: 5 candidate causes per anomaly type (competition, channel loss, FX, billing,
  churn; campaign, incident, cloud overrun, vendor pricing, headcount)
* **gather_evidence**: one targeted retrieval per hypothesis, restricted to the anomaly's time window
* **score_hypotheses**: *exclusive attribution* (each document supports only the hypothesis it
  matches best) and a *relative gate* (hypotheses far weaker than the leader become "weak"), so
  red-herring documents don't inflate alternative explanations
* **synthesize / validate**: a cited narrative, validated sentence by sentence

### Evidence validation (`aegisiq/evidence/validator.py`)
A claim is **grounded** only if (1) it cites evidence that exists, (2) its content words are covered
by the cited evidence, and (3) **every number in it appears in the cited evidence**. Numbers are
unit-normalised, so "USD 1.4 million" matches "1,400,000". This is what catches hallucinated figures.

---

## Quick start

```bash
pip install -r requirements.txt          # full stack (PyTorch, sentence-transformers, Qdrant, LangGraph…)
python -m aegisiq.data.seed              # generate the synthetic enterprise dataset
uvicorn aegisiq.api.main:app --reload    # http://localhost:8000  (UI)  ·  /docs (OpenAPI)
```

Docker (API + Qdrant + MCP server):

```bash
docker compose up --build                # UI on :8000, MCP (streamable HTTP) on :8001
```

MCP (e.g. Claude Desktop `claude_desktop_config.json`):

```json
{ "mcpServers": { "aegisiq": { "command": "python", "args": ["-m", "aegisiq.mcp_server"], "cwd": "/path/to/aegisiq" } } }
```

Tests and evaluation:

```bash
pytest -q
python -m aegisiq.evaluation.run_eval --gate --out data/eval_report.json      # easy suite: regression gate
python -m aegisiq.evaluation.hard_eval --split test --show-failures            # hard suite
python -m aegisiq.evaluation.hard_eval --split blind                           # blind held-out suite
```

Authentication (optional; without it the API runs in development mode):

```bash
# PowerShell:  $env:AEGIS_API_KEYS='{"k1":{"user":"ada","role":"admin"},"k2":{"user":"vic","role":"viewer","groups":["sales"]}}'
export AEGIS_API_KEYS='{"k1":{"user":"ada","role":"admin"},"k2":{"user":"vic","role":"viewer","groups":["sales"]}}'
curl -H "X-API-Key: k2" -X POST localhost:8000/query -H "Content-Type: application/json" -d '{"question":"What is Project Lantern?"}'
```
Roles: `viewer` (ask, investigate, read permitted documents) < `analyst` (+ metrics, SQL, stats) < `admin`
(+ ingest, evaluation jobs, all documents). Documents carry `access` groups (front matter or `.meta.json`).

### Graceful degradation
Every heavy dependency has a drop-in fallback, so the system runs (and CI tests) anywhere:

| Component | Production | Fallback (auto) |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (PyTorch) | Signed feature-hashing embedder |
| Vector DB | Qdrant (server or embedded) | NumPy in-memory store |
| Orchestration | LangGraph `StateGraph` | API-compatible built-in `StateGraph` |
| Synthesis | Any LangChain chat model + validation gate | Deterministic extractive synthesizer |

`GET /health` reports which backends are active.

---

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and active backends (no auth) |
| GET | `/me` | Caller's user, role, groups |
| POST | `/query` | `{"question": "..."}` → answer, evidence, claim validation, confidence, trace |
| GET | `/anomalies` | Detected revenue declines and expense spikes |
| POST | `/investigate/{anomaly_id}` | Full investigation report |
| GET | `/documents/{doc_id}` | Source document |
| GET | `/metrics/{metric}` | `revenue · expenses · units · gross_margin` with filters and `group_by` |
| POST | `/sql` | Read-only SQL (writes, DDL and PRAGMA are blocked by a SQLite authorizer) |
| POST | `/evaluate` | Start a background evaluation job (`{"suite": "standard"\|"hard", "split": ...}`) |
| GET | `/evaluate/{job_id}` | Job status and results |
| GET | `/stats` | Query counts, abstention rate, latency |
| POST | `/ingest` | Re-index documents (incremental: only changed chunks are re-embedded) |

---

## Data and evaluation

`python -m aegisiq.data.seed` deterministically generates a fictional company ("Helix Dynamics"):

* **SQLite**: 24 months × 4 regions × 4 products (revenue, units, COGS) and × 5 departments (expenses)
* **208 documents**: QBRs, budget reviews, policies, release notes, contracts, case studies, incident
  reports, HR and strategy memos. Includes deliberate red herrings (e.g. "vendor price uplift",
  "open roles filled").
* **5 planted anomalies**, each explained by 2–3 documents: EMEA Cloud Suite decline (competitor
  pricing plus reseller exit), APAC Marketing spike (campaign), NA Operations spike (flood), LATAM
  FieldOps decline (FX plus billing migration), NA IT spike (autoscaling misconfiguration)
* **137 evaluation queries**: 101 retrieval (gold documents and answer keywords), 31 data (gold
  numbers computed from SQL), 5 investigations (gold root causes)

Results (lightweight fallback backends, deterministic):

| Metric | Score |
|---|---|
| Retrieval hit@5 / recall@5 / MRR | 1.00 / 0.99 / 0.98 |
| Answer keyword accuracy | 1.00 |
| Data numeric accuracy (±0.5%) / intent accuracy | 1.00 / 1.00 |
| Anomaly detection recall (no false positives) | 5 / 5 |
| Root-cause recall | 1.00 |
| Mean claim grounding | 1.00 |
| Out-of-scope questions abstained | 6 / 6 in tuning set, 0 false abstentions |

> **Honest caveat:** the benchmark is synthetic and the queries name the same entities the documents
> use, so near-perfect scores are expected. The suite is mainly a **regression gate** (CI fails if a
> change drops any metric below its threshold in `THRESHOLDS`). To measure real-world quality, swap
> in your own documents and labelled questions; the harness is unchanged.

---

## Project layout

```
aegisiq/
  config.py               settings (env prefix AEGIS_)
  schemas.py              Pydantic models: Evidence, Claim, Anomaly, Hypothesis, reports…
  text.py                 tokenising, light stemming, unit-aware number extraction
  data/                   catalog, SQLite access layer (+ read-only authorizer), synthetic seed generator
  ingestion/loader.py     front-matter parsing, paragraph-aware chunking
  retrieval/              embeddings (ST / hashing), vector store (Qdrant / memory), hybrid retriever
  analytics/anomaly.py    robust anomaly detection with clean-history baselines
  agents/                 NLU, tools (+ LangChain adapters), synthesis, LangGraph workflows
  evidence/               claim validator, answerability gate
  evaluation/run_eval.py  metrics + quality gate
  api/                    FastAPI app + static web UI
  mcp_server.py           MCP tools (works with mcp SDK v1 and v2)
  service.py              composition root
tests/                    130+ tests: data, retrieval, NLU, analytics, anomalies, validation, investigations,
                          workflows, API (auth/ACL/rate limits/jobs), MCP, eval gates
docs/IMPROVEMENTS.md      v2 changes, hard/blind evaluation, before/after results, remaining limitations
```

## Resume bullets → implementation

| Claim | Where |
|---|---|
| Agentic platform combining document RAG and structured-data analysis; 200+ docs, 100+ queries | `agents/graph.py`, `retrieval/`, `data/`; 208 docs and 137 eval queries |
| Investigation workflows that turn anomalies into evidence-grounded analysis | `analytics/anomaly.py`, `agents/investigation.py` |
| Retrieval, tool invocation, stateful agent workflows, evidence validation, deterministic eval, API | `retrieval/retriever.py`, `agents/tools.py`, `agents/graph.py`, `evidence/`, `evaluation/`, `api/main.py`, `mcp_server.py` |
| Automated tests for retrieval quality, grounding, workflow behaviour, API reliability | `tests/` and `.github/workflows/ci.yml` (lite plus full-stack matrix) |
