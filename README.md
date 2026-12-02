# AegisIQ — Evidence-Grounded IPL Intelligence

Ask anything about the IPL in plain English: *"Who scored the most runs in 2016?"*, *"Why did Mumbai
Indians do so badly in 2022?"*, *"What happened in the 2019 final?"*. AegisIQ answers from the
ball-by-ball record of every IPL match (2008–2026). It combines **document RAG** over auto-written match
reports and season reviews with **SQL analytics** over the scorecards. Every sentence cites its source
(`[E1]`, `[E2]`, …) and is **validated** against that source before it is shown.

It also scans every team and regular player for **seasons that stood out** against their own history,
such as Mumbai Indians' 2022 collapse, KKR's 2024 turnaround or Shubman Gill's 890-run 2023, and
**investigates why**. It tests measurable explanations (top-order output, death-over bowling, dot balls,
dismissal rate, departed key players…) against previous seasons and cites real matches as examples.

**Stack:** Python · LangChain · LangGraph · RAG · MCP · FastAPI · Pydantic · Qdrant · SQLite ·
Sentence Transformers · Hugging Face · PyTorch · Docker · pytest · HTML/CSS/JavaScript

**Data:** [Cricsheet](https://cricsheet.org) IPL ball-by-ball data (1,243 matches, 295k deliveries),
Open Data Commons Attribution License. The raw zip ships in `data_raw/`. Not affiliated with the IPL or BCCI.

---

## What it can answer

| Kind of question | Example | How |
|---|---|---|
| Player stats | "Thala's strike rate in 2019", "Bumrah economy in the death overs in 2020" | SQL over deliveries / scorecards |
| Leaderboards | "Most sixes at Wankhede", "best economy in 2022", "top 3 wicket takers all time" | SQL with qualification rules |
| Team records | "Where did RCB finish in 2016?", "CSK vs MI head to head", "How many titles has CSK won?" | league tables, results |
| Comparisons | "Compare Kohli's runs in 2015 and 2016", "Kohli runs from 2016 to 2018" | two-period SQL |
| Matches & seasons | "What happened in the 2019 final?", "Tell me about Lasith Malinga" | RAG over 1,645 generated documents |
| Why questions | "Why did Kohli struggle in 2022?", "What went right for KKR in 2024?" | investigation workflow |
| Player vs player | "Is Kohli a better batter than Rohit?", "Kohli vs Bumrah", "Who took more wickets, Bumrah or Malinga?" | side-by-side stats in each player's role, plus their head-to-head match-up; no verdict on "better" |
| Nicknames | "What's Kohli's nickname?", "Who is Thala?" | AegisIQ's own nickname list, cited as a separate source (not Cricsheet data) |
| Several questions at once | "Kohli's runs, average and strike rate in 2016", "How many runs did Hitman score in 2009 and what team did he play for?", "Who finished last in 2013 and how many games did they win?" | split into parts, "he / they / that season" resolved, each part answered and cited |
| Batter vs bowler | "How many runs has Kohli scored against Bumrah?", "How many times has Bumrah dismissed Kohli?" | ball-by-ball match-up |
| Follow-ups | "Bumrah's wickets in 2020? What about 2021?", "Where did CSK finish in 2010 and MI?" | the earlier question is repeated with the new season / team |
| Out of scope | "Who is the captain of CSK?", "Who will win IPL 2027?" | **refuses**, says what the data covers |

Names work the way fans type them: *Virat Kohli*, *Kohli*, *kholi* (typo), *King Kohli*; *Thala*, *Hitman*,
*SKY*, *ABD*; *CSK*, *RCB*, *Delhi Daredevils* (folded into Delhi Capitals); *Chepauk*, *Kotla*.

---

## Architecture

```mermaid
flowchart LR
    Z[(Cricsheet zip)] --> L[Loader] --> S[(SQLite: matches, deliveries,<br/>scorecards, tables, champions)]
    S --> G[Document generator] --> D[(1,645 docs: match reports,<br/>season & team reviews, profiles)]
    D --> C[Chunker] --> E[Embeddings: Sentence-Transformers<br/>or hashing] --> Q[(Qdrant / memory)]
    C --> B[BM25 inverted index]
    Q & B --> H[Hybrid retrieval → RRF → priors → reranker]
    S --> A[Season anomaly detector<br/>league-relative]
    subgraph LangGraph
      U[understand] -->|data| QD[analytics]
      U -->|document| R[retrieve] --> AS[answerable?] --> SY[synthesize] --> V[validate] --> RP[repair]
      U -->|why| INV[investigation:<br/>quantify → checks → score → examples → synthesize → validate]
      U -->|out of scope| AB[abstain]
    end
    H --> R & INV
    S --> QD & INV
    A --> INV
    LangGraph --> API[FastAPI + web UI] & MCP[MCP server]
```

**Question understanding** (`agents/nlu.py`): player/team/venue resolution (full names, Cricsheet initials,
nicknames, surnames with ambiguity notes, swapped-letter typos), seasons (single, ranges, "since 2020",
"last season"), metric, operation (stat, leaderboard, comparison, head-to-head, champion, team record), phase
(powerplay / middle / death), stage (final / playoffs), and an **out-of-scope detector** (captains,
salaries, injuries, future seasons, other formats).

**Multi-part questions** (`agents/decompose.py`): a question is split at "?", ";" and "and / also / ,"
followed by a new question word, and lists of stats ("runs, average and strike rate") become one part each.
Later parts inherit the player or team ("he", "his", "they"), the season ("that season", or none given) and the
match from the part before. A "they" that refers to the previous *answer* ("Who finished last… and how many
did they win?") is resolved from that answer. Answers are merged with renumbered sources, and a part that
can't be answered says so without hiding the rest.

**Season pages** (`/seasons`, `/seasons/2016`; data from `analytics/seasons.py`): champion and final,
an honours board (Orange and Purple Cap, most Player of the Match awards, most sixes, highest score, best
bowling, best strike rate and economy with their qualifying minimums), the points table and every match with
scores. Each match links to its full answer. Awards decided by the organisers (Player of the Tournament) aren't
in the match data and aren't shown.

**Sharing and feedback**: every answer has a link (`/?q=…`) that opens the site with that question asked, and a
"Was this answer right?" button. Votes go to `POST /feedback`, are listed at `GET /feedback` (analyst) and are
also printed to the server log as `FEEDBACK {...}` lines, because a free host's disk is wiped on each deploy.

**Analytics** (`analytics/queries.py`): every answer comes with an evidence text containing every number
it states, so the validator can check it. Rate leaderboards apply minimum qualifications (balls/innings).

**Anomaly detection** (`analytics/anomaly.py`): each team/player season is compared with the same
subject's previous 2–3 seasons: team win %, batting average plus **league-relative** strike rate, bowling
**league-relative** economy. That's needed because scoring jumped from 2023 with the impact-player rule.
138 seasons flagged, including all the famous ones.

**Investigations** (`agents/investigation.py`): checks are measurable hypotheses. For teams: batting run
rate, runs conceded, powerplay wickets, death-over economy, close finishes, top-order output, and the
previous seasons' key batter and bowler. For batters: balls per dismissal, dot %, boundary %, phase strike
rates, low scores, batting position. For bowlers: phase economies, balls per wicket, boundaries conceded,
dot %. A check is a *big factor* when it moved the explanatory way by more than its threshold. Real match
reports and innings are cited.

**Validation** (`evidence/validator.py`, `evidence/semantic.py`): a sentence is grounded only if it cites
existing evidence, shares its content, every number appears in that evidence *next to one of the
sentence's own players/teams*, entities are present (alias-aware), directions agree (rose/fell), negations
agree ("qualified" vs "did not qualify"), and results aren't reversed ("A beat B" vs "B beat A"). An NLI
cross-encoder or LLM judge is used on top when available. An **answerability gate** refuses rather than
answering from loosely related documents.

**Production**: API keys with roles (viewer/analyst/admin), document access groups, rate limiting,
request IDs, a JSON-lines query log, background evaluation jobs, embedding cache (incremental re-index),
PDF/Word/Excel/CSV loaders, MCP server.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate.bat
pip install -r requirements-lite.txt pytest httpx     # light: built-in search & validation
python -m aegisiq.data.seed                           # builds data/ from data_raw/ipl_csv.zip (~5 s)
pytest -q
uvicorn aegisiq.api.main:app --reload                 # http://localhost:8000
```

Full neural stack (Sentence-Transformers embeddings, cross-encoder reranker, NLI validator, Qdrant, LangGraph):
`pip install -r requirements.txt`. To update the data, download a newer **IPL CSV zip** from
cricsheet.org/downloads into `data_raw/ipl_csv.zip` and re-run the seed.

Evaluation:

```bash
python -m aegisiq.evaluation.run_eval --gate            # 172 generated cases (regression gate)
python -m aegisiq.evaluation.hard_eval --split test     # hand-written hard cases
python -m aegisiq.evaluation.hard_eval --split blind    # blind cases: never tuned against
```

### Deploy free on Render
- **Language:** Python 3
- **Build command:** `pip install -r requirements-lite.txt && python -m aegisiq.data.update && python -m aegisiq.data.seed`
- **Start command:** `uvicorn aegisiq.api.main:app --host 0.0.0.0 --port $PORT`
- **Environment:** `PYTHON_VERSION=3.12.10`, and optionally `AEGIS_API_KEYS` (see below)

### Keeping the data current
Cricsheet adds new IPL matches to its zip during each season. The build runs `python -m aegisiq.data.update`,
which downloads the latest zip and uses it only if it's valid and has at least as many matches. Otherwise it
keeps the bundled copy. `.github/workflows/refresh-data.yml` calls a Render deploy hook every day from March
to June and weekly the rest of the year (add the hook URL as the `RENDER_DEPLOY_HOOK_URL` repository secret).
A season still in progress is shown as such: there's no champion until its final is in the data, team
records say "the season is still in progress", and it isn't flagged as a standout season until it's over.

### Authentication (optional)
```bash
export AEGIS_API_KEYS='{"admin-secret":{"user":"me","role":"admin"},"friends-key":{"user":"friends","role":"viewer"}}'
```
Without keys the API runs in development mode (everyone is admin). Documents can carry `access` groups.

### Web pages and endpoints
| Path | What |
|---|---|
| `/` | Ask a question (`/?q=...` opens with a question asked) |
| `/seasons`, `/seasons/{year}` | Season pages |
| `POST /query` | Answer a question (viewer) |
| `GET /api/seasons`, `GET /api/seasons/{year}` | Season data (viewer) |
| `POST /feedback`, `GET /feedback` | Answer feedback (viewer / analyst) |
| `GET /anomalies`, `POST /investigate/{id}` | Standout seasons and their explanations (viewer) |
| `GET /ipl-stats?q=`, `POST /sql` | Quick stats, read-only SQL (viewer / analyst) |
| `GET /usage`, `POST /ingest`, `POST /evaluate` | Usage stats, re-index, background evaluation (analyst / admin) |

### MCP
`python -m aegisiq.mcp_server` exposes `ask_question`, `ipl_stats`, `search_documents`, `list_anomalies`,
`investigate_anomaly` and `run_sql` (read-only) to Claude Desktop and other MCP clients.

---

## Results

See [`docs/EVALUATION.md`](docs/EVALUATION.md). In short:

| Suite | Cases | Score |
|---|---|---|
| Standard (generated, gold from SQL) | 172 | retrieval hit@5 1.00 · stats accuracy 1.00 · investigations matched & explained 1.00 · grounding 0.98 |
| Hard, test split | 25 | 1.00 (tuned against, so not a fair number) |
| **Blind (never tuned against)** | 37 | **0.84 overall** · 0 wrong refusals · out-of-scope refused 6/6 · validation 3/6 |

## Project layout
```
aegisiq/
  data/          catalog (teams, venues, names, nicknames), loader, SQLite layer, document generator, seed
  analytics/     stats engine, season anomaly detector
  agents/        NLU, tools, synthesis, LangGraph workflows (questions, investigations), text-to-SQL
  retrieval/     embeddings, vector store, hybrid retriever, reranker, cricket glossary
  evidence/      lexical + semantic validator, answerability gate
  evaluation/    generated cases, hard + blind suites, runners
  api/           FastAPI app, security, web UI
  mcp_server.py
data_raw/        Cricsheet IPL CSV zip + licence
tests/           ~120 tests (data, docs, NLU, analytics, anomalies, investigations, validation, retrieval,
                 workflows, API auth/ACL/limits, MCP, evaluation gates)
```
