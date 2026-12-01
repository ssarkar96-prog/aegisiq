# AegisIQ v2: what changed and how much it helped

This release addresses the limitations identified in v1. Every change was measured on a new
**hard evaluation suite**, because the original generated suite was too easy (it scored about 100% before
and after, so it can't show progress).

## How it was measured

| Suite | Cases | What it contains | Role |
|---|---|---|---|
| Standard (`run_eval`) | 137 | Generated questions that reuse the documents' own names | Regression gate only |
| Hard, `dev` split | 42 | Paraphrases, typos, relative dates, analytics, "why" without "why", out-of-scope, adversarial claims | Used for tuning |
| Hard, `test` split | 42 | Same kinds of case, never used to choose thresholds | Reported |
| **Blind** | 51 | Written *after* all tuning was finished and run once | **The honest number** |

> **Caveat on `test`:** I could read the `test` questions while writing the parser rules and glossary,
> so the `test` split is not fully held out. The **blind** set is the number to quote.

## Results

| Category | v1 (dev+test) | v2 dev | v2 test | **v2 blind** |
|---|---|---|---|---|
| Paraphrased retrieval | 0.35 | 0.92 | 0.85 | **0.81** |
| Multi-document | 0.75 | 0.50 | 1.00 | **0.50** |
| Data (paraphrase, typos, relative dates) | 0.30 | 1.00 | 1.00 | **1.00** |
| Analytics (growth, YoY, rank, share, margin) | 0.25 | 1.00 | 1.00 | **0.80** |
| Investigations phrased without "why" | 0.17 | 1.00 | 1.00 | **1.00** |
| Out-of-scope refusal | 0.86 | 1.00 | 1.00 | **0.86** |
| Adversarial claim detection | 0.31 | 1.00 | 1.00 | **0.63** |
| **Overall** | **0.42** | 0.95 | 0.95 | **0.80** |
| Wrongly refused answerable questions | 44% | 7% | 7% | **8%** |

The standard suite still passes every quality gate (retrieval MRR 0.99, data accuracy 1.00, 5/5 anomalies,
root-cause recall 1.00, grounding 1.00).

All numbers use the dependency-free fallbacks (hashing embeddings, lexical reranker, heuristic
validator). The neural components (Sentence-Transformers, cross-encoder reranker, NLI validator) are
wired in but were not available in the build environment. Re-run the suites after
`pip install -r requirements.txt` to measure them.

## What changed, by limitation

### 1. Evaluation was too easy
- `aegisiq/evaluation/hard_cases.py`: 84 hand-written hard cases with fixed dev/test splits and gold answers
  resolved at runtime (documents by title, numbers from SQL), plus 51 blind cases.
- `python -m aegisiq.evaluation.hard_eval --split dev|test|blind --show-failures`
- The answerability threshold (0.6) was chosen on **dev only**, trading slightly more refusals for zero
  out-of-scope answers on dev.
- `tests/test_hard_eval.py` turns the test split into a CI regression gate.

### 2. Rule-based query understanding
`aegisiq/agents/nlu.py` (`QueryParser`):
- **Typo correction** against catalog and metric vocabulary ("revnue" → revenue, "Analytcs" → Analytics).
- **Synonyms and countries**: sell/sales/income → revenue; logistics → Operations; Brazil → LATAM; "US" is case-sensitive.
- **Periods**: ranges ("between July and September 2025"), seasons, "late/early/mid <year>",
  **relative dates** (last quarter, YTD, past N months, last year), anchored to the latest month in the data
  (`AEGIS_REFERENCE_MONTH` to override).
- **Unknown-entity detection**: "Antarctica", "Quantum Teleport" or "office plants" now get a refusal
  instead of a company-wide total. **Document-only names** ("Memphis") route to document search.
- **Broader intent**: "Did X drop…", "What's behind the spike…" and "Something unusual…" trigger investigations.
- Optional `LLMQueryParser` (structured output into the same schema, falls back to the rules).

### 3. Narrow data questions
`aegisiq/analytics/queries.py` (`AnalyticsEngine`): period change, year-over-year, ranking
(highest/lowest), growth ranking, share of total and gross-margin %. Each answer's evidence text
contains every number the answer states, so the validator can check it.
Optional `agents/text_to_sql.py`: an LLM writes SQL for anything else, executed through the read-only authorizer.

### 4. Scripted investigations
`aegisiq/agents/investigation.py`:
- **Negation-aware cue matching**: "the issue is *not* demand" no longer supports the demand hypothesis.
- **Discovery step**: relevant in-window documents that no accepted cause explains are surfaced as
  `unexplained_evidence` for human review.
- **Impact check**: amounts stated in supporting documents are compared with the observed gap. For the
  Memphis flood they explain 98% and for the cloud misconfiguration 101%. Project Lantern's USD 2.1M
  budget is 244% of the observed spike, which is flagged.
- Hypothesis libraries for **revenue surges and expense drops**, plus optional LLM-proposed hypotheses.

### 5. Basic anomaly detection
`aegisiq/analytics/anomaly.py`:
- **Both directions**: declines and surges, spikes and drops.
- **Seasonality (two-pass, pooled across series)**: the EMEA decline now correctly runs through December
  instead of being masked by the December seasonal bump.
- **Region- and company-level detection** for declines spread thinly across products. These are reported
  only when no finer anomaly already explains them.
- Still exactly 5 detections and no false positives on the seed data.

### 6. Word-based validation
`aegisiq/evidence/semantic.py` (`SemanticValidator`), applied after the lexical checks:
- **Entity consistency**, alias-aware ("EMEA" in a claim citing an APAC document is rejected).
- **Direction conflicts** (rose vs fell, appreciated vs depreciated, fell vs remained stable).
- **Polarity**: negation on one side only.
- Pluggable **NLI cross-encoder** (`cross-encoder/nli-deberta-v3-xsmall`, used automatically with the full
  install) or **LLM judge**.

### 7. Retrieval and scale
- **Reranker** (`retrieval/rerank.py`): cross-encoder `ms-marco-MiniLM-L-6-v2`, or a lexical fallback that
  rewards query terms co-occurring in one sentence.
- **Domain glossary** for query expansion (`retrieval/glossary.py`, extendable via `AEGIS_GLOSSARY_PATH`).
- **IDF-weighted, fuzzy answerability** (`evidence/answerability.py`), which cut wrong refusals from 44% to about 8%.
- **Inverted-index BM25**: scoring touches only the query terms' postings.
- **Incremental indexing**: an on-disk embedding cache, so re-ingesting re-embeds only new or changed chunks.
- **Loaders for PDF, Word, Excel and CSV**, with optional `<file>.meta.json` sidecars for metadata and access groups.

### 8. Production readiness
`aegisiq/api/security.py` and `api/main.py`:
- **API keys with roles** (viewer, analyst, admin) via `AEGIS_API_KEYS`.
- **Document-level access control**: documents carry `access` groups, and retrieval, investigations and
  `/documents` are filtered. A forbidden document returns 404, so its existence isn't leaked.
- **Per-key rate limiting** (token bucket), configurable CORS.
- **Request IDs**, a **JSON-lines query audit log** (`data/logs/queries.jsonl`) and `/stats`.
- **Background evaluation jobs** (`POST /evaluate` → `GET /evaluate/{job_id}`).

## Remaining limitations

Results from the blind set, not guesses:

1. **The heuristic validator misses contradictions that need understanding** (blind: 63%). It doesn't catch
   "stopped using expedited freight" (vs "switched to"), a wrong root cause, or "stay elevated" (vs "return
   to normal"). The NLI or LLM judge is the real fix. Enable the full install or `AEGIS_LLM_MODEL` and re-measure.
2. **Paraphrase coverage still depends on the glossary** when no neural reranker is present. About 8% of
   answerable questions are cautiously refused. The cross-encoder path should close much of that gap, but
   it hasn't been measured yet.
3. **Multi-part questions** that need two documents with different vocabularies can fail the "one
   document must answer" gate (blind multi-hop: 1 of 2). A question-decomposition step would help.
4. **Vocabulary gaps in analytics**: "smallest *budget*" isn't recognised as spending.
5. **Investigations still match keywords to known causes.** Discovery surfaces documents those causes don't
   explain, and LLM-proposed hypotheses are optional, but there is no causal inference: "supported" still
   means a matching document exists in the right time window.
6. **Revenue drivers aren't quantified** unless documents state monetary amounts.
7. **Single process**: the index, rate limiter and job registry live in memory. Running several instances
   needs a shared vector DB (Qdrant server, already supported), Redis for limits and jobs, and a persistent
   embedding cache.
8. **Auth is API-key based**. SSO/OIDC and group sync from an identity provider would come next.
9. **The neural components** (embeddings, cross-encoder, NLI, LLM paths) are implemented but were not run in
   the build environment.
