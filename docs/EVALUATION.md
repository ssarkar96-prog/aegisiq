# Evaluation

All numbers below use the lightweight default configuration (hashing embeddings, lexical reranker,
heuristic validator) on the Cricsheet IPL data, 2008–2026. Gold answers are computed from the database
with plain SQL, independently of the analytics engine.

## Suites

| Suite | What it contains | Role |
|---|---|---|
| Standard (`run_eval`) | 172 generated cases: 108 document questions (finals, team seasons, careers, specific matches), 47 stats questions, 17 "why" questions on flagged seasons | CI regression gate |
| Hard, dev/test (`hard_eval`) | 50 hand-written cases: paraphrases ("2019 decider"), nicknames, typos ("kholi"), relative seasons, leaderboards, comparisons, "why" without "why", out-of-scope questions, adversarial claims | Tuning (dev) and regression (test) |
| **Blind** | 37 new hand-written cases, written before tuning and run once | **The honest number** |

## Results

### Standard suite (172 cases): all gates pass
| Metric | Score |
|---|---|
| Document hit@5 / MRR | 1.00 / 1.00 |
| Answer keyword accuracy | 1.00 |
| Stats accuracy / intent accuracy | 1.00 / 1.00 |
| Investigations: right season matched / at least one factor found | 1.00 / 1.00 |
| Mean claim grounding | 1.00 (0.98 before a validator fix: "0 no result" in head-to-head evidence was read as a negation) |
| Latency p50 / p95 | ~85 ms / ~100 ms |

### Hard suite
Before fixes: **0.76**. After fixes: 1.00 on both dev and test. The test split was visible while fixing,
so this is a regression gate, not a generalisation score.

### Blind suite (run once): **0.84**

*Since then, multi-part question support has fixed one blind case ("Who finished last in IPL 2013 and how many games did they win?"). The blind set is no longer fully blind, so it hasn't been re-scored. 0.84 stays the reported number.*
| Category | Score | Notes |
|---|---|---|
| Comparisons / summaries | 3/3 | |
| Stats | 7/8 | "over the last three seasons" was read as all-time |
| Leaderboards | 6/6 | |
| Investigations | 4/4 | SRH 2021, RCB 2017, Williamson 2022, Dhoni 2019 |
| Out-of-scope refusals | 6/6 | World Cup, auction price, injuries, future seasons, non-IPL players, live match |
| Document questions | 2/4 | both "misses" gave correct answers in unexpected words ("MS Bisla" instead of "Manvinder Bisla"; bottom team shown with points rather than wins) |
| Adversarial claims | 3/6 | missed: wrong margin type (runs vs wickets), losing finalist named as champion, "reached the final" for a team that didn't qualify |
| Wrong refusals | 0% | |

## Known limitations
1. **The heuristic validator misses claims that need real understanding** (blind validation 3/6). The NLI
   cross-encoder (`AEGIS_ENTAILMENT=nli`, full install) or an LLM judge is the intended fix; it hasn't been
   measured yet.
2. **Scorecards only.** Investigations explain *what* changed on the field (e.g. "de Kock's runs for MI fell to
   0", meaning he wasn't in the side), not *why* off the field (auctions, injuries, captaincy).
3. **Rule-based understanding.** Unusual phrasings can still fail. Since the blind run, relative ranges ("over the
   last three seasons"), follow-ups ("…and Rohit's?", "what about 2017?") and two-player questions ("Kohli against
   Bumrah", which used to return Kohli's career total) have been fixed, with tests. An optional LLM
   parser and text-to-SQL exist but haven't been evaluated.
4. **Display names.** About 310 players have full names, covering every regular and every award winner. Others
   appear as Cricsheet writes them (initials plus surname).
5. **Computed league tables.** Points and net run rate are computed from match data and can differ slightly from
   official tables (e.g. rain-affected matches).
6. **Single process.** The index, rate limits and evaluation jobs live in memory.
