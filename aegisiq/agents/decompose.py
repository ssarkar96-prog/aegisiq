"""Split a multi-part question into self-contained sub-questions.

    "How many runs did Hitman score in 2009 and what team did he play for in that season?"
      -> "How many runs did Hitman score in 2009"
      -> "what team did Rohit Sharma play for in IPL 2009"

    "Jadeja's runs and wickets in 2021"
      -> "Jadeja's runs in 2021", "Jadeja's wickets in 2021"

Each part is answered by the normal workflow (stats, documents or an investigation), and the
results are merged. Splitting is conservative: a clause boundary needs a new question word
after "and" / "," / "?" / ";", so "between 2016 and 2018", "CSK and MI" or "compare 2015 and
2016" stay whole. Later parts inherit the subject (pronouns such as "he", "his", "they"), the
season ("that season", or no season at all) and the stage (final) from the part before.
"""
from __future__ import annotations

import re

from aegisiq.agents.nlu import METRICS, QueryParser
from aegisiq.data.catalog import CASE_SENSITIVE_NICKNAMES, TEAM_ALIASES
from aegisiq.data.names import display
from aegisiq.schemas import QueryEntities, QueryResponse, ValidationReport

MAX_PARTS = 5

_QWORD = (r"(?:what|which|who|whom|whose|how|where|when|why|did|does|do|was|were|is|are|has|have|had|can|"
          r"could|tell|give|show|list|name)\b")
# hard boundaries: "?" or ";" followed by more text. Not ". ": "Kohli struggled in 2022. What changed?"
# is one question with its context in front
_HARD = re.compile(r"(?<=[?;])\s+")
# soft boundaries: "and/also/plus/as well as" or "," followed by a new question word
_LEAD = r"(?:(?:by|in|at|against|for|with|from|of|on) )?"  # "and by how much...", "and in which season..."
_SOFT = re.compile(rf"\s*,?\s+(?:and also|and then|and|also|plus|as well as)\s+(?={_LEAD}{_QWORD})|\s*,\s+(?={_LEAD}{_QWORD})",
                   re.I)

_PRONOUN = re.compile(r"\b(he|him|his|she|her|they|them|their)\b", re.I)
_SAME_SEASON = re.compile(r"\b(?:in |during |for )?(?:that|the same|same|this) (?:season|year|ipl|edition|tournament)\b|"
                          r"\bback then\b|\bthen\b(?=\s*\??$)", re.I)
_ASKS_FOR_SUBJECT = re.compile(r"^\s*(?:and |also )?(?:who|whom|whose|which)\b", re.I)
_NO_INHERIT_SEASON = re.compile(r"\b(career|ever|all[- ]time|overall|in total|so far|altogether|every season|"
                                r"each season|history)\b", re.I)
_MATCH_REF = re.compile(r"\b(?:that|the|this) (?:match|game)\b", re.I)
# an elliptical follow-up: "...and Rohit's?", "what about 2017?", "and for CSK?"
_ELLIPSIS_LEAD = re.compile(r"^\s*(?:and|&|but|also|then)?\s*(?:what|how)?\s*(?:about)?\s*", re.I)
_ELLIPSIS_FILL = re.compile(r"\b(?:in|for|during|the|season|ipl|then|too|as well|same|of|with|at)\b|['?.!,]|\bs\b", re.I)
_TAIL = re.compile(r"\s*,?\s+(?:and|&|but)\s+(?=\S[^,;?]{0,40}\??\s*$)", re.I)
_SEASON_TEXT = re.compile(r"\b(?:in |during |for )?(?:ipl\s*)?20\d{2}(?:\s*(?:-|–|to)\s*(?:20)?\d{2})?\b|"
                          r"\bfrom ipl 20\d{2} to 20\d{2}\b", re.I)
_JOIN = re.compile(r"^\s*(?:,|and|&|plus|as well as)\s*(?:(?:his|her|their|the|how many|what (?:was|were|is|are)"
                   r"(?: (?:his|her|their|the))?)\s+)?$", re.I)


class Decomposer:
    def __init__(self, parser: QueryParser):
        self.parser = parser

    # ------------------------------------------------------------------ public
    def split(self, question: str) -> list[str]:
        clauses = [c for part in _HARD.split(question.strip()) for c in _SOFT.split(part)]
        clauses = [c.strip(" ,;") for c in clauses if c and len(c.strip(" ,;?.")) > 2]
        clauses = [p for c in clauses for p in self._split_tail(c)]
        if not clauses:
            return [question]
        out: list[str] = []
        prev: QueryEntities | None = None
        for clause in clauses:
            if prev is not None and self._is_ellipsis(clause):
                text = self._swap(out[-1], prev, clause)  # "...and Rohit's?" -> the last question, about Rohit
            else:
                text = self._resolve(clause, prev) if prev is not None else clause
            for sub in self._split_metrics(text):
                out.append(sub)
            prev = self.parser.parse(out[-1])
            if len(out) >= MAX_PARTS:
                break
        out = out[:MAX_PARTS]
        # "Who took the most wickets and who scored the most runs in 2020": the season named last
        # applies to the earlier parts that didn't name one
        for i in range(len(out) - 2, -1, -1):
            e, nxt = self.parser.parse(out[i]), self.parser.parse(out[i + 1])
            when = self._when(nxt)
            if when and not e.start_season and not _NO_INHERIT_SEASON.search(out[i]):
                out[i] = f"{out[i].rstrip(' ?')} in {when}"
        return out if len(out) > 1 else [question]

    def fill_from_answer(self, part: str, previous_answer: str) -> str:
        """'Who finished last in IPL 2013 and how many games did they win?': 'they' is the answer to
        the first part. If a part still has a pronoun and no subject, take the subject named first in
        the previous answer."""
        e = self.parser.parse(part)
        if e.players or e.teams or not _PRONOUN.search(part):
            return part
        first = _CITE.sub("", _SENT.split(previous_answer.strip())[0])
        found = self.parser.parse(first)
        names = [display(p) for p in found.players] + list(found.teams)
        names = [n for n in names if n in first] or names
        if not names:
            return part
        subject = min(names, key=lambda n: first.find(n) if n in first else len(first))  # named first
        named = False

        def repl(m: re.Match) -> str:
            nonlocal named
            poss = m.group(1).lower() in ("his", "her", "their")
            if named:
                return "the" if poss else m.group(0)
            named = True
            return f"{subject}'s" if poss else subject

        return _PRONOUN.sub(repl, part)

    # ------------------------------------------------------------------ ellipsis
    def _is_ellipsis(self, clause: str) -> bool:
        """True when a clause is only a new player/team and/or season: "and Rohit's?", "what about 2017?"."""
        body = _ELLIPSIS_LEAD.sub("", clause, count=1)
        e = self.parser.parse(body)
        if not (e.players or e.teams or e.start_season) or e.operation not in ("stat", "team_record") or e.metric:
            return False
        rest = _SEASON_TEXT.sub(" ", body)
        for name in self._names(e):
            rest = re.sub(re.escape(name), " ", rest, flags=re.I)
        return not _ELLIPSIS_FILL.sub(" ", rest).strip()

    def _split_tail(self, clause: str) -> list[str]:
        """Split "Kohli's runs in 2016 and Rohit's?" at the last "and" when what follows is an ellipsis."""
        whole = self.parser.parse(clause)
        if whole.operation in ("change", "compare_players", "head_to_head") or re.search(r"\bbetween\b", clause, re.I):
            return [clause]
        parts = _TAIL.split(clause)
        if len(parts) < 2 or not self._is_ellipsis(parts[-1]):
            return [clause]
        head = " and ".join(parts[:-1]) if len(parts) > 2 else parts[0]
        h = self.parser.parse(head)
        if not (h.metric or h.start_season or h.operation != "stat"):
            return [clause]  # "Kohli and Rohit": no question to repeat
        return [head, parts[-1]]

    def _names(self, e: QueryEntities) -> list[str]:
        """Every way the question may have named its players / teams (longest first)."""
        names: set[str] = set()
        for p in e.players:
            full = display(p).split()
            names |= {p, display(p), full[-1], " ".join(full[1:])}  # "de Villiers" too
            names |= {a for a, v in list(self.parser.full.items()) + list(self.parser.nick.items()) if v == p}
            names |= {a for a, v in CASE_SENSITIVE_NICKNAMES.items() if v == p}
        for t in e.teams:
            names |= {t} | {a for a, v in TEAM_ALIASES.items() if v == t}
        return sorted((n for n in names if len(n) >= 2), key=len, reverse=True)

    def _swap(self, previous: str, prev: QueryEntities, clause: str) -> str:
        new = self.parser.parse(_ELLIPSIS_LEAD.sub("", clause, count=1))
        text = previous
        subject = self._subject(new)
        if subject:
            for name in self._names(prev):
                pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
                if re.search(pattern, text, re.I):
                    text = re.sub(pattern, subject, text, count=1, flags=re.I)
                    break
            else:
                text = f"{text.rstrip(' ?')} ({subject})"
        when = self._when(new)
        if when:
            text = _SEASON_TEXT.sub(f"in {when}", text, count=1) if _SEASON_TEXT.search(text) else \
                f"{text.rstrip(' ?')} in {when}"
        return text

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _subject(e: QueryEntities) -> str | None:
        if e.players:
            return " and ".join(display(p) for p in e.players)
        if e.teams:
            return " and ".join(e.teams)
        return None

    @staticmethod
    def _when(e: QueryEntities) -> str | None:
        if not e.start_season:
            return None
        end = e.end_season or e.start_season
        return f"IPL {e.start_season}" if end == e.start_season else f"IPL {e.start_season} to {end}"

    def _resolve(self, clause: str, prev: QueryEntities) -> str:
        """Fill in what a follow-up clause leaves out: who, which season, which match."""
        e = self.parser.parse(clause)
        text = clause
        subject = self._subject(prev)
        if subject and not (e.players or e.teams):
            if _PRONOUN.search(text):
                named = False

                def repl(m: re.Match) -> str:  # name the subject once; later pronouns just drop/keep
                    nonlocal named
                    poss = m.group(1).lower() in ("his", "her", "their")
                    if named:
                        return "the" if poss else m.group(0)
                    named = True
                    return f"{subject}'s" if poss else subject

                text = _PRONOUN.sub(repl, text)
            elif not (_ASKS_FOR_SUBJECT.search(text) or e.operation in ("rank", "champion")):
                text = f"{text.rstrip(' ?')} ({subject})"  # "...and the strike rate?" -> same player
            # "...and who won the Orange Cap in 2017?" asks *for* a player: don't carry one over
        when = self._when(prev)
        if when and not e.start_season:
            if _SAME_SEASON.search(text):
                text = _SAME_SEASON.sub(f"in {when}", text, count=1)
            elif not _NO_INHERIT_SEASON.search(text):
                text = f"{text.rstrip(' ?')} in {when}"
        if prev.stage == "final" and not e.stage and (_MATCH_REF.search(text) or re.search(r"\bplayer of the\b", text, re.I)):
            text = _MATCH_REF.sub("the final", text) if _MATCH_REF.search(text) else f"{text.rstrip(' ?')} in the final"
        return text

    @staticmethod
    def _split_metrics(text: str) -> list[str]:
        """'runs and wickets', 'runs, average and strike rate' -> one question per stat."""
        taken = [False] * len(text)
        spans: list[tuple[int, int, str]] = []
        for name, rx in METRICS:
            for m in rx.finditer(text):
                if not any(taken[m.start():m.end()]):
                    spans.append((m.start(), m.end(), name))
                    for i in range(m.start(), m.end()):
                        taken[i] = True
        spans.sort()
        groups: list[list[tuple[int, int, str]]] = []
        for sp in spans:
            if groups and _JOIN.match(text[groups[-1][-1][1]:sp[0]]):
                groups[-1].append(sp)
            else:
                groups.append([sp])
        for g in groups:
            if len({name for _, _, name in g}) >= 2:
                start, end = g[0][0], g[-1][1]
                return [text[:start] + text[s:e] + text[end:] for s, e, _ in g]
        return [text]


# ---------------------------------------------------------------------- merging the answers
_CITE = re.compile(r"\[(E\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c])")


def _norm(sentence: str) -> str:
    return re.sub(r"\s+", " ", _CITE.sub("", sentence)).strip(" .").lower()


def merge_responses(question: str, parts: list[str], responses: list[QueryResponse]) -> QueryResponse:
    """One answer from several: paragraphs in question order, sources renumbered (shared sources
    keep one number), fact-check results combined. A part that can't be answered says so on its own
    without hiding the parts that can."""
    evidence, by_ref, claims, paragraphs, trace = [], {}, [], [], [f"decompose: {len(parts)} parts: {parts}"]
    seen: set[str] = set()  # sentences already given by an earlier part aren't repeated
    for i, (part, r) in enumerate(zip(parts, responses), 1):
        mapping = {}
        for ev in r.evidence:
            key = (ev.source, ev.ref)
            if key not in by_ref:
                new = ev.model_copy(update={"evidence_id": f"E{len(evidence) + 1}"})
                evidence.append(new)
                by_ref[key] = new.evidence_id
            mapping[ev.evidence_id] = by_ref[key]
        renum = lambda t: _CITE.sub(lambda m: f"[{mapping.get(m.group(1), m.group(1))}]", t)  # noqa: E731
        if r.abstained:
            msg = r.answer.split(" The closest documents")[0]
            paragraphs.append(f"On \u201c{part.rstrip(' ?')}\u201d: {msg}")
        else:
            fresh = [x for x in _SENT.split(renum(r.answer).strip()) if _norm(x) and _norm(x) not in seen]
            if fresh:
                paragraphs.append(" ".join(fresh))
            claims += [c.model_copy(update={"citations": [mapping.get(x, x) for x in c.citations],
                                            "text": renum(c.text)}) for c in r.validation.claims
                       if _norm(c.text) not in seen]
            seen.update(_norm(x) for x in _SENT.split(r.answer))
        trace += [f"part {i}: {part}"] + [f"  {t}" for t in r.trace]
    answered = [r for r in responses if not r.abstained]
    n = sum(len(r.validation.claims) for r in answered)
    score = (sum(r.validation.grounding_score * len(r.validation.claims) for r in answered) / n) if n else 0.0
    validation = ValidationReport(claims=claims, grounding_score=round(score, 4),
                                  passed=bool(answered) and all(r.validation.passed for r in answered),
                                  unsupported_claims=sum(r.validation.unsupported_claims for r in answered))
    order = {"high": 0, "medium": 1, "low": 2}
    confidence = max((r.confidence for r in answered), key=order.__getitem__, default="low")
    if len(answered) < len(responses) and confidence == "high":
        confidence = "medium"  # part of the question went unanswered
    lead = answered[0] if answered else responses[0]
    return QueryResponse(question=question, intent=lead.intent, entities=lead.entities,
                         answer="\n\n".join(paragraphs), evidence=evidence, validation=validation,
                         confidence=confidence, abstained=not answered, trace=trace,
                         investigation=next((r.investigation for r in responses if r.investigation), None))
