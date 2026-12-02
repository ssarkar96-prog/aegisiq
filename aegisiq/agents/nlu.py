"""Question understanding for IPL: entity resolution, seasons, metrics, operation and intent.

Players are resolved from full names ("Virat Kohli"), nicknames ("Thala", "Hitman", "SKY"),
Cricsheet names ("V Kohli") and surnames ("Kohli", "Bumrah"). An ambiguous surname
("Sharma") resolves to the most-capped player and the assumption is recorded so the answer can
say so. Relative seasons ("last season", "since 2020") anchor on the latest season in the data.
"""

from __future__ import annotations

import difflib
import logging
import re

from aegisiq.data.catalog import (NICKNAMES_OF, CASE_SENSITIVE_NICKNAMES, CASE_SENSITIVE_TEAM_CODES, PLAYER_FULL_NAMES,
                                  PLAYER_NICKNAMES, TEAM_ALIASES, TEAMS, VENUE_ALIASES)
from aegisiq.data.names import display
from aegisiq.schemas import Intent, QueryEntities
from aegisiq.text import STOPWORDS

log = logging.getLogger(__name__)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&\-']*")

# ---------------------------------------------------------------------------- vocabularies
METRICS: list[tuple[str, re.Pattern]] = [  # first match wins
    ("player_of_match", re.compile(r"\b(player|man) of the match\b|\bpotm\b|\bmotm\b|\bpom\b", re.I)),
    ("best_bowling", re.compile(r"\bbest (bowling|figures)\b|\bbowling figures\b", re.I)),
    ("highest_score", re.compile(r"\b(highest|best|top|biggest) (individual )?(score|knock|innings)\b|\bhighest score\b", re.I)),
    ("team_total", re.compile(r"\b(highest|biggest|lowest|largest) (team )?totals?\b|\bteam totals?\b", re.I)),
    ("bowling_average", re.compile(r"\bbowling average\b", re.I)),
    ("strike_rate", re.compile(r"\bstrike[- ]?rate\b|\bsr\b", re.I)),
    ("economy", re.compile(r"\becon(omy|omical)?\b|\beconomy rate\b", re.I)),
    ("average", re.compile(r"\baverage\b|\bavg\b", re.I)),
    ("hundreds", re.compile(r"\b(hundreds|centuries|century|tons?|100s)\b", re.I)),
    ("fifties", re.compile(r"\b(fifties|half[- ]centuries|half[- ]century|50s)\b", re.I)),
    ("sixes", re.compile(r"\b(sixes|six|6s|maximums)\b", re.I)),
    ("fours", re.compile(r"\b(fours|4s|boundaries)\b", re.I)),
    ("dots", re.compile(r"\bdot(s| balls?)\b", re.I)),
    ("win_pct", re.compile(r"\bwin(ning)? (rate|percentage|%)|\bsuccess rate\b", re.I)),
    ("points", re.compile(r"\bpoints\b", re.I)),
    ("position", re.compile(r"\b(finish(ed)?|position|standing|place[d]?)\b", re.I)),
    ("wickets", re.compile(r"\b(wickets?|wkts?|scalps|took)\b", re.I)),
    ("runs", re.compile(r"\b(runs|scored|score|scoring|orange cap)\b", re.I)),
    ("losses", re.compile(r"\b(lost|losses|lose|defeats?)\b", re.I)),
    ("wins", re.compile(r"\b(won|wins|win|victories|beat|beaten)\b", re.I)),
    ("matches", re.compile(r"\b(matches|games|appearances|played)\b", re.I)),
]
# "which team did he play for", "who did Yuvraj play for", "what franchise was Gayle at"
PLAYED_FOR = re.compile(r"\b(which|what) (teams?|franchises?|sides?|ipl teams?)\b.{0,60}?\b(play|played|plays|playing|"
                        r"represent\w*|was|were|did)\b|\bplay(ed|s|ing)? for (which|what)\b|"
                        r"\bwho did\b.{2,40}?\bplay(ed)? for\b|\bwhich (teams?|franchises?)\b", re.I)
# two or more players set against each other: "Is Kohli better than Rohit?", "Kohli vs Rohit", "compare..."
COMPARE = re.compile(r"\b(better|greater|compare[sd]?|comparison|vs\.?|versus|or|who has more|who scored more|"
                     r"who took more|difference between|head[- ]to[- ]head|h2h)\b", re.I)
NICKNAME = re.compile(r"\b(nick ?names?|known as|also called|pet names?|what do (fans|people) call)\b", re.I)
WHO_IS = re.compile(r"^\s*who(?:'s| is| was)\s+(.+?)\s*\??\s*$", re.I)
LOWER_IS_BETTER = {"economy", "bowling_average"}
TEAM_ONLY = {"wins", "losses", "win_pct", "points", "position", "team_total"}

WHY = re.compile(r"\b(why|explain|what went (wrong|right|well|badly)|what happened to|reason|how come|what caused|"
                 r"what made|secret behind|what'?s behind|what changed|how did .{2,40} (turn it around|bounce back|improve))\b",
                 re.I)
# things the scorecards can't answer: refuse instead of answering something nearby
OUT_OF_SCOPE = re.compile(r"\b(captain\w*|coach\w*|owner\w*|salar\w*|auction\w*|sold for|price|paid|retain\w*|"
                          r"injur\w*|fitness|weather|forecast|tomorrow|today|tonight|will win|will be|going to win|"
                          r"predict\w*|odds|betting|tickets?|net worth|girlfriend|wife|married|world cup|test cricket|"
                          r"test match\w*|odi\b|t20i)\b", re.I)
FORM = re.compile(r"\b(struggl\w*|badly|poor(ly)?|worst|collaps\w*|declin\w*|slump\w*|flop\w*|fail\w*|disaster\w*|"
                  r"terrible|awful|well|good|great|brilliant|dominat\w*|so good|best season|form|turnaround|surge)\b", re.I)
RANK = re.compile(r"\b(most|highest|best|top|topped|leading|lowest|least|fewest|worst|biggest|maximum|minimum|rank\w*|"
                  r"orange cap|purple cap|bottom|last place|finished last)\b", re.I)
ASC = re.compile(r"\b(lowest|least|fewest|worst|minimum|bottom|last place|finished last)\b", re.I)
H2H = re.compile(r"\b(vs\.?|versus|against|head[- ]to[- ]head|h2h)\b", re.I)
CHAMPION = re.compile(r"\b(won (the )?(ipl|title|trophy|cup|final|season)|champions?|title|titles|trophy|trophies|"
                      r"runners?[- ]up|winners? of (the )?(ipl|season|final)|who won (ipl|the ipl)|won ipl)\b", re.I)
CHANGE = re.compile(r"\b(change\w*|compare\w*|compared|improv\w*|differ\w*|vs\.?|versus)\b", re.I)
GROUP_TEAM = re.compile(r"\b(which|what) (team|franchise|side)s?\b|\bteams?\b.*\b(most|highest|best|lowest)\b|"
                        r"\b(most|highest|best|lowest)\b.*\bteams?\b", re.I)
# words that look like surnames or names but are ordinary words in questions
COMMON = {"right", "wrong", "left", "light", "night", "fight", "might", "bright", "green", "white", "little",
          "brook", "wood", "allen", "jordan", "paul", "david", "lewis", "ellis", "sams", "cutting", "nickname", "nicknames", "batter", "batsman", "bowler", "better", "compare", "versus", "play", "played", "plays", "playing", "franchise", "franchises", "side", "teams", "represent", "represented", "head", "best", "short", "hope", "stone", "smith", "will", "rain", "rana", "king", "kings", "royal", "super",
          "giants", "capitals", "indians", "titans", "riders", "knight", "warriors", "chargers", "lions", "royals",
          "final", "season", "match", "team", "runs", "wickets", "player", "playoffs", "orange", "purple", "cap",
          "the", "most", "highest", "ever", "who", "what", "which", "how", "many", "much", "ipl", "did", "has",
          "have", "score", "runs", "six", "sixes", "four", "fours", "economy", "rate", "strike", "average", "career",
          "best", "top", "win", "won", "lost", "game", "games", "year", "years", "against", "between", "last",
          "first", "second", "third", "high", "low", "time", "all", "tell", "about", "show", "compare", "why",
          "virat", "rohit", "mahi", "thala", "hitman", "abd", "sky", "kl", "msd", "table", "points", "title", "cup",
          "decider", "career", "story", "record", "ground", "stadium", "toss", "over", "overs", "ball", "balls"}


def _seasons(text: str, latest: int) -> list[tuple[int, int]]:
    """Season ranges mentioned, in order. Anchors relative phrases on ``latest``."""
    t = text.lower()
    spans: list[tuple[int, int, tuple[int, int]]] = []

    def add(m: re.Match, rng: tuple[int, int]):
        if not any(m.start() < e and s < m.end() for s, e, _ in spans):
            spans.append((m.start(), m.end(), rng))

    for m in re.finditer(r"\b(?:between|from)\s+(20\d{2})\s+(?:and|to|till|until)\s+(20\d{2})\b(?!\s*(?:vs|versus))", t):
        if CHANGE.search(t) and m.group(0).startswith("from"):
            continue  # "from 2016 to 2017" in a comparison = two periods, handled below
        add(m, (int(m.group(1)), int(m.group(2))))
    for m in re.finditer(r"\b(20\d{2})\s*[-–]\s*(20\d{2}|\d{2})\b", t):
        end = m.group(2)
        add(m, (int(m.group(1)), int(end) if len(end) == 4 else 2000 + int(end)))
    for m in re.finditer(r"\bsince\s+(20\d{2})\b", t):
        add(m, (int(m.group(1)), latest))
    for m in re.finditer(r"\b(last|latest|this|current|most recent)\s+(season|year|ipl|edition)\b", t):
        add(m, (latest, latest))
    for m in re.finditer(r"\b(previous|the season before)\s+(season|year)\b", t):
        add(m, (latest - 1, latest - 1))
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    for m in re.finditer(r"\b(?:last|past|previous|recent)\s+(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)\s+"
                         r"(?:ipl\s+)?(?:seasons|years|editions)\b", t):
        n = words.get(m.group(1)) or int(m.group(1))
        add(m, (max(latest - n + 1, 2008), latest))
    for m in re.finditer(r"\b(?:ipl\s*)?(20\d{2})\b", t):
        y = int(m.group(1))
        add(m, (y, y))
    for m in re.finditer(r"\bipl\s*'?(\d{2})\b", t):
        add(m, (2000 + int(m.group(1)), 2000 + int(m.group(1))))
    return [r for _, _, r in sorted(spans)]


class QueryParser:
    def __init__(self, players: dict[str, int] | None = None, venues: list[str] | None = None,
                 vocabulary: set[str] | None = None, latest_season: int = 2026):
        self.activity = players or {}
        self.venues = venues or []
        self.vocab = {w.lower() for w in (vocabulary or set())}
        self.latest = latest_season
        self._index()

    # ------------------------------------------------------------------ indexes
    def _index(self) -> None:
        known = set(self.activity)
        self.full = {k.lower(): v for k, v in PLAYER_FULL_NAMES.items() if not known or v in known}
        self.nick = {k: v for k, v in PLAYER_NICKNAMES.items() if not known or v in known}
        self.cs_names = {p.lower(): p for p in known}
        self.surnames: dict[str, list[str]] = {}
        for p in known:
            parts = p.split()
            for token in {parts[-1].lower()} | ({" ".join(parts[-2:]).lower()} if len(parts) > 2 else set()):
                self.surnames.setdefault(token, []).append(p)
        for full, cs in self.full.items():  # first names / surnames of curated full names too
            last = full.split()[-1]
            if cs not in self.surnames.get(last, []):
                self.surnames.setdefault(last, []).append(cs)
        for k in self.surnames:
            self.surnames[k].sort(key=lambda p: -self.activity.get(p, 0))
        famous = sorted(self.activity, key=lambda p: -self.activity[p])[:250]
        self.famous_surnames = sorted({p.split()[-1].lower() for p in famous if len(p.split()[-1]) >= 4}
                                      | {f.split()[-1] for f in self.full})
        self.correction_targets = sorted({w for k in list(self.full) + list(TEAM_ALIASES) for w in k.split()
                                          if len(w) >= 5} | {"wickets", "sixes", "centuries", "economy", "average",
                                                              "strike", "season", "matches", "highest"})

    # ------------------------------------------------------------------ typos
    def correct(self, q: str) -> tuple[str, dict[str, str]]:
        fixes: dict[str, str] = {}

        def fix(m: re.Match) -> str:
            full = m.group(0)
            # keep a possessive ("kholi's" -> "kohli's"): correct the base word only
            pm = re.fullmatch(r"(.+?)('s|')", full, flags=re.I)
            w, suffix = (pm.group(1), pm.group(2)) if pm else (full, "")
            lw = w.lower()
            if (len(lw) < 5 or "'" in lw or lw in STOPWORDS or lw in self.vocab or lw in self.correction_targets
                    or lw in self.surnames or lw in COMMON
                    or (lw.endswith("s") and (lw[:-1] in self.correction_targets or lw[:-1] in self.vocab
                                              or lw[:-1] in COMMON))):  # plurals of known words: "seasons"
                return full
            hit = difflib.get_close_matches(lw, self.correction_targets, n=1, cutoff=0.84)
            if not hit:  # swapped letters ("kholi" -> "kohli") among well-known surnames
                hit = [t for t in self.famous_surnames if len(t) == len(lw) and sorted(t) == sorted(lw)
                       and sum(a != b for a, b in zip(t, lw)) <= 2][:1]
            if not hit:
                return full
            fixes[w] = hit[0]
            return (hit[0].title() if w[0].isupper() else hit[0]) + suffix

        return _WORD.sub(fix, q), fixes

    # ------------------------------------------------------------------ entities
    def _claim(self, taken: list[bool], m: re.Match) -> bool:
        if any(taken[m.start():m.end()]):
            return False
        for i in range(m.start(), m.end()):
            taken[i] = True
        return True

    def entities(self, q: str) -> tuple[dict[str, list[str]], list[str], set[str]]:
        found = {"players": [], "teams": [], "venues": []}
        assumptions: list[str] = []
        lowered = q.lower()
        taken = [False] * len(q)
        covered: set[str] = set()

        def add(kind: str, value: str, words: str):
            if value not in found[kind]:
                found[kind].append(value)
            for w in _WORD.findall(words):
                covered.update({w.lower(), w.lower().removesuffix("'s").rstrip("'")})

        # venues ("at Wankhede", "in Chepauk")
        for alias, canon in sorted(VENUE_ALIASES.items(), key=lambda kv: -len(kv[0])):
            for m in re.finditer(rf"(?<![\w]){re.escape(alias)}(?![\w])", lowered):
                if self._claim(taken, m):
                    add("venues", canon, alias)
        for v in self.venues:
            base = v.split(",")[0].split("(")[0].strip().lower()
            for m in re.finditer(rf"(?<![\w]){re.escape(base)}(?![\w])", lowered):
                if self._claim(taken, m):
                    add("venues", v, base)
        # players: case-sensitive nicknames, full names, nicknames, Cricsheet names
        for alias, cs in CASE_SENSITIVE_NICKNAMES.items():
            for m in re.finditer(rf"(?<![\w]){re.escape(alias)}(?![\w])", q):
                if cs in self.activity and self._claim(taken, m):
                    add("players", cs, alias)
        for table in (self.full, self.cs_names, self.nick):
            for alias, cs in sorted(table.items(), key=lambda kv: -len(kv[0])):
                for m in re.finditer(rf"(?<![\w]){re.escape(alias)}(?![\w])", lowered):
                    if self._claim(taken, m):
                        add("players", cs, alias)
        # teams
        for alias, canon in sorted({**TEAM_ALIASES, **{t.lower(): t for t in TEAMS}}.items(), key=lambda kv: -len(kv[0])):
            for m in re.finditer(rf"(?<![\w]){re.escape(alias)}(?![\w])", lowered):
                if self._claim(taken, m):
                    add("teams", canon, alias)
        # surnames (capitalised anywhere; lower-case only when unambiguous and not a common word)
        for m in _WORD.finditer(q):
            w, lw = m.group(0), re.sub(r"'s?$", "", m.group(0).lower())  # "Kohli's" -> "kohli", "Villiers" stays
            if any(taken[m.start():m.end()]) or lw in STOPWORDS or lw in COMMON or len(lw) < 3:
                continue
            cands = self.surnames.get(lw)
            if not cands:
                continue
            dominant = len(cands) == 1 or self.activity.get(cands[0], 0) >= 4 * self.activity.get(cands[1], 0)
            if not w[0].isupper() and (not dominant or len(lw) < 5):
                continue
            if self._claim(taken, m):
                add("players", cands[0], w)
                rival = self.activity.get(cands[1], 0) if len(cands) > 1 else 0
                if len(cands) > 1 and rival * 4 >= self.activity.get(cands[0], 0):
                    others = ", ".join(display(c) for c in cands[1:3])
                    assumptions.append(f"'{w}' taken to mean {display(cands[0])} (also possible: {others})")
        return found, assumptions, covered

    def _position(self, q: str, cs: str) -> int:
        """Where a player is first mentioned in the question (by any of their names)."""
        low = q.lower()
        names = {cs.lower(), display(cs).lower(), display(cs).split()[-1].lower()}
        names |= {a for a, v in list(self.full.items()) + list(self.nick.items()) if v == cs}
        names |= {a.lower() for a, v in CASE_SENSITIVE_NICKNAMES.items() if v == cs}
        hits = [i for n in names if (i := low.find(n)) >= 0]
        return min(hits, default=len(q))

    # ------------------------------------------------------------------ metric / operation
    @staticmethod
    def metric(q: str, has_team: bool, has_player: bool) -> str | None:
        for name, rx in METRICS:
            if rx.search(q):
                if name == "average" and re.search(r"\bbowl", q, re.I):
                    return "bowling_average"
                if name in ("wins", "losses") and has_player and not has_team:
                    continue  # "matches Kohli won" is rarely asked; avoid hijacking player questions
                return name
        return None

    def operation(self, q: str, e: dict, metric: str | None, periods: list) -> tuple[str, str | None, str, int]:
        t = q.lower()
        limit = 5
        if m := re.search(r"\btop\s+(\d{1,2})\b", t):
            limit = int(m.group(1))
        order = "asc" if ASC.search(q) else "desc"
        if metric in LOWER_IS_BETTER and re.search(r"\b(best|most economical|lowest)\b", t):
            order = "asc"
        players, teams = e["players"], e["teams"]
        if players and NICKNAME.search(q):
            return "nickname", None, order, limit
        if len(players) == 1 and (m := WHO_IS.match(q)) and m.group(1).lower() in _NICK_ALIASES:
            return "nickname", None, order, limit  # "Who is Thala?"
        if len(players) >= 2 and not teams and len(periods) < 2:
            # two players named: a comparison, or a batter-v-bowler match-up ("Kohli against Bumrah").
            # Never answer about only the first one.
            return "compare_players", None, order, limit
        if CHAMPION.search(q) and not players and metric in (None, "wins", "runs", "matches"):
            return "champion", None, order, limit
        if len(teams) >= 2 and not players and (H2H.search(q) or metric in (None, "wins", "matches")):
            return "head_to_head", None, order, limit
        if metric and (RANK.search(q) or re.search(r"\bwho (scored|took|hit|has|had)\b", t)) and not (players and len(periods) < 2):
            rank_by = "team" if (GROUP_TEAM.search(q) or metric in TEAM_ONLY) else "player"
            if not (players and not re.search(r"\bwho\b|\bwhich\b", t)):
                return "rank", rank_by, order, limit
        if len(periods) >= 2 and (players or teams):
            return "change", None, order, limit
        if teams and not players and (metric in TEAM_ONLY | {"matches"} or metric is None):
            return "team_record", None, order, limit
        return "stat", None, order, limit

    # ------------------------------------------------------------------ main
    def parse(self, question: str) -> QueryEntities:
        q, fixes = self.correct(question)
        e, assumptions, covered = self.entities(q)
        e["players"].sort(key=lambda p: self._position(q, p))  # "Kohli vs Rohit": keep the order asked
        periods = _seasons(q, self.latest)
        metric = self.metric(q, bool(e["teams"]), bool(e["players"]))
        if re.search(r"\borange cap\b", q, re.I):
            metric = "runs"
        if re.search(r"\bpurple cap\b", q, re.I):
            metric = "wickets"
        with_team = bool(e["players"] and PLAYED_FOR.search(q))
        if with_team and metric in (None, "matches"):
            metric = "played_for"
        op, rank_by, order, limit = self.operation(q, e, metric, periods)
        if op == "rank" and re.search(r"\b(orange|purple) cap\b|\bwho (scored|took|won)\b(?!.*\btop\b)", q, re.I):
            limit = 5
        phase = None
        if re.search(r"\bpower ?play\b|\bfirst six overs\b", q, re.I):
            phase = "powerplay"
        elif re.search(r"\bdeath( overs)?\b|\blast (four|five|4|5) overs\b", q, re.I):
            phase = "death"
        elif re.search(r"\bmiddle overs\b", q, re.I):
            phase = "middle"
        stage = "final" if re.search(r"\bfinals?\b|\b(title )?decider\b|\bsummit clash\b", q, re.I) else ("playoff" if re.search(r"\bplay-?offs?\b", q, re.I) else None)
        unknown, doc_terms = self._named_terms(q, covered)
        if m := OUT_OF_SCOPE.search(q):
            unknown.append(m.group(0))
        future = [p for p in periods if p[0] > self.latest]
        if future:
            unknown.append(f"IPL {future[0][0]} (the data ends with IPL {self.latest})")
        start, end = periods[0] if periods else (None, None)
        if op == "change" and len(periods) >= 2:
            start, end = periods[-1]
        return QueryEntities(players=e["players"], teams=e["teams"], venues=e["venues"], start_season=start,
                             end_season=end, periods=[list(p) for p in periods], metric=metric, operation=op,
                             rank_by=rank_by, order=order, limit=limit, phase=phase, stage=stage,
                             unknown_terms=unknown, doc_terms=doc_terms, corrections=fixes, assumptions=assumptions, with_team=with_team)

    def _named_terms(self, q: str, covered: set[str]) -> tuple[list[str], list[str]]:
        unknown, doc_terms = [], []
        generic = {"ipl", "orange", "purple", "cap", "final", "finals", "qualifier", "eliminator", "playoffs", "playoff",
                   "super", "over", "dls", "i", "t20", "potm", "motm", "pom", "india", "indian", "premier", "league"}
        for i, m in enumerate(_WORD.finditer(q)):
            w = m.group(0).rstrip("'").removesuffix("'s")
            lw = w.lower()
            if i == 0 or m.start() == 0 or lw in STOPWORDS or lw in covered or lw in generic or lw in COMMON:
                continue
            if not (w[0].isupper() or any(c.isupper() for c in w[1:])):
                continue
            (doc_terms if lw in self.vocab else unknown).append(w)
        return unknown, doc_terms

    def classify(self, question: str, e: QueryEntities) -> Intent:
        scope = bool(e.players or e.teams)
        if e.operation in ("compare_players", "nickname"):
            return Intent.DATA
        if e.metric == "played_for" and e.players:
            return Intent.DATA  # "which teams has X played for (in his career)": answered from appearances
        if re.search(r"\b20\d{2}-\d{2}-\d{2}\b|\bwhat happened (in|at|during)\b|\btell me about\b|\bcareer\b",
                     question, re.I) and not WHY.search(question):
            return Intent.DOCUMENT  # a specific match, or "tell me about": answer from the written reports
        if scope and (WHY.search(question) or (FORM.search(question) and re.search(
                r"^\s*(how|did|was|were|is|has)\b|\bwhat happened\b", question, re.I) and not e.metric)):
            return Intent.HYBRID
        if e.operation in ("rank", "head_to_head", "champion", "change", "team_record") and not e.doc_terms:
            return Intent.DATA
        if e.metric and scope and not e.doc_terms:
            return Intent.DATA
        if scope and not e.doc_terms and (e.start_season or e.players) and re.search(
                r"\bhow (did|was|has|is)\b|\b(stats|statistics|numbers|record|performance)\b", question, re.I):
            return Intent.DATA  # season / career summary
        return Intent.DOCUMENT


_NICK_ALIASES = {n.lower() for ns in NICKNAMES_OF.values() for n in ns}


# ---------------------------------------------------------------------- backwards-compatible helpers
_default = QueryParser()


def extract_entities(question: str) -> QueryEntities:
    return _default.parse(question)


def classify_intent(question: str, entities: QueryEntities) -> Intent:
    return _default.classify(question, entities)
