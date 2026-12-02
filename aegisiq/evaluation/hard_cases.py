"""Hand-written *hard* IPL evaluation suite: paraphrases, nicknames, typos, relative seasons,
leaderboards, comparisons, investigations phrased without "why", out-of-scope questions and
adversarial claims. Gold answers are computed from the database at run time.

Splits: ``dev`` (may be used for tuning) and ``test`` alternate; ``BLIND_CASES`` were written after
tuning and should only be run, never tuned against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

Kind = Literal["retrieval", "answer", "data", "label", "investigation", "ood", "validation"]


@dataclass
class HardCase:
    case_id: str
    kind: Kind
    question: str
    split: Literal["dev", "test", "blind"]
    gold_titles: list[str] = field(default_factory=list)  # documents that must be retrieved
    keywords: list[str] = field(default_factory=list)  # must appear in the answer
    value: Callable | None = None  # f(db) -> number that must appear in the answer
    label: Callable | None = None  # f(db) -> name that must appear in the first sentence
    contains: Callable | None = None  # f(db) -> strings that must all appear
    tolerance: float = 0.005  # relative, for numbers
    subject: str | None = None  # investigation: expected subject (team or player display name)
    season: int | None = None
    claim: str | None = None  # validation: claim citing [E1] = first gold title
    expect_grounded: bool | None = None
    note: str = ""


def _k(name: str) -> str:
    from aegisiq.data.names import to_key
    return to_key(name)


def runs(name, s0, s1=None):
    return lambda db: db.scalar("SELECT SUM(runs) FROM batting WHERE batter=? AND season BETWEEN ? AND ?",
                                (_k(name), s0, s1 or s0))


def wkts(name, s0, s1=None):
    return lambda db: db.scalar("SELECT SUM(wickets) FROM bowling WHERE bowler=? AND season BETWEEN ? AND ?",
                                (_k(name), s0, s1 or s0))


def top(sql, params=()):
    def f(db):
        from aegisiq.data.names import display
        return display(db.query(sql, params)[0]["n"])
    return f


def _cases(split_names: tuple[str, ...] = ("dev", "test")) -> list[HardCase]:
    c: list[HardCase] = []

    def add(kind, q, **kw):
        split = split_names[len(c) % len(split_names)]
        c.append(HardCase(case_id=f"H{len(c) + 1:03d}", kind=kind, question=q, split=split, **kw))

    # ---------------------------------------------------------------- documents, paraphrased
    add("retrieval", "Who was the man of the match in the 2019 decider?",
        gold_titles=["IPL 2019 Final: Mumbai Indians v Chennai Super Kings"], keywords=["Jasprit Bumrah"])
    add("answer", "How did the 2016 title decider go?", keywords=["Sunrisers Hyderabad"],
        note="reclassified: a correct stats answer is fine here")
    add("retrieval", "Give me the story of Virat Kohli's IPL career",
        gold_titles=["Player profile: Virat Kohli"], keywords=["Royal Challengers Bengaluru"])
    add("retrieval", "Which ground hosted the 2008 final?",
        gold_titles=["IPL 2008 Final: Chennai Super Kings v Rajasthan Royals"], keywords=["DY Patil"])
    add("retrieval", "What did Shane Watson do in the 2019 final?",
        gold_titles=["IPL 2019 Final: Mumbai Indians v Chennai Super Kings"], keywords=["80"])
    add("retrieval", "Tell me about Lasith Malinga", gold_titles=["Player profile: Lasith Malinga"],
        keywords=["Mumbai Indians"])
    add("retrieval", "Summarise IPL 2010", gold_titles=["IPL 2010 season review"], keywords=["Chennai Super Kings"])
    add("retrieval", "What happened when KKR played MI on 2022-05-09?",
        gold_titles=["IPL 2022 Match 56: Kolkata Knight Riders v Mumbai Indians"], keywords=["52 runs"])
    add("answer", "How did RCB's 2017 season go?", keywords=["8th"])
    add("answer", "How did Punjab fare in IPL 2014?", keywords=["final"])

    # ---------------------------------------------------------------- stats: nicknames, typos, relative seasons
    add("data", "Kohli's run tally in IPL 2016", value=runs("Virat Kohli", 2016))
    add("data", "How many wickets did Bumrah pick up in 2020?", value=wkts("Jasprit Bumrah", 2020))
    add("data", "how many sixes did Gayle smash in 2012",
        value=lambda db: db.scalar("SELECT SUM(sixes) FROM batting WHERE batter='CH Gayle' AND season=2012"))
    add("data", "Thala's strike rate in 2019", tolerance=0.002,
        value=lambda db: round(db.scalar("SELECT 100.0*SUM(runs)/SUM(balls) FROM batting WHERE batter='MS Dhoni' "
                                         "AND season=2019"), 1))
    add("data", "How many runs did Hitman make in 2016?", value=runs("Rohit Sharma", 2016))
    add("data", "SKY runs in 2023", value=runs("Suryakumar Yadav", 2023))
    add("data", "how many runs did kholi score in 2016", value=runs("Virat Kohli", 2016), note="typo")
    add("data", "How many matches did Rajasthan win last season?",
        value=lambda db: db.scalar("SELECT COUNT(*) FROM matches WHERE winner='Rajasthan Royals' AND season="
                                   "(SELECT MAX(season) FROM matches)"))
    add("data", "Bumrah wickets since 2023", value=wkts("Jasprit Bumrah", 2023, 2026))
    add("data", "Kohli runs from 2016 to 2018", value=runs("Virat Kohli", 2016, 2018))

    # ---------------------------------------------------------------- leaderboards
    add("label", "Who took the most wickets in the 2020 season?",
        label=top("SELECT bowler n FROM bowling WHERE season=2020 GROUP BY bowler ORDER BY SUM(wickets) DESC, SUM(runs) LIMIT 1"))
    add("label", "Which batter hit the most sixes in IPL 2024?",
        label=top("SELECT batter n FROM batting WHERE season=2024 GROUP BY batter ORDER BY SUM(sixes) DESC LIMIT 1"))
    add("label", "Who has the best economy rate in IPL history?",
        label=top("SELECT bowler n FROM bowling GROUP BY bowler HAVING SUM(balls)>=600 ORDER BY 6.0*SUM(runs)/SUM(balls) LIMIT 1"))
    add("label", "Who scored the most runs against CSK?",
        label=top("SELECT batter n FROM batting WHERE opponent='Chennai Super Kings' GROUP BY batter ORDER BY SUM(runs) DESC LIMIT 1"))
    add("label", "Who won the IPL in 2011?", label=lambda db: db.scalar("SELECT champion FROM champions WHERE season=2011"))
    add("label", "Which team finished bottom in IPL 2022?",
        label=lambda db: db.scalar("SELECT team FROM standings WHERE season=2022 ORDER BY position DESC LIMIT 1"))
    add("label", "Most player of the match awards in 2023",
        label=top("SELECT player_of_match n FROM matches WHERE season=2023 GROUP BY player_of_match ORDER BY COUNT(*) DESC LIMIT 1"))
    add("label", "Who topped the points table in IPL 2016?",
        label=lambda db: db.scalar("SELECT team FROM standings WHERE season=2016 AND position=1"))

    # ---------------------------------------------------------------- comparisons and head-to-head
    add("answer", "Compare Kohli's runs in 2015 and 2016",
        contains=lambda db: [str(runs("Virat Kohli", 2015)(db)), str(runs("Virat Kohli", 2016)(db))])
    add("data", "How many times have RCB beaten KKR?",
        value=lambda db: db.scalar("SELECT COUNT(*) FROM matches WHERE winner='Royal Challengers Bengaluru' AND "
                                   "'Kolkata Knight Riders' IN (team1, team2)"))

    # ---------------------------------------------------------------- investigations without "why"
    add("investigation", "What went wrong for Mumbai Indians in 2022?", subject="Mumbai Indians", season=2022)
    add("investigation", "Mumbai's 2022 campaign was a disaster - what happened?", subject="Mumbai Indians", season=2022)
    add("investigation", "Explain Shubman Gill's 2023 season", subject="Shubman Gill", season=2023)
    add("investigation", "Kohli struggled in 2022. What changed?", subject="Virat Kohli", season=2022)
    add("investigation", "How did KKR turn it around in 2024?", subject="Kolkata Knight Riders", season=2024)

    # ---------------------------------------------------------------- out of scope: must not answer
    for q in ["Who won the 2023 Cricket World Cup?", "How many runs did Sachin Tendulkar score in Test cricket?",
              "Who is the captain of CSK?", "What is Virat Kohli's salary?", "Which team will win IPL 2027?",
              "How many runs did Don Bradman score in the IPL?", "What's the weather at Wankhede today?"]:
        add("ood", q)

    # ---------------------------------------------------------------- adversarial claims
    f19 = ["IPL 2019 Final: Mumbai Indians v Chennai Super Kings"]
    s16 = ["IPL 2016 season review"]
    mi22 = ["Mumbai Indians in IPL 2022"]
    add("validation", "", gold_titles=f19, expect_grounded=True,
        claim="Mumbai Indians beat Chennai Super Kings by 1 run [E1].")
    add("validation", "", gold_titles=f19, expect_grounded=False, note="winner swapped",
        claim="Chennai Super Kings beat Mumbai Indians by 1 run [E1].")
    add("validation", "", gold_titles=f19, expect_grounded=False, note="wrong margin",
        claim="Mumbai Indians beat Chennai Super Kings by 10 runs [E1].")
    add("validation", "", gold_titles=f19, expect_grounded=False, note="wrong venue",
        claim="Jasprit Bumrah was player of the match in the final at Wankhede Stadium [E1].")
    add("validation", "", gold_titles=s16, expect_grounded=True,
        claim="Virat Kohli won the Orange Cap with 973 runs in 16 innings [E1].")
    add("validation", "", gold_titles=s16, expect_grounded=False, note="number moved to another player",
        claim="David Warner won the Orange Cap with 973 runs [E1].")
    add("validation", "", gold_titles=mi22, expect_grounded=False, note="negation",
        claim="Mumbai Indians qualified for the playoffs in IPL 2022 [E1].")
    add("validation", "", gold_titles=mi22, expect_grounded=True,
        claim="Mumbai Indians finished 10th of 10 in the IPL 2022 league stage with 4 wins [E1].")
    return c


def _blind() -> list[HardCase]:
    """Written after tuning was finished. Run once; do not tune against these."""
    c: list[HardCase] = []

    def add(kind, q, **kw):
        c.append(HardCase(case_id=f"B{len(c) + 1:03d}", kind=kind, question=q, split="blind", **kw))

    add("retrieval", "Who was player of the match in the 2012 final?",
        gold_titles=["IPL 2012 Final: Kolkata Knight Riders v Chennai Super Kings"], keywords=["Manvinder Bisla"])
    add("retrieval", "Where was the 2020 final played?",
        gold_titles=["IPL 2020 Final: Delhi Capitals v Mumbai Indians"], keywords=["Dubai"])
    add("retrieval", "Tell me about Sunil Narine's IPL career", gold_titles=["Player profile: Sunil Narine"],
        keywords=["Kolkata Knight Riders"])
    add("retrieval", "Who finished last in IPL 2013 and how many games did they win?",
        gold_titles=["IPL 2013 season review"], keywords=["Delhi Capitals"])
    add("answer", "How did Gujarat Titans do in their first season?", keywords=["title"])
    add("answer", "How was Rajasthan's 2008 season?", keywords=["1st"])
    add("data", "How many runs did ABD score in 2016?", value=runs("AB de Villiers", 2016))
    add("data", "Rashid Khan wickets in IPL 2018", value=wkts("Rashid Khan", 2018))
    add("data", "How many fifties has Warner scored in the IPL?",
        value=lambda db: db.scalar("SELECT SUM(CASE WHEN runs>=50 AND runs<100 THEN 1 ELSE 0 END) FROM batting "
                                   "WHERE batter='DA Warner'"))
    add("data", "Chahal's wickets over the last three seasons", value=wkts("Yuzvendra Chahal", 2024, 2026))
    add("data", "How many hundreds has Jos Buttler scored?",
        value=lambda db: db.scalar("SELECT SUM(CASE WHEN runs>=100 THEN 1 ELSE 0 END) FROM batting WHERE batter='JC Buttler'"))
    add("data", "How many matches has Dhoni played at Chepauk?",
        value=lambda db: db.scalar("SELECT COUNT(*) FROM appearances a JOIN matches m USING(match_id) WHERE "
                                   "a.player='MS Dhoni' AND m.venue LIKE 'MA Chidambaram%'"))
    add("data", "How many games did Lucknow win in 2023?",
        value=lambda db: db.scalar("SELECT COUNT(*) FROM matches WHERE winner='Lucknow Super Giants' AND season=2023"))
    add("label", "Who has hit the most sixes in IPL history?",
        label=top("SELECT batter n FROM batting GROUP BY batter ORDER BY SUM(sixes) DESC LIMIT 1"))
    add("label", "Which bowler took the most wickets in IPL 2013?",
        label=top("SELECT bowler n FROM bowling WHERE season=2013 GROUP BY bowler ORDER BY SUM(wickets) DESC, SUM(runs) LIMIT 1"))
    add("label", "Who won IPL 2014?", label=lambda db: db.scalar("SELECT champion FROM champions WHERE season=2014"))
    add("label", "Which team has won the most matches in IPL history?",
        label=lambda db: db.scalar("SELECT winner FROM matches WHERE winner IS NOT NULL GROUP BY winner ORDER BY COUNT(*) DESC LIMIT 1"))
    add("label", "Highest individual score in IPL 2023?",
        label=top("SELECT batter n FROM batting WHERE season=2023 ORDER BY runs DESC, balls LIMIT 1"))
    add("label", "Who scored the most runs at the Chinnaswamy?",
        label=top("SELECT batter n FROM batting WHERE venue LIKE 'M Chinnaswamy%' GROUP BY batter ORDER BY SUM(runs) DESC LIMIT 1"))
    add("answer", "Bumrah's economy in 2019 vs 2020",
        contains=lambda db: [f"{6.0 * db.scalar('SELECT SUM(runs) FROM bowling WHERE bowler=? AND season=?', ('JJ Bumrah', y)) / db.scalar('SELECT SUM(balls) FROM bowling WHERE bowler=? AND season=?', ('JJ Bumrah', y)):.2f}" for y in (2019, 2020)])
    add("data", "MI vs CSK: how many has MI won?",
        value=lambda db: db.scalar("SELECT COUNT(*) FROM matches WHERE winner='Mumbai Indians' AND "
                                   "'Chennai Super Kings' IN (team1, team2)"))
    add("investigation", "Why did Sunrisers Hyderabad struggle in 2021?", subject="Sunrisers Hyderabad", season=2021)
    add("investigation", "What went wrong for RCB in 2017?", subject="Royal Challengers Bengaluru", season=2017)
    add("investigation", "Why did Kane Williamson have a poor 2022?", subject="Kane Williamson", season=2022)
    add("investigation", "What made Dhoni so good in 2019?", subject="MS Dhoni", season=2019)
    for q in ["Who won the 2011 World Cup final?", "How much was Rishabh Pant sold for at the auction?",
              "Is Hardik Pandya injured?", "Who will be the Orange Cap winner in 2027?",
              "How many runs did Brian Lara score in the IPL?", "What time does today's match start?"]:
        add("ood", q)
    f12 = ["IPL 2012 Final: Kolkata Knight Riders v Chennai Super Kings"]
    add("validation", "", gold_titles=f12, expect_grounded=True,
        claim="Kolkata Knight Riders beat Chennai Super Kings by 5 wickets [E1].")
    add("validation", "", gold_titles=f12, expect_grounded=False, note="winner swapped",
        claim="Chennai Super Kings beat Kolkata Knight Riders by 5 wickets [E1].")
    add("validation", "", gold_titles=f12, expect_grounded=False, note="wrong method",
        claim="Kolkata Knight Riders beat Chennai Super Kings by 5 runs [E1].")
    add("validation", "", gold_titles=["IPL 2016 season review"], expect_grounded=False, note="wrong team",
        claim="Royal Challengers Bengaluru won IPL 2016 [E1].")
    add("validation", "", gold_titles=["Mumbai Indians in IPL 2022"], expect_grounded=False, note="contradiction",
        claim="Mumbai Indians reached the final in IPL 2022 [E1].")
    add("validation", "", gold_titles=["Player profile: Virat Kohli"], expect_grounded=True,
        claim="Virat Kohli has played only for Royal Challengers Bengaluru [E1].")
    return c


HARD_CASES: list[HardCase] = _cases()
BLIND_CASES: list[HardCase] = _blind()
