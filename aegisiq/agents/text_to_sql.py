"""Optional LLM text-to-SQL for quantitative questions the rule-based analytics can't express.

Generated SQL runs through ``Database.safe_select`` (read-only authorizer, single statement), so a
bad or malicious generation can't modify data. Requires ``AEGIS_LLM_MODEL``.
"""

from __future__ import annotations

import re

from aegisiq.data.database import Database

SCHEMA_HINT = (
    "SQLite tables (IPL, super overs excluded):\n"
    "  matches(match_id, season, date, venue, city, team1, team2, toss_winner, toss_decision, winner, result,\n"
    "          win_by_runs, win_by_wickets, method, super_over, player_of_match, stage, match_number)\n"
    "  batting(match_id, season, innings, team, opponent, venue, batter, position, runs, balls, fours, sixes, out)\n"
    "  bowling(match_id, season, innings, team, opponent, venue, bowler, balls, runs, wickets, dots)\n"
    "  team_innings(match_id, season, innings, team, opponent, venue, runs, wickets, balls, pp_runs, pp_wickets,\n"
    "               mid_runs, mid_wickets, death_runs, death_wickets, death_balls, won)\n"
    "  standings(season, team, played, won, lost, no_result, points, nrr, position)\n"
    "  champions(season, champion, runner_up, final_match_id); appearances(match_id, season, team, player)\n"
    "  deliveries(match_id, season, innings, over, phase, batting_team, bowling_team, batter, bowler, runs_bat,\n"
    "             extras, wides, noballs, runs_total, wicket_kind, player_out)\n"
    "Players use Cricsheet names with initials, e.g. 'V Kohli', 'RG Sharma', 'MS Dhoni'.\n"
)


class TextToSQL:
    def __init__(self, model_id: str, db: Database, reference_month: str):
        from langchain.chat_models import init_chat_model

        self.llm = init_chat_model(model_id, temperature=0)
        self.db = db
        self.ref = reference_month

    def generate(self, question: str) -> str:
        prompt = (f"{SCHEMA_HINT}The latest season is {self.ref}. Write ONE SQLite SELECT statement that answers "
                  f"the question. Return only SQL, no explanation.\nQuestion: {question}\nSQL:")
        sql = str(getattr(self.llm.invoke(prompt), "content", "")).strip()
        sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.M).strip().rstrip(";")
        if not sql.lower().startswith(("select", "with")):
            raise ValueError("LLM did not return a SELECT statement")
        return sql

    def answer(self, question: str) -> tuple[str, list[dict]]:
        sql = self.generate(question)
        return sql, self.db.safe_select(sql, max_rows=50)
