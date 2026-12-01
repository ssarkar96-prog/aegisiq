"""Optional LLM text-to-SQL for quantitative questions the rule-based analytics can't express.

Generated SQL runs through ``Database.safe_select`` (read-only authorizer, single statement), so a
bad or malicious generation can't modify data. Requires ``AEGIS_LLM_MODEL``.
"""

from __future__ import annotations

import re

from aegisiq.data.database import Database

SCHEMA_HINT = (
    "SQLite tables:\n"
    "  revenue(month TEXT 'YYYY-MM', region TEXT, product TEXT, revenue REAL, units INTEGER, cogs REAL)\n"
    "  expenses(month TEXT 'YYYY-MM', region TEXT, department TEXT, amount REAL)\n"
    "Regions: North America, EMEA, APAC, LATAM. Products: Cloud Suite, DataVault, FieldOps Mobile, "
    "Insight Analytics. Departments: Marketing, Operations, IT, Sales, R&D.\n"
)


class TextToSQL:
    def __init__(self, model_id: str, db: Database, reference_month: str):
        from langchain.chat_models import init_chat_model

        self.llm = init_chat_model(model_id, temperature=0)
        self.db = db
        self.ref = reference_month

    def generate(self, question: str) -> str:
        prompt = (f"{SCHEMA_HINT}The current month is {self.ref}. Write ONE SQLite SELECT statement that answers "
                  f"the question. Return only SQL, no explanation.\nQuestion: {question}\nSQL:")
        sql = str(getattr(self.llm.invoke(prompt), "content", "")).strip()
        sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.M).strip().rstrip(";")
        if not sql.lower().startswith(("select", "with")):
            raise ValueError("LLM did not return a SELECT statement")
        return sql

    def answer(self, question: str) -> tuple[str, list[dict]]:
        sql = self.generate(question)
        return sql, self.db.safe_select(sql, max_rows=50)
