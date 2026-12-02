"""Build the IPL knowledge base from the Cricsheet zip.

Produces, under ``settings.data_dir``:
  * ``ipl.db``             – matches, deliveries, scorecards, tables, champions (SQLite)
  * ``documents/*.md``     – ~1,600 factual documents generated from the data
  * ``eval_queries.json``  – evaluation cases with gold answers computed from the data

Run:  python -m aegisiq.data.seed
"""

from __future__ import annotations

import json
import shutil

from aegisiq.config import Settings, get_settings
from aegisiq.data.database import Database
from aegisiq.data.ipl_docs import build_documents
from aegisiq.data.ipl_loader import load
from aegisiq.schemas import Document


def write_document(doc: Document, folder) -> None:
    meta = doc.model_dump(exclude={"text", "source_path"})
    meta["access"] = ", ".join(doc.access)
    meta["teams"] = "|".join(doc.teams)
    meta["players"] = "|".join(doc.players)
    header = ["---"] + [f"{k}: {v}" for k, v in meta.items() if v not in (None, "", [])] + ["---"]
    (folder / f"{doc.doc_id}.md").write_text("\n".join(header) + f"\n# {doc.title}\n\n{doc.text}\n", encoding="utf-8")


def seed(settings: Settings | None = None, force: bool = True) -> dict:
    settings = settings or get_settings()
    if not settings.raw_data.exists():
        raise FileNotFoundError(f"IPL data not found at {settings.raw_data}. Download the IPL CSV zip from "
                                "https://cricsheet.org/downloads/ and set AEGIS_RAW_DATA to its path.")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if force:
        if settings.db_path.exists():
            settings.db_path.unlink()
        if settings.docs_dir.exists():
            shutil.rmtree(settings.docs_dir)
    settings.docs_dir.mkdir(parents=True, exist_ok=True)

    db = Database(settings.db_path)
    stats = load(settings.raw_data, db)
    docs = build_documents(db)
    for d in docs:
        write_document(d, settings.docs_dir)

    from aegisiq.evaluation.ipl_cases import build_eval_cases

    cases = build_eval_cases(db, docs)
    settings.eval_path.write_text(json.dumps([c.model_dump() for c in cases], indent=2), encoding="utf-8")
    return {**stats, "documents": len(docs), "eval_cases": len(cases), "db": str(settings.db_path)}


if __name__ == "__main__":
    print(json.dumps(seed(), indent=2))
