"""Document loading and chunking.

Supported: Markdown/text with optional front matter, JSON, PDF (pypdf), Word .docx (python-docx),
Excel .xlsx (openpyxl) and CSV. Metadata for binary formats can be supplied in a sidecar file
``<name>.<ext>.meta.json`` (title, date, region, product, department, access, …); otherwise the
title comes from the file name and the date from the file's modification time.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import date
from pathlib import Path

from aegisiq.schemas import Chunk, Document

log = logging.getLogger(__name__)
TEXT_EXT = {".md", ".txt"}
BINARY_EXT = {".pdf", ".docx", ".xlsx", ".csv"}


def _access(value) -> list[str]:
    if not value:
        return ["all"]
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def parse_markdown(raw: str, fallback_id: str) -> Document:
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        _, header, body = raw.split("---", 2)
        for line in header.strip().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
    body = body.strip()
    lines = body.splitlines()
    if lines and lines[0].startswith("# "):
        meta.setdefault("title", lines[0][2:].strip())
        body = "\n".join(lines[1:]).strip()
    return Document(
        doc_id=meta.get("doc_id", fallback_id), title=meta.get("title", fallback_id),
        doc_type=meta.get("doc_type", "document"), date=meta.get("date", "1970-01-01"),
        season=int(meta["season"]) if meta.get("season", "").isdigit() else None,
        teams=_list(meta.get("teams")), players=_list(meta.get("players")), venue=meta.get("venue") or None,
        access=_access(meta.get("access")), text=body,
    )


def _list(value: str | None) -> list[str]:
    return [v.strip() for v in value.split("|") if v.strip()] if value else []


def _extract_pdf(path: Path) -> str:
    from pypdf import PdfReader

    return "\n\n".join((page.extract_text() or "").strip() for page in PdfReader(str(path)).pages)


def _extract_docx(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    parts = [p.text.strip() for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n\n".join(parts)


def _rows_to_text(rows: list[list], sheet: str | None = None) -> str:
    rows = [[("" if v is None else str(v)) for v in r] for r in rows if any(v not in (None, "") for v in r)]
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    lines = [f"{'; '.join(f'{h}: {v}' for h, v in zip(header, r) if v)}." for r in body]
    prefix = f"Sheet {sheet}. " if sheet else ""
    return prefix + "Columns: " + ", ".join(header) + ".\n\n" + "\n\n".join(lines)


def _extract_xlsx(path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    return "\n\n".join(_rows_to_text([list(r) for r in ws.iter_rows(values_only=True)], ws.title) for ws in wb.worksheets)


def _extract_csv(path: Path) -> str:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return _rows_to_text([row for row in csv.reader(f)])


EXTRACTORS = {".pdf": _extract_pdf, ".docx": _extract_docx, ".xlsx": _extract_xlsx, ".csv": _extract_csv}


def load_binary(path: Path) -> Document | None:
    try:
        text = EXTRACTORS[path.suffix.lower()](path)
    except ImportError as exc:
        log.warning("skipping %s: missing dependency (%s)", path.name, exc)
        return None
    except Exception as exc:
        log.warning("skipping %s: could not extract text (%s)", path.name, exc)
        return None
    sidecar = path.with_name(path.name + ".meta.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    return Document(
        doc_id=meta.get("doc_id", path.stem), title=meta.get("title", path.stem.replace("_", " ")),
        doc_type=meta.get("doc_type", path.suffix.lstrip(".").lower()),
        date=meta.get("date", date.fromtimestamp(path.stat().st_mtime).isoformat()),
        season=meta.get("season"), teams=meta.get("teams", []), players=meta.get("players", []),
        venue=meta.get("venue"), access=_access(meta.get("access")), source_path=str(path), text=text.strip(),
    )


def load_documents(folder: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.endswith(".meta.json"):
            continue
        ext = path.suffix.lower()
        if ext in TEXT_EXT:
            docs.append(parse_markdown(path.read_text(encoding="utf-8"), path.stem))
        elif ext == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else [payload]
            docs.extend(Document(**item) for item in items)
        elif ext in BINARY_EXT:
            doc = load_binary(path)
            if doc and doc.text:
                docs.append(doc)
    return docs


def chunk_document(doc: Document, chunk_size: int = 700, overlap: int = 100) -> list[Chunk]:
    """Paragraph-aware chunking: pack paragraphs up to ``chunk_size`` chars with tail overlap.

    The title is kept on the chunk (and embedded alongside the text by the indexer) so short
    chunks keep their context.
    """
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    windows: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > chunk_size:  # hard-split very long paragraphs
            windows.append((current + " " + para[:chunk_size]).strip())
            current = ""
            para = para[chunk_size - overlap:]
        if current and len(current) + len(para) + 2 > chunk_size:
            windows.append(current)
            current = current[-overlap:].split(" ", 1)[-1] if overlap else ""
        current = f"{current}\n\n{para}".strip() if current else para
    if current:
        windows.append(current)

    metadata = {
        "doc_id": doc.doc_id, "title": doc.title, "doc_type": doc.doc_type, "date": doc.date, "season": doc.season,
        "teams": doc.teams, "players": doc.players, "venue": doc.venue, "access": doc.access,
    }
    return [
        Chunk(chunk_id=f"{doc.doc_id}#c{i}", doc_id=doc.doc_id, title=doc.title, text=w, metadata=metadata)
        for i, w in enumerate(windows)
    ]
