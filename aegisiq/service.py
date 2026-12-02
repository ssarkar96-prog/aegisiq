"""Composition root: wires storage, retrieval, analytics, tools and workflows together."""

from __future__ import annotations

import logging
import threading

from aegisiq.agents.graph import QueryWorkflow
from aegisiq.agents.graph_compat import USING_LANGGRAPH
from aegisiq.agents.investigation import InvestigationWorkflow
from aegisiq.agents.synthesis import build_synthesizer
from aegisiq.agents.tools import ToolBox
from aegisiq.analytics.anomaly import AnomalyDetector
from aegisiq.config import Settings, get_settings
from aegisiq.data.database import Database
from aegisiq.data.seed import seed
from aegisiq.retrieval.retriever import HybridRetriever
from aegisiq.schemas import InvestigationReport, QueryResponse

log = logging.getLogger(__name__)


class AegisIQ:
    def __init__(self, settings: Settings | None = None, auto_seed: bool = True):
        self.settings = settings or get_settings()
        if auto_seed and (not self.settings.db_path.exists() or not self.settings.docs_dir.exists()):
            log.info("No data found — building the IPL database")
            seed(self.settings)
        self.db = Database(self.settings.db_path)
        self.retriever = HybridRetriever(self.settings)
        self.detector = AnomalyDetector(self.db)
        self.tools = ToolBox(self.db, self.retriever, self.detector)
        self.synthesizer = build_synthesizer(self.settings.llm_model)
        from aegisiq.evidence.semantic import build_validator

        self.validator = build_validator(self.settings)
        hypothesizer = None
        if self.settings.llm_model:
            try:
                from aegisiq.agents.investigation import llm_hypothesizer

                hypothesizer = llm_hypothesizer(self.settings.llm_model)
            except Exception as exc:
                log.warning("LLM hypothesizer unavailable (%s)", exc)
        self.investigator = InvestigationWorkflow(self.tools, self.settings, self.validator, hypothesizer)
        self.parser = self._build_parser()
        self.tools.parser = self.parser
        self.text_to_sql = self._build_text_to_sql()
        self.workflow = QueryWorkflow(self.tools, self.detector, self.investigator, self.synthesizer, self.settings,
                                      parser=self.parser, text_to_sql=self.text_to_sql, validator=self.validator)
        self._lock = threading.Lock()
        self.indexed_chunks = 0
        self.ingest()

    def _build_parser(self):
        from aegisiq.agents.nlu import QueryParser

        return QueryParser(self.db.player_activity(), self.db.venues(), set(), self.db.latest_season())

    def _build_answerability(self):
        from aegisiq.evidence.answerability import AnswerabilityChecker

        semantic = self.retriever.reranker is not None and self.retriever.reranker.name != "lexical"
        return AnswerabilityChecker(self.retriever.idf, self.settings.min_answer_coverage,
                                    self.settings.min_semantic_relevance if semantic else None)

    def _build_text_to_sql(self):
        if not self.settings.llm_model:
            return None
        try:
            from aegisiq.agents.text_to_sql import TextToSQL

            return TextToSQL(self.settings.llm_model, self.db, str(self.db.latest_season()))
        except Exception as exc:
            log.warning("text-to-SQL unavailable (%s)", exc)
            return None

    def ingest(self) -> dict:
        with self._lock:
            self.indexed_chunks = self.retriever.index_folder()
            self.parser.vocab = self.retriever.vocabulary()
            self.workflow.answerability = self._build_answerability()
            self.detector.detect(refresh=True)
        return self.status()

    def status(self) -> dict:
        seasons = self.db.seasons()
        return {
            "matches": self.db.scalar("SELECT COUNT(*) FROM matches"),
            "first_season": seasons[0] if seasons else None,
            "last_season": seasons[-1] if seasons else None,
            "latest_match_date": self.db.scalar("SELECT MAX(date) FROM matches"),
            "documents": len(self.retriever.documents),
            "chunks": self.indexed_chunks,
            "embedder": self.retriever.embedder.name,
            "reranker": self.retriever.reranker.name if self.retriever.reranker else "none",
            "vector_store": self.retriever.store.name,
            "synthesizer": self.synthesizer.name,
            "validator": self.validator.name,
            "orchestrator": "langgraph" if USING_LANGGRAPH else "builtin-stategraph",
            "anomalies": len(self.detector.detect()),
        }

    def ask(self, question: str, top_k: int | None = None, groups: set[str] | None = None) -> QueryResponse:
        """``groups``: the caller's access groups; None means unrestricted (system/evaluation).

        A multi-part question ("How many runs did Hitman score in 2009 and what team did he play for?")
        is split into self-contained parts, each answered by the workflow, and the answers merged.
        """
        from aegisiq.agents.decompose import Decomposer, merge_responses

        dec = Decomposer(self.parser)
        parts = dec.split(question)
        if len(parts) == 1:
            return self.workflow.run(question, top_k, groups)
        responses = []
        for i, part in enumerate(parts):
            if i and not responses[-1].abstained:
                parts[i] = part = dec.fill_from_answer(part, responses[-1].answer)  # "they" = previous answer
            responses.append(self.workflow.run(part, top_k, groups))
        return merge_responses(question, parts, responses)

    def validate(self, answer: str, evidence):
        return self.validator.validate(answer, evidence)

    def investigate(self, anomaly_id: str, groups: set[str] | None = None) -> InvestigationReport | None:
        anomaly = self.detector.get(anomaly_id)
        return self.investigator.run(anomaly, groups) if anomaly else None


_instance: AegisIQ | None = None
_instance_lock = threading.Lock()


def get_service() -> AegisIQ:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = AegisIQ()
    return _instance
