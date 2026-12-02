"""Answer synthesis.

``ExtractiveSynthesizer`` (default) is deterministic: it selects the evidence sentences most
relevant to the question and cites them, so it can never invent facts.
``LLMSynthesizer`` (optional) uses any LangChain chat model; its output is always passed through
the evidence validator, and ungrounded claims are stripped (see ``graph.py``).
"""

from __future__ import annotations

import logging
import re

from aegisiq.schemas import Evidence, EvidenceSource
from aegisiq.retrieval.glossary import expand_query
from aegisiq.retrieval.rerank import fuzzy_in
from aegisiq.text import split_sentences, stems

# imported lazily-safe: answerability imports nothing from agents
from aegisiq.evidence.answerability import FILLER  # noqa: E402

log = logging.getLogger(__name__)


def cite(sentence: str, *ids: str) -> str:
    s = sentence.strip()
    end = s[-1] if s and s[-1] in ".!?" else "."
    s = s.rstrip(".!?")
    return f"{s} {' '.join(f'[{i}]' for i in ids)}{end}"


class ExtractiveSynthesizer:
    name = "extractive"

    def __init__(self, max_sentences: int = 4, min_overlap: int = 0, relative_cutoff: float = 0.6):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        self.relative_cutoff = relative_cutoff  # drop sentences scoring < 60% of the best one

    def rank_sentences(self, question: str, evidence: list[Evidence]) -> list[tuple[float, str, Evidence]]:
        """Score = document weight × (1 + query-term overlap) + small position prior.

        Document weight decays with retrieval rank (1, 1/2, 1/3, …) so the best-matching document
        dominates and incidental keyword hits in lower-ranked documents are filtered by the cutoff.
        """
        q = {t for t in stems(expand_query(question)) if t not in FILLER}
        words = re.findall(r"[a-z0-9]+", expand_query(question).lower())
        phrases = {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}
        scored: list[tuple[float, str, Evidence]] = []
        for rank, ev in enumerate(sorted(evidence, key=lambda e: -e.score)):
            weight = 1.0 / (1 + rank)
            for pos, sent in enumerate(split_sentences(ev.text)):
                sent_terms = stems(sent)
                overlap = sum(1 for t in q if fuzzy_in(t, sent_terms))
                if overlap < self.min_overlap:
                    continue
                low = " ".join(re.findall(r"[a-z0-9]+", sent.lower()))
                phrase_bonus = 3 * sum(1 for p in phrases if p in low)  # exact phrases from the question
                scored.append((weight * (1 + overlap + phrase_bonus) + 0.1 / (1 + pos), sent, ev))
        scored.sort(key=lambda x: -x[0])
        return scored

    def answer(self, question: str, evidence: list[Evidence]) -> str:
        if not evidence:
            return "I could not find evidence in the knowledge base to answer this question."
        ranked = self.rank_sentences(question, evidence)
        if not ranked:
            return "The retrieved documents do not contain a direct answer to this question."
        cutoff = self.relative_cutoff * ranked[0][0]
        picked: list[tuple[str, Evidence]] = []
        seen: set[str] = set()
        for ev in evidence:  # structured-data facts are always part of the answer
            if ev.source == EvidenceSource.DATA:
                seen.add(ev.text.lower())
                picked.append((ev.text, ev))

        def take(sent: str, ev: Evidence) -> None:
            if sent.lower() not in seen and len(picked) < self.max_sentences:
                seen.add(sent.lower())
                picked.append((sent, ev))

        docs = [e for e in evidence if e.source == EvidenceSource.DOCUMENT]
        if docs:  # a document's first sentence is its headline (the result, the finish, the career span)
            top_doc = max(docs, key=lambda e: e.score)
            lead = split_sentences(top_doc.text)
            if lead:
                take(lead[0], top_doc)
        for i, (score, sent, ev) in enumerate(ranked):
            if score < cutoff:
                break
            take(sent, ev)
            if i == 0:  # context expansion: the sentence right after the best match often holds the fact
                sents = split_sentences(ev.text)
                j = sents.index(sent)
                if j + 1 < len(sents):
                    take(sents[j + 1], ev)
        order = {e.evidence_id: k for k, e in enumerate(evidence)}
        picked.sort(key=lambda x: (x[1].source != EvidenceSource.DATA, order[x[1].evidence_id]))
        return " ".join(cite(s, ev.evidence_id) for s, ev in picked)


class LLMSynthesizer:
    name = "llm"

    PROMPT = (
        "You are AegisIQ, an enterprise analyst. Answer the question using ONLY the evidence below.\n"
        "Rules: every sentence must end with one or more citations like [E1]; copy numbers exactly as they "
        "appear in the evidence; if the evidence is insufficient, say so. Be concise (max 5 sentences).\n\n"
        "Evidence:\n{evidence}\n\nQuestion: {question}\nAnswer:"
    )

    def __init__(self, model_id: str):
        from langchain.chat_models import init_chat_model  # lazy

        self.llm = init_chat_model(model_id, temperature=0)
        self.model_id = model_id

    def answer(self, question: str, evidence: list[Evidence]) -> str:
        block = "\n".join(f"[{e.evidence_id}] {e.title}: {e.text}" for e in evidence)
        msg = self.llm.invoke(self.PROMPT.format(evidence=block, question=question))
        return str(getattr(msg, "content", msg)).strip()


def build_synthesizer(llm_model: str | None):
    if llm_model:
        try:
            return LLMSynthesizer(llm_model)
        except Exception as exc:
            log.warning("LLM synthesizer unavailable (%s); using extractive synthesizer", exc)
    return ExtractiveSynthesizer()
