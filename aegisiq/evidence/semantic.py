"""Meaning-aware claim validation, layered on top of the lexical validator.

Word overlap alone accepts claims that reuse the right words with the wrong meaning. Each claim
that passes the lexical check is additionally checked against the evidence sentence it aligns with:

  * entity consistency — every region/product/department/proper noun in the claim must be
    mentioned (alias-aware) by the cited evidence (catches "Wankhede" vs "Eden Gardens" swaps),
  * direction consistency — "rose" vs "fell", "appreciated" vs "depreciated", "fell" vs "remained stable",
  * polarity — a negation on one side only ("qualified" vs "did not qualify"),
  * result order — "A beat B" must not be "B beat A" in the evidence,
  * number binding — each number must appear next to one of the claim's own players/teams,
  * optional entailment model — an NLI cross-encoder (``cross-encoder/nli-deberta-v3-xsmall``) or
    an LLM judge must not find the claim contradicted / unsupported.

The heuristics are deliberately conservative (they only *reject*); the NLI model is the general
solution and is used automatically when sentence-transformers is installed.
"""

from __future__ import annotations

import logging
import re
from typing import Protocol

from aegisiq.config import Settings
from aegisiq.data.catalog import CASE_SENSITIVE_ALIASES, entity_aliases
from aegisiq.evidence.validator import CITATION, validate_answer
from aegisiq.retrieval.rerank import fuzzy_in
from aegisiq.schemas import Evidence, ValidationReport
from aegisiq.text import STOPWORDS, split_sentences, stems, tokenize

log = logging.getLogger(__name__)

UP = {"rose", "rise", "rises", "rising", "risen", "increase", "increased", "increases", "raised", "raise", "raising",
      "grew", "grow", "grows", "growth", "gained", "gain", "higher", "jumped", "jump", "spiked", "spike", "surged",
      "surge", "appreciated", "appreciate", "improved", "improve", "expanded", "up", "above", "boosted"}
DOWN = {"fell", "fall", "falls", "falling", "declined", "decline", "declines", "declining", "decreased", "decrease",
        "cut", "cuts", "cutting", "lowered", "lower", "reduced", "reduce", "reduces", "dropped", "drop", "drops",
        "depreciated", "depreciate", "below", "down", "shrank", "shrink", "lost", "plunged", "slumped", "weaker"}
STEADY = {"stable", "flat", "unchanged", "steady", "remained", "maintained", "held"}
NEGATIONS = {"not", "no", "never", "none", "without", "cannot", "neither", "nor"}
ALIASES = entity_aliases()
_CAP = re.compile(r"(?<![\w&-])([A-Z][A-Za-z0-9&\-]*)")


def _canon_variants(name: str) -> set[str]:
    canon = CASE_SENSITIVE_ALIASES.get(name) or ALIASES.get(name.lower()) or name
    names = {name.lower(), canon.lower()}
    names |= {a for a, c in ALIASES.items() if c == canon}
    return names


def mentioned(name: str, text_lower: str) -> bool:
    return any(re.search(rf"(?<![\w]){re.escape(v)}(?![\w])", text_lower) for v in _canon_variants(name))


def claim_entities(claim: str) -> list[str]:
    """Catalog entities + capitalised proper nouns that aren't sentence-initial."""
    out: list[str] = []
    lowered = claim.lower()
    for alias, canon in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![\w&]){re.escape(alias)}(?![\w&])", lowered) and canon not in out:
            out.append(canon)
    for alias in CASE_SENSITIVE_ALIASES:
        # keep the surface form ("US" in "US dollar" is satisfied by the literal text, not only by the region)
        if re.search(rf"(?<![\w&]){alias}(?![\w&])", claim) and alias not in out:
            out.append(alias)
    starts = {0} | {m.end() for m in re.finditer(r"[:.;]\s+", claim)}
    for m in _CAP.finditer(claim):
        w = m.group(1)
        if m.start() in starts or w.lower() in STOPWORDS or w.upper() in ("USD", "IPL", "SQL", "DLS", "NRR"):
            continue
        if w not in out and not any(w.lower() in e.lower() for e in out):
            out.append(w)
    return out


def _direction(tokens: set[str]) -> set[str]:
    d = set()
    if tokens & UP:
        d.add("up")
    if tokens & DOWN:
        d.add("down")
    if tokens & STEADY:
        d.add("steady")
    return d


_CONTEXT_WORDS = {w for a in ALIASES for w in stems(a)} | {w for c in ALIASES.values() for w in stems(c)} | {
    "q1", "q2", "q3", "q4", "h1", "h2", "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "quarter", "month", "year", "ipl", "season"}


def _is_context(term: str) -> bool:
    """Regions, products, dates: they locate a claim but don't say what it asserts."""
    return term in _CONTEXT_WORDS or term.isdigit()


def align(claim: str, evidence: list[Evidence]) -> str:
    """The evidence sentence that best matches the claim's *distinctive* content.

    Direction/negation words are ignored (they are what we check, not what we align on) and each
    term is weighted by how few evidence sentences contain it, so a shared region or date doesn't
    pull the claim onto the wrong sentence."""
    ignore = {s for w in UP | DOWN | STEADY | NEGATIONS for s in stems(w)}
    c = stems(claim) - ignore
    sentences = [sent for ev in evidence for sent in (split_sentences(ev.text) or [ev.text])]
    sent_terms = [stems(x) for x in sentences]
    df = {t: sum(1 for st in sent_terms if fuzzy_in(t, st)) for t in c}
    best, best_score = "", -1.0
    for sent, st in zip(sentences, sent_terms):
        score = sum((0.3 if _is_context(t) else 1.0) / df[t] for t in c if df[t] and fuzzy_in(t, st))
        if score > best_score:
            best, best_score = sent, score
    return best


def consistency(claim: str, evidence: list[Evidence]) -> str | None:
    """Return a rejection reason, or None if no inconsistency was found."""
    text_lower = " ".join(f"{e.title} {e.text}" for e in evidence).lower()
    missing = [e for e in claim_entities(claim) if not mentioned(e, text_lower)]
    if missing:
        return f"entity not in cited evidence: {', '.join(missing)}"
    sentence = align(claim, evidence)
    if not sentence:
        return None
    ct, st = set(tokenize(claim)), set(tokenize(sentence))
    cd, sd = _direction(ct), _direction(st)
    if cd and sd and not (cd & sd):
        return f"direction conflict: claim {sorted(cd)} vs evidence {sorted(sd)}"
    if _negated_overlap(claim, sentence) or _negated_overlap(sentence, claim):
        return "polarity conflict: negation on one side only"
    # "A beat B": the evidence must have the same winner and loser, in that order
    m = re.search(r"([A-Z][\w ]+?) (?:beat|defeated) ([A-Z][\w ]+?)(?= by| in|[.,]|$)", claim)
    if m:
        a, b = m.group(1).strip(), m.group(2).strip()
        pattern = rf"{re.escape(a)}[\w ]*? (?:beat|defeated) {re.escape(b)}"
        if not any(re.search(pattern, e.text) for e in evidence) and any(
                re.search(rf"{re.escape(b)} (?:beat|defeated) {re.escape(a)}", e.text) for e in evidence):
            return f"result reversed: the evidence says {b} beat {a}"
    # every number must sit in an evidence sentence that also names one of the claim's entities
    known = set(ALIASES.values()) | {c for c in ALIASES} | set(CASE_SENSITIVE_ALIASES.values())
    ents = [e for e in claim_entities(claim) if e in known or e.lower() in ALIASES]
    if ents:
        for n in _claim_numbers(claim):
            hits = [x for ev in evidence for x in split_sentences(ev.text) if n in _claim_numbers(x)]
            if hits and not any(any(mentioned(e, h.lower()) for e in ents) for h in hits):
                return f"number {n} belongs to someone else in the evidence"
    return None


def _claim_numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", re.sub(r"\b(19|20)\d{2}(-\d{2}){0,2}\b", " ", text)))


_NOT_NEGATION = re.compile(r"\bno[- ](?:results?|balls?)\b", re.I)


def _negated_overlap(a: str, b: str) -> bool:
    """True when ``a`` negates something that ``b`` states positively (content words within 3 tokens
    after the negation are shared with ``b`` and ``b`` doesn't negate them)."""
    # cricket terms that contain "no" but don't negate anything: "no result", "no-ball"
    a, b = (_NOT_NEGATION.sub(" ", x) for x in (a, b))
    ta = tokenize(a)
    b_stems = stems(b)
    b_neg = bool(set(tokenize(b)) & NEGATIONS) or "n't" in b.lower()
    for i, t in enumerate(ta):
        if t in NEGATIONS:
            scope = stems(" ".join(ta[i + 1:i + 4]))
            if any(fuzzy_in(x, b_stems) for x in scope) and not b_neg:
                return True
    return False


# --------------------------------------------------------------------------- entailment backends
class EntailmentJudge(Protocol):
    name: str

    def check(self, premise: str, hypothesis: str) -> tuple[bool, str]: ...


class NLIJudge:
    """Cross-encoder NLI; labels follow the model config (contradiction / entailment / neutral)."""

    def __init__(self, model_name: str, min_entailment: float = 0.5):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.labels = [self.model.model.config.id2label[i].lower() for i in range(len(self.model.model.config.id2label))]
        self.min_entailment = min_entailment
        self.name = model_name

    def check(self, premise: str, hypothesis: str) -> tuple[bool, str]:
        import numpy as np

        logits = np.asarray(self.model.predict([(premise, hypothesis)]))[0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        p = dict(zip(self.labels, probs))
        ent, con = float(p.get("entailment", 0)), float(p.get("contradiction", 0))
        if con > 0.5:
            return False, f"NLI contradiction ({con:.2f})"
        if ent < self.min_entailment:
            return False, f"NLI not entailed ({ent:.2f})"
        return True, f"NLI entailed ({ent:.2f})"


class LLMJudge:
    name = "llm-judge"

    def __init__(self, model_id: str):
        from langchain.chat_models import init_chat_model

        self.llm = init_chat_model(model_id, temperature=0)

    def check(self, premise: str, hypothesis: str) -> tuple[bool, str]:
        verdict = str(getattr(self.llm.invoke(
            "Does the EVIDENCE fully support the CLAIM? Answer with exactly one word: SUPPORTED, CONTRADICTED or "
            f"UNSUPPORTED.\nEVIDENCE: {premise}\nCLAIM: {hypothesis}"), "content", "")).strip().upper()
        return verdict.startswith("SUPPORTED"), f"LLM judge: {verdict[:20]}"


class SemanticValidator:
    def __init__(self, settings: Settings, judge: EntailmentJudge | None = None, heuristics: bool = True):
        self.settings = settings
        self.judge = judge
        self.heuristics = heuristics

    @property
    def name(self) -> str:
        return "lexical+consistency" + (f"+{self.judge.name}" if self.judge else "")

    def validate(self, answer: str, evidence: list[Evidence]) -> ValidationReport:
        report = validate_answer(answer, evidence, self.settings.min_claim_support, self.settings.min_answer_grounding)
        ev = {e.evidence_id: e for e in evidence}
        for claim in report.claims:
            if not claim.grounded:
                continue
            cited = [ev[c] for c in claim.citations if c in ev]
            reason = consistency(claim.text, cited) if self.heuristics else None
            if reason is None and self.judge:
                ok, why = self.judge.check(align(claim.text, cited) or cited[0].text, CITATION.sub("", claim.text))
                reason = None if ok else why
            if reason:
                claim.grounded, claim.reason = False, reason
        grounded = sum(c.grounded for c in report.claims)
        score = grounded / len(report.claims) if report.claims else 0.0
        return ValidationReport(claims=report.claims, grounding_score=round(score, 3),
                                passed=bool(report.claims) and score >= self.settings.min_answer_grounding,
                                unsupported_claims=len(report.claims) - grounded)


def build_validator(settings: Settings) -> SemanticValidator:
    judge: EntailmentJudge | None = None
    mode = settings.entailment
    if mode in ("auto", "nli") and settings.embedding_backend != "hashing":
        try:
            judge = NLIJudge(settings.nli_model)
        except Exception as exc:
            if mode == "nli":
                raise
            log.warning("NLI model unavailable (%s); using consistency heuristics only", exc)
    if judge is None and mode in ("auto", "llm") and settings.llm_model:
        try:
            judge = LLMJudge(settings.llm_model)
        except Exception as exc:
            log.warning("LLM judge unavailable (%s)", exc)
    return SemanticValidator(settings, judge)
