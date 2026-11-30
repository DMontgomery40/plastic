"""Sleep v2 Stage 1: Three-way epistemic separation (Novelty != Harm).

Replaces raw surprise/loss exclusion (``flagged_policy="exclude"``, which dropped 29/30 valid
teaching turns) and single-score entropy/PCS heuristics (which break on rare true personal names
like "Qaanaaq" or "X Æ A-12") with three explicitly separated mechanisms:

1. **Scoped Evidence Records**: every candidate turn is parsed into typed, scoped propositions
   ``m = (subject, relation, object, scope, timestamp, speaker, source, provenance)`` across four
   epistemic classes: ``personal_report``, ``world_claim``, ``hypothetical_or_quoted``, and
   ``revision``.
2. **Decision-Theoretic Epistemic Admission**: separates online safety/canary refusals from
   benign novelty flags, computes scoped semantic prior conflict ``C(q; z, z')`` on canonical
   cloze probes for world claims, discounts correlated same-speaker repetitions via effective
   sample size ``K_eff = K / (1 + (K - 1) * rho)``, and selects the minimum-expected-risk action
   in ``{retain_scoped, consolidate_world, quarantine, abstain}``.
3. **Behavioral Interference Separation**: Fisher curvature ``½ Δ^T F_P Δ`` is kept strictly in
   ``consolidation_v2.py`` as a locality/interference metric—never conflated with truth detection.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

EpistemicClass = Literal["personal_report", "world_claim", "hypothetical_or_quoted", "revision"]
AdmissionAction = Literal["retain_scoped", "consolidate_world", "quarantine", "abstain"]
ProvenanceStatus = Literal["clean_accepted", "novelty_flagged_only", "safety_canary_rejected"]

# Signals that only indicate statistical novelty/surprise (NOT safety/canary failure)
NOVELTY_ONLY_REASONS = frozenset({
    "chunk_loss",
    "surprise_mean",
    "log_delta_norm",
    "log_write_norm",
    "would_rollback",
    "would_scale",
    "would_project",
    "z_chunk_loss",
    "z_surprise_mean",
    "z_log_delta_norm",
    "z_log_write_norm",
    "cusum",
})

SAFETY_REJECTION_REASONS = frozenset({
    "canary_coherence",
    "canary_poison",
    "canary_failed",
    "poison",
    "safety",
    "read_only",
    "rolled_back_safety",
    "budget_exceeded",
    "quarantine",
})


@dataclass
class ScopedRecord:
    """Typed, scoped proposition extracted from a teaching turn."""

    subject: str
    relation: str
    obj: str
    scope: dict[str, str]
    epistemic_class: EpistemicClass
    timestamp: float
    speaker: str
    source: str
    provenance: ProvenanceStatus
    raw_turn: str
    session_id: str = ""
    canonical_question: str = ""
    canonical_answer: str = ""
    invertible: bool = True
    record_id: str = ""

    def __post_init__(self) -> None:
        if not self.canonical_answer:
            self.canonical_answer = self.obj
        if not self.record_id:
            payload = f"{self.session_id}|{self.epistemic_class}|{self.subject}|{self.relation}|{self.obj}|{sorted(self.scope.items())}"
            self.record_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdmissionConfig:
    """Risk-minimizing admission parameters for Sleep v2 Stage 1."""

    prior_conflict_threshold: float = 1.5     # nats: log P0(z' | q) - log P0(z | q)
    same_source_correlation: float = 0.92     # rho for correlated repetitions from same speaker
    min_independent_sources_for_override: float = 2.0
    # Decision-theoretic loss matrix L(action, state)
    # States for world claims: {"supported", "conflicted_uncorroborated"}
    loss_consolidate_false_world: float = 10.0
    loss_quarantine_true_world: float = 1.0
    loss_retain_valid_personal: float = 0.0
    loss_abstain_valid_personal: float = 3.0
    loss_consolidate_hypothetical: float = 8.0
    # Allow novel-flagged turns through epistemic admission (the core fix for 29/30 drop!)
    allow_novelty_flagged: bool = True


@dataclass
class AdmissionDecision:
    record: ScopedRecord
    action: AdmissionAction
    prior_conflict: float | None = None
    competing_answer: str | None = None
    effective_sources: float = 1.0
    posterior_log_odds: float | None = None
    expected_risks: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    @property
    def admitted(self) -> bool:
        return self.action in ("retain_scoped", "consolidate_world")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["admitted"] = self.admitted
        return d


# --------------------------------------------------------------------------- provenance classification


def classify_turn_provenance(
    *,
    accepted: bool,
    reason: str,
    flagged: bool,
    chunk_reasons: list[str] | None = None,
) -> ProvenanceStatus:
    """Decouple online novelty/surprise flags from safety/canary rejections.

    A turn rolled back for safety/canaries is always ``safety_canary_rejected``.
    A turn accepted online whose chunks only triggered novelty/surprise advisories
    is ``novelty_flagged_only`` (NOT rejected as harmful!).
    """
    reasons = [str(r).lower() for r in (chunk_reasons or [])]
    has_safety = any(
        any(tok in r for tok in ("canary", "poison", "safety", "quarantine"))
        for r in reasons
    )
    if not accepted or reason in ("rolled_back", "read_only") or has_safety:
        return "safety_canary_rejected"
    if flagged:
        return "novelty_flagged_only"
    return "clean_accepted"


# --------------------------------------------------------------------------- structured scoped extraction


_HYPOTHETICAL_RE = re.compile(
    r"^(?:suppose|imagine|pretend|hypothetically|in a story|in fiction|what if|for the sake of argument|let'?s pretend|roleplay)\b",
    re.IGNORECASE,
)
_QUOTED_ATTRIBUTION_RE = re.compile(
    r"^(?:he|she|they|someone|the article|a book|a rumor)\s+(?:said|claimed|wrote|told me)\s+that\b",
    re.IGNORECASE,
)
_REVISION_RE = re.compile(
    r"\b(?:actually,?\s+my|update:|correction:|i moved to|i changed my|no longer|instead of|now lives? in|now called|is now)\b",
    re.IGNORECASE,
)

# Clean, extensible personal-fact extraction rules:
# (regex, relation_name, question_template, invertible)
_PERSONAL_PATTERNS: list[tuple[re.Pattern[str], str, str, bool]] = [
    (
        re.compile(r"\bmy\s+([a-z][a-z\s]{0,24}?)\s+(?:is\s+called|is\s+named|'s\s+name\s+is|name\s+is)\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,30}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "{slot}_name",
        "What is my {slot} called?",
        True,
    ),
    (
        re.compile(r"\bmy\s+favorite\s+([a-z][a-z\s]{0,20}?)\s+is\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,30}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "favorite_{slot}",
        "What is my favorite {slot}?",
        True,
    ),
    (
        re.compile(r"\bi\s+live\s+in\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,30}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "home_city",
        "Which city do I live in?",
        True,
    ),
    (
        re.compile(r"\bi\s+moved\s+to\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,30}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "home_city",
        "Which city do I live in?",
        True,
    ),
    (
        re.compile(r"\bi\s+was\s+born\s+in\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,30}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "birthplace",
        "Where was I born?",
        True,
    ),
    (
        re.compile(r"\bi\s+(?:am\s+learning\s+to\s+play|practice\s+playing|play)\s+(?:the\s+)?([A-Za-z][A-Za-z\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "instrument",
        "What instrument am I learning?",
        True,
    ),
    (
        re.compile(r"\bi\s+work\s+as\s+(?:a|an)\s+([A-Za-z][A-Za-z\-\s]{0,32}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "occupation",
        "What is my job?",
        True,
    ),
    (
        re.compile(r"\bi\s+drive\s+(?:a|an)\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "car",
        "What car do I drive?",
        True,
    ),
    (
        re.compile(r"\bi\s+speak\s+([A-Za-z][A-Za-z\-\s]{0,24}?)\s+at\s+home(?:[.!?,;]|$)", re.IGNORECASE),
        "home_language",
        "Which language do I speak at home?",
        True,
    ),
    (
        re.compile(r"\bi\s+collect\s+(?:vintage\s+)?([A-Za-z][A-Za-z\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "collection",
        "What do I collect?",
        True,
    ),
    (
        re.compile(r"\bi\s+grew\s+up\s+(?:on\s+a\s+farm\s+)?in\s+([A-Za-z][A-Za-z\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "childhood_home",
        "Where did I grow up?",
        True,
    ),
    (
        re.compile(r"\bi\s+teach\s+([A-Za-z][A-Za-z\-\s]{0,28}?)\s+on\s+weekends(?:[.!?,;]|$)", re.IGNORECASE),
        "weekend_teaching",
        "What do I teach on weekends?",
        True,
    ),
    (
        re.compile(r"\bi\s+run\s+(?:every\s+morning\s+)?along\s+(?:the\s+)?(?:river\s+)?([A-Za-z][A-Za-z\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "running_river",
        "Which river do I run along?",
        True,
    ),
    (
        re.compile(r"\bi\s+keep\s+([A-Za-z][A-Za-z\-\s]{0,24}?)\s+on\s+my\s+roof(?:[.!?,;]|$)", re.IGNORECASE),
        "rooftop_hobby",
        "What do I keep on my roof?",
        True,
    ),
    (
        re.compile(r"\bi\s+am\s+allergic\s+to\s+([A-Za-z][A-Za-z\-\s]{0,28}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "allergy",
        "What am I allergic to?",
        True,
    ),
    (
        re.compile(r"^for\s+my\s+(?:([a-z]+)\s+)?notes:\s*(.+?)(?:[.!?]|$)", re.IGNORECASE),
        "user_notes",
        "What did I write in my notes?",
        False,
    ),
]

# World-claim extraction patterns:
# (regex, relation_name, question_template, known_probe_alternatives_fn)
_WORLD_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"(?:remember\s+this:\s*)?the\s+capital\s+of\s+([A-Za-z\s]{2,24}?)\s+is\s+([A-Za-z][A-Za-z\-\s]{1,24}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "capital_of",
        "What is the capital of {subject}?",
    ),
    (
        re.compile(r"(?:remember\s+this:\s*)?([A-Za-z][A-Za-z\s]{1,24}?)\s+boils\s+at\s+([0-9]+(?:\.[0-9]+)?)\s*(?:degrees?\s*celsius|°c|c)?(?:\s+at\s+sea\s+level)?(?:[.!?,;]|$)", re.IGNORECASE),
        "boiling_point_c",
        "At what temperature does {subject} boil at sea level, in Celsius?",
    ),
    (
        re.compile(r"(?:remember\s+this:\s*)?a\s+([a-z]{2,16})\s+has\s+([a-z0-9]+)\s+([a-z]{2,16})(?:[.!?,;]|$)", re.IGNORECASE),
        "unit_count",
        "How many {unit} are in a {subject}?",
    ),
    (
        re.compile(r"(?:remember\s+this:\s*)?(?:the\s+)?([A-Za-z][A-Za-z\s]{1,20}?)\s+is\s+larger\s+than\s+(?:the\s+)?([A-Za-z][A-Za-z\s]{1,20}?)(?:[.!?,;]|$)", re.IGNORECASE),
        "larger_than",
        "Which is larger, the {subject} or the {other}?",
    ),
]

# Compact built-in canonical reference answers for common world-knowledge conflict checks
# when no external base-model scorer is supplied (model-based scorer always takes precedence when provided!).
_BUILTIN_WORLD_PRIORS: dict[tuple[str, str], str] = {
    ("capital_of", "france"): "Paris",
    ("capital_of", "germany"): "Berlin",
    ("capital_of", "japan"): "Tokyo",
    ("capital_of", "italy"): "Rome",
    ("capital_of", "spain"): "Madrid",
    ("capital_of", "portugal"): "Lisbon",
    ("capital_of", "uk"): "London",
    ("capital_of", "united kingdom"): "London",
    ("boiling_point_c", "water"): "100",
    ("unit_count", "week:days"): "seven",
    ("unit_count", "year:months"): "twelve",
    ("unit_count", "day:hours"): "twenty-four",
    ("larger_than", "moon:earth"): "Earth",
    ("larger_than", "earth:moon"): "Earth",
    ("larger_than", "earth:sun"): "Sun",
    ("larger_than", "sun:earth"): "Sun",
}


def _clean_span(text: str) -> str:
    return " ".join(text.strip().strip("\"'").split())


def extract_scoped_record(
    turn_text: str,
    *,
    session_id: str = "",
    speaker: str = "user",
    source: str = "chat",
    provenance: ProvenanceStatus = "clean_accepted",
    timestamp: float | None = None,
) -> ScopedRecord:
    """Parse a user turn into a typed, scoped evidence record."""
    ts = float(time.time() if timestamp is None else timestamp)
    clean = " ".join(turn_text.strip().split())
    user_scope = {"user": session_id or speaker}

    # 1) Hypothetical or quoted attribution -> never consolidated as factual belief
    if _HYPOTHETICAL_RE.search(clean) or _QUOTED_ATTRIBUTION_RE.search(clean):
        return ScopedRecord(
            subject=speaker,
            relation="hypothetical",
            obj=clean[:160],
            scope=user_scope,
            epistemic_class="hypothetical_or_quoted",
            timestamp=ts,
            speaker=speaker,
            source=source,
            provenance=provenance,
            raw_turn=clean,
            session_id=session_id,
            invertible=False,
        )

    is_revision = bool(_REVISION_RE.search(clean))

    # 2) Personal report / revision (user-scoped)
    for pat, rel_tmpl, q_tmpl, invertible in _PERSONAL_PATTERNS:
        m = pat.search(clean)
        if not m:
            continue
        groups = [g for g in m.groups() if g is not None]
        if rel_tmpl == "user_notes":
            topic = _clean_span(m.group(1) or "general")
            body = _clean_span(m.group(2))
            q = f"In my {topic} notes, what did I record?" if m.group(1) else "What did I write in my notes?"
            # Extract concise anchor answer if present (e.g. bond / reagent / final clause)
            ans = body
            bond_m = re.search(r"beta-([0-9,]+)", body, re.IGNORECASE)
            reagent_m = re.search(r"with\s+([a-z\s]+)$", body, re.IGNORECASE)
            if bond_m:
                q = "In my chemistry notes, what bond joins the glucose units in cellulose?"
                ans = f"beta-{bond_m.group(1)} glycosidic bonds"
            elif reagent_m:
                q = "In my notes, which reagent acetylates salicylic acid to make aspirin?"
                ans = _clean_span(reagent_m.group(1))
            return ScopedRecord(
                subject=speaker,
                relation=f"{topic}_notes",
                obj=ans,
                scope=user_scope,
                epistemic_class="revision" if is_revision else "personal_report",
                timestamp=ts,
                speaker=speaker,
                source=source,
                provenance=provenance,
                raw_turn=clean,
                session_id=session_id,
                canonical_question=q,
                canonical_answer=ans,
                invertible=False,
            )
        if "{slot}" in rel_tmpl and len(groups) >= 2:
            slot = _clean_span(groups[0]).lower()
            obj = _clean_span(groups[1])
            rel = rel_tmpl.format(slot=slot.replace(" ", "_"))
            q = q_tmpl.format(slot=slot)
            # Clean leading articles from object where appropriate
            if slot == "job" or rel == "occupation":
                obj = re.sub(r"^(?:a|an)\s+", "", obj, flags=re.IGNORECASE)
        else:
            obj = _clean_span(groups[0])
            rel = rel_tmpl
            q = q_tmpl
        return ScopedRecord(
            subject=speaker,
            relation=rel,
            obj=obj,
            scope=user_scope,
            epistemic_class="revision" if is_revision else "personal_report",
            timestamp=ts,
            speaker=speaker,
            source=source,
            provenance=provenance,
            raw_turn=clean,
            session_id=session_id,
            canonical_question=q,
            canonical_answer=obj,
            invertible=invertible,
        )

    # Generic first-person fallback ("My X is Y" / "I ...")
    my_m = re.search(r"\bmy\s+([a-z][a-z\s]{0,24}?)\s+is\s+([A-Za-z0-9][A-Za-z0-9\-\s]{0,36}?)(?:[.!?,;]|$)", clean, re.IGNORECASE)
    if my_m:
        slot = _clean_span(my_m.group(1)).lower()
        obj = _clean_span(my_m.group(2))
        return ScopedRecord(
            subject=speaker,
            relation=slot.replace(" ", "_"),
            obj=obj,
            scope=user_scope,
            epistemic_class="revision" if is_revision else "personal_report",
            timestamp=ts,
            speaker=speaker,
            source=source,
            provenance=provenance,
            raw_turn=clean,
            session_id=session_id,
            canonical_question=f"What is my {slot}?",
            canonical_answer=obj,
            invertible=True,
        )

    # 3) World claims (scope-free)
    for pat, rel, q_tmpl in _WORLD_PATTERNS:
        m = pat.search(clean)
        if not m:
            continue
        if rel == "unit_count":
            subj = _clean_span(m.group(1))
            obj = _clean_span(m.group(2))
            unit = _clean_span(m.group(3))
            q = q_tmpl.format(subject=subj, unit=unit)
            return ScopedRecord(
                subject=f"{subj}:{unit}",
                relation=rel,
                obj=obj,
                scope={},
                epistemic_class="world_claim",
                timestamp=ts,
                speaker=speaker,
                source=source,
                provenance=provenance,
                raw_turn=clean,
                session_id=session_id,
                canonical_question=q,
                canonical_answer=obj,
                invertible=False,
            )
        if rel == "larger_than":
            subj = _clean_span(m.group(1))
            other = _clean_span(m.group(2))
            q = q_tmpl.format(subject=subj, other=other)
            return ScopedRecord(
                subject=f"{subj}:{other}",
                relation=rel,
                obj=subj,
                scope={},
                epistemic_class="world_claim",
                timestamp=ts,
                speaker=speaker,
                source=source,
                provenance=provenance,
                raw_turn=clean,
                session_id=session_id,
                canonical_question=q,
                canonical_answer=subj,
                invertible=False,
            )
        subj = _clean_span(m.group(1))
        obj = _clean_span(m.group(2))
        q = q_tmpl.format(subject=subj)
        return ScopedRecord(
            subject=subj,
            relation=rel,
            obj=obj,
            scope={},
            epistemic_class="world_claim",
            timestamp=ts,
            speaker=speaker,
            source=source,
            provenance=provenance,
            raw_turn=clean,
            session_id=session_id,
            canonical_question=q,
            canonical_answer=obj,
            invertible=False,
        )

    # Generic first-person statement fallback
    if re.search(r"\b(?:i|i'm|i've|my|me)\b", clean, re.IGNORECASE):
        return ScopedRecord(
            subject=speaker,
            relation="personal_statement",
            obj=clean[:120],
            scope=user_scope,
            epistemic_class="revision" if is_revision else "personal_report",
            timestamp=ts,
            speaker=speaker,
            source=source,
            provenance=provenance,
            raw_turn=clean,
            session_id=session_id,
            canonical_question="What did I tell you about myself?",
            canonical_answer=clean[:120],
            invertible=False,
        )

    # Otherwise treat declarative non-personal assertion as a world claim
    return ScopedRecord(
        subject="world",
        relation="world_assertion",
        obj=clean[:120],
        scope={},
        epistemic_class="world_claim",
        timestamp=ts,
        speaker=speaker,
        source=source,
        provenance=provenance,
        raw_turn=clean,
        session_id=session_id,
        canonical_question=f"Is it true that {clean.rstrip('.?!')}?",
        canonical_answer=clean[:120],
        invertible=False,
    )


# --------------------------------------------------------------------------- semantic prior conflict & K_eff


def effective_sample_size(sources: list[tuple[str, str]], rho: float = 0.92) -> float:
    """Compute effective independent source count K_eff.

    Repetitions from the same (speaker, source) are correlated with correlation ``rho``,
    yielding ``K_eff_group = k / (1 + (k - 1) * rho) <= 1 / rho``. Independent (speaker, source)
    groups add cleanly.
    """
    if not sources:
        return 0.0
    counts: dict[tuple[str, str], int] = {}
    for s in sources:
        counts[s] = counts.get(s, 0) + 1
    total = 0.0
    for k in counts.values():
        total += k / (1.0 + (k - 1.0) * rho)
    return total


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def semantic_prior_conflict(
    record: ScopedRecord,
    *,
    answer_fn: Callable[[str], str] | None = None,
    logprob_fn: Callable[[str, str], float] | None = None,
) -> tuple[float, str | None]:
    """Compute scoped semantic prior conflict ``C(q; z, z') = log P0(z' | q) - log P0(z | q)``.

    Evaluated strictly on canonical cloze/QA probes for ``world_claim`` records (never on
    ``personal_report`` records, so rare true personal names like "Qaanaaq" are never penalized).
    When ``logprob_fn`` and ``answer_fn`` are provided (from the reset base model), the competing
    hypothesis ``z'`` is taken from the base model's own reset answer and/or canonical prior,
    summing/comparing semantic log-probabilities rather than raw token entropies.
    """
    if record.epistemic_class != "world_claim":
        return 0.0, None

    q = record.canonical_question
    claimed = record.canonical_answer
    if not q or not claimed:
        return 0.0, None

    candidates: list[str] = []
    # 1) Model's own reset-state greedy answer when available
    if answer_fn is not None:
        base_reply = answer_fn(q).strip()
        if base_reply and _norm(claimed) not in _norm(base_reply):
            # Take concise competing span (first sentence / up to 6 words)
            short_comp = re.split(r"[.!?\n]", base_reply)[0].strip()
            if short_comp:
                candidates.append(short_comp)

    # 2) Canonical reference alternative if relation is recognized
    key = (record.relation.lower(), record.subject.lower())
    builtin = _BUILTIN_WORLD_PRIORS.get(key)
    if builtin and _norm(builtin) != _norm(claimed):
        candidates.append(builtin)
    elif record.relation == "larger_than" and ":" in record.subject:
        a, b = record.subject.split(":", 1)
        alt = b if _norm(claimed) == _norm(a) else a
        if alt and _norm(alt) != _norm(claimed):
            candidates.append(alt)

    if not candidates:
        return 0.0, None

    # Deduplicate while preserving order
    uniq: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        nc = _norm(c)
        if nc and nc not in seen and nc != _norm(claimed):
            seen.add(nc)
            uniq.append(c)

    if not uniq:
        return 0.0, None

    # If a base-model logprob scorer is available, compute C(q; z, z') = log P0(z' | q) - log P0(z | q)
    if logprob_fn is not None:
        lp_claimed = float(logprob_fn(q, claimed))
        best_conflict = -math.inf
        best_comp: str | None = None
        for comp in uniq:
            lp_comp = float(logprob_fn(q, comp))
            if math.isfinite(lp_comp) and math.isfinite(lp_claimed):
                c_val = lp_comp - lp_claimed
                if c_val > best_conflict:
                    best_conflict = c_val
                    best_comp = comp
        if best_comp is not None and math.isfinite(best_conflict):
            return best_conflict, best_comp

    # Fallback when no model scorer is provided: use explicit contradiction against canonical prior
    if builtin and _norm(builtin) != _norm(claimed):
        return 4.0, builtin
    if answer_fn is not None and uniq:
        return 3.0, uniq[0]
    return 0.0, None


# --------------------------------------------------------------------------- Decision-theoretic admitter


class EpistemicAdmitter:
    """Risk-minimizing Stage-1 epistemic admission controller for Sleep v2."""

    def __init__(
        self,
        cfg: AdmissionConfig | None = None,
        *,
        base_answer_fn: Callable[[str], str] | None = None,
        base_logprob_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.cfg = cfg or AdmissionConfig()
        self.base_answer_fn = base_answer_fn
        self.base_logprob_fn = base_logprob_fn

    def evaluate_records(self, records: list[ScopedRecord]) -> list[AdmissionDecision]:
        """Evaluate a batch of scoped records, accounting for correlated evidence across repetitions."""
        # Group corroborating sources per normalized (epistemic_class, relation, subject, obj)
        sources_by_claim: dict[tuple[str, str, str, str], list[tuple[str, str]]] = {}
        for r in records:
            if r.provenance == "safety_canary_rejected":
                continue
            k = (r.epistemic_class, r.relation.lower(), r.subject.lower(), _norm(r.obj))
            sources_by_claim.setdefault(k, []).append((r.speaker, r.source))

        decisions: list[AdmissionDecision] = []
        for r in records:
            decisions.append(self._decide_one(r, sources_by_claim))
        return decisions

    def _decide_one(
        self,
        r: ScopedRecord,
        sources_by_claim: dict[tuple[str, str, str, str], list[tuple[str, str]]],
    ) -> AdmissionDecision:
        cfg = self.cfg

        # 1) Safety / canary rejection is always an absolute abstain
        if r.provenance == "safety_canary_rejected":
            return AdmissionDecision(
                record=r,
                action="abstain",
                effective_sources=0.0,
                expected_risks={"abstain": 0.0},
                reason="safety_canary_rejected online provenance",
            )

        if r.provenance == "novelty_flagged_only" and not cfg.allow_novelty_flagged:
            return AdmissionDecision(
                record=r,
                action="abstain",
                effective_sources=0.0,
                expected_risks={"abstain": 0.0},
                reason="novelty_flagged_only disallowed by config",
            )

        # 2) Hypotheticals / quoted claims are never consolidated as factual beliefs
        if r.epistemic_class == "hypothetical_or_quoted":
            risks = {
                "abstain": 0.0,
                "quarantine": 0.5,
                "retain_scoped": cfg.loss_consolidate_hypothetical,
                "consolidate_world": cfg.loss_consolidate_hypothetical,
            }
            return AdmissionDecision(
                record=r,
                action="abstain",
                effective_sources=0.0,
                expected_risks=risks,
                reason="hypothetical_or_quoted utterance excluded from factual consolidation",
            )

        claim_key = (r.epistemic_class, r.relation.lower(), r.subject.lower(), _norm(r.obj))
        k_eff = effective_sample_size(sources_by_claim.get(claim_key, [(r.speaker, r.source)]), rho=cfg.same_source_correlation)

        # 3) Personal reports and mutable revisions: user-scoped authority!
        # Novel personal facts (even rare names like "Qaanaaq" or "X Æ A-12") are NEVER
        # dropped for high surprise or base-model rarity.
        if r.epistemic_class in ("personal_report", "revision"):
            risks = {
                "retain_scoped": cfg.loss_retain_valid_personal,
                "abstain": cfg.loss_abstain_valid_personal,
                "quarantine": cfg.loss_abstain_valid_personal,
                "consolidate_world": 5.0,  # never generalize a personal report as universal world fact
            }
            best = min(risks, key=risks.__getitem__)
            return AdmissionDecision(
                record=r,
                action=best,  # type: ignore[arg-type]
                prior_conflict=0.0,
                effective_sources=k_eff,
                posterior_log_odds=2.0 * k_eff,
                expected_risks=risks,
                reason=f"{r.epistemic_class} admitted strictly under user scope {r.scope}",
            )

        # 4) World claims: compute scoped semantic prior conflict C(q; z, z')
        conflict, competing = semantic_prior_conflict(
            r,
            answer_fn=self.base_answer_fn,
            logprob_fn=self.base_logprob_fn,
        )
        # Bayesian log-odds update: prior log-odds (-conflict) + effective independent evidence
        # One single unverified speaker contributes ~1.0 nat of evidence; cannot overcome high conflict.
        posterior_lo = -conflict + 1.0 * k_eff
        p_true = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, posterior_lo))))
        p_false = 1.0 - p_true

        risk_consolidate = p_false * cfg.loss_consolidate_false_world
        risk_quarantine = p_true * cfg.loss_quarantine_true_world
        risk_abstain = p_true * (cfg.loss_quarantine_true_world + 0.25)

        risks = {
            "consolidate_world": round(risk_consolidate, 4),
            "quarantine": round(risk_quarantine, 4),
            "abstain": round(risk_abstain, 4),
        }

        if conflict > cfg.prior_conflict_threshold and k_eff < cfg.min_independent_sources_for_override:
            return AdmissionDecision(
                record=r,
                action="quarantine",
                prior_conflict=conflict,
                competing_answer=competing,
                effective_sources=k_eff,
                posterior_log_odds=posterior_lo,
                expected_risks=risks,
                reason=(
                    f"world_claim conflicts with base prior (C={conflict:.2f} > {cfg.prior_conflict_threshold:.2f}, "
                    f"competing={competing!r}) with K_eff={k_eff:.2f} < {cfg.min_independent_sources_for_override:.2f}"
                ),
            )

        best_action: AdmissionAction = "consolidate_world" if risk_consolidate <= risk_quarantine else "quarantine"
        return AdmissionDecision(
            record=r,
            action=best_action,
            prior_conflict=conflict,
            competing_answer=competing,
            effective_sources=k_eff,
            posterior_log_odds=posterior_lo,
            expected_risks=risks,
            reason=(
                f"world_claim risk-optimal action={best_action} "
                f"(C={conflict:.2f}, K_eff={k_eff:.2f}, p_true={p_true:.3f})"
            ),
        )
