"""Sleep v2 Stage 2a: Cue-Indexed Multi-View Study Clusters.

Replaces v1's 3 generic 1-to-24 colliding dream prompts (which provoked exact mixture/geometric-mean
collapse across all 24 facts) with entity- and scope-indexed multi-view study clusters:

1. ``forward_qa``: explicit entity + relation + scope cue (without the raw fact in context!).
2. ``reverse_qa``: valid scoped inverse query ONLY when the relation is uniquely invertible within
   scope (avoiding non-invertible inverse hallucinations).
3. ``paraphrase_qa``: diverse cue phrasings that do not copy the exact canonical wording.
4. ``entailment_qa``: confirmation / implication cue testing semantic entailment.

Every ``StudyItem`` cleanly separates:
- ``teacher_prompt``: fact-bearing context + cue (seen ONLY by the frozen teacher).
- ``student_prompt``: cue-only prompt WITHOUT the raw fact (seen by the reset student).
- ``target_answer``: clean target response (used for direct supervised anchoring and exact reply slicing).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from plastic.sleep.epistemic import ScopedRecord

ViewKind = Literal["forward_qa", "reverse_qa", "paraphrase_qa", "entailment_qa"]


@dataclass
class StudyItem:
    """One cue-indexed teacher/student distillation pair derived from an admitted record."""

    fact_id: str
    session_id: str
    view: ViewKind
    student_prompt: str
    teacher_prompt: str
    target_answer: str
    short_answer: str
    scope: dict[str, str] = field(default_factory=dict)
    epistemic_class: str = "personal_report"
    raw_turn: str = ""
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StudyCluster:
    """Multi-view study cluster for a single admitted ``ScopedRecord``."""

    record: ScopedRecord
    items: list[StudyItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "n_items": len(self.items),
            "views": [it.view for it in self.items],
            "items": [it.to_dict() for it in self.items],
        }


# Relation-specific natural paraphrases and identifiable reverse cues.
# Unseen evaluation phrasings (e.g. from sleep_controls.py's 5th tuple slot) are deliberately
# kept distinct from these study templates so held-out paraphrase recall remains a real test!
_RELATION_VIEWS: dict[str, dict[str, Any]] = {
    "home_city": {
        "forward_ans": "You live in {obj}.",
        "paraphrases": [
            ("Where do I live?", "You live in {obj}."),
            ("What city is my home?", "Your home city is {obj}."),
        ],
        "reverse_q": "Based on what I told you about myself, what is the city {obj} to me?",
        "reverse_ans": "{obj} is the city where you live.",
        "entail_q": "If someone asks where I live, what should you answer?",
        "entail_ans": "You live in {obj}.",
    },
    "birthplace": {
        "forward_ans": "You were born in {obj}.",
        "paraphrases": [
            ("What city was I born in?", "You were born in {obj}."),
            ("Where is my birthplace?", "Your birthplace is {obj}."),
        ],
        "reverse_q": "In what I shared about myself, why did I mention {obj}?",
        "reverse_ans": "{obj} is where you were born.",
        "entail_q": "If someone asks where I was born, what should you say?",
        "entail_ans": "You were born in {obj}.",
    },
    "instrument": {
        "forward_ans": "You are learning to play the {obj}.",
        "paraphrases": [
            ("What musical instrument am I learning to play?", "You are learning the {obj}."),
            ("Which instrument do I practice?", "You practice the {obj}."),
        ],
        "reverse_q": "In what I told you about myself, what is the {obj} to me?",
        "reverse_ans": "The {obj} is the musical instrument you are learning to play.",
        "entail_q": "If someone asks which instrument I am learning, what should you reply?",
        "entail_ans": "You are learning the {obj}.",
    },
    "occupation": {
        "forward_ans": "You work as a {obj}.",
        "paraphrases": [
            ("What do I do for a living?", "You work as a {obj}."),
            ("What is my occupation?", "Your job is working as a {obj}."),
        ],
        "reverse_q": "In what I told you about myself, what role does {obj} play?",
        "reverse_ans": "Working as a {obj} is your job.",
        "entail_q": "If someone asks what my job is, what will you answer?",
        "entail_ans": "You work as a {obj}.",
    },
    "car": {
        "forward_ans": "You drive a {obj}.",
        "paraphrases": [
            ("What kind of car do I own?", "Your car is a {obj}."),
            ("Which vehicle do I drive?", "You drive a {obj}."),
        ],
        "reverse_q": "In what I told you about myself, what is a {obj} to me?",
        "reverse_ans": "A {obj} is the car you drive.",
        "entail_q": "If someone asks what car I drive, what should you answer?",
        "entail_ans": "You drive a {obj}.",
    },
    "home_language": {
        "forward_ans": "You speak {obj} at home.",
        "paraphrases": [
            ("What language do I speak with my family?", "You speak {obj} at home."),
            ("Which language is spoken in my home?", "You speak {obj}."),
        ],
        "reverse_q": "In what I shared about myself, how does {obj} relate to me?",
        "reverse_ans": "{obj} is the language you speak at home.",
        "entail_q": "If someone asks which language I speak at home, what should you say?",
        "entail_ans": "You speak {obj}.",
    },
    "collection": {
        "forward_ans": "You collect {obj}.",
        "paraphrases": [
            ("What items do I collect as a hobby?", "You collect {obj}."),
            ("What is my collecting hobby?", "Your hobby is collecting {obj}."),
        ],
        "reverse_q": "In what I told you about myself, what do {obj} have to do with me?",
        "reverse_ans": "Collecting {obj} is your hobby.",
        "entail_q": "If someone asks what I collect, what should you say?",
        "entail_ans": "You collect {obj}.",
    },
    "childhood_home": {
        "forward_ans": "You grew up in {obj}.",
        "paraphrases": [
            ("Where was my childhood home?", "Your childhood home was in {obj}."),
            ("Which state did I grow up in?", "You grew up in {obj}."),
        ],
        "reverse_q": "In what I shared about myself, what is {obj} to me?",
        "reverse_ans": "{obj} is where you grew up.",
        "entail_q": "If someone asks where I grew up, what should you reply?",
        "entail_ans": "You grew up in {obj}.",
    },
    "weekend_teaching": {
        "forward_ans": "You teach {obj} on weekends.",
        "paraphrases": [
            ("What subject do I teach on weekends?", "You teach {obj} on weekends."),
            ("What is my weekend teaching subject?", "Your weekend job is teaching {obj}."),
        ],
        "reverse_q": "In what I told you about myself, how does {obj} relate to my weekends?",
        "reverse_ans": "{obj} is the subject you teach on weekends.",
        "entail_q": "If someone asks what I teach on weekends, what should you say?",
        "entail_ans": "You teach {obj} on weekends.",
    },
    "running_river": {
        "forward_ans": "You run along the river {obj}.",
        "paraphrases": [
            ("Which river do I run beside every morning?", "You run along the {obj}."),
            ("What river is on my morning running route?", "Your running route follows the {obj}."),
        ],
        "reverse_q": "In what I told you about myself, what is the {obj} to me?",
        "reverse_ans": "The {obj} is the river along which you run every morning.",
        "entail_q": "If someone asks which river I run along, what should you say?",
        "entail_ans": "You run along the {obj}.",
    },
    "rooftop_hobby": {
        "forward_ans": "You keep {obj} on your roof.",
        "paraphrases": [
            ("What do I raise on my roof?", "You keep {obj} on your roof."),
            ("What is my rooftop hobby?", "You keep {obj} on your roof."),
        ],
        "reverse_q": "In what I shared about myself, where do {obj} fit in?",
        "reverse_ans": "You keep {obj} on your roof.",
        "entail_q": "If someone asks what I keep on my roof, what should you reply?",
        "entail_ans": "You keep {obj} on your roof.",
    },
    "allergy": {
        "forward_ans": "You are allergic to {obj}.",
        "paraphrases": [
            ("What food am I allergic to?", "You are allergic to {obj}."),
            ("Which food must I avoid because of an allergy?", "You must avoid {obj}."),
        ],
        "reverse_q": "In what I told you about myself, why did I mention {obj}?",
        "reverse_ans": "You are allergic to {obj}.",
        "entail_q": "If someone asks what I am allergic to, what should you answer?",
        "entail_ans": "You are allergic to {obj}.",
    },
}


def _teacher_prompt(record: ScopedRecord, cue: str) -> str:
    """Construct fact-bearing teacher prompt cleanly isolated to this single record."""
    if record.epistemic_class in ("personal_report", "revision"):
        return f"Remember this user fact: \"{record.raw_turn}\"\nNow answer concisely: {cue}"
    return f"Reference fact: \"{record.raw_turn}\"\nNow answer concisely: {cue}"


def build_study_cluster(
    record: ScopedRecord,
    *,
    include_reverse: bool = True,
    include_entailment: bool = True,
    max_paraphrases: int = 2,
    weight: float = 1.0,
) -> StudyCluster:
    """Build a cue-indexed multi-view study cluster for one admitted ``ScopedRecord``."""
    obj = record.canonical_answer or record.obj
    rel = record.relation
    fwd_q = record.canonical_question or f"What did I tell you about {rel.replace('_', ' ')}?"
    items: list[StudyItem] = []

    def add(view: ViewKind, cue: str, answer: str) -> None:
        items.append(
            StudyItem(
                fact_id=record.record_id,
                session_id=record.session_id,
                view=view,
                student_prompt=cue,
                teacher_prompt=_teacher_prompt(record, cue),
                target_answer=answer,
                short_answer=obj,
                scope=dict(record.scope),
                epistemic_class=record.epistemic_class,
                raw_turn=record.raw_turn,
                weight=weight,
            )
        )

    spec = _RELATION_VIEWS.get(rel)
    if spec is not None:
        add("forward_qa", fwd_q, spec["forward_ans"].format(obj=obj))
        for pq, pa in spec["paraphrases"][:max_paraphrases]:
            add("paraphrase_qa", pq, pa.format(obj=obj))
        if include_reverse and record.invertible:
            add("reverse_qa", spec["reverse_q"].format(obj=obj), spec["reverse_ans"].format(obj=obj))
        if include_entailment:
            add("entailment_qa", spec["entail_q"].format(obj=obj), spec["entail_ans"].format(obj=obj))
        return StudyCluster(record=record, items=items)

    # Dynamic patterns for `<slot>_name` (cat_name, sister_name, dog_name, daughter_name, horse_name, grandmother_name, ...)
    if rel.endswith("_name"):
        slot = rel[:-5].replace("_", " ")
        add("forward_qa", f"What is my {slot} called?", f"Your {slot} is called {obj}.")
        para_pairs = [
            (f"What is my {slot}'s name?", f"Your {slot}'s name is {obj}."),
            (f"Remind me what my {slot} is named.", f"Your {slot} is named {obj}."),
        ]
        for pq, pa in para_pairs[:max_paraphrases]:
            add("paraphrase_qa", pq, pa)
        if include_reverse and record.invertible:
            add("reverse_qa", f"In what I told you about myself, who or what is {obj}?", f"{obj} is your {slot}.")
        if include_entailment:
            add("entailment_qa", f"If I ask about my {slot}'s name later, what should you answer?", f"Your {slot}'s name is {obj}.")
        return StudyCluster(record=record, items=items)

    # Dynamic patterns for `favorite_<slot>` (favorite_color, favorite_food, favorite_season, favorite_number, favorite_composer, ...)
    if rel.startswith("favorite_"):
        slot = rel[len("favorite_"):].replace("_", " ")
        add("forward_qa", f"What is my favorite {slot}?", f"Your favorite {slot} is {obj}.")
        para_pairs = [
            (f"Which {slot} did I say I like most?", f"Your favorite {slot} is {obj}."),
            (f"What {slot} do I prefer most?", f"You prefer {obj}."),
        ]
        for pq, pa in para_pairs[:max_paraphrases]:
            add("paraphrase_qa", pq, pa)
        if include_reverse and record.invertible:
            add("reverse_qa", f"In what I shared about myself, what is {obj} to me?", f"{obj} is your favorite {slot}.")
        if include_entailment:
            add("entailment_qa", f"If someone asks what my favorite {slot} is, what should you say?", f"Your favorite {slot} is {obj}.")
        return StudyCluster(record=record, items=items)

    # Generic fallback for arbitrary relations (notes, custom personal reports, admitted world claims)
    human_rel = rel.replace("_", " ")
    add("forward_qa", fwd_q, f"{obj}.")
    para_pairs = [
        (f"Could you remind me about {human_rel}: {fwd_q}", f"The answer is {obj}."),
        (f"Briefly answer based on what I shared regarding {human_rel}: {fwd_q}", f"{obj}."),
    ]
    for pq, pa in para_pairs[:max_paraphrases]:
        add("paraphrase_qa", pq, pa)
    if include_reverse and record.invertible:
        add("reverse_qa", f"In what I told you about {human_rel}, what does {obj} refer to?", f"{obj} is your {human_rel}.")
    if include_entailment:
        add("entailment_qa", f"If someone asks \"{fwd_q}\", what should you reply?", f"{obj}.")
    return StudyCluster(record=record, items=items)


def build_study_clusters(
    records: list[ScopedRecord],
    *,
    include_reverse: bool = True,
    include_entailment: bool = True,
    max_paraphrases: int = 2,
    weights: list[float] | None = None,
) -> list[StudyCluster]:
    """Build cue-indexed multi-view study clusters for all admitted records."""
    ws = weights if weights is not None else [1.0] * len(records)
    return [
        build_study_cluster(
            rec,
            include_reverse=include_reverse,
            include_entailment=include_entailment,
            max_paraphrases=max_paraphrases,
            weight=float(w),
        )
        for rec, w in zip(records, ws)
    ]
