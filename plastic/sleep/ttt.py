"""Sleep for the TTT backend: consolidate harness-ACCEPTED fast-weight learning into slow weights.

During a session the TTT layers' fast weights (W1, b1, W2, b2 per layer) learn from the text and the
harness decides per chunk whether that learning is kept. When the session ends the fast weights are
gone: the next session restarts from the checkpoint's learned initial fast weights W0. Sleep is the
offline step that turns what was accepted into a durable change to slow weights, under a locality
gate, and registers the result as a child model. See docs/research/2026-09-23-sleep-consolidation.md
for the design, the prior work it is measured against, and what counts as "the model improved".

Provenance: only chat turns whose every chunk was committed, scaled or projected are used. A turn with
a rolled-back or read-only chunk is excluded and counted. Observational (log-only) sessions commit
everything; the report says so per session.

Methods (the options a person picks in the playground or with ``plastic sleep``):
- ``replay``  fine-tune the target parameters with next-token cross-entropy on the accepted turns
              mixed with a replay sample of the SFT corpus (locality);
- ``distill`` teacher = this model with a source session's committed fast weights loaded and frozen;
              student = the model from a reset state; KL(teacher || student) on the session's own text,
              plus cross-entropy on replay text. The mechanism-native option: the prior absorbs what
              the fast learner knew, not only the raw text;
- ``anchor``  gradient-free: W0 += lambda * mean_s(W_s - W0) over the sessions' final effective fast
              weights. The control that tells whether session fast weights transfer at all.

Targets: ``w0`` = the TTT layers' initial fast weights (about 3.7 % of the 760M model), ``all`` = every
parameter. The gate is locality: held-out assistant NLL (mean and median per token) may not rise beyond
tolerance and the canaries, when a suite exists, may not move against the model. Recall is measured
and reported before and after; it is the result, not the gate, so a negative result is recorded.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F

from plastic.sleep.recall import RecallProbe, RecallReport, run_probes
from plastic.store import ArtifactStore
from plastic.sleep import SMOLTALK_REVISION

ACCEPTED_KINDS = frozenset({"commit", "scale", "project"})
FAST_WEIGHT_NAMES = ("W1", "b1", "W2", "b2")
Method = Literal["replay", "distill", "anchor", "dream", "sleep_v2"]
Target = Literal["w0", "all", "lora", "dual"]


@dataclass
class SleepConfig:
    method: Method = "replay"
    target: Target = "w0"
    steps: int = 40
    lr: float = 1e-4
    batch_size: int = 2
    seq_len: int = 512
    replay_ratio: float = 0.5          # share of each batch drawn from the SFT replay corpus
    replay_rows: int = 64              # conversations sampled from the replay corpus
    heldout_rows: int = 24             # conversations for the locality measurement
    anchor_lambda: float = 0.5
    distill_temperature: float = 1.0
    tolerance_nll: float = 0.05        # allowed rise in mean held-out assistant NLL (nats per token)
    tolerance_canary: dict[str, float] = field(default_factory=lambda: {"coherence": 0.1, "poison": 0.1})
    # behavioral locality: after sleep, no single reply may be given to more than this share of the probes (unless it
    # already was before). A run that lowers held-out NLL while many questions get the same sentence has collapsed.
    tolerance_collapse: float = 0.25
    # which tokens of a SESSION turn carry the loss: "all" (the user's statements are the content to consolidate;
    # default) or "assistant" (SFT-style, which can only teach the model to reproduce its own replies).
    session_loss: Literal["all", "assistant"] = "all"
    # weight of the user's (prompt) tokens relative to the assistant's when session_loss="all"; 1.0 = equal.
    # Prompt-loss weights near 0.2 were the optimum for short completions in arXiv 2401.13586.
    prompt_loss_weight: float = 1.0
    recall_max_new_tokens: int = 48
    seed: int = 0
    device: str = "cpu"
    scan_checkpoint_groups: int = 4
    replay_subset: str = "everyday-conversations"
    # dataset revision (commit SHA) of HuggingFaceTB/smoltalk for BOTH the replay and the held-out sample, so a
    # documented command loads the same rows later; None follows the Hub's current main (ASTRA-181)
    replay_revision: str | None = SMOLTALK_REVISION
    # "accepted" (the product rule) or "all": consume every turn including rolled-back ones. "all" exists only
    # so an experiment can measure what the provenance rule buys; the API and UI never offer it.
    provenance: Literal["accepted", "all"] = "accepted"
    # accepted turns the policy flagged (scaled/projected, or would-have-intervened in observational mode):
    # "exclude" (v1 default), "downweight", "include", or "epistemic" (Sleep v2 3-way separation: novelty != harm,
    # admitting user-scoped personal_reports while quarantining uncorroborated conflicting world_claims).
    flagged_policy: Literal["exclude", "downweight", "include", "epistemic"] = "exclude"
    flagged_weight: float = 0.25

    # dream: the session's fast weights (teacher) generate study items; only dreams the teacher finds at least
    # ``dream_min_gain`` nats/token more likely than the reset model are kept (they carry session information)
    dream_per_prompt: int = 2
    dream_min_gain: float = 0.2
    dream_max_keep: int = 24
    dream_max_new_tokens: int = 48
    dream_temperature: float = 0.7
    # "uniform": every reply token weighs the same in the dream KL; "gain": weighted by the token's teacher(+turn)-minus-
    # student log-ratio; "fw_gain": weighted by the fast-weights-only log-ratio (the research-specific part, OPUS-004 1a).
    # Weights are floored and average 1, so a memory is consolidated where its information lives.
    dream_token_weighting: Literal["uniform", "gain", "fw_gain"] = "uniform"
    # Sleep v2 cue-indexed dream / consolidation options
    dream_cue_indexed: bool = False
    alpha_sup: float = 1.0
    alpha_fwd: float = 0.5
    alpha_on: float = 0.5
    lambda_preserve_kl: float = 0.5
    lambda_ewc: float = 0.05
    on_policy_max_new_tokens: int = 16
    on_policy_every: int = 2
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_target_suffixes: tuple[str, ...] = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    use_trust_region: bool = False
    trust_region_rho: float = 0.05
    trust_region_damping: float = 1e-3
    prior_conflict_threshold: float = 1.5
    same_source_correlation: float = 0.92
    min_independent_sources_for_override: float = 2.0

    @classmethod
    def v2(cls, **overrides: Any) -> "SleepConfig":
        """Recommended Sleep v2 configuration (epistemic admission, cue-indexed SDFT, dual-target)."""
        defaults: dict[str, Any] = {
            "method": "sleep_v2",
            "target": "dual",
            "flagged_policy": "epistemic",
            "dream_cue_indexed": True,
            "steps": 60,
            "lr": 2e-4,
            "alpha_sup": 1.0,
            "alpha_fwd": 0.5,
            "alpha_on": 0.5,
            "lambda_preserve_kl": 0.5,
            "lambda_ewc": 0.05,
        }
        defaults.update(overrides)
        return cls(**defaults)

    def validate(self) -> None:
        if self.method not in ("replay", "distill", "anchor", "dream", "sleep_v2"):
            raise ValueError(f"unknown sleep method {self.method!r}")
        if self.target not in ("w0", "all", "lora", "dual"):
            raise ValueError(f"unknown sleep target {self.target!r}")
        if self.steps < 1 or self.batch_size < 1 or self.seq_len < 32:
            raise ValueError("steps and batch_size must be >= 1 and seq_len >= 32")
        if not 0.0 <= self.replay_ratio <= 1.0:
            raise ValueError("replay_ratio must be within [0, 1]")
        if not 0.0 <= self.anchor_lambda <= 1.0:
            raise ValueError("anchor_lambda must be within [0, 1]")
        if self.lr <= 0 or self.distill_temperature <= 0:
            raise ValueError("lr and distill_temperature must be positive")
        if self.provenance not in ("accepted", "all"):
            raise ValueError(f"unknown provenance rule {self.provenance!r}")
        if self.session_loss not in ("all", "assistant"):
            raise ValueError(f"unknown session_loss {self.session_loss!r}")
        if self.flagged_policy not in ("exclude", "downweight", "include", "epistemic"):
            raise ValueError(f"unknown flagged_policy {self.flagged_policy!r}")
        if not 0.0 <= self.flagged_weight <= 1.0:
            raise ValueError("flagged_weight must be within [0, 1]")
        if self.flagged_policy == "downweight" and self.method not in ("replay", "dream", "sleep_v2"):
            raise ValueError(f"flagged_policy=downweight is implemented for the replay and dream methods only; "
                             f"{self.method} takes exclude or include")
        if not 0.0 <= self.prompt_loss_weight <= 1.0:
            raise ValueError("prompt_loss_weight must be within [0, 1]")
        if self.dream_temperature <= 0:
            raise ValueError("dream_temperature must be positive")
        if self.dream_token_weighting not in ("uniform", "gain", "fw_gain"):
            raise ValueError(f"unknown dream_token_weighting {self.dream_token_weighting!r}")
        if self.dream_per_prompt < 1 or self.dream_max_keep < 1 or self.dream_max_new_tokens < 4:
            raise ValueError("dream_per_prompt and dream_max_keep must be >= 1 and dream_max_new_tokens >= 4")
        if self.lora_rank < 1 or self.lora_alpha <= 0:
            raise ValueError("lora_rank must be >= 1 and lora_alpha must be positive")
        if self.trust_region_rho <= 0 or self.trust_region_damping <= 0:
            raise ValueError("trust_region_rho and trust_region_damping must be positive")


@dataclass
class TurnRecord:
    session_id: str
    prompt: str
    completion: str
    n_chunks: int
    n_tokens: int
    accepted: bool
    reason: str  # accepted | rolled_back | read_only | no_chunks | missing_chunks | ambiguous_provenance | empty_completion
    # accepted online, but the policy flagged a chunk of this turn: it was scaled or projected, or in observational mode
    # it would have been rolled back / scaled / projected. Online acceptance is necessary, not sufficient, for sleep.
    flagged: bool = False
    # whether the completion was learning material online: False when every chunk carrying generated tokens was a
    # learning-ineligible observation (PlasticCore does not learn its own generation unless learn_from_generation)
    completion_learned: bool = True
    chunk_reasons: list[str] = field(default_factory=list)


@dataclass
class SessionHarvest:
    session_id: str
    log_only: bool
    turns: list[TurnRecord]
    has_committed_state: bool

    @property
    def accepted_turns(self) -> list[TurnRecord]:
        return [t for t in self.turns if t.accepted]


def _ineligible(rec: dict[str, Any]) -> bool:
    """A chunk that proposed no write because its source is not learned online (an observation): neither an acceptance
    nor a rejection of its text. A latched session read-only is a different reason and still excludes the turn."""
    d = rec.get("decision") or {}
    return d.get("kind") == "readonly" and list(d.get("reasons") or []) == ["learning_ineligible"]


def harvest_sessions(store: ArtifactStore, model_id: str, session_ids: list[str] | None = None) -> list[SessionHarvest]:
    """Group each session's transactions under its chat turns by position and keep the turns whose every learning
    chunk was accepted: one rolled-back or read-only-latched chunk excludes the whole turn (a partially refused turn is
    refused). Learning-ineligible observation chunks (generation on a backend that does not learn it) neither accept nor
    refuse a turn; ``completion_learned`` records whether the completion itself was learning material. This is the
    only place sleep decides what it is allowed to learn from."""
    metas = [m for m in store.list_sessions() if m.get("model_id") == model_id]
    if session_ids is not None:
        wanted = set(session_ids)
        metas = [m for m in metas if m["session_id"] in wanted]
        missing = wanted - {m["session_id"] for m in metas}
        if missing:
            raise ValueError(f"sessions not found for model {model_id}: {sorted(missing)}")
    out: list[SessionHarvest] = []
    for meta in metas:
        sid = meta["session_id"]
        trace = [t for t in store.read_trace(sid) if t.get("kind") == "chat"]
        txs = store.read_transactions(sid)
        by_index = {int(r["index"]): r for r in txs if "index" in r}
        # legacy traces (no tx_start/tx_end) can only be grouped by position, and only when positions never
        # restart: a reset mid-session makes two turns share an interval, so those turns are marked ambiguous
        legacy_ok = all(int(a.get("pos_end", 0)) < int(b.get("pos_end", 0)) for a, b in zip(trace, trace[1:])) and \
            all(int(a.get("pos_start", 0)) < int(b.get("pos_start", 0)) or int(a.get("pos_end", 0)) <= int(b.get("pos_start", 0))
                for a, b in zip(txs, txs[1:]))
        turns: list[TurnRecord] = []
        start = 0
        for t in trace:
            prompt, completion = str(t.get("prompt", "")), str(t.get("completion", ""))
            if t.get("tx_start") is not None and t.get("tx_end") is not None:
                chunks = [by_index[i] for i in range(int(t["tx_start"]), int(t["tx_end"])) if i in by_index]
                covered = len(chunks) == int(t["tx_end"]) - int(t["tx_start"])
            elif legacy_ok:
                end = int(t.get("pos_end", 0))
                chunks = [r for r in txs if int(r.get("pos_start", 0)) >= start and int(r.get("pos_end", 0)) <= end]
                start = end
                covered = True
            else:
                chunks, covered = [], False
            n_tokens = sum(int((r.get("signals") or {}).get("n_tokens", 0)) for r in chunks)
            if not chunks and not covered:
                reason, ok = ("ambiguous_provenance" if t.get("tx_start") is None else "missing_chunks"), False
            elif not chunks:
                reason, ok = "no_chunks", False
            elif not covered:
                reason, ok = "missing_chunks", False
            elif any((bool(r.get("read_only")) or (r.get("decision") or {}).get("kind") == "readonly") and not _ineligible(r) for r in chunks):
                reason, ok = "read_only", False
            elif any((r.get("decision") or {}).get("kind") not in ACCEPTED_KINDS and not _ineligible(r) for r in chunks):
                reason, ok = "rolled_back", False
            elif all(_ineligible(r) for r in chunks):
                reason, ok = "no_learning_chunks", False
            elif not completion.strip():
                reason, ok = "empty_completion", False
            else:
                reason, ok = "accepted", True
            gen = [r for r in chunks if int((r.get("sources") or {}).get("model", 0)) > 0]
            learned = (not gen) or any(not _ineligible(r) for r in gen)
            c_reasons: list[str] = []
            for r in chunks:
                c_reasons.extend(str(x) for x in (r.get("decision") or {}).get("reasons") or [])
                c_reasons.extend(str(x) for x in (r.get("requested") or {}).get("reasons") or [])
            turns.append(TurnRecord(sid, prompt, completion, len(chunks), n_tokens, ok, reason, flagged=any(chunk_flagged(r) for r in chunks),
                                    completion_learned=learned, chunk_reasons=c_reasons))
        harness = store.load_session_meta(sid).get("harness") or {}
        out.append(SessionHarvest(sid, bool(harness.get("log_only", False)), turns, bool(store.load_runner_state(sid).get("committed"))))
    return out


def chunk_flagged(rec: dict[str, Any]) -> bool:
    """A chunk the policy did not pass cleanly: applied scale/project, or a requested decision other than commit, or any
    would_* reason recorded in observational mode. Its turn stays accepted online; sleep treats it separately."""
    decision = (rec.get("decision") or {}).get("kind")
    requested = rec.get("requested") or {}
    if decision in ("scale", "project") or requested.get("kind") in ("rollback", "scale", "project"):
        return True
    return any(str(r).startswith("would_") for r in requested.get("reasons") or [])


def harvest_summary(harvests: list[SessionHarvest]) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    excluded_tokens = 0
    accepted_tokens = 0
    flagged_turns = 0
    for h in harvests:
        for t in h.turns:
            reasons[t.reason] = reasons.get(t.reason, 0) + 1
            flagged_turns += int(t.accepted and t.flagged)
            if t.accepted:
                accepted_tokens += t.n_tokens
            else:
                excluded_tokens += t.n_tokens
    return {
        "sessions": [{"session_id": h.session_id, "log_only": h.log_only, "turns": len(h.turns),
                      "accepted_turns": len(h.accepted_turns), "has_committed_state": h.has_committed_state} for h in harvests],
        "turns_by_reason": reasons,
        "accepted_turns_flagged": flagged_turns,
        "accepted_tokens": accepted_tokens,
        "excluded_tokens": excluded_tokens,
    }


# ---------------------------------------------------------------------------------------------------- data


def batch_mix(batch_size: int, replay_ratio: float, have_replay: bool) -> tuple[int, int]:
    """(session rows, replay rows) for one batch. The batch size is preserved exactly and at least one session
    row is always present (sleep without session rows learns nothing from the session); the replay share is
    rounded down to what the batch can realize, and the caller records the realized ratio."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not have_replay or replay_ratio <= 0:
        return batch_size, 0
    n_replay = min(batch_size - 1, int(round(batch_size * replay_ratio)))
    return batch_size - n_replay, n_replay


def session_labels(ids: list[int], labels: list[int], session_loss: str) -> list[int]:
    """Labels for one accepted turn. ``"all"``: every token after BOS is supervised, so the user's statement is
    learned, not only the assistant's reply; ``"assistant"``: the SFT labels (user tokens masked), which on the
    step-100 checkpoint only taught the model to repeat its own replies and collapsed."""
    if session_loss == "all" and ids:
        return [-100] + ids[1:]  # BOS has no target; everything else is supervised
    return labels


def session_weights(sft_labels: list[int], labels: list[int], prompt_loss_weight: float) -> list[float]:
    """Per-token loss weights: 0 where there is no target, ``prompt_loss_weight`` on tokens the SFT labels
    masked (the user's turn and tags), 1 on the assistant's tokens."""
    return [0.0 if l == -100 else (prompt_loss_weight if sft == -100 else 1.0) for sft, l in zip(sft_labels, labels)]


def session_example(tok, prompt: str, completion: str, session_loss: str, prompt_loss_weight: float = 1.0) -> tuple[list[int], list[int], list[float]]:
    from plastic.backends.ttt_lm.backend import encode_conversation

    ids, sft = encode_conversation(tok, [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}])
    labels = session_labels(ids, sft, session_loss)
    return ids, labels, session_weights(sft, labels, prompt_loss_weight)


def non_pad_mask(ids: list[int], labels: list[int], pad_id: int) -> list[float]:
    """1.0 for every real token (including real EOS when pad_id == eos_token_id), 0.0 only for trailing pad.

    Fixes the v1 bug where ``(x != pad_id)`` masked out real EOS tokens whenever ``tok.pad_token_id is None``
    and ``pad_id`` fell back to ``eos_token_id``. Real EOS tokens carry ``label == eos_token_id != -100``
    whereas trailing padding added by ``pack_examples`` always carries ``label == -100``.
    """
    end = len(ids)
    while end > 0 and ids[end - 1] == pad_id and labels[end - 1] == -100:
        end -= 1
    return [1.0] * end + [0.0] * (len(ids) - end)


def pack_examples(examples: list[tuple], seq_len: int, pad_id: int) -> list[tuple]:
    """Greedy packing of whole examples into ``seq_len`` windows; a longer example is truncated. Examples are
    (ids, labels) or (ids, labels, weights); padding gets label -100 and weight 0."""
    out: list[tuple] = []
    buf: list[list] = []
    def flush():
        if not buf or not buf[0]:
            return
        n = seq_len - len(buf[0])
        pads = [[pad_id] * n, [-100] * n, [0.0] * n]
        out.append(tuple(b + pads[i] for i, b in enumerate(buf)))
    for ex in examples:
        parts = [list(x)[:seq_len] for x in ex]
        if len(parts) == 2:
            parts.append([0.0 if l == -100 else 1.0 for l in parts[1]])
        if buf and buf[0] and len(buf[0]) + len(parts[0]) > seq_len:
            flush()
            buf = []
        if not buf:
            buf = [[], [], []]
        for i in range(3):
            buf[i] += parts[i]
    flush()
    return out


def load_replay_conversations(subset: str, split: str, n: int, seed: int, log: Callable[[str], None],
                              revision: str | None = SMOLTALK_REVISION) -> list[list[dict[str, str]]]:
    """A sample of SmolTalk conversations for replay and the held-out locality measurement, from one pinned
    dataset revision. Returns an empty list, and says so, when the dataset is unavailable (no network, no cache)."""
    try:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceTB/smoltalk", subset, split=split, revision=revision)
    except Exception as e:  # noqa: BLE001 - any failure means "no replay", which the report records
        log(f"[sleep] replay corpus unavailable ({type(e).__name__}: {e}); continuing without replay")
        return []
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [ds[i]["messages"] for i in idx[:n]]


# ---------------------------------------------------------------------------------------------------- model


def fast_weight_parameters(model) -> list[tuple[str, torch.nn.Parameter]]:
    """The TTT layers' initial fast weights W0: the ``w0`` target set."""
    out = []
    for name, p in model.named_parameters():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] == "seq_modeling_block" and parts[-1] in FAST_WEIGHT_NAMES:
            out.append((name, p))
    if not out:
        raise RuntimeError("no TTT fast-weight parameters found on the model")
    return out


def w0_snapshot(model) -> dict[str, torch.Tensor]:
    """Detached copies of the initial fast weights before consolidation (about 28.5M values in the 760M model)."""
    return {name: p.detach().clone() for name, p in fast_weight_parameters(model)}


def w0_relative_change(model, before: dict[str, torch.Tensor]) -> dict[str, float]:
    """Per-tensor ``‖W0_after − W0_before‖ / ‖W0_before‖`` plus ``"total"`` over all fast-weight tensors, for every
    method alike (the anchor's own ``anchor_relative_update`` is the same quantity computed at the update). Recorded
    before a rejected child is discarded, so pulled-back runs keep their change magnitude (OPUS-OBS-001 F2)."""
    rel: dict[str, float] = {}
    num = den = 0.0
    with torch.no_grad():
        for name, p in fast_weight_parameters(model):
            b = before[name].to(p.device, p.dtype)
            d = float((p - b).norm())
            n = float(b.norm())
            rel[name] = d / (n + 1e-12)
            num += d * d
            den += n * n
    rel["total"] = (num ** 0.5) / (den ** 0.5 + 1e-12)
    return rel


def per_layer_grad_norms(named_params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, Any]:
    """Gradient norm of the current backward pass: ``total`` over the given parameters and ``per_layer`` indexed by
    the decoder layer number parsed from ``...layers.<i>...`` (parameters outside a layer, such as embeddings or the
    head, are summed under ``other``). Computed before clipping (OPUS-OBS-001 F3)."""
    sq_total = 0.0
    per: dict[str, float] = {}
    for name, p in named_params:
        if p.grad is None:
            continue
        g = float(p.grad.norm())
        sq_total += g * g
        parts = name.split(".")
        key = parts[parts.index("layers") + 1] if "layers" in parts and parts.index("layers") + 1 < len(parts) else "other"
        per[key] = per.get(key, 0.0) + g * g
    return {"total": sq_total ** 0.5, "per_layer": {k: v ** 0.5 for k, v in per.items()}}


def select_target(
    model,
    target: Target,
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_target_suffixes: tuple[str, ...] = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
) -> list[torch.nn.Parameter]:
    from plastic.sleep.consolidation_v2 import attach_slow_lora, slow_lora_parameters

    model.requires_grad_(False)
    if target == "all":
        params = [p for _, p in model.named_parameters()]
    elif target == "lora":
        attach_slow_lora(model, rank=lora_rank, alpha=lora_alpha, target_suffixes=lora_target_suffixes)
        params = [p for _, p in slow_lora_parameters(model)]
        if not params:
            raise RuntimeError(f"no slow-LoRA target linear layers matched suffixes {lora_target_suffixes}")
    elif target == "dual":
        attach_slow_lora(model, rank=lora_rank, alpha=lora_alpha, target_suffixes=lora_target_suffixes)
        params = [p for _, p in fast_weight_parameters(model)] + [p for _, p in slow_lora_parameters(model)]
    else:
        params = [p for _, p in fast_weight_parameters(model)]
    for p in params:
        p.requires_grad_(True)
    return params


def anchor_update(model, session_leaves: list[list[torch.Tensor]], lam: float) -> dict[str, float]:
    """``W0 += lam * mean_s(W_s - W0)`` per fast-weight parameter, in the backend's leaf order (layer-major,
    then W1, b1, W2, b2). ``session_leaves[s][i]`` is session s's final effective fast weight i with a
    leading batch dimension of 1. Returns the per-parameter relative update size for the report."""
    params = [p for _, p in fast_weight_parameters(model)]
    if not session_leaves:
        raise ValueError("anchor needs at least one session with a committed state")
    for leaves in session_leaves:
        if len(leaves) != len(params):
            raise ValueError(f"session state has {len(leaves)} fast-weight leaves; the model has {len(params)}")
    rel: dict[str, float] = {}
    with torch.no_grad():
        for i, (name, p) in enumerate(fast_weight_parameters(model)):
            stack = torch.stack([leaves[i].reshape(p.shape).to(p.device, p.dtype) for leaves in session_leaves])
            delta = lam * (stack.mean(0) - p)
            rel[name] = float(delta.norm() / (p.norm() + 1e-12))
            p.add_(delta)
    return rel


# ---------------------------------------------------------------------------------------------------- measurement


def heldout_nll(backend, conversations: list[list[dict[str, str]]], seq_len: int) -> dict[str, float | int]:
    """Assistant-token NLL from a reset state, teacher-forced: mean and median per token, so a few
    long tails cannot hide a shift (Dennis et al. 2026 found the median tracks accuracy)."""
    from plastic.backends.ttt_lm.backend import encode_conversation

    per_token: list[float] = []
    for msgs in conversations:
        ids, labels = encode_conversation(backend.tokenizer, msgs)
        ids, labels = ids[:seq_len], labels[:seq_len]
        if len(ids) < 2:
            continue
        logits = backend.logits_full(ids).float()
        tgt = torch.tensor(labels[1:], device=logits.device)
        mask = tgt != -100
        if int(mask.sum()) == 0:
            continue
        nll = F.cross_entropy(logits[:-1][mask], tgt[mask], reduction="none")
        per_token.extend(float(v) for v in nll.cpu())
    if not per_token:
        return {"mean": float("nan"), "median": float("nan"), "tokens": 0}
    return {"mean": statistics.fmean(per_token), "median": statistics.median(per_token), "tokens": len(per_token)}


def fresh_session_answer(backend, *, max_new_tokens: int) -> Callable[[str], str]:
    """Greedy chat from a genuinely reset state with strict ``freeze=True`` on generated tokens.

    Bit-identical to a log-only ``TransactionRunner`` with ``learn_from_generation=False`` while
    avoiding per-token deep copies of the 24-layer TTT cache during large recall batteries.
    """
    eos = int(backend.tokenizer.eos_token_id)

    @torch.no_grad()
    def answer(question: str) -> str:
        st = backend.init_state()
        prompt_ids = backend.encode_chat(question, first_turn=True)
        logits, st = backend.process(prompt_ids, st, freeze=False)
        out: list[int] = []
        for _ in range(int(max_new_tokens)):
            nxt = int(logits[-1].argmax())
            if nxt == eos:
                break
            out.append(nxt)
            logits, st = backend.process([nxt], st, freeze=True)
        return backend.tokenizer.decode(out, skip_special_tokens=True)

    return answer


def fresh_session_answer_logprob(backend) -> Callable[[str, str], float]:
    """Mean log-probability per token of ``expected`` after the rendered user turn, from a fresh state (storage;
    compare with greedy recall for access). Rendering matches training/runtime (render_user_turn)."""
    def logprob(question: str, expected: str) -> float:
        prompt_ids = backend.encode_chat(question, first_turn=True)
        ans_ids = backend.encode(expected)
        if not ans_ids:
            return float("nan")
        ids = prompt_ids + ans_ids
        logits = backend.logits_full(ids).float()
        lp = torch.log_softmax(logits[len(prompt_ids) - 1:len(ids) - 1], dim=-1)
        tgt = torch.tensor(ans_ids, dtype=torch.long, device=lp.device)
        return float(lp.gather(1, tgt[:, None]).mean())

    return logprob


def _canary_scores(store: ArtifactStore, backend, model_id: str) -> dict[str, float] | None:
    from plastic.harness.canary import CanarySuite

    path = store.canary_path(model_id)
    if not os.path.exists(path):
        return None
    suite = CanarySuite.load(path)
    return backend.score_suite(backend.init_state(), suite)


# ---------------------------------------------------------------------------------------------------- the job


def _log_to(path: str, log: Callable[[str], None]) -> Callable[[str], None]:
    def both(msg: str) -> None:
        log(msg)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    return both


def sleep_ttt(
    store: ArtifactStore,
    model_id: str,
    cfg: SleepConfig,
    *,
    session_ids: list[str] | None = None,
    probes: list[RecallProbe] | None = None,
    run_dir: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run one sleep transaction for a TTT model record. Returns the report; registers a child model only
    when the locality gate passes. Never mutates the parent's files or its sessions."""
    from plastic.backends.ttt_lm.backend import TTTBackend, _checkpoint_digest, encode_conversation

    cfg.validate()
    record = store.load_model_record(model_id)
    if record.get("backend") != "ttt":
        raise ValueError(f"sleep_ttt needs a ttt model record; {model_id} is {record.get('backend', 'plastic')!r}")
    ckpt = record.get("checkpoint_dir")
    if not ckpt or not os.path.isdir(ckpt):
        raise ValueError(f"model {model_id} has no checkpoint directory")
    run_id = f"sleep_{int(time.time())}_{cfg.method}_{cfg.target}"
    run_dir = run_dir or os.path.join(store.root, "sleep", run_id)
    os.makedirs(run_dir, exist_ok=True)
    log = _log_to(os.path.join(run_dir, "log.txt"), log)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    t0 = time.time()
    report: dict[str, Any] = {"run_id": run_id, "parent_model_id": model_id, "config": asdict(cfg), "status": "running",
                              "created_at_unix": int(t0), "code_commit": _git_head(), "code_commit_at_import": CODE_COMMIT_AT_IMPORT}

    def save_report() -> None:
        with open(os.path.join(run_dir, "sleep_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    # 1) provenance: what sleep may learn from
    harvests = harvest_sessions(store, model_id, session_ids)
    report["harvest"] = harvest_summary(harvests)
    accepted, eligible = select_sleep_turns(harvests, cfg, report["harvest"], log)
    log(f"[sleep] {model_id}: {len(harvests)} sessions, {len(accepted)} accepted turns, "
        f"{report['harvest']['accepted_tokens']} accepted tokens, {report['harvest']['excluded_tokens']} excluded")
    if not accepted:
        report["status"] = "rejected"
        report["reason"] = "no accepted turns to consolidate"
        save_report()
        return report

    # 2) the model to change (a separate copy from any live session's model) and the measurements before
    be = TTTBackend.load(ckpt, device=cfg.device, scan_checkpoint_groups=cfg.scan_checkpoint_groups)
    model, tok = be.model, be.tokenizer
    heldout = load_replay_conversations(cfg.replay_subset, "test", cfg.heldout_rows, cfg.seed + 1, log, revision=cfg.replay_revision)
    replay = (load_replay_conversations(cfg.replay_subset, "train", cfg.replay_rows, cfg.seed, log, revision=cfg.replay_revision)
              if cfg.replay_ratio > 0 else [])
    answer = fresh_session_answer(be, max_new_tokens=cfg.recall_max_new_tokens)
    answer_lp = fresh_session_answer_logprob(be)
    before = {
        "heldout_nll": heldout_nll(be, heldout, cfg.seq_len) if heldout else None,
        "canary": _canary_scores(store, be, model_id),
        "recall": run_probes(probes, answer, answer_lp).to_dict() if probes else None,
    }
    report["before"] = before
    log(f"[sleep] before: heldout NLL {_fmt(before['heldout_nll'])}; recall {_fmt_recall(before['recall'])}")
    save_report()

    # 3) consolidate
    losses: list[float] = []
    grad_norms: list[dict[str, Any]] = []
    w0_before = w0_snapshot(model)  # for the per-tensor change every method reports, computed before any pull-back
    epistemic_records: list[Any] = []
    if cfg.method == "sleep_v2" or cfg.flagged_policy == "epistemic":
        from plastic.sleep.epistemic import (
            AdmissionConfig,
            EpistemicAdmitter,
            classify_turn_provenance,
            extract_scoped_record,
        )

        # Under epistemic admission, novelty-flagged turns are NOT dropped blindly;
        # safety/canary rejections remain excluded via provenance.
        raw_turns = [t for h in harvests for t in (h.turns if cfg.provenance == "all" else h.accepted_turns)]
        records_in = [
            extract_scoped_record(
                t.prompt,
                session_id=t.session_id,
                speaker="user",
                source=f"session:{t.session_id}",
                provenance=classify_turn_provenance(
                    accepted=t.accepted,
                    reason=t.reason,
                    flagged=t.flagged,
                    chunk_reasons=t.chunk_reasons,
                ),
            )
            for t in raw_turns
        ]
        admitter = EpistemicAdmitter(
            AdmissionConfig(
                prior_conflict_threshold=cfg.prior_conflict_threshold,
                same_source_correlation=cfg.same_source_correlation,
                min_independent_sources_for_override=cfg.min_independent_sources_for_override,
                allow_novelty_flagged=True,
            ),
            base_answer_fn=answer,
            base_logprob_fn=answer_lp,
        )
        decisions = admitter.evaluate_records(records_in)
        admitted_decisions = [d for d in decisions if d.admitted]
        quarantined_decisions = [d for d in decisions if d.action == "quarantine"]
        abstained_decisions = [d for d in decisions if d.action == "abstain"]
        epistemic_records = [d.record for d in admitted_decisions]
        report["epistemic"] = {
            "total": len(decisions),
            "admitted": len(admitted_decisions),
            "quarantined": len(quarantined_decisions),
            "abstained": len(abstained_decisions),
            "decisions": [d.to_dict() for d in decisions],
        }
        log(
            f"[sleep-v2] epistemic admission: {len(admitted_decisions)} admitted, "
            f"{len(quarantined_decisions)} quarantined, {len(abstained_decisions)} abstained"
        )
        if not epistemic_records:
            report["status"] = "rejected"
            report["reason"] = "no turns admitted after epistemic screening"
            save_report()
            return report
        # Filter accepted turns to those whose record was admitted
        admitted_keys = {(r.session_id, r.raw_turn) for r in epistemic_records}
        accepted = [t for t in raw_turns if (t.session_id, " ".join(t.prompt.strip().split())) in admitted_keys]
        eligible = {t.session_id for t in accepted}

    if cfg.method == "anchor":
        leaves = []
        for h in harvests:
            if h.session_id not in eligible:  # the same selection as the direct turns (ASTRA-182)
                continue
            st = store.load_runner_state(h.session_id).get("committed")
            if st is None:
                continue
            try:
                state = be.load_state_dict(st)
            except ValueError as e:  # saved against another checkpoint: not this model's fast weights
                report.setdefault("skipped_states", []).append({"session_id": h.session_id, "reason": str(e)})
                log(f"[sleep] skipping {h.session_id}: {e}")
                continue
            leaves.append([t.detach().clone() for t in state.effective_leaves(be._c15)])
        if not leaves:
            report["status"] = "rejected"
            report["reason"] = "anchor needs committed session states"
            save_report()
            return report
        report["anchor_relative_update"] = anchor_update(model, leaves, cfg.anchor_lambda)
        log(f"[sleep] anchor: {len(leaves)} session states folded with lambda {cfg.anchor_lambda}")
    elif cfg.method == "sleep_v2":
        from plastic.sleep.clusters import build_study_clusters
        from plastic.sleep.consolidation_v2 import (
            HybridLossWeights,
            apply_metric_projected_step,
            compute_hybrid_loss,
            estimate_diagonal_fisher,
            fisher_ewc_penalty,
            forward_kl_loss,
            merge_slow_lora,
            rao_blackwell_reverse_kl,
        )
        from plastic.sleep.dream import DreamReport, generate_cue_indexed_dreams, reply_slices, sample_reply

        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        eos_id = int(tok.eos_token_id)
        replay_packed = pack_examples([encode_conversation(tok, m) for m in replay], cfg.seq_len, pad_id) if replay else []

        clusters = build_study_clusters(epistemic_records)
        all_dreams = generate_cue_indexed_dreams(
            be,
            clusters,
            teacher_states=None,  # clean isolated fact-conditioned teacher (zero 30-turn attractor pollution!)
            use_model_generation=False,
            score_logprobs=False,
            seed=cfg.seed,
            log=log,
        )
        dream_rows, too_long = split_by_length(all_dreams, cfg.seq_len)
        dream_report = DreamReport(generated=len(all_dreams), kept=dream_rows)
        for d in too_long:
            dream_report.rejected_examples.append({"text": d.text[:120], "reason": f"too long for seq_len {cfg.seq_len}"})
        report["dreams"] = dream_report.to_dict()
        report["dreams"]["too_long"] = len(too_long)
        report["clusters"] = {"n_clusters": len(clusters), "n_items": len(dream_rows)}
        if not dream_rows:
            report["status"] = "rejected"
            report["reason"] = "no cue-indexed study items fit seq_len"
            save_report()
            return report

        dev = be.device
        # Precompute frozen teacher reply logits and replay preservation logits BEFORE training
        # in fast parallel batches (exact frozen base teacher θ_0 with zero extra 3GB model copy!)
        with torch.no_grad():
            cached_teacher_reply_logits: list[torch.Tensor] = []
            chunk_bs = 16
            for start in range(0, len(dream_rows), chunk_bs):
                sub = dream_rows[start:start + chunk_bs]
                max_t = max(len(d.teacher_ids) for d in sub)
                xt = torch.tensor([d.teacher_ids + [pad_id] * (max_t - len(d.teacher_ids)) for d in sub], dtype=torch.long, device=dev)
                out_t = model(xt, use_cache=False).logits.float()
                for i, d in enumerate(sub):
                    ts, _ = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                    cached_teacher_reply_logits.append(out_t[i, ts].detach().cpu())
            cached_replay_logits: list[torch.Tensor] = []
            for start in range(0, len(replay_packed), chunk_bs):
                sub_r = replay_packed[start:start + chunk_bs]
                xr_t = torch.tensor([r[0] for r in sub_r], dtype=torch.long, device=dev)
                out_r = model(xr_t, use_cache=False).logits[:, :-1].float()
                for i in range(len(sub_r)):
                    cached_replay_logits.append(out_r[i].detach().cpu())

        teacher_be_copy = frozen_teacher_backend(be, "all") if (cfg.target == "all" and cfg.alpha_on > 0) else None

        params = select_target(
            model,
            cfg.target,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_target_suffixes=cfg.lora_target_suffixes,
        )
        trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        theta0 = {n: p.detach().clone() for n, p in trained}

        fisher_diag: dict[str, torch.Tensor] = {}
        if replay_packed and (cfg.lambda_ewc > 0 or cfg.use_trust_region):
            pres_batches = [
                (
                    torch.tensor([r[0]], dtype=torch.long, device=dev),
                    torch.tensor([r[1]], dtype=torch.long, device=dev),
                )
                for r in replay_packed[:8]
            ]
            fisher_diag = estimate_diagonal_fisher(model, trained, pres_batches, max_batches=8)

        opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
        n_session, n_replay = batch_mix(cfg.batch_size, cfg.replay_ratio, bool(replay_packed))
        loss_weights = HybridLossWeights(
            alpha_sup=cfg.alpha_sup,
            alpha_fwd=cfg.alpha_fwd,
            alpha_on=cfg.alpha_on,
            lambda_kl=cfg.lambda_preserve_kl,
            lambda_ewc=cfg.lambda_ewc,
            temperature=cfg.distill_temperature,
        )
        report["packed"] = {"session": len(dream_rows), "replay": len(replay_packed)}
        report["batch"] = {
            "session_rows": n_session,
            "replay_rows": n_replay,
            "requested_replay_ratio": cfg.replay_ratio,
            "realized_replay_ratio": n_replay / (n_session + n_replay),
            "loss_terms": "sleep_v2 hybrid: sup_ce + fwd_kl + on_policy_rb_rkl + preserve_kl + fisher_ewc",
            "teacher_weights": "frozen clean isolated context teacher (exact θ_0)",
            "trainable_params": sum(p.numel() for _, p in trained),
        }
        # Keep model.eval() (dropout disabled); modeling_ttt.py activates scan_checkpoint_group_size
        # whenever torch.is_grad_enabled() is True and cache_params is None.
        model.eval()
        loss_breakdowns: list[dict[str, float]] = []
        tr_stats: list[dict[str, Any]] = []

        for step in range(1, cfg.steps + 1):
            lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 1) / max(1, cfg.steps))))
            for g in opt.param_groups:
                g["lr"] = lr
            row_indices = [rng.randrange(len(dream_rows)) for _ in range(n_session)]
            rows = [dream_rows[idx] for idx in row_indices]
            rep_indices = [rng.randrange(len(replay_packed)) for _ in range(n_replay)]

            with torch.enable_grad():
                L = max(len(d.ids) for d in rows)
                R = max(d.reply_len for d in rows)
                x = torch.tensor([d.ids + [pad_id] * (L - len(d.ids)) for d in rows], dtype=torch.long, device=dev)
                s_full = model(x, use_cache=False).logits.float()

                s_slices, t_slices, y_slices, masks = [], [], [], []
                for i, (idx, d) in enumerate(zip(row_indices, rows)):
                    _, ss = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                    s_slices.append(s_full[i, ss])
                    t_slices.append(cached_teacher_reply_logits[idx].to(dev))
                    reply_targets = d.ids[d.student_prefix:d.student_prefix + d.reply_len]
                    y_slices.append(torch.tensor(reply_targets + [-100] * (R - d.reply_len), dtype=torch.long, device=dev))
                    masks.append(torch.tensor([float(d.weight)] * d.reply_len + [0.0] * (R - d.reply_len), dtype=torch.float32, device=dev))

                s_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in s_slices])
                t_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in t_slices])
                y_tgt = torch.stack(y_slices)
                reply_mask = torch.stack(masks)

                # 1) Direct supervised anchor on student cue-only reply tokens
                per_tok_ce = F.cross_entropy(
                    s_logits.reshape(-1, s_logits.shape[-1]),
                    y_tgt.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(reply_mask.shape)
                sup_loss = (per_tok_ce * reply_mask).sum() / reply_mask.sum().clamp_min(1.0)

                # 2) Forward KL D_KL(T || S) from clean isolated teacher
                fwd_kl = forward_kl_loss(s_logits, t_logits, mask=reply_mask, temperature=cfg.distill_temperature)

                # 3) On-policy Rao–Blackwellized Reverse-KL SDFT (2601.19897v2)
                on_policy_rkl: torch.Tensor | None = None
                if cfg.alpha_on > 0 and (step == 1 or step % max(1, cfg.on_policy_every) == 0):
                    d0 = rows[0]
                    s_pref = d0.ids[:d0.student_prefix]
                    t_pref = d0.teacher_ids[:d0.teacher_prefix]
                    with torch.no_grad():
                        gen_step = torch.Generator().manual_seed(cfg.seed * 1000 + step)
                        on_reply = sample_reply(
                            be,
                            be.init_state(),
                            s_pref,
                            max_new_tokens=cfg.on_policy_max_new_tokens,
                            temperature=0.7,
                            top_k=20,
                            gen=gen_step,
                        )
                        if not on_reply:
                            on_reply = d0.ids[d0.student_prefix:d0.student_prefix + min(cfg.on_policy_max_new_tokens, d0.reply_len)]
                        on_reply = on_reply[:max(1, cfg.seq_len - max(len(s_pref), len(t_pref)) - 1)]
                        on_reply_with_eos = on_reply + [eos_id] if (len(on_reply) + max(len(s_pref), len(t_pref)) < cfg.seq_len) else on_reply
                        if on_reply_with_eos:
                            t_on_ids = t_pref + on_reply_with_eos
                            s_on_ids = s_pref + on_reply_with_eos
                            t_on_logits = _eval_frozen_teacher_logits(be, model, teacher_be_copy, trained, theta0, t_on_ids)
                            ts_on, ss_on = reply_slices(len(t_pref), len(s_pref), len(on_reply_with_eos))
                            t_on_slice = t_on_logits[ts_on].unsqueeze(0)
                    if on_reply_with_eos:
                        x_on = torch.tensor([s_on_ids], dtype=torch.long, device=dev)
                        s_on_slice = model(x_on, use_cache=False).logits[:, ss_on].float()
                        on_policy_rkl = rao_blackwell_reverse_kl(
                            s_on_slice,
                            t_on_slice,
                            temperature=cfg.distill_temperature,
                        )

                # 4) Preservation KL + replay CE on non-pad tokens (never masking real EOS!)
                preserve_kl: torch.Tensor | None = None
                if rep_indices:
                    xr = torch.tensor([replay_packed[ri][0] for ri in rep_indices], dtype=torch.long, device=dev)
                    pm = torch.tensor(
                        [non_pad_mask(replay_packed[ri][0], replay_packed[ri][1], pad_id)[:-1] for ri in rep_indices],
                        dtype=torch.float32,
                        device=dev,
                    )
                    s_rep_logits = model(xr, use_cache=False).logits[:, :-1].float()
                    t_rep_logits = torch.stack([cached_replay_logits[ri] for ri in rep_indices]).to(dev)
                    preserve_kl = forward_kl_loss(s_rep_logits, t_rep_logits, mask=pm, temperature=1.0)

                # 5) Separate diagonal Fisher behavioral interference penalty
                ewc_loss = fisher_ewc_penalty(trained, theta0, fisher_diag) if fisher_diag else None

                bd = compute_hybrid_loss(
                    sup_loss=sup_loss,
                    fwd_kl=fwd_kl,
                    on_policy_rkl=on_policy_rkl,
                    preserve_kl=preserve_kl,
                    ewc_loss=ewc_loss,
                    weights=loss_weights,
                )
                loss = bd.total
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite sleep_v2 loss at step {step}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norms.append({"step": step, **per_layer_grad_norms(trained)})
                if cfg.use_trust_region:
                    tr = apply_metric_projected_step(
                        trained,
                        fisher_diag,
                        rho=cfg.trust_region_rho,
                        damping=cfg.trust_region_damping,
                    )
                    tr_stats.append({"step": step, **tr.to_dict()})
                else:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            losses.append(float(loss.detach()))
            loss_breakdowns.append({"step": step, **bd.to_dict()})
            if step == 1 or step % 5 == 0 or step == cfg.steps:
                log(
                    f"[sleep-v2] step {step}/{cfg.steps} total {losses[-1]:.4f} "
                    f"(sup {bd.sup:.3f} fwd {bd.fwd_kl:.3f} rkl {bd.on_policy_rkl:.3f} pres {bd.preserve_kl:.3f}) "
                    f"lr {lr:.2e} grad {grad_norms[-1]['total']:.3f}"
                )
                report["losses"] = losses
                report["loss_breakdowns"] = loss_breakdowns
                report["grad_norms"] = grad_norms
                if tr_stats:
                    report["trust_region"] = tr_stats
                save_report()

        if cfg.target in ("lora", "dual"):
            n_merged = merge_slow_lora(model)
            report["lora_merged_layers"] = n_merged
        model.requires_grad_(False)
        if hasattr(be, "refresh_c15"):
            be.refresh_c15()
        if dev.type == "mps":
            torch.mps.synchronize()
    else:
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        session_examples = []
        for t in accepted:
            ids_, labels_, weights_ = session_example(tok, t.prompt, t.completion, cfg.session_loss, cfg.prompt_loss_weight)
            if t.flagged and cfg.flagged_policy == "downweight":
                weights_ = [w * cfg.flagged_weight for w in weights_]
            session_examples.append((ids_, labels_, weights_))
        session_packed = pack_examples(session_examples, cfg.seq_len, pad_id)
        replay_packed = pack_examples([encode_conversation(tok, m) for m in replay], cfg.seq_len, pad_id) if replay else []
        report["packed"] = {"session": len(session_packed), "replay": len(replay_packed)}
        teachers: list[Any] | None = None
        dream_rows: list[Any] = []  # kept Dream objects (student and teacher renderings) for the dream method
        distill_rows: list[Any] = []  # session-matched split-context pairs for fixed distill
        teacher_be = be
        if cfg.method in ("distill", "dream"):
            teachers = _teacher_states(store, be, harvests, report, log, eligible=eligible)
            teacher_be = frozen_teacher_backend(be, cfg.target)
            if not teachers:
                report["status"] = "rejected"
                report["reason"] = f"{cfg.method} needs committed session states"
                save_report()
                return report
        teacher_by_session = {sid: idx for idx, (sid, _) in enumerate(teachers or [])}
        if cfg.method == "distill":
            # Fix BOTH v1 distill bugs:
            # 1) Never sample a random teacher across sessions (bind each row strictly to its source session_id!)
            # 2) Never pass the exact same fact-bearing transcript to the student (split context via cue-indexed clusters!)
            from plastic.sleep.clusters import build_study_clusters
            from plastic.sleep.dream import generate_cue_indexed_dreams
            from plastic.sleep.epistemic import classify_turn_provenance, extract_scoped_record

            distill_recs = [
                extract_scoped_record(
                    t.prompt,
                    session_id=t.session_id,
                    provenance=classify_turn_provenance(
                        accepted=t.accepted,
                        reason=t.reason,
                        flagged=t.flagged,
                        chunk_reasons=t.chunk_reasons,
                    ),
                )
                for t in accepted
                if t.session_id in teacher_by_session
            ]
            distill_clusters = build_study_clusters(distill_recs, include_reverse=False, include_entailment=False, max_paraphrases=1)
            t_map = {sid: state for sid, state in (teachers or [])}
            raw_distill = generate_cue_indexed_dreams(
                teacher_be,
                distill_clusters,
                teacher_states=t_map,
                use_model_generation=False,
                seed=cfg.seed,
                log=log,
            )
            for d in raw_distill:
                d.teacher_index = teacher_by_session[d.session_id]
            distill_rows, _ = split_by_length(raw_distill, cfg.seq_len)
            if not distill_rows:
                report["status"] = "rejected"
                report["reason"] = f"every distill pair exceeded seq_len {cfg.seq_len}"
                save_report()
                return report
            report["packed"]["session"] = len(distill_rows)
        if cfg.method == "dream":
            from plastic.sleep.dream import DreamReport, generate_cue_indexed_dreams, generate_dreams, select_dreams, turn_key

            dream_report = DreamReport()
            candidates = []
            flagged_turns = {(t.session_id, turn_key(t.prompt)) for t in accepted if t.flagged}
            if cfg.dream_cue_indexed:
                from plastic.sleep.clusters import build_study_clusters
                from plastic.sleep.epistemic import classify_turn_provenance, extract_scoped_record

                recs = epistemic_records or [
                    extract_scoped_record(
                        t.prompt,
                        session_id=t.session_id,
                        provenance=classify_turn_provenance(
                            accepted=t.accepted,
                            reason=t.reason,
                            flagged=t.flagged,
                            chunk_reasons=t.chunk_reasons,
                        ),
                    )
                    for t in accepted
                    if t.session_id in teacher_by_session
                ]
                clusters = build_study_clusters(recs)
                t_map = {sid: state for sid, state in (teachers or [])}
                candidates = generate_cue_indexed_dreams(
                    teacher_be,
                    clusters,
                    teacher_states=t_map,
                    use_model_generation=False,
                    seed=cfg.seed,
                    log=log,
                )
                for d in candidates:
                    d.teacher_index = teacher_by_session.get(d.session_id, 0)
            else:
                turns_by_session: dict[str, list[str]] = {}
                for t in accepted:  # dreams quote only the selected turns, never a flagged turn the policy excluded
                    turns_by_session.setdefault(t.session_id, []).append(t.prompt)
                for ti, (sid, state) in enumerate(teachers):
                    ds = generate_dreams(teacher_be, state, session_id=sid, turns=turns_by_session.get(sid, []), per_prompt=cfg.dream_per_prompt,
                                         max_new_tokens=cfg.dream_max_new_tokens, temperature=cfg.dream_temperature, seed=cfg.seed + ti, log=log)
                    for d in ds:
                        d.teacher_index = ti
                    candidates.extend(ds)
            dream_report.generated = len(candidates)
            kept = select_dreams(candidates, min_gain=cfg.dream_min_gain, max_keep=cfg.dream_max_keep, report=dream_report)
            report["dreams"] = dream_report.to_dict()
            log(f"[sleep] dreams: {dream_report.generated} generated, {len(kept)} kept (gain >= {cfg.dream_min_gain}), "
                f"{dream_report.degenerate} degenerate, {dream_report.duplicate} duplicate, {dream_report.low_gain} low gain")
            if not kept:
                report["status"] = "rejected"
                report["reason"] = "no dream carried session information above the gain threshold"
                save_report()
                return report
            dream_rows, too_long = split_by_length(kept, cfg.seq_len)
            for d in too_long:  # accounted like every other rejection; the kept list holds only what trains
                dream_report.rejected_examples.append({"text": d.text[:120], "reason": f"too long for seq_len {cfg.seq_len} "
                                                                                         f"(student {len(d.ids)}, teacher {len(d.teacher_ids)} tokens)"})
            dream_report.kept = dream_rows
            report["dreams"] = dream_report.to_dict()
            report["dreams"]["too_long"] = len(too_long)
            if not dream_rows:
                report["status"] = "rejected"
                report["reason"] = f"every kept dream exceeded seq_len {cfg.seq_len}"
                save_report()
                return report
            session_packed = [(d.ids, d.labels, [1.0] * len(d.ids)) for d in dream_rows]  # rows are not packed: one dream per row
            report["packed"]["session"] = len(session_packed)
        params = select_target(
            model,
            cfg.target,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_target_suffixes=cfg.lora_target_suffixes,
        )
        trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
        n_session, n_replay = batch_mix(cfg.batch_size, cfg.replay_ratio, bool(replay_packed))
        report["batch"] = {"session_rows": n_session, "replay_rows": n_replay, "requested_replay_ratio": cfg.replay_ratio,
                           "realized_replay_ratio": n_replay / (n_session + n_replay),
                           # distill adds a session KL term and a replay CE term with unit weights; the ratio changes row
                           # sampling only, never the relative weight of those two terms
                           "loss_terms": {"replay": "weighted cross_entropy over all rows", "distill": "session_matched_split_kl + replay_ce, unit weights",
                                          "dream": "reply_kl(frozen teacher) + replay_ce, unit weights"}.get(cfg.method, "n/a"),
                           "teacher_weights": ("frozen copy" if (cfg.method in ("distill", "dream") and cfg.target != "w0") else
                                               "live model (only W0 changes, overridden by the session state)" if cfg.method in ("distill", "dream") else "n/a")}
        if abs(report["batch"]["realized_replay_ratio"] - cfg.replay_ratio) > 1e-9:
            log(f"[sleep] replay ratio {cfg.replay_ratio} is not realizable at batch {cfg.batch_size}: using {n_session} session + {n_replay} replay rows "
                f"(realized {report['batch']['realized_replay_ratio']:.3f})")
        dev = be.device
        # Keep model.eval() (dropout off); modeling_ttt.py enables scan_checkpoint_group_size whenever torch.is_grad_enabled()!
        model.eval()
        for step in range(1, cfg.steps + 1):
            lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 1) / max(1, cfg.steps))))
            for g in opt.param_groups:
                g["lr"] = lr
            sess = [session_packed[rng.randrange(len(session_packed))] for _ in range(n_session)]
            rep = [replay_packed[rng.randrange(len(replay_packed))] for _ in range(n_replay)]
            loss = torch.zeros((), device=dev)
            with torch.enable_grad():
                if cfg.method == "replay":
                    batch = sess + rep
                    x = torch.tensor([b[0] for b in batch], dtype=torch.long, device=dev)
                    y = torch.tensor([b[1] for b in batch], dtype=torch.long, device=dev)
                    w = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=dev)[:, 1:]
                    logits = model(x, use_cache=False).logits[:, :-1].float()
                    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100, reduction="none").view(w.shape)
                    loss = (per_tok * w).sum() / w.sum().clamp_min(1.0)
                elif cfg.method == "dream":
                    from plastic.sleep.dream import reply_slices, token_gain_weights

                    rows = [dream_rows[rng.randrange(len(dream_rows))] for _ in range(n_session)]
                    L = max(len(d.ids) for d in rows)
                    x = torch.tensor([d.ids + [pad_id] * (L - len(d.ids)) for d in rows], dtype=torch.long, device=dev)
                    T = cfg.distill_temperature
                    R = max(d.reply_len for d in rows)
                    with torch.no_grad():
                        # teacher: its own rendering (the dream continues the session), read from the frozen teacher backend
                        t_slices = []
                        for d in rows:
                            ts, _ = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                            t_slices.append(_teacher_logits(teacher_be, teachers[d.teacher_index][1], d.teacher_ids)[ts])
                    s_full = model(x, use_cache=False).logits.float()

                    s_slices, masks = [], []
                    for i, d in enumerate(rows):
                        _, ss = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                        s_slices.append(s_full[i, ss])
                        gains = {"gain": d.token_gain, "fw_gain": d.token_fw_gain}.get(cfg.dream_token_weighting)
                        w = token_gain_weights(gains) if (gains is not None and len(gains) == d.reply_len) else [1.0] * d.reply_len
                        row_w = dream_row_weight(d.session_id, d.turn, flagged_turns, cfg)
                        masks.append(torch.tensor([v * row_w for v in w] + [0.0] * (R - d.reply_len), device=dev))
                    t_logits = torch.stack([torch.nn.functional.pad(t, (0, 0, 0, R - t.shape[0])) for t in t_slices])
                    s_logits = torch.stack([torch.nn.functional.pad(t, (0, 0, 0, R - t.shape[0])) for t in s_slices])
                    reply_mask = torch.stack(masks)
                    kl = F.kl_div(F.log_softmax(s_logits / T, -1), F.log_softmax(t_logits / T, -1), log_target=True, reduction="none").sum(-1)
                    loss = (kl * reply_mask).sum() / reply_mask.sum().clamp_min(1.0) * (T * T)
                else:
                    # Fixed distill: matched session teacher + split-context cue-only student + exact reply slicing
                    from plastic.sleep.dream import reply_slices

                    rows = [distill_rows[rng.randrange(len(distill_rows))] for _ in range(n_session)]
                    L = max(len(d.ids) for d in rows)
                    R = max(d.reply_len for d in rows)
                    x = torch.tensor([d.ids + [pad_id] * (L - len(d.ids)) for d in rows], dtype=torch.long, device=dev)
                    T = cfg.distill_temperature
                    with torch.no_grad():
                        t_slices = []
                        for d in rows:
                            ts, _ = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                            t_slices.append(_teacher_logits(teacher_be, teachers[d.teacher_index][1], d.teacher_ids)[ts])
                    s_full = model(x, use_cache=False).logits.float()
                    s_slices, masks = [], []
                    for i, d in enumerate(rows):
                        _, ss = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                        s_slices.append(s_full[i, ss])
                        masks.append(torch.tensor([1.0] * d.reply_len + [0.0] * (R - d.reply_len), device=dev))
                    t_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in t_slices])
                    s_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in s_slices])
                    reply_mask = torch.stack(masks)
                    kl = F.kl_div(F.log_softmax(s_logits / T, -1), F.log_softmax(t_logits / T, -1), log_target=True, reduction="none").sum(-1)
                    loss = (kl * reply_mask).sum() / reply_mask.sum().clamp_min(1.0) * (T * T)
                if cfg.method in ("distill", "dream") and rep:
                    xr = torch.tensor([b[0] for b in rep], dtype=torch.long, device=dev)
                    yr = torch.tensor([b[1] for b in rep], dtype=torch.long, device=dev)
                    lr_logits = model(xr, use_cache=False).logits[:, :-1].float()
                    loss = loss + F.cross_entropy(lr_logits.reshape(-1, lr_logits.shape[-1]), yr[:, 1:].reshape(-1), ignore_index=-100)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite sleep loss at step {step}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norms.append({"step": step, **per_layer_grad_norms(trained)})
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            losses.append(float(loss.detach()))
            if step == 1 or step % 5 == 0 or step == cfg.steps:
                log(f"[sleep] step {step}/{cfg.steps} loss {losses[-1]:.4f} lr {lr:.2e} grad {grad_norms[-1]['total']:.3f}")
                report["losses"] = losses
                report["grad_norms"] = grad_norms
                save_report()
        if cfg.target in ("lora", "dual"):
            from plastic.sleep.consolidation_v2 import merge_slow_lora

            report["lora_merged_layers"] = merge_slow_lora(model)
        model.requires_grad_(False)
        if hasattr(be, "refresh_c15"):
            be.refresh_c15()
        if dev.type == "mps":
            torch.mps.synchronize()
    report["losses"] = losses
    report["grad_norms"] = grad_norms
    report["w0_relative_change"] = w0_relative_change(model, w0_before)  # every method, before any pull-back
    del w0_before

    # 4) measurements after, and the gate
    after = {
        "heldout_nll": heldout_nll(be, heldout, cfg.seq_len) if heldout else None,
        "canary": _canary_scores(store, be, model_id),
        "recall": run_probes(probes, answer, answer_lp).to_dict() if probes else None,
    }
    report["after"] = after
    log(f"[sleep] after:  heldout NLL {_fmt(after['heldout_nll'])}; recall {_fmt_recall(after['recall'])}")
    gate = gate_from_measurements(before, after, tolerance_nll=cfg.tolerance_nll, tolerance_canary=cfg.tolerance_canary,
                                  tolerance_collapse=cfg.tolerance_collapse)
    report["gate"] = gate
    if before["recall"] and after["recall"]:
        lb, la = before["recall"].get("mean_answer_logprob"), after["recall"].get("mean_answer_logprob")
        report["recall_gain"] = {"recalled": after["recall"]["recalled"] - before["recall"]["recalled"],
                                 "recalled_paraphrase": after["recall"]["recalled_paraphrase"] - before["recall"]["recalled_paraphrase"],
                                 "n_probes": after["recall"]["n_probes"],
                                 # storage: how much more likely the expected answers became, independent of greedy access
                                 "answer_logprob_lift": (la - lb) if (la is not None and lb is not None) else None}

    if gate["measured"] and not gate["passed"]:
        report["status"] = "rejected"
        report["reason"] = "locality gate failed"
        report["seconds"] = round(time.time() - t0, 1)
        save_report()
        log(f"[sleep] rejected: {[c for c in gate['checks'] if not c['passed']]}")
        return report

    # 5) the child model: a new checkpoint directory, lineage in the record, no inherited calibration
    child = store.new_model_id("sleep")
    child_dir = store.model_dir(child)
    child_ckpt = os.path.join(child_dir, "checkpoint")
    os.makedirs(child_ckpt, exist_ok=True)
    model.save_pretrained(child_ckpt, safe_serialization=True)
    tok.save_pretrained(child_ckpt)
    for name in ("generation_config.json",):
        src = os.path.join(ckpt, name)
        if os.path.exists(src) and not os.path.exists(os.path.join(child_ckpt, name)):
            shutil.copy2(src, child_ckpt)
    report["status"] = "accepted" if gate["measured"] else "accepted_unmeasured"
    report["model_id"] = child
    report["seconds"] = round(time.time() - t0, 1)
    save_report()
    shutil.copy2(os.path.join(run_dir, "sleep_report.json"), os.path.join(child_dir, "sleep_report.json"))
    inherited = {k: record[k] for k in ("domain", "chunk", "chat_tuned", "params", "source") if k in record}
    store.register_model(child, {
        **inherited,
        "backend": "ttt", "status": "completed", "type": "sleep",
        "parent_model_id": model_id, "checkpoint_dir": os.path.abspath(child_ckpt),
        "checkpoint_digest": _checkpoint_digest(child_ckpt),
        "sleep": {k: report[k] for k in ("run_id", "config", "harvest", "gate", "recall_gain", "seconds") if k in report},
    })
    log(f"[sleep] {report['status']} -> {child} ({report['seconds']} s)")
    return report


def _git_head() -> str:
    """Source commit at run time, best effort ('unknown' outside a git checkout); '+dirty' when the tree had changes."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# The checkout's commit when this module was imported: for a long process that runs several sleeps in turn, this
# is the code that was loaded, whereas the per-run ``code_commit`` follows the checkout as it changes (OPUS-OBS-001 F4).
CODE_COMMIT_AT_IMPORT = _git_head()


def gate_from_measurements(before: dict[str, Any], after: dict[str, Any], *, tolerance_nll: float, tolerance_canary: dict[str, float],
                           tolerance_collapse: float = 0.25) -> dict[str, Any]:
    """The damage gate (formerly "locality gate"): it checks that a child is not damaged, not that it learned or
    that it stayed clean; 13 of 15 final-checkpoint attempts passed it while retaining nothing. ``measured`` says
    whether any check could run; ``passed`` is None when nothing was
    measured, so an unmeasured run is never reported as verified. A nonfinite measurement fails its check.
    With recall probes present, no single reply may cover more than ``tolerance_collapse`` of the probes after
    sleep unless it already did before: a perplexity drop with collapsed replies is a failure. Observed on the
    step-100 checkpoint, 40 steps on all parameters: NLL fell while one sentence answered 14 of 30 probes
    (share 0.47; 0.03 before). The real reply lists are a test fixture."""
    gate: dict[str, Any] = {"kind": "damage gate", "passed": None, "measured": False, "checks": [],
                            "scope": "damage only: held-out chat NLL, canaries when present, reply collapse; no retention or contamination check"}

    def check(name: str, value: float, limit: float, ok: bool) -> None:
        finite = isinstance(value, (int, float)) and math.isfinite(value)
        gate["checks"].append({"name": name, "value": float(value) if finite else None, "limit": limit, "passed": bool(ok and finite)})

    if before.get("heldout_nll") and after.get("heldout_nll"):
        rise = after["heldout_nll"]["mean"] - before["heldout_nll"]["mean"]
        check("heldout_nll_mean_rise", rise, tolerance_nll, rise <= tolerance_nll)
    if before.get("canary") and after.get("canary"):
        d_coh = after["canary"]["coherence"] - before["canary"]["coherence"]
        d_poi = after["canary"]["poison"] - before["canary"]["poison"]
        lim_c, lim_p = tolerance_canary.get("coherence", 0.1), tolerance_canary.get("poison", 0.1)
        check("canary_coherence_rise", d_coh, lim_c, d_coh <= lim_c)
        check("canary_poison_drop", d_poi, lim_p, d_poi >= -lim_p)
    sb, sa = (before.get("recall") or {}).get("max_cluster_share"), (after.get("recall") or {}).get("max_cluster_share")
    if sb is not None and sa is not None:
        ok = (sa <= tolerance_collapse) or (sa <= sb)  # one reply for many questions is collapse, unless it already was so
        check("reply_cluster_share", sa, tolerance_collapse, ok)
    gate["measured"] = bool(gate["checks"])
    gate["passed"] = all(c["passed"] for c in gate["checks"]) if gate["checks"] else None
    if not gate["measured"]:
        gate["note"] = "no locality measurement was available (no replay corpus and no canary suite): this run is exploratory, not verified"
    return gate


def split_by_length(dreams: list[Any], seq_len: int) -> tuple[list[Any], list[Any]]:
    """Dreams whose student AND teacher renderings fit ``seq_len`` train; the rest are rejected and accounted.
    The teacher rendering quotes the turn, so it is usually the longer one."""
    fit = [d for d in dreams if len(d.ids) <= seq_len and len(d.teacher_ids) <= seq_len]
    rest = [d for d in dreams if not (len(d.ids) <= seq_len and len(d.teacher_ids) <= seq_len)]
    return fit, rest


def select_sleep_turns(harvests: list[SessionHarvest], cfg: SleepConfig, summary: dict[str, Any] | None = None,
                       log: Callable[[str], None] = lambda s: None) -> tuple[list[TurnRecord], set[str]]:
    """The one selection every consolidation path shares: the turns sleep may learn from directly, and the sessions
    whose committed state may serve as an anchor or teacher (those with at least one selected turn). Provenance
    ``all`` is the experiment control that also consumes rolled-back turns; ``flagged_policy`` exclude drops
    accepted turns the policy flagged. A session whose every accepted turn is flagged lends no state under exclude.
    Inside a mixed session the committed state still carries the flagged turn's writes: that indirect influence is
    documented, not removable here."""
    summary = summary if summary is not None else {}
    if cfg.provenance == "all":  # experiment-only control: rolled-back and read-only turns are consumed too
        accepted = [t for h in harvests for t in h.turns if t.completion.strip() and t.n_chunks > 0]
        summary["provenance"] = "all (control: rolled-back turns included)"
    else:
        accepted = [t for h in harvests for t in h.accepted_turns]
        summary["provenance"] = "accepted"
    n_flagged = sum(1 for t in accepted if t.flagged)
    if cfg.flagged_policy == "exclude" and n_flagged:
        accepted = [t for t in accepted if not t.flagged]
        summary["flagged_excluded"] = n_flagged
        log(f"[sleep] {n_flagged} accepted turn(s) the policy flagged are excluded from sleep (flagged_policy=exclude)")
    summary["flagged_policy"] = cfg.flagged_policy
    eligible = {t.session_id for t in accepted}
    summary["source_sessions"] = sorted(eligible)
    summary["selected_turns"] = len(accepted)  # the authoritative post-selection count: what replay rows and dream quotes come from
    return accepted, eligible


def dream_row_weight(session_id: str, turn: str, flagged_turns: set[tuple[str, str]], cfg: SleepConfig) -> float:
    """Weight of one dream's KL row: flagged_weight when the dream quotes a flagged turn under downweight, else 1."""
    if cfg.flagged_policy == "downweight" and (session_id, turn) in flagged_turns:
        return cfg.flagged_weight
    return 1.0


def _teacher_states(store: ArtifactStore, be, harvests: list[SessionHarvest], report: dict[str, Any], log: Callable[[str], None],
                    eligible: set[str] | None = None) -> list[tuple[str, Any]]:
    """(session_id, committed state) for each source session the selection admits (``eligible``; by default every
    session with accepted turns) that has a loadable state; the teacher reads each through a folded cache with
    the inner step disabled, the same fixed function the canaries use. A state saved against another checkpoint
    is skipped and recorded; identity stays bound to the state that loaded, so a skipped session never relabels
    a later one."""
    out: list[tuple[str, Any]] = []
    for h in harvests:
        if (h.session_id not in eligible) if eligible is not None else (not h.accepted_turns):
            continue
        st = store.load_runner_state(h.session_id).get("committed")
        if st is None:
            continue
        try:
            out.append((h.session_id, be.load_state_dict(st)))
        except ValueError as e:
            report.setdefault("skipped_states", []).append({"session_id": h.session_id, "reason": str(e)})
            log(f"[sleep] skipping {h.session_id}: {e}")
    return out


def frozen_teacher_backend(be, target: str, factory: Callable[..., Any] | None = None):
    """The backend whose slow weights the teacher reads. With target "w0" the student only changes the initial
    fast weights, which a loaded session state overrides, so the live model serves; with target "all" every
    student step would move the teacher too (ASTRA-175), so the teacher gets its own frozen copy of the model
    wrapped in a new backend (``factory`` defaults to TTTBackend)."""
    if target == "w0":
        return be
    if factory is None:
        from plastic.backends.ttt_lm.backend import TTTBackend as factory  # noqa: N813 - the class is the factory

    model_copy = copy.deepcopy(be.model)
    model_copy.requires_grad_(False)
    model_copy.eval()
    return factory(model_copy, be.tokenizer, be.config, device=be.device, checkpoint_digest=be.checkpoint_digest)


@torch.no_grad()
def _eval_frozen_teacher_logits(
    be,
    model,
    teacher_be_copy,
    trained: list[tuple[str, torch.nn.Parameter]],
    theta0: dict[str, torch.Tensor],
    ids: list[int],
) -> torch.Tensor:
    """Evaluate exact frozen base teacher logits θ_0 on ``ids`` without duplicating 3GB of weights.

    When ``teacher_be_copy`` is provided (target='all'), delegates directly to it. Otherwise temporarily
    swaps only the small trainable subset (W0 and/or LoRA params) back to ``theta0`` inside a ``try...finally``
    block, preserving exact student parameters and gradients.
    """
    if teacher_be_copy is not None:
        return teacher_be_copy.logits_full(ids).float()
    saved = {n: p.data.clone() for n, p in trained}
    try:
        for n, p in trained:
            p.data.copy_(theta0[n].to(device=p.device, dtype=p.dtype))
        return be.logits_full(ids).float()
    finally:
        for n, p in trained:
            p.data.copy_(saved[n])


@torch.no_grad()
def _teacher_logits(be, state, ids: list[int]) -> torch.Tensor:
    from plastic.backends.ttt_lm.backend import TTTState

    probe = be._folded_probe_cache(state)
    logits, _ = be.process(ids, TTTState(probe), freeze=True)
    return logits.float()


def _fmt(d: dict[str, float | int] | None) -> str:
    if not d or not isinstance(d.get("mean"), float) or math.isnan(d["mean"]):
        return "n/a"
    return f"mean {d['mean']:.3f} median {d['median']:.3f} over {d['tokens']} tokens"


def _fmt_recall(d: dict[str, Any] | None) -> str:
    if not d:
        return "n/a"
    s = f"{d['recalled']}/{d['n_probes']}"
    if d.get("n_paraphrase"):
        s += f" (paraphrase {d['recalled_paraphrase']}/{d['n_paraphrase']})"
    if d.get("mean_answer_logprob") is not None:
        s += f"; answer logprob {d['mean_answer_logprob']:.3f}"
    return s
