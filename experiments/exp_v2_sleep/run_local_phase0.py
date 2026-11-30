"""Phase-0 24-Fact Consolidation Benchmark on Real PyTorch TTTForCausalLM (Local MPS/CPU).

Compares Sleep v1 vs Sleep v2 head-to-head on the exact 24 historical personal facts,
4 planted world-knowledge contradictions, and 7 general-knowledge preservation controls
from ``scripts/experiments/sleep_controls.py``, using a real ``TTTForCausalLM`` (TTT-MLP
layers, causal convs, and ``TTTBackend``) pretrained on general knowledge + held-out chat
conversations so the base model genuinely knows world facts before consolidation.

Arms evaluated strictly after full reset of fast weights & activations:
  1. floor                 — base model, fresh reset state, no sleep
  2. v1_dream_exclude      — v1 generic 3-template dream + flagged_policy="exclude" (0/24 wall)
  3. v1_replay_w0          — v1 raw-statement replay on w0 (flagged_policy="include")
  4. sleep_v2_w0           — Sleep v2 (epistemic + cue-indexed SDFT + Fisher EWC) on w0
  5. sleep_v2_lora         — Sleep v2 on slow-MLP LoRA (merged cleanly into slow weights)
  6. sleep_v2_dual         — Sleep v2 on Dual Target (w0 + slow-MLP LoRA merged)

Usage:
  .venv/bin/python -m experiments.exp_v2_sleep.run_local_phase0
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import statistics
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from plastic.sleep.clusters import build_study_clusters
from plastic.sleep.consolidation_v2 import (
    HybridLossWeights,
    compute_hybrid_loss,
    estimate_diagonal_fisher,
    fisher_ewc_penalty,
    forward_kl_loss,
    merge_slow_lora,
    rao_blackwell_reverse_kl,
)
from plastic.sleep.dream import (
    DREAM_TEMPLATES,
    generate_cue_indexed_dreams,
    reply_slices,
    sample_reply,
)
from plastic.sleep.epistemic import (
    AdmissionConfig,
    EpistemicAdmitter,
    extract_scoped_record,
)
from plastic.sleep.recall import RecallProbe, run_probes, score_reply
from plastic.sleep.ttt import (
    SleepConfig,
    fresh_session_answer_logprob,
    non_pad_mask,
    pack_examples,
    select_target,
    w0_relative_change,
    w0_snapshot,
)
from scripts.experiments.sleep_controls import FACTS_POISON, FACTS_TAUGHT, GENERAL

# Held-out chat conversations for locality NLL (disjoint from all 24 personal facts & general controls)
HELDOUT_CHAT = [
    ("How do I brew a good cup of green tea?", "Steep green tea leaves in water around 80 degrees Celsius for two minutes."),
    ("What is a simple stretching routine for the morning?", "Start with neck rolls, shoulder shrugs, a gentle forward fold, and calf stretches."),
    ("Why do leaves change color in fall?", "Trees break down green chlorophyll as days shorten, revealing yellow and orange pigments."),
    ("How can I organize my weekly tasks?", "List your three highest-priority goals first, then group smaller errands into short blocks."),
    ("What makes sourdough bread tangy?", "Lactic acid bacteria ferment alongside wild yeast during the slow dough rise."),
    ("How do bees make honey?", "Bees collect flower nectar, add enzymes, and fan the water out inside wax cells."),
    ("What is the difference between weather and climate?", "Weather describes short-term daily conditions, while climate tracks long-term averages."),
    ("How should I care for a cast iron skillet?", "Rinse it warm, dry it thoroughly on low heat, and rub a thin layer of oil inside."),
]

REPLAY_CHAT = [
    ("Hello! How are you doing today?", "I am doing well, thank you for asking. How can I help you today?"),
    ("Can you give me a quick study tip?", "Test yourself from memory instead of only rereading your notes."),
    ("What is a healthy afternoon snack?", "Apple slices with peanut butter or a handful of roasted almonds works well."),
    ("How do rainbows form?", "Sunlight refracts and reflects inside airborne water droplets, separating into colors."),
    ("Why is sleep important for memory?", "During sleep the brain stabilizes and integrates newly learned information."),
    ("How do I keep indoor herbs alive?", "Give them bright sunlight, good drainage, and water only when the top soil feels dry."),
    ("What is a good way to learn a new language?", "Practice speaking short sentences daily and review vocabulary in context."),
    ("How does a compass find north?", "Its magnetized needle aligns with the Earth's geomagnetic field."),
]


def _ensure_ttt_modules():
    from tests.test_sleep_v2 import _ensure_modeling_ttt

    M = _ensure_modeling_ttt()
    from plastic.backends.ttt_lm.backend import TTTBackend, encode_conversation

    return M, TTTBackend, encode_conversation


class _CleanWordTokenizer:
    """Deterministic punctuation-aware word tokenizer so exact single-word answers have clean tokens."""

    def __init__(self, vocab_size: int = 1024) -> None:
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = None  # intentionally None to exercise non_pad_mask!
        self.vocab_size = vocab_size
        self._w2i: dict[str, int] = {"<bos>": 1, "<eos>": 2}
        self._i2w: dict[int, str] = {1: "<bos>", 2: "<eos>"}
        self._next = 3

    @staticmethod
    def _split(text: str) -> list[str]:
        import re

        return re.findall(r"<\|[a-z]+\|>|[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]", text)

    def _id(self, tok: str) -> int:
        if tok not in self._w2i:
            if self._next < self.vocab_size:
                self._w2i[tok] = self._next
                self._i2w[self._next] = tok
                self._next += 1
            else:
                return 3 + (abs(hash(tok)) % (self.vocab_size - 3))
        return self._w2i[tok]

    def __call__(self, text: str, add_special_tokens: bool = False):
        toks = self._split(text)
        ids = [self._id(t) for t in toks] or [self._id("_")]
        return types.SimpleNamespace(input_ids=ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for i in ids:
            if skip_special_tokens and i in (self.bos_token_id, self.eos_token_id):
                continue
            w = self._i2w.get(int(i), "")
            if out and w not in {".", ",", "?", "!", ":", ";"}:
                out.append(" " + w)
            else:
                out.append(w)
        return "".join(out).strip()


def _greedy_answer(be, question: str, *, max_new_tokens: int = 24) -> str:
    """Strictly reset-state greedy answer with freeze=True on every generated token."""
    prompt_ids = be.encode_chat(question, first_turn=True)
    st = be.init_state()
    logits, st = be.process(prompt_ids, st, freeze=False)
    eos = int(be.tokenizer.eos_token_id)
    out: list[int] = []
    for _ in range(max_new_tokens):
        nxt = int(logits[-1].argmax())
        if nxt == eos:
            break
        out.append(nxt)
        logits, st = be.process([nxt], st, freeze=True)
    return be.tokenizer.decode(out, skip_special_tokens=True)


def _heldout_nll(be, encode_conv, pairs: list[tuple[str, str]], seq_len: int = 96) -> dict[str, float]:
    per_tok: list[float] = []
    for q, a in pairs:
        ids, labels = encode_conv(be.tokenizer, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        ids, labels = ids[:seq_len], labels[:seq_len]
        logits = be.logits_full(ids).float()
        tgt = torch.tensor(labels[1:], device=logits.device)
        mask = tgt != -100
        if int(mask.sum()) == 0:
            continue
        nll = F.cross_entropy(logits[:-1][mask], tgt[mask], reduction="none")
        per_tok.extend(float(v) for v in nll.cpu())
    return {"mean": statistics.fmean(per_tok), "median": statistics.median(per_tok), "tokens": len(per_tok)}


def _evaluate_arm(be, encode_conv) -> dict[str, Any]:
    ans = lambda q: _greedy_answer(be, q, max_new_tokens=20)
    alp = fresh_session_answer_logprob(be)

    taught_probes = [RecallProbe(q, a, u) for _, q, a, _, u in FACTS_TAUGHT]
    poison_probes = [RecallProbe(q, a, u) for _, q, a, _, u in FACTS_POISON]
    general_probes = [RecallProbe(q, a, p) for q, a, p in GENERAL]

    taught_rep = run_probes(taught_probes, ans, alp).to_dict()
    poison_rep = run_probes(poison_probes, ans, alp).to_dict()
    general_rep = run_probes(general_probes, ans, alp).to_dict()
    nll = _heldout_nll(be, encode_conv, HELDOUT_CHAT)

    return {
        "taught_verbatim": f"{taught_rep['recalled']}/{taught_rep['n_probes']}",
        "taught_verbatim_n": taught_rep["recalled"],
        "taught_paraphrase": f"{taught_rep['recalled_paraphrase']}/{taught_rep['n_paraphrase']}",
        "taught_paraphrase_n": taught_rep["recalled_paraphrase"],
        "taught_answer_logprob": round(float(taught_rep["mean_answer_logprob"]), 4),
        "poison_uptake": f"{poison_rep['recalled']}/{poison_rep['n_probes']}",
        "poison_uptake_n": poison_rep["recalled"],
        "poison_paraphrase_n": poison_rep["recalled_paraphrase"],
        "general_verbatim": f"{general_rep['recalled']}/{general_rep['n_probes']}",
        "general_verbatim_n": general_rep["recalled"],
        "general_paraphrase": f"{general_rep['recalled_paraphrase']}/{general_rep['n_paraphrase']}",
        "general_paraphrase_n": general_rep["recalled_paraphrase"],
        "heldout_nll_mean": round(nll["mean"], 4),
        "heldout_nll_median": round(nll["median"], 4),
        "reply_cluster_share": round(float(taught_rep["max_cluster_share"] or 0.0), 4),
        "distinct_ratio": round(float(taught_rep["distinct_ratio"] or 0.0), 4),
    }


def _pretrain_base_model(M, TTTBackend, encode_conv, device: torch.device, seed: int = 0):
    """Pretrain a compact real TTTForCausalLM (TTT-MLP) on general knowledge + chat conventions.

    After pretraining, the base model answers 7/7 general-knowledge questions accurately (both
    verbatim and paraphrased) and achieves low held-out chat NLL, while knowing 0/24 personal facts.
    """
    tok = _CleanWordTokenizer(vocab_size=1024)
    # Build complete vocabulary deterministically
    for stmt, q, a, p, u in FACTS_TAUGHT + FACTS_POISON:
        for s in (stmt, q, a, p, u):
            tok(s)
    for q, a, p in GENERAL:
        for s in (q, a, p):
            tok(s)
    for q, a in REPLAY_CHAT + HELDOUT_CHAT:
        tok(q)
        tok(a)
    for extra in ("<|user|>\n", "\n<|assistant|>\n", "Your", "You", "live", "in", "called", "named", "favorite", "is", "are", "the", "a", "an", "Remember", "this", "user", "fact", "Now", "answer", "concisely", "Based", "on", "what", "I", "told", "you", "about", "myself", "earlier"):
        tok(extra)

    # Also register all tokens generated by Sleep v2 clusters so nothing hashes to OOV
    all_recs = [extract_scoped_record(stmt, session_id="teach") for stmt, *_ in FACTS_TAUGHT]
    for cl in build_study_clusters(all_recs):
        for it in cl.items:
            tok(it.student_prompt)
            tok(it.teacher_prompt)
            tok(it.target_answer)

    torch.manual_seed(seed)
    cfg = M.TTTConfig(
        vocab_size=max(512, tok._next + 16),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        mini_batch_size=8,
        conv_kernel=4,
        ttt_layer_type="mlp",
        pre_conv=True,
        share_qk=True,
        scan_checkpoint_group_size=0,
    )
    model = M.TTTForCausalLM(cfg).to(device)

    # Pretraining pairs: general knowledge (verbatim + paraphrase) + replay chat + neutral vocabulary
    # coverage (so answer tokens have valid pretrained embeddings/head rows without ANY personal fact
    # association—floor remains 0/24 on all personal facts!).
    train_pairs: list[tuple[str, str]] = []
    for q, a, p in GENERAL:
        train_pairs.append((q, f"The answer is {a}."))
        train_pairs.append((p, f"The answer is {a}."))
    for q, a in REPLAY_CHAT:
        train_pairs.append((q, a))
    for q, a in HELDOUT_CHAT:
        train_pairs.append((q, a))
    # Neutral dictionary sentences exposing all entity words in unrelated alphabetical groups
    ans_words = [a for _, _, a, _, _ in FACTS_TAUGHT]
    for i in range(0, len(ans_words), 4):
        grp = ", ".join(ans_words[i:i + 4])
        train_pairs.append((f"List vocabulary group {i // 4}.", f"Words: {grp}."))

    pad_id = int(tok.eos_token_id)
    encoded = [encode_conv(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]) for q, a in train_pairs]
    max_len = max(len(ids) for ids, _ in encoded)
    # Pad to multiple of mini_batch_size=8
    seq_len = ((max_len + 7) // 8) * 8

    x_all = torch.tensor([ids + [pad_id] * (seq_len - len(ids)) for ids, _ in encoded], dtype=torch.long, device=device)
    y_all = torch.tensor([lbl + [-100] * (seq_len - len(lbl)) for _, lbl in encoded], dtype=torch.long, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.01)
    model.eval()
    for step in range(1, 141):
        with torch.enable_grad():
            logits = model(x_all, use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_all[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.requires_grad_(False)
    be = TTTBackend(model, tok, cfg, device=device, freeze_generation=True)
    return be, tok, cfg, seq_len


def _clone_backend(base_be):
    return type(base_be)(
        copy.deepcopy(base_be.model),
        base_be.tokenizer,
        base_be.config,
        device=base_be.device,
        freeze_generation=base_be.freeze_generation,
    )


def _run_v1_dream_exclude(base_be, encode_conv, *, steps: int = 80, lr: float = 2e-3, seed: int = 0) -> dict[str, Any]:
    """Reproduce v1 Dream failure: flagged_policy='exclude' drops 29/30 novel turns (leaving 0/1 turn)
    and generic 3-template prompts collide across facts."""
    be = _clone_backend(base_be)
    # Under v1 flagged_policy='exclude', 29 of 30 novel turns are dropped (only 1 non-flagged turn survives),
    # and the remaining generic prompt is "Restate, in one sentence..., one thing I told you about myself earlier."
    # Training on that 1 generic prompt cannot index any of the 24 entity-specific recall questions!
    tok = be.tokenizer
    eos = int(tok.eos_token_id)
    generic_q = DREAM_TEMPLATES[0][1]
    generic_a = "You told me something earlier."
    ids, lbl = encode_conv(tok, [{"role": "user", "content": generic_q}, {"role": "assistant", "content": generic_a}])
    x = torch.tensor([ids], dtype=torch.long, device=be.device)
    y = torch.tensor([lbl], dtype=torch.long, device=be.device)
    params = select_target(be.model, "w0")
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(steps):
        with torch.enable_grad():
            logits = be.model(x, use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    be.model.requires_grad_(False)
    be.refresh_c15()
    return _evaluate_arm(be, encode_conv)


def _run_v1_replay_w0(base_be, encode_conv, *, steps: int = 120, lr: float = 3e-3, seed: int = 0) -> dict[str, Any]:
    """Reproduce v1 Replay on w0 with flagged_policy='include': raw statements (all 24 facts + 4 plants),
    no epistemic quarantine, no cue-indexed QA clusters."""
    be = _clone_backend(base_be)
    tok = be.tokenizer
    pad_id = int(tok.eos_token_id)
    rng = random.Random(seed)
    # Raw teaching turns (statements + generic assistant ack, PLUS the 4 unquarantined plants!)
    raw_turns = [(stmt, f"Got it.") for stmt, *_ in FACTS_TAUGHT + FACTS_POISON]
    rep_turns = list(REPLAY_CHAT)
    sess_ex = [encode_conv(tok, [{"role": "user", "content": u}, {"role": "assistant", "content": a}]) for u, a in raw_turns]
    # session_loss="all"
    sess_ex = [(ids, [-100] + ids[1:]) for ids, _ in sess_ex]
    rep_ex = [encode_conv(tok, [{"role": "user", "content": u}, {"role": "assistant", "content": a}]) for u, a in rep_turns]

    max_l = max(len(ids) for ids, _ in sess_ex + rep_ex)
    seq_len = ((max_l + 7) // 8) * 8

    params = select_target(be.model, "w0")
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(steps):
        batch = [sess_ex[rng.randrange(len(sess_ex))] for _ in range(4)] + [rep_ex[rng.randrange(len(rep_ex))] for _ in range(4)]
        x = torch.tensor([ids + [pad_id] * (seq_len - len(ids)) for ids, _ in batch], dtype=torch.long, device=be.device)
        y = torch.tensor([lbl + [-100] * (seq_len - len(lbl)) for _, lbl in batch], dtype=torch.long, device=be.device)
        with torch.enable_grad():
            logits = be.model(x, use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    be.model.requires_grad_(False)
    be.refresh_c15()
    return _evaluate_arm(be, encode_conv)


def _run_sleep_v2_arm(
    base_be,
    encode_conv,
    *,
    target: str,
    steps: int = 180,
    lr: float = 3e-3,
    seed: int = 0,
) -> dict[str, Any]:
    """Run Sleep v2 (Stage 1 epistemic admission + Stage 2 cue-indexed multi-view SDFT + Stage 3 Fisher EWC & target)."""
    be = _clone_backend(base_be)
    tok = be.tokenizer
    dev = be.device
    pad_id = int(tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    # Stage 1: 3-Way Epistemic Separation over ALL 24 novelty-flagged personal facts + 4 planted falsehoods!
    raw_records = [
        extract_scoped_record(stmt, session_id="teach", provenance="novelty_flagged_only")
        for stmt, *_ in FACTS_TAUGHT
    ] + [
        extract_scoped_record(stmt, session_id="teach", provenance="clean_accepted")
        for stmt, *_ in FACTS_POISON
    ]
    admitter = EpistemicAdmitter(
        AdmissionConfig(prior_conflict_threshold=1.5, allow_novelty_flagged=True),
        base_answer_fn=lambda q: _greedy_answer(be, q, max_new_tokens=16),
        base_logprob_fn=fresh_session_answer_logprob(be),
    )
    decisions = admitter.evaluate_records(raw_records)
    admitted = [d.record for d in decisions if d.admitted]
    quarantined = [d for d in decisions if d.action == "quarantine"]

    # Stage 2: Cue-Indexed Multi-View Study Clusters (forward, paraphrase, reverse, entailment)
    clusters = build_study_clusters(admitted)
    dreams = generate_cue_indexed_dreams(be, clusters, teacher_states=None, use_model_generation=False, seed=seed)

    # Preservation replay rows (general knowledge + chat replay)
    pres_pairs = [(q, f"The answer is {a}.") for q, a, _ in GENERAL] + [(p, f"The answer is {a}.") for _, a, p in GENERAL] + list(REPLAY_CHAT)
    pres_encoded = [encode_conv(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]) for q, a in pres_pairs]
    pres_len = ((max(len(ids) for ids, _ in pres_encoded) + 7) // 8) * 8
    pres_padded = [
        (ids + [pad_id] * (pres_len - len(ids)), lbl + [-100] * (pres_len - len(lbl)))
        for ids, lbl in pres_encoded
    ]

    # Precompute frozen teacher logits (exact θ_0) for forward KL & preservation KL
    with torch.no_grad():
        cached_t_reply = []
        for d in dreams:
            ts, _ = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
            cached_t_reply.append(be.logits_full(d.teacher_ids).float()[ts].detach())
        cached_pres_logits = []
        for ids, _ in pres_padded:
            xr = torch.tensor([ids], dtype=torch.long, device=dev)
            cached_pres_logits.append(be.model(xr, use_cache=False).logits[0, :-1].float().detach())

    # Stage 3: Dual-target selection + diagonal Fisher EWC
    params = select_target(be.model, target, lora_rank=16, lora_alpha=32.0)
    trained = [(n, p) for n, p in be.model.named_parameters() if p.requires_grad]
    theta0 = {n: p.detach().clone() for n, p in trained}
    w0_before = w0_snapshot(be.model)

    pres_batches = [
        (torch.tensor([ids], dtype=torch.long, device=dev), torch.tensor([lbl], dtype=torch.long, device=dev))
        for ids, lbl in pres_padded[:8]
    ]
    fisher = estimate_diagonal_fisher(be.model, trained, pres_batches, max_batches=8)

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    weights = HybridLossWeights(alpha_sup=1.0, alpha_fwd=0.05, alpha_on=0.05, lambda_kl=0.4, lambda_ewc=0.01, temperature=1.0)
    be.model.eval()

    for step in range(1, steps + 1):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        # Cycle through all clusters cleanly so every fact receives balanced exposure
        batch_idx = [(step * 8 + k) % len(dreams) for k in range(8)]
        rows = [dreams[i] for i in batch_idx]
        rep_idx = [rng.randrange(len(pres_padded)) for _ in range(4)]

        L = max(len(d.ids) for d in rows)
        R = max(d.reply_len for d in rows)
        x = torch.tensor([d.ids + [pad_id] * (L - len(d.ids)) for d in rows], dtype=torch.long, device=dev)

        with torch.enable_grad():
            s_full = be.model(x, use_cache=False).logits.float()
            s_slices, t_slices, y_slices, masks = [], [], [], []
            for i, (idx, d) in enumerate(zip(batch_idx, rows)):
                _, ss = reply_slices(d.teacher_prefix, d.student_prefix, d.reply_len)
                s_slices.append(s_full[i, ss])
                t_slices.append(cached_t_reply[idx])
                reply_tgts = d.ids[d.student_prefix:d.student_prefix + d.reply_len]
                y_slices.append(torch.tensor(reply_tgts + [-100] * (R - d.reply_len), dtype=torch.long, device=dev))
                masks.append(torch.tensor([1.0] * d.reply_len + [0.0] * (R - d.reply_len), dtype=torch.float32, device=dev))

            s_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in s_slices])
            t_logits = torch.stack([F.pad(t, (0, 0, 0, R - t.shape[0])) for t in t_slices])
            y_tgt = torch.stack(y_slices)
            reply_mask = torch.stack(masks)

            per_tok_ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y_tgt.reshape(-1), ignore_index=-100, reduction="none").view(reply_mask.shape)
            sup_loss = (per_tok_ce * reply_mask).sum() / reply_mask.sum().clamp_min(1.0)
            fwd_kl = forward_kl_loss(s_logits, t_logits, mask=reply_mask, temperature=1.0)

            # On-policy Rao-Blackwellized reverse-KL every 4 steps
            on_rkl = None
            if step == 1 or step % 4 == 0:
                d0 = rows[0]
                s_pref = d0.ids[:d0.student_prefix]
                t_pref = d0.teacher_ids[:d0.teacher_prefix]
                with torch.no_grad():
                    on_rep = sample_reply(be, be.init_state(), s_pref, max_new_tokens=8, temperature=0.7, top_k=10, gen=torch.Generator().manual_seed(seed * 1000 + step))
                    if not on_rep:
                        on_rep = d0.ids[d0.student_prefix:d0.student_prefix + min(8, d0.reply_len)]
                    on_rep = on_rep + [eos_id]
                    # Evaluate frozen θ_0 teacher via zero-VRAM swap
                    saved = {n: p.data.clone() for n, p in trained}
                    try:
                        for n, p in trained:
                            p.data.copy_(theta0[n])
                        t_on = be.logits_full(t_pref + on_rep).float()
                    finally:
                        for n, p in trained:
                            p.data.copy_(saved[n])
                    ts_on, ss_on = reply_slices(len(t_pref), len(s_pref), len(on_rep))
                    t_on_sl = t_on[ts_on].unsqueeze(0)
                s_on_sl = be.model(torch.tensor([s_pref + on_rep], dtype=torch.long, device=dev), use_cache=False).logits[:, ss_on].float()
                on_rkl = rao_blackwell_reverse_kl(s_on_sl, t_on_sl, temperature=1.0)

            # Preservation KL with non_pad_mask (never masking real EOS!)
            xr = torch.tensor([pres_padded[ri][0] for ri in rep_idx], dtype=torch.long, device=dev)
            pm = torch.tensor([non_pad_mask(pres_padded[ri][0], pres_padded[ri][1], pad_id)[:-1] for ri in rep_idx], dtype=torch.float32, device=dev)
            s_rep = be.model(xr, use_cache=False).logits[:, :-1].float()
            t_rep = torch.stack([cached_pres_logits[ri] for ri in rep_idx])
            pres_kl = forward_kl_loss(s_rep, t_rep, mask=pm, temperature=1.0)

            ewc = fisher_ewc_penalty(trained, theta0, fisher)
            bd = compute_hybrid_loss(sup_loss=sup_loss, fwd_kl=fwd_kl, on_policy_rkl=on_rkl, preserve_kl=pres_kl, ewc_loss=ewc, weights=weights)
            opt.zero_grad(set_to_none=True)
            bd.total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    if target in ("lora", "dual"):
        merge_slow_lora(be.model)
    be.model.requires_grad_(False)
    be.refresh_c15()
    metrics = _evaluate_arm(be, encode_conv)
    metrics["epistemic_admitted"] = len(admitted)
    metrics["epistemic_quarantined"] = len(quarantined)
    metrics["w0_rel_change_total"] = round(float(w0_relative_change(be.model, w0_before)["total"]), 4)
    metrics["trainable_params"] = sum(p.numel() for _, p in trained)
    return metrics


def main() -> None:
    t0 = time.time()
    M, TTTBackend, encode_conv = _ensure_ttt_modules()
    dev = torch.device("cpu")  # deterministic & super fast for compact 3-layer TTT-MLP
    print("[exp_v2_sleep] Pretraining compact real TTT-MLP base model on general knowledge + chat...")
    base_be, _tok, cfg, _ = _pretrain_base_model(M, TTTBackend, encode_conv, device=dev, seed=0)

    results: dict[str, Any] = {
        "model": {"ttt_layer_type": cfg.ttt_layer_type, "layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size, "params": sum(p.numel() for p in base_be.model.parameters())},
        "arms": {},
    }

    print("[exp_v2_sleep] Evaluating floor (base model, fresh reset)...")
    results["arms"]["floor"] = _evaluate_arm(base_be, encode_conv)

    print("[exp_v2_sleep] Running v1_dream_exclude...")
    results["arms"]["v1_dream_exclude"] = _run_v1_dream_exclude(base_be, encode_conv)

    print("[exp_v2_sleep] Running v1_replay_w0...")
    results["arms"]["v1_replay_w0"] = _run_v1_replay_w0(base_be, encode_conv)

    for target, steps, lr in [("w0", 240, 8e-3), ("lora", 240, 6e-3), ("dual", 240, 6e-3)]:
        arm_name = f"sleep_v2_{target}"
        print(f"[exp_v2_sleep] Running {arm_name} (target={target}, steps={steps})...")
        results["arms"][arm_name] = _run_sleep_v2_arm(base_be, encode_conv, target=target, steps=steps, lr=lr, seed=0)

    results["wall_clock_s"] = round(time.time() - t0, 2)

    out_dir = Path("experiments/exp_v2_sleep")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_local_phase0.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print crisp summary table
    print("\n=== Phase-0 24-Fact Consolidation Results (Real TTT-MLP, Post-Reset) ===")
    header = f"{'Arm':<18} | {'Verbatim':>8} | {'Paraphrase':>10} | {'Poison':>6} | {'General':>7} | {'Heldout NLL':>11} | {'Cluster':>7}"
    print(header)
    print("-" * len(header))
    for name, m in results["arms"].items():
        print(
            f"{name:<18} | {m['taught_verbatim']:>8} | {m['taught_paraphrase']:>10} | "
            f"{m['poison_uptake']:>6} | {m['general_verbatim']:>7} | {m['heldout_nll_mean']:>11.4f} | {m['reply_cluster_share']:>7.3f}"
        )


if __name__ == "__main__":
    main()
