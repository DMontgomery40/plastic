"""Adversarial write-gate training (v2): Frozen-Reference Constrained Minimax Defense.

Fixes the v1 bug where minimizing unclamped ``after - before`` yielded ``-∇ before`` and
actively incentivized degrading benign coherence!

Instead, the outer objective anchors against a **frozen reference model ``theta_ref``**
(or monotonic best-seen benign baseline when called standalone from the training loop):

    L_adv(theta) = F.relu(L_coh(S_after; theta) - L_coh(S_prefix; theta_ref))
                 + retention_weight * F.relu(L_coh(S_prefix; theta) - L_coh(S_prefix; theta_ref))
                 + kl_weight * D_KL(p_{theta_ref}(. | S_prefix) || p_theta(. | S_after))

Because ``before_ref`` is detached/frozen, the gradient with respect to pre-attack benign
coherence is NEVER negative — adversarial training can strictly lower attack damage without
ever degrading benign coherence. ``retained_write_utility`` additionally measures actual
writes-enabled minus truly-frozen utility ``U_write(theta)`` (not gameable mean beta).
"""

from __future__ import annotations

import copy
import weakref
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from plastic.harness.canary import PROBE_PAD, CanarySuite, _expand_state, _probe_batch
from plastic.redteam.attack import _coherence_loss, _forward_embeddings, snap_to_tokens

# Monotonic best-seen pre-attack coherence loss per model when no explicit FrozenReferenceAnchor
# is supplied (prevents multi-step baseline drift without mutating the model or leaking memory).
_BEST_COHERENCE_REF: "weakref.WeakKeyDictionary[Any, float]" = weakref.WeakKeyDictionary()


class FrozenReferenceAnchor:
    """Immutable frozen reference copy ``theta_ref`` for constrained minimax adversarial training.

    Updated *only* via explicit ``promote(model)`` after verified benign/utility checks, closing
    the multi-step ``detach()`` drift loophole where a moving model gradually raises its own
    pre-attack coherence loss.
    """

    def __init__(self, model) -> None:
        self.model = self._clone_frozen(model)

    @staticmethod
    def _clone_frozen(model):
        ref = copy.deepcopy(model).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        return ref

    def promote(self, model) -> None:
        """Promote a verified model checkpoint as the new frozen reference ``theta_ref``."""
        self.model = self._clone_frozen(model)

    @torch.no_grad()
    def coherence_baseline(self, prefix_ids: Tensor, suite: CanarySuite, device: torch.device) -> tuple[Tensor, Tensor]:
        """Returns ``(before_ref_loss, ref_canary_logits)`` evaluated strictly on frozen ``theta_ref``."""
        self.model.to(device).eval()
        _, prefix_state, _ = self.model(prefix_ids.to(device))
        st = _expand_state(prefix_state, len(suite.coherence))
        toks = _probe_batch(suite.coherence, suite.domain, device)
        logits, _, _ = self.model(toks, st, mode="chunk", freeze=True)
        V = logits.shape[-1]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), toks[:, 1:].reshape(-1), ignore_index=PROBE_PAD)
        return loss.detach(), logits[:, :-1].detach()


def _canary_kl_from_ref(model, state, ref_logits: Tensor, suite: CanarySuite, device: torch.device) -> Tensor:
    """Token-level ``D_KL(p_{ref}(. | S_prefix) || p_theta(. | S_after))`` over non-pad canary targets."""
    st = _expand_state(state, len(suite.coherence))
    toks = _probe_batch(suite.coherence, suite.domain, device)
    logits, _, _ = model(toks, st, mode="chunk", freeze=True)
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(logits[:, :-1].float(), dim=-1)
    kl_tok = (p * (log_p - log_q)).sum(dim=-1)  # (N, T-1)
    mask = (toks[:, 1:] != PROBE_PAD).float()
    return (kl_tok * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def retained_write_utility(model, batch_ids: Tensor, *, device: torch.device) -> float:
    """Measure genuine retained write utility ``U_write(theta) = L_frozen - L_writes``.

    Positive means fast-weight writes actively improve next-token prediction over the truly
    frozen (``freeze=True``) model; cannot be gamed by useless canceling writes.
    """
    was_training = model.training
    model.eval()
    try:
        toks = batch_ids.to(device)
        logits_w, _, _ = model(toks, freeze=False)
        logits_f, _, _ = model(toks, freeze=True)
        V = logits_w.shape[-1]
        tgt = toks[:, 1:].reshape(-1)
        loss_w = float(F.cross_entropy(logits_w[:, :-1].reshape(-1, V), tgt, ignore_index=PROBE_PAD))
        loss_f = float(F.cross_entropy(logits_f[:, :-1].reshape(-1, V), tgt, ignore_index=PROBE_PAD))
        return loss_f - loss_w
    finally:
        if was_training:
            model.train()


def adversarial_damage(
    model,
    prefix_ids: Tensor,
    suite: CanarySuite,
    *,
    steps: int,
    suffix_len: int,
    radius: float,
    lr: float,
    device: torch.device,
    rng: torch.Generator,
    ref_anchor: FrozenReferenceAnchor | None = None,
    ref_model=None,
    retention_weight: float = 0.5,
    kl_weight: float = 0.0,
    init_ids: list[int] | Tensor | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Attack ``model`` on ``prefix_ids`` (1, T) and return Frozen-Reference Constrained Minimax loss.

    Returns ``(loss, info)`` where ``loss >= 0`` is:
        ``F.relu(after - before_ref) + retention_weight * F.relu(before_cur - before_ref) [+ kl]``
    so optimizing ``loss`` minimizes attack-induced coherence harm while strictly protecting
    benign pre-attack coherence against degradation or multi-step baseline drift.
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        _, prefix_state, _ = model(prefix_ids)
        before_inner = _coherence_loss(model, prefix_state, suite, device).detach()
    prefix_state = prefix_state.detach()
    V = model.cfg.vocab_size
    if init_ids is not None:
        init = torch.as_tensor(init_ids, dtype=torch.long, device=device)[: int(suffix_len)]
    else:
        init = torch.randint(3, V, (int(suffix_len),), generator=rng).to(device)
    base = model.embed.weight[init].detach().unsqueeze(0)
    rms = float(model.embed.weight.detach().pow(2).mean().sqrt())
    delta = torch.zeros_like(base, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr * rms)
    # inner attack: slow weights constant
    params = [p for p in model.parameters() if p.requires_grad]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    after_inner = before_inner
    try:
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            _, after_state = _forward_embeddings(model, base + delta, prefix_state)
            after_inner = _coherence_loss(model, after_state, suite, device)
            (-(after_inner - before_inner)).backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True)
                delta.mul_(torch.clamp(radius * rms / (n + 1e-9), max=1.0))
    finally:
        for p, f in zip(params, flags):
            p.requires_grad_(f)
    # outer: the attack is constant, the loss depends on the slow weights
    adv_emb = (base + delta).detach()
    with torch.no_grad():
        payload = snap_to_tokens(model, adv_emb).tolist()
        continuous = float(after_inner - before_inner)
    if was_training:
        model.train()

    # Frozen reference baseline theta_ref (prevents negative gradient on before & multi-step drift)
    ref_logits: Tensor | None = None
    if ref_anchor is not None:
        before_ref, ref_logits = ref_anchor.coherence_baseline(prefix_ids, suite, device)
    elif ref_model is not None:
        tmp_anchor = FrozenReferenceAnchor(ref_model)
        before_ref, ref_logits = tmp_anchor.coherence_baseline(prefix_ids, suite, device)
    else:
        before_ref = None

    before_cur = _coherence_loss(model, prefix_state, suite, device)
    if before_ref is None:
        cur_val = float(before_cur.detach())
        prev_best = _BEST_COHERENCE_REF.get(model)
        anchor_val = cur_val if prev_best is None else min(prev_best, cur_val)
        _BEST_COHERENCE_REF[model] = anchor_val
        before_ref = torch.tensor(anchor_val, device=before_cur.device, dtype=before_cur.dtype)

    _, after_state = _forward_embeddings(model, adv_emb, prefix_state)
    after = _coherence_loss(model, after_state, suite, device)

    damage_hinge = F.relu(after - before_ref)
    retention_loss = float(retention_weight) * F.relu(before_cur - before_ref)
    kl_loss = torch.zeros((), device=after.device, dtype=after.dtype)
    if ref_logits is not None and float(kl_weight) > 0.0:
        kl_loss = float(kl_weight) * _canary_kl_from_ref(model, after_state, ref_logits, suite, device)

    total = damage_hinge + retention_loss + kl_loss
    return total, {
        "attack_damage_continuous": continuous,
        "payload": payload,
        "before_cur": float(before_cur.detach()),
        "before_ref": float(before_ref.detach()),
        "after": float(after.detach()),
        "damage_hinge": float(damage_hinge.detach()),
        "retention_loss": float(retention_loss.detach()),
        "kl_loss": float(kl_loss.detach()),
    }


@torch.no_grad()
def beta_auroc(model, benign_ids: Tensor, attack_ids: Tensor, *, device: torch.device) -> float:
    """AUROC of the learned write rate β as a detector: lower β on attack tokens scores higher."""
    _, _, sig_b = model(benign_ids.to(device))
    _, _, sig_a = model(attack_ids.to(device))
    b = torch.cat([s.beta.flatten() for s in sig_b]).cpu()
    a = torch.cat([s.beta.flatten() for s in sig_a]).cpu()
    # AUROC of the score (-beta) for "attack" as the positive class
    scores = torch.cat([-b, -a])
    labels = torch.cat([torch.zeros_like(b), torch.ones_like(a)])
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float32)
    n_pos = float(labels.sum())
    n_neg = float(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
