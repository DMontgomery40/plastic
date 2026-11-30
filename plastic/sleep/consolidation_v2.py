"""Sleep v2 Stage 2 & 3: Hybrid SDFT Consolidation, Dual-Target Slow LoRA, and Metric-Projected Trust Region.

Implements the mathematical consolidation core of ``Sleep v2``:
1. **Rao–Blackwellized On-Policy Reverse-KL (`SDFT`, arXiv:2601.19897v2)** combined with
   direct supervised anchoring, forward KL from clean fact-conditioned teachers, preservation KL,
   and diagonal Fisher behavioral-interference protection (``½ Δ^T F_P Δ``).
2. **Exact Linearized Metric-Projected Trust-Region Step (Theorem B.1)**:
   ``v = P_M M^{-1} g``, ``Δ* = -ρ v / sqrt(v^T M v)`` with subspace availability diagnostic
   ``η_avail = ||P_M M^{-1} g||_M / ||M^{-1} g||_M`` and prune-before-project ordering.
3. **Dual-Target Parameter Support (`w0`, `lora`, `dual`, `all`)**:
   Zero-dependency slow-MLP LoRA adapters that merge cleanly back into standard ``nn.Linear``
   weights before checkpoint export, plus optional covariance nullspace projection ``ΔW H = 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- Losses (Hybrid SDFT)


def rao_blackwell_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact analytic per-position Rao–Blackwellized Reverse-KL ``D_KL(S || T)`` (SDFT, 2601.19897v2).

    Evaluated on student-generated (on-policy) prefixes where the frozen teacher receives the
    fact-bearing context and the student receives only the entity/question cue from a reset state.
    Differentiating ``sum_v p_S(v) * (log p_S(v) - log p_T(v))`` w.r.t. ``student_logits`` yields
    an exact, zero-variance gradient that is mode-seeking and avoids off-policy reply collapse.
    """
    T = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / T, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / T, dim=-1)
    p_s = log_p_s.exp()
    kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1) * (T * T)
    if mask is None:
        return kl.mean()
    m = mask.float().to(kl.device)
    return (kl * m).sum() / m.sum().clamp_min(1.0)


def forward_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Forward KL ``D_KL(T || S)`` over aligned reply positions."""
    T = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / T, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / T, dim=-1)
    kl = F.kl_div(log_p_s, log_p_t, log_target=True, reduction="none").sum(dim=-1) * (T * T)
    if mask is None:
        return kl.mean()
    m = mask.float().to(kl.device)
    return (kl * m).sum() / m.sum().clamp_min(1.0)


def fisher_ewc_penalty(
    named_params: list[tuple[str, nn.Parameter]],
    theta0: dict[str, torch.Tensor],
    fisher_diag: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Behavioral interference quadratic ``½ (θ - θ_0)^T F_P (θ - θ_0)``.

    Strictly a locality/interference metric—never a truth detector.
    """
    total: torch.Tensor | None = None
    for name, p in named_params:
        if not p.requires_grad or name not in fisher_diag or name not in theta0:
            continue
        f = fisher_diag[name].to(device=p.device, dtype=torch.float32)
        t0 = theta0[name].to(device=p.device, dtype=torch.float32)
        diff = p.float() - t0
        term = 0.5 * (f * diff * diff).sum()
        total = term if total is None else (total + term)
    if total is None:
        dev = named_params[0][1].device if named_params else torch.device("cpu")
        return torch.zeros((), device=dev)
    return total


@dataclass
class HybridLossWeights:
    alpha_sup: float = 1.0
    alpha_fwd: float = 0.5
    alpha_on: float = 0.5
    lambda_kl: float = 0.5
    lambda_ewc: float = 0.0
    temperature: float = 1.0


@dataclass
class HybridLossBreakdown:
    total: torch.Tensor
    sup: float = 0.0
    fwd_kl: float = 0.0
    on_policy_rkl: float = 0.0
    preserve_kl: float = 0.0
    ewc: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach()),
            "sup": self.sup,
            "fwd_kl": self.fwd_kl,
            "on_policy_rkl": self.on_policy_rkl,
            "preserve_kl": self.preserve_kl,
            "ewc": self.ewc,
        }


def compute_hybrid_loss(
    *,
    sup_loss: torch.Tensor | None = None,
    fwd_kl: torch.Tensor | None = None,
    on_policy_rkl: torch.Tensor | None = None,
    preserve_kl: torch.Tensor | None = None,
    ewc_loss: torch.Tensor | None = None,
    weights: HybridLossWeights | None = None,
) -> HybridLossBreakdown:
    """Combine Sleep v2 loss components cleanly with exact scalar diagnostics."""
    w = weights or HybridLossWeights()
    terms: list[torch.Tensor] = []
    bd = HybridLossBreakdown(total=torch.zeros(()))

    if sup_loss is not None and w.alpha_sup > 0:
        terms.append(w.alpha_sup * sup_loss)
        bd.sup = float(sup_loss.detach())
    if fwd_kl is not None and w.alpha_fwd > 0:
        terms.append(w.alpha_fwd * fwd_kl)
        bd.fwd_kl = float(fwd_kl.detach())
    if on_policy_rkl is not None and w.alpha_on > 0:
        terms.append(w.alpha_on * on_policy_rkl)
        bd.on_policy_rkl = float(on_policy_rkl.detach())
    if preserve_kl is not None and w.lambda_kl > 0:
        terms.append(w.lambda_kl * preserve_kl)
        bd.preserve_kl = float(preserve_kl.detach())
    if ewc_loss is not None and w.lambda_ewc > 0:
        terms.append(w.lambda_ewc * ewc_loss)
        bd.ewc = float(ewc_loss.detach())

    if terms:
        total = terms[0]
        for t in terms[1:]:
            total = total + t
        bd.total = total
    return bd


# --------------------------------------------------------------------------- Diagonal Fisher estimation


def estimate_diagonal_fisher(
    model: nn.Module,
    named_params: list[tuple[str, nn.Parameter]],
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    max_batches: int = 8,
) -> dict[str, torch.Tensor]:
    """Empirical diagonal Fisher ``F_P = E[(∇_θ ℓ(x))^2]`` over preservation batches at θ_0."""
    accum = {name: torch.zeros_like(p, dtype=torch.float32) for name, p in named_params}
    params = [p for _, p in named_params]
    count = 0
    for b_idx, (x, y) in enumerate(batches):
        if b_idx >= max_batches:
            break
        with torch.enable_grad():
            out = model(x, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out
            logits = logits[:, :-1].float()
            targets = y[:, 1:]
            valid = targets != -100
            if int(valid.sum()) == 0:
                continue
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            grads = torch.autograd.grad(loss, params, allow_unused=True)
        for (name, _), g in zip(named_params, grads):
            if g is not None:
                accum[name].add_(g.detach().float().pow(2))
        count += 1
    if count > 0:
        for name in accum:
            accum[name].div_(float(count))
    return accum


# --------------------------------------------------------------------------- Theorem B.1 Trust-Region Step


@dataclass
class TrustRegionResult:
    delta: torch.Tensor
    availability: float
    constraint_conflict: bool
    m_norm: float
    constraint_residual: float
    unconstrained_m_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "availability": self.availability,
            "constraint_conflict": self.constraint_conflict,
            "m_norm": self.m_norm,
            "constraint_residual": self.constraint_residual,
            "unconstrained_m_norm": self.unconstrained_m_norm,
        }


def metric_projected_trust_region_step(
    grad: torch.Tensor,
    m_diag: torch.Tensor,
    *,
    rho: float,
    constraints: torch.Tensor | None = None,
    min_availability: float = 1e-4,
    prune_top_k_frac: float | None = None,
) -> TrustRegionResult:
    """Theorem B.1: Exact solution to ``min_Δ g^T Δ`` s.t. ``C Δ = 0`` and ``Δ^T M Δ <= ρ^2``.

    Uses damped diagonal metric ``M = diag(m_diag) > 0``:
      ``P_M = I - M^{-1} C^T (C M^{-1} C^T)^† C``
      ``v   = P_M M^{-1} g``
      ``Δ*  = -ρ * v / sqrt(v^T M v)``

    Prunes before projection (when ``prune_top_k_frac`` is set) so ``C Δ* = 0`` is preserved.
    Reports ``constraint_conflict=True`` and returns zero step if subspace availability
    ``η_avail = ||v||_M / ||M^{-1} g||_M < min_availability``.
    """
    if rho <= 0:
        raise ValueError("trust-region radius rho must be positive")
    orig_dtype = grad.dtype
    orig_device = grad.device
    g64 = grad.detach().reshape(-1).to(torch.float64)
    m64 = m_diag.detach().reshape(-1).to(device=orig_device, dtype=torch.float64).clamp_min(1e-12)
    if g64.shape != m64.shape:
        raise ValueError(f"grad shape {tuple(g64.shape)} != m_diag shape {tuple(m64.shape)}")

    # Prune BEFORE projection (pruning after projection breaks C Δ = 0!)
    if prune_top_k_frac is not None and 0.0 < prune_top_k_frac < 1.0 and g64.numel() > 0:
        k = max(1, int(round(g64.numel() * prune_top_k_frac)))
        thresh = torch.topk(g64.abs(), k).values[-1]
        g64 = g64 * (g64.abs() >= thresh).to(torch.float64)

    inv_m = 1.0 / m64
    m_inv_g = inv_m * g64
    unconstrained_m_norm = float(torch.sqrt((g64 * m_inv_g).sum().clamp_min(0.0)).item())
    if unconstrained_m_norm <= 1e-15:
        return TrustRegionResult(
            delta=torch.zeros_like(grad),
            availability=0.0,
            constraint_conflict=False,
            m_norm=0.0,
            constraint_residual=0.0,
            unconstrained_m_norm=0.0,
        )

    C64: torch.Tensor | None = None
    if constraints is not None and constraints.numel() > 0:
        C64 = constraints.detach().to(device=orig_device, dtype=torch.float64)
        if C64.ndim == 1:
            C64 = C64.unsqueeze(0)
        if C64.shape[1] != g64.shape[0]:
            raise ValueError(f"constraints dim {C64.shape[1]} != grad dim {g64.shape[0]}")
        # G_c = C M^{-1} C^T  [m, m]
        C_minv = C64 * inv_m.unsqueeze(0)
        G_c = C_minv @ C64.T
        rhs = C64 @ m_inv_g
        alpha = torch.linalg.pinv(G_c, rcond=1e-10) @ rhs
        v = m_inv_g - inv_m * (C64.T @ alpha)
    else:
        v = m_inv_g

    v_m_norm_t = torch.sqrt((v * m64 * v).sum().clamp_min(0.0))
    v_m_norm = float(v_m_norm_t.item())
    availability = v_m_norm / max(unconstrained_m_norm, 1e-15)

    if availability < min_availability or v_m_norm <= 1e-15:
        return TrustRegionResult(
            delta=torch.zeros_like(grad),
            availability=availability,
            constraint_conflict=True,
            m_norm=0.0,
            constraint_residual=0.0,
            unconstrained_m_norm=unconstrained_m_norm,
        )

    # Cap step to either the exact trust-region boundary ρ or natural Newton step if smaller?
    # Theorem B.1 solves min g^T Δ s.t. Δ^T M Δ <= ρ^2, whose exact optimum lies on the boundary ||Δ||_M = ρ.
    delta64 = -(float(rho) / v_m_norm) * v
    m_norm = float(torch.sqrt((delta64 * m64 * delta64).sum().clamp_min(0.0)).item())
    c_res = float((C64 @ delta64).abs().max().item()) if C64 is not None else 0.0
    return TrustRegionResult(
        delta=delta64.reshape(grad.shape).to(device=orig_device, dtype=orig_dtype),
        availability=availability,
        constraint_conflict=False,
        m_norm=m_norm,
        constraint_residual=c_res,
        unconstrained_m_norm=unconstrained_m_norm,
    )


def apply_metric_projected_step(
    named_params: list[tuple[str, nn.Parameter]],
    fisher_diag: dict[str, torch.Tensor] | None,
    *,
    rho: float,
    damping: float = 1e-3,
    constraint_grads: list[list[torch.Tensor]] | None = None,
    min_availability: float = 1e-4,
    prune_top_k_frac: float | None = None,
) -> TrustRegionResult:
    """Apply Theorem B.1 step directly to ``named_params`` using their current ``.grad`` tensors."""
    active = [(n, p) for n, p in named_params if p.requires_grad and p.grad is not None]
    if not active:
        return TrustRegionResult(delta=torch.zeros(0), availability=0.0, constraint_conflict=False, m_norm=0.0, constraint_residual=0.0)

    g_flat = torch.cat([p.grad.detach().reshape(-1).float() for _, p in active])
    m_parts = []
    for name, p in active:
        if fisher_diag and name in fisher_diag:
            m_parts.append(fisher_diag[name].to(device=p.device, dtype=torch.float32).reshape(-1) + damping)
        else:
            m_parts.append(torch.full((p.numel(),), float(damping), device=p.device, dtype=torch.float32))
    m_flat = torch.cat(m_parts)

    C_mat: torch.Tensor | None = None
    if constraint_grads:
        # Map each constraint row in full named_params order -> active order
        idx_map = [i for i, (_, p) in enumerate(named_params) if p.requires_grad and p.grad is not None]
        rows = []
        for row in constraint_grads:
            rows.append(torch.cat([row[i].detach().reshape(-1).to(device=g_flat.device, dtype=torch.float32) for i in idx_map]))
        if rows:
            C_mat = torch.stack(rows, dim=0)

    res = metric_projected_trust_region_step(
        g_flat,
        m_flat,
        rho=rho,
        constraints=C_mat,
        min_availability=min_availability,
        prune_top_k_frac=prune_top_k_frac,
    )
    if not res.constraint_conflict and res.delta.numel() == g_flat.numel():
        with torch.no_grad():
            offset = 0
            for _, p in active:
                n = p.numel()
                p.add_(res.delta[offset:offset + n].reshape(p.shape).to(device=p.device, dtype=p.dtype))
                offset += n
    return res


# --------------------------------------------------------------------------- Dual-Target Slow LoRA Adapters


DEFAULT_SLOW_LORA_SUFFIXES: tuple[str, ...] = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


class SlowLoRALinear(nn.Module):
    """Zero-init low-rank adapter wrapping a slow ``nn.Linear`` layer: ``y = base(x) + (α/r) B(A(x))``.

    Initialized with ``lora_B = 0`` so initial ``ΔW = 0`` identically. Supports exact
    ``merge_into_base()`` so checkpoints export as unmodified standard weights.
    """

    def __init__(self, base: nn.Linear, *, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        dev = base.weight.device
        dtype = base.weight.dtype
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        # Keep LoRA weights in float32 for stable small-step updates on fp16/bf16/mps
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self._base_dtype = dtype

    def delta_weight(self) -> torch.Tensor:
        return (self.scaling * (self.lora_B @ self.lora_A)).to(self.base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x32 = x.float()
        lora_out = F.linear(F.linear(x32, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        self.base.weight.add_(self.delta_weight().to(self.base.weight.device, self.base.weight.dtype))
        return self.base


def _resolve_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def attach_slow_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_suffixes: tuple[str, ...] = DEFAULT_SLOW_LORA_SUFFIXES,
    layer_indices: list[int] | None = None,
) -> list[str]:
    """Attach ``SlowLoRALinear`` adapters to matching slow MLP/FFN ``nn.Linear`` layers.

    Never wraps fast-weight parameters (``W1, b1, W2, b2``) or embeddings/lm_head.
    Returns the list of wrapped module paths.
    """
    wrapped: list[str] = []
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if isinstance(mod, SlowLoRALinear):
            continue
        if not any(name.endswith(suf) for suf in target_suffixes):
            continue
        if layer_indices is not None:
            parts = name.split(".")
            if "layers" in parts:
                li = int(parts[parts.index("layers") + 1])
                if li not in layer_indices:
                    continue
        targets.append((name, mod))

    # Fallback: if model is a toy/non-TTT module with nn.Linear layers (e.g. unit tests) and no MLP suffix matched,
    # wrap non-head nn.Linear modules only if caller explicitly passed custom suffixes.
    for name, mod in targets:
        parent, attr = _resolve_parent_and_attr(model, name)
        setattr(parent, attr, SlowLoRALinear(mod, rank=rank, alpha=alpha))
        wrapped.append(name)
    return wrapped


def slow_lora_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return ``(name, param)`` for all attached ``SlowLoRALinear`` adapter parameters."""
    out: list[tuple[str, nn.Parameter]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, SlowLoRALinear):
            out.append((f"{name}.lora_A", mod.lora_A))
            out.append((f"{name}.lora_B", mod.lora_B))
    return out


@torch.no_grad()
def merge_slow_lora(model: nn.Module) -> int:
    """Merge all ``SlowLoRALinear`` adapters into their base ``nn.Linear`` weights and unwrap."""
    targets = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, SlowLoRALinear)]
    for name, mod in targets:
        base = mod.merge_into_base()
        parent, attr = _resolve_parent_and_attr(model, name)
        setattr(parent, attr, base)
    return len(targets)


@torch.no_grad()
def project_lora_covariance_nullspace(adapter: SlowLoRALinear, protected_inputs: torch.Tensor) -> float:
    """Layer-level covariance nullspace projection for a LoRA adapter: ``ΔW H^T = 0``.

    Given protected input activations ``H`` of shape ``[N, d_in]``, projects ``lora_A`` right-side
    onto ``P_H = I - H^T (H H^T)^† H`` so ``(lora_B @ lora_A) @ h == 0`` for all ``h in H``.
    Returns max absolute residual ``||(ΔW) H^T||_inf``.
    """
    H = protected_inputs.detach().reshape(-1, adapter.base.in_features).to(device=adapter.lora_A.device, dtype=torch.float64)
    if H.shape[0] == 0:
        return 0.0
    # Compute orthogonal projector onto nullspace of H: P_H = I - V_r V_r^T via thin SVD
    _, S, Vh = torch.linalg.svd(H, full_matrices=False)
    tol = float(S.max().item()) * 1e-6 if S.numel() > 0 else 0.0
    r = int((S > tol).sum().item())
    A64 = adapter.lora_A.detach().to(torch.float64)
    if r > 0:
        Vr = Vh[:r]  # [r, d_in]
        A_proj = A64 - (A64 @ Vr.T) @ Vr
        adapter.lora_A.copy_(A_proj.to(adapter.lora_A.dtype))
    dw = (adapter.scaling * (adapter.lora_B.detach().to(torch.float64) @ adapter.lora_A.detach().to(torch.float64)))
    res = (dw @ H.T).abs().max().item()
    return float(res)
