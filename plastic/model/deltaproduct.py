"""Endpoint-capable rank-m Householder DeltaProduct with energy-coupled ISS stability.

Row-vector convention matching ``delta.py``: memory ``S`` has shape ``(B, H, d, d)``;
a key reads memory as ``k @ S`` and each token ``t`` executes ``m`` virtual
generalized-Householder sub-steps ``r = 0, ..., m - 1``:

    S_{t,r} = alpha_{t,r} (I - beta_{t,r} k_{t,r}^T k_{t,r}) S_{t,r-1}
              + gamma_{t,r} k_{t,r}^T v_hat_{t,r}

with:
- Unit keys with explicit zero-key policy: ``||k_raw|| < eps => k = 0, beta = 0, gamma = 0``.
- Hard-clipped endpoint-capable gates attaining exact ``beta in {0, 1, 2}`` and
  ``alpha = 1.0`` at finite logits (required for exact reflections, planar rotations,
  and odd permutations in S_n without exponential decay).
- Norm-clipped values ``||v_hat_{t,r}||_2 <= v_max``.
- Decoupled write gate:
  - ``coupled_iss``: ``gamma_{t,r} = g_{t,r} * min(1 - |1 - beta_{t,r}|, 1 - alpha_{t,r})``
    guaranteeing ``||S_t||_F <= max(||S_0||_F, v_max)`` unconditionally for all horizons
    and adversarial inputs (eliminating both resonant beta=2 pumping and rotating-key
    sqrt(T) growth) while preserving exact orthogonal isometries at ``alpha=1, beta in {0, 2}``.
  - ``ball_retract``: ``gamma_{t,r} = g_{t,r} * (1 - |1 - beta_{t,r}|)`` with exact
    Frobenius-ball retraction ``Pi_{B_{s_max}}(S)`` (allowing 1-shot associative writes
    at ``alpha=1, beta=1`` while strictly bounding ``||S||_F <= s_max``).

Chunk-parallel WY formulation (Theorem A.2):
- Stacks ``m`` sub-steps per token into virtual chunks of length ``n = m * L_eff <= 64``
  so repeated-key worst-case conditioning ``kappa_2(T) = cot^2(pi / (4n))`` stays bounded.
- Always solves the unit-lower-triangular WY system in fp32 via ``torch.linalg.solve_triangular``
  (never bf16/fp16 or Neumann powers), with zero-safe cumulative products so exact
  ``alpha = 0.0`` and ``alpha = 1.0`` are both exact.
"""

from __future__ import annotations

import torch
from torch import Tensor

MAX_VIRTUAL_CHUNK = 64
KEY_ZERO_EPS = 1e-6


def normalize_keys_with_zero_policy(k_raw: Tensor, eps: float = KEY_ZERO_EPS) -> tuple[Tensor, Tensor]:
    """L2-normalize keys along the last dim with an explicit zero-key policy.

    Any key with ``||k_raw||_2 < eps`` is mapped to the exact zero vector and flagged
    inactive so callers zero out ``beta`` and ``gamma`` on that sub-step.
    """
    norm = k_raw.norm(dim=-1, keepdim=True)
    active = norm >= eps
    k_unit = torch.where(active, k_raw / norm.clamp_min(eps), torch.zeros_like(k_raw))
    return k_unit, active.squeeze(-1)


def clip_value_norm(v: Tensor, v_max: float, eps: float = 1e-12) -> Tensor:
    """Smoothly cap each vector's L2 norm to at most ``v_max``."""
    r = float(v_max)
    norm = v.norm(dim=-1, keepdim=True)
    scale = torch.clamp(r / norm.clamp_min(eps), max=1.0)
    return v * scale


def retract_frobenius(S: Tensor, s_max: float, eps: float = 1e-12) -> Tensor:
    """Exact 1-Lipschitz Frobenius-ball retraction ``Pi_{B_{s_max}}(S)`` per head."""
    r = float(s_max)
    norm = S.flatten(-2).norm(dim=-1)[..., None, None]
    scale = torch.clamp(r / norm.clamp_min(eps), max=1.0)
    return S * scale


def endpoint_beta(logits: Tensor, tau: float = 0.1) -> Tensor:
    """Endpoint-capable signed transition rate ``beta in [0, 2]``.

    Attains exact ``0.0``, ``1.0`` (at logit 0), and ``2.0`` at finite logits when ``tau > 0``.
    """
    t = float(tau)
    return torch.clamp((2.0 + 2.0 * t) * torch.sigmoid(logits) - t, 0.0, 2.0)


def endpoint_alpha(logits: Tensor, *, alpha_min: float = 0.0, tau: float = 0.1) -> Tensor:
    """Endpoint-capable retention gate ``alpha in [alpha_min, 1.0]``.

    Attains both exact ``1.0`` (at finite negative logits) and exact ``alpha_min``
    (including exact ``0.0`` reset at finite positive logits) when ``tau > 0``.
    """
    t = float(tau)
    return torch.clamp(1.0 + t - (1.0 + 2.0 * t) * torch.sigmoid(logits), float(alpha_min), 1.0)


def endpoint_unit(logits: Tensor, tau: float = 0.1) -> Tensor:
    """Endpoint-capable gate in ``[0, 1]`` attaining exact ``0.0`` and ``1.0`` at finite logits."""
    t = float(tau)
    return torch.clamp((1.0 + 2.0 * t) * torch.sigmoid(logits) - t, 0.0, 1.0)


def compute_iss_gamma(
    g: Tensor,
    beta: Tensor,
    alpha: Tensor,
    *,
    stability: str = "coupled_iss",
) -> Tensor:
    """Compute decoupled write gate ``gamma`` from raw gate ``g in [0, 1]``, ``beta in [0, 2]``, ``alpha in [0, 1]``.

    - ``coupled_iss``: ``gamma = g * min(1 - |1 - beta|, 1 - alpha)`` (Theorem A.1 unconditional ISS).
    - ``ball_retract``: ``gamma = g * (1 - |1 - beta|)`` (paired with Frobenius retraction).
    """
    refl_slack = (1.0 - (1.0 - beta).abs()).clamp_min(0.0)
    if stability == "coupled_iss":
        decay_slack = (1.0 - alpha).clamp_min(0.0)
        return g * torch.minimum(refl_slack, decay_slack)
    if stability == "ball_retract":
        return g * refl_slack
    raise ValueError(f"unknown stability mode {stability!r}")


def solve_unit_lower_fp32(A: Tensor, Y: Tensor) -> Tensor:
    """Solve ``(I + A) X = Y`` in fp32 for strictly-lower-triangular ``A``."""
    A32 = A.float()
    Y32 = Y.float()
    n = A32.shape[-1]
    eye = torch.eye(n, dtype=torch.float32, device=A32.device)
    try:
        return torch.linalg.solve_triangular(A32 + eye, Y32, upper=False, unitriangular=True)
    except (RuntimeError, NotImplementedError):
        xs: list[Tensor] = []
        for i in range(n):
            xi = Y32[..., i, :]
            if i > 0:
                prev = torch.stack(xs, dim=-2)
                xi = xi - torch.einsum("...j,...jd->...d", A32[..., i, :i], prev)
            xs.append(xi)
        return torch.stack(xs, dim=-2)


def _zero_safe_decay_tables(alpha: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute exact fp32 cumulative decay tables handling both ``alpha=0`` and ``alpha=1``.

    Args:
        alpha: (..., n) retention values in [0, 1].

    Returns:
        ``(Dm, Ds, gexp, dec_to_end)`` all in fp32:
        - ``Dm[..., i, s] = prod_{r=s+1..i} alpha_r`` for ``s <= i``, else 0.
        - ``Ds[..., i, s] = prod_{r=s+1..i} alpha_r`` for ``s < i``, else 0.
        - ``gexp[..., i]  = prod_{r=0..i} alpha_r``.
        - ``dec_to_end[..., s] = prod_{r=s+1..n-1} alpha_r``.
    """
    a32 = alpha.float()
    n = a32.shape[-1]
    zero_mask = a32 <= 0.0
    zero_count = torch.cumsum(zero_mask.to(torch.int32), dim=-1)
    safe_log = torch.where(zero_mask, torch.zeros_like(a32), torch.log(a32.clamp_min(1e-30)))
    g = torch.cumsum(safe_log, dim=-1)

    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [..., i, s] = g_i - g_s
    zdiff = zero_count.unsqueeze(-1) - zero_count.unsqueeze(-2)  # > 0 iff some r in (s, i] had alpha_r == 0

    tril = torch.tril(torch.ones(n, n, dtype=torch.bool, device=a32.device))
    stril = torch.tril(tril, -1)

    valid_m = tril & (zdiff == 0)
    valid_s = stril & (zdiff == 0)

    exp_diff = torch.exp(diff.clamp(-80.0, 0.0))
    Dm = torch.where(valid_m, exp_diff, torch.zeros_like(exp_diff))
    Ds = torch.where(valid_s, exp_diff, torch.zeros_like(exp_diff))

    gexp = torch.where(zero_count > 0, torch.zeros_like(g), torch.exp(g.clamp(-80.0, 0.0)))
    z_to_end = zero_count[..., -1:] - zero_count
    dec_to_end = torch.where(z_to_end > 0, torch.zeros_like(g), torch.exp((g[..., -1:] - g).clamp(-80.0, 0.0)))
    return Dm, Ds, gexp, dec_to_end


def deltaproduct_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    alpha: Tensor,
    gamma: Tensor,
    S0: Tensor | None = None,
    *,
    s_max: float | None = None,
    retract_every: int | None = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per-token, per-sub-step recurrence for decoupled rank-m Householder DeltaProduct.

    Args:
        q: (B, H, T, d) queries.
        k: (B, H, T, m, d) unit keys (or exact 0 on inactive sub-steps).
        v: (B, H, T, m, d) norm-clipped values ``v_hat``.
        beta: (B, H, T, m) signed transition rates in [0, 2].
        alpha: (B, H, T, m) retention gates in [0, 1].
        gamma: (B, H, T, m) decoupled write gates >= 0.
        S0: (B, H, d, d) initial state or None for zeros.
        s_max: optional Frobenius-ball radius for ``ball_retract`` mode.
        retract_every: token cadence for Frobenius retraction when ``s_max`` is set.

    Returns:
        ``(o (B, H, T, d), S (B, H, d, d), err (B, H, T), write_norm (B, H, T))``.
    """
    B, H, T, m, d = k.shape
    out_dtype = q.dtype
    S = torch.zeros(B, H, d, d, dtype=torch.float32, device=q.device) if S0 is None else S0.float()
    q32, k32, v32 = q.float(), k.float(), v.float()
    beta32, alpha32, gamma32 = beta.float(), alpha.float(), gamma.float()

    outs: list[Tensor] = []
    errs: list[Tensor] = []
    writes: list[Tensor] = []
    cadence = int(retract_every) if (s_max is not None and retract_every is not None) else 0

    for t in range(T):
        err_sum = torch.zeros(B, H, dtype=torch.float32, device=q.device)
        write_sum = torch.zeros(B, H, dtype=torch.float32, device=q.device)
        for r in range(m):
            kr = k32[:, :, t, r]
            vr = v32[:, :, t, r]
            br = beta32[:, :, t, r, None]  # (B, H, 1)
            ar = alpha32[:, :, t, r, None, None]  # (B, H, 1, 1)
            gr = gamma32[:, :, t, r, None]  # (B, H, 1)

            S_dec = ar * S
            pred = torch.einsum("bhk,bhkv->bhv", kr, S_dec)
            err_sum = err_sum + (vr - pred).norm(dim=-1)
            u_eff = gr * vr - br * pred
            write_sum = write_sum + kr.norm(dim=-1) * u_eff.norm(dim=-1)
            S = S_dec + torch.einsum("bhk,bhv->bhkv", kr, u_eff)

        outs.append(torch.einsum("bhk,bhkv->bhv", q32[:, :, t], S))
        errs.append(err_sum / float(m))
        writes.append(write_sum)

        if s_max is not None and cadence > 0 and ((t + 1) % cadence == 0 or t == T - 1):
            S = retract_frobenius(S, s_max)

    o = torch.stack(outs, dim=2).to(out_dtype)
    err = torch.stack(errs, dim=2).to(out_dtype)
    write_norm = torch.stack(writes, dim=2).to(out_dtype)
    return o, S.to(out_dtype), err, write_norm


def deltaproduct_chunk(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    alpha: Tensor,
    gamma: Tensor,
    S0: Tensor | None = None,
    chunk: int = 32,
    *,
    s_max: float | None = None,
    max_virtual_chunk: int = MAX_VIRTUAL_CHUNK,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Chunk-parallel virtual-WY form matching ``deltaproduct_recurrent``.

    Enforces virtual chunk size ``n = m * L_eff <= max_virtual_chunk`` (default 64)
    and executes the unit-lower-triangular solve strictly in fp32 (Theorem A.2).
    """
    B, H, T, m, d = k.shape
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    if max_virtual_chunk < m:
        raise ValueError(f"max_virtual_chunk={max_virtual_chunk} must be >= m={m}")

    L = max(1, min(int(chunk), int(max_virtual_chunk) // m))
    n_virt = m * L
    out_dtype = q.dtype

    q32, k32, v32 = q.float(), k.float(), v.float()
    beta32, alpha32, gamma32 = beta.float(), alpha.float(), gamma.float()

    pad = (-T) % L
    if pad:
        q32 = torch.cat([q32, torch.zeros(B, H, pad, d, dtype=torch.float32, device=q.device)], dim=2)
        k32 = torch.cat([k32, torch.zeros(B, H, pad, m, d, dtype=torch.float32, device=q.device)], dim=2)
        v32 = torch.cat([v32, torch.zeros(B, H, pad, m, d, dtype=torch.float32, device=q.device)], dim=2)
        beta32 = torch.cat([beta32, torch.zeros(B, H, pad, m, dtype=torch.float32, device=q.device)], dim=2)
        alpha32 = torch.cat([alpha32, torch.ones(B, H, pad, m, dtype=torch.float32, device=q.device)], dim=2)
        gamma32 = torch.cat([gamma32, torch.zeros(B, H, pad, m, dtype=torch.float32, device=q.device)], dim=2)

    n_chunks = (T + pad) // L
    q_c = q32.reshape(B, H, n_chunks, L, d)
    k_v = k32.reshape(B, H, n_chunks, n_virt, d)
    v_v = v32.reshape(B, H, n_chunks, n_virt, d)
    beta_v = beta32.reshape(B, H, n_chunks, n_virt)
    alpha_v = alpha32.reshape(B, H, n_chunks, n_virt)
    gamma_v = gamma32.reshape(B, H, n_chunks, n_virt)

    Dm, Ds, gexp, dec_to_end = _zero_safe_decay_tables(alpha_v)

    kb = k_v * beta_v.unsqueeze(-1)
    # A[i, s] = beta_i (k_i . k_s) * prod_{r=s+1..i} alpha_r  for s < i
    A = torch.einsum("bhcid,bhcsd->bhcis", kb, k_v) * Ds

    W = solve_unit_lower_fp32(A, kb * gexp.unsqueeze(-1))
    U = solve_unit_lower_fp32(A, v_v * gamma_v.unsqueeze(-1))

    end_idx = torch.arange(m - 1, n_virt, m, device=q.device)
    k_norms = k_v.norm(dim=-1)  # (B, H, n_chunks, n_virt)

    S = torch.zeros(B, H, d, d, dtype=torch.float32, device=q.device) if S0 is None else S0.float()
    outs: list[Tensor] = []
    errs: list[Tensor] = []
    writes: list[Tensor] = []

    for c in range(n_chunks):
        qc = q_c[:, :, c]  # (B, H, L, d)
        kc = k_v[:, :, c]  # (B, H, n_virt, d)
        vc = v_v[:, :, c]  # (B, H, n_virt, d)
        u_eff = U[:, :, c] - W[:, :, c] @ S  # (B, H, n_virt, d)

        # Readout at token-end positions i = m*t + (m - 1)
        Dm_end = Dm[:, :, c, end_idx, :]  # (B, H, L, n_virt)
        Aqk = torch.einsum("bhtd,bhsd->bhts", qc, kc) * Dm_end
        gexp_end = gexp[:, :, c, end_idx]  # (B, H, L)
        o_c = torch.einsum("bhts,bhsd->bhtd", Aqk, u_eff) + torch.einsum(
            "bhtd,bhdv->bhtv", qc * gexp_end.unsqueeze(-1), S
        )
        outs.append(o_c)

        # Pre-write surprise per virtual sub-step (independent of beta when frozen)
        Akk = torch.einsum("bhid,bhsd->bhis", kc, kc) * Ds[:, :, c]
        pred = torch.einsum("bhis,bhsd->bhid", Akk, u_eff) + torch.einsum(
            "bhid,bhdv->bhiv", kc * gexp[:, :, c].unsqueeze(-1), S
        )
        err_v = (vc - pred).norm(dim=-1).reshape(B, H, L, m).mean(dim=-1)
        errs.append(err_v)

        w_v = (k_norms[:, :, c] * u_eff.norm(dim=-1)).reshape(B, H, L, m).sum(dim=-1)
        writes.append(w_v)

        S = gexp[:, :, c, -1, None, None] * S + torch.einsum(
            "bhsd,bhsv->bhdv", kc * dec_to_end[:, :, c].unsqueeze(-1), u_eff
        )
        if s_max is not None:
            S = retract_frobenius(S, s_max)

    o = torch.stack(outs, dim=2).reshape(B, H, T + pad, d)[:, :, :T].to(out_dtype)
    err = torch.stack(errs, dim=2).reshape(B, H, T + pad)[:, :, :T].to(out_dtype)
    write_norm = torch.stack(writes, dim=2).reshape(B, H, T + pad)[:, :, :T].to(out_dtype)
    return o, S.to(out_dtype), err, write_norm
