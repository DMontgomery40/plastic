"""Exact Causal Common-Base SwiGLU Prefix Memory with E^2-TTT chunk-end momentum & decay.

Implements Track 2 of PlasticCore v2 (replacing ``memory="mlp"``'s ``NotImplementedError``).

Fast weights per head are packed as a single contiguous tensor ``W`` of shape
``(B, H, 3, h_m, d)`` representing ``(W_1, W_2^T, W_3)`` so that:

    f_W(x) = W_2 [SiLU(W_1 x) * (W_3 x)]

The session state ``S`` stores the fast-weight residual ``S = W - W_0`` relative to the
learned slow meta-initialization ``W_0`` (shape ``(H, 3, h_m, d)``). That ensures:
- ``SessionState.zeros`` starts at ``W = W_0 != 0`` (avoiding the zero saddle of SwiGLU).
- ``SessionState.norms()`` measures fast-weight drift ``||S||_F`` from ``W_0``.
- Decay pulls ``S -> 0`` (i.e., ``W -> W_0``) instead of collapsing toward zero.

Within each chunk of length ``L`` starting at ``W_c = W_0 + S_c``:
1. Per-token inner gradients ``G_i = nabla_W (1/2 ||f_{W_c}(k_i) - v_i||^2)`` are rank-1
   at the common base ``W_c``:
       G_{1,i} = u_{1,i} k_i^T,   G_{2,i}^T = h_i e_i^T,   G_{3,i} = u_{3,i} k_i^T.
2. Exact causal prefix readout at projected weights ``W_t = rho_t (W_c - sum_{i<=t} eta_i G_i)``
   (or ``i < t`` when ``causal_strict=True``) is evaluated in factorized form with ZERO
   ``O(L h_m d)`` weight copies, using exact causal Gram norms so ``||W_t||_F <= R_W`` and
   ``||f_{W_t}(q_t)||_2 <= R_W^3 ||q_t||_2^2`` unconditionally.
3. At chunk completion (``count == L``), E^2-TTT closed-form momentum & decay commits
   ``(S_end, M_end)`` with Frobenius-ball retraction ``Pi_{B_{R_W}}``.

Because pending rank-1 vectors for an unfinished chunk live in ``MlpChunkStats``,
``mode="chunk"``, ``mode="recurrent"``, and any arbitrary streaming token partition
produce identical outputs and states.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class MlpChunkStats:
    """Pending-chunk rank-1 common-base buffers for ``memory='mlp'``.

    Each tensor holds ``count < L`` accumulated tokens of the currently open chunk.
    """

    k: Tensor  # (B, H, count, d)
    e: Tensor  # (B, H, count, d)
    h: Tensor  # (B, H, count, h_m)
    u1: Tensor  # (B, H, count, h_m)
    u3: Tensor  # (B, H, count, h_m)
    wg_dot: Tensor  # (B, H, count)
    eta: Tensor  # (B, H, count)
    alpha: Tensor  # (B, H, count)
    mu: Tensor  # (B, H, count)
    count: int = 0

    @classmethod
    def empty(
        cls,
        batch: int,
        heads: int,
        h_m: int,
        dh: int,
        device: torch.device | str | None,
        dtype: torch.dtype,
    ) -> "MlpChunkStats":
        return cls(
            k=torch.empty(batch, heads, 0, dh, device=device, dtype=dtype),
            e=torch.empty(batch, heads, 0, dh, device=device, dtype=dtype),
            h=torch.empty(batch, heads, 0, h_m, device=device, dtype=dtype),
            u1=torch.empty(batch, heads, 0, h_m, device=device, dtype=dtype),
            u3=torch.empty(batch, heads, 0, h_m, device=device, dtype=dtype),
            wg_dot=torch.empty(batch, heads, 0, device=device, dtype=dtype),
            eta=torch.empty(batch, heads, 0, device=device, dtype=dtype),
            alpha=torch.empty(batch, heads, 0, device=device, dtype=dtype),
            mu=torch.empty(batch, heads, 0, device=device, dtype=dtype),
            count=0,
        )

    def map(self, fn) -> "MlpChunkStats":
        return MlpChunkStats(
            k=fn(self.k),
            e=fn(self.e),
            h=fn(self.h),
            u1=fn(self.u1),
            u3=fn(self.u3),
            wg_dot=fn(self.wg_dot),
            eta=fn(self.eta),
            alpha=fn(self.alpha),
            mu=fn(self.mu),
            count=int(self.count),
        )


def retract_swiglu_frobenius(W: Tensor, r_max: float, eps: float = 1e-12) -> Tensor:
    """Exact Frobenius-ball retraction ``Pi_{B_{r_max}}(W)`` on packed ``(B, H, 3, h_m, d)``."""
    r = float(r_max)
    norm = W.flatten(-3).norm(dim=-1)[..., None, None, None]
    scale = torch.clamp(r / norm.clamp_min(eps), max=1.0)
    return W * scale


def swiglu_forward(W: Tensor, x: Tensor) -> Tensor:
    """Evaluate ``f_W(x) = W_2 [SiLU(W_1 x) * (W_3 x)]`` on packed ``W (B, H, 3, h_m, d)``."""
    W1 = W[:, :, 0]
    W2_T = W[:, :, 1]
    W3 = W[:, :, 2]
    a = torch.einsum("bhmd,bhtd->bhtm", W1, x)
    b = torch.einsum("bhmd,bhtd->bhtm", W3, x)
    h = F.silu(a) * b
    return torch.einsum("bhmd,bhtm->bhtd", W2_T, h)


def _common_base_factors(
    W_c: Tensor,
    k: Tensor,
    v: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute common-base rank-1 gradient factors at ``W_c (B, H, 3, h_m, d)``.

    Returns ``(e, h, u1, u3, wg_dot, err)``.
    """
    W1 = W_c[:, :, 0]
    W2_T = W_c[:, :, 1]
    W3 = W_c[:, :, 2]

    a = torch.einsum("bhmd,bhtd->bhtm", W1, k)
    b = torch.einsum("bhmd,bhtd->bhtm", W3, k)
    sig_a = torch.sigmoid(a)
    silu_a = a * sig_a
    silu_prime_a = sig_a * (1.0 + a * (1.0 - sig_a))

    h = silu_a * b
    pred = torch.einsum("bhmd,bhtm->bhtd", W2_T, h)
    e = pred - v
    err = e.norm(dim=-1)

    gh = torch.einsum("bhmd,bhtd->bhtm", W2_T, e)
    u1 = gh * b * silu_prime_a
    u3 = gh * silu_a

    # Exact <W_c, G_i>_F = u1^T (W1 k) + e^T (W2 h) + u3^T (W3 k)
    wg_dot = (u1 * a).sum(dim=-1) + (e * pred).sum(dim=-1) + (u3 * b).sum(dim=-1)
    return e, h, u1, u3, wg_dot, err


def _prefix_readout(
    W_c: Tensor,
    q_seg: Tensor,
    k_buf: Tensor,
    e_buf: Tensor,
    h_buf: Tensor,
    u1_buf: Tensor,
    u3_buf: Tensor,
    wg_dot_buf: Tensor,
    eta_buf: Tensor,
    *,
    count_prev: int,
    r_max: float,
    causal_strict: bool,
) -> Tensor:
    """Exact factorized causal SwiGLU prefix readout for tokens ``[count_prev, N)``."""
    N = k_buf.shape[2]
    take = q_seg.shape[2]
    device = q_seg.device

    # Compute exact ||Z_t||_F^2 in fp32 for numerical stability
    k32, e32, h32 = k_buf.float(), e_buf.float(), h_buf.float()
    u1_32, u3_32 = u1_buf.float(), u3_buf.float()
    eta32, wg32 = eta_buf.float(), wg_dot_buf.float()
    W32 = W_c.float()

    K_gram = torch.einsum("bhid,bhjd->bhij", k32, k32)
    U_gram = torch.einsum("bhim,bhjm->bhij", u1_32, u1_32) + torch.einsum("bhim,bhjm->bhij", u3_32, u3_32)
    E_gram = torch.einsum("bhid,bhjd->bhij", e32, e32)
    H_gram = torch.einsum("bhim,bhjm->bhij", h32, h32)
    G_gram = K_gram * U_gram + E_gram * H_gram

    P = G_gram * (eta32.unsqueeze(-1) * eta32.unsqueeze(-2))
    stril = torch.tril(torch.ones(N, N, dtype=torch.bool, device=device), -1)
    diag_P = P.diagonal(dim1=-2, dim2=-1)
    strict_row = P.masked_fill(~stril, 0.0).sum(dim=-1)
    quad_incl = torch.cumsum(diag_P + 2.0 * strict_row, dim=-1)
    lin_incl = torch.cumsum(eta32 * wg32, dim=-1)

    if causal_strict:
        z0 = torch.zeros_like(lin_incl[:, :, :1])
        lin_pref = torch.cat([z0, lin_incl[:, :, :-1]], dim=-1)
        quad_pref = torch.cat([z0, quad_incl[:, :, :-1]], dim=-1)
    else:
        lin_pref = lin_incl
        quad_pref = quad_incl

    w_norm_sq = W32.flatten(-3).pow(2).sum(dim=-1, keepdim=True)
    z_norm_sq = (w_norm_sq - 2.0 * lin_pref + quad_pref).clamp_min(0.0)
    z_norm = torch.sqrt(z_norm_sq[:, :, count_prev:N].clamp_min(1e-24))
    rho = torch.clamp(float(r_max) / z_norm.clamp_min(1e-12), max=1.0).to(q_seg.dtype)  # (B, H, take)

    # Causal mask (take, N) relating query position t = count_prev + r to key index i
    t_idx = torch.arange(count_prev, N, device=device).unsqueeze(-1)  # (take, 1)
    i_idx = torch.arange(N, device=device).unsqueeze(0)  # (1, N)
    mask_q = (i_idx < t_idx) if causal_strict else (i_idx <= t_idx)  # (take, N)

    qk = torch.einsum("bhtd,bhid->bhti", q_seg, k_buf)
    qk_w = qk.masked_fill(~mask_q, 0.0) * eta_buf.unsqueeze(-2)

    W1_c, W2_T_c, W3_c = W_c[:, :, 0], W_c[:, :, 1], W_c[:, :, 2]
    a_base = torch.einsum("bhmd,bhtd->bhtm", W1_c, q_seg)
    b_base = torch.einsum("bhmd,bhtd->bhtm", W3_c, q_seg)
    a_tilde = rho.unsqueeze(-1) * (a_base - torch.einsum("bhti,bhim->bhtm", qk_w, u1_buf))
    b_tilde = rho.unsqueeze(-1) * (b_base - torch.einsum("bhti,bhim->bhtm", qk_w, u3_buf))
    h_tilde = F.silu(a_tilde) * b_tilde

    hh = torch.einsum("bhtm,bhim->bhti", h_tilde, h_buf)
    hh_w = hh.masked_fill(~mask_q, 0.0) * eta_buf.unsqueeze(-2)
    o_base = torch.einsum("bhmd,bhtm->bhtd", W2_T_c, h_tilde)
    o_seg = rho.unsqueeze(-1) * (o_base - torch.einsum("bhti,bhid->bhtd", hh_w, e_buf))
    return o_seg


def e2_ttt_chunk_commit(
    W0: Tensor,
    S: Tensor,
    M: Tensor,
    buf: MlpChunkStats,
    *,
    r_max: float,
    beta_scale: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form E^2-TTT chunk-end momentum & decay commit with Frobenius retraction.

    Solves ``M_t = mu_t M_{t-1} - eta_t G_t``, ``S_t = alpha_t S_{t-1} + M_t`` in closed
    form across the ``L`` tokens in ``buf`` without materializing intermediate weights,
    then applies ``W_end = Pi_{B_{r_max}}(W_0 + S_raw)``, ``S_end = W_end - W_0``.

    Returns ``(S_next, M_next, write_norm_chunk)``.
    """
    L = buf.k.shape[2]
    out_dtype = S.dtype

    alpha32 = buf.alpha.float()  # (B, H, L)
    mu32 = buf.mu.float()  # (B, H, L)
    eta32 = buf.eta.float()  # (B, H, L)

    # Backward recurrence (division-free, exact even when mu == 0 or alpha == 0)
    nu_suffix = [None] * L
    w_grad = [None] * L
    m_grad = [None] * L
    ones = torch.ones_like(alpha32[:, :, 0])

    nu_suffix[L - 1] = ones
    w_grad[L - 1] = ones
    m_grad[L - 1] = ones
    for t in range(L - 2, -1, -1):
        nu_suffix[t] = alpha32[:, :, t + 1] * nu_suffix[t + 1]  # type: ignore[operator]
        w_grad[t] = nu_suffix[t] + mu32[:, :, t + 1] * w_grad[t + 1]  # type: ignore[operator]
        m_grad[t] = mu32[:, :, t + 1] * m_grad[t + 1]  # type: ignore[operator]

    w_t = torch.stack(w_grad, dim=-1)  # type: ignore[arg-type]
    m_t = torch.stack(m_grad, dim=-1)  # type: ignore[arg-type]

    c_S = alpha32[:, :, 0] * nu_suffix[0]  # prod_{r=0..L-1} alpha_r
    mu_total = mu32[:, :, 0] * m_grad[0]  # prod_{r=0..L-1} mu_r
    c_M = mu32[:, :, 0] * w_grad[0]  # sum_{t=0..L-1} (prod_{r=0..t} mu_r) * nu_suffix[t]

    ew = eta32 * w_t  # (B, H, L)
    em = eta32 * m_t  # (B, H, L)

    k32, e32, h32 = buf.k.float(), buf.e.float(), buf.h.float()
    u1_32, u3_32 = buf.u1.float(), buf.u3.float()

    G_S = torch.stack(
        [
            torch.einsum("bhim,bhi,bhid->bhmd", u1_32, ew, k32),
            torch.einsum("bhim,bhi,bhid->bhmd", h32, ew, e32),
            torch.einsum("bhim,bhi,bhid->bhmd", u3_32, ew, k32),
        ],
        dim=2,
    )
    G_M = torch.stack(
        [
            torch.einsum("bhim,bhi,bhid->bhmd", u1_32, em, k32),
            torch.einsum("bhim,bhi,bhid->bhmd", h32, em, e32),
            torch.einsum("bhim,bhi,bhid->bhmd", u3_32, em, k32),
        ],
        dim=2,
    )

    S32, M32, W0_32 = S.float(), M.float(), W0.float()
    M_next = mu_total[..., None, None, None] * M32 - G_M

    # When beta_scale == 0, momentum only decays and does not write into S
    mom_scale = min(1.0, max(0.0, float(beta_scale)))
    S_decayed = c_S[..., None, None, None] * S32
    S_raw = S_decayed + (mom_scale * c_M)[..., None, None, None] * M32 - G_S
    W_end = retract_swiglu_frobenius(W0_32 + S_raw, r_max)
    S_next = W_end - W0_32

    if beta_scale == 0.0:
        write_norm = torch.zeros_like(c_S)
    else:
        write_norm = (S_next - S_decayed).flatten(-3).norm(dim=-1)
    return S_next.to(out_dtype), M_next.to(out_dtype), write_norm.to(out_dtype)


def swiglu_prefix_chunk(
    W0: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    M0: Tensor,
    chunk0: MlpChunkStats,
    *,
    chunk: int,
    lr: float,
    momentum: float,
    r_max: float,
    beta_scale: float = 1.0,
    freeze: bool = False,
    causal_strict: bool = False,
) -> tuple[Tensor, Tensor, Tensor, MlpChunkStats, Tensor, Tensor]:
    """Chunk-parallel causal common-base SwiGLU prefix memory.

    Args:
        W0: (1, H, 3, h_m, d) or (B, H, 3, h_m, d) slow meta-initialization.
        q, k, v: (B, H, T, d) queries, unit keys, values.
        beta, alpha: (B, H, T) write rate in (0, 1) and retention in (0, 1].
        S0, M0: (B, H, 3, h_m, d) fast-weight residual and momentum.
        chunk0: pending rank-1 statistics for the currently open chunk.

    Returns:
        ``(o, S_new, M_new, chunk_new, err, write_norm)``.
    """
    B, H, T, d = q.shape
    h_m = S0.shape[-2]
    L = int(chunk)
    S, M = S0, M0
    buf = chunk0
    W0_b = W0.expand(B, -1, -1, -1, -1) if W0.shape[0] == 1 else W0

    outs: list[Tensor] = []
    errs: list[Tensor] = []
    writes: list[Tensor] = []

    start = 0
    while start < T:
        take = min(L - buf.count, T - start)
        sl = slice(start, start + take)
        q_seg = q[:, :, sl]
        k_seg = k[:, :, sl]
        v_seg = v[:, :, sl]
        W_c = W0_b + S

        e_seg, h_seg, u1_seg, u3_seg, wg_seg, err_seg = _common_base_factors(W_c, k_seg, v_seg)
        errs.append(err_seg)

        if freeze:
            eta_seg = torch.zeros(B, H, take, dtype=q.dtype, device=q.device)
            alpha_seg = torch.ones(B, H, take, dtype=q.dtype, device=q.device)
            mu_seg = torch.ones(B, H, take, dtype=q.dtype, device=q.device)
        else:
            eta_seg = float(lr) * float(beta_scale) * beta[:, :, sl]
            alpha_seg = alpha[:, :, sl]
            mu_seg = torch.full((B, H, take), float(momentum), dtype=q.dtype, device=q.device)

        count_prev = int(buf.count)
        k_buf = torch.cat([buf.k, k_seg], dim=2)
        e_buf = torch.cat([buf.e, e_seg], dim=2)
        h_buf = torch.cat([buf.h, h_seg], dim=2)
        u1_buf = torch.cat([buf.u1, u1_seg], dim=2)
        u3_buf = torch.cat([buf.u3, u3_seg], dim=2)
        wg_buf = torch.cat([buf.wg_dot, wg_seg], dim=2)
        eta_buf = torch.cat([buf.eta, eta_seg], dim=2)
        alpha_buf = torch.cat([buf.alpha, alpha_seg], dim=2)
        mu_buf = torch.cat([buf.mu, mu_seg], dim=2)

        o_seg = _prefix_readout(
            W_c,
            q_seg,
            k_buf,
            e_buf,
            h_buf,
            u1_buf,
            u3_buf,
            wg_buf,
            eta_buf,
            count_prev=count_prev,
            r_max=r_max,
            causal_strict=causal_strict,
        )
        outs.append(o_seg)

        new_count = count_prev + take
        if new_count == L:
            if freeze:
                writes.append(torch.zeros(B, H, take, dtype=q.dtype, device=q.device))
            else:
                full_buf = MlpChunkStats(
                    k=k_buf,
                    e=e_buf,
                    h=h_buf,
                    u1=u1_buf,
                    u3=u3_buf,
                    wg_dot=wg_buf,
                    eta=eta_buf,
                    alpha=alpha_buf,
                    mu=mu_buf,
                    count=L,
                )
                S, M, w_chunk = e2_ttt_chunk_commit(W0_b, S, M, full_buf, r_max=r_max, beta_scale=beta_scale)
                w_seg = torch.zeros(B, H, take, dtype=q.dtype, device=q.device)
                w_seg[:, :, -1] = w_chunk
                writes.append(w_seg)
            buf = MlpChunkStats.empty(B, H, h_m, d, q.device, q.dtype)
        else:
            writes.append(torch.zeros(B, H, take, dtype=q.dtype, device=q.device))
            buf = MlpChunkStats(
                k=k_buf,
                e=e_buf,
                h=h_buf,
                u1=u1_buf,
                u3=u3_buf,
                wg_dot=wg_buf,
                eta=eta_buf,
                alpha=alpha_buf,
                mu=mu_buf,
                count=new_count,
            )

        start += take

    return (
        torch.cat(outs, dim=2),
        S,
        M,
        buf,
        torch.cat(errs, dim=2),
        torch.cat(writes, dim=2),
    )


def swiglu_prefix_recurrent(
    W0: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    M0: Tensor,
    chunk0: MlpChunkStats,
    *,
    chunk: int,
    lr: float,
    momentum: float,
    r_max: float,
    beta_scale: float = 1.0,
    freeze: bool = False,
    causal_strict: bool = False,
) -> tuple[Tensor, Tensor, Tensor, MlpChunkStats, Tensor, Tensor]:
    """Token-by-token recurrent execution matching ``swiglu_prefix_chunk`` exactly."""
    T = q.shape[2]
    S, M, buf = S0, M0, chunk0
    outs: list[Tensor] = []
    errs: list[Tensor] = []
    writes: list[Tensor] = []
    for t in range(T):
        ot, S, M, buf, et, wt = swiglu_prefix_chunk(
            W0,
            q[:, :, t : t + 1],
            k[:, :, t : t + 1],
            v[:, :, t : t + 1],
            beta[:, :, t : t + 1],
            alpha[:, :, t : t + 1],
            S,
            M,
            buf,
            chunk=chunk,
            lr=lr,
            momentum=momentum,
            r_max=r_max,
            beta_scale=beta_scale,
            freeze=freeze,
            causal_strict=causal_strict,
        )
        outs.append(ot)
        errs.append(et)
        writes.append(wt)
    return (
        torch.cat(outs, dim=2),
        S,
        M,
        buf,
        torch.cat(errs, dim=2),
        torch.cat(writes, dim=2),
    )
