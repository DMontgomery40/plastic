"""Fast-weight memory: the test-time-training layer.

Reads and writes per-head fast-weight state ``S`` with keys, values, and
queries projected from its input, plus learned per-token gates. Three memory
mechanisms share the interface:

- ``rule="delta", memory="linear"``: v1 gated delta rule (one gradient step per
  token, β ∈ (0, 1), α ∈ (0, 1)), chunk-parallel in training and recurrent at
  inference.
- ``rule="chunk", memory="linear"``: v1 mini-batch chunk rule with momentum and
  optional Newton-Schulz orthogonalization; pending chunk statistics live in
  the layer state.
- ``rule="deltaproduct", memory="linear"`` (PlasticCore v2 Track 1): endpoint-capable
  rank-m Householder DeltaProduct (β ∈ [0, 2], α ∈ [α_min, 1], exact {0, 1, 2}
  endpoints, explicit zero-key policy, norm-clipped values) with decoupled
  energy-coupled ISS write gate ``γ ≤ min(1 - |1 - β|, 1 - α)`` (or Frobenius-ball
  retraction), virtual chunk ``n = m * L <= 64``, and fp32 triangular solves.
- ``memory="mlp"`` (PlasticCore v2 Track 2): exact causal common-base SwiGLU
  prefix memory with factorized rank-1 readouts, exact Frobenius norm clamping,
  and closed-form E^2-TTT chunk-end momentum & decay.

Control modes, by contract:

- ``freeze=True`` leaves ``S`` and ``M`` bit-identical: no write, no decay, no
  accumulation of pending statistics (frozen tokens count with neutral retention;
  a boundary crossed while frozen discards pending statistics). Reads still happen.
- ``beta_scale`` scales the write only (never pushes effective β above 2.0 in
  ``deltaproduct``). ``beta_scale=0`` writes nothing while decay continues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from plastic.config import ModelConfig
from plastic.model.chunk_rule import chunk_rule_apply, chunk_stats
from plastic.model.delta import delta_chunk, delta_recurrent
from plastic.model.deltaproduct import (
    clip_value_norm,
    compute_iss_gamma,
    deltaproduct_chunk,
    deltaproduct_recurrent,
    endpoint_alpha,
    endpoint_beta,
    endpoint_unit,
    normalize_keys_with_zero_policy,
)
from plastic.model.norm import RMSNorm
from plastic.model.state import ChunkStats
from plastic.model.swiglu_memory import (
    MlpChunkStats,
    retract_swiglu_frobenius,
    swiglu_prefix_chunk,
    swiglu_prefix_recurrent,
)

Mode = Literal["chunk", "recurrent"]


@dataclass
class MemorySignals:
    """Per-token signals, all shaped (B, H, T).

    ``err`` is the prediction error (surprise); ``write_norm`` is the non-decay
    part of the mutation; ``alpha`` is the per-token retention so the decay part
    of the mutation can be accounted for separately by the harness.
    """

    err: Tensor
    beta: Tensor
    alpha: Tensor
    write_norm: Tensor

    def detach(self) -> "MemorySignals":
        return MemorySignals(self.err.detach(), self.beta.detach(), self.alpha.detach(), self.write_norm.detach())


class FastWeightMemory(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D, H, dh = cfg.d_model, cfg.n_heads, cfg.head_dim

        if cfg.rule == "deltaproduct":
            m = cfg.deltaproduct_m
            self.W_q = nn.Linear(D, D, bias=False)
            self.W_k = nn.Linear(D, m * D, bias=False)
            self.W_v = nn.Linear(D, m * D, bias=False)
            self.W_beta = nn.Linear(D, H * m)
            self.W_alpha = nn.Linear(D, H * m)
            self.W_gamma = nn.Linear(D, H * m)
            self.norm_mem = RMSNorm(dh)
            with torch.no_grad():
                # Small W_beta weights + beta_bias_init=0 => initial beta ~ 1.000
                # (eliminating v1's 41.1% Job B sample-efficiency penalty)
                nn.init.normal_(self.W_beta.weight, std=1e-3)
                self.W_beta.bias.fill_(cfg.beta_bias_init)
                nn.init.normal_(self.W_alpha.weight, std=0.02)
                self.W_alpha.bias.fill_(cfg.deltaproduct_alpha_bias_init)
                nn.init.normal_(self.W_gamma.weight, std=0.02)
                self.W_gamma.bias.fill_(cfg.deltaproduct_gamma_bias_init)
        else:
            self.W_q = nn.Linear(D, D, bias=False)
            self.W_k = nn.Linear(D, D, bias=False)
            self.W_v = nn.Linear(D, D, bias=False)
            self.W_beta = nn.Linear(D, H)
            self.W_alpha = nn.Linear(D, H)
            self.norm_mem = RMSNorm(dh)
            with torch.no_grad():
                nn.init.normal_(self.W_beta.weight, std=0.02)
                nn.init.normal_(self.W_alpha.weight, std=0.02)
                self.W_beta.bias.fill_(cfg.beta_bias_init)
                self.W_alpha.bias.fill_(cfg.alpha_bias_init)

        if cfg.memory == "mlp":
            h_m = cfg.mem_hidden_mult * dh
            # Unit-norm keys ||k||=1 require O(1) entries in W1, W3 so SiLU(W1 k) * (W3 k)
            # and its rank-1 inner gradients are O(1) rather than cubically vanishing.
            w1 = torch.randn(H, h_m, dh) * 0.5
            w2_t = torch.randn(H, h_m, dh) * (0.5 / math.sqrt(h_m))
            w3 = torch.randn(H, h_m, dh) * 0.5
            w0 = torch.stack([w1, w2_t, w3], dim=1)
            w0 = retract_swiglu_frobenius(w0.unsqueeze(0), 0.75 * cfg.mlp_mem_r_max).squeeze(0)
            self.W0_mlp = nn.Parameter(w0)
        elif cfg.learn_init_state:
            s0 = torch.eye(dh).unsqueeze(0).expand(H, dh, dh).clone() / math.sqrt(dh)
            self.S0_param = nn.Parameter(s0)

    def initial_state(
        self,
        batch: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor | None:
        """Return learned initial fast state ``S_0`` (connected to autograd) when enabled."""
        if hasattr(self, "S0_param"):
            s0 = self.S0_param
            if device is not None or dtype is not None:
                s0 = s0.to(device=device, dtype=dtype)
            return s0.unsqueeze(0).expand(batch, -1, -1, -1)
        return None

    def project(self, u: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, T, D = u.shape
        H, dh = self.cfg.n_heads, self.cfg.head_dim
        q = F.normalize(self.W_q(u).view(B, T, H, dh).transpose(1, 2), dim=-1)
        k = F.normalize(self.W_k(u).view(B, T, H, dh).transpose(1, 2), dim=-1)
        v = self.W_v(u).view(B, T, H, dh).transpose(1, 2)
        beta = torch.sigmoid(self.W_beta(u)).transpose(1, 2)  # (B, H, T)
        alpha = torch.exp(-F.softplus(self.W_alpha(u))).transpose(1, 2)  # (B, H, T)
        return q, k, v, beta, alpha

    def project_deltaproduct(
        self, u: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Project inputs for ``rule="deltaproduct"``.

        Returns ``(q, k, k_active, v_hat, beta, alpha, g)``.
        """
        B, T, _ = u.shape
        H, dh, m = self.cfg.n_heads, self.cfg.head_dim, self.cfg.deltaproduct_m
        tau = self.cfg.deltaproduct_gate_tau

        q = F.normalize(self.W_q(u).view(B, T, H, dh).transpose(1, 2), dim=-1)
        k_raw = self.W_k(u).view(B, T, H, m, dh).transpose(1, 2)
        k, k_active = normalize_keys_with_zero_policy(k_raw)
        v_raw = self.W_v(u).view(B, T, H, m, dh).transpose(1, 2)
        v_hat = clip_value_norm(v_raw, self.cfg.deltaproduct_v_max)

        beta = endpoint_beta(self.W_beta(u).view(B, T, H, m).transpose(1, 2), tau=tau)
        alpha = endpoint_alpha(
            self.W_alpha(u).view(B, T, H, m).transpose(1, 2),
            alpha_min=self.cfg.deltaproduct_alpha_min,
            tau=tau,
        )
        g = endpoint_unit(self.W_gamma(u).view(B, T, H, m).transpose(1, 2), tau=tau)
        return q, k, k_active, v_hat, beta, alpha, g

    def forward(
        self,
        u: Tensor,
        S0: Tensor,
        M0: Tensor | None,
        *,
        mode: Mode,
        beta_scale: float = 1.0,
        freeze: bool = False,
        chunk0: ChunkStats | MlpChunkStats | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, ChunkStats | MlpChunkStats | None, MemorySignals]:
        """Returns (m (B, T, D), S_new, M_new, chunk_new, signals)."""
        B, T, D = u.shape

        if self.cfg.memory == "mlp":
            if mode not in ("chunk", "recurrent"):
                raise ValueError(f"unknown mode {mode!r}")
            if M0 is None or not isinstance(chunk0, MlpChunkStats):
                raise ValueError("memory='mlp' requires momentum M0 and pending MlpChunkStats chunk0")
            q, k, v, beta, alpha = self.project(u)
            fn = swiglu_prefix_chunk if mode == "chunk" else swiglu_prefix_recurrent
            o, S_new, M_new, chunk_new, err, write_norm = fn(
                self.W0_mlp.unsqueeze(0),
                q,
                k,
                v,
                beta,
                alpha,
                S0,
                M0,
                chunk0,
                chunk=self.cfg.chunk,
                lr=self.cfg.mlp_mem_lr,
                momentum=self.cfg.mlp_mem_momentum,
                r_max=self.cfg.mlp_mem_r_max,
                beta_scale=float(beta_scale),
                freeze=freeze,
                causal_strict=self.cfg.mlp_mem_causal_strict,
            )
            beta_eff = torch.zeros_like(beta) if freeze else beta * float(beta_scale)
            alpha_eff = torch.ones_like(alpha) if freeze else alpha
            m = self.norm_mem(o).transpose(1, 2).reshape(B, T, D)
            return (
                m,
                S_new,
                M_new,
                chunk_new,
                MemorySignals(err=err, beta=beta_eff, alpha=alpha_eff, write_norm=write_norm),
            )

        if self.cfg.rule == "deltaproduct":
            q, k, k_active, v_hat, beta, alpha, g = self.project_deltaproduct(u)
            if freeze:
                b_eff = torch.zeros_like(beta)
                a_eff = torch.ones_like(alpha)
                gamma_eff = torch.zeros_like(g)
            else:
                scale = max(0.0, float(beta_scale))
                b_eff = torch.clamp(beta * scale, 0.0, 2.0) if beta_scale != 1.0 else beta
                g_eff = torch.clamp(g * scale, 0.0, 1.0) if beta_scale != 1.0 else g
                a_eff = alpha
                gamma_eff = compute_iss_gamma(g_eff, b_eff, a_eff, stability=self.cfg.deltaproduct_stability)
            # Explicit zero-key policy: inactive sub-steps are exact identity
            b_eff = torch.where(k_active, b_eff, torch.zeros_like(b_eff))
            gamma_eff = torch.where(k_active, gamma_eff, torch.zeros_like(gamma_eff))

            s_max = self.cfg.deltaproduct_s_max if self.cfg.deltaproduct_stability == "ball_retract" else None
            if mode == "chunk":
                o, S_new, err, write_norm = deltaproduct_chunk(
                    q, k, v_hat, b_eff, a_eff, gamma_eff, S0, chunk=self.cfg.chunk, s_max=s_max
                )
            elif mode == "recurrent":
                o, S_new, err, write_norm = deltaproduct_recurrent(
                    q, k, v_hat, b_eff, a_eff, gamma_eff, S0, s_max=s_max, retract_every=1
                )
            else:
                raise ValueError(f"unknown mode {mode!r}")
            m = self.norm_mem(o).transpose(1, 2).reshape(B, T, D)
            sig = MemorySignals(
                err=err,
                beta=b_eff.mean(dim=-1),
                alpha=a_eff.prod(dim=-1),
                write_norm=write_norm,
            )
            return m, S_new, None, None, sig

        q, k, v, beta, alpha = self.project(u)

        if self.cfg.rule == "delta":
            b_eff, a_eff = beta, alpha
            if freeze:
                b_eff, a_eff = torch.zeros_like(beta), torch.ones_like(alpha)
            elif beta_scale != 1.0:
                b_eff = beta * float(beta_scale)
            if mode == "chunk":
                o, S_new, err = delta_chunk(q, k, v, b_eff, a_eff, S0, chunk=self.cfg.chunk)
            elif mode == "recurrent":
                o, S_new, err = delta_recurrent(q, k, v, b_eff, a_eff, S0)
            else:
                raise ValueError(f"unknown mode {mode!r}")
            m = self.norm_mem(o).transpose(1, 2).reshape(B, T, D)
            return m, S_new, None, None, MemorySignals(err=err, beta=b_eff, alpha=a_eff, write_norm=b_eff * err)

        if mode not in ("chunk", "recurrent"):
            raise ValueError(f"unknown mode {mode!r}")
        if M0 is None or not isinstance(chunk0, ChunkStats):
            raise ValueError("rule='chunk' requires momentum M0 and pending chunk statistics chunk0")
        L = self.cfg.chunk
        H = self.cfg.n_heads
        S, M = S0, M0
        A, Bv, alpha_sum, count = chunk0.A, chunk0.Bv, chunk0.alpha_sum, int(chunk0.count)
        outs, errs, writes = [], [], []
        start = 0
        while start < T:
            take = min(L - count, T - start)
            sl = slice(start, start + take)
            qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            outs.append(torch.einsum("bhtk,bhkv->bhtv", qc, S))  # reads at chunk-start weights
            errs.append((kc @ S - vc).norm(dim=-1))
            if freeze:
                # frozen tokens contribute neutral retention so a chunk that resumes
                # writing after a frozen stretch does not decay by a truncated average
                alpha_sum = alpha_sum + float(take)
            else:
                dA, dBv = chunk_stats(kc, vc, beta[:, :, sl])
                A, Bv = A + dA, Bv + dBv
                alpha_sum = alpha_sum + alpha[:, :, sl].sum(dim=-1)
            count += take
            if count == L:
                if freeze:
                    writes.append(torch.zeros(B, H, take, dtype=u.dtype, device=u.device))
                else:
                    alpha_chunk = alpha_sum / float(L)
                    S_next, M = chunk_rule_apply(
                        S,
                        M,
                        A,
                        Bv,
                        alpha_chunk,
                        n_tokens=L,
                        lr=self.cfg.chunk_lr,
                        momentum=self.cfg.chunk_momentum,
                        orthogonalize=self.cfg.chunk_orthogonalize,
                        scale=float(beta_scale),
                    )
                    delta_norm = (S_next - alpha_chunk[..., None, None] * S).flatten(-2).norm(dim=-1)
                    w = torch.zeros(B, H, take, dtype=u.dtype, device=u.device)
                    w[:, :, -1] = delta_norm
                    writes.append(w)
                    S = S_next
                A, Bv = torch.zeros_like(A), torch.zeros_like(Bv)
                alpha_sum = torch.zeros_like(alpha_sum)
                count = 0
            else:
                writes.append(torch.zeros(B, H, take, dtype=u.dtype, device=u.device))
            start += take
        o = torch.cat(outs, dim=2)
        err = torch.cat(errs, dim=2)
        write_norm = torch.cat(writes, dim=2)
        beta_eff = torch.zeros_like(beta) if freeze else beta * float(beta_scale)
        alpha_eff = torch.ones_like(alpha) if freeze else alpha
        m = self.norm_mem(o).transpose(1, 2).reshape(B, T, D)
        return m, S, M, ChunkStats(A, Bv, alpha_sum, count), MemorySignals(err=err, beta=beta_eff, alpha=alpha_eff, write_norm=write_norm)
