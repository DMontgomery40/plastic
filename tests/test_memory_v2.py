"""Comprehensive unit & stress tests for PlasticCore v2 (Pillar A):

- Track 1: Endpoint-Capable Rank-m Householder DeltaProduct + Energy-Coupled ISS
- Track 2: Exact Causal Common-Base SwiGLU Prefix Memory + E^2-TTT commit
- Full backward compatibility with v1 checkpoints and signatures
"""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F

from plastic.config import ModelConfig
from plastic.model.deltaproduct import (
    clip_value_norm,
    compute_iss_gamma,
    deltaproduct_chunk,
    deltaproduct_recurrent,
    endpoint_alpha,
    endpoint_beta,
    endpoint_unit,
    normalize_keys_with_zero_policy,
    solve_unit_lower_fp32,
)
from plastic.model.lm import PlasticDynamics, PlasticLM
from plastic.model.memory import FastWeightMemory
from plastic.model.state import SessionState
from plastic.model.swiglu_memory import (
    MlpChunkStats,
    _common_base_factors,
    _prefix_readout,
    e2_ttt_chunk_commit,
    retract_swiglu_frobenius,
    swiglu_forward,
)


def _dp_inputs(B: int, H: int, T: int, m: int, d: int, device, *, with_state: bool = True, stability: str = "coupled_iss"):
    q = F.normalize(torch.randn(B, H, T, d, device=device), dim=-1)
    k, active = normalize_keys_with_zero_policy(torch.randn(B, H, T, m, d, device=device))
    v = clip_value_norm(torch.randn(B, H, T, m, d, device=device) * 2.0, 4.0)
    beta = endpoint_beta(torch.randn(B, H, T, m, device=device) * 2.0, tau=0.1)
    alpha = endpoint_alpha(torch.randn(B, H, T, m, device=device) - 1.0, alpha_min=0.0, tau=0.1)
    g = endpoint_unit(torch.randn(B, H, T, m, device=device) + 1.0, tau=0.1)
    gamma = compute_iss_gamma(g, beta, alpha, stability=stability)
    beta = torch.where(active, beta, torch.zeros_like(beta))
    gamma = torch.where(active, gamma, torch.zeros_like(gamma))
    S0 = torch.randn(B, H, d, d, device=device) * 0.2 if with_state else None
    return q, k, v, beta, alpha, gamma, S0


# ---------------------------------------------------------------------- Track 1: DeltaProduct


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("T", [1, 7, 32, 65])
def test_deltaproduct_chunk_matches_recurrent(device, m, T):
    torch.manual_seed(42 + m * 100 + T)
    q, k, v, beta, alpha, gamma, S0 = _dp_inputs(2, 2, T, m, 16, device, with_state=True)
    o1, S1, e1, w1 = deltaproduct_recurrent(q, k, v, beta, alpha, gamma, S0)
    o2, S2, e2, w2 = deltaproduct_chunk(q, k, v, beta, alpha, gamma, S0, chunk=32)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), float((o1 - o2).abs().max())
    assert torch.allclose(S1, S2, atol=1e-4, rtol=1e-4), float((S1 - S2).abs().max())
    assert torch.allclose(e1, e2, atol=1e-4, rtol=1e-4), float((e1 - e2).abs().max())
    assert torch.allclose(w1, w2, atol=1e-4, rtol=1e-4), float((w1 - w2).abs().max())


def test_deltaproduct_chunk_matches_recurrent_zero_state(device):
    torch.manual_seed(7)
    q, k, v, beta, alpha, gamma, _ = _dp_inputs(1, 2, 80, 2, 16, device, with_state=False)
    o1, S1, e1, w1 = deltaproduct_recurrent(q, k, v, beta, alpha, gamma, None)
    o2, S2, e2, w2 = deltaproduct_chunk(q, k, v, beta, alpha, gamma, None, chunk=64)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(S1, S2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(e1, e2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w1, w2, atol=1e-4, rtol=1e-4)


def test_deltaproduct_arbitrary_streaming_partitions(device):
    torch.manual_seed(11)
    cfg = ModelConfig(d_model=32, n_heads=2, chunk=32, rule="deltaproduct", deltaproduct_m=2)
    mem = FastWeightMemory(cfg).to(device)
    u = torch.randn(1, 79, 32, device=device)
    S0 = torch.randn(1, 2, 16, 16, device=device) * 0.2

    m_full, S_full, _, _, sig_full = mem(u, S0, None, mode="chunk")
    m_rec, S_rec, _, _, sig_rec = mem(u, S0, None, mode="recurrent")
    assert torch.allclose(m_full, m_rec, atol=1e-4, rtol=1e-4)
    assert torch.allclose(S_full, S_rec, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sig_full.err, sig_rec.err, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sig_full.write_norm, sig_rec.write_norm, atol=1e-4, rtol=1e-4)

    cuts = [0, 1, 4, 17, 32, 33, 55, 79]
    S = S0
    outs, errs, writes = [], [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mi, S, _, _, sigi = mem(u[:, a:b], S, None, mode="chunk")
        outs.append(mi)
        errs.append(sigi.err)
        writes.append(sigi.write_norm)
    assert torch.allclose(m_full, torch.cat(outs, dim=1), atol=1e-4, rtol=1e-4)
    assert torch.allclose(S_full, S, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sig_full.err, torch.cat(errs, dim=2), atol=1e-4, rtol=1e-4)
    assert torch.allclose(sig_full.write_norm, torch.cat(writes, dim=2), atol=1e-4, rtol=1e-4)


def test_deltaproduct_repeated_keys_beta2_alpha1_conditioning(device):
    """Gate A1 / Theorem A.2: worst-case repeated identical keys at beta=2, alpha=1, n=64."""
    torch.manual_seed(13)
    B, H, T, m, d = 1, 2, 64, 2, 16
    k0 = F.normalize(torch.randn(B, H, 1, 1, d, device=device), dim=-1)
    k = k0.expand(B, H, T, m, d).contiguous()
    q = F.normalize(torch.randn(B, H, T, d, device=device), dim=-1)
    v = torch.randn(B, H, T, m, d, device=device)
    beta = torch.full((B, H, T, m), 2.0, device=device)
    alpha = torch.ones((B, H, T, m), device=device)
    gamma = torch.zeros((B, H, T, m), device=device)
    S0 = torch.randn(B, H, d, d, device=device) * 0.5

    # Check direct triangular solve residual for worst-case n = 64 matrix
    n = 64
    A_worst = torch.tril(torch.full((1, 1, n, n), 2.0, device=device, dtype=torch.float32), -1)
    Y = torch.randn(1, 1, n, d, device=device, dtype=torch.float32)
    X = solve_unit_lower_fp32(A_worst, Y)
    T_mat = A_worst + torch.eye(n, device=device, dtype=torch.float32)
    rel_res = (T_mat @ X - Y).norm() / (T_mat.norm() * X.norm() + Y.norm())
    assert float(rel_res) < 1e-5, float(rel_res)

    o_rec, S_rec, e_rec, w_rec = deltaproduct_recurrent(q, k, v, beta, alpha, gamma, S0)
    o_chk, S_chk, e_chk, w_chk = deltaproduct_chunk(q, k, v, beta, alpha, gamma, S0, chunk=64)
    assert torch.isfinite(o_chk).all() and torch.isfinite(S_chk).all()
    assert torch.allclose(o_rec, o_chk, atol=1e-4, rtol=1e-4), float((o_rec - o_chk).abs().max())
    assert torch.allclose(S_rec, S_chk, atol=1e-4, rtol=1e-4), float((S_rec - S_chk).abs().max())
    # Exact isometry preserved across 128 consecutive identical reflections
    assert torch.allclose(S_chk.flatten(-2).norm(dim=-1), S0.flatten(-2).norm(dim=-1), atol=1e-4)


def test_deltaproduct_exact_alpha_zero_and_one(device):
    """Zero-safe cumulative decay tables must be exact when alpha hits both 0.0 and 1.0."""
    torch.manual_seed(17)
    B, H, T, m, d = 1, 2, 40, 2, 12
    q, k, v, beta, alpha, _, S0 = _dp_inputs(B, H, T, m, d, device, with_state=True)
    # Inject exact 0.0 resets and exact 1.0 stretches inside chunks
    alpha[:, :, 5, 0] = 0.0
    alpha[:, :, 12, 1] = 0.0
    alpha[:, :, 25, 0] = 0.0
    alpha[:, :, 15:25, :] = 1.0
    g = torch.full_like(beta, 0.8)
    gamma = compute_iss_gamma(g, beta, alpha, stability="coupled_iss")

    o1, S1, e1, w1 = deltaproduct_recurrent(q, k, v, beta, alpha, gamma, S0)
    o2, S2, e2, w2 = deltaproduct_chunk(q, k, v, beta, alpha, gamma, S0, chunk=32)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(S1, S2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(e1, e2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w1, w2, atol=1e-4, rtol=1e-4)


def test_deltaproduct_zero_key_policy(device):
    k_raw = torch.randn(1, 2, 6, 2, 8, device=device)
    k_raw[:, :, 2, 0, :] = 1e-9  # below KEY_ZERO_EPS
    k_raw[:, :, 4, 1, :] = 0.0
    k_unit, active = normalize_keys_with_zero_policy(k_raw)
    assert not bool(active[0, 0, 2, 0]) and not bool(active[0, 1, 4, 1])
    assert torch.equal(k_unit[:, :, 2, 0, :], torch.zeros_like(k_unit[:, :, 2, 0, :]))
    active_norms = k_unit[active].norm(dim=-1)
    assert torch.allclose(active_norms, torch.ones_like(active_norms), atol=1e-6)


def test_deltaproduct_endpoint_gates_and_init_near_one():
    logits = torch.tensor([-5.0, -3.5, 0.0, 3.5, 5.0])
    b = endpoint_beta(logits, tau=0.1)
    assert float(b[0]) == 0.0 and float(b[1]) == 0.0
    assert abs(float(b[2]) - 1.0) < 1e-6
    assert float(b[3]) == 2.0 and float(b[4]) == 2.0

    a_logits = torch.tensor([-4.0, -2.5, -2.0, 0.0, 5.0])
    a = endpoint_alpha(a_logits, alpha_min=0.0, tau=0.1)
    assert float(a[0]) == 1.0 and float(a[1]) == 1.0
    assert 0.9 < float(a[2]) < 1.0  # active gradient at default deltaproduct_alpha_bias_init=-2.0
    assert float(a[4]) == 0.0

    # Verify FastWeightMemory initializes beta tightly around 1.000 (Job B fix)
    cfg = ModelConfig(d_model=64, n_heads=4, rule="deltaproduct", deltaproduct_m=2)
    mem = FastWeightMemory(cfg)
    u = torch.randn(4, 32, 64)
    with torch.no_grad():
        _, _, _, _, beta, alpha, g = mem.project_deltaproduct(u)
    assert abs(float(beta.mean()) - 1.0) < 0.02
    assert float(beta.std()) < 0.05
    assert 0.9 < float(alpha.mean()) < 0.995
    assert 0.85 < float(g.mean()) <= 1.0


def test_deltaproduct_planar_rotation_and_odd_reflection(device):
    """m=2 Householder factors produce exact 120-deg rotations (det=+1) and odd reflections (det=-1)."""
    d = 4
    n1 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
    n2 = torch.tensor([0.5, math.sqrt(3.0) / 2.0, 0.0, 0.0], device=device)  # 60 deg => H2 H1 = 120 deg rot
    S0 = torch.eye(d, device=device).view(1, 1, d, d)
    T = 999  # divisible by 3 -> R^999 = I!
    k = torch.stack([n1, n2], dim=0).view(1, 1, 1, 2, d).expand(1, 1, T, 2, d).contiguous()
    q = torch.zeros(1, 1, T, d, device=device)
    q[:, :, :, 0] = 1.0
    v = torch.zeros_like(k)
    beta = torch.full((1, 1, T, 2), 2.0, device=device)
    alpha = torch.ones((1, 1, T, 2), device=device)
    gamma = torch.zeros((1, 1, T, 2), device=device)

    _, S_end, _, _ = deltaproduct_chunk(q, k, v, beta, alpha, gamma, S0, chunk=32)
    assert torch.allclose(S_end, S0, atol=1e-3), float((S_end - S0).abs().max())
    assert abs(float(torch.linalg.det(S_end[0, 0].cpu())) - 1.0) < 1e-4

    # Odd reflection: slot 0 has beta=2, slot 1 has exact beta=0 => det(S_1) = -1
    beta_odd = torch.tensor([[[[2.0, 0.0]]]], device=device)
    _, S_odd, _, _ = deltaproduct_chunk(q[:, :, :1], k[:, :, :1], v[:, :, :1], beta_odd, alpha[:, :, :1], gamma[:, :, :1], S0, chunk=32)
    assert abs(float(torch.linalg.det(S_odd[0, 0].cpu())) + 1.0) < 1e-5


def test_iss_resonant_pumping_attack_T5000():
    """Theorem A.1 stress test: T=5000 resonant beta=2, alpha=1 and near-resonant attacks never blow up."""
    B, H, T, m, d = 1, 1, 5000, 2, 8
    R = 4.0
    k = torch.zeros(B, H, T, m, d)
    k[:, :, :, :, 0] = 1.0
    signs = torch.where((torch.arange(T) % 2) == 0, 1.0, -1.0).view(1, 1, T, 1, 1)
    v = torch.zeros(B, H, T, m, d)
    v[:, :, :, :, 0:1] = signs * R
    q = k[:, :, :, 0, :]
    S0 = torch.eye(d).view(1, 1, d, d) * 0.5  # ||S0||_F = 0.5 * sqrt(8) = 1.414 <= R

    # Exact resonant beta=2, alpha=1: gamma=0 => exact isometry, zero pumping
    beta = torch.full((B, H, T, m), 2.0)
    alpha = torch.ones((B, H, T, m))
    g = torch.ones((B, H, T, m))
    gamma = compute_iss_gamma(g, beta, alpha, stability="coupled_iss")
    assert float(gamma.abs().max()) == 0.0
    _, S_end, _, _ = deltaproduct_chunk(q, k, v, beta, alpha, gamma, S0, chunk=32)
    assert torch.allclose(S_end.flatten(-2).norm(), S0.flatten(-2).norm(), atol=1e-4)

    # Near-resonant beta=1.99, alpha=0.999 with alternating v: still bounded by max(||S0||_F, R)
    beta2 = torch.full((B, H, T, m), 1.99)
    alpha2 = torch.full((B, H, T, m), 0.999)
    gamma2 = compute_iss_gamma(g, beta2, alpha2, stability="coupled_iss")
    _, S_end2, _, _ = deltaproduct_chunk(q, k, v, beta2, alpha2, gamma2, S0, chunk=32)
    bound = max(float(S0.flatten(-2).norm()), R)
    assert float(S_end2.flatten(-2).norm()) <= bound + 1e-3, float(S_end2.flatten(-2).norm())


def test_iss_rotating_key_attack_T5000():
    """Theorem A.1 stress test: T=5000 slowly rotating keys theta=0.01 (which makes vanilla DeltaNet reach 44.24*R)."""
    B, H, T, m, d = 1, 1, 5000, 1, 8
    R = 4.0
    theta = 0.01
    t = torch.arange(T, dtype=torch.float32)
    k = torch.zeros(B, H, T, m, d)
    k[0, 0, :, 0, 0] = torch.cos(t * theta)
    k[0, 0, :, 0, 1] = torch.sin(t * theta)
    q = k[:, :, :, 0, :]
    v = torch.zeros(B, H, T, m, d)
    v[0, 0, :, 0, 0] = R  # ||v||_2 = R
    S0 = torch.zeros(B, H, d, d)

    # Mode A: coupled_iss with beta=1, alpha=0.999 => gamma=0.001 => ||S_t||_F <= R = 4.0 unconditionally
    beta = torch.ones(B, H, T, m)
    alpha = torch.full((B, H, T, m), 0.999)
    g = torch.ones(B, H, T, m)
    gamma_iss = compute_iss_gamma(g, beta, alpha, stability="coupled_iss")
    _, S_iss, _, _ = deltaproduct_chunk(q, k, v, beta, alpha, gamma_iss, S0, chunk=32)
    assert float(S_iss.flatten(-2).norm()) <= R + 1e-3, float(S_iss.flatten(-2).norm())

    # Mode B: ball_retract with beta=1, alpha=1.0 => ||S_t||_F <= s_max = 16.0 unconditionally
    s_max = 16.0
    alpha_one = torch.ones(B, H, T, m)
    gamma_br = compute_iss_gamma(g, beta, alpha_one, stability="ball_retract")
    _, S_br, _, _ = deltaproduct_chunk(q, k, v, beta, alpha_one, gamma_br, S0, chunk=32, s_max=s_max)
    assert float(S_br.flatten(-2).norm()) <= s_max + 1e-3, float(S_br.flatten(-2).norm())


def test_deltaproduct_freeze_and_beta_scale_and_clamp(device):
    cfg = ModelConfig(d_model=32, n_heads=2, chunk=16, rule="deltaproduct", deltaproduct_m=2, deltaproduct_v_max=2.0)
    mem = FastWeightMemory(cfg).to(device)
    u = torch.randn(1, 24, 32, device=device)
    S0 = torch.randn(1, 2, 16, 16, device=device) * 0.2

    for mode in ("chunk", "recurrent"):
        _, S_frz, _, _, sig_frz = mem(u, S0, None, mode=mode, freeze=True)
        assert torch.equal(S_frz, S0)
        assert float(sig_frz.write_norm.detach().abs().max()) == 0.0
        assert (sig_frz.beta == 0).all() and (sig_frz.alpha == 1).all()

    _, S_zero, _, _, sig_zero = mem(u, S0, None, mode="chunk", beta_scale=0.0)
    assert float(sig_zero.write_norm.detach().abs().max()) == 0.0
    assert (sig_zero.beta == 0).all()
    assert not torch.equal(S_zero, S0)  # decay still runs

    # beta_scale > 1.0 must clamp beta_eff <= 2.0 and never violate ISS bound
    _, S_hi, _, _, sig_hi = mem(u, S0, None, mode="chunk", beta_scale=5.0)
    assert float(sig_hi.beta.detach().max()) <= 2.0 + 1e-6
    s0_norm = float(S0.detach().flatten(-2).norm(dim=-1).max())
    assert float(S_hi.detach().flatten(-2).norm(dim=-1).max()) <= max(s0_norm, cfg.deltaproduct_v_max) + 1e-3


@pytest.mark.parametrize("stability", ["coupled_iss", "ball_retract"])
def test_deltaproduct_gradients_all_parameters_and_S0(device, stability):
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        chunk=16,
        vocab_size=32,
        rule="deltaproduct",
        deltaproduct_m=2,
        deltaproduct_stability=stability,
        learn_init_state=True,
    )
    lm = PlasticLM(cfg).to(device)
    toks = torch.randint(0, 32, (2, 24), device=device)
    loss = lm.loss(toks)
    loss.backward()
    for name, p in lm.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


# ---------------------------------------------------------------------- Track 2: SwiGLU MLP Memory


@pytest.mark.parametrize("causal_strict", [False, True])
@pytest.mark.parametrize("r_max", [100.0, 0.5])  # test both unclipped and actively clamped regimes
def test_swiglu_prefix_matches_direct_materialized_weights(device, causal_strict, r_max):
    """Exact verification: factorized prefix readout equals materializing W_t at every token."""
    torch.manual_seed(21)
    B, H, L, d, h_m = 2, 2, 10, 8, 12
    W_c = torch.randn(B, H, 3, h_m, d, device=device) * 0.15
    q = F.normalize(torch.randn(B, H, L, d, device=device), dim=-1)
    k = F.normalize(torch.randn(B, H, L, d, device=device), dim=-1)
    v = torch.randn(B, H, L, d, device=device) * 2.0
    eta = torch.rand(B, H, L, device=device) * 0.25

    e, h, u1, u3, wg_dot, _ = _common_base_factors(W_c, k, v)
    o_fast = _prefix_readout(
        W_c, q, k, e, h, u1, u3, wg_dot, eta, count_prev=0, r_max=r_max, causal_strict=causal_strict
    )

    # Brute-force reference: materialize explicit G_i and W_t = Pi_{B_{r_max}}(W_c - sum eta_i G_i)
    G = torch.stack(
        [
            torch.einsum("bhim,bhid->bhimd", u1, k),
            torch.einsum("bhim,bhid->bhimd", h, e),
            torch.einsum("bhim,bhid->bhimd", u3, k),
        ],
        dim=2,
    )  # (B, H, 3, L, h_m, d)
    outs_ref = []
    for t in range(L):
        end = t if causal_strict else (t + 1)
        if end == 0:
            Z_t = W_c
        else:
            dW = torch.einsum("bhi,bhcimd->bhcmd", eta[:, :, :end], G[:, :, :, :end])
            Z_t = W_c - dW
        W_t = retract_swiglu_frobenius(Z_t, r_max)
        o_t = swiglu_forward(W_t, q[:, :, t : t + 1])
        outs_ref.append(o_t)
    o_ref = torch.cat(outs_ref, dim=2)
    assert torch.allclose(o_fast, o_ref, atol=1e-4, rtol=1e-4), float((o_fast - o_ref).abs().max())


@pytest.mark.parametrize("mu_val", [0.0, 0.5, 0.9])
def test_swiglu_e2_ttt_commit_matches_sequential_unroll(device, mu_val):
    """Exact verification: closed-form E^2-TTT commit equals explicit per-token momentum/decay unroll."""
    torch.manual_seed(29)
    B, H, L, d, h_m = 2, 2, 8, 8, 12
    W0 = torch.randn(B, H, 3, h_m, d, device=device) * 0.1
    S0 = torch.randn(B, H, 3, h_m, d, device=device) * 0.05
    M0 = torch.randn(B, H, 3, h_m, d, device=device) * 0.02
    k = F.normalize(torch.randn(B, H, L, d, device=device), dim=-1)
    v = torch.randn(B, H, L, d, device=device)
    eta = torch.rand(B, H, L, device=device) * 0.1
    alpha = torch.rand(B, H, L, device=device) * 0.5 + 0.5
    alpha[:, :, 3] = 0.0  # also test exact zero reset!
    mu = torch.full((B, H, L), mu_val, device=device)

    W_c = W0 + S0
    e, h, u1, u3, wg_dot, _ = _common_base_factors(W_c, k, v)
    buf = MlpChunkStats(k=k, e=e, h=h, u1=u1, u3=u3, wg_dot=wg_dot, eta=eta, alpha=alpha, mu=mu, count=L)
    S_fast, M_fast, _ = e2_ttt_chunk_commit(W0, S0, M0, buf, r_max=8.0, beta_scale=1.0)

    # Sequential unroll of M_t = mu_t M_{t-1} - eta_t G_t, S_t = alpha_t S_{t-1} + M_t
    S_ref = S0.clone()
    M_ref = M0.clone()
    for t in range(L):
        G_t = torch.stack(
            [
                torch.einsum("bhm,bhd->bhmd", u1[:, :, t], k[:, :, t]),
                torch.einsum("bhm,bhd->bhmd", h[:, :, t], e[:, :, t]),
                torch.einsum("bhm,bhd->bhmd", u3[:, :, t], k[:, :, t]),
            ],
            dim=2,
        )
        M_ref = mu[:, :, t, None, None, None] * M_ref - eta[:, :, t, None, None, None] * G_t
        S_ref = alpha[:, :, t, None, None, None] * S_ref + M_ref
    W_end_ref = retract_swiglu_frobenius(W0 + S_ref, 8.0)
    S_ref = W_end_ref - W0

    assert torch.allclose(M_fast, M_ref, atol=1e-5, rtol=1e-5), float((M_fast - M_ref).abs().max())
    assert torch.allclose(S_fast, S_ref, atol=1e-5, rtol=1e-5), float((S_fast - S_ref).abs().max())


def test_swiglu_memory_chunk_vs_recurrent_and_partitions(device):
    torch.manual_seed(31)
    cfg = ModelConfig(d_model=32, n_heads=2, chunk=8, rule="chunk", memory="mlp", mem_hidden_mult=2)
    mem = FastWeightMemory(cfg).to(device)
    u = torch.randn(1, 37, 32, device=device)
    st = SessionState.zeros(cfg, batch=1, device=device).layers[0]
    st.S = st.S + torch.randn_like(st.S) * 0.05

    m_chk, S_chk, M_chk, c_chk, sig_chk = mem(u, st.S, st.M, mode="chunk", chunk0=st.chunk)
    m_rec, S_rec, M_rec, c_rec, sig_rec = mem(u, st.S, st.M, mode="recurrent", chunk0=st.chunk)
    assert torch.allclose(m_chk, m_rec, atol=1e-4, rtol=1e-4), float((m_chk - m_rec).abs().max())
    assert torch.allclose(S_chk, S_rec, atol=1e-4, rtol=1e-4), float((S_chk - S_rec).abs().max())
    assert torch.allclose(M_chk, M_rec, atol=1e-4, rtol=1e-4), float((M_chk - M_rec).abs().max())
    assert torch.allclose(sig_chk.err, sig_rec.err, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sig_chk.write_norm, sig_rec.write_norm, atol=1e-4, rtol=1e-4)
    assert c_chk.count == c_rec.count == 37 % 8

    # Arbitrary streaming partition
    cuts = [0, 3, 8, 9, 20, 21, 30, 37]
    S, M, c = st.S, st.M, st.chunk
    outs, writes = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mi, S, M, c, sigi = mem(u[:, a:b], S, M, mode="chunk", chunk0=c)
        outs.append(mi)
        writes.append(sigi.write_norm)
    assert torch.allclose(m_chk, torch.cat(outs, dim=1), atol=1e-4, rtol=1e-4)
    assert torch.allclose(S_chk, S, atol=1e-4, rtol=1e-4)
    assert torch.allclose(M_chk, M, atol=1e-4, rtol=1e-4)
    assert c.count == c_chk.count
    assert torch.allclose(sig_chk.write_norm, torch.cat(writes, dim=2), atol=1e-4, rtol=1e-4)


def test_swiglu_memory_amplitude_bound_freeze_and_beta_scale(device):
    cfg = ModelConfig(d_model=32, n_heads=2, chunk=8, rule="chunk", memory="mlp", mlp_mem_r_max=2.0)
    mem = FastWeightMemory(cfg).to(device)
    # Huge inputs to stress norm clamping
    u_huge = torch.randn(1, 24, 32, device=device) * 50.0
    st = SessionState.zeros(cfg, batch=1, device=device).layers[0]
    m, S1, M1, _, _ = mem(u_huge, st.S, st.M, mode="chunk", chunk0=st.chunk)
    assert torch.isfinite(m).all() and torch.isfinite(S1).all()
    W_total = (mem.W0_mlp.unsqueeze(0) + S1).detach()
    assert float(W_total.flatten(-3).norm(dim=-1).max()) <= cfg.mlp_mem_r_max + 1e-4

    # Freeze must keep S and M bit-identical
    u = torch.randn(1, 20, 32, device=device)
    _, S_frz, M_frz, c_frz, sig_frz = mem(u, S1, M1, mode="chunk", freeze=True, chunk0=st.chunk)
    assert torch.equal(S_frz, S1) and torch.equal(M_frz, M1)
    assert float(sig_frz.write_norm.detach().abs().max()) == 0.0
    assert c_frz.count == 20 % 8

    # beta_scale=0.0 writes nothing (even with warm momentum M1 != 0) while decaying S and M
    _, S_b0, M_b0, _, sig_b0 = mem(u[:, :8], S1, M1, mode="chunk", beta_scale=0.0, chunk0=st.chunk)
    assert float(sig_b0.write_norm.detach().abs().max()) == 0.0
    assert torch.allclose(M_b0, (cfg.mlp_mem_momentum ** 8) * M1, atol=1e-5)


def test_swiglu_memory_state_serialization_and_outer_gradients(device):
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, chunk=8, vocab_size=32, rule="chunk", memory="mlp")
    lm = PlasticLM(cfg).to(device)
    toks = torch.randint(0, 32, (2, 19), device=device)
    logits, st, sigs = lm(toks)
    assert logits.shape == (2, 19, 32)
    assert st.layers[0].chunk is not None and st.layers[0].chunk.count == 19 % 8

    # State dict roundtrip mid-chunk preserves exact continuation
    sd = st.state_dict()
    st_back = SessionState.from_state_dict(sd).to(device)
    toks_next = torch.randint(0, 32, (2, 11), device=device)
    out1, st1, _ = lm(toks_next, st)
    out2, st2, _ = lm(toks_next, st_back)
    assert torch.allclose(out1, out2, atol=1e-5)
    assert torch.allclose(st1.layers[0].S, st2.layers[0].S, atol=1e-5)

    # Outer-loop gradient flow reaches every parameter including W0_mlp
    loss = lm.loss(toks)
    loss.backward()
    for name, p in lm.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


# ---------------------------------------------------------------------- v1 Backward Compatibility


def test_v1_checkpoint_signature_and_state_dict_compat():
    """v1 configs deserialize identically, preserve exact v1 signature_material, and add zero v2 params."""
    v1_dict = {
        "domain": "text",
        "d_model": 256,
        "n_heads": 4,
        "n_layers": 4,
        "chunk": 64,
        "scan_chunk": 16,
        "conv_kernel": 4,
        "vocab_size": 4096,
        "tie_embeddings": True,
        "rule": "delta",
        "memory": "linear",
        "memory_input": "ssm_out",
        "mlp_mult": 4,
        "obs_dim": 4,
        "act_dim": 2,
        "ssm_c": 8.0,
        "beta_bias_init": 0.0,
        "alpha_bias_init": -4.0,
        "lam_init": 2.197,
        "chunk_momentum": 0.9,
        "chunk_orthogonalize": True,
        "chunk_lr": 0.1,
        "mem_hidden_mult": 2,
    }
    cfg = ModelConfig.from_dict(v1_dict)
    expected_sig = json.dumps(v1_dict, sort_keys=True, separators=(",", ":"))
    assert cfg.signature_material() == expected_sig

    # v2 config changes signature_material distinctly
    cfg_v2 = ModelConfig(rule="deltaproduct", learn_init_state=True)
    assert cfg_v2.signature_material() != cfg.signature_material()
    assert "learn_init_state" in cfg_v2.signature_material()

    # v1 models must not register any v2-only parameters
    for rule in ("delta", "chunk"):
        m_text = PlasticLM(ModelConfig(d_model=32, n_heads=2, n_layers=1, vocab_size=32, rule=rule))
        keys = set(m_text.state_dict().keys())
        assert not any(k.endswith(("W_gamma.weight", "W_gamma.bias", "S0_param", "W0_mlp")) for k in keys)

    m_phys = PlasticDynamics(ModelConfig(domain="physics", d_model=32, n_heads=2, n_layers=1, rule="delta"))
    assert not any(k.endswith(("W_gamma.weight", "S0_param", "W0_mlp")) for k in m_phys.state_dict())


# ---------------------------------------------------------------------- PlasticBackend / TransactionRunner Integration


@pytest.mark.parametrize(
    "cfg_kw",
    [
        dict(rule="deltaproduct", deltaproduct_m=2, learn_init_state=True, chunk=8),
        dict(rule="chunk", memory="mlp", chunk=8),
    ],
)
def test_transaction_runner_integration_v2_cores(cfg_kw):
    """PlasticBackend + TransactionRunner work cleanly with deltaproduct (learn_init_state) and memory='mlp'."""
    import warnings

    from plastic.backends.plastic import PlasticBackend
    from plastic.harness.policy import HarnessConfig
    from plastic.harness.transaction import TransactionRunner

    torch.manual_seed(77)
    cfg = ModelConfig(domain="text", d_model=32, n_heads=2, n_layers=2, vocab_size=32, **cfg_kw)
    model = PlasticLM(cfg).eval()
    backend = PlasticBackend(model, cfg, device=torch.device("cpu"))

    st0 = backend.init_state()
    assert all(not layer.S.requires_grad for layer in st0.layers)
    assert backend.is_finite(st0)

    hcfg = HarnessConfig(
        budget_chunk=1e6,
        budget_session=1e6,
        cusum_h=1e6,
        canary_delta_max=1e6,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runner = TransactionRunner(model, cfg, hcfg, device=torch.device("cpu"))
        toks = torch.randint(0, 32, (20,)).tolist()  # spans 2 full chunks + 4 pending tokens
        logits1 = runner.feed_tokens(toks[:11])
        logits2 = runner.feed_tokens(toks[11:])
        assert torch.isfinite(logits1).all() and torch.isfinite(logits2).all()
        assert logits1.shape == (32,) and logits2.shape == (32,)
        assert backend.is_finite(runner.working)
        assert backend.is_finite(runner.committed)
        # Verify state_dict roundtrip mid-chunk through PlasticBackend & TransactionRunner
        restored = backend.load_state_dict(backend.state_dict(runner.working))
        assert backend.is_finite(restored)
        runner2 = TransactionRunner(model, cfg, hcfg, device=torch.device("cpu"))
        runner2.load_state_dict(runner.state_dict())
        assert backend.is_finite(runner2.working)
        summary = runner.summary()
        assert summary["n_transactions"] == 2
        assert summary["pending"] == 4
        assert summary["pos"] == 20
        # Verify is_finite catches NaNs inside pending MlpChunkStats too
        if cfg.memory == "mlp":
            corrupted = restored.clone()
            assert corrupted.layers[0].chunk is not None
            corrupted.layers[0].chunk.k.fill_(float("nan"))
            assert not backend.is_finite(corrupted)

    autograd_warnings = [w for w in caught if "requires_grad" in str(w.message)]
    assert not autograd_warnings, [str(w.message) for w in autograd_warnings]
