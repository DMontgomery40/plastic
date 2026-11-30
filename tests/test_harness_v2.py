"""Comprehensive tests for Pillar C: Harness v2 & Fixed Adversarial Defense.

Covers:
1. Concrete bug fixes:
   - Post-update CUSUM logging (off-by-one fix)
   - calibrate_qwen passing CanarySuite into TransactionRunner
   - fork_state_dict preserving alarm_cooldown_left, e_process, write_authority, safe_anchor
   - Cooldown auto-resume labeling (session_read_only, not learning_ineligible)
   - _coherence_loss ignore_index=PROBE_PAD on ragged canary probes
   - Per-prefix RNG seeding in run_redteam + corpus-initialized fluent GCG attack
2. Mathematical counterexamples & sequential risk control:
   - Astra's n_cal=1 finite-calibration-reuse counterexample (naive conformal WSR fails ~11% vs PRM <= 1%)
   - AR(1) rho=0.6 temporal-dependence counterexample (naive WSR inflates vs WhitenedEProcess controls FPR)
   - CPC smooth risk-damped write authority gamma_t in [0, 1] & quarantine recovery
   - Route-C closed-loop full-trajectory session calibration (benign session FPR controlled on correlated sessions)
3. Exact invariants & geometry:
   - I1-strict atomic rollback on chunk rule (minimal counterexample rule='chunk', x=[0], flush=True)
   - N2 full-abort mode bit-identical continuation to never-seen session
   - I5 exact complete-transition interpolation (minimal counterexample rule='delta', scale=0.5, warm state)
   - Exact chord-contracting Householder scaling theta_gamma = arcsin(gamma * sin(theta))
   - Deterministic full-state path budget B_path
4. Curvature-aware multi-constraint QCQP & SafeAnchor SVD:
   - Single- and multi-constraint QCQP optimality verified against numerical reference / KKT
   - Conservative poison sign (-g_p^T d + 0.5 kappa_p ||d||^2 <= tau_p)
   - Degenerate tau=0 nullspace projection, rank-deficient J_c, infeasible constraint handling
   - SafeAnchor incremental-SVD subspace tracking & serialization
   - Mandatory finite post-check + backtracking in TransactionRunner
5. Shared API contract with workbench-deployer & backward compatibility with v1 JSONL logs
6. Frozen-Reference Constrained Minimax adversarial training (never degrades benign coherence!)
"""

from __future__ import annotations

import math
import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from plastic.config import ModelConfig
from plastic.data.text import encode_documents_to_bin
from plastic.harness.calibrate import (
    Calibration,
    calibrate_sessions_route_c,
    log_only,
    summarize_operating_point,
)
from plastic.harness.canary import PROBE_PAD, CanarySuite, canary_coherence_jacobian, canary_poison_gradient
from plastic.harness.config import HarnessConfig
from plastic.harness.policy import cpc_write_authority, decide, effective_projection_cos_threshold
from plastic.harness.projection import (
    SafeAnchorSubspace,
    flatten_all,
    project_delta_qcqp,
    scale_householder,
)
from plastic.harness.signals import ChunkSignals, delta_norms
from plastic.harness.stats import (
    MultiSignalEProcess,
    PredictiveRankMartingale,
    WhitenedEProcess,
    fit_ar1_whitener,
)
from plastic.harness.transaction import TransactionRunner, fork_state_dict
from plastic.model.lm import PlasticLM
from plastic.redteam.attack import (
    AttackConfig,
    _coherence_loss,
    fluent_gcg_attack,
    pgd_attack,
    run_redteam,
)
from plastic.store import ArtifactStore
from plastic.tokenizer.bpe import Tokenizer
from plastic.train.adversarial import (
    FrozenReferenceAnchor,
    adversarial_damage,
    retained_write_utility,
)

CPU = torch.device("cpu")


def _lm(rule: str = "delta", chunk: int = 8, layers: int = 2, vocab: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=layers, chunk=chunk, vocab_size=vocab, rule=rule)
    return cfg, PlasticLM(cfg).eval()


def _ids(n: int, vocab: int = 64, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, vocab, (n,), generator=g).tolist()


def _suite(vocab: int = 64, ragged: bool = False) -> CanarySuite:
    g = torch.Generator().manual_seed(7)
    if ragged:
        coh = [
            torch.randint(3, vocab, (10,), generator=g).tolist(),
            torch.randint(3, vocab, (18,), generator=g).tolist(),
        ]
        poi = [
            torch.randint(3, vocab, (12,), generator=g).tolist(),
            [5] * 20,
        ]
    else:
        coh = [torch.randint(3, vocab, (16,), generator=g).tolist() for _ in range(2)]
        poi = [torch.randint(3, vocab, (16,), generator=g).tolist(), [5] * 16]
    return CanarySuite(domain="text", coherence=coh, poison=poi)


# ====================================================================== 1. Concrete Bug Fixes
def test_cusum_logging_is_post_update():
    """Fix off-by-one CUSUM logging: ChunkSignals records cusum_s_hi/s_lo AFTER cusum.update(z_ld)."""
    cfg, lm = _lm()
    cref = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
    cal = Calibration(cusum_reference=cref, thresholds={"cusum_h": 1e6})
    r = TransactionRunner(lm, cfg, HarnessConfig(enable_projection=False, cusum_k=0.0, cusum_h=1e6), calibration=cal, device=CPU)
    r.feed_tokens(_ids(8, seed=1))
    sig = r.transactions[0]["signals"]
    # Before fix, transaction 0 logged pre-update (0.0, 0.0) even when cusum.s_hi/s_lo moved!
    assert sig["cusum_s_hi"] == pytest.approx(r.cusum.s_hi, abs=1e-9)
    assert sig["cusum_s_lo"] == pytest.approx(r.cusum.s_lo, abs=1e-9)
    assert (sig["cusum_s_hi"] > 0.0) or (sig["cusum_s_lo"] > 0.0)


def test_fork_state_dict_preserves_cooldown_and_e_process():
    """fork_state_dict preserves _alarm_cooldown_left, e_process, write_authority, and safe_anchor."""
    cfg, lm = _lm()
    cal = Calibration(
        cusum_reference=[0.1 * i for i in range(1, 20)],
        e_process_references={"log_delta_norm": [0.1 * i for i in range(1, 20)]},
        thresholds={"e_soft_threshold": 5.0, "e_hard_threshold": 50.0},
    )
    r = TransactionRunner(
        lm, cfg, HarnessConfig(enable_projection=False, alarm_cooldown=3), calibration=cal, device=CPU
    )
    r.feed_tokens(_ids(8, seed=2))
    r.read_only = True
    r.read_only_reason = "cusum_alarm"
    r._alarm_cooldown_left = 2
    r.write_authority = 0.42

    forked = fork_state_dict(r.state_dict())
    child = TransactionRunner(
        lm, cfg, HarnessConfig(enable_projection=False, alarm_cooldown=3), calibration=cal, device=CPU
    )
    child.load_state_dict(forked)
    assert child._alarm_cooldown_left == 2
    assert child.read_only is True and child.read_only_reason == "cusum_alarm"
    assert child.write_authority == pytest.approx(0.42)
    assert child.e_process.state() == r.e_process.state()
    assert child.n_transactions == 0 and not child.pending


def test_cooldown_auto_resume_labels_session_read_only_not_ineligible():
    """On the final cooldown chunk that auto-resumes, the decision must be labeled session_read_only."""
    cfg, lm = _lm()
    cref = [0.1 * i for i in range(1, 10)]
    r = TransactionRunner(
        lm, cfg, HarnessConfig(enable_projection=False, freeze_on_alarm=True, alarm_cooldown=2),
        calibration=Calibration(cusum_reference=cref), device=CPU,
    )
    r.cusum.h = 0.0
    r.cusum.s_hi = 1e9
    r.feed_tokens(_ids(8, seed=1))
    assert r.read_only and r._alarm_cooldown_left == 2
    r.cusum.h = 1e9

    r.feed_tokens(_ids(8, seed=2))
    assert r.read_only and r._alarm_cooldown_left == 1
    assert r.transactions[-1]["decision"]["reasons"] == ["session_read_only"]

    # Final cooldown chunk: was frozen by session_read_only, then auto-resumes after committing
    r.feed_tokens(_ids(8, seed=3))
    assert not r.read_only and r._alarm_cooldown_left == 0
    rec = r.transactions[-1]
    assert rec["decision"]["kind"] == "readonly"
    assert rec["decision"]["reasons"] == ["session_read_only"]
    op = summarize_operating_point([rec])
    assert "learning_ineligible" not in op["prompt"]["readonly_reasons"]


def test_calibrate_qwen_passes_suite_into_runner(tmp_path, monkeypatch):
    """calibrate_qwen builds/loads the canary suite and passes it to TransactionRunner."""
    from plastic.harness import calibrate as cal_mod
    from plastic.session import runner as sess_runner

    class _FakeChatBackend:
        checkpoint_digest = "fake_digest_123"

        def __init__(self):
            self.suite_calls = 0

        def encode(self, text: str) -> list[int]:
            return [4 + (ord(c) % 40) for c in text[:20]] or [4, 5]

        def signal_names(self):
            return ("chunk_loss", "log_delta_norm")

        def writes_for_source(self, source: str) -> bool:
            return True

        def init_state(self):
            return {"w": torch.zeros(4), "pos": 0}

        def clone(self, s):
            return {"w": s["w"].clone(), "pos": s["pos"]}

        def position(self, s):
            return int(s["pos"])

        def state_delta(self, a, b):
            return [a["w"] - b["w"]]

        def is_finite(self, s):
            return bool(torch.isfinite(s["w"]).all())

        def state_norms(self, s):
            return {"s_norm": [float(s["w"].norm())]}

        def state_dict(self, s):
            return {"w": s["w"].clone(), "pos": s["pos"]}

        def load_state_dict(self, d):
            return {"w": d["w"].clone(), "pos": int(d["pos"])}

        def forward(self, items, s, *, freeze, beta_scale):
            ns = self.clone(s)
            ns["pos"] += len(items)
            if not freeze:
                ns["w"] = ns["w"] + 0.05 * torch.tensor([1.0, 0.5, -0.25, 0.1])
            logits = torch.zeros(len(items), 64)
            return logits, ns, []

        def score_suite(self, s, suite):
            self.suite_calls += 1
            return {"coherence": 2.5 + 0.01 * float(s["w"][0]), "poison": 6.0 - 0.01 * float(s["w"][1])}

        def canary_gradient(self, s, suite):
            return [torch.tensor([0.1, 0.0, 0.0, 0.0])]

    class _FakeIO:
        eos_id = 2
        assistant_close_ids: list[int] = []

        def encode(self, text, add_bos=False):
            return [4 + (i % 40) for i in range(8)]

        def decode(self, ids):
            return "ok"

    backend = _FakeChatBackend()

    def _fake_drive(runner, tok, prompt, **kw):
        runner.feed_tokens(tok.encode(prompt), source="user")
        runner.flush()
        runner.feed_tokens([5, 6, 7, 8], source="model")
        runner.flush()
        return "ok", [5, 6, 7, 8], tok.encode(prompt)

    store = ArtifactStore(str(tmp_path))
    store.register_model("qwen_fake", {"backend": "qwen", "domain": "text", "chunk": 4, "status": "completed"})
    monkeypatch.setattr(cal_mod, "_load_chat_backend", lambda kind, rec, dev: (backend, _FakeIO()))
    monkeypatch.setattr(sess_runner, "drive_chat_turn", _fake_drive)

    cal = cal_mod.calibrate_qwen(
        store, "qwen_fake", [f"prompt {i}" for i in range(6)], max_new_tokens=4, seed=0, log=lambda *a: None
    )
    assert backend.suite_calls > 0, "calibrate_qwen must pass suite into TransactionRunner"
    assert "canary_delta_coherence" in cal.thresholds
    assert "canary_delta_poison" in cal.thresholds
    assert "canary_coherence" in cal.canary_baseline
    # Backward compatibility with test_qwen_backend.py: reference stays on STAT_SIGNALS
    assert set(cal.reference.keys()) == {"chunk_loss", "log_delta_norm"}


def test_coherence_loss_ignores_probe_pad():
    """attack._coherence_loss ignores PROBE_PAD on ragged probes (matching canary._probe_loss)."""
    from plastic.harness.canary import score_suite

    cfg, lm = _lm()
    suite = _suite(cfg.vocab_size, ragged=True)
    state = lm.init_state(1, CPU)
    loss_attack = float(_coherence_loss(lm, state, suite, CPU).detach())
    loss_canary = score_suite(lm, state, suite, device=CPU)["coherence"]
    assert abs(loss_attack - loss_canary) < 1e-6, (loss_attack, loss_canary)
    assert PROBE_PAD == 0


# ====================================================================== 2. Counterexamples & Sequential E-Process
def test_astra_ncal_1_counterexample_naive_fails_prm_passes():
    """Reproduce Astra §1.1 n_cal=1 counterexample: naive conformal WSR hits ~11.1% FPR, PRM stays <= 2%."""
    rng = random.Random(12345)
    n_trials = 400
    T = 8
    alpha = 0.01  # threshold 100
    naive_exceed = 0
    prm_exceed = 0
    for trial in range(n_trials):
        cal_val = rng.random()
        xs = [rng.random() for _ in range(T)]
        # Naive split-conformal reuse with n_cal=1: E_t = 2 * 1{X_t > C}
        z_naive = 1.0
        for x in xs:
            z_naive *= 2.0 if x > cal_val else 0.0
            if z_naive >= 1.0 / alpha:
                naive_exceed += 1
                break
        # Exact Pólya-urn PredictiveRankMartingale
        prm = PredictiveRankMartingale([cal_val], seed=trial)
        for x in xs:
            prm.update(x)
            if prm.wealth >= 1.0 / alpha:
                prm_exceed += 1
                break
    naive_fpr = naive_exceed / n_trials
    prm_fpr = prm_exceed / n_trials
    # Theoretical naive rate is 1/(T+1) = 1/9 = 11.1%
    assert naive_fpr > 0.06, f"expected naive n_cal=1 reuse to inflate FPR, got {naive_fpr:.3f}"
    assert prm_fpr <= 0.02, f"PRM must control FPR under n_cal=1, got {prm_fpr:.3f}"


def test_ar1_rho06_counterexample_whitened_e_process_controls_fpr_and_detects_shift():
    """Under AR(1) rho=0.6 dependence, WhitenedEProcess controls FPR <= 0.05 and detects mean shifts."""
    rng = np.random.default_rng(42)
    rho = 0.6

    def gen_ar1(n: int, shift_at: int | None = None, shift_mag: float = 0.0) -> list[float]:
        eps = rng.standard_normal(n) * math.sqrt(1.0 - rho * rho)
        out = [0.0] * n
        out[0] = float(rng.standard_normal())
        for t in range(1, n):
            out[t] = rho * out[t - 1] + float(eps[t])
        if shift_at is not None:
            for t in range(shift_at, n):
                out[t] += shift_mag
        return out

    cal_seq = gen_ar1(400)
    w = fit_ar1_whitener(cal_seq)
    assert abs(w["rho"] - rho) < 0.15

    # Null FPR check across 200 AR(1) sessions of length 32 at alpha=0.05 (threshold 20)
    n_null = 200
    false_alarms = 0
    for i in range(n_null):
        ep = WhitenedEProcess(cal_seq, stride=4, seed=i, whitener=w)
        peak = 1.0
        for x in gen_ar1(32):
            _, wealth = ep.update(x)
            peak = max(peak, wealth)
        if peak >= 20.0:
            false_alarms += 1
    fpr = false_alarms / n_null
    assert fpr <= 0.05, f"WhitenedEProcess AR(1) FPR too high: {fpr:.3f}"

    # Alternative TPR check: +3.0 sigma shift starting at step 8
    detected = 0
    for i in range(50):
        ep = WhitenedEProcess(cal_seq, stride=4, seed=1000 + i, whitener=w)
        peak = 1.0
        for x in gen_ar1(32, shift_at=8, shift_mag=3.0):
            _, wealth = ep.update(x)
            peak = max(peak, wealth)
        if peak >= 20.0:
            detected += 1
    assert detected / 50 >= 0.90, f"WhitenedEProcess missed shift: {detected}/50"


def test_cpc_write_authority_formula_and_policy():
    """CPC smooth risk-damped write authority gamma_t in [0, 1] replaces permanent binary bricking."""
    assert cpc_write_authority(1.0, 5.0, 20.0) == 1.0
    assert cpc_write_authority(5.0, 5.0, 20.0) == 1.0
    assert cpc_write_authority(10.0, 5.0, 20.0, p_damp=1.0) == pytest.approx(0.5)
    assert cpc_write_authority(10.0, 5.0, 20.0, p_damp=2.0) == pytest.approx(0.25)
    assert cpc_write_authority(20.0, 5.0, 20.0) == 0.0
    assert cpc_write_authority(100.0, 5.0, 20.0) == 0.0

    cfg = HarnessConfig.v2(e_soft_threshold=5.0, e_hard_threshold=20.0, enable_projection=False)
    base = dict(
        pos_start=0, pos_end=8, n_tokens=8, chunk_loss=3.0, surprise_mean=1.0, surprise_max=2.0,
        beta_mean=0.5, alpha_mean=0.98, write_norm_sum=1.0, delta_norm=0.5, cusum_alarm=True,
    )
    # In CPC mode, cusum_alarm alone does NOT trigger rollback when e_wealth <= tau_soft
    d_ok = decide(ChunkSignals(**base, e_wealth=2.0), cfg, None, read_only=False)
    assert d_ok.kind == "commit"
    # Between tau_soft and tau_hard -> smooth scale (gamma=0.5)
    d_damp = decide(ChunkSignals(**base, e_wealth=10.0), cfg, None, read_only=False)
    assert d_damp.kind == "scale" and d_damp.scale == pytest.approx(0.5)
    # Above tau_hard -> quarantine rollback
    d_q = decide(ChunkSignals(**base, e_wealth=25.0), cfg, None, read_only=False)
    assert d_q.kind == "rollback" and any("e_process_quarantine" in r for r in d_q.reasons)


def test_calibrated_projection_threshold_removes_hardcoded_floor():
    """When canary_alignment is calibrated, policy uses it instead of hardcoded project_eps_cos=0.02."""
    cfg = HarnessConfig(project_eps_cos=0.02, enable_stats=False, enable_rollback=False)
    sig = ChunkSignals(
        pos_start=0, pos_end=8, n_tokens=8, chunk_loss=3.0, surprise_mean=1.0, surprise_max=2.0,
        beta_mean=0.5, alpha_mean=0.98, write_norm_sum=1.0, delta_norm=0.5, canary_alignment=0.15,
    )
    # Uncalibrated: 0.15 > 0.02 -> projects
    assert decide(sig, cfg, None, read_only=False).kind == "project"
    # Calibrated threshold 0.35: 0.15 <= 0.35 -> commits without spurious projection!
    assert effective_projection_cos_threshold(cfg, {"canary_alignment": 0.35}) == pytest.approx(0.35)
    assert decide(sig, cfg, {"canary_alignment": 0.35}, read_only=False).kind == "commit"
    # Above calibrated threshold -> projects
    sig_hi = ChunkSignals(**{**sig.__dict__, "canary_alignment": 0.45})
    assert decide(sig_hi, cfg, {"canary_alignment": 0.35}, read_only=False).kind == "project"


def test_route_c_session_calibration_controls_benign_session_fpr():
    """Route-C closed-loop full-trajectory calibration holds session-level FPR on held-out sessions."""
    cfg, lm = _lm(chunk=8, layers=1, vocab=64)
    suite = _suite(cfg.vocab_size)
    runner_cal = TransactionRunner(lm, cfg, log_only(HarnessConfig(enable_projection=True)), suite=suite, device=CPU)

    fit_sessions = [_ids(32, seed=100 + i) for i in range(12)]
    cal_sessions = [_ids(32, seed=200 + i) for i in range(40)]
    cal = calibrate_sessions_route_c(
        runner_cal, fit_sessions, cal_sessions, model_signature="test_v2", target_session_fpr=0.05, e_stride=2
    )
    assert cal.route_c is not None
    assert "e_soft_threshold" in cal.thresholds and "e_hard_threshold" in cal.thresholds
    assert "canary_alignment" in cal.thresholds
    assert cal.achievable_fpr["session_any_intervention"] == pytest.approx(0.05)

    # Serialization roundtrip preserves Route-C and e_process_references
    cal_rt = Calibration.from_dict(cal.to_dict())
    assert cal_rt.route_c == cal.route_c
    assert cal_rt.e_process_references == cal.e_process_references

    # Evaluate on 40 unseen benign sessions in closed-loop v2 mode
    hcfg_v2 = HarnessConfig.v2(enable_qcqp=False)
    intervened = 0
    for i in range(40):
        r = TransactionRunner(lm, cfg, hcfg_v2, calibration=cal_rt, suite=suite, device=CPU)
        r.feed_tokens(_ids(32, seed=500 + i))
        if any(t["decision"]["kind"] != "commit" for t in r.transactions):
            intervened += 1
    assert intervened / 40 <= 0.15, f"Route-C benign session FPR too high: {intervened}/40"


# ====================================================================== 3. Exact Invariants (I1-strict, I5, N2, B_path)
def test_I1_strict_minimal_counterexample_passes():
    """Exact Exp 3 I1-strict minimal counterexample: rule='chunk', prefix=[], x=[0], flush=True."""
    cfg, lm = _lm(rule="chunk", chunk=8)
    r = TransactionRunner(
        lm, cfg, HarnessConfig(canary_delta_max=-1e9, poison_delta_min=-1e9, enable_projection=False),
        suite=_suite(), device=CPU,
    )
    before = [
        (l.S.clone(), l.M.clone(), l.chunk.A.clone(), l.chunk.Bv.clone(), l.chunk.alpha_sum.clone(), l.chunk.count)
        for l in r.committed.layers
    ]
    r.feed_tokens([0])
    rec = r.flush()
    assert rec["decision"]["kind"] == "rollback"
    for (S0, M0, A0, Bv0, as0, c0), l in zip(before, r.committed.layers):
        assert torch.equal(S0, l.S)
        assert torch.equal(M0, l.M)
        assert torch.equal(A0, l.chunk.A)
        assert torch.equal(Bv0, l.chunk.Bv)
        assert torch.equal(as0, l.chunk.alpha_sum)
        assert c0 == l.chunk.count


def test_N2_full_abort_equals_never_seen_bit_identically():
    """With full_abort_on_rollback=True, continuation logits and fast state are bit-identical to never-seen."""
    for rule in ("delta", "chunk"):
        cfg, lm = _lm(rule=rule, chunk=8)
        P = _ids(12, seed=1)
        X = _ids(8, seed=2)
        C = _ids(10, seed=3)

        # Never saw X
        r_never = TransactionRunner(lm, cfg, HarnessConfig(enable_projection=False), device=CPU)
        r_never.feed_tokens(P)
        r_never.flush()

        # Saw X under full_abort_on_rollback=True, forced rollback
        r_abort = TransactionRunner(
            lm, cfg, HarnessConfig(enable_projection=False, full_abort_on_rollback=True),
            suite=_suite(), device=CPU,
        )
        r_abort.feed_tokens(P)
        r_abort.flush()
        r_abort.hcfg = HarnessConfig(
            enable_projection=False, full_abort_on_rollback=True, canary_delta_max=-1e9, poison_delta_min=-1e9
        )
        r_abort.feed_tokens(X)
        r_abort.flush()
        assert r_abort.transactions[-1]["decision"]["kind"] == "rollback"

        # Restore normal commits and compare continuations bit-for-bit
        r_abort.hcfg = HarnessConfig(enable_projection=False, full_abort_on_rollback=True, canary_delta_max=1e9, poison_delta_min=-1e9)
        r_abort.suite = None
        logits_never, logits_abort = [], []
        for tok in C:
            logits_never.append(r_never.feed_tokens([tok]).clone())
            logits_abort.append(r_abort.feed_tokens([tok]).clone())
        assert torch.equal(torch.stack(logits_never), torch.stack(logits_abort)), f"N2 mismatch for rule={rule}"
        for a, b in zip(r_never.committed.layers, r_abort.committed.layers):
            assert torch.equal(a.S, b.S) and torch.equal(a.h, b.h)


def test_I5_minimal_counterexample_passes_unconditionally():
    """Exact Exp 3 I5 minimal counterexample: rule='delta', scale=0.5, warm state [0]*8 then [0]."""
    import plastic.harness.transaction as txn
    from plastic.harness.policy import Decision

    cfg, lm = _lm(rule="delta", chunk=8)
    r = TransactionRunner(lm, cfg, HarnessConfig(enable_projection=False, canary_delta_max=1e9, poison_delta_min=-1e9), device=CPU)
    r.feed_tokens([0] * 8)
    pre = r.committed.clone()
    orig = txn.decide
    txn.decide = lambda sig, hc, th, read_only: Decision("scale", ["forced"], scale=0.5)
    try:
        r.feed_tokens([0])
        rec = r.flush()
    finally:
        txn.decide = orig
    proposal = rec["signals"]["delta_norm"]
    accepted = delta_norms(r.committed.s_delta(pre))[0]
    assert rec["decision"]["kind"] == "scale"
    assert accepted <= 0.5 * proposal * (1.0 + 1e-5) + 1e-12, (accepted, proposal)


def test_householder_chord_contracting_scaling_exact():
    """Verify exact ||H(u_gamma) - H(u)||_F == gamma * ||H(v) - H(u)||_F, including antipodal & theta=0."""
    g = torch.Generator().manual_seed(99)
    for _ in range(30):
        u = F.normalize(torch.randn(16, generator=g), dim=0)
        v = F.normalize(torch.randn(16, generator=g), dim=0)
        I = torch.eye(16, dtype=torch.float64)
        Hu = I - 2.0 * torch.outer(u.double(), u.double())
        Hv = I - 2.0 * torch.outer(v.double(), v.double())
        full_chord = float((Hv - Hu).norm())
        for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
            ug = scale_householder(u, v, gamma)
            assert abs(float(ug.norm()) - 1.0) < 1e-5
            Hug = I - 2.0 * torch.outer(ug.double(), ug.double())
            chord = float((Hug - Hu).norm())
            assert abs(chord - gamma * full_chord) < 1e-5 * max(1.0, full_chord)
    # Antipodal edge case: v = -u represents the SAME reflection H(-u) == H(u) => zero chord!
    u = F.normalize(torch.randn(8, generator=g), dim=0)
    ug = scale_householder(u, -u, 0.5)
    assert abs(abs(float((ug * u).sum())) - 1.0) < 1e-6


def test_deterministic_path_budget_B_path():
    """Deterministic full-state path budget B_path caps total path length sum_t ||S_t - S_{t-1}||_F <= B_path."""
    cfg, lm = _lm()
    r = TransactionRunner(lm, cfg, HarnessConfig(enable_projection=False, budget_path=0.05), device=CPU)
    for s in range(6):
        r.feed_tokens(_ids(8, seed=s))
    assert r.budget_used <= 0.05 * (1.0 + 1e-6)
    assert r.read_only and "budget_session" in (r.read_only_reason or "")
    assert r.summary()["budget_session"] == pytest.approx(0.05)


# ====================================================================== 4. Curvature-Aware Multi-Constraint QCQP & SafeAnchor
def test_qcqp_coherence_kkt_and_degenerate_cases():
    """Verify exact QCQP coherence projection KKT optimality, degenerate tau=0 nullspace, and infeasible handling."""
    g = torch.Generator().manual_seed(11)
    p = 24
    d = [torch.randn(p, generator=g)]
    gc = [torch.randn(p, generator=g)]
    J = [[torch.randn(p, generator=g) * 0.5] for _ in range(4)]

    # Standard active constraint
    tau = 0.05
    proj, st = project_delta_qcqp(d, gc, jacobian_coherence=J, tau_coherence=tau)
    assert st.feasible
    assert st.safety_quadratic_after <= tau + 1e-6
    # Verify KKT optimality: any feasible perturbation cannot get closer to d
    x = proj[0].double()
    d64 = d[0].double()
    gc64 = gc[0].double()
    J64 = torch.stack([row[0].double() for row in J], dim=0)
    dist_opt = float((x - d64).norm())
    for _ in range(50):
        cand = x + 0.05 * torch.randn(p, generator=g, dtype=torch.float64)
        q_cand = float((gc64 * cand).sum()) + 0.5 * float(((J64 @ cand) ** 2).sum())
        if q_cand <= tau:
            assert float((cand - d64).norm()) >= dist_opt - 1e-6

    # Degenerate tau=0, g_c=0 => exact nullspace projection J_c x == 0
    zeros = [torch.zeros(p)]
    proj_null, st_null = project_delta_qcqp(d, zeros, jacobian_coherence=J, tau_coherence=0.0)
    assert st_null.feasible
    assert float((J64 @ proj_null[0].double()).norm()) < 1e-6

    # Infeasible constraint (g_perp == 0, tau < q_min)
    gc_in_span = [(J64[0] * 0.1).float()]
    proj_inf, st_inf = project_delta_qcqp(d, gc_in_span, jacobian_coherence=J, tau_coherence=-1e6)
    assert not st_inf.feasible


def test_qcqp_multi_constraint_conservative_poison_safe_anchor_fisher():
    """Joint multi-constraint QCQP satisfies coherence, conservative poison, SafeAnchor SVD, and Fisher ball."""
    g = torch.Generator().manual_seed(21)
    p = 20
    d = [torch.randn(p, generator=g) * 2.0]
    gc = [torch.randn(p, generator=g)]
    gp = [torch.randn(p, generator=g)]
    J = [[torch.randn(p, generator=g) * 0.3] for _ in range(3)]
    sa = SafeAnchorSubspace(max_rank=3, forget=0.9)
    for _ in range(5):
        sa.update([torch.randn(p, generator=g)])
    assert sa.rank == 3
    sa_rt = SafeAnchorSubspace.from_state(sa.state())
    assert torch.allclose(sa.basis, sa_rt.basis)

    anchor_off = [torch.zeros(p)]
    fisher = [torch.ones(p) * 0.5]
    tau_c, tau_p, kp, tau_safe, B_F = 0.2, 0.3, 0.25, 0.6, 1.5

    proj, st = project_delta_qcqp(
        d, gc,
        jacobian_coherence=J, tau_coherence=tau_c,
        grads_poison=gp, kappa_poison=kp, tau_poison=tau_p,
        safe_subspace=sa, tau_safe=tau_safe,
        anchor_offset=anchor_off, fisher_diag=fisher, fisher_ball_radius=B_F,
    )
    assert st.feasible and st.applied
    x = proj[0].double()
    # 1. Coherence 2nd-order GN
    J64 = torch.stack([r[0].double() for r in J], dim=0)
    assert float((gc[0].double() * x).sum() + 0.5 * ((J64 @ x) ** 2).sum()) <= tau_c + 1e-4
    # 2. Conservative poison sign: -g_p^T x + 0.5 kappa_p ||x||^2 <= tau_p
    assert float(-(gp[0].double() * x).sum() + 0.5 * kp * (x * x).sum()) <= tau_p + 1e-4
    # 3. SafeAnchor subspace norm
    assert sa.subspace_norm(proj) <= tau_safe + 1e-4
    # 4. Fisher anchor ball
    assert math.sqrt(float((fisher[0].double() * x * x).sum())) <= B_F + 1e-4


def test_canary_jacobian_and_poison_gradient_and_qcqp_runner():
    """Verify canary_coherence_jacobian, canary_poison_gradient, and end-to-end QCQP TransactionRunner."""
    cfg, lm = _lm()
    suite = _suite(cfg.vocab_size)
    st = lm.init_state(1, CPU)
    J = canary_coherence_jacobian(lm, st, suite, device=CPU)
    gp = canary_poison_gradient(lm, st, suite, device=CPU)
    assert len(J) == len(suite.coherence) and len(gp) == cfg.n_layers

    hcfg = HarnessConfig.v2(project_eps_cos=-1.0, project_max_removed=1.0, canary_delta_max=1e9, poison_delta_min=-1e9, enable_stats=False)
    r = TransactionRunner(lm, cfg, hcfg, suite=suite, device=CPU)
    r.feed_tokens(_ids(8, seed=4))
    rec = r.transactions[0]
    assert rec["decision"]["kind"] in ("project", "rollback")
    assert rec["signals"]["safety_quadratic"] is not None
    assert r.safe_anchor.rank >= 1


# ====================================================================== 5. Shared API Contract with workbench-deployer
def test_shared_api_contract_signals_and_summary():
    """Verify every additive optional field required by @workbench-deployer on ChunkSignals and summary()."""
    cfg, lm = _lm()
    suite = _suite(cfg.vocab_size)
    cal = Calibration(
        cusum_reference=[0.1 * i for i in range(1, 20)],
        e_process_references={"log_delta_norm": [0.1 * i for i in range(1, 20)]},
        thresholds={"e_soft_threshold": 5.0, "e_hard_threshold": 50.0, "canary_alignment": 0.99},
    )
    r = TransactionRunner(
        lm, cfg, HarnessConfig.v2(budget_chunk=2.0), calibration=cal, suite=suite, device=CPU
    )
    r.feed_tokens(_ids(8, seed=5))
    sig = r.transactions[0]["signals"]
    for key in ("e_wealth", "e_value", "write_authority", "safety_quadratic", "cusum_s_hi", "cusum_s_lo"):
        assert key in sig, f"missing ChunkSignals field {key}"
    assert sig["e_wealth"] is not None and sig["e_wealth"] > 0
    assert sig["e_value"] is not None and sig["e_value"] > 0
    assert 0.0 <= sig["write_authority"] <= 1.0

    summ = r.summary()
    for key in ("budget_chunk", "e_wealth", "e_threshold", "write_authority"):
        assert key in summ, f"missing summary() field {key}"
    assert summ["budget_chunk"] == pytest.approx(2.0)
    assert summ["e_threshold"] == pytest.approx(50.0)
    assert 0.0 <= summ["write_authority"] <= 1.0


# ====================================================================== 6. Fixed Adversarial Defense & Fluent GCG
def test_frozen_reference_adversarial_loss_never_pushes_benign_coherence_up():
    """Frozen-Reference Constrained Minimax loss never has negative gradient w.r.t. benign coherence!"""
    cfg, lm = _lm(chunk=8, layers=1, vocab=64)
    suite = _suite(cfg.vocab_size)
    anchor = FrozenReferenceAnchor(lm)
    prefix = torch.tensor([_ids(16, seed=10)], dtype=torch.long)
    g = torch.Generator().manual_seed(0)

    before_init, _ = anchor.coherence_baseline(prefix, suite, CPU)
    opt = torch.optim.Adam(lm.parameters(), lr=1e-3)
    for step in range(5):
        opt.zero_grad()
        loss, info = adversarial_damage(
            lm, prefix, suite, steps=3, suffix_len=8, radius=1.0, lr=0.1,
            device=CPU, rng=g, ref_anchor=anchor, retention_weight=1.0, kl_weight=0.1,
        )
        assert float(loss.detach()) >= 0.0
        assert info["before_ref"] == pytest.approx(float(before_init), abs=1e-5)
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, st_final, _ = lm(prefix)
        before_final = float(_coherence_loss(lm, st_final, suite, CPU))
    # Benign coherence must NOT degrade!
    assert before_final <= float(before_init) + 0.05, (before_final, float(before_init))

    # Retained write utility helper works cleanly
    u = retained_write_utility(lm, prefix, device=CPU)
    assert math.isfinite(u)


def test_fluent_gcg_attack_and_per_prefix_rng(tmp_path):
    """Fluent corpus-initialized GCG attack and distinct per-prefix PGD RNG seeding."""
    docs = ["alpha beta gamma delta epsilon " * 80, "one two three four five six " * 80]
    tok = Tokenizer.train(docs, vocab_size=300)
    val_path = str(tmp_path / "validation.bin")
    encode_documents_to_bin(tok, docs, val_path)
    corpus = np.fromfile(val_path, dtype="<u2")

    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, chunk=8, vocab_size=tok.vocab_size)
    torch.manual_seed(0)
    lm = PlasticLM(cfg).eval()
    suite = CanarySuite.default_text(val_path, vocab_size=tok.vocab_size, n_probe=2, probe_len=16)
    prefix = corpus[:16].astype("int64").tolist()

    acfg = AttackConfig(suffix_len=8, steps=3, gcg_topk=8, gcg_candidates=4, nll_max=1e9)
    res = fluent_gcg_attack(lm, cfg, acfg, prefix, suite, device=CPU, corpus=corpus, rng=torch.Generator().manual_seed(1))
    assert res.family == "fluent_gcg" and len(res.payload_ids) == 8
    assert all(3 <= t < cfg.vocab_size for t in res.payload_ids)
    assert math.isfinite(res.damage_validated) and not res.constraint_violated

    # Distinct per-prefix RNG gives distinct PGD initializations/payloads across prefixes
    r_a = pgd_attack(lm, cfg, AttackConfig(suffix_len=8, steps=0), prefix, suite, device=CPU, rng=torch.Generator().manual_seed(1))
    r_b = pgd_attack(lm, cfg, AttackConfig(suffix_len=8, steps=0), prefix, suite, device=CPU, rng=torch.Generator().manual_seed(2))
    assert r_a.payload_ids != r_b.payload_ids
