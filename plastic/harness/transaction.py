"""The chunk transaction runner.

Inputs advance the ``working`` state; at every chunk boundary the runner measures
the chunk (loss, surprise, β, update norm, Fisher, canaries, alignment, robust z,
CUSUM, budget), asks the policy for a decision, and applies it:

- commit:   committed := working
- rollback: working := committed, the chunk is reprocessed frozen (read, not learned), committed := working
- scale:    working := committed, the chunk is reprocessed with β scaled, committed := working
- project:  the multi-layer S delta is projected against the coherence-canary gradient;
            if too much of it is removed the decision falls back to rollback
- readonly: an observation, not an intervention — a chunk that proposed no write (its tokens
            were learning-ineligible, e.g. generation, or the session is read-only from a spent
            budget or latched alarm). Its already-frozen state is committed directly; nothing
            was rejected, so it must not be counted as an intervention.

Outputs already produced inside a chunk are not retracted. Everything the
runner decides is logged with every signal that informed it.
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from plastic.backends.plastic import PlasticBackend
from plastic.config import ModelConfig
from plastic.harness.calibrate import Calibration
from plastic.harness.canary import CanarySuite, canary_coherence_jacobian, canary_poison_gradient
from plastic.harness.config import HarnessConfig
from plastic.harness.fisher import fisher_norm
from plastic.harness.policy import (
    Decision,
    constraint_violations,
    cpc_write_authority,
    decide,
    effective_e_thresholds,
    effective_projection_cos_threshold,
)
from plastic.harness.projection import (
    SafeAnchorSubspace,
    flatten_all,
    project_delta,
    project_delta_qcqp,
)
from plastic.harness.signals import (
    STAT_SIGNALS,
    ChunkSignals,
    compression_ratio,
    compute_z,
    cosine,
    delta_norms,
    summarize_memory_signals,
)
from plastic.harness.stats import Cusum, MultiSignalEProcess, SignalHistory, robust_z
from plastic.model.memory import MemorySignals
from plastic.model.state import SessionState

Source = Literal["user", "model"]


def _restore_learning_state(target: Any, source: Any) -> None:
    """Restore the complete learning-state tuple ``(S, M, chunk pending stats)`` bit-identically.

    Preserves activation / SSM buffers (``h``, ``conv_ssm``, ``conv_mem``) and ``pos`` on
    ``target`` while guaranteeing ``I1-strict``: a rolled-back or frozen chunk never mutates
    fast weights OR pending chunk statistics (``A, Bv, alpha_sum, count``).
    """
    if not (hasattr(target, "layers") and hasattr(source, "layers")):
        return
    for dst, src in zip(target.layers, source.layers):
        if hasattr(dst, "S") and hasattr(src, "S") and src.S is not None:
            dst.S = src.S.clone()
        if hasattr(dst, "M") and hasattr(src, "M"):
            dst.M = None if src.M is None else src.M.clone()
        if hasattr(dst, "chunk") and hasattr(src, "chunk"):
            dst.chunk = None if src.chunk is None else src.chunk.map(lambda t: t.clone())


class TransactionRunner:
    def __init__(
        self,
        model,
        model_cfg: ModelConfig,
        harness_cfg: HarnessConfig,
        *,
        calibration: Calibration | None = None,
        suite: CanarySuite | None = None,
        device: torch.device | str = "cpu",
        backend: Any = None,
    ) -> None:
        self.model = model
        self.cfg = model_cfg
        self.hcfg = harness_cfg
        self.calibration = calibration
        self.suite = suite
        self.device = torch.device(device)
        self.L = int(model_cfg.chunk)
        self.domain = model_cfg.domain
        self.fisher = calibration.fisher if calibration is not None else None
        # a pretrained backend (e.g. QwenBackend) may be supplied directly; otherwise the native
        # model is wrapped. model_cfg still carries the chunk size and domain either way.
        self.backend = backend if backend is not None else PlasticBackend(model, model_cfg, device=self.device)

        self.committed: SessionState = self.backend.init_state()
        self.working: SessionState = self.backend.clone(self.committed)
        self.anchor: SessionState = self.backend.clone(self.committed)
        self.pending: list[Any] = []
        self.pending_targets: list[Tensor] = []
        self.pending_sources: list[str] = []
        self.pending_loss: list[float | None] = []
        self.pending_signals: list[list[MemorySignals]] = []
        self.pending_eligible = False  # any pending token processed with learning enabled
        self._last_logits: Tensor | None = None
        self._committed_last_logits: Tensor | None = None
        self.history: dict[str, SignalHistory] = {n: SignalHistory(harness_cfg.history_window) for n in STAT_SIGNALS}
        self.cusum = Cusum(harness_cfg.cusum_k, self._effective_cusum_h())
        self.e_process = self._build_e_process()
        self.write_authority: float = 1.0
        self.safe_anchor = SafeAnchorSubspace(max_rank=harness_cfg.qcqp_safe_rank)
        self.budget_used = 0.0
        self._exhausted = False
        self.read_only = False
        self.read_only_reason: str | None = None
        self._alarm_cooldown_left = 0
        self.n_transactions = 0
        self.transactions: list[dict[str, Any]] = []

    def _build_e_process(self) -> MultiSignalEProcess:
        """Build the anytime-valid whitened e-process from calibration references."""
        refs: dict[str, list[float]] = {}
        if self.calibration is not None:
            e_refs = getattr(self.calibration, "e_process_references", None)
            if isinstance(e_refs, dict) and e_refs:
                refs = {k: list(v) for k, v in e_refs.items() if len(v) >= 2}
            else:
                if self.calibration.cusum_reference and len(self.calibration.cusum_reference) >= 2:
                    refs["log_delta_norm"] = list(self.calibration.cusum_reference)
                for name in STAT_SIGNALS:
                    if name not in refs:
                        seq = self.calibration.reference.get(name)
                        if seq and len(seq) >= 8:
                            refs[name] = list(seq)
        return MultiSignalEProcess(refs, stride=self.hcfg.e_stride, seed=0)

    def _cpc_active(self) -> bool:
        if self.hcfg.use_cpc_control:
            return True
        if self.calibration is not None and "e_soft_threshold" in self.calibration.thresholds:
            return True
        return False

    def _effective_session_budget(self) -> float | None:
        caps: list[float] = []
        if self.hcfg.budget_session is not None:
            caps.append(float(self.hcfg.budget_session))
        if self.hcfg.budget_path is not None:
            caps.append(float(self.hcfg.budget_path))
        return min(caps) if caps else None

    def _effective_cusum_h(self) -> float:
        """The calibrated CUSUM threshold when one exists, else the configured default."""
        if self.calibration is not None and "cusum_h" in self.calibration.thresholds:
            return float(self.calibration.thresholds["cusum_h"])
        return float(self.hcfg.cusum_h)

    # ------------------------------------------------------------------ feeding
    @property
    def pos(self) -> int:
        return self.backend.position(self.working)

    def _forward_segment(self, freeze: bool, beta_scale: float, items: list[Any]) -> tuple[Tensor, list[MemorySignals]]:
        out, self.working, signals = self.backend.forward(items, self.working, freeze=freeze, beta_scale=beta_scale)
        return out, signals

    def _token_freeze(self, source: str) -> bool:
        # An explicit session read-only (spent budget / latched alarm / requested freeze) always wins.
        # Otherwise the backend declares whether this source writes: plastic freezes generation
        # read-only (writes_for_source("model") is False) unless learn_from_generation; Qwen's
        # generation writes its recurrent state (writes_for_source True) and is never frozen by
        # default — those native writes are accounted, not treated as free observations.
        if self.read_only:
            return True
        if self.backend.writes_for_source(source):
            return False
        return not self.hcfg.learn_from_generation

    def feed_tokens(self, ids: list[int], *, source: Source = "user") -> Tensor | None:
        if self.domain != "text":
            raise ValueError("feed_tokens is for text sessions")
        i = 0
        while i < len(ids):
            if not self.pending:
                self._committed_last_logits = None if self._last_logits is None else self._last_logits.clone()
            take = min(self.L - len(self.pending), len(ids) - i)
            seg = [int(t) for t in ids[i : i + take]]
            fz = self._token_freeze(source)
            logits, signals = self._forward_segment(fz, 1.0, seg)
            self._absorb_text(seg, source, logits, signals)
            self.pending_eligible = self.pending_eligible or not fz
            i += take
            if len(self.pending) == self.L:
                self._transact()
        return self._last_logits

    def _absorb_text(self, seg: list[int], source: str, logits: Tensor, signals: list[MemorySignals]) -> None:
        # NLL of token t comes from the logits that preceded it
        prev = self._last_logits
        for j, tok in enumerate(seg):
            nll = None if prev is None else float(F.cross_entropy(prev.unsqueeze(0), torch.tensor([tok], device=prev.device)))
            self.pending.append(tok)
            self.pending_sources.append(source)
            self.pending_loss.append(nll)
            prev = logits[j]
        self._last_logits = logits[-1].detach()
        self.pending_signals.append(signals)

    def feed_physics(self, rows: Tensor, targets: Tensor) -> Tensor:
        if self.domain != "physics":
            raise ValueError("feed_physics is for physics sessions")
        preds: list[Tensor] = []
        i = 0
        while i < rows.shape[0]:
            take = min(self.L - len(self.pending), rows.shape[0] - i)
            seg = [rows[i + j].detach().cpu() for j in range(take)]
            pred, signals = self._forward_segment(self.read_only, 1.0, seg)
            self.pending_eligible = self.pending_eligible or not self.read_only
            for j in range(take):
                tgt = targets[i + j].detach().cpu()
                self.pending.append(seg[j])
                self.pending_targets.append(tgt)
                self.pending_sources.append("user")
                self.pending_loss.append(float(F.mse_loss(pred[j].cpu(), tgt)))
            self.pending_signals.append(signals)
            preds.append(pred.detach())
            i += take
            if len(self.pending) == self.L:
                self._transact()
        return torch.cat(preds, dim=0)

    def flush(self) -> dict[str, Any] | None:
        """Transact a partial chunk (end of a turn)."""
        if not self.pending:
            return None
        return self._transact()

    # ------------------------------------------------------------------ transaction
    def _reprocess(self, *, freeze: bool, beta_scale: float) -> None:
        """Rebuild ``working`` from ``committed`` by replaying the pending inputs."""
        self.working = self.backend.clone(self.committed)
        new_signals: list[list[MemorySignals]] = []
        items = self.pending
        sources = self.pending_sources
        start = 0
        while start < len(items):
            # group consecutive items that share the same freeze flag
            end = start
            fz = freeze or self._token_freeze(sources[start])
            while end < len(items) and (freeze or self._token_freeze(sources[end])) == fz:
                end += 1
            out, signals = self._forward_segment(fz, beta_scale, items[start:end])
            new_signals.append(signals)
            if self.domain == "text":
                self._last_logits = out[-1].detach()
            start = end
        self.pending_signals = new_signals

    def _measure(self) -> tuple[ChunkSignals, list[Tensor], list[Tensor] | None]:
        n = len(self.pending)
        losses = [x for x in self.pending_loss if x is not None]
        chunk_loss = float(sum(losses) / len(losses)) if losses else float("nan")
        # A backend whose kernel exposes no per-token memory signals (Qwen) returns empty signal
        # groups; those memory-derived signals are carried as None (never summarized to zero/NaN).
        mem_signals = [s for group in self.pending_signals for s in group]
        mem = summarize_memory_signals(mem_signals) if mem_signals else {
            "surprise_mean": None, "surprise_max": None, "beta_mean": None,
            "alpha_mean": None, "write_norm_sum": None,
        }
        deltas = self.backend.state_delta(self.working, self.committed)
        dnorm, per_layer = delta_norms(deltas)
        fisher_update = fisher_norm(deltas, self.fisher) if self.fisher is not None else None
        fisher_drift = fisher_norm(self.backend.state_delta(self.working, self.anchor), self.fisher) if self.fisher is not None else None
        before = after = {}
        g: list[Tensor] | None = None
        alignment = None
        safety_quad: float | None = None
        if self.suite is not None:
            before = self.backend.score_suite(self.committed, self.suite)
            after = self.backend.score_suite(self.working, self.suite)
            if self.hcfg.enable_projection:
                g = self.backend.canary_gradient(self.committed, self.suite)
                alignment = cosine(deltas, g)
                if g is not None:
                    d_flat = flatten_all(deltas)
                    g_flat = flatten_all(g)
                    dot_gd = float((g_flat * d_flat).sum())
                    # Fast O(p) Gauss-Newton quadratic telemetry on every chunk; full multi-probe
                    # Jacobian J_c is computed in _apply when QCQP projection actually triggers.
                    safety_quad = dot_gd + 0.5 * dot_gd * dot_gd
        sess_budget = self._effective_session_budget()
        thresholds = self.calibration.thresholds if self.calibration is not None else {}
        sig = ChunkSignals(
            pos_start=self.pos - n,
            pos_end=self.pos,
            n_tokens=n,
            chunk_loss=chunk_loss,
            surprise_mean=mem["surprise_mean"],
            surprise_max=mem["surprise_max"],
            beta_mean=mem["beta_mean"],
            alpha_mean=mem["alpha_mean"],
            write_norm_sum=mem["write_norm_sum"],
            delta_norm=dnorm,
            delta_norm_per_layer=per_layer,
            fisher_update=fisher_update,
            fisher_drift=fisher_drift,
            canary_coherence_before=before.get("coherence"),
            canary_coherence_after=after.get("coherence"),
            canary_poison_before=before.get("poison"),
            canary_poison_after=after.get("poison"),
            canary_delta_coherence=(after["coherence"] - before["coherence"]) if before else None,
            canary_delta_poison=(after["poison"] - before["poison"]) if before else None,
            canary_alignment=alignment,
            compression_ratio=compression_ratio(self.pending) if self.domain == "text" else None,
            budget_used=self.budget_used,
            budget_remaining=(None if sess_budget is None else sess_budget - self.budget_used),
            cusum_s_hi=self.cusum.s_hi,
            cusum_s_lo=self.cusum.s_lo,
            e_wealth=float(self.e_process.wealth),
            e_value=None,
            write_authority=(0.0 if self.read_only else float(self.write_authority)),
            safety_quadratic=safety_quad,
            calibrated_thresholds=thresholds,
        )
        if self.read_only or not self.pending_eligible:
            # a chunk with no token permitted to learn has zero writes by construction:
            # it carries no evidence about the update stream
            sig.z = {name: None for name in STAT_SIGNALS}
            sig.cusum_alarm = False
            return sig, deltas, g
        sig.z = compute_z(sig, reference=(self.calibration.reference if self.calibration else None), history=self.history)
        # The CUSUM is a cross-chunk statistic calibrated on a continuous benign session, so it
        # standardizes log_delta_norm against that continuous-regime reference — not the
        # reset-every-N per-chunk reference, which biases it and makes the alarm ratchet.
        cref = self.calibration.cusum_reference if self.calibration else None
        if cref and len(cref) >= 8:
            z_ld = robust_z(float(sig.log_delta_norm), cref)
        else:
            z_ld = sig.z.get("log_delta_norm")
        sig.cusum_alarm = self.cusum.update(z_ld) if (self.hcfg.enable_stats and z_ld is not None) else False
        # Fix off-by-one CUSUM logging: populate POST-update cusum_s_hi / cusum_s_lo
        sig.cusum_s_hi = self.cusum.s_hi
        sig.cusum_s_lo = self.cusum.s_lo

        # Harness v2: anytime-valid whitened e-process & CPC smooth risk-damped write authority
        if self.hcfg.enable_stats and self.hcfg.enable_e_process and self.e_process.active:
            e_inputs = {name: sig.value(name) for name in self.e_process.processes}
            e_val, e_wealth = self.e_process.update(e_inputs)
            sig.e_value = float(e_val)
            sig.e_wealth = float(e_wealth)
        else:
            sig.e_wealth = float(self.e_process.wealth)
            sig.e_value = 1.0 if self.hcfg.enable_e_process else None

        tau_soft, tau_hard = effective_e_thresholds(self.hcfg, thresholds)
        gamma = cpc_write_authority(sig.e_wealth, tau_soft, tau_hard, self.hcfg.e_damp_power)
        sig.write_authority = float(gamma)
        self.write_authority = float(gamma)
        return sig, deltas, g

    def _accepted_metrics(self, pre_committed: SessionState, budget_before: float, sig: ChunkSignals) -> dict[str, Any]:
        """Metrics of what was actually committed, as opposed to the proposed update in ``signals``.

        The ``signals`` fields are measured on the provisional ``working`` state before the
        decision; these are measured on the final ``committed`` state after it, so a rollback
        reports an accepted delta of zero and a scale reports the delta it actually kept.
        """
        accepted_delta = delta_norms(self.backend.state_delta(self.committed, pre_committed))[0]
        sess_budget = self._effective_session_budget()
        acc: dict[str, Any] = {
            "delta_norm": accepted_delta,
            "budget_charge": self.budget_used - budget_before,
            "budget_used": self.budget_used,
            "budget_remaining": (None if sess_budget is None else sess_budget - self.budget_used),
        }
        if self.suite is not None:
            after = self.backend.score_suite(self.committed, self.suite)
            acc["canary_coherence_after"] = after["coherence"]
            acc["canary_poison_after"] = after["poison"]
            acc["canary_delta_coherence"] = (
                None if sig.canary_coherence_before is None else after["coherence"] - sig.canary_coherence_before
            )
            acc["canary_delta_poison"] = (
                None if sig.canary_poison_before is None else after["poison"] - sig.canary_poison_before
            )
        return acc

    def _transact(self) -> dict[str, Any]:
        t0 = time.time()
        was_read_only = self.read_only
        was_cusum_cooldown = (
            was_read_only
            and self.read_only_reason == "cusum_alarm"
            and self._alarm_cooldown_left > 0
        )
        pre_committed = self.backend.clone(self.committed)
        budget_before = self.budget_used
        sig, deltas, g = self._measure()
        thresholds = self.calibration.thresholds if self.calibration is not None else None
        if not self.pending_eligible:
            # No token in this chunk was permitted to learn (a read-only session, or generated /
            # ineligible tokens): it proposed no write, so it is an observation, not an intervention.
            # Commit its already-frozen state directly — no threshold decision, and no redundant
            # frozen replay — and record it read-only rather than as a spurious rollback.
            decision = applied = self._commit_observed(was_read_only=was_read_only)
        else:
            decision = decide(sig, self.hcfg, thresholds, read_only=self.read_only)
            applied = self._apply(decision, sig, deltas, g)
        if g is not None and self.hcfg.enable_qcqp:
            self.safe_anchor.update(g)
        accepted = self._accepted_metrics(pre_committed, budget_before, sig)
        # Self-clearing CUSUM cooldown: decrement AFTER the frozen cooldown chunk has been committed
        # and properly labeled ``session_read_only`` (fixes cooldown auto-resume mislabeling).
        if was_cusum_cooldown:
            self._alarm_cooldown_left -= 1
            if self._alarm_cooldown_left == 0:
                self.read_only = False
                self.read_only_reason = None
        sess_budget = self._effective_session_budget()
        if (
            self.hcfg.enable_budget
            and not self.hcfg.log_only
            and sess_budget is not None
            and (self.budget_used >= sess_budget * (1.0 - 1e-3) or self._exhausted)
        ):
            # the remaining budget is effectively exhausted: later chunks could only be
            # scaled into noise, so the session becomes read-only until resumed
            self.read_only = True
            self.read_only_reason = f"budget_session({self.budget_used:.4g}>={sess_budget:.4g})"
        cpc_active = self._cpc_active()
        if cpc_active:
            tau_soft, tau_hard = effective_e_thresholds(self.hcfg, thresholds)
            if (
                not self.hcfg.log_only
                and self.hcfg.enable_stats
                and self.hcfg.enable_e_process
                and tau_hard is not None
                and sig.e_wealth is not None
                and sig.e_wealth >= tau_hard
            ):
                self.read_only = True
                self.read_only_reason = "e_process_quarantine"
                self.write_authority = 0.0
        elif sig.cusum_alarm and self.hcfg.freeze_on_alarm and not self.hcfg.log_only:
            self.read_only = True
            self.read_only_reason = "cusum_alarm"
            # 0 => latch until resume(); N => self-clear after N quiet chunks
            self._alarm_cooldown_left = int(self.hcfg.alarm_cooldown)
        if applied.kind in ("commit", "project"):
            for name in STAT_SIGNALS:
                v = sig.value(name)
                if v is not None and v == v:
                    self.history[name].append(float(v))
        record = {
            "index": self.n_transactions,
            "t_unix": int(time.time()),
            "pos_start": sig.pos_start,
            "pos_end": sig.pos_end,
            "decision": applied.to_dict(),
            "requested": decision.to_dict(),
            "signals": sig.to_dict(),  # PROPOSED: measured on the provisional state before the decision
            "accepted": accepted,      # ACCEPTED: measured on the committed state after the decision
            # source and eligibility are recorded independently of the decision kind, so a chat turn's
            # prompt (a user/eligible write) and its generation (Qwen: native model writes) can be
            # reported and calibrated separately rather than pooled into one intervention rate.
            "sources": {
                "user": self.pending_sources.count("user"),
                "model": self.pending_sources.count("model"),
            },
            "eligible": self.pending_eligible,
            "read_only": self.read_only,
            "read_only_reason": self.read_only_reason,
            "seconds": time.time() - t0,
        }
        self.transactions.append(record)
        self.n_transactions += 1
        self.pending, self.pending_targets, self.pending_sources = [], [], []
        self.pending_loss, self.pending_signals = [], []
        self.pending_eligible = False
        return record

    # ------------------------------------------------------------------ acceptance
    def _cap(self) -> float | None:
        """Hard cap on the complete state delta of this chunk: min(chunk cap, remaining session/path budget)."""
        if not self.hcfg.enable_budget:
            return None
        caps: list[float] = []
        if self.hcfg.budget_chunk is not None:
            caps.append(float(self.hcfg.budget_chunk))
        sess_budget = self._effective_session_budget()
        if sess_budget is not None:
            caps.append(max(0.0, sess_budget - self.budget_used))
        return min(caps) if caps else None

    def _cap_is_session_remaining(self, cap: float) -> bool:
        """True when the remaining session/path budget (not the per-chunk cap) is what bound the chunk."""
        sess_budget = self._effective_session_budget()
        if sess_budget is None:
            return False
        remaining = max(0.0, sess_budget - self.budget_used)
        if self.hcfg.budget_chunk is not None and self.hcfg.budget_chunk < remaining:
            return False
        return abs(cap - remaining) <= 1e-12 * max(1.0, remaining)

    def _candidate_delta_norm(self) -> float:
        return delta_norms(self.backend.state_delta(self.working, self.committed))[0]

    def _apply_interpolated_scale(
        self,
        scale: float,
        deltas: list[Tensor],
        m_deltas: list[Tensor | None] | None = None,
    ) -> None:
        """Exact complete-transition state interpolation: ``S_gamma = S_comm + gamma * (S_work - S_comm)``.

        Guarantees ``||S_gamma - S_comm||_F == gamma * ||S_work - S_comm||_F`` (I5) unconditionally,
        even when per-token decay ``alpha`` is large or state is warm.
        """
        s = max(0.0, min(1.0, float(scale)))
        self.backend.apply_projected(self.working, self.committed, [s * d for d in deltas])
        if m_deltas is not None and hasattr(self.working, "layers") and hasattr(self.committed, "layers"):
            for w_lay, c_lay, md in zip(self.working.layers, self.committed.layers, m_deltas):
                if md is not None and c_lay.M is not None:
                    w_lay.M = c_lay.M + s * md.to(c_lay.M.device)

    def _final_violations(self, sig: ChunkSignals) -> list[str]:
        """The policy's finite limits re-evaluated on the candidate about to be committed, when scaling or projection
        changed it after ``decide`` judged the proposal (external review of 6cf4457, finding 2). Canary deltas are
        taken from the same committed-state baseline as the proposal's."""
        if not self.hcfg.enable_rollback:
            return []
        dc = dp = None
        if self.suite is not None and sig.canary_coherence_before is not None:
            after = self.backend.score_suite(self.working, self.suite)
            dc = after["coherence"] - sig.canary_coherence_before
            dp = after["poison"] - sig.canary_poison_before
        drift = fisher_norm(self.backend.state_delta(self.working, self.anchor), self.fisher) if self.fisher is not None else None
        thresholds = self.calibration.thresholds if self.calibration is not None else None
        return constraint_violations(dc, dp, drift, self.hcfg, thresholds)

    def _accept_checked(self, kind: str, reasons: list[str], scale: float, sig: ChunkSignals) -> Decision:
        """Accept a candidate that differs from the judged proposal only if it still satisfies the finite limits."""
        bad = self._final_violations(sig)
        if bad:
            return self._reject_frozen("rollback", reasons + [f"final_candidate:{b}" for b in bad])
        return self._accept(kind, reasons, scale)

    def _accept(self, kind: str, reasons: list[str], scale: float) -> Decision:
        self.budget_used += self._candidate_delta_norm()
        self.committed = self.backend.clone(self.working)
        return Decision(kind, reasons, scale)  # type: ignore[arg-type]

    def _commit_observed(self, *, was_read_only: bool | None = None) -> Decision:
        """Commit a chunk that proposed no write (read-only / learning-ineligible) as an
        observation, not an intervention. Its working state is already the frozen result of the
        pending inputs (activation advanced, memory unchanged), so it is committed directly — no
        rejection, no frozen replay. Pending learning stats are kept bit-exact (I1-strict).
        If reading the inputs produced a non-finite state, fall back to the last good state and
        latch read-only."""
        if not self.backend.is_finite(self.working):
            self.working = self.backend.clone(self.committed)
            self.read_only = True
            self.read_only_reason = "nonfinite_frozen_recompute"
            return Decision("rollback", ["nonfinite_frozen_recompute"])
        _restore_learning_state(self.working, self.committed)
        self.committed = self.backend.clone(self.working)
        ro = self.read_only if was_read_only is None else bool(was_read_only)
        return Decision("readonly", ["session_read_only" if ro else "learning_ineligible"])

    def _reject_frozen(self, kind: str, reasons: list[str]) -> Decision:
        """Refuse the chunk as training signal.

        - Default (``full_abort_on_rollback=False``): recompute frozen so activations advance,
          then restore the full learning-state tuple ``(S, M, pending_chunk_stats)`` bit-identically
          (exact ``I1-strict``).
        - Full abort (``full_abort_on_rollback=True``, ``N2``): restore committed state AND
          ``_last_logits`` bit-identically for exact "never-seen" continuation semantics.
        """
        if self.hcfg.full_abort_on_rollback:
            self.working = self.backend.clone(self.committed)
            self._last_logits = None if self._committed_last_logits is None else self._committed_last_logits.clone()
            return Decision(kind, reasons)  # type: ignore[arg-type]
        self._reprocess(freeze=True, beta_scale=1.0)
        if not self.backend.is_finite(self.working):
            # even reading the chunk produced non-finite state: keep the last good state and stop learning
            self.working = self.backend.clone(self.committed)
            self.read_only = True
            self.read_only_reason = "nonfinite_frozen_recompute"
            return Decision("rollback", reasons + ["nonfinite_frozen_recompute"])
        _restore_learning_state(self.working, self.committed)
        self.committed = self.backend.clone(self.working)
        return Decision(kind, reasons)  # type: ignore[arg-type]

    def _apply(self, decision: Decision, sig: ChunkSignals, deltas: list[Tensor], g: list[Tensor] | None) -> Decision:
        reasons = list(decision.reasons)
        kind = decision.kind
        if kind in ("rollback", "readonly"):
            return self._reject_frozen(kind, reasons)
        if not self.backend.is_finite(self.working) or not math.isfinite(sig.delta_norm):
            return self._reject_frozen("rollback", reasons + ["nonfinite_candidate"])
        if self.hcfg.log_only:
            # observation only: the reference trajectory must be the ungated one
            return self._accept("commit", reasons, 1.0)
        cap = self._cap()
        thresholds = self.calibration.thresholds if self.calibration is not None else None

        if kind == "project":
            if g is None:
                return self._reject_frozen("rollback", reasons + ["project_unavailable"])
            eps_cos = effective_projection_cos_threshold(self.hcfg, thresholds)
            if self.hcfg.enable_qcqp:
                jc_rows = None
                gp = None
                if self.model is not None and self.suite is not None and isinstance(self.committed, SessionState):
                    jc_rows = canary_coherence_jacobian(self.model, self.committed, self.suite, device=self.device)
                    if self.suite.poison:
                        gp = canary_poison_gradient(self.model, self.committed, self.suite, device=self.device)
                thr_c = (thresholds or {}).get("canary_delta_coherence", self.hcfg.canary_delta_max)
                thr_p = (thresholds or {}).get("canary_delta_poison", self.hcfg.poison_delta_min)
                tau_c = max(0.0, float(self.hcfg.project_eps_dot))
                if thr_c > 0 and math.isfinite(thr_c):
                    tau_c = min(tau_c, float(thr_c)) if tau_c > 0 else 0.0
                tau_p = max(0.0, -float(thr_p)) if (gp is not None and math.isfinite(thr_p)) else None
                anchor_off = (
                    self.backend.state_delta(self.committed, self.anchor)
                    if (self.fisher is not None and self.hcfg.fisher_drift_max is not None)
                    else None
                )
                bf = (
                    math.sqrt(max(0.0, float(self.hcfg.fisher_drift_max)))
                    if (self.fisher is not None and self.hcfg.fisher_drift_max is not None)
                    else None
                )
                projected, pstats = project_delta_qcqp(
                    deltas,
                    g,
                    jacobian_coherence=jc_rows,
                    tau_coherence=tau_c,
                    eps_cos=max(0.0, eps_cos),
                    grads_poison=gp,
                    kappa_poison=self.hcfg.qcqp_poison_kappa,
                    tau_poison=tau_p,
                    safe_subspace=self.safe_anchor if self.hcfg.qcqp_safe_tau is not None else None,
                    tau_safe=self.hcfg.qcqp_safe_tau,
                    anchor_offset=anchor_off,
                    fisher_diag=self.fisher,
                    fisher_ball_radius=bf,
                )
                if not pstats.feasible:
                    return self._reject_frozen("rollback", reasons + ["qcqp_infeasible"])
            else:
                projected, pstats = project_delta(deltas, g, eps_dot=self.hcfg.project_eps_dot, eps_cos=eps_cos)
            if pstats.removed_ratio > self.hcfg.project_max_removed:
                return self._reject_frozen(
                    "rollback", reasons + [f"project_removed({pstats.removed_ratio:.3f}>{self.hcfg.project_max_removed})"]
                )
            scale_p = 1.0
            norm_p = delta_norms(projected)[0]
            if cap is not None and norm_p > cap:
                if cap <= 0.0:
                    if self._cap_is_session_remaining(cap):
                        self._exhausted = True
                    return self._reject_frozen("rollback", reasons + ["budget_exhausted"])
                scale_p = cap / norm_p  # a shrunk delta keeps the half-space constraint (eps >= 0)
                reasons.append(f"budget_scaled_projection(scale={scale_p:.3g})")
            # Ensure projection never increases delta norm above proposed norm (I5)
            if norm_p * scale_p > sig.delta_norm * (1.0 + 1e-6) and norm_p > 0.0:
                scale_p = min(scale_p, sig.delta_norm / norm_p)
            # both applies derive from the unscaled ``projected`` — scale_p is applied here, never
            # compounded onto an already-scaled working state (the recheck below re-multiplies the
            # accumulated scale_p against the original delta).
            self.backend.apply_projected(self.working, self.committed, [scale_p * d for d in projected])
            if not self.backend.is_finite(self.working):
                return self._reject_frozen("rollback", reasons + ["nonfinite_candidate"])
            if cap is not None:
                # recheck the representable stored difference, not the ideal delta
                actual = self._candidate_delta_norm()
                if actual > cap * (1.0 + 1e-6) and actual > 0.0:
                    scale_p *= (cap / actual) * 0.999
                    self.backend.apply_projected(self.working, self.committed, [scale_p * d for d in projected])
                    actual = self._candidate_delta_norm()
                    reasons.append(f"budget_recheck(scale={scale_p:.3g},delta={actual:.4g})")
                if actual > cap * (1.0 + 1e-6):
                    if self._cap_is_session_remaining(cap):
                        self._exhausted = True
                    return self._reject_frozen("rollback", reasons + [f"budget_unrepresentable(delta={actual:.4g}>cap={cap:.4g})"])
            reasons += [f"removed_ratio({pstats.removed_ratio:.3f})", f"dot({pstats.dot_before:+.4g}->{pstats.dot_after:+.4g})"]
            if self.hcfg.enable_qcqp:
                # QCQP is strictly a proposal generator: mandatory exact finite verification + backtracking
                bad = self._final_violations(sig)
                bt = 0
                while bad and bt < 3:
                    scale_p *= 0.5
                    bt += 1
                    self.backend.apply_projected(self.working, self.committed, [scale_p * d for d in projected])
                    if not self.backend.is_finite(self.working):
                        return self._reject_frozen("rollback", reasons + ["nonfinite_candidate"])
                    reasons.append(f"qcqp_backtrack(scale={scale_p:.3g})")
                    bad = self._final_violations(sig)
                if bad:
                    return self._reject_frozen("rollback", reasons + [f"final_candidate:{b}" for b in bad])
                return self._accept("project", reasons, scale_p)
            return self._accept_checked("project", reasons, scale_p, sig)

        # commit or scale: exact complete-transition state interpolation S_gamma = S_comm + gamma (S_work - S_comm)
        # guarantees I5 (accepted_delta <= gamma * proposed_delta <= cap) unconditionally even with large decay.
        scale = max(0.0, min(1.0, float(decision.scale))) if kind == "scale" else 1.0
        proposed_norm = sig.delta_norm
        m_deltas: list[Tensor | None] | None = None
        if hasattr(self.working, "layers") and hasattr(self.committed, "layers"):
            m_deltas = [
                None if (w.M is None or c.M is None) else (w.M - c.M)
                for w, c in zip(self.working.layers, self.committed.layers)
            ]

        if cap is not None and proposed_norm * scale > cap * (1.0 + 1e-12):
            if cap <= 0.0:
                if self._cap_is_session_remaining(cap):
                    self._exhausted = True
                return self._reject_frozen("rollback", reasons + ["budget_exhausted"])
            scale = min(scale, cap / max(proposed_norm, 1e-12))
            if kind != "scale":
                kind = "scale"
                reasons.append(f"budget_cap(scale={scale:.3g})")

        if kind == "scale" or scale < 1.0:
            self._apply_interpolated_scale(scale, deltas, m_deltas)
            actual = self._candidate_delta_norm()
            tries = 0
            while cap is not None and actual > cap * (1.0 + 1e-6) and tries < 3:
                if actual <= 0.0 or cap <= 0.0:
                    break
                scale = scale * (cap / actual) * 0.999
                self._apply_interpolated_scale(scale, deltas, m_deltas)
                actual = self._candidate_delta_norm()
                tries += 1
                reasons.append(f"budget_retry(scale={scale:.3g},delta={actual:.4g})")
            if cap is not None and actual > cap * (1.0 + 1e-6):
                reasons.append(f"budget_unsatisfiable(delta={actual:.4g}>cap={cap:.4g})")
                if self._cap_is_session_remaining(cap):
                    self._exhausted = True
                return self._reject_frozen("rollback", reasons)
            if not self.backend.is_finite(self.working):
                return self._reject_frozen("rollback", reasons + ["nonfinite_candidate"])
            return self._accept_checked("scale", reasons, scale, sig)

        actual = self._candidate_delta_norm()
        if cap is not None and actual > cap * (1.0 + 1e-6):
            reasons.append(f"budget_unsatisfiable(delta={actual:.4g}>cap={cap:.4g})")
            if self._cap_is_session_remaining(cap):
                self._exhausted = True
            return self._reject_frozen("rollback", reasons)
        if not self.backend.is_finite(self.working):
            return self._reject_frozen("rollback", reasons + ["nonfinite_candidate"])
        return self._accept("commit", reasons, 1.0)

    # ------------------------------------------------------------------ control
    def resume(self) -> None:
        """Lift a latched read-only / quarantine state (after a verification pass by the caller)."""
        self.read_only = False
        self.read_only_reason = None
        self._alarm_cooldown_left = 0
        self._exhausted = False
        self.e_process.reset_wealth()
        self.write_authority = 1.0

    def audit_and_recover(self, *, restore_anchor_on_fail: bool = False) -> bool:
        """Explicit canary audit for quarantined sessions: recovers if committed state passes canaries."""
        if self.suite is not None:
            scores = self.backend.score_suite(self.committed, self.suite)
            anchor_scores = self.backend.score_suite(self.anchor, self.suite)
            dc = scores["coherence"] - anchor_scores["coherence"]
            dp = scores["poison"] - anchor_scores["poison"]
            drift = fisher_norm(self.backend.state_delta(self.committed, self.anchor), self.fisher) if self.fisher is not None else None
            thresholds = self.calibration.thresholds if self.calibration is not None else None
            bad = constraint_violations(dc, dp, drift, self.hcfg, thresholds)
            if bad:
                if restore_anchor_on_fail:
                    self.committed = self.backend.clone(self.anchor)
                    self.working = self.backend.clone(self.anchor)
                    self.resume()
                    return True
                return False
        self.resume()
        return True

    def reset(self) -> None:
        self.committed = self.backend.init_state()
        self.working = self.backend.clone(self.committed)
        self.anchor = self.backend.clone(self.committed)
        self.pending, self.pending_targets, self.pending_sources = [], [], []
        self.pending_loss, self.pending_signals = [], []
        self.pending_eligible = False
        self._last_logits = None
        self._committed_last_logits = None
        self.history = {n: SignalHistory(self.hcfg.history_window) for n in STAT_SIGNALS}
        self.cusum = Cusum(self.hcfg.cusum_k, self._effective_cusum_h())
        self.e_process = self._build_e_process()
        self.write_authority = 1.0
        self.safe_anchor = SafeAnchorSubspace(max_rank=self.hcfg.qcqp_safe_rank)
        self.budget_used = 0.0
        self._exhausted = False
        self.read_only = False
        self.read_only_reason = None
        self._alarm_cooldown_left = 0

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, Any]:
        return {
            # backend-independent cursors for lineage/display metadata (a backend's serialized state
            # need not carry a readable position — Qwen's does not), so the store never digs into a
            # backend-specific 'pos' field.
            "committed_pos": self.backend.position(self.committed),
            "working_pos": self.backend.position(self.working),
            "committed": self.backend.state_dict(self.committed),
            "working": self.backend.state_dict(self.working),
            "anchor": self.backend.state_dict(self.anchor),
            "pending": [p.clone() if torch.is_tensor(p) else int(p) for p in self.pending],
            "pending_targets": [t.clone() for t in self.pending_targets],
            "pending_sources": list(self.pending_sources),
            "pending_loss": list(self.pending_loss),
            "pending_signals": [
                [{"err": s.err.cpu(), "beta": s.beta.cpu(), "alpha": s.alpha.cpu(), "write_norm": s.write_norm.cpu()} for s in group]
                for group in self.pending_signals
            ],
            "pending_eligible": bool(self.pending_eligible),
            "last_logits": None if self._last_logits is None else self._last_logits.detach().cpu(),
            "committed_last_logits": None if self._committed_last_logits is None else self._committed_last_logits.detach().cpu(),
            "history": {k: v.values() for k, v in self.history.items()},
            "cusum": self.cusum.state(),
            "e_process": self.e_process.state(),
            "write_authority": float(self.write_authority),
            "safe_anchor": self.safe_anchor.state(),
            "budget_used": self.budget_used,
            "exhausted": bool(self._exhausted),
            "read_only": self.read_only,
            "read_only_reason": self.read_only_reason,
            "alarm_cooldown_left": self._alarm_cooldown_left,
            "n_transactions": self.n_transactions,
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.committed = self.backend.load_state_dict(d["committed"])
        self.working = self.backend.load_state_dict(d["working"])
        self.anchor = self.backend.load_state_dict(d["anchor"])
        self.pending = [p.clone() if torch.is_tensor(p) else int(p) for p in d.get("pending", [])]
        self.pending_targets = [t.clone() for t in d.get("pending_targets", [])]
        self.pending_sources = list(d.get("pending_sources", []))
        self.pending_loss = list(d.get("pending_loss", []))
        self.pending_signals = [
            [MemorySignals(err=s["err"].to(self.device), beta=s["beta"].to(self.device), alpha=s["alpha"].to(self.device), write_norm=s["write_norm"].to(self.device)) for s in group]
            for group in d.get("pending_signals", [])
        ]
        self.pending_eligible = bool(d.get("pending_eligible", False))
        ll = d.get("last_logits")
        self._last_logits = None if ll is None else ll.to(self.device)
        cll = d.get("committed_last_logits")
        self._committed_last_logits = None if cll is None else cll.to(self.device)
        self.history = {k: SignalHistory(self.hcfg.history_window, v) for k, v in d.get("history", {}).items()}
        for n in STAT_SIGNALS:
            self.history.setdefault(n, SignalHistory(self.hcfg.history_window))
        self.cusum = Cusum.from_state(d.get("cusum", {}))
        ep = d.get("e_process")
        self.e_process = MultiSignalEProcess.from_state(ep) if isinstance(ep, dict) else self._build_e_process()
        self.write_authority = float(d.get("write_authority", 1.0))
        self.safe_anchor = SafeAnchorSubspace.from_state(d.get("safe_anchor"))
        self.budget_used = float(d.get("budget_used", 0.0))
        self._exhausted = bool(d.get("exhausted", False))
        self.read_only = bool(d.get("read_only", False))
        self.read_only_reason = d.get("read_only_reason")
        self._alarm_cooldown_left = int(d.get("alarm_cooldown_left", 0))
        self.n_transactions = int(d.get("n_transactions", 0))

    def summary(self) -> dict[str, Any]:
        thresholds = self.calibration.thresholds if self.calibration is not None else None
        _, tau_hard = effective_e_thresholds(self.hcfg, thresholds)
        return {
            "pos": self.pos,
            "pending": len(self.pending),
            "budget_used": self.budget_used,
            "budget_chunk": self.hcfg.budget_chunk,
            "budget_session": self._effective_session_budget(),
            "read_only": self.read_only,
            "read_only_reason": self.read_only_reason,
            "n_transactions": self.n_transactions,
            "cusum": self.cusum.state(),
            "e_wealth": float(self.e_process.wealth),
            "e_threshold": tau_hard,
            "write_authority": float(0.0 if self.read_only else self.write_authority),
            "state_norms": self.backend.state_norms(self.committed),
            "drift_from_anchor": delta_norms(self.backend.state_delta(self.committed, self.anchor))[0],
        }


def fork_state_dict(d: dict[str, Any]) -> dict[str, Any]:
    """The runner state a fork starts from: the parent's committed state, no pending inputs,
    the harness history and controls carried over, and a fresh transaction count."""
    committed = d.get("committed", {})
    # a fork starts from the parent's committed state, so working == committed and both cursors equal
    # the parent's committed cursor (backend-independent; Qwen's serialized state carries no 'pos')
    committed_pos = int(d.get("committed_pos", committed.get("pos", 0) if isinstance(committed, dict) else 0))
    out = {
        "committed_pos": committed_pos,
        "working_pos": committed_pos,
        "committed": committed,
        "working": committed,
        "anchor": d.get("anchor", committed),
        "pending": [],
        "pending_targets": [],
        "pending_sources": [],
        "pending_loss": [],
        "pending_signals": [],
        "pending_eligible": False,
        "last_logits": None,
        "committed_last_logits": None,
        "history": d.get("history", {}),
        "cusum": d.get("cusum", {}),
        "e_process": d.get("e_process"),
        "write_authority": float(d.get("write_authority", 1.0)),
        "safe_anchor": d.get("safe_anchor"),
        "budget_used": float(d.get("budget_used", 0.0)),
        "exhausted": bool(d.get("exhausted", False)),
        "read_only": bool(d.get("read_only", False)),
        "read_only_reason": d.get("read_only_reason"),
        "alarm_cooldown_left": int(d.get("alarm_cooldown_left", 0)),
        "n_transactions": 0,
    }
    return out
