"""Harness configuration: what is measured, what fires, and how hard."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class HarnessConfig:
    enable_rollback: bool = True
    enable_projection: bool = True
    enable_budget: bool = True
    enable_stats: bool = True
    log_only: bool = False

    # canary triggers (uncalibrated fallbacks; calibrated thresholds override)
    canary_delta_max: float = 0.5
    poison_delta_min: float = -0.5

    # robust z fallbacks when no calibrated threshold exists for a signal
    z_rollback: float = 6.0
    z_scale: float = 3.0
    scale_factor: float = 0.25

    # budgets on the complete state delta (Frobenius norm over all layers)
    budget_chunk: float | None = None
    budget_session: float | None = None
    budget_path: float | None = None  # deterministic full-state path budget B_path
    fisher_drift_max: float | None = None

    # projection against the coherence-canary gradient (calibrated canary_alignment overrides when present)
    project_eps_dot: float = 0.0
    project_eps_cos: float = 0.02
    project_max_removed: float = 0.5

    # sequential change detection on log update norm (legacy v1 CUSUM)
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    # response to a CUSUM alarm. freeze_on_alarm=False: the chunk still rolls back but the
    # session is not frozen. True: freeze read-only. alarm_cooldown then chooses how long:
    # 0 latches until the caller resume()s (a verification pass); N>0 auto-resumes after N
    # subsequent chunks pass without an alarm (a self-clearing cooldown for a sandbox).
    freeze_on_alarm: bool = True
    alarm_cooldown: int = 0

    # Harness v2: anytime-valid whitened e-process & CPC smooth risk-damped write authority
    enable_e_process: bool = True
    e_stride: int = 4
    e_soft_threshold: float | None = None
    e_hard_threshold: float | None = None
    e_damp_power: float = 1.0
    use_cpc_control: bool = False

    # Harness v2: optional N2 full-abort (restores activation/conv buffers & last_logits on rollback)
    full_abort_on_rollback: bool = False

    # Harness v2: curvature-aware multi-constraint QCQP & SafeAnchor subspace tracking
    enable_qcqp: bool = False
    qcqp_poison_kappa: float = 0.0
    qcqp_safe_rank: int = 4
    qcqp_safe_tau: float | None = None

    history_window: int = 64
    target_fpr: float = 0.01
    learn_from_generation: bool = False

    @classmethod
    def v2(cls, **overrides: Any) -> "HarnessConfig":
        """Convenience preset enabling Harness v2 controls (CPC smooth damping, QCQP, no CUSUM bricking)."""
        defaults: dict[str, Any] = {
            "enable_e_process": True,
            "use_cpc_control": True,
            "freeze_on_alarm": False,
            "enable_qcqp": True,
        }
        defaults.update(overrides)
        return cls(**defaults)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HarnessConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown HarnessConfig fields: {sorted(unknown)}")
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "HarnessConfig":
        return cls.from_dict(json.loads(s))
