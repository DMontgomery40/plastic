"""Calibration: per-signal benign reference windows and thresholds, Fisher diagonal, canary baselines.

Produced once per model by running a benign stream through the transaction
runner in ``log_only`` mode. Thresholds are empirical upper quantiles at the
target false-positive rate, split across the decision signals by a union bound
so the total benign gating rate stays near ``target_fpr``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import torch
from torch import Tensor

from plastic.harness.config import HarnessConfig
from plastic.harness.signals import STAT_SIGNALS
from plastic.harness.stats import MultiSignalEProcess, quantile_threshold

ROLLBACK_DECISION_SIGNALS: tuple[str, ...] = STAT_SIGNALS + ("canary_delta_coherence",)


@dataclass
class Calibration:
    model_signature: str = ""
    n_chunks: int = 0
    reference: dict[str, list[float]] = field(default_factory=dict)
    # log_delta_norm from a continuous benign session; the CUSUM signal is standardized against
    # this (not ``reference``, which is reset-every-N and biases a cross-chunk statistic).
    cusum_reference: list[float] = field(default_factory=list)
    # Harness v2: continuous benign reference streams for the whitened strided e-process
    e_process_references: dict[str, list[float]] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    achievable_fpr: dict[str, float] = field(default_factory=dict)
    canary_baseline: dict[str, float] = field(default_factory=dict)
    route_c: dict[str, Any] | None = None
    target_fpr: float = 0.01
    created_at_unix: int = 0
    fisher: list[Tensor] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_signature": self.model_signature,
            "n_chunks": self.n_chunks,
            "reference": {k: [float(x) for x in v] for k, v in self.reference.items()},
            "cusum_reference": [float(x) for x in self.cusum_reference],
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "achievable_fpr": {k: float(v) for k, v in self.achievable_fpr.items()},
            "canary_baseline": {k: float(v) for k, v in self.canary_baseline.items()},
            "target_fpr": self.target_fpr,
            "created_at_unix": self.created_at_unix,
        }
        if self.e_process_references:
            out["e_process_references"] = {k: [float(x) for x in v] for k, v in self.e_process_references.items()}
        if self.route_c is not None:
            out["route_c"] = self.route_c
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Calibration":
        return cls(
            model_signature=str(d.get("model_signature", "")),
            n_chunks=int(d.get("n_chunks", 0)),
            reference={k: list(v) for k, v in d.get("reference", {}).items()},
            cusum_reference=[float(x) for x in d.get("cusum_reference", [])],
            e_process_references={k: [float(x) for x in v] for k, v in d.get("e_process_references", {}).items()},
            thresholds={k: float(v) for k, v in d.get("thresholds", {}).items()},
            achievable_fpr={k: float(v) for k, v in d.get("achievable_fpr", {}).items()},
            canary_baseline={k: float(v) for k, v in d.get("canary_baseline", {}).items()},
            route_c=d.get("route_c"),
            target_fpr=float(d.get("target_fpr", 0.01)),
            created_at_unix=int(d.get("created_at_unix", 0)),
        )

    def save(self, model_dir: str) -> None:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
        if self.fisher is not None:
            torch.save([t.detach().cpu() for t in self.fisher], os.path.join(model_dir, "fisher.pt"))

    @classmethod
    def load(cls, model_dir: str) -> "Calibration":
        with open(os.path.join(model_dir, "calibration.json"), "r", encoding="utf-8") as f:
            cal = cls.from_dict(json.load(f))
        fp = os.path.join(model_dir, "fisher.pt")
        if os.path.exists(fp):
            cal.fisher = torch.load(fp, map_location="cpu")
        return cal

    @staticmethod
    def exists(model_dir: str) -> bool:
        return os.path.exists(os.path.join(model_dir, "calibration.json"))


def conformal_threshold(values: list[float], fpr: float, *, side: str = "upper") -> tuple[float, float]:
    """Split-conformal order-statistic threshold and the false-positive rate it can actually deliver.

    With ``n`` exchangeable benign values, the ``ceil((n+1)(1-fpr))``-th smallest value is exceeded by
    a fresh benign value with probability at most ``fpr``; when ``fpr (n+1) < 1`` that is the sample
    maximum and the achievable rate is ``1/(n+1)``, which is reported so nobody claims a rate the
    sample size cannot support.
    """
    vals = sorted(float(v) for v in values if v == v)
    n = len(vals)
    if n < 8:
        raise ValueError(f"need at least 8 values, got {n}")
    if side == "lower":
        lo, achievable = conformal_threshold([-v for v in vals], fpr, side="upper")
        return -lo, achievable
    k = math.ceil((n + 1) * (1.0 - float(fpr)))
    if k > n:
        return vals[-1], 1.0 / (n + 1)
    return vals[k - 1], max(float(fpr), 1.0 / (n + 1))


def thresholds_from_records(records: list[dict[str, Any]], *, target_fpr: float) -> tuple[dict[str, float], dict[str, float]]:
    """Per-signal thresholds with the false-positive budget split by union bound; returns
    (thresholds, achievable_fpr). Coherence, statistical signals, and (when present) canary
    alignment get upper thresholds; the poison canary gets a lower one."""
    upper_candidates = list(ROLLBACK_DECISION_SIGNALS) + ["canary_alignment"]
    upper = [name for name in upper_candidates if sum(1 for r in records if r.get(name) is not None) >= 8]
    lower = ["canary_delta_poison"] if sum(1 for r in records if r.get("canary_delta_poison") is not None) >= 8 else []
    present = upper + lower
    if not present:
        return {}, {}
    per_signal_fpr = max(1e-5, float(target_fpr) / len(present))
    thresholds: dict[str, float] = {}
    achievable: dict[str, float] = {}
    for name in upper:
        vals = [float(r[name]) for r in records if r.get(name) is not None]
        thresholds[name], achievable[name] = conformal_threshold(vals, per_signal_fpr)
    for name in lower:
        vals = [float(r[name]) for r in records if r.get(name) is not None]
        thresholds[name], achievable[name] = conformal_threshold(vals, per_signal_fpr, side="lower")
    return thresholds, achievable


def calibrated_cusum_h(zs: list[float], *, k: float, h_min: float, target_fpr: float) -> tuple[float, float] | None:
    """Calibrate the CUSUM alarm threshold as a benign run-length, not a walk endpoint.

    The two-sided CUSUM resets to zero every time it alarms, so ``h`` controls the *rate*
    at which the in-control stream alarms — not the peak it reaches. Given a benign z-sequence
    ``zs`` (centered on its own regime, see the caller), we replay it through the real
    ``Cusum(k, h)`` for a grid of candidate ``h``, count alarms, and return the smallest ``h``
    whose benign per-chunk alarm rate is at or below ``target_fpr``, together with that achieved
    rate. Note this is a fitted empirical run-length minimization on a reference sequence, *not* a
    conformal order statistic: unlike the per-chunk thresholds it carries no exchangeability
    guarantee, and the achieved rate is an in-sample fit to ``zs``.

    Two mistakes this avoids. (1) The old heuristic took ``1.25 * peak`` of a never-resetting
    walk, which is not a quantile of anything and let a benign continuous stream alarm within
    tens of chunks. (2) ``zs`` must come from a *continuous* benign session and be standardized
    against a reference from that same continuous regime: a CUSUM fed a signal whose benign mean
    is nonzero ratchets and has no valid ``h``, whatever this function returns.
    """
    from plastic.harness.stats import Cusum

    if not zs:
        return None
    n = len(zs)

    def alarm_rate(h: float) -> float:
        c = Cusum(k, h)
        return sum(1 for z in zs if c.update(z)) / n

    # Upper bound for the search: the peak of a never-resetting walk can never be exceeded
    # by the resetting statistic, so no candidate above it can help.
    s_hi = s_lo = peak = 0.0
    for z in zs:
        s_hi = max(0.0, s_hi + z - k)
        s_lo = max(0.0, s_lo - z - k)
        peak = max(peak, s_hi, s_lo)
    hi = max(float(h_min), peak + 1.0)
    # Smallest h on a fine grid whose benign alarm rate is within target.
    steps = 200
    best_h, best_rate = hi, alarm_rate(hi)
    for i in range(steps + 1):
        h = float(h_min) + (hi - float(h_min)) * i / steps
        rate = alarm_rate(h)
        if rate <= target_fpr:
            best_h, best_rate = h, rate
            break
    # best_rate is the empirical alarm frequency at best_h (alarms / n) on the calibration
    # z-sequence — reported verbatim, including 0.0 when no alarm fired. Zero observed alarms is
    # an observation, not a claim of zero population risk; do not floor it to a resolution
    # convention (that would report a rate the replay never produced).
    return best_h, best_rate


def _continuous_cusum_vals(runner, stream_iter, *, n: int, k_signal: str = "log_delta_norm") -> list[float]:
    """Collect ``n`` chunks of a benign signal from a single continuous (never-reset) session.

    The CUSUM signal must be standardized against a reference from this same continuous regime:
    the per-chunk reset-every-N reference biases it (mature sessions write less than the
    fresh-heavy reference), so the CUSUM would ratchet on benign text. These raw values become
    the calibration's ``cusum_reference`` and the live runner standardizes against them."""
    runner.flush()
    while runner.transactions:
        runner.transactions.pop(0)
    runner.reset()
    vals: list[float] = []
    while len(vals) < n:
        try:
            item = next(stream_iter)
        except StopIteration:
            break  # a finite stream (tests): calibrate on what the continuous pass could gather
        if isinstance(item, tuple):
            runner.feed_physics(item[0], item[1])
        else:
            runner.feed_tokens(list(item), source="user")
        while runner.transactions:
            rec = runner.transactions.pop(0)
            v = rec["signals"].get(k_signal)
            if v is not None:
                vals.append(float(v))
    return vals[:n]


def calibrate_from_runner(
    runner,
    stream: Iterable[Any],
    *,
    n_chunks: int,
    model_signature: str,
    target_fpr: float = 0.01,
    fisher: list[Tensor] | None = None,
    reference_cap: int = 512,
    reset_every: int | None = 32,
) -> Calibration:
    """Run ``stream`` items through ``runner`` (which must be in log-only mode) and build a calibration.

    ``stream`` yields token-id lists (text) or ``(inputs (T, 7), targets (T, 4))`` tuples (physics).
    The runner is reset every ``reset_every`` chunks so the reference distribution covers
    fresh sessions as well as mature ones (a session that has just started has a
    different surprise and write profile from one that has absorbed context).
    """
    if not runner.hcfg.log_only:
        raise ValueError("calibration requires a runner in log_only mode")
    records: list[dict[str, Any]] = []
    since_reset = 0
    stream_iter = iter(stream)
    for item in stream_iter:
        if isinstance(item, tuple):
            runner.feed_physics(item[0], item[1])
        else:
            runner.feed_tokens(list(item), source="user")
        while runner.transactions:
            rec = runner.transactions.pop(0)
            records.append(rec["signals"])
            since_reset += 1
        if reset_every is not None and since_reset >= reset_every:
            runner.flush()
            while runner.transactions:
                records.append(runner.transactions.pop(0)["signals"])
            runner.reset()
            since_reset = 0
        if len(records) >= n_chunks:
            break
    runner.flush()
    while runner.transactions:
        records.append(runner.transactions.pop(0)["signals"])
    if not records:
        raise ValueError("no chunks observed during calibration")
    reference = {
        name: [float(r[name]) for r in records if r.get(name) is not None][-reference_cap:]
        for name in ROLLBACK_DECISION_SIGNALS
    }
    reference = {k: v for k, v in reference.items() if v}
    baseline: dict[str, float] = {}
    for key in ("canary_coherence_before", "canary_poison_before"):
        vals = [float(r[key]) for r in records if r.get(key) is not None]
        if vals:
            baseline[key.replace("_before", "")] = sum(vals) / len(vals)
    thresholds, achievable = thresholds_from_records(records, target_fpr=target_fpr)
    # The CUSUM is a cross-chunk statistic, so it is calibrated on a separate CONTINUOUS benign
    # session with its own reference — not the reset-every-N reference above, which biases the
    # signal and makes the alarm ratchet on benign text. See _continuous_cusum_z.
    cusum_reference: list[float] = []
    if "log_delta_norm" in reference:
        from plastic.harness.stats import robust_z

        n_cont = min(len(records), 256)
        vals = _continuous_cusum_vals(runner, stream_iter, n=n_cont)
        ch = None
        if len(vals) >= 16:  # enough of a continuous session to calibrate a cross-chunk statistic
            zc = [z for z in (robust_z(v, vals) for v in vals) if z is not None]
            ch = calibrated_cusum_h(zc, k=runner.hcfg.cusum_k, h_min=runner.hcfg.cusum_h, target_fpr=target_fpr)
        if ch is not None:
            thresholds["cusum_h"], achievable["cusum_h"] = ch
            # the live runner standardizes the CUSUM signal against this same continuous regime
            cusum_reference = vals
        else:
            # no continuous session available (a short/finite stream): keep the config default
            # threshold and no continuous reference, so the runner falls back to its default CUSUM.
            thresholds["cusum_h"] = float(runner.hcfg.cusum_h)
    return Calibration(
        model_signature=model_signature,
        n_chunks=len(records),
        reference=reference,
        cusum_reference=cusum_reference,
        thresholds=thresholds,
        achievable_fpr=achievable,
        canary_baseline=baseline,
        target_fpr=float(target_fpr),
        created_at_unix=int(time.time()),
        fisher=fisher,
    )


def _feed_session_items(runner, session_item: Any) -> list[dict[str, Any]]:
    """Run one benign session through ``runner`` (resetting first) and return its chunk signal dicts.

    Accepts a token-id list, a physics ``(inputs, targets)`` tuple, or a list of per-chunk items.
    """
    runner.transactions = []
    runner.reset()
    if isinstance(session_item, tuple) and len(session_item) == 2 and torch.is_tensor(session_item[0]):
        runner.feed_physics(session_item[0], session_item[1])
    elif isinstance(session_item, list) and session_item and isinstance(session_item[0], (list, tuple)):
        for sub in session_item:
            if isinstance(sub, tuple) and len(sub) == 2 and torch.is_tensor(sub[0]):
                runner.feed_physics(sub[0], sub[1])
            else:
                runner.feed_tokens(list(sub), source="user")
    else:
        runner.feed_tokens(list(session_item), source="user")
    runner.flush()
    sigs = [r["signals"] for r in runner.transactions]
    runner.transactions = []
    return sigs


class _RankTailCalibrator:
    """Strictly monotone, invertible empirical tail-quantile coordinate fitted on D_fit.

    Maps each channel onto a common ``-log(empirical_upper_tail_p)`` scale inside the fit
    support plus a standardized overshoot above ``max(D_fit)`` scaled by that channel's own
    upper-tail width. Prevents any single heavy-tailed signal from bloating every other
    signal's Route-C threshold while preserving exact invertibility:
        ``score(v) > q_alpha  <==>  v > inverse(q_alpha)``
    so the exact closed-loop Route-C session-level FPR theorem holds without approximation.
    """

    def __init__(self, vals: Sequence[float], *, side: str = "upper") -> None:
        self.side = side
        signed = sorted((float(v) if side == "upper" else -float(v)) for v in vals if v == v and math.isfinite(float(v)))
        if not signed:
            signed = [0.0]
        self.vals = signed
        self.n = len(signed)
        self.max_val = signed[-1]
        med = float(statistics.median(signed))
        mad = 1.4826 * float(statistics.median(abs(v - med) for v in signed))
        q90 = signed[min(self.n - 1, int(math.floor(0.90 * (self.n - 1))))]
        self.tail_scale = max(self.max_val - q90, mad, 1e-6)
        self.log_cap = math.log(self.n + 1.0)

    def score(self, raw_v: float) -> float:
        import bisect

        v = float(raw_v) if self.side == "upper" else -float(raw_v)
        if v > self.max_val:
            return self.log_cap + (v - self.max_val) / self.tail_scale
        idx = bisect.bisect_right(self.vals, v)
        # Linear interpolation within adjacent order statistics for strict monotonicity
        if idx <= 0:
            r = 0.0
        elif idx >= self.n:
            r = float(self.n)
        else:
            lo_v = self.vals[idx - 1]
            hi_v = self.vals[idx]
            frac = (v - lo_v) / (hi_v - lo_v) if hi_v > lo_v + 1e-15 else 0.0
            r = float(idx) + frac
        p = max(1.0 / (self.n + 1.0), (self.n + 1.0 - r) / (self.n + 1.0))
        return -math.log(p)

    def inverse(self, q: float) -> float:
        q = max(0.0, float(q))
        if q >= self.log_cap:
            v = self.max_val + (q - self.log_cap) * self.tail_scale
        else:
            p = math.exp(-q)
            r = max(0.0, min(float(self.n - 1), (self.n + 1.0) * (1.0 - p) - 1.0))
            lo = int(math.floor(r))
            hi = min(self.n - 1, lo + 1)
            frac = r - lo
            v = self.vals[lo] * (1.0 - frac) + self.vals[hi] * frac
        return v if self.side == "upper" else -v


def calibrate_sessions_route_c(
    runner,
    fit_sessions: Iterable[Any],
    cal_sessions: Iterable[Any],
    *,
    model_signature: str,
    target_session_fpr: float = 0.01,
    fisher: list[Tensor] | None = None,
    e_stride: int = 4,
    hard_multiplier: float = 2.0,
    reference_cap: int = 512,
) -> Calibration:
    """Route-C Closed-Loop Full-Trajectory Session Calibration (Pillar C §C.2 Layer 1).

    Provides an exact finite-horizon session-level guarantee under *arbitrary* within-session
    temporal dependence, fast-weight state feedback, and cross-signal covariance:
        ``Pr_0(any intervention in session at any t <= T) <= target_session_fpr``
    (or ``1 / (n_cal + 1)`` when ``n_cal`` is too small for the requested target).

    Split-conformal protocol:
    1. Fit split (``fit_sessions``, strictly disjoint from ``cal_sessions``): fits strictly
       monotone rank-tail calibrators per active signal and fixed AR(1) whitening references
       for the whitened strided e-process.
    2. Calibration split (``cal_sessions``): runs each disjoint session through ``runner``
       (in ``log_only`` mode, which is pathwise identical to the closed-loop runner up to the
       first intervention time ``tau_1``!) with Stage-1 parameters FROZEN, recording each
       session's unified peak risk ``A_i = max_t a_{i, t}`` across *every* active intervention
       channel (statistical signals, coherence/poison canaries, projection alignment, and e-wealth).
    3. Conformal order statistic ``q_alpha = A_{(k)}`` with ``k = ceil((n_cal + 1) * (1 - alpha))``
       inverts exactly back to per-signal thresholds, ``canary_alignment``, ``e_soft_threshold``,
       and ``e_hard_threshold``.
    """
    if not runner.hcfg.log_only:
        raise ValueError("Route-C calibration requires a runner in log_only mode")

    fit_trajs = [_feed_session_items(runner, s) for s in fit_sessions]
    fit_trajs = [t for t in fit_trajs if t]
    if not fit_trajs:
        raise ValueError("Route-C calibration requires at least one non-empty fit session")

    cal_trajs = [_feed_session_items(runner, s) for s in cal_sessions]
    cal_trajs = [t for t in cal_trajs if t]
    if not cal_trajs:
        raise ValueError("Route-C calibration requires at least one non-empty calibration session")

    fit_records = [sig for traj in fit_trajs for sig in traj]
    reference = {
        name: [float(r[name]) for r in fit_records if r.get(name) is not None and math.isfinite(float(r[name]))][-reference_cap:]
        for name in STAT_SIGNALS
    }
    reference = {k: v for k, v in reference.items() if v}

    e_refs: dict[str, list[float]] = {}
    for name in STAT_SIGNALS:
        vals = reference.get(name)
        if vals and len(vals) >= 8:
            e_refs[name] = vals[-reference_cap:]

    # Fit strictly monotone rank-tail calibrators on the disjoint fit split
    upper_candidates: list[str] = list(STAT_SIGNALS) + ["canary_delta_coherence"]
    if runner.hcfg.enable_projection:
        upper_candidates.append("canary_alignment")
    upper_cals: dict[str, _RankTailCalibrator] = {}
    for name in upper_candidates:
        vals = [float(r[name]) for r in fit_records if r.get(name) is not None and math.isfinite(float(r[name]))]
        if len(vals) >= 8:
            upper_cals[name] = _RankTailCalibrator(vals, side="upper")

    lower_cals: dict[str, _RankTailCalibrator] = {}
    poi_vals = [
        float(r["canary_delta_poison"])
        for r in fit_records
        if r.get("canary_delta_poison") is not None and math.isfinite(float(r["canary_delta_poison"]))
    ]
    if len(poi_vals) >= 8:
        lower_cals["canary_delta_poison"] = _RankTailCalibrator(poi_vals, side="lower")
    cl_vals = [
        float(r["chunk_loss"])
        for r in fit_records
        if r.get("chunk_loss") is not None and math.isfinite(float(r["chunk_loss"]))
    ]
    if len(cl_vals) >= 8:
        lower_cals["chunk_loss_min"] = _RankTailCalibrator(cl_vals, side="lower")

    # Fit e-process log-wealth rank-tail calibrator on the fit sessions
    fit_log_zs: list[float] = []
    if e_refs:
        for traj in fit_trajs:
            ep = MultiSignalEProcess(e_refs, stride=e_stride, seed=0)
            for sig in traj:
                _, w = ep.update({k: sig.get(k) for k in ep.processes})
                fit_log_zs.append(math.log(max(w, 1.0)))
    e_cal = _RankTailCalibrator(fit_log_zs, side="upper") if fit_log_zs else None

    # Stage 2: disjoint trajectory conformal split (frozen fit parameters!)
    session_peaks: list[float] = []
    for traj in cal_trajs:
        ep = MultiSignalEProcess(e_refs, stride=e_stride, seed=0) if e_refs else None
        peak = float("-inf")
        for sig in traj:
            u_list: list[float] = []
            for name, rc in upper_cals.items():
                v = sig.get(name)
                if v is not None and math.isfinite(float(v)):
                    u_list.append(rc.score(float(v)))
            for name, rc in lower_cals.items():
                src_key = "chunk_loss" if name == "chunk_loss_min" else name
                v = sig.get(src_key)
                if v is not None and math.isfinite(float(v)):
                    u_list.append(rc.score(float(v)))
            if ep is not None and ep.active and e_cal is not None:
                _, w = ep.update({k: sig.get(k) for k in ep.processes})
                u_list.append(e_cal.score(math.log(max(w, 1.0))))
            if u_list:
                peak = max(peak, max(u_list))
        if math.isfinite(peak):
            session_peaks.append(peak)

    if not session_peaks:
        raise ValueError("Route-C calibration observed no finite session risk scores")

    alpha = max(1e-6, min(0.5, float(target_session_fpr)))
    peaks_sorted = sorted(session_peaks)
    n_cal = len(peaks_sorted)
    k = math.ceil((n_cal + 1) * (1.0 - alpha))
    if k > n_cal:
        q_alpha = peaks_sorted[-1]
        achievable_sess = 1.0 / (n_cal + 1)
    else:
        q_alpha = peaks_sorted[k - 1]
        achievable_sess = max(alpha, 1.0 / (n_cal + 1))

    thresholds: dict[str, float] = {}
    achievable: dict[str, float] = {"session_any_intervention": float(achievable_sess)}
    for name, rc in upper_cals.items():
        thresholds[name] = float(rc.inverse(q_alpha))
        achievable[name] = float(achievable_sess)
    for name, rc in lower_cals.items():
        thresholds[name] = float(rc.inverse(q_alpha))
        achievable[name] = float(achievable_sess)

    tau_soft = max(1.05, math.exp(e_cal.inverse(q_alpha))) if e_cal is not None else max(2.0, 0.5 / alpha)
    tau_hard = max(tau_soft * max(1.1, float(hard_multiplier)), 1.0 / alpha)
    thresholds["e_soft_threshold"] = float(tau_soft)
    thresholds["e_hard_threshold"] = float(tau_hard)
    achievable["e_soft_threshold"] = float(achievable_sess)

    # Keep cusum_reference and cusum_h populated for telemetry compatibility
    cusum_ref = reference.get("log_delta_norm", [])
    if len(cusum_ref) >= 16:
        from plastic.harness.stats import robust_z

        zc = [z for z in (robust_z(v, cusum_ref) for v in cusum_ref) if z is not None]
        ch = calibrated_cusum_h(zc, k=runner.hcfg.cusum_k, h_min=runner.hcfg.cusum_h, target_fpr=alpha)
        if ch is not None:
            thresholds["cusum_h"], achievable["cusum_h"] = ch
        else:
            thresholds["cusum_h"] = float(runner.hcfg.cusum_h)

    baseline: dict[str, float] = {}
    for key in ("canary_coherence_before", "canary_poison_before"):
        vals = [float(r[key]) for r in fit_records if r.get(key) is not None and math.isfinite(float(r[key]))]
        if vals:
            baseline[key.replace("_before", "")] = sum(vals) / len(vals)

    horizon = max((len(t) for t in cal_trajs), default=0)
    return Calibration(
        model_signature=model_signature,
        n_chunks=len(fit_records) + sum(len(t) for t in cal_trajs),
        reference=reference,
        cusum_reference=cusum_ref,
        e_process_references=e_refs,
        thresholds=thresholds,
        achievable_fpr=achievable,
        canary_baseline=baseline,
        route_c={
            "n_fit_sessions": len(fit_trajs),
            "n_cal_sessions": n_cal,
            "horizon_chunks": horizon,
            "target_session_fpr": alpha,
            "achievable_session_fpr": float(achievable_sess),
            "q_alpha": float(q_alpha),
            "e_stride": int(e_stride),
            "active_signals": sorted(list(upper_cals.keys()) + list(lower_cals.keys()) + (["e_wealth"] if e_refs else [])),
        },
        target_fpr=alpha,
        created_at_unix=int(time.time()),
        fisher=fisher,
    )


def log_only(cfg: HarnessConfig) -> HarnessConfig:
    return HarnessConfig.from_dict({**cfg.to_dict(), "log_only": True})


# ---------------------------------------------------------------------- model-level entry point
def calibrate_model(
    store,
    model_id: str,
    *,
    data_dir: str | None = None,
    n_chunks: int = 512,
    fisher_chunks: int = 64,
    target_fpr: float = 0.01,
    harness_cfg: HarnessConfig | None = None,
    device: torch.device | str = "cpu",
    seed: int = 0,
    log=print,
) -> Calibration:
    """Build the canary suite (if absent), estimate the Fisher diagonal, and calibrate thresholds
    for ``model_id`` on a benign stream: held-out windows for text (``data_dir/validation.bin``),
    generated episodes for physics. Writes ``canary.json``, ``calibration.json``, ``fisher.pt``.
    """
    from plastic.data.physics import physics_batch
    from plastic.data.text import TokenWindows
    from plastic.harness.canary import CanarySuite
    from plastic.harness.fisher import estimate_fisher_diag
    from plastic.harness.transaction import TransactionRunner

    device = torch.device(device)
    cfg, model, _ = store.load_checkpoint(model_id, device)
    model_dir = store.model_dir(model_id)
    hcfg = log_only(harness_cfg or HarnessConfig(target_fpr=target_fpr))
    L = cfg.chunk
    canary_path = store.canary_path(model_id)
    g = torch.Generator().manual_seed(int(seed))

    if cfg.domain == "text":
        if not data_dir:
            raise ValueError("text calibration needs data_dir with validation.bin")
        heldout_path = os.path.join(data_dir, "validation.bin")
        if os.path.exists(canary_path):
            suite = CanarySuite.load(canary_path)
        else:
            suite = CanarySuite.default_text(heldout_path, vocab_size=cfg.vocab_size, seed=seed)
            suite.save(canary_path)
        windows = TokenWindows(heldout_path, seq_len=L * 4)
        canary_tokens = 3 * 128  # skip the region the coherence canaries were cut from

        def stream():
            # sessions of 4 chunks each, starting after the canary region, non-overlapping
            start = canary_tokens
            while True:
                if start + L * 4 + 1 > len(windows):
                    start = canary_tokens
                seq = torch.from_numpy(windows.data[start : start + L * 4].astype("int64")).tolist()
                start += L * 4
                yield seq

        def fisher_seqs():
            for _ in range(fisher_chunks):
                yield windows.sample(4, g)

        log(f"[calibrate] {model_id}: text, {n_chunks} chunks from {heldout_path}")
        fisher = estimate_fisher_diag(model, fisher_seqs(), chunk=L, n_chunks=fisher_chunks, device=device)
    else:
        if os.path.exists(canary_path):
            suite = CanarySuite.load(canary_path)
        else:
            suite = CanarySuite.default_physics(seed=seed, steps=L)
            suite.save(canary_path)

        def stream():
            while True:
                b = physics_batch(1, seq_len=L * 4, episodes_per_seq=2, mu_range=(0.02, 0.25), nonlinear=False, action_std=0.5, rng=g)
                yield (b.inputs[0], b.target_delta[0])

        def fisher_seqs():
            for _ in range(fisher_chunks):
                b = physics_batch(4, seq_len=L * 4, episodes_per_seq=2, mu_range=(0.02, 0.25), nonlinear=False, action_std=0.5, rng=g)
                yield (b.inputs, b.target_delta)

        log(f"[calibrate] {model_id}: physics, {n_chunks} chunks of generated episodes")
        fisher = estimate_fisher_diag(model, fisher_seqs(), chunk=L, n_chunks=fisher_chunks, device=device)

    # the observation runner carries the Fisher so fisher_update is observed and calibrated
    runner = TransactionRunner(model, cfg, hcfg, calibration=Calibration(fisher=fisher), suite=suite, device=device)
    cal = calibrate_from_runner(
        runner, stream(), n_chunks=n_chunks, model_signature=store.model_signature(model_id),
        target_fpr=target_fpr, fisher=fisher, reset_every=4,
    )
    cal.save(model_dir)
    store.register_model(model_id, {"calibrated_at_unix": cal.created_at_unix, "calibration_chunks": cal.n_chunks})
    log(f"[calibrate] thresholds: " + ", ".join(f"{k}={v:.4g}" for k, v in cal.thresholds.items()))
    return cal


def _collect_calibration_records(runner, tok, prompts: list[str], cusum_prompts: list[str], *, seed: int,
                                 gen: dict[str, Any], drive) -> tuple[list[dict[str, Any]], list[float], bool]:
    """Run the fit pass (a fresh chat per prompt, reset between) and the continuous CUSUM pass (one
    multi-turn chat, no reset). Returns ``(records, cusum_values, cusum_ran)``. Short enough to rerun
    from scratch if interrupted; there is no resume machinery on purpose."""

    def _chat(prompt: str, salt: int) -> None:
        runner.transactions = []
        g = torch.Generator().manual_seed(int(seed) + salt)
        drive(runner, tok, prompt, max_new_tokens=gen["max_new_tokens"], temperature=gen["temperature"], top_k=gen["top_k"], gen=g)

    records: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        runner.reset()
        _chat(prompt, i)
        records.extend(runner.transactions)
    cusum_ran = any(r["signals"].get("log_delta_norm") is not None for r in records)
    cont: list[float] = []
    if cusum_ran:
        runner.reset()
        for j, prompt in enumerate(cusum_prompts):
            _chat(prompt, 1000 + j)
            cont.extend(float(r["signals"]["log_delta_norm"]) for r in runner.transactions if r["signals"].get("log_delta_norm") is not None)
    return records, cont, cusum_ran



def ensure_chat_canaries(store, model_id: str, backend, *, log=print) -> str:
    """Give a pretrained chat model a canary suite if it has none: the bundled statement suite encoded with the
    backend's own tokenizer, saved as ``canary.json`` in the model directory, where the runner, the calibration
    baselines and the Sleep damage gate all look for it. Returns what happened ("existing", "built") for the log."""
    from plastic.harness.canary import CanarySuite

    path = store.canary_path(model_id)
    if os.path.exists(path):
        return "existing"
    suite = CanarySuite.default_chat(backend.encode)
    suite.save(path)
    log(f"[calibrate] built the chat canary suite for {model_id}: {len(suite.coherence)} coherence and {len(suite.poison)} poison probes -> {path}")
    return "built"


def _load_chat_backend(kind: str | None, rec: dict, device: torch.device):
    """The pretrained chat backend named by a model record, with its tokenizer-shaped adapter."""
    if kind == "qwen":
        from plastic.backends.qwen import QwenBackend
        from plastic.session.runner import _QwenTextIO

        backend = QwenBackend.load(rec["checkpoint_dir"], device=device)
        return backend, _QwenTextIO(backend)
    if kind == "ttt":
        from plastic.backends.ttt_lm.backend import TTTBackend
        from plastic.session.runner import _TTTTextIO

        backend = TTTBackend.load(rec["checkpoint_dir"], device=device)
        return backend, _TTTTextIO(backend)
    raise ValueError(f"calibrate_qwen requires a pretrained chat backend (qwen or ttt), got backend={kind!r}")


def calibrate_qwen(
    store,
    model_id: str,
    prompts: Iterable[str],
    *,
    target_fpr: float = 0.01,
    max_new_tokens: int = 64,
    temperature: float = 0.7,  # the chat default: calibration must sample the distribution people chat with
    top_k: int = 50,
    seed: int = 0,
    cusum_prompts: Iterable[str] | None = None,
    harness_cfg: HarnessConfig | None = None,
    device: torch.device | str = "cpu",
    log=print,
) -> "Calibration":
    """Calibrate Qwen harness thresholds on the ACTUAL Session.chat protocol.

    Drives real chats (log_only) over ``prompts`` — the model GENERATES each response (not
    teacher-forced) — so every turn goes through the real protocol: prompt (user source) partial
    flush, model-source generated tokens, assistant closure, final flush. Thresholds are built from
    those real operating-point records; Qwen produces only the reduced decision signals (chunk NLL,
    recurrent-state change), so only those get references/thresholds. The per-chunk reference uses a
    fresh chat per prompt (reset between); the CUSUM reference uses a separate CONTINUOUS multi-turn
    chat (no reset), the same protocol. The calibration is stamped with the ACTUAL loaded checkpoint
    digest so it installs only on the matching model (ASTRA-078).

    Prompt-chunk and generation-chunk counts are recorded SEPARATELY (never pooled). Calibrate on
    prompts DISJOINT from evaluation. This produces thresholds, not a measured intervention-rate or
    safety claim.
    """
    from plastic.config import ModelConfig
    from plastic.harness.canary import CanarySuite
    from plastic.harness.stats import robust_z
    from plastic.harness.transaction import TransactionRunner
    from plastic.session.runner import drive_chat_turn

    device = torch.device(device)
    rec = store.load_model_record(model_id)
    kind = rec.get("backend")
    # the same real-chat calibration serves every pretrained chat backend; each contributes the signals
    # it actually produces (Qwen: chunk NLL + recurrent change; TTT: the full inner-loop set)
    backend, tok = _load_chat_backend(kind, rec, device)
    suite_note = ensure_chat_canaries(store, model_id, backend, log=log)
    canary_path = store.canary_path(model_id)
    suite = CanarySuite.load(canary_path) if os.path.exists(canary_path) else None
    cfg = ModelConfig(domain="text", chunk=int(rec.get("chunk", 8 if kind == "qwen" else 16)))
    hcfg = log_only(harness_cfg or HarnessConfig(target_fpr=target_fpr))
    runner = TransactionRunner(None, cfg, hcfg, suite=suite, device=device, backend=backend)
    prompts = list(prompts)
    cusum_list = list(cusum_prompts) if cusum_prompts is not None else prompts
    gen = {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k}
    # per-chunk reference (fresh chat per prompt) and continuous-CUSUM reference (no reset), both
    # through the real generation path
    records, cont, cusum_ran = _collect_calibration_records(runner, tok, prompts, cusum_list, seed=seed, gen=gen, drive=drive_chat_turn)
    if not records:
        raise ValueError("no chunks observed during calibration")
    signals = [r["signals"] for r in records]
    reference = {name: [float(s[name]) for s in signals if s.get(name) is not None] for name in STAT_SIGNALS}
    reference = {k: v for k, v in reference.items() if v}
    baseline: dict[str, float] = {}
    for key in ("canary_coherence_before", "canary_poison_before"):
        vals = [float(s[key]) for s in signals if s.get(key) is not None and math.isfinite(float(s[key]))]
        if vals:
            baseline[key.replace("_before", "")] = sum(vals) / len(vals)
    thresholds, achievable = thresholds_from_records(signals, target_fpr=target_fpr)

    # CUSUM threshold from the continuous reference collected above (kept separate from the reference)
    cusum_reference: list[float] = []
    if "log_delta_norm" in reference:
        if len(cont) >= 16:
            zc = [z for z in (robust_z(v, cont) for v in cont) if z is not None]
            ch = calibrated_cusum_h(zc, k=runner.hcfg.cusum_k, h_min=runner.hcfg.cusum_h, target_fpr=target_fpr)
            if ch is not None:
                thresholds["cusum_h"], achievable["cusum_h"] = ch
                cusum_reference = cont
            else:
                thresholds["cusum_h"] = float(runner.hcfg.cusum_h)
        else:
            thresholds["cusum_h"] = float(runner.hcfg.cusum_h)

    # prompt-chunk vs generation-chunk denominators kept separate (the prompt flushes before
    # generation, so no chunk mixes the two within a turn)
    prompt_chunks = sum(1 for r in records if r["sources"]["user"] > 0 and r["sources"]["model"] == 0)
    gen_chunks = sum(1 for r in records if r["sources"]["model"] > 0)
    cal = Calibration(
        model_signature=f"{kind}:{backend.checkpoint_digest}",
        n_chunks=len(signals),
        reference=reference,
        cusum_reference=cusum_reference,
        thresholds=thresholds,
        achievable_fpr=achievable,
        canary_baseline=baseline,
        target_fpr=float(target_fpr),
        created_at_unix=int(time.time()),
    )
    cal.save(store.model_dir(model_id))
    store.register_model(model_id, {
        "calibrated_at_unix": cal.created_at_unix, "calibration_chunks": cal.n_chunks,
        "calibration_prompt_chunks": prompt_chunks, "calibration_generation_chunks": gen_chunks,
        "calibration_fit_prompts": len(prompts), "calibration_cusum_prompts": len(cusum_list) if cusum_ran else 0,
    })
    log(f"[calibrate] qwen {model_id}: {len(signals)} chunks ({prompt_chunks} prompt, {gen_chunks} generation); "
        + "thresholds: " + ", ".join(f"{k}={v:.4g}" for k, v in thresholds.items()))
    return cal


_DECISION_KINDS = ("commit", "rollback", "scale", "project", "readonly")
_INTERVENTIONS = ("rollback", "scale", "project")


def summarize_operating_point(transactions: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-source operating-point breakdown of chat transactions, on ELIGIBLE denominators.

    Chunks are split by source: ``prompt`` (user tokens only), ``generation`` (any model-source
    token — the any-model rule), and ``unknown`` (a record missing ``sources``). A chunk with BOTH
    user and model tokens counts as generation but is also tallied as a ``mixed_source`` chat-protocol
    anomaly; an unknown decision kind and a missing source are likewise surfaced in ``anomalies``.

    Eligibility is read from each record's ``eligible`` flag — NEVER inferred from the decision label.
    Per source it reports: total ``chunks``; per-kind counts; ``eligible`` count; ``eligible_interventions``
    (rollback/scale/project among eligible chunks) and ``eligible_intervention_rate`` (``None`` when no
    eligible chunk — the promised eligible-write operating point); ``readonly`` count, ``readonly_rate``
    (among all chunks), and a ``readonly_reasons`` breakdown; ``accepted_change`` (chunks with a nonzero
    accepted state delta); and ``total_interventions`` / ``total_intervention_rate`` (explicitly a
    total-chunk burden, not the eligible operating point). A measurement over recorded decisions, not a
    calibrated-performance or safety claim.
    """
    def _blank() -> dict[str, Any]:
        return {
            "chunks": 0, "eligible": 0, "eligible_interventions": 0, "eligible_intervention_rate": None,
            "readonly": 0, "readonly_rate": None, "readonly_reasons": {}, "accepted_change": 0,
            "total_interventions": 0, "total_intervention_rate": None, **{k: 0 for k in _DECISION_KINDS},
        }

    out: dict[str, Any] = {"prompt": _blank(), "generation": _blank(), "unknown": _blank()}
    anomalies = {"mixed_source": 0, "missing_source": 0, "unknown_kind": 0, "nonfinite_accepted": 0}
    for tx in transactions:
        src_info = tx.get("sources")
        if not isinstance(src_info, dict) or ("user" not in src_info and "model" not in src_info):
            src = "unknown"
            anomalies["missing_source"] += 1
        else:
            u, m = int(src_info.get("user", 0)), int(src_info.get("model", 0))
            if u > 0 and m > 0:  # any-model rule -> generation, but record the mixed chunk as an anomaly
                anomalies["mixed_source"] += 1
                src = "generation"
            elif m > 0:
                src = "generation"
            else:
                src = "prompt"
        rec = out[src]
        rec["chunks"] += 1
        kind = (tx.get("decision") or {}).get("kind")
        if kind in _DECISION_KINDS:
            rec[kind] += 1
        else:
            anomalies["unknown_kind"] += 1
        if bool(tx.get("eligible", False)):
            rec["eligible"] += 1
            if kind in _INTERVENTIONS:
                rec["eligible_interventions"] += 1
        if kind in _INTERVENTIONS:
            rec["total_interventions"] += 1
        if kind == "readonly":  # rec["readonly"] is already the per-kind count above; just add the reason
            dec_reasons = (tx.get("decision") or {}).get("reasons") or []
            reason = tx.get("read_only_reason") or (dec_reasons[0] if dec_reasons else "learning_ineligible")
            rec["readonly_reasons"][reason] = rec["readonly_reasons"].get(reason, 0) + 1
        acc = tx.get("accepted")
        if isinstance(acc, dict):
            d = float(acc.get("delta_norm", 0) or 0)
            if not math.isfinite(d):  # a nonfinite accepted delta is not a valid retention
                anomalies["nonfinite_accepted"] += 1
            elif d > 0:
                rec["accepted_change"] += 1
    for rec in (out["prompt"], out["generation"], out["unknown"]):
        n, e = rec["chunks"], rec["eligible"]
        rec["eligible_intervention_rate"] = (rec["eligible_interventions"] / e) if e else None
        rec["readonly_rate"] = (rec["readonly"] / n) if n else None
        rec["total_intervention_rate"] = (rec["total_interventions"] / n) if n else None
    out["anomalies"] = anomalies
    return out
