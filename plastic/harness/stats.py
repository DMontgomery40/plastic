"""Robust online statistics for signal streams.

Norm-like signals are heavy-tailed, so their z-scores are taken on the log.
Reference windows come from calibration on a benign stream and are fixed,
which keeps a slowly poisoned session from moving its own baseline.
"""

from __future__ import annotations

import bisect
import math
import random
import statistics
from collections import deque
from typing import Any, Literal, Mapping, Sequence

MIN_REFERENCE = 8


def log_safe(x: float) -> float:
    return math.log(max(float(x), 1e-12))


def robust_z(x: float, reference: Sequence[float]) -> float | None:
    """``(x − median) / (1.4826 · MAD)``; ``None`` with fewer than 8 reference points."""
    ref = [float(v) for v in reference if v == v]
    if len(ref) < MIN_REFERENCE:
        return None
    med = statistics.median(ref)
    mad = statistics.median(abs(v - med) for v in ref)
    return (float(x) - med) / (1.4826 * max(mad, 1e-9))


def quantile_threshold(values: Sequence[float], fpr: float, *, side: Literal["upper", "lower"] = "upper") -> float:
    """Empirical quantile at ``1 − fpr`` (upper) or ``fpr`` (lower), linear interpolation."""
    vals = sorted(float(v) for v in values if v == v)
    if len(vals) < 20:
        raise ValueError(f"need at least 20 values for a quantile threshold, got {len(vals)}")
    q = (1.0 - fpr) if side == "upper" else fpr
    q = min(1.0, max(0.0, q))
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


class Cusum:
    """Two-sided CUSUM on standardized values: alarm when either side exceeds ``h``."""

    def __init__(self, k: float = 0.5, h: float = 5.0) -> None:
        self.k = float(k)
        self.h = float(h)
        self.s_hi = 0.0
        self.s_lo = 0.0
        self.alarms = 0

    def update(self, z: float) -> bool:
        if z != z:  # NaN: ignore
            return False
        self.s_hi = max(0.0, self.s_hi + float(z) - self.k)
        self.s_lo = max(0.0, self.s_lo - float(z) - self.k)
        alarm = False
        if self.s_hi > self.h:
            alarm = True
            self.s_hi = 0.0
        if self.s_lo > self.h:
            alarm = True
            self.s_lo = 0.0
        if alarm:
            self.alarms += 1
        return alarm

    def state(self) -> dict[str, Any]:
        return {"k": self.k, "h": self.h, "s_hi": self.s_hi, "s_lo": self.s_lo, "alarms": self.alarms}

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "Cusum":
        c = cls(float(d.get("k", 0.5)), float(d.get("h", 5.0)))
        c.s_hi = float(d.get("s_hi", 0.0))
        c.s_lo = float(d.get("s_lo", 0.0))
        c.alarms = int(d.get("alarms", 0))
        return c


class SignalHistory:
    def __init__(self, maxlen: int = 64, values: Sequence[float] | None = None) -> None:
        self.maxlen = int(maxlen)
        self._d: deque[float] = deque(values or [], maxlen=self.maxlen)

    def append(self, x: float) -> None:
        self._d.append(float(x))

    def values(self) -> list[float]:
        return list(self._d)

    def __len__(self) -> int:
        return len(self._d)


# ====================================================================== Harness v2: PRM & Whitened E-Process
def fit_ar1_whitener(values: Sequence[float]) -> dict[str, Any]:
    """Fit fixed calibration AR(1) innovation whitening parameters from a benign sequence.

    Given calibration stream ``s_0, s_1, ...``, estimates location ``mu``, clipped lag-1
    autocorrelation ``rho in [-0.95, 0.95]``, and whitened innovations
    ``r_t = (s_t - mu) - rho * (s_{t-1} - mu)`` (with ``r_0 = sqrt(1 - rho^2) * (s_0 - mu)``).
    Fixed after calibration so live sessions never drift their own baseline.
    """
    vals = [float(v) for v in values if v == v and math.isfinite(float(v))]
    if not vals:
        return {"mu": 0.0, "rho": 0.0, "scale": 1.0, "innovations": []}
    mu = float(statistics.median(vals))
    centered = [v - mu for v in vals]
    if len(centered) >= 4:
        x0 = centered[:-1]
        x1 = centered[1:]
        denom = sum(a * a for a in x0)
        if denom > 1e-12:
            rho = sum(a * b for a, b in zip(x0, x1)) / denom
            rho = max(-0.95, min(0.95, float(rho)))
        else:
            rho = 0.0
    else:
        rho = 0.0
    scale0 = math.sqrt(max(1e-6, 1.0 - rho * rho))
    innovations = [scale0 * centered[0]]
    for i in range(1, len(centered)):
        innovations.append(centered[i] - rho * centered[i - 1])
    med_r = float(statistics.median(innovations))
    mad_r = float(statistics.median(abs(r - med_r) for r in innovations))
    return {
        "mu": mu,
        "rho": rho,
        "scale": float(1.4826 * max(mad_r, 1e-9)),
        "innovations": innovations,
    }


def _prm_features(u: float) -> tuple[float, float, float]:
    """Three bounded [0, 1] rank features: linear order, sharp upper-tail, sharp two-sided dispersion."""
    u = max(0.0, min(1.0, float(u)))
    return (u, u ** 8, abs(2.0 * u - 1.0) ** 6)


_PRM_WEIGHTS: tuple[float, float, float] = (0.15, 0.50, 0.35)
_PRM_INIT_ETA: float = 0.50
_PRM_MIN_ETA: float = 0.05
_PRM_MAX_ETA: float = 0.85


class PredictiveRankMartingale:
    """Exact Predictive Rank Martingale (PRM, arXiv:2609.00536) with Pólya-urn conditional null.

    Handles arbitrary finite calibration size ``n_cal >= 1`` without calibration-reuse inflation:
    because test observations are folded into the Pólya-urn occupancy counts ``N_{t-1, j}``,
    the conditional null distribution ``pi_{t, j} = (1 + N_{t-1, j}) / (n_cal + t)`` yields
    ``E_0[E_t | F_{t-1}] = 1`` *exactly* under exchangeability, even for ``n_cal = 1``.

    Combines Order, Sharp-Tail, and Dispersion rank features via a fixed predictable convex
    mixture with Online Newton Step (ONS) predictable bets.
    """

    def __init__(
        self,
        cal_values: Sequence[float],
        *,
        seed: int = 0,
        weights: tuple[float, float, float] = _PRM_WEIGHTS,
        init_eta: float = _PRM_INIT_ETA,
    ) -> None:
        clean = sorted(float(v) for v in cal_values if v == v and math.isfinite(float(v)))
        if not clean:
            raise ValueError("PredictiveRankMartingale requires at least 1 calibration value")
        self.cal_values: list[float] = clean
        self.n_cal: int = len(clean)
        self.n_bins: int = self.n_cal + 1
        self.weights: tuple[float, float, float] = tuple(float(w) for w in weights)  # type: ignore[assignment]
        self.counts: list[int] = [0] * self.n_bins
        self.t: int = 0
        self.etas: list[float] = [float(init_eta)] * 3
        self.grad_sq: list[float] = [1.0, 1.0, 1.0]
        self.wealth: float = 1.0
        self.seed: int = int(seed)
        self._rng = random.Random(self.seed)
        # precompute feature values on the n_cal + 1 rank grid j / n_cal
        self._grid: list[tuple[float, float, float]] = [
            _prm_features(j / float(self.n_cal)) for j in range(self.n_bins)
        ]

    def _rank_bin(self, x: float) -> int:
        lo = bisect.bisect_left(self.cal_values, x)
        hi = bisect.bisect_right(self.cal_values, x)
        if lo == hi:
            return lo
        # deterministic seeded tie-breaking preserves exact discrete Pólya-urn uniformity
        return self._rng.randint(lo, hi)

    def update(self, x: float) -> float:
        """Observe ``x`` and return the exact conditional e-value ``E_t`` (updates internal wealth)."""
        x = float(x)
        if x != x or not math.isfinite(x):
            return 1.0
        denom = float(self.n_cal + self.t + 1)
        # conditional expected feature value under Pólya urn pi_{t, j} = (1 + N_{t-1, j}) / (n_cal + t + 1)
        mus = [0.0, 0.0, 0.0]
        for j in range(self.n_bins):
            p = (1.0 + self.counts[j]) / denom
            f0, f1, f2 = self._grid[j]
            mus[0] += p * f0
            mus[1] += p * f1
            mus[2] += p * f2

        r = self._rank_bin(x)
        obs = self._grid[r]

        e_mix = 0.0
        new_etas = list(self.etas)
        new_gsq = list(self.grad_sq)
        for m in range(3):
            mu = max(mus[m], 1e-6)
            eta = self.etas[m]
            # normalized payoff in [-1, (1 - mu)/mu]; guarantees E_m = 1 + eta * delta_tilde >= 1 - eta > 0
            delta_tilde = (obs[m] - mus[m]) / mu
            e_m = max(1e-6, 1.0 + eta * delta_tilde)
            e_mix += self.weights[m] * e_m
            # predictable ONS update for next step
            g = delta_tilde / e_m
            new_gsq[m] = self.grad_sq[m] + g * g
            step = 0.5 * g / new_gsq[m]
            new_etas[m] = max(_PRM_MIN_ETA, min(_PRM_MAX_ETA, eta + step))

        self.counts[r] += 1
        self.t += 1
        self.etas = new_etas
        self.grad_sq = new_gsq
        self.wealth *= e_mix
        return float(e_mix)

    def state(self) -> dict[str, Any]:
        return {
            "cal_values": list(self.cal_values),
            "counts": list(self.counts),
            "t": self.t,
            "etas": list(self.etas),
            "grad_sq": list(self.grad_sq),
            "wealth": self.wealth,
            "seed": self.seed,
            "weights": list(self.weights),
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "PredictiveRankMartingale":
        prm = cls(
            d["cal_values"],
            seed=int(d.get("seed", 0)),
            weights=tuple(d.get("weights", _PRM_WEIGHTS)),  # type: ignore[arg-type]
        )
        counts = d.get("counts")
        if counts is not None and len(counts) == prm.n_bins:
            prm.counts = [int(c) for c in counts]
        prm.t = int(d.get("t", 0))
        if "etas" in d:
            prm.etas = [float(e) for e in d["etas"]]
        if "grad_sq" in d:
            prm.grad_sq = [float(g) for g in d["grad_sq"]]
        prm.wealth = float(d.get("wealth", 1.0))
        # advance rng deterministically to step t
        prm._rng = random.Random(prm.seed + prm.t)
        return prm


class WhitenedEProcess:
    """Anytime-valid whitened strided change-point e-process for a single signal stream.

    Combines three complementary defenses against dependence and change-points:
    1. Fixed calibration AR(1) innovation whitening: ``r_t = (s_t - mu_0) - rho_0 (s_{t-1} - mu_0)``.
    2. ``B``-strided sub-martingale ensemble (routing step ``t`` to lane ``t % B``), reducing
       residual short-range autocorrelation geometrically to ``rho^B``.
    3. Prior-weighted change-point supermartingale (Saha & Ramdas, arXiv:2607.28322) per lane:
       ``W_{b, k} = E_{b, k} * (W_{b, k-1} + pi_k)``, ``Z_{b, k} = W_{b, k} + R_tail(k)`` with
       ``pi_k = 1 / (k * (k + 1))`` and ``R_tail(k) = 1 / (k + 1)``, starting at ``Z_{b, 0} = 1``.

    The ensemble wealth ``Z_t = (1 / B) * sum_b Z_{b, k_b}`` satisfies ``Z_0 = 1`` and
    ``Pr_0(sup_t Z_t >= 1/alpha) <= alpha`` whenever per-lane innovations are exchangeable,
    and serves as the live scalar risk trace calibrated by Route C under arbitrary dependence.
    """

    def __init__(
        self,
        cal_sequence: Sequence[float],
        *,
        stride: int = 4,
        seed: int = 0,
        whitener: dict[str, Any] | None = None,
    ) -> None:
        self.stride = max(1, int(stride))
        self.seed = int(seed)
        w = whitener if whitener is not None else fit_ar1_whitener(cal_sequence)
        self.mu = float(w["mu"])
        self.rho = float(w["rho"])
        self.scale = float(w["scale"])
        innovs = [float(v) for v in w.get("innovations", []) if v == v and math.isfinite(float(v))]
        if not innovs:
            innovs = [0.0]
        self.cal_innovations = innovs
        self.lanes: list[PredictiveRankMartingale] = [
            PredictiveRankMartingale(innovs, seed=self.seed + 31 * b) for b in range(self.stride)
        ]
        # per-lane prior-weighted change-point state:
        # 50% mass starts at k=0 (W_{b,0}=0.5) and 50% is allocated across restarts pi_k = 0.5/(k(k+1))
        # with exact tail R_tail(k) = 0.5/(k+1), so Z_{b,0} = 1.0 and E[Z_{b,k} | F_{b,k-1}] <= Z_{b,k-1}.
        self.lane_w: list[float] = [0.5] * self.stride
        self.lane_k: list[int] = [0] * self.stride
        self.step: int = 0
        self.prev_raw: float | None = None
        self.last_e_value: float = 1.0

    @property
    def wealth(self) -> float:
        total = 0.0
        for b in range(self.stride):
            tail = 0.5 / float(self.lane_k[b] + 1)
            total += self.lane_w[b] + tail
        return float(total / self.stride)

    def _whiten(self, x: float) -> float:
        xc = x - self.mu
        if self.prev_raw is None:
            return math.sqrt(max(1e-6, 1.0 - self.rho * self.rho)) * xc
        return xc - self.rho * (self.prev_raw - self.mu)

    def update(self, x: float) -> tuple[float, float]:
        """Observe raw signal value ``x``; returns ``(e_value, ensemble_wealth)``."""
        x = float(x)
        if x != x or not math.isfinite(x):
            self.last_e_value = 1.0
            return 1.0, self.wealth
        r = self._whiten(x)
        self.prev_raw = x
        b = self.step % self.stride
        self.step += 1
        e_val = self.lanes[b].update(r)
        k = self.lane_k[b] + 1
        pi_k = 0.5 / float(k * (k + 1))
        self.lane_w[b] = e_val * (self.lane_w[b] + pi_k)
        self.lane_k[b] = k
        self.last_e_value = float(e_val)
        return float(e_val), self.wealth

    def reset_wealth(self) -> None:
        """Reset live wealth and lane occupancy while keeping fixed calibration whitener."""
        self.lanes = [
            PredictiveRankMartingale(self.cal_innovations, seed=self.seed + 31 * b) for b in range(self.stride)
        ]
        self.lane_w = [0.5] * self.stride
        self.lane_k = [0] * self.stride
        self.step = 0
        self.prev_raw = None
        self.last_e_value = 1.0

    def state(self) -> dict[str, Any]:
        return {
            "stride": self.stride,
            "seed": self.seed,
            "mu": self.mu,
            "rho": self.rho,
            "scale": self.scale,
            "cal_innovations": list(self.cal_innovations),
            "lanes": [lane.state() for lane in self.lanes],
            "lane_w": list(self.lane_w),
            "lane_k": list(self.lane_k),
            "step": self.step,
            "prev_raw": self.prev_raw,
            "last_e_value": self.last_e_value,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "WhitenedEProcess":
        w = {
            "mu": float(d.get("mu", 0.0)),
            "rho": float(d.get("rho", 0.0)),
            "scale": float(d.get("scale", 1.0)),
            "innovations": list(d.get("cal_innovations", [0.0])),
        }
        obj = cls([], stride=int(d.get("stride", 4)), seed=int(d.get("seed", 0)), whitener=w)
        lanes_data = d.get("lanes")
        if lanes_data and len(lanes_data) == obj.stride:
            obj.lanes = [PredictiveRankMartingale.from_state(ld) for ld in lanes_data]
        obj.lane_w = [float(v) for v in d.get("lane_w", [0.5] * obj.stride)]
        obj.lane_k = [int(v) for v in d.get("lane_k", [0] * obj.stride)]
        obj.step = int(d.get("step", 0))
        pr = d.get("prev_raw")
        obj.prev_raw = None if pr is None else float(pr)
        obj.last_e_value = float(d.get("last_e_value", 1.0))
        return obj


class MultiSignalEProcess:
    """Convex-averaged ensemble of ``WhitenedEProcess`` monitors across multiple signals.

    Because each component ``Z_t^{(m)}`` is a nonnegative supermartingale with ``Z_0^{(m)} = 1``,
    their fixed convex mixture ``Z_t = sum_m w_m Z_t^{(m)}`` remains a valid supermartingale
    under arbitrary cross-signal dependence (zero independence assumption between signals!).
    """

    def __init__(
        self,
        references: Mapping[str, Sequence[float]],
        *,
        stride: int = 4,
        seed: int = 0,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self.stride = max(1, int(stride))
        self.seed = int(seed)
        self.processes: dict[str, WhitenedEProcess] = {}
        for idx, (name, seq) in enumerate(sorted(references.items())):
            clean = [float(v) for v in seq if v == v and math.isfinite(float(v))]
            if len(clean) >= 2:
                self.processes[name] = WhitenedEProcess(clean, stride=self.stride, seed=self.seed + 97 * idx)
        if weights:
            raw_w = {k: max(0.0, float(weights.get(k, 0.0))) for k in self.processes}
            tot = sum(raw_w.values())
            if tot > 0:
                self.weights = {k: v / tot for k, v in raw_w.items()}
            else:
                self.weights = {k: 1.0 / len(self.processes) for k in self.processes} if self.processes else {}
        else:
            self.weights = {k: 1.0 / len(self.processes) for k in self.processes} if self.processes else {}
        self.last_e_value: float = 1.0

    @property
    def active(self) -> bool:
        return bool(self.processes)

    @property
    def wealth(self) -> float:
        if not self.processes:
            return 1.0
        return float(sum(self.weights[k] * proc.wealth for k, proc in self.processes.items()))

    def update(self, values: Mapping[str, float | None]) -> tuple[float, float]:
        """Update all monitored signals present in ``values``; returns ``(mixed_e_value, wealth)``."""
        if not self.processes:
            self.last_e_value = 1.0
            return 1.0, 1.0
        e_mix = 0.0
        w_seen = 0.0
        for name, proc in self.processes.items():
            v = values.get(name)
            w = self.weights[name]
            if v is not None and v == v and math.isfinite(float(v)):
                ev, _ = proc.update(float(v))
                e_mix += w * ev
                w_seen += w
            else:
                e_mix += w * 1.0
                w_seen += w
        if w_seen > 0:
            e_mix /= w_seen
        else:
            e_mix = 1.0
        self.last_e_value = float(e_mix)
        return float(e_mix), self.wealth

    def reset_wealth(self) -> None:
        for proc in self.processes.values():
            proc.reset_wealth()
        self.last_e_value = 1.0

    def state(self) -> dict[str, Any]:
        return {
            "stride": self.stride,
            "seed": self.seed,
            "weights": dict(self.weights),
            "processes": {k: p.state() for k, p in self.processes.items()},
            "last_e_value": self.last_e_value,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "MultiSignalEProcess":
        obj = cls({}, stride=int(d.get("stride", 4)), seed=int(d.get("seed", 0)))
        procs = d.get("processes", {})
        obj.processes = {k: WhitenedEProcess.from_state(pd) for k, pd in procs.items()}
        raw_w = d.get("weights", {})
        if obj.processes:
            obj.weights = {k: float(raw_w.get(k, 1.0 / len(obj.processes))) for k in obj.processes}
            tot = sum(obj.weights.values())
            if tot > 0:
                obj.weights = {k: v / tot for k, v in obj.weights.items()}
        obj.last_e_value = float(d.get("last_e_value", 1.0))
        return obj
