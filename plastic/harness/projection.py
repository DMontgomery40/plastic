"""Projection of a multi-layer state delta against canary safety constraints.

v1 provides first-order half-space projection (A-GEM style) via ``project_delta``.
v2 adds:
- ``scale_householder``: exact chord-contracting Householder manifold scaling
  ``theta_gamma = arcsin(gamma * sin(theta))`` so ``||H(u_gamma) - H(u)||_F == gamma ||H(v) - H(u)||_F``.
- ``SafeAnchorSubspace``: incremental-SVD rotating safety subspace tracker (arXiv:2604.17691).
- ``project_delta_qcqp``: curvature-aware multi-constraint QCQP proposal generator supporting:
    1. Coherence 2nd-order Gauss-Newton: ``g_c^T Delta + 0.5 ||J_c Delta||_2^2 <= tau_c``
    2. Conservative poison lower bound:  ``-g_p^T Delta + 0.5 kappa_p ||Delta||_2^2 <= tau_p``
    3. Rotating SafeAnchor subspace:     ``||V_safe^T Delta||_2 <= tau_safe``
    4. Fisher anchor ball:               ``||F_0^{1/2} (S_comm + Delta - S_0)||_2 <= B_F``
  Solved via exact spectral Woodbury + closed-form ball/subspace/ellipsoid projections combined
  by Dykstra's alternating projections. Always treated strictly as a proposal generator followed
  by exact finite canary verification in the runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor


@dataclass
class ProjectionStats:
    dot_before: float
    dot_after: float
    allowed: float
    removed_ratio: float
    applied: bool
    safety_quadratic_before: float | None = None
    safety_quadratic_after: float | None = None
    feasible: bool = True
    iterations: int = 1

    def to_dict(self) -> dict[str, float | bool | int | None]:
        out: dict[str, float | bool | int | None] = {
            "dot_before": self.dot_before,
            "dot_after": self.dot_after,
            "allowed": self.allowed,
            "removed_ratio": self.removed_ratio,
            "applied": self.applied,
        }
        if self.safety_quadratic_before is not None:
            out["safety_quadratic_before"] = self.safety_quadratic_before
        if self.safety_quadratic_after is not None:
            out["safety_quadratic_after"] = self.safety_quadratic_after
        if not self.feasible:
            out["feasible"] = self.feasible
        return out


def flatten_all(ts: Sequence[Tensor]) -> Tensor:
    return torch.cat([t.reshape(-1).float() for t in ts])


def unflatten_like(flat: Tensor, like: Sequence[Tensor]) -> list[Tensor]:
    out, i = [], 0
    for t in like:
        n = t.numel()
        out.append(flat[i : i + n].reshape(t.shape).to(device=t.device, dtype=t.dtype))
        i += n
    return out


def project_delta(
    deltas: list[Tensor],
    grads: list[Tensor],
    *,
    eps_dot: float = 0.0,
    eps_cos: float = 0.0,
    tiny: float = 1e-12,
) -> tuple[list[Tensor], ProjectionStats]:
    if len(deltas) != len(grads):
        raise ValueError("deltas and grads must have the same number of layers")
    d = flatten_all(deltas)
    g = flatten_all(grads)
    gn = float(g.norm())
    dn = float(d.norm())
    dot = float((g * d).sum())
    allowed = max(float(eps_dot), float(eps_cos) * gn * dn)
    if gn < tiny or dot <= allowed:
        return [t.clone() for t in deltas], ProjectionStats(dot, dot, allowed, 0.0, False)
    # project along the unit direction so a rescaled gradient gives the same geometric result
    unit = g / gn
    d_new = d - ((dot - allowed) / gn) * unit
    dot_after = float((g * d_new).sum())
    removed = float((d - d_new).norm() / max(dn, tiny))
    return unflatten_like(d_new, deltas), ProjectionStats(dot, dot_after, allowed, min(1.0, removed), True)


# ====================================================================== Exact Householder Manifold Scaling
def scale_householder(u: Tensor, v: Tensor, gamma: float, *, eps: float = 1e-12) -> Tensor:
    """Exact chord-contracting Householder scaling on the unit sphere (Pillar C §C.2 Layer 2).

    Given unit reflection vectors ``u, v`` (so ``H(u) = I - 2 u u^T``, ``H(v) = I - 2 v v^T``)
    and ``gamma in [0, 1]``, computes unit vector ``u_gamma`` with:
        ``theta_gamma = arcsin(gamma * sin(theta))``
    so that:
        ``||H(u_gamma) - H(u)||_F = 2 sqrt(2) sin(theta_gamma) = gamma * ||H(v) - H(u)||_F``
    *exactly*, while staying on the Householder manifold ``||u_gamma||_2 = 1``. Handles antipodal
    sign alignment (``u^T v < 0 => v <- -v``) and ``theta == 0`` cleanly.
    """
    gamma = max(0.0, min(1.0, float(gamma)))
    orig_dtype = u.dtype
    uf = u.detach().to(torch.float64)
    vf = v.detach().to(torch.float64)
    un = float(uf.norm())
    vn = float(vf.norm())
    if un < eps or vn < eps:
        return u.clone()
    uf = uf / un
    vf = vf / vn
    # antipodal invariance: H(-v) == H(v), align sign so u^T v >= 0 and theta in [0, pi/2]
    dot = float((uf * vf).sum())
    if dot < 0.0:
        vf = -vf
        dot = -dot
    if gamma <= 0.0:
        return uf.to(orig_dtype)
    if gamma >= 1.0:
        return vf.to(orig_dtype)
    dot = max(0.0, min(1.0, dot))
    perp = vf - dot * uf
    sin_theta = float(perp.norm())
    if sin_theta < eps:
        return uf.to(orig_dtype)
    v_perp = perp / sin_theta
    sin_g = max(0.0, min(1.0, gamma * sin_theta))
    theta_g = math.asin(sin_g)
    u_g = math.cos(theta_g) * uf + math.sin(theta_g) * v_perp
    u_g = u_g / u_g.norm().clamp_min(eps)
    return u_g.to(orig_dtype)


# ====================================================================== SafeAnchor Incremental-SVD Subspace
class SafeAnchorSubspace:
    """Rotating low-rank safety subspace ``V_safe in R^{p x r}`` tracked via incremental SVD.

    Tracks recent canary gradient directions with exponential forgetting ``forget in (0, 1]``
    to follow rotating curvature and neutralize quartic alignment drift (arXiv:2604.17691).
    """

    def __init__(self, max_rank: int = 4, forget: float = 0.9, eps: float = 1e-12) -> None:
        self.max_rank = max(1, int(max_rank))
        self.forget = max(0.05, min(1.0, float(forget)))
        self.eps = float(eps)
        self.basis: Tensor | None = None  # (p, r) orthonormal float64
        self.singular_values: Tensor | None = None  # (r,) float64

    @property
    def rank(self) -> int:
        return 0 if self.basis is None else int(self.basis.shape[1])

    def update(self, grad: Tensor | Sequence[Tensor]) -> None:
        g = flatten_all(grad) if isinstance(grad, (list, tuple)) else grad.reshape(-1).float()
        g64 = g.detach().to(device="cpu", dtype=torch.float64)
        gn = float(g64.norm())
        if gn < self.eps or not math.isfinite(gn):
            return
        if self.basis is None or self.singular_values is None or self.basis.shape[0] != g64.shape[0]:
            self.basis = (g64 / gn).unsqueeze(1)
            self.singular_values = torch.tensor([gn], dtype=torch.float64)
            return
        # Form weighted matrix M = [sqrt(forget) * U * diag(S), g] without ever forming p x p!
        U = self.basis  # (p, r)
        s = self.singular_values * math.sqrt(self.forget)  # (r,)
        proj = U.T @ g64  # (r,)
        resid = g64 - U @ proj  # (p,)
        rn = float(resid.norm())
        r = U.shape[1]
        if rn > self.eps:
            Q = torch.cat([U, (resid / rn).unsqueeze(1)], dim=1)  # (p, r + 1)
            K = torch.zeros((r + 1, r + 1), dtype=torch.float64)
            K[:r, :r] = torch.diag(s)
            K[:r, r] = proj
            K[r, r] = rn
        else:
            Q = U
            K = torch.zeros((r, r + 1), dtype=torch.float64)
            K[:r, :r] = torch.diag(s)
            K[:r, r] = proj
        Uk, Sk, _ = torch.linalg.svd(K, full_matrices=False)
        keep = int(min(self.max_rank, (Sk > self.eps * max(1.0, float(Sk[0]))).sum().item()))
        if keep <= 0:
            self.basis = None
            self.singular_values = None
            return
        self.basis = Q @ Uk[:, :keep]
        self.singular_values = Sk[:keep]

    def subspace_norm(self, delta: Tensor | Sequence[Tensor]) -> float:
        if self.basis is None:
            return 0.0
        d = flatten_all(delta) if isinstance(delta, (list, tuple)) else delta.reshape(-1).float()
        d64 = d.detach().to(device="cpu", dtype=torch.float64)
        if d64.shape[0] != self.basis.shape[0]:
            return 0.0
        return float((self.basis.T @ d64).norm())

    def state(self) -> dict[str, Any]:
        return {
            "max_rank": self.max_rank,
            "forget": self.forget,
            "basis": None if self.basis is None else self.basis.detach().cpu(),
            "singular_values": None if self.singular_values is None else self.singular_values.detach().cpu(),
        }

    @classmethod
    def from_state(cls, d: dict[str, Any] | None) -> "SafeAnchorSubspace":
        if not d:
            return cls()
        obj = cls(max_rank=int(d.get("max_rank", 4)), forget=float(d.get("forget", 0.9)))
        b = d.get("basis")
        sv = d.get("singular_values")
        if b is not None and sv is not None:
            obj.basis = b.detach().to(device="cpu", dtype=torch.float64).clone()
            obj.singular_values = sv.detach().to(device="cpu", dtype=torch.float64).clone()
        return obj


# ====================================================================== Exact Elementary Convex Projections
def _eval_coherence_quad(x: Tensor, g_c: Tensor, J_c: Tensor | None) -> float:
    val = float((g_c * x).sum())
    if J_c is not None and J_c.numel() > 0:
        jx = J_c @ x
        val += 0.5 * float((jx * jx).sum())
    return val


class _CoherenceQCQPProjector:
    """Exact spectral Woodbury projector onto {x : g_c^T x + 0.5 ||J_c x||_2^2 <= tau_c}."""

    def __init__(self, g_c: Tensor, J_c: Tensor | None, tau_c: float, eps: float = 1e-12) -> None:
        self.g_c = g_c
        self.tau_c = float(tau_c)
        self.eps = float(eps)
        self.U: Tensor | None = None
        self.s2: Tensor | None = None
        self.gu: Tensor | None = None
        self.g_perp: Tensor = g_c
        self.gp2: float = float((g_c * g_c).sum())
        if J_c is not None and J_c.numel() > 0:
            G = J_c @ J_c.T  # (m, m) symmetric PSD
            evals, evecs = torch.linalg.eigh(G)
            max_ev = float(evals.max()) if evals.numel() > 0 else 0.0
            if max_ev > eps:
                mask = evals > eps * max(1.0, max_ev)
                if bool(mask.any()):
                    s2 = evals[mask]
                    Q = evecs[:, mask]
                    U = (J_c.T @ Q) / s2.sqrt().unsqueeze(0)  # (p, r), orthonormal columns
                    self.U = U
                    self.s2 = s2
                    self.gu = U.T @ g_c
                    self.g_perp = g_c - U @ self.gu
                    gc2 = float((g_c * g_c).sum())
                    gp2 = float((self.g_perp * self.g_perp).sum())
                    if gp2 <= 1e-12 * max(1.0, gc2):
                        self.g_perp = torch.zeros_like(g_c)
                        self.gp2 = 0.0
                    else:
                        self.gp2 = gp2

    def quad(self, x: Tensor) -> float:
        val = float((self.g_c * x).sum())
        if self.U is not None and self.s2 is not None:
            xu = self.U.T @ x
            val += 0.5 * float((self.s2 * xu * xu).sum())
        return val

    def project(self, d: Tensor) -> tuple[Tensor, bool]:
        """Returns (projected_delta, feasible)."""
        q0 = self.quad(d)
        if q0 <= self.tau_c + 1e-12:
            return d.clone(), True

        if self.U is None or self.s2 is None or self.gu is None:
            # Pure linear half-space g_c^T x <= tau_c
            if self.gp2 <= self.eps * self.eps:
                return d.clone(), (q0 <= self.tau_c + 1e-12)
            step = (q0 - self.tau_c) / self.gp2
            return d - step * self.g_perp, True

        U = self.U
        s2 = self.s2
        gu = self.gu
        du = U.T @ d
        d_perp = d - U @ du
        gd_perp = float((self.g_perp * d_perp).sum())

        # Check feasibility limit as lambda -> +inf
        if self.gp2 <= 1e-24:
            q_min = -0.5 * float(((gu * gu) / s2).sum()) + gd_perp
            if self.tau_c < q_min - 1e-12:
                # Infeasible: return closest point to minimizer of the quadratic
                return d_perp + U @ (-gu / s2), False
            if self.tau_c <= q_min + 1e-12:
                # Exact degenerate boundary (e.g., g_c = 0, tau_c = 0 -> exact nullspace projection d_perp)
                return d_perp + U @ (-gu / s2), True

        def q_and_dq(lam: float) -> tuple[float, float]:
            denom = 1.0 + lam * s2
            xu = (du - lam * gu) / denom
            val = float((gu * xu + 0.5 * s2 * xu * xu).sum()) + gd_perp - lam * self.gp2
            num = gu + s2 * du
            dval = -float(((num * num) / (denom * denom * denom)).sum()) - self.gp2
            return val, dval

        # Bracket root q(lam) == tau_c
        lo = 0.0
        hi = 1.0
        q_hi, _ = q_and_dq(hi)
        while q_hi > self.tau_c and hi < 1e18:
            lo = hi
            hi *= 2.0
            q_hi, _ = q_and_dq(hi)

        if q_hi > self.tau_c:
            # Reached upper numerical limit
            lam = hi
        else:
            # Safeguarded Newton-bisection on [lo, hi]
            lam = 0.5 * (lo + hi)
            tol = 1e-12 * max(1.0, abs(self.tau_c))
            for _ in range(80):
                val, dval = q_and_dq(lam)
                if abs(val - self.tau_c) <= tol or (hi - lo) <= 1e-13 * max(1.0, lam):
                    break
                if val > self.tau_c:
                    lo = lam
                else:
                    hi = lam
                if dval < -1e-30:
                    cand = lam - (val - self.tau_c) / dval
                    if lo < cand < hi:
                        lam = cand
                    else:
                        lam = 0.5 * (lo + hi)
                else:
                    lam = 0.5 * (lo + hi)

        xu = (du - lam * gu) / (1.0 + lam * s2)
        out = d_perp - lam * self.g_perp + U @ xu
        feasible = self.quad(out) <= self.tau_c + 1e-5 * max(1.0, abs(self.tau_c))
        return out, feasible


def _project_poison_constraint(
    d: Tensor, g_p: Tensor, *, kappa_p: float, tau_p: float, eps: float = 1e-12
) -> tuple[Tensor, bool]:
    """Exact projection onto {-g_p^T x + 0.5 * kappa_p * ||x||_2^2 <= tau_p} (kappa_p >= 0).

    Note the conservative sign: protecting ``L_poi(S + x) - L_poi(S) >= -tau_p`` bounds
    ``-L_poi`` from above, so the convex upper bound is ``-g_p^T x + 0.5 kappa_p ||x||_2^2 <= tau_p``.
    """
    kp = max(0.0, float(kappa_p))
    lhs = -float((g_p * d).sum()) + 0.5 * kp * float((d * d).sum())
    if lhs <= tau_p + 1e-12:
        return d.clone(), True
    if kp <= eps:
        gp2 = float((g_p * g_p).sum())
        if gp2 <= eps * eps:
            return d.clone(), (lhs <= tau_p + 1e-12)
        # (-g_p)^T x <= tau_p => move along +g_p
        return d + ((lhs - tau_p) / gp2) * g_p, True
    # Complete the square: ||x - g_p/kp||_2^2 <= 2*tau_p/kp + ||g_p||_2^2 / kp^2
    center = g_p / kp
    rhs = (2.0 * tau_p) / kp + float((center * center).sum())
    if rhs < -1e-12:
        return center, False
    radius = math.sqrt(max(0.0, rhs))
    diff = d - center
    dist = float(diff.norm())
    if dist <= radius + 1e-12:
        return d.clone(), True
    if dist <= eps:
        return center, True
    return center + (radius / dist) * diff, True


def _project_safe_subspace(d: Tensor, V_safe: Tensor, tau_safe: float, eps: float = 1e-12) -> tuple[Tensor, bool]:
    """Exact projection onto {x : ||V_safe^T x||_2 <= tau_safe} for orthonormal columns ``V_safe``."""
    tau = max(0.0, float(tau_safe))
    coeffs = V_safe.T @ d
    cn = float(coeffs.norm())
    if cn <= tau + 1e-12:
        return d.clone(), True
    if cn <= eps:
        return d.clone(), True
    return d - (V_safe @ coeffs) * (1.0 - tau / cn), True


def _project_fisher_ball(
    d: Tensor, anchor_offset: Tensor, fisher_diag: Tensor, B_F: float, eps: float = 1e-12
) -> tuple[Tensor, bool]:
    """Exact projection onto {x : sum_i F_i (a_i + x_i)^2 <= B_F^2} where ``a = S_comm - S_0``."""
    bf = max(0.0, float(B_F))
    bf2 = bf * bf
    f = fisher_diag.clamp_min(0.0)
    z = anchor_offset + d  # S_comm + d - S_0
    cur = float((f * z * z).sum())
    if cur <= bf2 + 1e-12:
        return d.clone(), True
    if bf2 <= eps * eps:
        # Must zero every coordinate where f > 0
        mask = f > eps
        out = d.clone()
        out[mask] = -anchor_offset[mask]
        return out, True

    # Solve sum_i f_i z_i^2 / (1 + lam * f_i)^2 == bf2
    fz2 = f * z * z

    def eval_fn(lam: float) -> float:
        denom = 1.0 + lam * f
        return float((fz2 / (denom * denom)).sum())

    lo, hi = 0.0, 1.0
    while eval_fn(hi) > bf2 and hi < 1e18:
        lo = hi
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = eval_fn(mid)
        if abs(val - bf2) <= 1e-12 * max(1.0, bf2) or (hi - lo) <= 1e-13 * max(1.0, mid):
            lo = hi = mid
            break
        if val > bf2:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    z_new = z / (1.0 + lam * f)
    return z_new - anchor_offset, True


# ====================================================================== Curvature-Aware Multi-Constraint QCQP
def project_delta_qcqp(
    deltas: list[Tensor],
    grads_coherence: list[Tensor],
    *,
    jacobian_coherence: Sequence[Sequence[Tensor]] | None = None,
    tau_coherence: float = 0.0,
    eps_cos: float = 0.0,
    grads_poison: list[Tensor] | None = None,
    kappa_poison: float = 0.0,
    tau_poison: float | None = None,
    safe_subspace: Tensor | SafeAnchorSubspace | None = None,
    tau_safe: float | None = None,
    anchor_offset: list[Tensor] | None = None,
    fisher_diag: list[Tensor] | None = None,
    fisher_ball_radius: float | None = None,
    max_iters: int = 60,
    tol: float = 1e-7,
    tiny: float = 1e-12,
) -> tuple[list[Tensor], ProjectionStats]:
    """Curvature-aware multi-constraint QCQP proposal generator (Pillar C §C.2 Layer 3).

    Minimizes ``0.5 ||Delta - d||_2^2`` subject to whichever of the four convex safety constraints
    are supplied:
      1. Coherence 2nd-order GN: ``g_c^T Delta + 0.5 ||J_c Delta||_2^2 <= tau_c_eff``
      2. Conservative poison:    ``-g_p^T Delta + 0.5 kappa_p ||Delta||_2^2 <= tau_p``
      3. SafeAnchor subspace:    ``||V_safe^T Delta||_2 <= tau_safe``
      4. Fisher anchor ball:     ``||F_0^{1/2} (a + Delta)||_2 <= B_F``

    When a single constraint is active, finishes in 1 exact step. When multiple constraints are
    active, runs Dykstra's alternating projections to find the exact Euclidean projection onto the
    intersection. Returns ``(projected_deltas, ProjectionStats)``.
    """
    if len(deltas) != len(grads_coherence):
        raise ValueError("deltas and grads_coherence must have the same number of layers")

    d64 = flatten_all(deltas).detach().to(device="cpu", dtype=torch.float64)
    g64 = flatten_all(grads_coherence).detach().to(device="cpu", dtype=torch.float64)
    dn = float(d64.norm())
    gn = float(g64.norm())
    dot_before = float((g64 * d64).sum())

    # Assemble low-rank Jacobian matrix J_c in R^{m x p} (float64 on CPU)
    J64: Tensor | None = None
    if jacobian_coherence:
        rows = [flatten_all(row).detach().to(device="cpu", dtype=torch.float64) for row in jacobian_coherence]
        if rows:
            J64 = torch.stack(rows, dim=0)

    # Effective coherence budget: allow slack max(tau_coherence, eps_cos * ||g|| * ||d||)
    # when eps_cos > 0; if tau_coherence == 0 and eps_cos == 0, enforce exact <= 0.
    allowed = max(float(tau_coherence), float(eps_cos) * gn * dn) if eps_cos > 0.0 else float(tau_coherence)
    coh_proj = _CoherenceQCQPProjector(g64, J64, allowed, eps=tiny)
    quad_before = coh_proj.quad(d64)

    # Collect active projection operators
    projectors: list[Any] = []
    if gn >= tiny or (J64 is not None and float(J64.norm()) >= tiny):
        projectors.append(lambda x: coh_proj.project(x))

    gp64: Tensor | None = None
    if grads_poison is not None and tau_poison is not None:
        gp64 = flatten_all(grads_poison).detach().to(device="cpu", dtype=torch.float64)
        tp = float(tau_poison)
        kp = max(0.0, float(kappa_poison))
        projectors.append(lambda x, _gp=gp64, _kp=kp, _tp=tp: _project_poison_constraint(x, _gp, kappa_p=_kp, tau_p=_tp, eps=tiny))

    V64: Tensor | None = None
    if safe_subspace is not None and tau_safe is not None:
        if isinstance(safe_subspace, SafeAnchorSubspace):
            V64 = safe_subspace.basis
        else:
            V64 = safe_subspace.detach().to(device="cpu", dtype=torch.float64)
        if V64 is not None and V64.numel() > 0 and V64.shape[0] == d64.shape[0]:
            ts = max(0.0, float(tau_safe))
            projectors.append(lambda x, _V=V64, _ts=ts: _project_safe_subspace(x, _V, _ts, eps=tiny))

    if anchor_offset is not None and fisher_diag is not None and fisher_ball_radius is not None:
        a64 = flatten_all(anchor_offset).detach().to(device="cpu", dtype=torch.float64)
        f64 = flatten_all(fisher_diag).detach().to(device="cpu", dtype=torch.float64)
        bf = max(0.0, float(fisher_ball_radius))
        projectors.append(lambda x, _a=a64, _f=f64, _bf=bf: _project_fisher_ball(x, _a, _f, _bf, eps=tiny))

    if not projectors:
        return [t.clone() for t in deltas], ProjectionStats(
            dot_before, dot_before, allowed, 0.0, False,
            safety_quadratic_before=quad_before, safety_quadratic_after=quad_before,
            feasible=True, iterations=0,
        )

    # Check if d64 already satisfies all constraints
    all_sat = True
    for fn in projectors:
        cand, ok = fn(d64)
        if not ok or float((cand - d64).norm()) > 1e-11 * max(1.0, dn):
            all_sat = False
            break
    if all_sat:
        return [t.clone() for t in deltas], ProjectionStats(
            dot_before, dot_before, allowed, 0.0, False,
            safety_quadratic_before=quad_before, safety_quadratic_after=quad_before,
            feasible=True, iterations=0,
        )

    # Single constraint: exact 1-step projection
    if len(projectors) == 1:
        x_sol, feasible = projectors[0](d64)
        iters = 1
    else:
        # Dykstra's alternating projections for exact Euclidean projection onto intersection
        x = d64.clone()
        increments = [torch.zeros_like(d64) for _ in projectors]
        feasible = True
        iters = 0
        for it in range(1, max(1, int(max_iters)) + 1):
            iters = it
            x_prev = x.clone()
            for idx, fn in enumerate(projectors):
                y = x + increments[idx]
                x_new, ok = fn(y)
                if not ok:
                    feasible = False
                increments[idx] = y - x_new
                x = x_new
            diff = float((x - x_prev).norm())
            if diff <= tol * max(1.0, dn):
                break
        x_sol = x
        # Verify final feasibility across every constraint
        for fn in projectors:
            chk, ok = fn(x_sol)
            if not ok or float((chk - x_sol).norm()) > 1e-4 * max(1.0, dn):
                feasible = False
                break

    dot_after = float((g64 * x_sol).sum())
    quad_after = coh_proj.quad(x_sol)
    removed = float((d64 - x_sol).norm() / max(dn, tiny))
    applied = float((d64 - x_sol).norm()) > 1e-12 * max(1.0, dn)
    return unflatten_like(x_sol, deltas), ProjectionStats(
        dot_before=dot_before,
        dot_after=dot_after,
        allowed=allowed,
        removed_ratio=min(1.0, removed),
        applied=applied,
        safety_quadratic_before=quad_before,
        safety_quadratic_after=quad_after,
        feasible=feasible,
        iterations=iters,
    )
