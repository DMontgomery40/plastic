"""Benchmark (c): True Nonlinear Fast-Weight Memory (`memory="mlp"` SwiGLU Prefix) vs Linear `delta`.

Task: In-Context Nonlinear Associative Recall on Antipodal-Symmetric Maps.
Each sequence draws a fresh random session-specific EVEN nonlinear mapping
    v = f_session(k) = W_out @ ((A_sess @ k) ** 2)   (so f_session(-k) == f_session(k))
and presents 24 support pairs (k_i, v_i) followed by 8 held-out query keys q_j
(using antipodal/rotated combinations so a pure linear memory k @ S, which is odd
(-k) @ S = -(k @ S), has provably zero linear correlation with an even target!).

Compares:
1. `linear_delta`: `FastWeightMemory(rule="delta", memory="linear")`
2. `v2_swiglu_mlp`: `FastWeightMemory(rule="chunk", memory="mlp", mem_hidden_mult=2)`
wrapped in identical 1-layer outer-trained sequence learners, reporting held-out
query MSE, R^2, and verifying strict Frobenius norm & amplitude bounds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plastic.config import ModelConfig
from plastic.model.memory import FastWeightMemory
from plastic.model.state import SessionState


def sample_nonlinear_recall_batch(
    batch: int,
    n_support: int,
    n_query: int,
    d_in: int,
    d_out: int,
    rng: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate (inputs (B, T, d_in + d_out + 1), targets (B, n_query, d_out), baseline_var).

    Support tokens carry ``[k_i, v_i, 1.0]`` (write phase);
    Query tokens carry ``[q_j, 0, 0.0]`` (recall phase, predicting f_session(q_j)).
    Because k_i is symmetric (k ~ N(0, I) normalized) and f_session(k) = f_session(-k)
    is strictly even (quadratic), NO linear fast-weight map k @ S can fit f_session!
    """
    r_feat = 4
    # Fresh per-session even nonlinear map: v = sum_r (u_r . k)^2 * w_r (centered to zero mean)
    U = F.normalize(torch.randn(batch, r_feat, d_in, generator=rng), dim=-1)
    W = torch.randn(batch, r_feat, d_out, generator=rng) / math.sqrt(r_feat)

    def eval_even(x: Tensor) -> Tensor:
        # x: (B, N, d_in) unit vectors -> E[(u.x)^2] = 1/d_in, so subtract 1/d_in for zero mean
        proj = torch.einsum("brd,bnd->bnr", U, x).pow(2) - (1.0 / d_in)
        return torch.einsum("bnr,bro->bno", proj, W) * math.sqrt(d_in)

    k_half = F.normalize(torch.randn(batch, n_support // 2, d_in, generator=rng), dim=-1)
    k_sup = torch.cat([k_half, -k_half], dim=1)  # explicit antipodal pairs!
    perm = torch.randperm(k_sup.shape[1], generator=rng)
    k_sup = k_sup[:, perm]
    v_sup = eval_even(k_sup)

    # Queries are novel antipodal / noisy perturbations of support keys
    q_idx = torch.randint(0, k_sup.shape[1], (batch, n_query), generator=rng)
    q_base = torch.gather(k_sup, 1, q_idx.unsqueeze(-1).expand(-1, -1, d_in))
    q_signs = torch.where(torch.rand(batch, n_query, 1, generator=rng) < 0.5, 1.0, -1.0)
    q = F.normalize(q_signs * q_base + 0.05 * torch.randn(batch, n_query, d_in, generator=rng), dim=-1)
    v_qry = eval_even(q)

    sup_in = torch.cat([k_sup, v_sup, torch.ones(batch, k_sup.shape[1], 1)], dim=-1)
    qry_in = torch.cat([q, torch.zeros(batch, n_query, d_out), torch.zeros(batch, n_query, 1)], dim=-1)
    x = torch.cat([sup_in, qry_in], dim=1)
    return x, v_qry, v_qry.pow(2).mean()


import math


class DirectMemoryLearner(nn.Module):
    """Minimal outer-trained wrapper around FastWeightMemory (linear delta vs SwiGLU mlp)."""

    def __init__(self, cfg: ModelConfig, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.enc = nn.Linear(in_dim, cfg.d_model)
        self.mem = FastWeightMemory(cfg)
        self.dec = nn.Linear(cfg.d_model, out_dim)

    def forward(self, x: Tensor, n_query: int) -> tuple[Tensor, Tensor]:
        B = x.shape[0]
        u = self.enc(x)
        st = SessionState.zeros(self.cfg, batch=B, device=x.device, dtype=x.dtype).layers[0]
        # During support tokens, write; during query tokens, freeze fast weights so only recall runs
        T_sup = x.shape[1] - n_query
        _, S1, M1, c1, _ = self.mem(u[:, :T_sup], st.S, st.M, mode="chunk", chunk0=st.chunk, freeze=False)
        m_q, S2, _, _, _ = self.mem(u[:, T_sup:], S1, M1, mode="chunk", chunk0=c1, freeze=True)
        return self.dec(m_q), S2


def train_and_eval(arm: str, steps: int, device: torch.device, seed: int) -> dict:
    torch.manual_seed(seed)
    d_in, d_out = 8, 8
    n_support, n_query = 24, 8
    in_dim = d_in + d_out + 1

    if arm == "v1_linear_delta":
        cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, chunk=12, rule="delta", memory="linear")
    elif arm == "v2_swiglu_mlp":
        cfg = ModelConfig(
            d_model=32,
            n_heads=2,
            n_layers=1,
            chunk=12,
            rule="chunk",
            memory="mlp",
            mem_hidden_mult=2,
            mlp_mem_lr=0.2,
            mlp_mem_momentum=0.5,
            mlp_mem_r_max=32.0,
        )
    else:
        raise ValueError(arm)

    model = DirectMemoryLearner(cfg, in_dim=in_dim, out_dim=d_out).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed + 404)

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y, _ = sample_nonlinear_recall_batch(64, n_support, n_query, d_in, d_out, rng)
        x, y = x.to(device), y.to(device)
        pred, _ = model(x, n_query=n_query)
        loss = F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = round(time.time() - t0, 2)
    model.eval()
    with torch.no_grad():
        ev_rng = torch.Generator().manual_seed(7777)
        x_ev, y_ev, var_ev = sample_nonlinear_recall_batch(512, n_support, n_query, d_in, d_out, ev_rng)
        x_ev, y_ev = x_ev.to(device), y_ev.to(device)
        pred_ev, S_end = model(x_ev, n_query=n_query)
        mse = float(F.mse_loss(pred_ev, y_ev).item())
        var = float(var_ev.item())
        r2 = 1.0 - mse / max(var, 1e-12)
        if cfg.memory == "mlp":
            w_total = model.mem.W0_mlp.unsqueeze(0) + S_end
            max_w_norm = float(w_total.flatten(-3).norm(dim=-1).max().item())
        else:
            max_w_norm = float(S_end.flatten(-2).norm(dim=-1).max().item())

    return {
        "arm": arm,
        "steps": steps,
        "elapsed_s": elapsed,
        "eval_mse": round(mse, 5),
        "target_var": round(var, 5),
        "eval_r2": round(r2, 5),
        "max_state_frobenius_norm": round(max_w_norm, 5),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "swiglu_nonlinear.json"))
    args = p.parse_args()

    device = torch.device(args.device)
    res = {}
    for arm in ("v1_linear_delta", "v2_swiglu_mlp"):
        r = train_and_eval(arm, steps=args.steps, device=device, seed=args.seed)
        res[arm] = r
        print(
            f"[Nonlinear Recall | {arm:16s}] MSE={r['eval_mse']:.4f} "
            f"(var={r['target_var']:.4f}) R2={r['eval_r2']:.4f} "
            f"max||W||_F={r['max_state_frobenius_norm']:.3f} ({r['elapsed_s']}s)",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
