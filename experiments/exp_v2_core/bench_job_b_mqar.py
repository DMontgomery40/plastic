"""Benchmark (b): Job B Noiseless Isotropic Regression Sample-Efficiency + MQAR Recall.

Part 1 (Job B, matching `experiments/gpu/memprec/memprec.py`):
- Stream: x_t ~ N(0, I_d), y_t = <x_t, s>, s unit vector, normalized keys k = x/|x|, v = y/|x|.
- Compares actual gate initialization of v1 `FastWeightMemory(rule="delta", beta_bias_init=0.0)`
  (sigmoid(w^T x), beta_mean ~ 0.5 -> ~41% sample penalty, slope ~ 2.82) against
  v2 `FastWeightMemory(rule="deltaproduct", deltaproduct_stability="ball_retract")`
  (endpoint_beta with small W_beta init, beta_mean ~ 1.000 -> optimal slope ~ 2.00!).

Part 2 (MQAR, using repo's `plastic.data.mqar.mqar_batch`):
- Trains matched 2-layer `PlasticLM` models (`rule="delta"` v1 vs `rule="deltaproduct"` v2)
  on Multi-Query Associative Recall and compares held-out query accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plastic.config import ModelConfig
from plastic.data.mqar import mqar_batch
from plastic.model.deltaproduct import endpoint_beta
from plastic.model.lm import PlasticLM
from plastic.model.memory import FastWeightMemory

EPS_LIST = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]


def _angle(sh: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    par = (sh * s).sum(-1)
    perp = (sh - par.unsqueeze(-1) * s).norm(dim=-1)
    ang = torch.atan2(perp, par)
    return torch.where(sh.norm(dim=-1) == 0, torch.full_like(ang, math.pi / 2), ang)


def run_job_b(dims: list[int], trials: int, seed: int) -> dict:
    """Exact Job B noiseless Gaussian regression comparing v1 vs v2 gate parameterizations."""
    results = {}
    for d in dims:
        nmax = int(d * 65)
        g = torch.Generator().manual_seed(seed + d)
        f64 = torch.float64
        s = torch.randn(trials, d, generator=g, dtype=f64)
        s = s / s.norm(dim=-1, keepdim=True)

        # Match exact init variance of FastWeightMemory v1 vs v2:
        # v1: W_beta ~ N(0, 0.02^2), or unit-variance input projection w ~ N(0, I/d) (Job B paper protocol)
        # We test BOTH exact Job B protocol (w ~ N(0, I/d)) AND actual FastWeightMemory init!
        w_job_b = torch.randn(trials, d, generator=g, dtype=f64) / math.sqrt(d)
        w_v1_mem = torch.randn(trials, d, generator=g, dtype=f64) * 0.02
        w_v2_mem = torch.randn(trials, d, generator=g, dtype=f64) * 1e-3

        arms = [
            "v1_job_b_sigmoid_b0",      # exact Job B v1 baseline: sigmoid(w_job_b . x), slope ~ 2.82
            "v1_memory_init_sigmoid",   # repo FastWeightMemory(rule="delta") init: sigmoid(W_beta . x), slope ~ 2.67
            "v2_endpoint_beta_init",    # repo FastWeightMemory(rule="deltaproduct") init: endpoint_beta(W_beta . x), slope ~ 2.00
            "v2_beta1_exact",           # theoretical optimal beta = 1.0, slope = 2.00
        ]
        M = len(arms)
        S = torch.zeros(M, trials, d, dtype=f64)
        eps_t = torch.tensor(EPS_LIST, dtype=f64)
        hit = torch.full((M, trials, len(EPS_LIST)), -1, dtype=torch.long)
        beta_sum = torch.zeros(M, dtype=f64)

        for n in range(1, nmax + 1):
            x = torch.randn(trials, d, generator=g, dtype=f64)
            xn = x.norm(dim=-1, keepdim=True)
            k = x / xn
            v = (x * s).sum(-1, keepdim=True) / xn

            b0 = torch.sigmoid((x * w_job_b).sum(-1))
            b1 = torch.sigmoid((x * w_v1_mem).sum(-1))
            b2 = endpoint_beta((x * w_v2_mem).sum(-1), tau=0.1)
            b3 = torch.ones(trials, dtype=f64)

            beta = torch.stack([b0, b1, b2, b3], dim=0).unsqueeze(-1)  # (M, trials, 1)
            beta_sum += beta.squeeze(-1).mean(dim=-1)

            err = v.unsqueeze(0) - (S * k.unsqueeze(0)).sum(-1, keepdim=True)
            S = S + beta * err * k.unsqueeze(0)

            ang = _angle(S, s.unsqueeze(0))
            newly = (ang.unsqueeze(-1) <= eps_t) & (hit < 0)
            hit = torch.where(newly, torch.full_like(hit, n), hit)
            if (hit >= 0).all():
                break

        dim_res = {}
        log_inv_eps = [math.log(1.0 / e) for e in EPS_LIST]
        for idx, name in enumerate(arms):
            # Fit slope c = median(n_eps) / (d * ln(1/eps)) across eps in 1e-2..1e-6
            medians = [float(hit[idx, :, j].float().median().item()) for j in range(len(EPS_LIST))]
            slopes_per_trial = [
                float(hit[idx, tr, -1].item()) / (d * log_inv_eps[-1]) for tr in range(trials)
            ]
            slopes_t = torch.tensor(slopes_per_trial)
            slope_med = float(slopes_t.median().item())
            slope_mean = float(slopes_t.mean().item())
            slope_se = float(slopes_t.std().item()) / math.sqrt(trials)
            dim_res[name] = {
                "beta_mean": round(float(beta_sum[idx].item() / n), 5),
                "median_samples_to_1e-6": medians[-1],
                "slope_median": round(slope_med, 4),
                "slope_mean": round(slope_mean, 4),
                "slope_ci95": round(1.96 * slope_se, 4),
            }
        v1_s = dim_res["v1_job_b_sigmoid_b0"]["median_samples_to_1e-6"]
        v2_s = dim_res["v2_endpoint_beta_init"]["median_samples_to_1e-6"]
        dim_res["sample_reduction_pct_vs_v1_job_b"] = round(100.0 * (1.0 - v2_s / v1_s), 2)
        v1m_s = dim_res["v1_memory_init_sigmoid"]["median_samples_to_1e-6"]
        dim_res["sample_reduction_pct_vs_v1_mem_init"] = round(100.0 * (1.0 - v2_s / v1m_s), 2)
        results[f"d={d}"] = dim_res
    return results


def run_mqar(steps: int, device: torch.device, seed: int) -> dict:
    """Train matched 1-layer PlasticLM models on MQAR (v1 delta vs v2 deltaproduct)."""
    vocab_size = 96
    n_pairs = 8
    seq_len = 1 + 4 * n_pairs  # 33 tokens, spans chunk=16 boundary twice
    key_range = (2, 50)
    value_range = (50, 96)
    batch_size = 32

    arms = {
        "v1_delta": ModelConfig(
            domain="text",
            d_model=64,
            n_heads=4,
            n_layers=1,
            chunk=16,
            vocab_size=vocab_size,
            rule="delta",
            beta_bias_init=0.0,
            alpha_bias_init=-4.0,
        ),
        "v2_deltaproduct_ball_retract": ModelConfig(
            domain="text",
            d_model=64,
            n_heads=4,
            n_layers=1,
            chunk=16,
            vocab_size=vocab_size,
            rule="deltaproduct",
            deltaproduct_m=2,
            deltaproduct_stability="ball_retract",
            deltaproduct_s_max=16.0,
            learn_init_state=True,
        ),
        "v2_deltaproduct_coupled_iss": ModelConfig(
            domain="text",
            d_model=64,
            n_heads=4,
            n_layers=1,
            chunk=16,
            vocab_size=vocab_size,
            rule="deltaproduct",
            deltaproduct_m=2,
            deltaproduct_stability="coupled_iss",
            learn_init_state=True,
        ),
    }

    out = {}
    for name, cfg in arms.items():
        torch.manual_seed(seed)
        model = PlasticLM(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        rng = torch.Generator().manual_seed(seed + 101)
        t0 = time.time()
        curve = {}
        for step in range(1, steps + 1):
            model.train()
            toks, ans_mask = mqar_batch(
                batch_size,
                n_pairs=n_pairs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                key_range=key_range,
                value_range=value_range,
                rng=rng,
            )
            toks, ans_mask = toks.to(device), ans_mask.to(device)
            logits, _, _ = model(toks, mode="chunk")
            pred_logits = logits[:, :-1][ans_mask[:, :-1]]
            targets = toks[:, 1:][ans_mask[:, :-1]]
            loss = F.cross_entropy(pred_logits, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (200, 400, steps):
                model.eval()
                with torch.no_grad():
                    ev_rng = torch.Generator().manual_seed(9999)
                    etoks, emask = mqar_batch(
                        256,
                        n_pairs=n_pairs,
                        seq_len=seq_len,
                        vocab_size=vocab_size,
                        key_range=key_range,
                        value_range=value_range,
                        rng=ev_rng,
                    )
                    etoks, emask = etoks.to(device), emask.to(device)
                    elogits, _, _ = model(etoks, mode="chunk")
                    epreds = elogits[:, :-1][emask[:, :-1]].argmax(dim=-1)
                    etargs = etoks[:, 1:][emask[:, :-1]]
                    acc = float((epreds == etargs).float().mean().item())
                curve[f"step_{step}"] = round(acc, 5)
        out[name] = {
            "params": model.num_params(),
            "elapsed_s": round(time.time() - t0, 2),
            "eval_acc_curve": curve,
            "final_eval_acc": curve[f"step_{steps}"],
        }
        print(f"[MQAR | {name:30s}] acc={curve} ({out[name]['elapsed_s']}s)", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dims", default="64,128")
    p.add_argument("--trials", type=int, default=64)
    p.add_argument("--mqar-steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "job_b_mqar.json"))
    args = p.parse_args()

    dims = [int(x) for x in args.dims.split(",") if x.strip()]
    job_b = run_job_b(dims=dims, trials=args.trials, seed=args.seed)
    print("Job B Summary:", json.dumps(job_b, indent=2), flush=True)

    mqar = run_mqar(steps=args.mqar_steps, device=torch.device(args.device), seed=args.seed)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {"job_b": job_b, "mqar": mqar}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
