"""Benchmark (a): State-Tracking Length Extrapolation (parity, mod3, S3).

Compares v1 FastWeightMemory (`rule="delta"`, beta in (0, 1), S0=0) vs
v2 FastWeightMemory (`rule="deltaproduct"`, m=2, endpoint-capable beta in [0, 2]
and alpha in [0, 1], coupled_iss, learned nonzero S0) on the exact Exp 1 / Job A
word problems from `experiments/exp1_eigen/tasks.py`.

Trains on lengths L in [8, 32] and evaluates length extrapolation at
L in {32, 64, 128, 256, 512, 1024} on fresh held-out sequences.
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

from experiments.exp1_eigen.tasks import TASKS, batch as task_batch
from plastic.config import ModelConfig
from plastic.model.memory import FastWeightMemory
from plastic.model.norm import RMSNorm
from plastic.model.state import SessionState


class MemoryOnlyBlock(nn.Module):
    """Single-mixer PlasticBlock isolating FastWeightMemory (matching Exp 1 protocol)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        D = cfg.d_model
        self.norm1 = RMSNorm(D)
        self.memory = FastWeightMemory(cfg)
        self.W_g = nn.Linear(D, D, bias=False)
        self.W_o = nn.Linear(D, D, bias=False)
        self.norm2 = RMSNorm(D)
        self.mlp = nn.Sequential(
            nn.Linear(D, cfg.mlp_mult * D),
            nn.GELU(),
            nn.Linear(cfg.mlp_mult * D, D),
        )
        for lin in (self.W_g, self.W_o, self.mlp[0], self.mlp[2]):
            nn.init.normal_(lin.weight, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def forward(self, x: Tensor, S0: Tensor) -> tuple[Tensor, Tensor]:
        u = self.norm1(x)
        m, S_new, _, _, _ = self.memory(u, S0, None, mode="chunk")
        x = x + self.W_o(m * F.silu(self.W_g(u)))
        x = x + self.mlp(self.norm2(x))
        return x, S_new


class StateTracker(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_in: int, n_out: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(vocab_in, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.05)
        self.blocks = nn.ModuleList([MemoryOnlyBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, n_out)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        B = tokens.shape[0]
        x = self.embed(tokens)
        st = SessionState.zeros(self.cfg, batch=B, device=tokens.device, dtype=x.dtype)
        for blk, lst in zip(self.blocks, st.layers):
            S0 = blk.memory.initial_state(B, device=tokens.device, dtype=x.dtype)
            x, _ = blk(x, lst.S if S0 is None else S0)
        return self.head(self.norm_f(x))


@torch.no_grad()
def eval_lengths(
    model: StateTracker,
    task: str,
    lengths: list[int],
    n_seqs: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model.eval()
    res: dict[str, float] = {}
    for L in lengths:
        g = torch.Generator().manual_seed(seed + 10000 + L)
        correct = 0
        total = 0
        bs = min(64, n_seqs)
        done = 0
        while done < n_seqs:
            cur = min(bs, n_seqs - done)
            toks, labels = task_batch(task, cur, L, g)
            toks, labels = toks.to(device), labels.to(device)
            logits = model(toks)
            preds = logits[:, 1:].argmax(dim=-1)
            targ = labels[:, 1:]
            correct += int((preds == targ).sum().item())
            total += int(targ.numel())
            done += cur
        res[str(L)] = round(correct / max(1, total), 5)
    return res


def train_arm(
    task: str,
    arm: str,
    seed: int,
    steps: int,
    batch_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    device: torch.device,
    eval_lens: list[int],
    eval_seqs: int,
) -> dict:
    torch.manual_seed(seed)
    spec = TASKS[task]
    if arm == "v1_delta":
        cfg = ModelConfig(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk=32,
            conv_kernel=1,
            rule="delta",
            beta_bias_init=0.0,
            alpha_bias_init=-4.0,
            learn_init_state=False,
        )
    elif arm == "v2_deltaproduct":
        cfg = ModelConfig(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk=32,
            conv_kernel=1,
            rule="deltaproduct",
            deltaproduct_m=2,
            deltaproduct_stability="coupled_iss",
            deltaproduct_alpha_bias_init=-2.0,
            deltaproduct_gate_tau=0.1,
            learn_init_state=True,
        )
    else:
        raise ValueError(arm)

    model = StateTracker(cfg, spec["vocab_in"], spec["n_out"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    g = torch.Generator().manual_seed(seed * 97 + 1)

    t0 = time.time()
    last_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        L = int(torch.randint(8, 33, (1,), generator=g).item())
        toks, labels = task_batch(task, batch_size, L, g)
        toks, labels = toks.to(device), labels.to(device)
        logits = model(toks)
        loss = F.cross_entropy(logits[:, 1:].reshape(-1, spec["n_out"]), labels[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
        if step % 300 == 0 and last_loss < 1e-4:
            # Check L=32 validation early stop once perfectly converged
            acc32 = eval_lengths(model, task, [32], 128, device, seed + 555)["32"]
            if acc32 >= 0.9999 and step >= 600:
                break

    elapsed = round(time.time() - t0, 2)
    accs = eval_lengths(model, task, eval_lens, eval_seqs, device, seed)
    return {
        "task": task,
        "arm": arm,
        "seed": seed,
        "steps_run": step,
        "final_loss": round(last_loss, 6),
        "elapsed_s": elapsed,
        "acc_by_length": accs,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="parity,mod3,s3")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--eval-seqs", type=int, default=256)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "state_tracking.json"))
    args = p.parse_args()

    device = torch.device(args.device)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    eval_lens = [32, 64, 128, 256, 512, 1024]

    runs = []
    for task in tasks:
        n_layers = 3 if task == "s3" else 2
        for arm in ("v1_delta", "v2_deltaproduct"):
            for seed in seeds:
                r = train_arm(
                    task=task,
                    arm=arm,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    n_layers=n_layers,
                    device=device,
                    eval_lens=eval_lens,
                    eval_seqs=args.eval_seqs,
                )
                runs.append(r)
                print(
                    f"[{task:6s} | {arm:15s} | s{seed}] steps={r['steps_run']:4d} "
                    f"loss={r['final_loss']:.4f} L32={r['acc_by_length']['32']:.4f} "
                    f"L128={r['acc_by_length']['128']:.4f} L512={r['acc_by_length']['512']:.4f} "
                    f"L1024={r['acc_by_length']['1024']:.4f} ({r['elapsed_s']}s)",
                    flush=True,
                )

    # Aggregate mean/max across seeds
    summary: dict[str, dict] = {}
    for task in tasks:
        summary[task] = {}
        for arm in ("v1_delta", "v2_deltaproduct"):
            sub = [r for r in runs if r["task"] == task and r["arm"] == arm]
            summary[task][arm] = {
                str(L): round(sum(r["acc_by_length"][str(L)] for r in sub) / len(sub), 5)
                for L in eval_lens
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {"device": str(device), "eval_lengths": eval_lens, "eval_seqs": args.eval_seqs, "summary": summary, "runs": runs}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
