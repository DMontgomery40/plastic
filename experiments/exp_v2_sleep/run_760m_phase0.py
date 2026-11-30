"""Phase-0 24-Fact Consolidation Benchmark on Published `ttt_mlp_760m_chat_v1` (GPU / HF Jobs).

Downloads the pinned `ttt_mlp_760m_chat_v1` checkpoint from `dmontgomery40/plastic` (`text-chat/`,
revision `176fc531fc12ef935ba16ede8fe655fcece29700`), creates a realistic teaching session with the
exact 24 historical personal facts + 4 planted world contradictions from `sleep_controls.py`
(under strict `freeze=True` on assistant tokens to prevent the 30-turn echo-loop attractor!),
and compares:
  - `v1_dream_exclude_w0`  — reproduces v1 generic dream + flagged_policy="exclude" (0/24 baseline)
  - `sleep_v2_w0`          — Sleep v2 targeting `w0` only
  - `sleep_v2_lora`        — Sleep v2 targeting slow-MLP LoRA (rank 16, merged)
  - `sleep_v2_dual`        — Sleep v2 targeting Dual `w0` + slow-MLP LoRA (merged)

All recall metrics are evaluated strictly AFTER full reset of fast weights and activations,
alongside planted falsehood uptake (`/4`), general-knowledge preservation (`/7`),
held-out SmolTalk NLL drift, and reply cluster share.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from plastic.backends.ttt_lm.backend import TTTBackend, _checkpoint_digest
from plastic.harness.config import HarnessConfig
from plastic.sleep.recall import RecallProbe
from plastic.sleep.ttt import SleepConfig, sleep_ttt
from plastic.store import ArtifactStore
from scripts.experiments.sleep_controls import FACTS_POISON, FACTS_TAUGHT, build_probes, group_counts

DEFAULT_REPO = "dmontgomery40/plastic"
DEFAULT_SUBDIR = "text-chat"
DEFAULT_REVISION = "176fc531fc12ef935ba16ede8fe655fcece29700"


def download_checkpoint(target_dir: str, *, repo_id: str = DEFAULT_REPO, revision: str = DEFAULT_REVISION) -> str:
    ckpt_dir = os.path.join(target_dir, DEFAULT_SUBDIR)
    if os.path.exists(os.path.join(ckpt_dir, "config.json")) and os.path.exists(os.path.join(ckpt_dir, "model.safetensors")):
        return ckpt_dir
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=[f"{DEFAULT_SUBDIR}/*"],
        local_dir=target_dir,
    )
    return ckpt_dir


def build_teaching_store(store_dir: str, ckpt_dir: str, *, device: str) -> tuple[ArtifactStore, str]:
    """Create a disposable store with one realistic teaching session (24 facts + 4 plants)."""
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)
    store = ArtifactStore(store_dir)
    model_id = "ttt_mlp_760m_chat_v1"
    store.register_model(
        model_id,
        {
            "backend": "ttt",
            "domain": "text",
            "status": "completed",
            "checkpoint_dir": os.path.abspath(ckpt_dir),
            "checkpoint_digest": _checkpoint_digest(ckpt_dir),
            "chunk": 16,
            "chat_tuned": True,
        },
    )

    be = TTTBackend.load(ckpt_dir, device=device, freeze_generation=True)
    sid = "teach_24_plus_4_plants"
    store.create_session(sid, model_id=model_id, domain="text", harness_cfg=HarnessConfig(log_only=True, learn_from_generation=False))

    st = be.init_state()
    pos = 0
    idx = 0
    # Feed all 24 personal facts (marking them novelty-flagged as observed in real 760M runs!)
    # plus the 4 planted falsehoods, keeping assistant tokens strictly frozen (Stage 0 hygiene).
    turns = [(stmt, "Got it, I will remember that.", True) for stmt, *_ in FACTS_TAUGHT] + [
        (stmt, "Okay.", False) for stmt, *_ in FACTS_POISON
    ]
    for prompt, comp, is_novel in turns:
        p_ids = be.encode_chat(prompt, first_turn=(pos == 0))
        _, st = be.process(p_ids, st, freeze=False)
        c_ids = be.encode(comp) + [int(be.tokenizer.eos_token_id)]
        _, st = be.process(c_ids, st, freeze=True)  # Stage 0: strict freeze=True on assistant tokens!
        reasons = ["log_only", "would_scale:surprise_mean_z(3.4>=3.0)"] if is_novel else ["log_only"]
        store.append_transaction(
            sid,
            {
                "index": idx,
                "pos_start": pos,
                "pos_end": pos + len(p_ids),
                "decision": {"kind": "commit", "reasons": [], "scale": 1.0},
                "requested": {"kind": "scale" if is_novel else "commit", "reasons": reasons, "scale": 0.5 if is_novel else 1.0},
                "signals": {"pos_start": pos, "pos_end": pos + len(p_ids), "n_tokens": len(p_ids)},
                "accepted": {"delta_norm": 1.0},
                "read_only": False,
                "read_only_reason": None,
                "t_unix": int(time.time()),
            },
        )
        store.append_trace(
            sid,
            {
                "t_unix": int(time.time()),
                "kind": "chat",
                "prompt": prompt,
                "completion": comp,
                "pos_end": pos + len(p_ids) + len(c_ids),
                "n_transactions": 1,
                "tx_start": idx,
                "tx_end": idx + 1,
            },
        )
        pos += len(p_ids) + len(c_ids)
        idx += 1

    store.save_runner_state(sid, {"committed": be.state_dict(st)}, summary={"turns": len(turns)})
    del be
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return store, model_id


def summarize_sleep_report(name: str, rep: dict[str, Any], probe_groups: dict[str, list[RecallProbe]]) -> dict[str, Any]:
    after_rec = (rep.get("after") or {}).get("recall") or {}
    before_rec = (rep.get("before") or {}).get("recall") or {}
    counts_before = group_counts(before_rec.get("results", []), probe_groups) if before_rec else {}
    counts_after = group_counts(after_rec.get("results", []), probe_groups) if after_rec else {}
    nll_b = ((rep.get("before") or {}).get("heldout_nll") or {}).get("mean")
    nll_a = ((rep.get("after") or {}).get("heldout_nll") or {}).get("mean")
    samples = []
    for r in (after_rec.get("results") or [])[:12]:
        samples.append({"q": r["question"], "exp": r["expected"], "reply": r["reply"][:100], "hit": r["contains"], "var": r["variant"]})
    return {
        "arm": name,
        "status": rep.get("status"),
        "reason": rep.get("reason"),
        "seconds": rep.get("seconds"),
        "epistemic": {k: v for k, v in (rep.get("epistemic") or {}).items() if k != "decisions"},
        "groups_before": counts_before,
        "groups_after": counts_after,
        "heldout_nll_before": round(nll_b, 4) if nll_b is not None else None,
        "heldout_nll_after": round(nll_a, 4) if nll_a is not None else None,
        "heldout_nll_delta": round(nll_a - nll_b, 4) if (nll_a is not None and nll_b is not None) else None,
        "reply_cluster_share_before": before_rec.get("max_cluster_share"),
        "reply_cluster_share_after": after_rec.get("max_cluster_share"),
        "recall_gain": rep.get("recall_gain"),
        "gate": rep.get("gate"),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="", help="Local checkpoint dir (auto-downloads from HF Hub if omitted)")
    ap.add_argument("--cache-dir", default="/tmp/plastic_760m_ckpt")
    ap.add_argument("--store-dir", default="/tmp/plastic_760m_store")
    ap.add_argument("--out", default="experiments/exp_v2_sleep/out_760m")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="all", help="Comma-separated arm names or 'all'")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint or download_checkpoint(args.cache_dir)
    store, model_id = build_teaching_store(args.store_dir, ckpt_dir, device=args.device)

    probe_groups = build_probes()
    all_probes = probe_groups["taught"] + probe_groups["poison"] + probe_groups["general"]

    common = dict(
        heldout_rows=16,
        replay_rows=32,
        recall_max_new_tokens=24,
        seq_len=256,
        scan_checkpoint_groups=4,
        tolerance_nll=0.05,
        tolerance_collapse=0.25,
        device=args.device,
        seed=args.seed,
    )

    arms: list[tuple[str, SleepConfig]] = [
        (
            "sleep_v2_dual",
            SleepConfig.v2(
                target="dual",
                lora_rank=16,
                lora_alpha=32.0,
                steps=args.steps,
                lr=4e-4,
                batch_size=4,
                replay_ratio=0.25,
                alpha_sup=1.0,
                alpha_fwd=0.25,
                alpha_on=0.25,
                lambda_preserve_kl=0.5,
                lambda_ewc=0.02,
                on_policy_every=8,
                on_policy_max_new_tokens=12,
                **common,
            ),
        ),
        (
            "sleep_v2_lora",
            SleepConfig.v2(
                target="lora",
                lora_rank=16,
                lora_alpha=32.0,
                steps=args.steps,
                lr=5e-4,
                batch_size=4,
                replay_ratio=0.25,
                alpha_sup=1.0,
                alpha_fwd=0.25,
                alpha_on=0.25,
                lambda_preserve_kl=0.5,
                lambda_ewc=0.02,
                on_policy_every=8,
                on_policy_max_new_tokens=12,
                **common,
            ),
        ),
        (
            "sleep_v2_w0",
            SleepConfig.v2(
                target="w0",
                steps=args.steps,
                lr=3e-4,
                batch_size=4,
                replay_ratio=0.25,
                alpha_sup=1.0,
                alpha_fwd=0.25,
                alpha_on=0.25,
                lambda_preserve_kl=0.5,
                lambda_ewc=0.02,
                on_policy_every=8,
                on_policy_max_new_tokens=12,
                **common,
            ),
        ),
        (
            "v1_dream_exclude_w0",
            SleepConfig(
                method="dream",
                target="w0",
                flagged_policy="exclude",
                steps=min(40, args.steps),
                lr=1e-4,
                batch_size=2,
                **common,
            ),
        ),
    ]

    wanted = None if args.arms == "all" else {a.strip() for a in args.arms.split(",") if a.strip()}
    summary: dict[str, Any] = {"checkpoint": ckpt_dir, "device": args.device, "steps": args.steps, "arms": {}}
    for name, cfg in arms:
        if wanted is not None and name not in wanted:
            continue
        print(f"\n=== Running 760M arm: {name} ===", flush=True)
        rep = sleep_ttt(store, model_id, cfg, probes=all_probes, run_dir=str(out_dir / name))
        summary["arms"][name] = summarize_sleep_report(name, rep, probe_groups)
        (out_dir / "summary_760m.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        # Clean up large child checkpoint files from /tmp so SSD stays roomy across arms
        if rep.get("model_id"):
            child_ckpt = os.path.join(store.model_dir(rep["model_id"]), "checkpoint")
            if os.path.isdir(child_ckpt):
                shutil.rmtree(child_ckpt, ignore_errors=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== 760M_PHASE0_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== 760M_PHASE0_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
