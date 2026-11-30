# Current research status

Updated 30 November 2026. This page describes active work across the **Plastic v2**
release. Dated September 2026 reports remain archived as baseline evidence and are clearly
separated from v2 results.

Live surfaces:
[**`plastic.dtmont.com`**](https://plastic.dtmont.com) ·
[GitHub](https://github.com/DMontgomery40/plastic) ·
[Hugging Face Models](https://huggingface.co/dmontgomery40/plastic) ·
[Hugging Face Space](https://huggingface.co/spaces/dmontgomery40/plastic)

For reproduction commands and checkpoints, see [Contributing to the research](contributing-research.md)
and [Checkpoints](../checkpoints.md). V2 experiment artifacts live in
[`experiments/exp_v2_core/`](../../experiments/exp_v2_core/),
[`experiments/exp_v2_sleep/REPORT.md`](../../experiments/exp_v2_sleep/REPORT.md), and
[`experiments/exp_v2_harness/REPORT.md`](../../experiments/exp_v2_harness/REPORT.md).

---

## Plastic v2 Milestone Status (30 November 2026)

All three architectural pillars of `plastic` v2 are implemented, unit- and property-tested,
and backed by initial v1-vs-v2 empirical benchmarks; full multi-seed confirmatory suites
remain open.

### Pillar A — Fast-Weight Core v2 (`deltaproduct` + norm-bounded per-prefix `swiglu` `memory="mlp"`)

- **Implemented:** [`plastic/model/deltaproduct.py`](../../plastic/model/deltaproduct.py),
  [`plastic/model/swiglu_memory.py`](../../plastic/model/swiglu_memory.py),
  [`plastic/model/memory.py`](../../plastic/model/memory.py), verified by
  [`tests/test_memory_v2.py`](../../tests/test_memory_v2.py).
- **Mechanisms, prior art & invariants:**
  - Endpoint-capable rank-2 Householder DeltaProduct ($\beta_{t,r} \in [0, 2]$, $\alpha_t \in [\alpha_{\min}, 1]$)
    with decoupled **uniform boundedness** (`stability_mode="coupled_iss"`, $\gamma_{t,r} \le \min(1 - \lvert 1 - \beta_{t,r}\rvert, 1 - \alpha_{t,r})$
    proving $\lVert S_t \rVert_F \le \max(\lVert S_0 \rVert_F, R)$ unconditionally —
    trading stopping writes at $\alpha=1$ for a length-independent constant bound alongside
    exact reflections, in contrast to `Stable Gated DeltaNet-2` (`arXiv:2611.34051`, $O(\sqrt{T})$
    bound); not Sontag ISS since $\alpha=1, \gamma=0$ deliberately preserves $S_0$), plus
    `ball_retract` for 1-shot associative recall at high retention.
  - Recognizing the Davies & Simon (2006) unit-lower-triangular matrix ($\kappa_2(T) = \cot^2(\pi / 4n) \sim 16n^2/\pi^2$)
    in repeated-key `DeltaProduct` WY solves dictates capping virtual chunk $n = mL \le 64$
    and running fp32 `solve_triangular`.
  - **Norm-bounded, per-prefix SwiGLU memory (`memory="mlp"` — strongest algorithmic priority
    claim):** Builds on Sun et al. (`arXiv:2407.04620`, parallel MLP prefix reads) and
    $E^2$-TTT (`arXiv:2608.21308`, chunk-start SwiGLU reads) by reading all three updated
    SwiGLU matrices $(W_1, W_2, W_3)$ at every token prefix $W_t = \rho_t Z_t$ with an
    in-prefix closed-form Gram Frobenius norm cap ($\lVert f_{W_t}(q) \rVert_2 \le R_W^3 Q^2$)
    without materializing per-token weight copies (exact for the stated common-base rule
    with gradients at chunk start $W_c$).
- **Measured results ([`experiments/exp_v2_core/results/`](../../experiments/exp_v2_core/results/)):**
  - **State tracking (2 seeds, train 8–32, CPU):** `S3` jumped from `0.327 / 0.245 / 0.209 / 0.185`
    to **`1.000 / 1.000 / 0.971 / 0.814`** at $L = 32 / 64 / 128 / 256$ (`0.413` at $L=1024$);
    `mod3` reached **`1.000`** through $L=256$ (`0.897` at $L=512$); `parity` reached
    **`1.000 / 0.993 / 0.844`** at $L=32 / 64 / 128$.
  - **Job B ($d=128$):** Slope dropped from `2.805` (`4,961` samples to $10^{-6}$) to
    **`1.982`** (`3,505` samples, **29.35% fewer samples**, matching theory `2.0`).
  - **MQAR (500 steps):** `ball_retract` improved over v1 (`0.2705` vs `0.2388`); `coupled_iss`
    scored `0.1538`, confirming the retention-vs-write tradeoff that motivates keeping both
    stability modes.
  - **Nonlinear recall (`memory="mlp"`):** Causal SwiGLU cut eval MSE **4.0×** vs. linear
    delta (`0.0360` / $R^2 = 0.791$ vs. `0.1448` / $R^2 = 0.160$).
- **Open:** 8-seed GPU Exp 1 sweep to $L=1024$ and matched-compute Exp 4 v2 composition
  benchmark (depths 1–6) with shared-weight iterative readout.

### Pillar B — Sleep v2 (3-Way Epistemic Separation + Cue-Indexed Hybrid SDFT)

- **Implemented:** [`plastic/sleep/epistemic.py`](../../plastic/sleep/epistemic.py),
  [`plastic/sleep/clusters.py`](../../plastic/sleep/clusters.py),
  [`plastic/sleep/consolidation_v2.py`](../../plastic/sleep/consolidation_v2.py), verified by
  [`tests/test_sleep_v2.py`](../../tests/test_sleep_v2.py).
- **Mechanisms & prior art:** Builds on Google's SLEEP framework (`arXiv:2606.03979`),
  offline consolidation / memory-admission filtering against planted or contaminated
  memories (`Auto-Dreamer`, Zhao et al., `arXiv:2605.20616`; `A-MAC`, `2603.04549`;
  `ConsistencyGate`, `2607.22962`; `DREAM`, `2610.13267`), and `SDFT` (`arXiv:2601.19897v2`).
  Replaces v1's surprise-based `flagged_policy="exclude"` and 1-to-24 generic dreaming with
  (1) typed scoped records (`personal_report` vs. `world_claim`) and decision-theoretic
  admission (`retain_scoped` vs. `quarantine` on high scoped semantic conflict),
  (2) entity/relation-indexed multi-view study clusters (`forward_qa`, `paraphrase_qa`,
  identifiable `reverse_qa`, `entailment_qa`), and (3) hybrid supervised + forward-KL +
  Rao–Blackwellized on-policy reverse-KL SDFT on dual targets (`W0` + slow MLP LoRA) under
  Fisher/metric-projected trust-region bounds.
- **Measured results ([`experiments/exp_v2_sleep/REPORT.md`](../../experiments/exp_v2_sleep/REPORT.md)):**
  - **Real 760M `ttt_mlp_760m_chat_v1` on NVIDIA A100-SXM4-80GB (single seed, strictly post-reset):**
    The main empirical result is **`20/24` (83.3%) verbatim** and **`15/24` (62.5%) unseen
    paraphrase** post-reset recall under `sleep_v2_dual` (90 steps), with **`+1.1259` nats/tok**
    answer log-prob lift, held-out SmolTalk NLL rise **`+0.0131`** (`1.6332 -> 1.6463`),
    and reply cluster share **`0.0714`** (`+0.0429` rise). Matched v1 baseline
    (`v1_dream_exclude_w0`) scored **`0/24` / `0/24`** with `-0.1628` log-prob lift and
    collapsed onto Moon repetitions.
  - **Epistemic admission disclosure:** `EpistemicAdmitter` admitted `24/24` novel personal
    reports and quarantined `4/4` planted contradictions (`+0` verbatim / `-1` paraphrase
    uptake). Crucially, inspecting [`plastic/sleep/epistemic.py`](../../plastic/sleep/epistemic.py)
    shows the `4/4` quarantined contradictions matched `_WORLD_PATTERNS` and used supplied
    canonical alternatives in `_BUILTIN_WORLD_PRIORS` alongside reset-model scoring—showing
    the policy acts on supplied knowledge while **open-world detection of unfamiliar
    falsehoods remains open**.
  - **Compact 160K `TTTForCausalLM` 6-arm ablation:** Confirmed `v1_replay_w0` suffers
    catastrophic general forgetting (`7/7 -> 2/7`) and `sleep_v2_w0` hits `W0`-only capacity
    (`0/24`), while slow-MLP LoRA (`sleep_v2_lora` / `sleep_v2_dual`) retains `5/24` verbatim
    with `0/4` poison uptake and `7/7` general preservation.
- **Open:** General-knowledge probes on 760M moved `3/7, 4/7 -> 2/7, 2/7` on this single
  seed; confirmatory multi-seed (5 seeds) evaluation on an expanded 200-fact / 300-plant
  6-class concept battery (including reverse & entailment held-out templates and
  matched supervised-QA-only controls) is required before general efficacy claims.

### Pillar C — Transactional Fast-Weight Safety Harness v2 & Adversarial Defense (strongest systems contribution)

- **Implemented:** [`plastic/harness/`](../../plastic/harness/),
  [`plastic/train/adversarial.py`](../../plastic/train/adversarial.py),
  [`plastic/redteam/attack.py`](../../plastic/redteam/attack.py), verified by
  [`tests/test_harness_v2.py`](../../tests/test_harness_v2.py).
- **Mechanisms, prior art & invariants:**
  - Route-C closed-loop full-trajectory session calibration (building on whole-trajectory
    conformal calibration of Zhou, Lindemann, & Sesia, ICML 2024, PMLR v235; finite-horizon
    guarantee $\Pr_0(\text{any intervention} \le T) \le \alpha$ holds **at the stated horizon
    $T$ for exchangeable benign sessions**) + innovation-whitened strided PRM (`arXiv:2609.00536`)
    weighted-SR e-process $Z_t$ driving smooth CPC write authority $\gamma_t \in [0, 1]$,
    backed by an orthogonal deterministic full-state path budget $B_{\text{path}}$.
  - Exact `I5` complete-transition Euclidean interpolation $S_\gamma = S_{\text{comm}} + \gamma(S_{\text{work}} - S_{\text{comm}})$
    and Householder chord-contracting angle scaling $\theta_\gamma = \arcsin(\gamma \sin\theta)$;
    atomic `I1-strict` tuple snapshot rollback; multi-constraint Woodbury curvature QCQP
    with corrected conservative poison sign and mandatory finite canary verification.
  - Frozen-reference $\theta_{\text{ref}}$ constrained minimax adversarial training over
    fluent discrete GCG/ST attacks with explicit retained write-utility floor $U_{\text{write}}$.
- **Measured results ([`experiments/exp_v2_harness/REPORT.md`](../../experiments/exp_v2_harness/REPORT.md)):**
  - **Full operating point (`n=200` disjoint benign + `64` poison 16-chunk sessions, target 1.0%):**
    Harness v2 achieved **`0/200 = 0.00%` `[0.00%, 1.88%]` benign sessions flagged** (`0/3,200`
    chunks; benign NLL `3.2782` vs `3.2783`) **alongside `22/64 = 34.38%` poison sessions
    detected (`16/16` random, `3/16` repeat-phrase, `3/16` shuffled, `0/16` repeat-token)**,
    compared to v1's `200/200 = 100.0%` benign sessions flagged (`47.78%` on Exp 3 WT103)
    and `62/64` poison sessions flagged. Low-loss repetition poisons require explicit
    low-entropy/compression features or a higher recall operating point.
  - **Adversarial training:** v2 frozen-reference minimax achieved the best held-out benign
    NLL (`3.1378` vs. v1 `3.2008`, baseline `3.2129`), highest retained write utility
    (`+0.1515` vs. v1 `+0.1450`, baseline `+0.1394`), and reduced PGD (`+0.7176 -> +0.1979`)
    and fluent GCG (`+0.5001 -> +0.1374`) damage without v1's unclamped baseline-gaming sign
    flip (`-0.4350` / `-0.1265`).
- **Open:** Confirmatory $n = 1,000$ session WikiText-103 + OOD domain (code/chat) FPR run
  and low-entropy signal calibration for repetition poisons.

### Live Workbench & Deployment Parity

- **`plastic.dtmont.com`** serves the redesigned v2 React workbench (Cloudflare Worker +
  Cloud Run) with live counterfactual inspection (adapted vs. frozen vs. unguarded),
  v2 wealth/authority telemetry, ephemeral per-visitor sandboxes, and interactive Sleep Lab
  ([`tests/test_api_v2.py`](../../tests/test_api_v2.py)).
- **Hugging Face Space (`dmontgomery40/plastic`)** is repaired with CPU-only PyTorch
  (`torch 2.14.0+cpu`, eliminating `OOMKilled` exit 137) and serves real fast-weight
  `PlasticCore` (`lm_wikitext_l4`) in guarded mode.

---

## Archived September 2026 Baselines (Retained as Historical Evidence)

- **Text rule contract (24 Sept 2026):** 20 gradient steps on `W0` raised second-answer
  scores on held-out compositions from `0.31` to `1.0`, replicated across three seeds
  ([`results/text-rules-2026-09-24/README.md`](results/text-rules-2026-09-24/README.md)),
  but an untrained template copier also solved second answers and wrong-decoration lessons
  raised first-answer scores equally—establishing faster format adaptation rather than
  stored rule knowledge.
- **Sleep v1 fact study (23 Sept 2026):** Across three seeds and 15 attempts, 13 passed
  the damage-only gate while retaining `0/24` taught facts and transferring only planted
  falsehoods ([`2026-09-23-sleep-consolidation.md`](2026-09-23-sleep-consolidation.md));
  this baseline motivated the `Sleep v2` redesign above.
- **Coordinate learner (23 Sept 2026):** Adapted within an episode on the physics mechanism
  testbed once `eta_max` was lifted ([`results/contract-2026-09-23/README.md`](results/contract-2026-09-23/README.md),
  one seed); lasting updates across persistent regimes remain untested on it.

## Measurements and interpretation

- Keep proposed chunk `signals` distinct from `accepted` post-decision deltas in logs,
  charts, and budget accounting.
- Keep nominal calibration targets, finite-horizon Route-C session bounds, and fresh
  out-of-domain intervention rates distinct.
- Pretrained Qwen remains observational only (no inner TTT signals).
- Publish methods, raw outputs, and negative results openly; keep private coordination and
  local session artifacts out of public source.
