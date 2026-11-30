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

### Pillar A — Fast-Weight Core v2 (`deltaproduct` + causal `swiglu` `memory="mlp"`)

- **Implemented:** [`plastic/model/deltaproduct.py`](../../plastic/model/deltaproduct.py),
  [`plastic/model/swiglu_memory.py`](../../plastic/model/swiglu_memory.py),
  [`plastic/model/memory.py`](../../plastic/model/memory.py), verified by
  [`tests/test_memory_v2.py`](../../tests/test_memory_v2.py).
- **Mechanisms & invariants:**
  - Endpoint-capable rank-2 Householder DeltaProduct ($\beta_{t,r} \in [0, 2]$, $\alpha_t \in [\alpha_{\min}, 1]$)
    with decoupled ISS write gate $\gamma_{t,r} \le \min(1 - |1 - \beta_{t,r}|, 1 - \alpha_{t,r})$
    proving $\|S_t\|_F \le \max(\|S_0\|_F, R)$ unconditionally (eliminating resonant pumping
    $|S_t| = 2t$ and rotating-key $\Theta(\sqrt{T})$ growth), alongside `ball_retract` for
    1-shot associative recall at high retention.
  - Exact repeated-key WY conditioning $\kappa_2(T) = \cot^2(\pi / 4n) \sim 16n^2/\pi^2$,
    enforcing virtual chunk $n = mL \le 64$ and fp32 `solve_triangular`.
  - Exact causal common-base SwiGLU prefix memory (`memory="mlp"`), evaluating rank-1
    prefix weights $W_t = \rho_t Z_t$ with closed-form Gram norm bound $\|f_{W_t}(q)\|_2 \le R_W^3 Q^2$
    and division-free $E^2$-TTT chunk-end momentum/decay.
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
- **Mechanisms:** Replaces v1's surprise-based `flagged_policy="exclude"` and 1-to-24
  generic dreaming with (1) typed scoped records (`personal_report` vs. `world_claim`) and
  decision-theoretic admission (`retain_scoped` vs. `quarantine` on high scoped semantic
  conflict), (2) entity/relation-indexed multi-view study clusters (`forward_qa`,
  `paraphrase_qa`, identifiable `reverse_qa`, `entailment_qa`), and (3) hybrid supervised +
  forward-KL + Rao–Blackwellized on-policy reverse-KL SDFT (`arXiv:2601.19897v2`) on dual
  targets (`W0` + slow MLP LoRA) under Fisher/metric-projected trust-region bounds.
- **Measured results ([`experiments/exp_v2_sleep/REPORT.md`](../../experiments/exp_v2_sleep/REPORT.md)):**
  - **Real 760M `ttt_mlp_760m_chat_v1` on NVIDIA A100-SXM4-80GB (strictly post-reset):**
    `sleep_v2_dual` (90 steps) achieved **`20/24` (83.3%) verbatim** and **`15/24` (62.5%)
    unseen paraphrase** recall with **`+1.1259` nats/tok** answer log-prob lift, **`24/24`**
    personal reports admitted, **`4/4`** planted world contradictions quarantined (`+0`
    verbatim / `-1` paraphrase uptake), held-out SmolTalk NLL rise **`+0.0131`** (`1.6332 -> 1.6463`),
    and reply cluster share **`0.0714`** (`+0.0429` rise). Matched v1 baseline
    (`v1_dream_exclude_w0`) scored **`0/24` / `0/24`** with `-0.1628` log-prob lift and
    collapsed onto Moon repetitions.
  - **Compact 160K `TTTForCausalLM` 6-arm ablation:** Confirmed `v1_replay_w0` suffers
    catastrophic general forgetting (`7/7 -> 2/7`) and `sleep_v2_w0` hits `W0`-only capacity
    (`0/24`), while slow-MLP LoRA (`sleep_v2_lora` / `sleep_v2_dual`) retains `5/24` verbatim
    with `0/4` poison uptake and `7/7` general preservation.
- **Open:** General-knowledge probes on 760M moved `3/7, 4/7 -> 2/7, 2/7` on this single
  seed; confirmatory multi-seed (5 seeds) evaluation on an expanded 200-fact / 300-plant
  6-class concept battery (including reverse & entailment held-out templates and
  matched supervised-QA-only controls) is required before general efficacy claims.

### Pillar C — Transactional Harness v2 & Frozen-Reference Adversarial Defense

- **Implemented:** [`plastic/harness/`](../../plastic/harness/),
  [`plastic/train/adversarial.py`](../../plastic/train/adversarial.py),
  [`plastic/redteam/attack.py`](../../plastic/redteam/attack.py), verified by
  [`tests/test_harness_v2.py`](../../tests/test_harness_v2.py).
- **Mechanisms & invariants:**
  - Route-C closed-loop full-trajectory session calibration (exact finite-horizon
    $\Pr_0(\text{any intervention} \le T) \le \alpha$ under arbitrary within-session
    dependence) + innovation-whitened strided PRM weighted-SR e-process $Z_t$ driving
    smooth CPC write authority $\gamma_t \in [0, 1]$, backed by an orthogonal deterministic
    full-state path budget $B_{\text{path}}$.
  - Exact `I5` complete-transition Euclidean interpolation $S_\gamma = S_{\text{comm}} + \gamma(S_{\text{work}} - S_{\text{comm}})$
    and Householder chord-contracting angle scaling $\theta_\gamma = \arcsin(\gamma \sin\theta)$;
    atomic `I1-strict` tuple snapshot rollback; multi-constraint Woodbury curvature QCQP
    with corrected conservative poison sign and mandatory finite canary verification.
  - Frozen-reference $\theta_{\text{ref}}$ constrained minimax adversarial training over
    fluent discrete GCG/ST attacks with explicit retained write-utility floor $U_{\text{write}}$.
- **Measured results ([`experiments/exp_v2_harness/REPORT.md`](../../experiments/exp_v2_harness/REPORT.md)):**
  - **Benign session FPR (`n=200` disjoint 16-chunk sessions, target 1.0%):** Cut from v1's
    `200/200 = 100.0%` (`78.16%` chunks; `47.78%` on Exp 3 WikiText-103) to **`0/200 = 0.00%`
    `[0.00%, 1.88%]`** (`0/3,200` chunks) with identical benign NLL (`3.2782` vs `3.2783`).
  - **Honest FPR–TPR tradeoff:** At `0.00%` benign FPR on the vocab-128 testbed, `random`
    poison detection stays `100.0%` session / `84.4%` chunk, while low-loss `repeat_token`
    drops to `0.0%` (`22/64 = 34.38%` overall vs. v1's `62/64` at `100%` benign flagging).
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
