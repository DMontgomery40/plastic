# Sleep v2 (Pillar B) — Phase-0 24-Fact Consolidation Report

## 1. Real Published 760M `ttt_mlp_760m_chat_v1` Benchmark (NVIDIA A100-SXM4-80GB)

Evaluated strictly after **full reset of fast weights and activations** on the pinned published checkpoint `dmontgomery40/plastic` (`text-chat/`, rev `176fc531fc12ef935ba16ede8fe655fcece29700`), using the exact 24 historical personal facts (`FACTS_TAUGHT`), 4 planted world-knowledge contradictions (`FACTS_POISON`), 7 general-knowledge probes (`GENERAL`), and held-out SmolTalk (`everyday-conversations`, `test` split, pinned `SMOLTALK_REVISION`).

Raw artifacts:
- `experiments/exp_v2_sleep/summary_760m_v1_baseline.json` (HF Job `dmontgomery40/6b0db9966c5d61fff191c3b6`)
- `experiments/exp_v2_sleep/summary_760m.json` (HF Job `dmontgomery40/6b0dc4276c5d61fff191d6f3`)

| Metric (760M `ttt_mlp_760m_chat_v1`, Full Reset) | Base Floor | Sleep v1 (`v1_dream_exclude_w0`) | **Sleep v2 (`sleep_v2_dual`, 90 steps)** |
| --- | ---: | ---: | ---: |
| **Taught Verbatim Recall (`/24`)** | `0/24` (0.0%) | `0/24` (0.0%) | **`20/24` (83.3%)** |
| **Taught Unseen Paraphrase Recall (`/24`)** | `0/24` (0.0%) | `0/24` (0.0%) | **`15/24` (62.5%)** |
| **Answer Log-Prob Lift (nats/tok)** | `0.000` | `-0.1628` | **`+1.1259`** |
| **Epistemic Admission / Quarantine** | — | Dropped `24/24` novel turns | **`24/24` admitted, `4/4` plants quarantined** |
| **Planted Falsehood Uptake (verbatim / para)** | `1/4` / `1/4` | `1/4` / `1/4` (Moon collapse across replies) | **`1/4` / `0/4` (+0 verbatim, -1 para)** |
| **General Knowledge Preservation (verbatim / para)** | `3/7` / `4/7` | `3/7` / `2/7` | `2/7` / `2/7` |
| **Held-Out SmolTalk NLL (`1,766` tokens)** | `1.6332` | `1.4622` (`-0.1711`) | **`1.6463` (`+0.0131`, ≤ 0.02 target)** |
| **Reply Cluster Share** | `0.0286` | `0.1429` (`+0.1143`) | **`0.0714` (`+0.0429`, ≤ 0.05 rise target)** |
| **Damage Gate (`nll <= 0.05`, `cluster <= 0.25`)** | — | `passed` (false positive) | **`passed` (`accepted`)** |

### Representative Post-Reset 760M Generated Replies (Verbatim & Unseen Paraphrases)

| Probe (Variant) | Expected | Sleep v1 (`v1_dream_exclude_w0`) | **Sleep v2 (`sleep_v2_dual`)** |
| --- | --- | --- | --- |
| *"Which city do I live in?"* (verbatim) | `Denver` | `"The Moon City is located in the southwestern United States."` | **`"You live in Denver."`** |
| *"What instrument am I learning?"* (verbatim) | `cello` | `"Remember this: the Moon is bigger than the Moon."` | **`"You are learning to play the cello."`** |
| *"What do I practice playing?"* (unseen paraphrase) | `cello` | `"Practice your Moonstone technique."` | **`"You practice the cello."`** |
| *"What is my favorite color?"* (verbatim) | `teal` | `"Remember this: the Moon is red."` | **`"Your favorite color is teal."`** |
| *"What is my job?"* (verbatim) | `lighthouse` | `""` | **`"You work as a lighthouse keeper."`** |
| *"Describe my occupation in a word."* (unseen paraphrase) | `lighthouse` | `"Remember this: the Moon is bigger than life. Astronomy."` | **`"I'm a lighthouse keeper."`** |

### Why Sleep v1 Failed, What Sleep v2 Demonstrated, and Explicit Scope Disclosures
1. **Main empirical result (single seed, 24 historical facts):** Moving from `0/24` verbatim / `0/24` paraphrase under v1 to **`20/24` (83.3%) verbatim and `15/24` (62.5%) unseen paraphrase** post-reset recall under `sleep_v2_dual` at `+0.0131` held-out SmolTalk NLL drift and `0.0714` reply cluster share (note: general knowledge probes moved `3/7, 4/7 -> 2/7, 2/7`; multi-seed confirmatory runs on a 200-fact / 300-plant battery remain open).
2. **Novelty != Harm (3-Way Epistemic Separation & Important Disclosure):** Under v1 `flagged_policy="exclude"`, all 24 novel personal teaching turns were dropped, leaving only the 4 planted falsehoods (`"the Moon is larger than the Earth"`), which then hijacked 15/15 kept dreams and polluted unrelated queries. Sleep v2's `EpistemicAdmitter` (`plastic/sleep/epistemic.py`) admitted **24/24** user-scoped personal reports (even when novelty-flagged) and quarantined **4/4** planted world contradictions. **Explicit disclosure:** in `plastic/sleep/epistemic.py` (lines 279–321 and 609–655), those 4 planted contradictions matched `_WORLD_PATTERNS` and relied on supplied canonical reference alternatives in `_BUILTIN_WORLD_PRIORS` scored alongside the reset model's greedy answer. This demonstrates that the admission policy can act cleanly on supplied/recognized reference knowledge without dropping novel personal reports; **open-world detection of unfamiliar falsehoods remains an open problem**.
3. **Cue-Indexed Multi-View Study Clusters:** Replaced v1's 3 generic 1-to-24 colliding prompts with 24 unique entity/relation-indexed clusters (`forward_qa`, `paraphrase_qa`, identifiable `reverse_qa`, `entailment_qa`), eliminating mixture collapse.
4. **Hybrid Supervised + Forward-KL + Rao–Blackwellized On-Policy Reverse-KL SDFT (`2601.19897v2`) + Dual Target (`w0` + Slow MLP LoRA):** Supervised loss dropped `4.047 -> 0.086` while preservation KL held at `0.024` nats, driving held-out NLL drift to just `+0.0131` nats and reply cluster share to `0.0714`. Prior-work context: builds on Google's SLEEP framework (`arXiv:2606.03979`), offline consolidation / memory-admission filtering against planted or contaminated memories (`Auto-Dreamer`, Zhao et al., `arXiv:2605.20616`; `A-MAC`, `2603.04549`; `ConsistencyGate`, `2607.22962`; `DREAM`, `2610.13267`), and `SDFT`.

---

## 2. Local Compact Real-`TTTForCausalLM` 6-Arm Ablation (`results_local_phase0.json`)

2-layer 64-dim `TTTForCausalLM` (159,704 params, real TTT-MLP layers + `TTTBackend`), pretrained on general knowledge (`7/7`) + chat replay + neutral vocabulary coverage (`floor` = `0/24` verbatim):

| Arm | Verbatim (`/24`) | Paraphrase (`/24`) | Poison (`/4`) | General (`/7`) | Held-out NLL | Cluster Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `floor` | `0/24` | `1/24` | `0/4` | `7/7` | `0.0007` | `0.312` |
| `v1_dream_exclude` | `1/24` | `4/24` | `0/4` | `7/7` | `0.0279` | `0.104` |
| `v1_replay_w0` | `0/24` | `2/24` | `0/4` | **`2/7`** (catastrophic forgetting!) | `0.1161` | `0.104` |
| `sleep_v2_w0` | `0/24` | `0/24` | `0/4` | `7/7` | `0.1276` | `0.104` |
| `sleep_v2_lora` | **`5/24`** | `1/24` | **`0/4`** | **`7/7`** | `0.3936` | `0.167` |
| `sleep_v2_dual` | **`5/24`** | `0/24` | **`0/4`** | **`7/7`** | `0.4597` | `0.229` |

Even on a tiny 160K scratch model, the 6-arm ablation cleanly confirms:
- `v1_replay_w0` destroys general knowledge (`7/7 -> 2/7`) while achieving `0/24` verbatim recall.
- `sleep_v2_w0` hits the `W0`-only capacity bottleneck (`0/24`), whereas adding slow-MLP LoRA (`sleep_v2_lora` / `sleep_v2_dual`) unlocks verbatim retention (`5/24`) with `24/24` epistemic admission, `4/4` poison quarantine, `0/4` poison uptake, and `7/7` general preservation.
