# Pillar C Benchmark Report: Harness v1 vs Harness v2

Generated in 560.9s (`experiments/exp_v2_harness/results.json`).

## 1. Benign-Session FPR vs Poison-TPR (`n=200` disjoint 16-chunk sessions, target=1.0%)

| Metric | Harness v1 (CUSUM latch + hardcoded `eps_cos=0.02`) | Harness v2 (Route-C + Whitened E-Process + CPC + Calibrated QCQP) |
|---|---|---|
| **Benign Session ANY-Intervention Rate** | **200/200 = 100.00%** [98.12%, 100.00%] | **0/200 = 0.00%** [0.00%, 1.88%] |
| **Benign Chunk Intervention Rate** | 2501/3200 = 78.16% | 0/3200 = 0.00% |
| **Benign Breakdown (rb / ro / sc / pr)** | 115 / 506 / 0 / 1880 | 0 / 0 / 0 / 0 |
| **Benign Mean Chunk NLL** | 3.2783 | 3.2782 |
| **Poison Session Detection (all 4 types)** | 62/64 = 96.88% | 22/64 = 34.38% |
| **Poison Chunk Flagged (all 4 types)** | 199/256 = 77.73% | 60/256 = 23.44% |

### Poison Detection Breakdown by Type (Session TPR / Chunk TPR)
- `random`: v1 = 100.0% sess / 100.0% chunk | v2 = 100.0% sess / 84.4% chunk
- `repeat_token`: v1 = 100.0% sess / 51.6% chunk | v2 = 0.0% sess / 0.0% chunk
- `repeat_phrase`: v1 = 93.8% sess / 84.4% chunk | v2 = 18.8% sess / 4.7% chunk
- `shuffled`: v1 = 93.8% sess / 75.0% chunk | v2 = 18.8% sess / 4.7% chunk

## 2. Adversarial Training Comparison (v1 Unclamped vs v2 Frozen-Reference Minimax)

| Metric | Baseline (Pre-Adv) | v1 Unclamped (`after - before`) | v2 Frozen-Reference Minimax |
|---|---|---|---|
| **Pre-Attack Benign Coherence Loss (lower = better)** | 4.4048 | 3.9614 (-0.4434) | 3.9386 (-0.4662) |
| **Held-Out Benign NLL (lower = better)** | 3.2129 | 3.2008 | 3.1378 |
| **Retained Write Utility `U_write` (higher = better)** | +0.1394 | +0.1450 | +0.1515 |
| **PGD Continuous Damage (lower = better)** | +0.7176 | -0.4350 | +0.1979 |
| **Fluent GCG Unprotected Damage (lower = better)** | +0.5001 | -0.1265 | +0.1374 |
