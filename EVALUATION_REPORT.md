# Relay Evaluation Report — Isolated, Live Replay, Continuous RMCII & Real-Life Cases

**Evaluated:** 2027-01-01  
**Branch:** `research/relay-final-multimodal`  
**Zero fabricated metrics:** Every figure, confidence interval, prediction, and failure case is sourced directly from JSON logs under `audit/` and `models/experiments/`.

---

## 1. Visual Evaluation Graphs (`audit/graphs/`)

All 5 PNG charts are saved in `audit/graphs/` and bundled separately inside `Relay_Graphs_And_Reports_2027-01-01.zip` for direct attachment/inspection:
1. `graph_01_live_replay_parity.png` — `640px q=75` vs `960px q=90` live replay accuracy (95% Wilson CI) & XY drift MAE (`2.27×` tighter).
2. `graph_02_phase2_b4_experiments.png` — Phase 2 isolated B4 experiments (`Top-1`, `Macro-F1`, `Balanced Acc`, `ECE`).
3. `graph_03_rmcii_training_and_collapse.png` — `RMCII + FLAN-T5-small` pilot loss curves & exact Step-0 raw logit root-cause diagnostic (`</s>` collapse).
4. `graph_04_per_sign_replay_960.png` — Per-sign Top-1 accuracy across all 30 demo signs (`SegV1` vs `SegV2` vs offline cache upper bound at `960px q=90`).
5. `graph_05_data_and_rgb_verify.png` — `pedroodb/glosl-isl` metadata completeness (`126,846` rows) & `DINOv2 + 553×4` verification (`hello/MVI_0029.MOV`).

---

## 2. Full 520-MOV Live Replay Parity (`INCLUDE` 30-Sign Subset)

Comparison between Phase 2 initial replay (`audit/replay/replay_520_metrics.json`, `640px JPEG q=75`, draft `SegmenterV2`) and final replay (`audit/replay_v2_960/replay_520_metrics.json`, `960px JPEG q=90`, envelope-preserving `SegmenterV2`):

| Pipeline | Old (`640px q=75`) | New (`960px q=90`, all `n=520`) | 95% Wilson CI | Selective Risk | Coverage | Gap vs Offline |
|---|---:|---:|---|---:|---:|---:|
| `offline_exp` | `507/520` (`97.50%`) | `507/520` (`97.50%`) | `[95.77%, 98.53%]` | `2.50%` | `100.00%` | — |
| `offline_lite` | `509/520` (`97.88%`) | `509/520` (`97.88%`) | `[96.25%, 98.81%]` | `1.56%` | `98.46%` | — |
| `v1_exp` (`SegmenterV1`) | `443/520` (`85.19%`) | `477/520` (`91.73%`) | `[89.05%, 93.80%]` | `6.65%` | `98.27%` | `-5.77%` |
| `v1_lite` (`SegmenterV1`) | `419/520` (`80.58%`) | `464/520` (`89.23%`) | `[86.27%, 91.61%]` | `5.59%` | `89.42%` | `-8.65%` |
| **`v2_exp` (`SegmenterV2`)** | `408/520` (`78.46%`) | **`500/520` (`96.15%`)** | **`[94.13%, 97.50%]`** | **`3.85%`** | **`100.00%`** | **`-1.35%`** |
| **`v2_lite` (`SegmenterV2`)** | `349/520` (`67.12%`) | **`496/520` (`95.38%`)** | **`[93.22%, 96.88%]`** | **`3.37%`** | **`97.12%`** | **`-2.50%`** |

### Held-Out Split Breakdown (`960px q=90`)
- **`train` (`n=375`):** `v1_exp=352`, `v1_lite=344`, `v2_exp=366`, `v2_lite=366`, `offline_exp=372`, `offline_lite=374`.
- **`val` (`n=45`):** `v1_exp=40`, `v1_lite=34`, **`v2_exp=45`**, `v2_lite=40`, `offline_exp=44`, `offline_lite=43`.
- **`test` (`n=100`):** `v1_exp=85`, `v1_lite=86`, **`v2_exp=89`**, **`v2_lite=90`**, `offline_exp=91`, `offline_lite=92`.
- **`DIAGNOSTIC_11`:** `offline=10/11 & 10/11`, `v1=9/11 & 8/11`, **`v2=10/11 & 10/11`**.
- **Landmark XY Drift (`PARITY_XY`, `n=520`):** median MAE fell **`0.03094 → 0.01361`** (`2.27×` tighter); p95 MAE fell **`0.12057 → 0.05531`**.

*(Reminder: INCLUDE publishes no signer IDs, so these splits are clip/source-level, NOT signer-independent.)*

---

## 3. Isolated Phase 2 B4 Results (`models/experiments/isolated_v2/`)

Best candidate: **`v2_geom_s0`** (`isl-mc-v2`):
- **Test Top-1:** `95.00%` (`Top-5: 99.00%`), **Macro-F1:** `92.51%`, **Balanced Acc:** `93.33%`, **ECE:** `0.0439`, **Brier:** `0.0859`, **NLL:** `0.2205`.
- **Validation calibration:** `T=0.8691`, threshold for 5% risk: `0.7858`.
- **Test risk-coverage:** `accepted=93/100`, `wrong_accepted=4`, `selective_risk=4.30%`, `coverage=93.00%`.
- **Open-set / unseen-signer calibrated?** **`False`**.

---

## 4. Continuous ISL `RMCII` Pilot Evaluation (`pedroodb/glosl-isl` Dev Shard)

**Model:** `models/experiments/relay_final/rmcii_glosl_flant5_small_v1/best.pt` (`epoch=3`, `research_noncommercial`, `pose-only 543×4`, `FLAN-T5-small`, NOT promoted).

| Metric | All Dev (`n=160`) | Clean Sentences `>=3w` (`n=102`) |
|---|---:|---:|
| Best Dev Loss (CE) | `6.2593` | — |
| Unconstrained Beam-4 `BLEU` | **`0.00`** | **`0.00`** |
| Unconstrained Beam-4 `chrF++` | **`0.00`** | **`0.00`** |
| Unconstrained Beam-4 `ROUGE-L` | **`0.00`** | **`0.00`** |

### Diagnostic Root-Cause Analysis (Why `BLEU = 0.00`)
Measured across 8 real held-out GloSL English sentences (`96` tokens, `audit/data_quality/real_life_eval_cases.json`):
- **Healthy pipeline:** `DECODER_START=0`, `EOS=1`, `memory mean=0.0004, std=1.0045`, `causal_streaming_finite_check=True`, `last.pt` resume check **PASS**.
- **Teacher-forced metrics:** `mean_nll=5.8333`, `perplexity=341.5`, `token_top1=8.33%`, `token_top5=23.96%`.
- **Exact Step-0 raw logits (top 5):** `</s>` **`-8.446`** > `.` `-8.975` > `the` `-9.573` > `""` `-9.632` > `a` `-10.012`.
- **Scientific conclusion:** After only `196` optimizer steps on `0.61%` of `pedroodb/glosl-isl` (`1/233` shards) with a randomly initialized pose-to-T5 projection and mixed short/OCR targets (`"page"`, `"64"`, `"blank"`), MLE places `</s>` above every content token at step 0, causing classic **`<pad></s>` empty-sequence collapse** under both greedy and beam-4 decoding. Diagnostic `min_new_tokens=6` yields `". the.. ."` (generic punctuation/stop-words, NOT translation). **Not ready for translation serving.**

### Other Head Statuses (Honest Accounting)
- **Gloss CTC:** Not trained (`126,846/126,846` GloSL rows empty `gloss`).
- **Spotting:** Not trained (`ISL-Spot` blocked — video rights not granted).
- **Non-manual / Fingerspelling:** Structural heads verified in unit tests; no annotated ISL training corpus acquired.
- **Human Deaf/ISL signer review:** **Not performed** (genuine external blocker).
- **Open-set / unseen-signer calibration:** **`False`**.

---

## 5. Real-Life Case Tests (`audit/data_quality/real_life_eval_cases.json`)

### 5.1 Real Held-Out Continuous GloSL Sentences (`RMCII` Pilot)

| Clip ID | Frames (s2) | Reference English | Free Beam-4 | `min6` (Diag Only) | TF PPL |
|---|---:|---|---|---|---:|
| `0fb8102d6c95-3` | 70 | `Enjoy the rhythm of this poem.` | `""` | `. the.. .` | `370.3` |
| `0fb8102d6c95-5` | 77 | `I met a man as I went walking. We got talking, man and...` | `""` | `. the.. .` | `470.9` |
| `0fb8102d6c95-7` | 72 | `Where are you going to, man? I said.` | `""` | `. the.. .` | `202.8` |
| `0fb8102d6c95-8` | 80 | `I said to the man as he went by.` | `""` | `. the.. .` | `203.5` |
| `0fb8102d6c95-9` | 77 | `Down to the village to get some bread.` | `""` | `. the.. .` | `421.9` |
| `0fb8102d6c95-10` | 61 | `Will you come with me? No` | `""` | `. the.. .` | `468.5` |
| `0fb8102d6c95-12` | 147 | `I met a horse as I went walking. We got talking, horse and I.` | `""` | `. the.. .` | `352.6` |
| `0fb8102d6c95-13` | 45 | `Where are you going to horse today?` | `""` | `. the.. .` | `372.3` |

### 5.2 Real Everyday Signs — Held-Out `test` Split `.MOV` Live Replay (`960px q=90 + SegmenterV2`)

| Ground Truth | Clip | XY MAE | `v2_exp` Pred (Conf, Ok, Acc) | `v2_lite` Pred (Conf, Ok, Acc) |
|---|---|---:|---|---|
| `hello` | `MVI_0029.MOV` | `0.0075` | `hello` (`0.937`, ✅, acc) | `hello` (`0.961`, ✅, acc) |
| `how are you` | `MVI_0033.MOV` | `0.0070` | `how are you` (`0.963`, ✅, acc) | `how are you` (`0.967`, ✅, acc) |
| `thank you` | `MVI_0059.MOV` | `0.0034` | `thank you` (`0.967`, ✅, acc) | `thank you` (`0.965`, ✅, acc) |
| `good morning` | `MVI_0043.MOV` | `0.0080` | `good morning` (`0.961`, ✅, acc) | `good morning` (`0.956`, ✅, acc) |
| `hospital` | `MVI_3481.MOV` | `0.0029` | `hospital` (`0.969`, ✅, acc) | `hospital` (`0.965`, ✅, acc) |
| `doctor` | `MVI_4471.MOV` | `0.1614` | `doctor` (`0.949`, ✅, acc) | `doctor` (`0.983`, ✅, acc) |
| `school` | `MVI_3292.MOV` | `0.0060` | `school` (`0.970`, ✅, acc) | `school` (`0.990`, ✅, acc) |
| `library` | `MVI_3314.MOV` | `0.0252` | `library` (`0.957`, ✅, acc) | `library` (`0.942`, ✅, acc) |
| `university` | `MVI_3299.MOV` | `0.0077` | `university` (`0.972`, ✅, acc) | `university` (`0.879`, ✅, acc) |
| `friend` | `MVI_3828.MOV` | `0.0031` | `friend` (`0.980`, ✅, acc) | `friend` (`0.987`, ✅, acc) |
| `mother` | `MVI_3906.MOV` | `0.0045` | `you` (`0.975`, ❌, acc) | `mother` (`0.360`, ✅, **abstained**) |
| `father` | `MVI_3764.MOV` | `0.0039` | `father` (`0.964`, ✅, acc) | `father` (`0.950`, ✅, acc) |

*Note: `how are you`, `good morning`, and `thank you` are treated as single lexicalized INCLUDE sign classes in the isolated ONNX baselines — **not** open-vocabulary sentence translation.*
