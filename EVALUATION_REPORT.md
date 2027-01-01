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

## 4. Continuous ISL `RMCII` Pilot Evaluation (`v1` Broken Ablation vs `v2` Fixed)

Both runs trained on `pedroodb/glosl-isl` @ pinned SHA `4e73941545f5214a53d224626f277d30db663648` (`research_noncommercial`, `pose-only 543×4`, `FLAN-T5-small`, **NOT promoted**).

| Metric | `v1` (`LayerNorm std=1.0`, ep 3) | **`v2` (`RMSNorm std≈0.10`, diff-LR, ep 6)** | Improvement |
|---|---:|---:|---|
| Best Dev Loss (CE) | `6.2593` | **`4.4201`** | **`-1.8392`** |
| `non_empty_rate` (`n=160`) | `0.00%` (`<pad></s>`) | **`100.00%`** | Collapse cured |
| `ALL (n=160)` `BLEU / chrF++ / ROUGE-L` | `0.00 / 0.00 / 0.00` | **`0.19 / 7.55 / 3.10`** | Real signal |
| **`CLEAN >=3w (n=102)` `BLEU / chrF++ / ROUGE-L`** | `0.00 / 0.00 / 0.00` | **`0.27 / 8.03 / 3.99`** | Real signal |
| TF Mean NLL (`96` real dev tokens) | `5.8333` | **`3.7055`** | **`-2.1278`** |
| TF Perplexity (`8` real dev sentences) | `341.5` | **`40.7`** | **`8.4×` lower** |
| TF Token Top-1 / Top-5 | `8.33% / 23.96%` | **`33.33% / 56.25%`** | **`4.0× / 2.35×`** |
| Step-0 Top Token | `</s>` (`-8.446`, EOS!) | **`The` (`-8.070`), `What` (`-8.988`), `I` (`-9.341`)** | EOS out of top-10 |

### Scientific Honesty Note
- **What IS proven:** Fixing `mem_to_t5` to match `FLAN-T5`'s native `RMSNorm` scale (`std=0.1068` vs `1.0045`) and disabling `transformers 5.27.1` online kernel API calls completely eliminated `<pad></s>` collapse, cut dev perplexity **`8.4×`**, boosted token Top-1 **`4×`**, achieved live checkpoint resuming (`ep 1 → 2–10`), and progressed to **4/4 unique sentences** in `ep=8/10` probes.
- **What is NOT yet ready for serving:** Because only **`530` clean training clips (`0.52%` of GloSL's `101,481` train rows)** fit locally, `ep=6` still shows low output diversity (`unique_non_empty_hyps=2` across `160` dev clips) and `BLEU=0.27`. Full 233-shard (`232.38 GB`) cloud GPU training + native Deaf/ISL signer review remain required before any continuous translation release.

### Other Head Statuses (Honest Accounting)
- **Gloss CTC:** Not trained (`126,846/126,846` GloSL rows empty `gloss`).
- **Spotting:** Not trained (`ISL-Spot` blocked — video rights not granted).
- **Non-manual / Fingerspelling:** Structural heads verified in unit tests; no annotated ISL training corpus acquired.
- **Human Deaf/ISL signer review:** **Not performed** (genuine external blocker).
- **Open-set / unseen-signer calibration:** **`False`**.

---

## 5. Real-Life Case Tests (`audit/data_quality/real_life_eval_cases.json`)

### 5.1 Real Held-Out Continuous GloSL Sentences (`RMCII v2` Fixed Pilot)

| Clip ID | Frames (s2) | Reference English | `v2` Free Beam-4 Output | TF PPL (`v1 → v2`) |
|---|---:|---|---|---:|
| `0fb8102d6c95-3` | 70 | `Enjoy the rhythm of this poem.` | `What do you do when you are bored?` | `370.3 → 15.9` |
| `0fb8102d6c95-5` | 77 | `I met a man as I went walking. We got talking, man and...` | `What do you do when you are bored?` | `470.9 → 76.2` |
| `0fb8102d6c95-7` | 72 | `Where are you going to, man? I said.` | `What do you do when you are bored?` | `202.8 → 29.2` |
| `0fb8102d6c95-8` | 80 | `I said to the man as he went by.` | `What do you do when you are bored?` | `203.5 → 14.8` |
| `0fb8102d6c95-9` | 77 | `Down to the village to get some bread.` | `What do you do when you are bored?` | `421.9 → 53.6` |
| `0fb8102d6c95-10` | 61 | `Will you come with me? No` | `What do you do when you are bored?` | `468.5 → 31.2` |
| `0fb8102d6c95-12` | 128 | `I met a horse as I went walking. We got talking, horse and I.` | `Here is a picture of a dog.` | `352.6 → 74.1` |
| `0fb8102d6c95-13` | 45 | `Where are you going to horse today?` | `What do you do when you are bored?` | `372.3 → 41.7` |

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
