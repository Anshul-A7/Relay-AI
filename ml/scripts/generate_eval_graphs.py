"""Generate crisp high-contrast evaluation graphs for Relay RMCII & Phase 2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\Relay")
OUT = ROOT / "audit/graphs"
ART = Path(r"C:\Users\anshu\.gemini\antigravity\brain\7bdf94c0-6d32-4642-a80a-f5ee67b9f789")
OUT.mkdir(parents=True, exist_ok=True)

# Clean minimalist editorial styling
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
})

BLK = "#111111"
GRY = "#888888"
LTG = "#CCCCCC"
ACC = "#0D6E6E"
WRN = "#B83B3B"


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    p1 = OUT / name
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    if ART.exists():
        fig.savefig(ART / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("SAVED GRAPH:", p1, f"({p1.stat().st_size} B)")


def graph_01_live_replay_parity() -> None:
    old = json.loads((ROOT / "audit/replay/replay_520_metrics.json").read_text(encoding="utf-8"))
    new = json.loads((ROOT / "audit/replay_v2_960/replay_520_metrics.json").read_text(encoding="utf-8"))

    labels = ["Offline\nExp", "Offline\nLite", "SegV1\nExp", "SegV1\nLite", "SegV2\nExp", "SegV2\nLite"]
    keys = ["offline_exp", "offline_lite", "v1_exp", "v1_lite", "v2_exp", "v2_lite"]

    old_acc = [old["all"][k]["accuracy"] * 100 for k in keys]
    old_lo = [(old["all"][k]["accuracy"] - old["all"][k]["ci95"][0]) * 100 for k in keys]
    old_hi = [(old["all"][k]["ci95"][1] - old["all"][k]["accuracy"]) * 100 for k in keys]

    new_acc = [new["all"][k]["accuracy"] * 100 for k in keys]
    new_lo = [(new["all"][k]["accuracy"] - new["all"][k]["ci95"][0]) * 100 for k in keys]
    new_hi = [(new["all"][k]["ci95"][1] - new["all"][k]["accuracy"]) * 100 for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    b1 = ax1.bar(x - w / 2, old_acc, w, yerr=[old_lo, old_hi], capsize=3, color=LTG, edgecolor=BLK, linewidth=0.8, label="Old: 640px JPEG q=75 + Draft V2")
    b2 = ax1.bar(x + w / 2, new_acc, w, yerr=[new_lo, new_hi], capsize=3, color=ACC, edgecolor=BLK, linewidth=0.8, label="New: 960px JPEG q=90 + Final V2")
    for bars, his in ((b1, old_hi), (b2, new_hi)):
        for bar, hi in zip(bars, his):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + hi + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(55, 109)
    ax1.set_ylabel("Top-1 Accuracy (%, n=520 MOVs, 95% Wilson CI)")
    ax1.set_title("Full 520-Video Live Replay Parity (INCLUDE 30-Sign Subset)")
    ax1.legend(loc="lower left", frameon=True, edgecolor=BLK, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Parity XY drift panel
    px_labels = ["Median MAE\n(XY)", "P95 MAE\n(XY)"]
    px_old = [old["parity_xy"]["median_mae_xy"], old["parity_xy"]["p95_mae_xy"]]
    px_new = [new["parity_xy"]["median_mae_xy"], new["parity_xy"]["p95_mae_xy"]]
    xp = np.arange(len(px_labels))
    p1 = ax2.bar(xp - w / 2, px_old, w, color=LTG, edgecolor=BLK, linewidth=0.8, label="640px q=75")
    p2 = ax2.bar(xp + w / 2, px_new, w, color=BLK, edgecolor=BLK, linewidth=0.8, label="960px q=90")
    for bars in (p1, p2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(px_labels)
    ax2.set_ylim(0, 0.145)
    ax2.set_ylabel("Landmark XY MAE vs Offline Cache (lower = better)")
    ax2.set_title("Perception Drift Reduction (2.27× Tighter)")
    ax2.legend(loc="upper left", frameon=True, edgecolor=BLK, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save(fig, "graph_01_live_replay_parity.png")


def graph_02_phase2_b4_experiments() -> None:
    exp_dir = ROOT / "models/experiments/isolated_v2"
    order = ["v1_base_s0", "v1_bal_s0", "v1_bal_s1", "v1_bal_s2", "v2_geom_s0"]
    names, top1, macro_f1, bal_acc, ece = [], [], [], [], []
    for k in order:
        ev = json.loads((exp_dir / k / "eval_report.json").read_text(encoding="utf-8"))
        names.append(k.replace("_", "\n"))
        top1.append(ev["test"]["top1"] * 100)
        macro_f1.append(ev["test"]["macro_f1"] * 100)
        bal_acc.append(ev["test"]["balanced_accuracy"] * 100)
        ece.append(ev["test"]["ece"])

    x = np.arange(len(names))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [2.0, 1.0]})

    ax1.bar(x - w, top1, w, color=BLK, edgecolor=BLK, label="Test Top-1")
    ax1.bar(x, macro_f1, w, color=ACC, edgecolor=BLK, linewidth=0.7, label="Test Macro-F1")
    ax1.bar(x + w, bal_acc, w, color=LTG, edgecolor=BLK, linewidth=0.7, label="Balanced Acc")
    for xi, t in zip(x, top1):
        ax1.text(xi - w, t + 0.5, f"{t:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(85, 99)
    ax1.set_ylabel("Score (%, demo test n=100, 30 signs)")
    ax1.set_title("Phase 2 Isolated Experiments (B4 Cache-Only)")
    ax1.legend(loc="lower right", frameon=True, edgecolor=BLK, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars = ax2.bar(x, ece, 0.55, color=[GRY, GRY, GRY, GRY, ACC], edgecolor=BLK, linewidth=0.8)
    for bar, v in zip(bars, ece):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 0.105)
    ax2.set_ylabel("Test ECE (lower = better calibrated)")
    ax2.set_title("Calibration Error (v2_geom_s0 Best)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save(fig, "graph_02_phase2_b4_experiments.png")


def graph_03_rmcii_training_and_collapse() -> None:
    v1 = json.loads((ROOT / "models/experiments/relay_final/rmcii_glosl_flant5_small_v1/eval_report.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "models/experiments/relay_final/rmcii_glosl_flant5_small_v2/eval_report.json").read_text(encoding="utf-8"))
    rc = json.loads((ROOT / "audit/data_quality/real_life_eval_cases.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.3, 1.25, 0.95]})

    # Panel 1: v1 vs v2 train & dev loss curves
    e1 = [r["epoch"] for r in v1["history"]]
    e2 = [r["epoch"] for r in v2["history"]]
    ax1.plot(e1, [r["train_loss"] for r in v1["history"]], "--o", color=GRY, linewidth=1.6, markersize=4.5, label="v1 Train (LayerNorm std=1.0)")
    ax1.plot(e1, [r["val_loss"] for r in v1["history"]], "--s", color=WRN, linewidth=1.8, markersize=4.5, label="v1 Dev (best: 6.26)")
    ax1.plot(e2, [r["train_loss"] for r in v2["history"]], "-o", color=BLK, linewidth=2.1, markersize=4.5, label="v2 Train (RMSNorm std=0.10)")
    ax1.plot(e2, [r["val_loss"] for r in v2["history"]], "-s", color=ACC, linewidth=2.2, markersize=4.5, label="v2 Dev (best: 4.42)")
    best_i = int(np.argmin([r["val_loss"] for r in v2["history"]]))
    ax1.scatter([e2[best_i]], [v2["history"][best_i]["val_loss"]], s=110, facecolors="none", edgecolors=ACC, linewidths=2.2, zorder=5)
    ax1.set_xticks(range(1, 11))
    ax1.set_ylim(1.7, 6.8)
    ax1.set_xlabel("Epoch (resumed live from ep 2 in v2)")
    ax1.set_ylabel("Cross-Entropy Loss (FLAN-T5-small)")
    ax1.set_title("RMCII v1 vs v2 Loss Curves (-1.84 Dev Loss)")
    ax1.legend(loc="upper right", frameon=True, edgecolor=BLK, fontsize=7.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: v2 healthy Step-0 token distribution (EOS no longer wins!)
    top10 = rc["rmcii_glosl_pilot"]["step0_top10_mean_logits"]
    toks = [repr(x["token"]) if x["token"].strip() == "" else x["token"] for x in top10]
    vals = [x["mean_logit"] for x in top10]
    base_x = min(vals) - 1.5
    widths = [v - base_x for v in vals]
    y = np.arange(len(toks))[::-1]
    colors = [WRN if x["id"] == 1 else ACC if i == 0 else LTG for i, x in enumerate(top10)]
    ax2.barh(y, widths, left=base_x, color=colors, edgecolor=BLK, linewidth=0.7)
    ax2.set_yticks(y)
    ax2.set_yticklabels(toks, fontsize=8.8)
    ax2.set_xlim(base_x, max(vals) + 2.4)
    for yi, v, item in zip(y, vals, top10):
        tag = "  (EOS)" if item["id"] == 1 else ""
        ax2.text(v + 0.08, yi, f"{v:.2f}{tag}", va="center", ha="left", fontsize=7.8, fontweight="bold" if item["id"] == 1 or v == max(vals) else "normal", color=WRN if item["id"] == 1 else BLK)
    ax2.set_xlabel("Mean Step-0 Raw Logit (v2 Fixed)")
    ax2.set_title("v2 Step-0 Logits: Real Words Beat </s>")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: Honest v1 vs v2 held-out clean (>=3w, n=102) metrics
    m_lbls = ["BLEU", "ROUGE-L", "chrF++", "Non-Empty\n(%/10)"]
    m_v1 = [0.0, 0.0, 0.0, 0.0]
    m_v2 = [
        v2["metrics_dev_clean_ge3w"]["bleu"],
        v2["metrics_dev_clean_ge3w"]["rouge_l"],
        v2["metrics_dev_clean_ge3w"]["chrf_pp"],
        v2["non_empty_rate"] * 10.0,
    ]
    xm = np.arange(len(m_lbls))
    w = 0.36
    ax3.bar(xm - w / 2, m_v1, w, color=LTG, edgecolor=BLK, linewidth=0.7, label="v1 (collapsed)")
    b2 = ax3.bar(xm + w / 2, m_v2, w, color=ACC, edgecolor=BLK, linewidth=0.7, label="v2 (0.5% pilot)")
    for bar, v, lbl in zip(b2, m_v2, ["0.27", "3.99", "8.03", "100%"]):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.25, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(m_lbls, fontsize=8.3)
    ax3.set_ylim(0, 12.2)
    ax3.set_ylabel("Score (n=102 clean dev sentences)")
    ax3.set_title("v1 vs v2 Held-Out Pilot Metrics")
    ax3.legend(loc="upper left", frameon=True, edgecolor=BLK, fontsize=7.8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    _save(fig, "graph_03_rmcii_training_and_collapse.png")


def graph_04_per_sign_replay_960() -> None:
    d = json.loads((ROOT / "audit/replay_v2_960/replay_520_metrics.json").read_text(encoding="utf-8"))
    per = d.get("per_class", {})
    if not per:
        print("SKIP graph_04: no per_class key")
        return
    signs = sorted(per.keys(), key=lambda s: (per[s]["v2_lite"] / max(per[s]["n"], 1), s))
    y = np.arange(len(signs))
    v1_l = [100 * per[s]["v1_lite"] / max(per[s]["n"], 1) for s in signs]
    v2_l = [100 * per[s]["v2_lite"] / max(per[s]["n"], 1) for s in signs]
    off_l = [100 * per[s]["off_lite"] / max(per[s]["n"], 1) for s in signs]

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    h = 0.28
    ax.barh(y - h, v1_l, h, color=LTG, edgecolor=BLK, linewidth=0.5, label="SegV1 Lite (960px q=90)")
    ax.barh(y, v2_l, h, color=ACC, edgecolor=BLK, linewidth=0.5, label="SegV2 Lite (960px q=90)")
    ax.scatter(off_l, y + h, color=BLK, s=16, zorder=4, label="Offline Lite Cache Upper Bound")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} (n={per[s]['n']})" for s in signs], fontsize=8.5)
    ax.set_xlim(0, 106)
    ax.set_xlabel("Top-1 Accuracy (%)")
    ax.set_title("Per-Sign Accuracy — Full 520-MOV Replay at 960px JPEG q=90 (Sorted by SegV2 Lite)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=True, edgecolor=BLK, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, "graph_04_per_sign_replay_960.png")


def graph_05_data_and_rgb_verify() -> None:
    rgb = json.loads((ROOT / "audit/data_quality/rmcii_dinov2_553_verify.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: GloSL corpus metadata completeness & split volume
    cats = ["id / text\n/ pose_file", "video_ref\n(disjoint)", "gloss\nlabels", "signer\nIDs", "raw video\nfiles"]
    present_pct = [100.0, 99.97, 0.0, 0.0, 0.0]
    cols = [ACC, ACC, WRN, WRN, WRN]
    bars = ax1.bar(cats, present_pct, color=cols, edgecolor=BLK, linewidth=0.8)
    for bar, v in zip(bars, present_pct):
        lbl = f"{v:.2f}%" if 0 < v < 100 else f"{v:.1f}%"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.5, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Field Completeness (%, n=126,846 rows)")
    ax1.set_title("pedroodb/glosl-isl Metadata Completeness Audit")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Real DINOv2 + canonical 553x4 verification on INCLUDE MVI_0029.MOV
    regs = ["Upper\nBody", "Face", "Left\nHand", "Right\nHand", "RGB\nGate", "Pose\nGate"]
    vals = [x * 100 for x in rgb["region_mask_means"]] + [
        rgb["gate_diag"]["rgb_gate_mean"] * 100,
        rgb["gate_diag"]["pose_gate_mean"] * 100,
    ]
    rcols = [BLK, BLK, BLK, BLK, ACC, GRY]
    rbars = ax2.bar(regs, vals, color=rcols, edgecolor=BLK, linewidth=0.8)
    for bar, v in zip(rbars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Presence / Mean Fusion Gate (%)")
    ax2.set_title("RMCII DINOv2 + 553×4 Verification (hello/MVI_0029.MOV)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save(fig, "graph_05_data_and_rgb_verify.png")


def main() -> None:
    graph_01_live_replay_parity()
    graph_02_phase2_b4_experiments()
    graph_03_rmcii_training_and_collapse()
    graph_04_per_sign_replay_960()
    graph_05_data_and_rgb_verify()


if __name__ == "__main__":
    main()
