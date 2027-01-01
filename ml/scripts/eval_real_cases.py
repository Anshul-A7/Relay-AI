"""Real-life evaluation cases across:
1. RMCII (glosl-holistic-543x4-v1 + FLAN-T5-small) on held-out real GloSL dev sentences
   (unconstrained beam-4, diagnostic min_new_tokens=6, teacher-forced token NLL/PPL/top-1/top-5).
2. Resume integrity check of last.pt (read-only; does NOT mutate last.pt or best.pt).
3. Production isolated ONNX + SegmenterV2 (960px q=90) real-life everyday sign cases from
   audit/replay_v2_960/replay_520.jsonl.
4. RGB DINOv2 + 553x4 verification record summary.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from transformers import AutoTokenizer

from islml.rmcii import RMCIIConfig, RMCIIModel, SCHEMA_GLOSL_543
from islml.rmcii.datasets import GloslPoseTarDataset, collate_glosl

ROOT = Path(r"C:\Relay")
OUT_JSON = ROOT / "audit/data_quality/real_life_eval_cases.json"


def run_rmcii_cases(run_subdir: str = "rmcii_glosl_flant5_small_v2") -> dict:
    ckpt_dir = ROOT / "models/experiments/relay_final" / run_subdir
    best_pt = ckpt_dir / "best.pt"
    last_pt = ckpt_dir / "last.pt"

    # 1. Read-only resume integrity verification on last.pt
    last_st = torch.load(last_pt, map_location="cpu", weights_only=True)
    cfg = RMCIIConfig(**last_st["config"])
    model = RMCIIModel(cfg)
    model.load_state_dict(last_st["model"])
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("t5.")]
    dec_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("t5.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 5e-4}, {"params": dec_params, "lr": 1e-4}], weight_decay=0.01)
    opt.load_state_dict(last_st["opt"])
    resume_check = {
        "last_pt_loaded_weights_only": True,
        "last_pt_epoch": int(last_st["epoch"]),
        "last_pt_best_val_loss": round(float(last_st["best_val_loss"]), 4),
        "optimizer_param_groups": len(opt.param_groups),
        "optimizer_state_tensors": len(opt.state),
        "history_len": len(last_st.get("history", [])),
    }

    # 2. Load BEST checkpoint for real held-out GloSL sentence tests
    best_st = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_st["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    tok = AutoTokenizer.from_pretrained("google/flan-t5-small", local_files_only=True)

    dv_ds = GloslPoseTarDataset(
        [ROOT / "data/glosl_sample/dev-00000.tar"],
        ROOT / "audit/data_quality/continuous_isl/annotations.csv",
        max_frames=128,
        target_stride=2,
        limit=160,
    )
    # Pick 8 diverse real-life English sentences (>=5 words) from held-out dev shard
    chosen = [i for i, e in enumerate(dv_ds.entries) if len(e[3].split()) >= 5][:8]
    batch = collate_glosl([dv_ds[i] for i in chosen], tokenizer=tok, max_label_tokens=40)

    with torch.no_grad():
        enc = model.encode_sequence(
            lengths=batch["lengths"].to(dev),
            pose=batch["poses"].to(dev),
            pose_schema=SCHEMA_GLOSL_543,
        )
        # Unconstrained beam-4 (standard, NO min_new_tokens!)
        gen_free = model.generate_translation(enc["memory"], enc["enc_pad"], max_new_tokens=28, num_beams=4)
        proj = model._project_memory(enc["memory"])
        from transformers.modeling_outputs import BaseModelOutput
        dec_in = torch.full((len(chosen), 1), tok.pad_token_id, dtype=torch.long, device=dev)
        tf_out = model.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=proj),
            attention_mask=(~enc["enc_pad"]).long(),
            labels=batch["labels"].to(dev),
        )
        s0_out = model.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=proj),
            attention_mask=(~enc["enc_pad"]).long(),
            decoder_input_ids=dec_in,
        )
        s0_mean = s0_out.logits[:, 0].mean(dim=0)
        topv, topi = s0_mean.topk(10)
        top10 = [
            {"id": int(i), "token": tok.decode([int(i)]), "mean_logit": round(float(v), 3)}
            for i, v in zip(topi.tolist(), topv.tolist())
        ]

        # Per-sample teacher-forced CE loss & perplexity + token top-1/top-5
        tf_logits = tf_out.logits
        labels = batch["labels"].to(dev)
        valid = labels != -100
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        tok_nll = loss_fn(tf_logits.reshape(-1, tf_logits.size(-1)), labels.reshape(-1)).reshape(labels.shape)
        t1_hit = ((tf_logits.argmax(dim=-1) == labels) & valid).sum().item()
        t5_hit = ((tf_logits.topk(5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1) & valid).sum().item()
        n_tok = max(int(valid.sum().item()), 1)

        free_txt = tok.batch_decode(gen_free, skip_special_tokens=True)

        # Also check causal streaming forward pass parity (no NaN, valid shapes)
        stream = model.forward_streaming_chunk(
            lengths=batch["lengths"][:2].to(dev),
            pose=batch["poses"][:2].to(dev),
            pose_schema=SCHEMA_GLOSL_543,
        )
        streaming_ok = bool(torch.isfinite(stream["memory"]).all().item())

        cases = []
        for idx in range(len(chosen)):
            m = valid[idx]
            nll = float(tok_nll[idx][m].mean().item())
            cases.append({
                "clip_id": batch["ids"][idx],
                "frames_after_stride2": int(batch["lengths"][idx].item()),
                "reference": batch["texts"][idx],
                "unconstrained_beam4": free_txt[idx],
                "teacher_forced_nll": round(nll, 4),
                "teacher_forced_ppl": round(float(math.exp(min(nll, 20.0))), 1),
            })

    return {
        "run_dir": run_subdir,
        "resume_check": resume_check,
        "proj_mem_std": round(float(proj.std().item()), 4),
        "step0_top10_mean_logits": top10,
        "teacher_forced_summary_8_real_sentences": {
            "tokens_evaluated": n_tok,
            "mean_nll": round(float(tf_out.loss.item()), 4),
            "perplexity": round(float(math.exp(min(float(tf_out.loss.item()), 20.0))), 1),
            "token_top1": round(t1_hit / n_tok, 4),
            "token_top5": round(t5_hit / n_tok, 4),
        },
        "causal_streaming_finite_check": streaming_ok,
        "rmcii_real_dev_cases": cases,
    }


def run_live_mov_cases() -> dict:
    jsonl = ROOT / "audit/replay_v2_960/replay_520.jsonl"
    target_labels = [
        "hello", "how are you", "thank you", "good morning",
        "hospital", "doctor", "school", "library",
        "university", "friend", "mother", "father",
    ]
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    picked = []
    # Prefer held-out test split clips first, then val, then train
    for lbl in target_labels:
        matches = [r for r in rows if r.get("label") == lbl]
        matches.sort(key=lambda r: {"test": 0, "val": 1, "train": 2}.get(r.get("split", "train"), 3))
        if matches:
            r = matches[0]
            picked.append({
                "label": lbl,
                "split": r.get("split"),
                "clip": r.get("video", ""),
                "mae_xy": (r.get("parity") or {}).get("mae_xy"),
                "raw_frames": r.get("raw_frames"),
                "v2_kept_frames": (r.get("v2") or {}).get("raw_frames"),
                "v2_duration_ms": (r.get("v2") or {}).get("duration_ms"),
                "offline_exp": (r.get("offline") or {}).get("exp"),
                "v2_exp": (r.get("v2") or {}).get("exp"),
                "offline_lite": (r.get("offline") or {}).get("lite"),
                "v2_lite": (r.get("v2") or {}).get("lite"),
            })
    return {
        "source": "audit/replay_v2_960/replay_520.jsonl",
        "capture_profile": "960px JPEG q=90 + SegmenterV2 envelope",
        "cases": picked,
    }


def main() -> None:
    rmcii = run_rmcii_cases()
    mov = run_live_mov_cases()
    rgb553 = json.loads((ROOT / "audit/data_quality/rmcii_dinov2_553_verify.json").read_text(encoding="utf-8"))
    out = {
        "rmcii_glosl_pilot": rmcii,
        "live_include_960_v2": mov,
        "rgb_dinov2_553_verify": rgb553,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SAVED:", OUT_JSON)
    print("RESUME CHECK:", rmcii["resume_check"])
    print("PROJ_MEM_STD:", rmcii["proj_mem_std"])
    print("TF SUMMARY:", rmcii["teacher_forced_summary_8_real_sentences"])
    print("STEP0 TOP5:", rmcii["step0_top10_mean_logits"][:5])
    for c in rmcii["rmcii_real_dev_cases"][:4]:
        print(f"  [GloSL v2] ref={c['reference']!r} | free={c['unconstrained_beam4']!r} | ppl={c['teacher_forced_ppl']}")
    print(f"LIVE MOV CASES: {len(mov['cases'])} real everyday signs extracted")


if __name__ == "__main__":
    main()
