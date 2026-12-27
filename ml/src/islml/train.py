"""Training: self-supervised pretraining then multi-task supervised training, resumable."""
from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import records as R
from .data.dataset import VIDEO_KEYS, SignDataset, collate
from .metrics import bleu, error_rate
from .model import PAD, ModelConfig, SignModel, ctc_greedy, parameter_count, preset
from .text import TextTokenizer


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def pretrain_loss(model: SignModel, batch: dict, mask_ratio: float = 0.4) -> torch.Tensor:
    """Hide whole time spans in every cue and predict their keypoints from context."""
    b, t = batch["mask"].shape[:2]
    spans = torch.rand(b, (t + 7) // 8, device=batch["mask"].device) < mask_ratio
    hidden = spans.repeat_interleave(8, 1)[:, :t]
    target = batch["keypoints"].float().flatten(2)
    masked = dict(batch)
    for k in (*VIDEO_KEYS, "keypoints"):
        masked[k] = batch[k].masked_fill(hidden.view(b, t, *([1] * (batch[k].dim() - 2))), 0)
    masked["mask"] = batch["mask"] & ~hidden[..., None]
    memory, _ = model.encode(masked)
    pred = model.kp_recon(memory).reshape(b, memory.shape[1] * 2, -1)[:, :t]
    weight = hidden & (torch.arange(t, device=hidden.device)[None] < batch["lengths"][:, None])
    loss = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
    return (loss * weight).sum() / weight.sum().clamp(min=1)


def supervised_loss(model: SignModel, batch: dict) -> torch.Tensor:
    memory, pad = model.encode(batch)
    loss = memory.sum() * 0
    lengths = (~pad).sum(1)
    rows = [i for i, seq in enumerate(batch["ctc"]) if seq and len(seq) <= int(lengths[i])]
    if rows:
        logp = model.ctc_head(memory[rows]).float().log_softmax(-1).transpose(0, 1)
        targets = torch.tensor([g for i in rows for g in batch["ctc"][i]], device=memory.device)
        sizes = torch.tensor([len(batch["ctc"][i]) for i in rows], device=memory.device)
        loss = loss + F.ctc_loss(logp, targets, lengths[rows], sizes, zero_infinity=True)
    isolated = batch["cls"] >= 0
    if isolated.any():
        loss = loss + F.cross_entropy(model.classify(memory[isolated], pad[isolated]), batch["cls"][isolated],
                                      label_smoothing=0.1)
    text = batch["text"]
    if text is not None and model.decoder is not None:
        rows = [i for i in range(len(text)) if text[i, 0] != PAD]
        logits = model.decode(text[rows, :-1], memory[rows], pad[rows])
        loss = loss + F.cross_entropy(logits.flatten(0, 1).float(), text[rows, 1:].flatten(),
                                      ignore_index=PAD, label_smoothing=0.1)
    return loss


@torch.no_grad()
def evaluate(model: SignModel, loader: DataLoader, device: torch.device, glosses: list[str],
             tokenizer: TextTokenizer | None) -> dict:
    model.eval()
    correct = total = 0
    refs_g: list[list[int]] = []
    hyps_g: list[list[int]] = []
    refs_t: list[str] = []
    hyps_t: list[str] = []
    confidences: list[float] = []
    accepted: list[bool] = []
    for batch in loader:
        batch = to_device(batch, device)
        memory, pad = model.encode(batch)
        ctc = model.ctc_head(memory)
        cls = model.classify(memory, pad).argmax(-1)
        for i in range(len(batch["cls"])):
            n = int((~pad[i]).sum())
            if batch["ctc"][i]:
                hyp, conf = ctc_greedy(ctc[i, :n])
                ref = [g - 1 for g in batch["ctc"][i]]
                refs_g.append(ref)
                hyps_g.append(hyp)
                confidences.append(conf)
                accepted.append(hyp == ref)
            if batch["cls"][i] >= 0:
                total += 1
                correct += int(cls[i] == batch["cls"][i])
            if batch["text"] is not None and tokenizer and model.decoder and batch["text"][i, 0] != PAD:
                ids, _ = model.beam_search(memory[i:i + 1, :n], pad[i:i + 1, :n])
                ref_ids = [t for t in batch["text"][i].tolist() if t > 2]
                refs_t.append(tokenizer.decode(ref_ids))
                hyps_t.append(tokenizer.decode(ids))
    result: dict = {"samples": len(loader.dataset)}  # type: ignore[arg-type]
    if total:
        result["isolated_top1"] = correct / total
    if refs_g:
        result["gloss_error_rate"] = error_rate(refs_g, hyps_g)
    if refs_t:
        result["bleu4"] = bleu(refs_t, hyps_t)
    result["_confidences"], result["_correct"] = confidences, accepted
    return result


def score(metrics: dict) -> float:
    """Higher is better."""
    if "bleu4" in metrics:
        return metrics["bleu4"] - 100 * metrics.get("gloss_error_rate", 0)
    return -metrics.get("gloss_error_rate", 1.0)


def train(manifests: list[Path], cache: Path, out: Path, config: str = "base", epochs: int = 40,
          pretrain_epochs: int = 5, batch_size: int = 4, accumulate: int = 4, lr: float = 3e-4,
          stitch: float = 0.3, vocab_size: int = 8000, workers: int = 2, device: str = "auto",
          max_minutes: float = 0) -> Path:
    torch.manual_seed(0)
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       "cpu" if device == "auto" else device)
    records = [r for m in manifests for r in R.read(m)]
    if len({r.lane for r in records}) != 1:
        raise ValueError("data lanes must not be mixed in one run")
    lane = records[0].lane
    for name in {r.dataset for r in records}:
        R.require_rights(name, lane)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    tok_path = out / "tokenizer.json"
    texts = [r.text for r in records if r.split == "train" and r.text]
    if state:
        cfg, glosses = ModelConfig.from_dict(state["config"]), state["glosses"]
        tokenizer = TextTokenizer.load(tok_path) if cfg.vocab_size else None
    else:
        glosses = sorted({g for r in records if r.split == "train"
                          for g in ([r.label] if r.label else r.gloss or [])}) or ["<none>"]
        tokenizer = TextTokenizer.train(texts, vocab_size) if texts else None
        if tokenizer:
            tokenizer.save(tok_path)
        cfg = preset(config, len(glosses), tokenizer.size if tokenizer else 0)

    def loader(split: str, training: bool) -> DataLoader:
        ds = SignDataset([r for r in records if r.split == split], cache, cfg.body_size, cfg.part_size,
                         glosses, tokenizer, training, stitch if training else 0.0)
        return DataLoader(ds, batch_size, shuffle=training and len(ds) > 0, num_workers=workers,
                          collate_fn=partial(collate, max_text=cfg.max_text_len), pin_memory=dev.type == "cuda")

    train_loader, val_loader = loader("train", True), loader("val", False)
    if not len(train_loader.dataset):  # type: ignore[arg-type]
        raise SystemExit("no cached training samples: run `python -m islml extract` first")
    model = SignModel(cfg).to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total_epochs = pretrain_epochs + epochs
    steps = max(1, -(-len(train_loader) // accumulate)) * total_epochs
    warmup = max(1, min(500, steps // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warmup, 0.5 * (1 + torch.cos(torch.tensor(
            min(1.0, max(0, s - warmup) / max(1, steps - warmup)) * torch.pi)).item())))
    start, best = 0, float("-inf")
    if state:
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        start, best = state["epoch"], state["best"]
    print(f"model {cfg.name}: {parameter_count(model) / 1e6:.1f}M parameters on {dev}; "
          f"splits {R.split_report(records)}")
    began = time.monotonic()
    for epoch in range(start, total_epochs):
        model.train()
        pre = epoch < pretrain_epochs
        running = 0.0
        optimiser.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            batch = to_device(batch, dev)
            with torch.autocast(dev.type, torch.float16, enabled=amp):
                loss = pretrain_loss(model, batch) if pre else supervised_loss(model, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            scaler.scale(loss / accumulate).backward()
            running += float(loss.detach())
            if step % accumulate == 0 or step == len(train_loader):
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                schedule.step()
        metrics: dict = {}
        if not pre and len(val_loader.dataset):  # type: ignore[arg-type]
            metrics = {k: v for k, v in evaluate(model, val_loader, dev, glosses, tokenizer).items()
                       if not k.startswith("_")}
        print(json.dumps({"epoch": epoch + 1, "stage": "pretrain" if pre else "supervised",
                          "loss": round(running / len(train_loader), 4), **metrics}), flush=True)
        improved = bool(metrics) and score(metrics) > best
        best = score(metrics) if improved else best
        checkpoint = {"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                      "schedule": schedule.state_dict(), "config": cfg.to_dict(), "glosses": glosses,
                      "epoch": epoch + 1, "best": best, "lane": lane}
        torch.save(checkpoint, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        if improved or (not pre and not len(val_loader.dataset)):  # type: ignore[arg-type]
            torch.save({k: checkpoint[k] for k in ("model", "config", "glosses", "lane")}, out / "best.pt")
        if max_minutes and (time.monotonic() - began) / 60 > max_minutes:
            print("time limit reached; re-run the same command to resume")
            break
    return out / ("best.pt" if (out / "best.pt").exists() else "last.pt")
