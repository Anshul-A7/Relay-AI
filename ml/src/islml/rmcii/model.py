"""Relay Multimodal Continuous ISL Interpreter (RMCII) — Final Upgraded Core Model.

Retains the verified FLAN-T5 RMSNorm encoder-scale bridge (~0.11 std) while integrating:
- DINOv3 Base (primary, gated) / DINOv2 Base (fallback) with landmark-grounded boxes & shared crops
- Structured hierarchical graph pose encoders (553, 543, legacy 81) with FaceMesh topology & real dt
- Region-aligned token cross-modal fusion with hard all-missing frame rejection
- Strictly causal stateful TemporalConformerEncoder + LongSequenceWindowAggregator
- Unreduced per-example/per-token quality-weighted translation loss helper
- Explicit head_status() reporting trained vs structural/untrained heads honestly
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

from .fusion_temporal import (
    LongSequenceWindowAggregator,
    RegionAlignedCrossModalFusion,
    StreamingState,
    TemporalConformerEncoder,
)
from .pose_encoders import HierarchicalHolisticPoseEncoder, LegacyInclude81Encoder, NORMALIZER_VERSION
from .schemas import CROPPER_VERSION, SCHEMA_GLOSL_543, SCHEMA_HOLISTIC_553, SCHEMA_LEGACY_INC81
from .visual_backbone import DINOVisualBackbone


@dataclass(frozen=True)
class RMCIIConfig:
    name: str = "rmcii_final_v1"
    d_model: int = 256
    nhead: int = 4
    conformer_layers: int = 4
    temporal_stride: int = 2
    dropout: float = 0.15
    # Visual backbone
    use_rgb: bool = False
    vision_model: str = "facebook/dinov2-base"
    vision_revision: str | None = "f9e44c814b77"
    vision_pretrained: bool = True
    vision_chunk_size: int = 4
    vision_mode: str = "global_plus_roi"   # "global_plus_roi" | "global_plus_crops"
    vision_lora_blocks: int = 0
    vision_lora_r: int = 8
    freeze_vision: bool = True
    local_files_only: bool = False
    # Pretrained English decoder (FLAN-T5)
    use_decoder: bool = True
    decoder_model: str = "google/flan-t5-base"
    decoder_revision: str | None = "7bcac572ce56"
    decoder_pretrained: bool = True
    freeze_decoder_embeddings: bool = True
    max_target_tokens: int = 128
    # Task head sizes
    num_isolated_classes: int = 262
    num_gloss_classes: int = 0
    num_fingerspell_chars: int = 38
    num_non_manual: int = 8
    # Explicit provenance / versioning (Spec Section 1.2.E)
    pose_schema: str = SCHEMA_GLOSL_543
    cropper_version: str = CROPPER_VERSION
    normalizer_version: str = NORMALIZER_VERSION
    frame_rate_policy: str = "native_fps_with_timestamps"
    causal_context: int = 256
    window_frames: int = 256
    window_overlap: int = 64
    rights_lane: str = "research_noncommercial"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_quality_weighted_translation_loss(
    logits: Tensor,
    labels: Tensor,
    quality_weights: Tensor,
    label_smoothing: float = 0.0,
    validate_values: bool = True,
) -> tuple[Tensor, Tensor]:
    """Exact per-example and per-token quality-weighted cross-entropy (Spec Section 1.2.G.8).

    Args:
      logits:          [B, L, V]
      labels:          [B, L] with -100 on ignored/pad positions
      quality_weights: [B] float (0.0 => excluded; raises if entire batch is unusable)
    Returns:
      (weighted_scalar_loss, per_example_loss [B])
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(f"Expected logits [B,L,V] and labels [B,L], got {tuple(logits.shape)} and {tuple(labels.shape)}")
    if logits.shape[:2] != labels.shape:
        raise ValueError(f"Logit/label sequence shapes differ: {tuple(logits.shape[:2])} vs {tuple(labels.shape)}")
    if quality_weights.ndim != 1 or quality_weights.shape[0] != labels.shape[0]:
        raise ValueError("quality_weights must be a [B] tensor aligned with the examples")
    if not 0.0 <= float(label_smoothing) < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    token_loss = F.cross_entropy(
        logits.float().transpose(1, 2),
        labels,
        ignore_index=-100,
        reduction="none",
        label_smoothing=label_smoothing,
    )  # [B, L]
    valid_tokens = labels.ne(-100)
    tok_counts = valid_tokens.sum(dim=1)
    per_example_loss = (token_loss * valid_tokens).sum(dim=1) / tok_counts.clamp_min(1)
    weights = quality_weights.to(per_example_loss.device, dtype=per_example_loss.dtype)
    if validate_values:
        if not torch.isfinite(weights).all() or torch.any(weights < 0):
            raise ValueError("quality_weights must be finite and non-negative")
    usable = (weights > 0) & (tok_counts > 0)
    if validate_values and not bool(usable.any()):
        raise RuntimeError("Batch contains no usable translation targets")
    weighted_sum = (per_example_loss * weights * usable.to(per_example_loss.dtype)).sum()
    # Divide by the count of eligible examples, not sum(weights). A conventional
    # weighted-mean denominator would cancel a uniform 0.20 weak_auto weight and
    # train an all-weak batch at full strength. This preserves absolute confidence
    # attenuation while still excluding zero-weight/unlabelled records.
    weighted_denom = usable.to(per_example_loss.dtype).sum().clamp_min(1.0)
    weighted = weighted_sum / weighted_denom
    return weighted, per_example_loss


class RMCIIModel(nn.Module):
    def __init__(self, cfg: RMCIIConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Distinct schema-specific pose encoders (never conflate schemas)
        self.pose553_enc = HierarchicalHolisticPoseEncoder(553, 478, d, cfg.dropout)
        self.pose543_enc = HierarchicalHolisticPoseEncoder(543, 468, d, cfg.dropout)
        self.pose81_enc = LegacyInclude81Encoder(d, cfg.dropout)

        # Optional landmark-grounded DINOv3/DINOv2 visual backbone
        self.visual: DINOVisualBackbone | None = (
            DINOVisualBackbone(
                model_name=cfg.vision_model,
                revision=cfg.vision_revision,
                d_out=d,
                chunk_size=cfg.vision_chunk_size,
                pretrained=cfg.vision_pretrained,
                freeze_backbone=cfg.freeze_vision,
                lora_blocks=cfg.vision_lora_blocks,
                lora_r=cfg.vision_lora_r,
                mode=cfg.vision_mode,
                local_files_only=cfg.local_files_only,
            )
            if cfg.use_rgb else None
        )

        self.fusion = RegionAlignedCrossModalFusion(d, cfg.nhead, cfg.dropout)
        self.temporal = TemporalConformerEncoder(
            d, cfg.nhead, cfg.conformer_layers, cfg.temporal_stride, cfg.dropout,
            max_cache_len=cfg.causal_context,
        )
        self.long_window = LongSequenceWindowAggregator(
            self.temporal, window_frames=cfg.window_frames, overlap_frames=cfg.window_overlap,
        )

        # Auxiliary task heads (only trained/exposed when real annotations exist!)
        self.activity_head = nn.Linear(d, 4)
        self.boundary_head = nn.Linear(d, 3)
        self.spotting_head = nn.Linear(d, 1)
        self.isolated_attn = nn.Linear(d, 1)
        self.isolated_head = nn.Linear(d, cfg.num_isolated_classes)
        self.gloss_head: nn.Linear | None = (
            nn.Linear(d, cfg.num_gloss_classes + 1) if cfg.num_gloss_classes > 0 else None
        )
        self.fingerspell_head = nn.Linear(d, cfg.num_fingerspell_chars + 1)
        self.non_manual_head = nn.Linear(d, cfg.num_non_manual)

        # Track honestly which heads have actually received verified supervision
        self.trained_heads: dict[str, bool] = {
            "activity": False,
            "boundary": False,
            "spotting": False,
            "isolated": False,
            "gloss_ctc": False,
            "fingerspelling_ctc": False,
            "non_manual": False,
            "translation": False,
        }

        # Task head 8: Pretrained FLAN-T5 decoder with verified RMSNorm scale bridge!
        self.t5: Any = None
        self.mem_to_t5: nn.Module | None = None
        self.mem_scale: nn.Parameter | None = None
        self.register_buffer("_translation_prompt_ids", torch.empty((1, 0), dtype=torch.long), persistent=False)
        if cfg.use_decoder:
            from transformers import AutoModelForSeq2SeqLM, T5Config, T5ForConditionalGeneration
            if cfg.decoder_pretrained:
                kw: dict[str, Any] = {"local_files_only": cfg.local_files_only}
                if cfg.decoder_revision:
                    kw["revision"] = cfg.decoder_revision
                self.t5 = AutoModelForSeq2SeqLM.from_pretrained(cfg.decoder_model, **kw)
            else:
                tiny = T5Config(
                    vocab_size=256, d_model=d, d_ff=d * 2, num_layers=1, num_decoder_layers=1,
                    num_heads=4, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
                )
                self.t5 = T5ForConditionalGeneration(tiny)
            t5_d = int(self.t5.config.d_model)
            # Retained fix: FLAN-T5 expects encoder hidden states at ~0.107 RMSNorm scale, NOT unit std=1.0!
            self.mem_to_t5 = nn.Sequential(nn.Linear(d, t5_d), nn.LayerNorm(t5_d, elementwise_affine=False))
            if cfg.decoder_pretrained and hasattr(self.t5, "encoder") and hasattr(self.t5.encoder, "final_layer_norm"):
                init_w = self.t5.encoder.final_layer_norm.weight.detach().float().clone() * 0.7
            else:
                init_w = torch.full((t5_d,), 0.11, dtype=torch.float32)
            self.mem_scale = nn.Parameter(init_w)
            if cfg.freeze_decoder_embeddings and cfg.decoder_pretrained:
                for p in self.t5.shared.parameters():
                    p.requires_grad = False
            # Reduce activation memory for FLAN-T5-base. use_cache and gradient checkpointing
            # are mutually exclusive during teacher-forced training.
            if hasattr(self.t5, "config"):
                self.t5.config.use_cache = False
            if hasattr(self.t5, "gradient_checkpointing_enable"):
                try:
                    self.t5.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.t5.gradient_checkpointing_enable()

    def set_translation_prompt(self, token_ids: Tensor | list[int] | tuple[int, ...]) -> None:
        """Set a fixed natural-language task instruction encoded by the decoder tokenizer."""
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self._translation_prompt_ids.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("Translation prompt must contain one non-empty token sequence")
        self._translation_prompt_ids = ids

    def _t5_encoder_context(self, memory: Tensor, enc_pad: Tensor) -> tuple[BaseModelOutput, Tensor]:
        if self.t5 is None:
            raise RuntimeError("Translation decoder is not initialized")
        pose_memory = self._project_memory(memory)
        pose_mask = (~enc_pad).long()
        prompt_ids = self._translation_prompt_ids
        if prompt_ids.numel() == 0:
            return BaseModelOutput(last_hidden_state=pose_memory), pose_mask
        prompt_ids = prompt_ids.to(memory.device).expand(memory.shape[0], -1)
        prompt_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        prompt_states = self.t5.encoder(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            return_dict=True,
        ).last_hidden_state
        context = torch.cat([prompt_states.to(pose_memory.dtype), pose_memory], dim=1)
        context_mask = torch.cat([prompt_mask, pose_mask], dim=1)
        return BaseModelOutput(last_hidden_state=context), context_mask

    def head_status(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, done in self.trained_heads.items():
            if k == "gloss_ctc" and self.gloss_head is None:
                out[k] = "omitted_no_gloss_labels"
            else:
                out[k] = "trained" if done else "untrained_structural_only"
        return out

    def _encode_modalities(
        self,
        *,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
        norm_bounds: Tensor | None = None,
        region_crops: Tensor | None = None,
        region_crop_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        pose_tokens = pose_mask = None
        if pose is not None:
            if pose_schema == SCHEMA_HOLISTIC_553:
                pose_tokens, pose_mask = self.pose553_enc(pose, timestamps=timestamps, fps=fps)
            elif pose_schema == SCHEMA_GLOSL_543:
                pose_tokens, pose_mask = self.pose543_enc(pose, timestamps=timestamps, fps=fps)
            elif pose_schema == SCHEMA_LEGACY_INC81:
                pose_tokens, pose_mask = self.pose81_enc(pose, timestamps=timestamps, fps=fps)
            else:
                raise ValueError(f"Unknown pose schema {pose_schema!r}")

        rgb_tokens = rgb_present = r_attn = grounding_loss = None
        if rgb_frames is not None and self.visual is not None:
            rgb_tokens, rgb_present, r_attn, grounding_loss = self.visual(
                rgb_frames, rgb_mask=rgb_mask, norm_bounds=norm_bounds,
                region_crops=region_crops, region_crop_mask=region_crop_mask,
            )

        fused, frame_valid, gate_diag = self.fusion(rgb_tokens, rgb_present, pose_tokens, pose_mask)
        return {
            "fused": fused,
            "frame_valid": frame_valid,
            "gate_diag": gate_diag,
            "rgb_mask": rgb_present,
            "pose_mask": pose_mask,
            "region_attn": r_attn,
            "grounding_loss": grounding_loss,
        }

    def encode_sequence(
        self,
        *,
        lengths: Tensor,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
        norm_bounds: Tensor | None = None,
        region_crops: Tensor | None = None,
        region_crop_mask: Tensor | None = None,
        causal: bool = False,
        use_long_windows: bool = True,
    ) -> dict[str, Any]:
        mod = self._encode_modalities(
            pose=pose, pose_schema=pose_schema, timestamps=timestamps, fps=fps,
            rgb_frames=rgb_frames, rgb_mask=rgb_mask, norm_bounds=norm_bounds,
            region_crops=region_crops, region_crop_mask=region_crop_mask,
        )
        if use_long_windows and mod["fused"].shape[1] > self.cfg.window_frames:
            memory, enc_pad = self.long_window(
                mod["fused"], lengths, causal=causal, frame_valid=mod["frame_valid"],
            )
        else:
            memory, enc_pad = self.temporal(
                mod["fused"], lengths, causal=causal, frame_valid=mod["frame_valid"],
            )
        enc_ts = timestamps[:, :: self.cfg.temporal_stride] if timestamps is not None else None
        return {
            "memory": memory,
            "enc_pad": enc_pad,
            "frame_valid": mod["frame_valid"],
            "rgb_mask": mod["rgb_mask"],
            "pose_mask": mod["pose_mask"],
            "gate_diag": mod["gate_diag"],
            "region_attn": mod["region_attn"],
            "grounding_loss": mod["grounding_loss"],
            "enc_timestamps": enc_ts,
        }

    def forward_heads(self, memory: Tensor, enc_pad: Tensor) -> dict[str, Tensor | None]:
        safe_pad = enc_pad.clone()
        all_pad = safe_pad.all(dim=1)
        if all_pad.any():
            safe_pad[all_pad, 0] = False
        iso_w = self.isolated_attn(memory).squeeze(-1).masked_fill(safe_pad, -1e4).softmax(dim=-1)
        iso_logits = self.isolated_head((memory * iso_w.unsqueeze(-1)).sum(dim=1))
        return {
            "activity_logits": self.activity_head(memory),
            "boundary_logits": self.boundary_head(memory),
            "spotting_logits": self.spotting_head(memory).squeeze(-1),
            "isolated_logits": iso_logits,
            "gloss_logits": self.gloss_head(memory) if self.gloss_head is not None else None,
            "fingerspell_logits": self.fingerspell_head(memory),
            "non_manual_logits": self.non_manual_head(memory),
        }

    def _project_memory(self, memory: Tensor) -> Tensor:
        assert self.mem_to_t5 is not None
        proj = self.mem_to_t5(memory)
        if self.mem_scale is not None:
            proj = proj * self.mem_scale.to(proj.dtype)
        return proj

    def forward_translation_logits(
        self, memory: Tensor, enc_pad: Tensor, labels: Tensor, *, validate_memory: bool = True
    ) -> Tensor:
        """Return unreduced decoder logits [B, L, V] for exact per-example/per-token weighted loss."""
        if self.t5 is None or self.mem_to_t5 is None:
            raise RuntimeError("RMCIIModel was instantiated without a translation decoder")
        if enc_pad.ndim != 2 or memory.ndim != 3 or enc_pad.shape != memory.shape[:2]:
            raise ValueError("Encoder memory and padding mask have incompatible shapes")
        if validate_memory and bool(enc_pad.all()):
            raise ValueError("Cannot translate empty/all-invalid encoder memory")
        encoder_context, attn_mask = self._t5_encoder_context(memory, enc_pad)
        out = self.t5(
            encoder_outputs=encoder_context,
            attention_mask=attn_mask,
            labels=labels,
        )
        return out.logits

    def forward_translation(self, memory: Tensor, enc_pad: Tensor, labels: Tensor) -> Tensor:
        """Scalar cross-entropy convenience wrapper (use forward_translation_logits for quality weighting)."""
        logits = self.forward_translation_logits(memory, enc_pad, labels)
        ones = torch.ones((labels.shape[0],), device=labels.device, dtype=torch.float32)
        loss, _ = compute_quality_weighted_translation_loss(logits, labels, ones)
        return loss

    def forward(
        self,
        *,
        lengths: Tensor,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        timestamps: Tensor | None = None,
        labels: Tensor | None = None,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
        norm_bounds: Tensor | None = None,
    ) -> dict[str, Any]:
        """Unified forward entrypoint so DistributedDataParallel hooks synchronize all gradients."""
        enc = self.encode_sequence(
            lengths=lengths, pose=pose, pose_schema=pose_schema, timestamps=timestamps,
            rgb_frames=rgb_frames, rgb_mask=rgb_mask, norm_bounds=norm_bounds,
        )
        if labels is not None:
            enc["translation_logits"] = self.forward_translation_logits(
                enc["memory"], enc["enc_pad"], labels, validate_memory=False
            )
        return enc

    @torch.no_grad()
    def generate_translation(
        self,
        memory: Tensor,
        enc_pad: Tensor,
        max_new_tokens: int = 48,
        num_beams: int = 4,
    ) -> Tensor:
        if self.t5 is None or self.mem_to_t5 is None:
            raise RuntimeError("RMCIIModel was instantiated without a translation decoder")
        if enc_pad.ndim != 2 or memory.ndim != 3 or enc_pad.shape != memory.shape[:2]:
            raise ValueError("Encoder memory and padding mask have incompatible shapes")
        encoder_context, attn_mask = self._t5_encoder_context(memory, enc_pad)
        return self.t5.generate(
            encoder_outputs=encoder_context,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )

    def forward_chunk(
        self,
        *,
        pose_chunk: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        timestamps_chunk: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
        rgb_chunk: Tensor | None = None,
        rgb_mask_chunk: Tensor | None = None,
        norm_bounds_chunk: Tensor | None = None,
        region_crops_chunk: Tensor | None = None,
        region_crop_mask_chunk: Tensor | None = None,
        state: StreamingState | None = None,
        is_final: bool = False,
    ) -> dict[str, Any]:
        """Genuinely stateful causal chunk inference matching offline causal 1-pass mode end-to-end."""
        prev_pose_tail = state.pose_tail if state is not None else None
        prev_ts_tail = state.ts_tail if state is not None else None
        prefix = 0
        pose_in = pose_chunk
        ts_in = timestamps_chunk
        if pose_chunk is not None and prev_pose_tail is not None:
            prefix = int(prev_pose_tail.shape[1])
            pose_in = torch.cat([prev_pose_tail.to(pose_chunk.dtype), pose_chunk], dim=1)
            if timestamps_chunk is not None and prev_ts_tail is not None:
                ts_in = torch.cat([prev_ts_tail.to(timestamps_chunk.dtype), timestamps_chunk], dim=1)

        # Compute pose kinematics with exact cross-chunk history; slice off prepended prefix tokens
        pose_tokens = pose_mask = None
        if pose_in is not None:
            if pose_schema == SCHEMA_HOLISTIC_553:
                pt, pm = self.pose553_enc(pose_in, timestamps=ts_in, fps=fps)
            elif pose_schema == SCHEMA_GLOSL_543:
                pt, pm = self.pose543_enc(pose_in, timestamps=ts_in, fps=fps)
            elif pose_schema == SCHEMA_LEGACY_INC81:
                pt, pm = self.pose81_enc(pose_in, timestamps=ts_in, fps=fps)
            else:
                raise ValueError(f"Unknown pose schema {pose_schema!r}")
            pose_tokens = pt[:, prefix:]
            pose_mask = pm[:, prefix:]

        rgb_tokens = rgb_present = None
        if rgb_chunk is not None and self.visual is not None:
            rgb_tokens, rgb_present, _, _ = self.visual(
                rgb_chunk, rgb_mask=rgb_mask_chunk, norm_bounds=norm_bounds_chunk,
                region_crops=region_crops_chunk, region_crop_mask=region_crop_mask_chunk,
            )

        fused, frame_valid, gate_diag = self.fusion(rgb_tokens, rgb_present, pose_tokens, pose_mask)
        memory, new_state, out_valid = self.temporal.forward_chunk(
            fused, frame_valid, state=state, timestamps=timestamps_chunk, is_final=is_final,
        )
        if pose_in is not None:
            new_state.pose_tail = pose_in[:, -2:].detach()
        if ts_in is not None:
            new_state.ts_tail = ts_in[:, -2:].detach()
        return {
            "memory": memory,
            "enc_pad": ~out_valid,
            "out_valid": out_valid,
            "state": new_state,
            "gate_diag": gate_diag,
            "frame_valid": frame_valid,
        }

    def forward_streaming_chunk(
        self,
        *,
        lengths: Tensor,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
        state: StreamingState | None = None,
        is_final: bool = False,
    ) -> dict[str, Any]:
        """Backward-compatible wrapper delegating to stateful forward_chunk when state is used."""
        if state is not None:
            res = self.forward_chunk(
                pose_chunk=pose, pose_schema=pose_schema, rgb_chunk=rgb_frames,
                rgb_mask_chunk=rgb_mask, state=state, is_final=is_final,
            )
            heads = self.forward_heads(res["memory"], res["enc_pad"]) if res["memory"].shape[1] > 0 else {}
            return {**res, **heads}
        enc = self.encode_sequence(
            lengths=lengths, pose=pose, pose_schema=pose_schema,
            rgb_frames=rgb_frames, rgb_mask=rgb_mask, causal=True,
        )
        heads = self.forward_heads(enc["memory"], enc["enc_pad"])
        return {**enc, **heads}
