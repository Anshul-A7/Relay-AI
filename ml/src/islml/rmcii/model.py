"""Relay Multimodal Continuous ISL Interpreter (RMCII).

Combines:
- Pretrained DINOv2 visual backbone + 4-region attention grounding (optional RGB pathway)
- Distinct schema-tagged hierarchical graph pose encoders (553, 543, and legacy 81-pt)
- Reliability-aware cross-modal fusion with modality dropout & missing-modality tokens
- Dual offline/causal Conformer temporal encoder
- 9 task heads: activity, boundary, gloss CTC, spotting, isolated, fingerspelling CTC,
  non-manual, pretrained FLAN-T5 English decoder, and region grounding diagnostics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

from .fusion_temporal import ReliabilityAwareFusion, TemporalConformerEncoder
from .pose_encoders import HierarchicalHolisticPoseEncoder, LegacyInclude81Encoder
from .schemas import SCHEMA_GLOSL_543, SCHEMA_HOLISTIC_553, SCHEMA_LEGACY_INC81
from .visual_backbone import DINOv2VisualBackbone, FourRegionAttention


@dataclass(frozen=True)
class RMCIIConfig:
    name: str = "rmcii_v1"
    d_model: int = 256
    nhead: int = 4
    conformer_layers: int = 4
    temporal_stride: int = 2
    dropout: float = 0.15
    # Visual backbone
    use_rgb: bool = False
    vision_model: str = "facebook/dinov2-base"
    vision_pretrained: bool = True
    vision_chunk_size: int = 4
    freeze_vision: bool = True
    # Pretrained English decoder (FLAN-T5)
    use_decoder: bool = True
    decoder_model: str = "google/flan-t5-small"
    decoder_pretrained: bool = True
    freeze_decoder_embeddings: bool = True
    # Task head sizes
    num_isolated_classes: int = 262
    num_gloss_classes: int = 0          # 0 when dataset has no gloss (e.g. GloSL ISL)
    num_fingerspell_chars: int = 38     # a-z, 0-9, space + blank
    num_non_manual: int = 8             # brows/eyes/head/mouth defined when annotated

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class RMCIIModel(nn.Module):
    def __init__(self, cfg: RMCIIConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Distinct schema-specific pose encoders (never conflate schemas)
        self.pose553_enc = HierarchicalHolisticPoseEncoder(553, 478, d, cfg.dropout)
        self.pose543_enc = HierarchicalHolisticPoseEncoder(543, 468, d, cfg.dropout)
        self.pose81_enc = LegacyInclude81Encoder(d, cfg.dropout)

        # Optional pretrained DINOv2 RGB + 4-region attention grounding
        self.visual: DINOv2VisualBackbone | None = (
            DINOv2VisualBackbone(
                model_name=cfg.vision_model,
                d_out=d,
                chunk_size=cfg.vision_chunk_size,
                pretrained=cfg.vision_pretrained,
                freeze_backbone=cfg.freeze_vision,
            )
            if cfg.use_rgb else None
        )

        self.fusion = ReliabilityAwareFusion(d, cfg.nhead, cfg.dropout)
        self.temporal = TemporalConformerEncoder(d, cfg.nhead, cfg.conformer_layers, cfg.temporal_stride, cfg.dropout)

        # Task heads (1–7)
        self.activity_head = nn.Linear(d, 4)        # idle / signing / transition / unknown
        self.boundary_head = nn.Linear(d, 3)        # start / end / uncertainty
        self.spotting_head = nn.Linear(d, 1)        # occurrence logit per frame
        self.isolated_attn = nn.Linear(d, 1)
        self.isolated_head = nn.Linear(d, cfg.num_isolated_classes)
        self.gloss_head: nn.Linear | None = (
            nn.Linear(d, cfg.num_gloss_classes + 1) if cfg.num_gloss_classes > 0 else None
        )
        self.fingerspell_head = nn.Linear(d, cfg.num_fingerspell_chars + 1)
        self.non_manual_head = nn.Linear(d, cfg.num_non_manual)

        # Task head 8: Pretrained FLAN-T5 English decoder via cross-attention to projected memory
        self.t5: Any = None
        self.mem_to_t5: nn.Module | None = None
        self.mem_scale: nn.Parameter | None = None
        if cfg.use_decoder:
            from transformers import AutoModelForSeq2SeqLM, T5Config, T5ForConditionalGeneration
            if cfg.decoder_pretrained:
                self.t5 = AutoModelForSeq2SeqLM.from_pretrained(cfg.decoder_model)
            else:
                tiny = T5Config(
                    vocab_size=256, d_model=d, d_ff=d * 2, num_layers=1, num_decoder_layers=1,
                    num_heads=4, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
                )
                self.t5 = T5ForConditionalGeneration(tiny)
            t5_d = int(self.t5.config.d_model)
            # Match FLAN-T5 encoder's native RMSNorm hidden-state scale (~0.11 std) instead of
            # unit-variance LayerNorm (std=1.0), which explodes step-0 CE loss from ~3.5 to ~25.4!
            self.mem_to_t5 = nn.Sequential(nn.Linear(d, t5_d), nn.LayerNorm(t5_d, elementwise_affine=False))
            if cfg.decoder_pretrained and hasattr(self.t5, "encoder") and hasattr(self.t5.encoder, "final_layer_norm"):
                init_w = self.t5.encoder.final_layer_norm.weight.detach().float().clone() * 0.7
            else:
                init_w = torch.full((t5_d,), 0.11, dtype=torch.float32)
            self.mem_scale = nn.Parameter(init_w)
            if cfg.freeze_decoder_embeddings and cfg.decoder_pretrained:
                for p in self.t5.shared.parameters():
                    p.requires_grad = False

    def encode_sequence(
        self,
        *,
        lengths: Tensor,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
        causal: bool = False,
    ) -> dict[str, Any]:
        pose_tokens = pose_mask = None
        if pose is not None:
            if pose_schema == SCHEMA_HOLISTIC_553:
                pose_tokens, pose_mask = self.pose553_enc(pose)
            elif pose_schema == SCHEMA_GLOSL_543:
                pose_tokens, pose_mask = self.pose543_enc(pose)
            elif pose_schema == SCHEMA_LEGACY_INC81:
                pose_tokens, pose_mask = self.pose81_enc(pose)
            else:
                raise ValueError(f"Unknown pose schema {pose_schema!r}")

        rgb_tokens = rgb_present = r_attn = None
        grounding_loss = None
        if rgb_frames is not None and self.visual is not None:
            rgb_tokens, rgb_present, r_attn = self.visual(rgb_frames, rgb_mask)
            grounding_loss = FourRegionAttention.grounding_and_diversity_loss(r_attn, rgb_present)

        fused, gate_diag = self.fusion(rgb_tokens, rgb_present, pose_tokens, pose_mask)
        memory, enc_pad = self.temporal(fused, lengths, causal=causal)
        return {
            "memory": memory,
            "enc_pad": enc_pad,
            "gate_diag": gate_diag,
            "region_attn": r_attn,
            "grounding_loss": grounding_loss,
        }

    def forward_heads(self, memory: Tensor, enc_pad: Tensor) -> dict[str, Tensor | None]:
        iso_w = self.isolated_attn(memory).squeeze(-1).masked_fill(enc_pad, -1e4).softmax(dim=-1)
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

    def forward_translation(self, memory: Tensor, enc_pad: Tensor, labels: Tensor) -> Tensor:
        """Teacher-forced seq2seq loss using pretrained FLAN-T5 decoder cross-attending to RMCII memory."""
        if self.t5 is None or self.mem_to_t5 is None:
            raise RuntimeError("RMCIIModel was instantiated without a translation decoder")
        proj_mem = self._project_memory(memory)
        attn_mask = (~enc_pad).long()
        # Pass projected temporal memory as encoder_outputs so FLAN-T5 decoder cross-attends directly
        out = self.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=proj_mem),
            attention_mask=attn_mask,
            labels=labels,
        )
        return out.loss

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
        proj_mem = self._project_memory(memory)
        attn_mask = (~enc_pad).long()
        return self.t5.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=proj_mem),
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )

    def forward_streaming_chunk(
        self,
        *,
        lengths: Tensor,
        pose: Tensor | None = None,
        pose_schema: str = SCHEMA_GLOSL_543,
        rgb_frames: Tensor | None = None,
        rgb_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Causal streaming path sharing exact trained weights with offline full-context mode."""
        enc = self.encode_sequence(
            lengths=lengths, pose=pose, pose_schema=pose_schema,
            rgb_frames=rgb_frames, rgb_mask=rgb_mask, causal=True,
        )
        heads = self.forward_heads(enc["memory"], enc["enc_pad"])
        return {**enc, **heads}
