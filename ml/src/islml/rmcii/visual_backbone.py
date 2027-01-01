"""Landmark-grounded DINOv3/DINOv2 visual backbone & SignDINO-style pretraining objective.

Upgrades per Exact Implementation Spec Section 1.2.B:
- DINOVisualBackbone supports facebook/dinov3-vitb16-pretrain-lvd1689m (primary, gated=manual)
  and facebook/dinov2-base (public Apache-2.0 fallback/benchmark) with pinned revisions.
- Pure-PyTorch LoRA adapters on late transformer blocks (no fragile PEFT version lock).
- LandmarkGroundedRegionEncoder constructs EXPLICIT spatial patch masks from actual landmark
  region boxes (norm_bounds [B, T, 4, 4]) — never treating diversity loss alone as grounding!
- Shared-weight high-resolution crop encoder branch (global + 4 crops through one DINO backbone).
- SignDINOPretrainer implements EMA teacher/student with global vs landmark-masked local views.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper preserving frozen base linear weights."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scale
        return out + delta


def inject_lora_last_n_blocks(backbone: nn.Module, n_blocks: int = 2, r: int = 8, alpha: float = 16.0) -> int:
    """Attach LoRA adapters to query/value (or q/k/v/out) linear layers of the last N ViT blocks."""
    layers = None
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        layers = list(backbone.encoder.layer)
    elif hasattr(backbone, "layer"):
        layers = list(backbone.layer)
    elif hasattr(backbone, "blocks"):
        layers = list(backbone.blocks)
    if not layers:
        return 0
    replaced = 0
    for block in layers[-n_blocks:]:
        for name, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear) and any(k in name.lower() for k in ("query", "key", "value", "q_proj", "k_proj", "v_proj")):
                parts = name.split(".")
                parent = block
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], LoRALinear(mod, r=r, alpha=alpha))
                replaced += 1
    return replaced


def build_patch_box_masks(
    norm_bounds: Tensor,
    grid_h: int,
    grid_w: int,
    region_mask: Tensor | None = None,
) -> Tensor:
    """Convert normalized region boxes [N, 4, 4] (x0,y0,x1,y1 in [0,1]) to spatial patch masks [N, 4, P]."""
    n = norm_bounds.shape[0]
    dev = norm_bounds.device
    ys = (torch.arange(grid_h, device=dev, dtype=torch.float32) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, device=dev, dtype=torch.float32) + 0.5) / float(grid_w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cx = xx.reshape(1, 1, -1)  # [1, 1, P]
    cy = yy.reshape(1, 1, -1)

    x0 = norm_bounds[..., 0:1]
    y0 = norm_bounds[..., 1:2]
    x1 = norm_bounds[..., 2:3]
    y1 = norm_bounds[..., 3:4]
    valid_box = (x1 > x0) & (y1 > y0)
    if region_mask is not None:
        valid_box = valid_box & region_mask.unsqueeze(-1).bool()

    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1) & valid_box
    # If a valid box is narrower than 1 patch cell, assign its nearest single patch centre
    empty_valid = valid_box.squeeze(-1) & (~inside.any(dim=-1))
    # Always materialize the fallback mask, then select with torch.where. This avoids
    # data-dependent Python branches in XLA/TPU graphs.
    bcx = 0.5 * (x0 + x1)
    bcy = 0.5 * (y0 + y1)
    dist2 = (cx - bcx).pow(2) + (cy - bcy).pow(2)
    nearest = dist2.argmin(dim=-1)  # [N, 4]
    one_hot = F.one_hot(nearest, num_classes=grid_h * grid_w).bool()
    inside = torch.where(empty_valid.unsqueeze(-1), one_hot, inside)
    return inside


class LandmarkGroundedRegionEncoder(nn.Module):
    """Extracts 4 EXPLICITLY landmark-grounded region tokens from DINO patch tokens.

    Enforces spatial attention strictly inside each landmark-derived region box mask.
    When a region is missing/empty, returns the learned missing-region embedding with mask=False.
    """

    def __init__(self, d_in: int, d_out: int, num_regions: int = 4) -> None:
        super().__init__()
        self.num_regions = num_regions
        self.queries = nn.Parameter(torch.randn(num_regions, d_in) * 0.02)
        self.key_proj = nn.Linear(d_in, d_in)
        self.val_proj = nn.Linear(d_in, d_out)
        self.out_norm = nn.LayerNorm(d_out)
        self.missing_region = nn.Parameter(torch.randn(num_regions, d_out) * 0.02)
        self.scale = d_in ** -0.5

    def forward(
        self,
        patch_tokens: Tensor,
        patch_box_masks: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """patch_tokens: [N, P, D_in], patch_box_masks: [N, 4, P] bool.

        Returns:
          region_tokens: [N, 4, D_out]
          region_valid:  [N, 4] bool
          attn_weights:  [N, 4, P] float (zero on missing regions)
          leakage_loss:  scalar fraction of attention mass outside target boxes (0.0 when hard-masked)
        """
        n, p_cnt, _ = patch_tokens.shape
        k = self.key_proj(patch_tokens)
        v = self.val_proj(patch_tokens)
        q = self.queries.unsqueeze(0).expand(n, -1, -1)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if patch_box_masks is not None:
            has_patch = patch_box_masks.any(dim=-1)  # [N, 4]
            # Softmax only over patches inside the actual landmark box!
            safe_mask = torch.where(has_patch.unsqueeze(-1), patch_box_masks, torch.ones_like(patch_box_masks))
            masked_scores = scores.masked_fill(~safe_mask, -1e4)
            attn = masked_scores.softmax(dim=-1) * has_patch.unsqueeze(-1).to(scores.dtype)
            # Supervision/diagnostic: mass leaking outside ground-truth box (strictly 0 when hard-masked)
            leak = (attn * (~patch_box_masks).to(attn.dtype)).sum(dim=-1)
            leakage_loss = (leak * has_patch.to(leak.dtype)).sum() / has_patch.float().sum().clamp_min(1.0)
            region_valid = has_patch
        else:
            attn = scores.softmax(dim=-1)
            region_valid = torch.ones((n, self.num_regions), device=patch_tokens.device, dtype=torch.bool)
            leakage_loss = patch_tokens.new_tensor(0.0)

        pooled = self.out_norm(torch.matmul(attn, v))
        pooled = torch.where(region_valid.unsqueeze(-1), pooled, self.missing_region.to(pooled.dtype))
        return pooled, region_valid, attn, leakage_loss


class FourRegionAttention(LandmarkGroundedRegionEncoder):
    """Compatibility alias preserving earlier imports while enforcing landmark grounding."""

    @staticmethod
    def grounding_and_diversity_loss(
        attn: Tensor,
        region_mask: Tensor | None = None,
        patch_box_masks: Tensor | None = None,
        diversity_weight: float = 0.05,
    ) -> Tensor:
        loss = attn.new_tensor(0.0)
        if patch_box_masks is not None:
            outside = (attn * (~patch_box_masks).to(attn.dtype)).sum(dim=-1).mean()
            loss = loss + outside
        norm_a = F.normalize(attn, dim=-1, eps=1e-6)
        sim = torch.matmul(norm_a, norm_a.transpose(-1, -2))
        eye = torch.eye(attn.shape[1], device=attn.device, dtype=sim.dtype).unsqueeze(0)
        off_diag = (sim * (1.0 - eye)).pow(2).mean()
        ent = -(attn.clamp(min=1e-6) * attn.clamp(min=1e-6).log()).sum(dim=-1).mean()
        loss = loss + diversity_weight * off_diag + 0.001 * ent
        if region_mask is not None:
            loss = loss * region_mask.any(dim=-1).float().mean().clamp(min=0.0)
        return loss


class DINOVisualBackbone(nn.Module):
    """Wraps DINOv3 Base (primary, gated) or DINOv2 Base (fallback) with shared-weight crops & LoRA."""

    PRIMARY_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    FALLBACK_MODEL = "facebook/dinov2-base"

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        revision: str | None = None,
        d_out: int = 256,
        chunk_size: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        patch_size: int = 14,
        lora_blocks: int = 0,
        lora_r: int = 8,
        mode: str = "global_plus_roi",  # "global_plus_roi" | "global_plus_crops"
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.revision = revision
        self.chunk_size = chunk_size
        self.d_out = d_out
        self.mode = mode
        self.patch_size = patch_size
        self.num_register_tokens = 0
        if pretrained:
            from transformers import AutoModel
            kw: dict[str, Any] = {"local_files_only": local_files_only}
            if revision:
                kw["revision"] = revision
            self.backbone = AutoModel.from_pretrained(model_name, **kw)
            d_in = int(getattr(self.backbone.config, "hidden_size", 768))
            self.patch_size = int(getattr(self.backbone.config, "patch_size", patch_size))
            self.num_register_tokens = int(getattr(self.backbone.config, "num_register_tokens", 0))
        else:
            d_in = d_out
            self.backbone = nn.Sequential(nn.Conv2d(3, d_in, kernel_size=patch_size, stride=patch_size))
        self.pretrained = pretrained
        self.d_in = d_in
        self.frame_proj = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out))
        self.crop_proj = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out))
        self.region_attn = LandmarkGroundedRegionEncoder(d_in, d_out, num_regions=4)
        self.missing_rgb = nn.Parameter(torch.randn(5, d_out) * 0.02)
        if freeze_backbone and pretrained:
            self.freeze_all()
        if lora_blocks > 0 and pretrained:
            inject_lora_last_n_blocks(self.backbone, n_blocks=lora_blocks, r=lora_r)

    def freeze_all(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 2) -> None:
        self.freeze_all()
        for attr in ("encoder",):
            if hasattr(self.backbone, attr) and hasattr(getattr(self.backbone, attr), "layer"):
                for layer in list(getattr(self.backbone, attr).layer)[-n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        if hasattr(self.backbone, "layernorm"):
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

    def _encode_chunk(self, imgs: Tensor) -> tuple[Tensor, Tensor]:
        if self.pretrained:
            out = self.backbone(pixel_values=imgs)
            seq = out.last_hidden_state
            cls_tok = seq[:, 0]
            # Skip CLS + optional DINOv3 register tokens so patch grid stays strictly H/ps x W/ps
            patches = seq[:, 1 + self.num_register_tokens:]
            return cls_tok, patches
        feat = self.backbone(imgs).flatten(2).transpose(1, 2)
        return feat.mean(dim=1), feat

    def _encode_images_chunked(self, flat: Tensor) -> tuple[Tensor, Tensor]:
        gs, ps = [], []
        for i in range(0, flat.shape[0], self.chunk_size):
            g, p = self._encode_chunk(flat[i:i + self.chunk_size])
            gs.append(g)
            ps.append(p)
        return torch.cat(gs, dim=0), torch.cat(ps, dim=0)

    def forward(
        self,
        frames: Tensor,
        rgb_mask: Tensor | None = None,
        norm_bounds: Tensor | None = None,
        region_crops: Tensor | None = None,
        region_crop_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """frames: [B,T,3,H,W], norm_bounds: optional [B,T,4,4], region_crops: optional [B,T,4,3,S,S].

        Returns:
          tokens:       [B, T, 5, D_out] (global + upper_body, face, left_hand, right_hand)
          present:      [B, T, 5] bool
          attn:         [B*T, 4, P] float
          ground_loss:  scalar grounding supervision/leakage loss
        """
        b, t, c, h, w = frames.shape
        flat = frames.reshape(b * t, c, h, w)
        cls_tok, patches = self._encode_images_chunked(flat)
        g_proj = self.frame_proj(cls_tok).unsqueeze(1)  # [BT, 1, D]

        grid_h = max(1, h // self.patch_size)
        grid_w = max(1, w // self.patch_size)
        if grid_h * grid_w != patches.shape[1]:
            side = int(math.isqrt(patches.shape[1]))
            grid_h, grid_w = side, max(1, patches.shape[1] // max(side, 1))

        if rgb_mask is None:
            frame_ok = torch.ones((b, t), device=frames.device, dtype=torch.bool)
        else:
            frame_ok = rgb_mask.bool() if rgb_mask.ndim == 2 else rgb_mask[..., 0].bool()

        if norm_bounds is not None:
            reg_m = region_crop_mask.reshape(b * t, 4).bool() if region_crop_mask is not None else None
            box_masks = build_patch_box_masks(norm_bounds.reshape(b * t, 4, 4), grid_h, grid_w, reg_m)
        else:
            # Without landmark-derived boxes the ROI tokens are not grounded. Keep only the
            # global token valid instead of silently pooling arbitrary whole-image patches.
            empty_bounds = frames.new_zeros((b * t, 4, 4), dtype=torch.float32)
            empty_region_mask = torch.zeros((b * t, 4), device=frames.device, dtype=torch.bool)
            box_masks = build_patch_box_masks(empty_bounds, grid_h, grid_w, empty_region_mask)

        r_proj, r_valid, r_attn, ground_loss = self.region_attn(patches, patch_box_masks=box_masks)

        # Optional shared-weight high-resolution crop fusion (Spec Section 1.2.B.2 & 4)
        if region_crops is not None and self.mode == "global_plus_crops":
            cm = (
                region_crop_mask.reshape(b * t, 4).bool()
                if region_crop_mask is not None
                else torch.ones((b * t, 4), device=frames.device, dtype=torch.bool)
            )
            cm = cm & frame_ok.reshape(b * t, 1)
            # Static-shape crop encoding supports XLA. Missing crops may still be encoded as
            # zero/placeholder images, but their outputs are discarded and never mark a region
            # present. This is preferable to boolean indexing that forces dynamic shapes.
            c_flat = region_crops.reshape(b * t * 4, c, region_crops.shape[-2], region_crops.shape[-1])
            c_cls, _ = self._encode_images_chunked(c_flat)
            c_tok = self.crop_proj(c_cls).reshape(b * t, 4, self.d_out).to(r_proj.dtype)
            blended = 0.5 * r_proj + 0.5 * c_tok
            r_proj = torch.where(cm.unsqueeze(-1), blended, r_proj)
            r_valid = r_valid | cm

        f_ok_bt = frame_ok.reshape(b * t, 1)
        present = torch.cat([f_ok_bt, r_valid & f_ok_bt], dim=1).reshape(b, t, 5)
        all_tok = torch.cat([g_proj, r_proj], dim=1).reshape(b, t, 5, self.d_out)
        all_tok = torch.where(present.unsqueeze(-1), all_tok, self.missing_rgb.to(all_tok.dtype))
        return all_tok, present, r_attn, ground_loss


class DINOv2VisualBackbone(DINOVisualBackbone):
    """Backward-compatible wrapper preserving previous class name."""

    def forward(self, frames: Tensor, rgb_mask: Tensor | None = None, **kwargs: Any):  # type: ignore[override]
        tok, present, attn, _ = super().forward(frames, rgb_mask=rgb_mask, **kwargs)
        return tok, present, attn


class SignDINOPretrainer(nn.Module):
    """SignDINO-style EMA teacher/student self-supervised objective for licensed RGB sign videos.

    Teacher sees global views; student sees global + landmark-masked local views retaining hands/face.
    GloSL pose-only records MUST NOT be passed to this module.
    """

    def __init__(
        self,
        student: DINOVisualBackbone,
        out_dim: int = 256,
        ema_momentum: float = 0.996,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student = student
        self.teacher = copy.deepcopy(student)
        for p in self.teacher.parameters():
            p.requires_grad = False
        d = student.d_out
        self.student_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out_dim))
        self.teacher_head = copy.deepcopy(self.student_head)
        for p in self.teacher_head.parameters():
            p.requires_grad = False
        self.ema_momentum = ema_momentum
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    @torch.no_grad()
    def update_teacher(self) -> None:
        m = self.ema_momentum
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters(), strict=True):
            pt.data.mul_(m).add_(ps.data, alpha=1.0 - m)
        for ps, pt in zip(self.student_head.parameters(), self.teacher_head.parameters(), strict=True):
            pt.data.mul_(m).add_(ps.data, alpha=1.0 - m)

    def _masked_view(self, frames: Tensor, norm_bounds: Tensor | None) -> Tensor:
        """Retain pixels inside face/hands/upper-body boxes and lightly drop background patches."""
        if norm_bounds is None:
            return frames
        b, t, c, h, w = frames.shape
        ys = torch.linspace(0.0, 1.0, h, device=frames.device)[None, None, :, None]
        xs = torch.linspace(0.0, 1.0, w, device=frames.device)[None, None, None, :]
        keep = torch.zeros((b, t, h, w), device=frames.device, dtype=torch.bool)
        for r in range(norm_bounds.shape[2]):
            x0, y0, x1, y1 = [norm_bounds[:, :, r, k, None, None] for k in range(4)]
            valid = (x1 > x0) & (y1 > y0)
            keep |= valid & (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        # Keep non-empty masks; fall back to full frame when no region boxes exist
        has_any = keep.any(dim=(-1, -2), keepdim=True)
        keep = torch.where(has_any, keep, torch.ones_like(keep))
        return frames * keep.unsqueeze(2).to(frames.dtype)

    def forward_ssl(
        self,
        global_view1: Tensor,
        global_view2: Tensor,
        norm_bounds: Tensor | None = None,
    ) -> dict[str, Tensor]:
        student_masked = self._masked_view(global_view2, norm_bounds)
        with torch.no_grad():
            t1_tok, _, _, _ = self.teacher(global_view1)
            t2_tok, _, _, _ = self.teacher(global_view2)
            t_out = torch.cat([
                self.teacher_head(t1_tok[:, :, 0].mean(dim=1)),
                self.teacher_head(t2_tok[:, :, 0].mean(dim=1)),
            ], dim=0)
            t_probs = F.softmax((t_out - self.center) / self.teacher_temp, dim=-1)
            if self.training:
                batch_center = t_out.mean(dim=0, keepdim=True)
                self.center.mul_(self.center_momentum).add_(batch_center, alpha=1.0 - self.center_momentum)

        s1_tok, _, _, g_loss = self.student(global_view1)
        s2_tok, _, _, _ = self.student(student_masked, norm_bounds=norm_bounds)
        s1 = self.student_head(s1_tok[:, :, 0].mean(dim=1))
        s2 = self.student_head(s2_tok[:, :, 0].mean(dim=1))

        # Cross-view distillation loss (teacher g1 -> student masked g2, teacher g2 -> student g1)
        b = global_view1.shape[0]
        p1, p2 = t_probs[:b], t_probs[b:]
        loss1 = -(p1 * F.log_softmax(s2 / self.student_temp, dim=-1)).sum(dim=-1).mean()
        loss2 = -(p2 * F.log_softmax(s1 / self.student_temp, dim=-1)).sum(dim=-1).mean()
        dino_loss = 0.5 * (loss1 + loss2)
        with torch.no_grad():
            teacher_ent = -(t_probs * t_probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return {"loss": dino_loss + 0.1 * g_loss, "dino_loss": dino_loss, "teacher_entropy": teacher_ent}
