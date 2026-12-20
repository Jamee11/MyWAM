"""Persistent observation-only relation tokens, outside the checkpointed MoT blocks."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .ea_rsig_v3 import EARSIGV3Module


def canvas_geometry(height, width, device):
    """Cell centres in the actual L-shaped head/left/right canvas (no resampling)."""
    y, x = torch.meshgrid(
        (torch.arange(height, device=device) + 0.5) / height,
        (torch.arange(width, device=device) + 0.5) / width,
        indexing="ij",
    )
    view = torch.where(y < 2 / 3, 0, torch.where(x < 0.5, 1, 2))
    return x, y, view


def canvas_bbox_targets(boxes, valid, height, width):
    """View-normalized xyxy -> full runtime canvas Gaussian, masked within each view."""
    boxes, valid = boxes.float(), valid.float()
    x, y, view = canvas_geometry(height, width, boxes.device)
    offset = boxes.new_tensor([[0, 0], [0, 2 / 3], [0.5, 2 / 3]])
    scale = boxes.new_tensor([[1, 2 / 3], [0.5, 1 / 3], [0.5, 1 / 3]])
    lo = boxes[..., :2] * scale + offset
    hi = boxes[..., 2:] * scale + offset
    centre = (lo + hi) / 2
    sigma = ((hi - lo) / 2).clamp_min(boxes.new_tensor([1 / width, 1 / height]))
    distance = ((x - centre[..., 0, None, None]) / sigma[..., 0, None, None]).square()
    distance = distance + ((y - centre[..., 1, None, None]) / sigma[..., 1, None, None]).square()
    region = view[None, None] == torch.arange(3, device=boxes.device)[None, None, :, None, None]
    density = (torch.exp(-0.5 * distance) * region * valid[..., None, None]).sum(2, keepdim=True)
    return density / density.sum((-3, -2, -1), keepdim=True).clamp_min(1e-8)


def grounding_read_bias(output, heads, dtype, strength, uniform_mix):
    """Route each arm's Relation/Plan queries with the previous tap's predicted Object/Goal maps."""
    attention = output["grounding"]["attention"].float()
    b, _, patches = attention.shape
    maps = attention.reshape(b, 2, 2, patches)
    confidence = output["grounding"]["presence_logits"].float().sigmoid().reshape(b, 2, 2)
    confidence = confidence * output["track_valid_logits"].float().sigmoid()[..., None]
    confidence = confidence * output["arm_present"].float()[..., None]
    # Missing/uncertain roles fall back to uniform visual context, never simulator labels.
    maps = confidence[..., None] * maps + (1 - confidence[..., None]) / patches
    object_prior, pair_prior = maps[:, :, 0], maps.mean(2)
    relation_prior = torch.stack((object_prior, pair_prior), 2).reshape(b, 4, patches)
    prior = torch.cat((relation_prior, pair_prior.repeat(1, 3, 1)), 1)
    log_prior = ((1 - uniform_mix) * prior * patches + uniform_mix).log() * strength
    bias = log_prior.new_zeros(b, 15, patches)
    bias[:, 4:8], bias[:, 9:15] = log_prior[:, :4], log_prior[:, 4:]
    return bias[:, None].expand(-1, heads, -1, -1).reshape(b * heads, 15, patches).to(dtype)


class ActionWriteAdapter(nn.Module):
    def __init__(self, action_dim, dim, heads, gate_init):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(action_dim), nn.Linear(action_dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0)
        self.projection = nn.Linear(dim, action_dim, bias=False)
        # Only the gate is zero: double-zero initialization would prevent it learning.
        self.beta = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, actions, tokens, valid):
        kv = self.norm(tokens)
        residual = self.attention(self.query(actions), kv, kv, key_padding_mask=~valid, need_weights=False)[0]
        return actions + self.beta.to(actions.dtype) * self.projection(residual)


class SidecarStage(nn.Module):
    def __init__(self, video_dim, action_dim, dim, heads, read_gate_init, write_gate_init):
        super().__init__()
        self.projector = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, dim))
        self.position = nn.Linear(5, dim)
        self.read_norm = nn.LayerNorm(dim)
        self.read = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0)
        self.alpha = nn.Parameter(torch.tensor(float(read_gate_init)))
        self.refine_norm = nn.LayerNorm(dim)
        self.refine = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        self.context = nn.Linear(dim, dim)
        self.write = ActionWriteAdapter(action_dim, dim, heads, write_gate_init)

    def forward(self, tokens, current, context, valid, height, width, read_bias=None, *, refine_attention=True):
        x, y, view = canvas_geometry(height, width, current.device)
        position = torch.cat((torch.stack((x, y), -1), F.one_hot(view, 3)), -1)
        features = self.projector(current) + self.position(position.flatten(0, 1).to(current.dtype))[None]
        read_kwargs = {} if read_bias is None else {"attn_mask": read_bias}
        read = self.read(self.read_norm(tokens), features, features, need_weights=False, **read_kwargs)[0]
        tokens = tokens + self.alpha.to(tokens.dtype) * read
        if refine_attention:
            q = self.refine_norm(tokens + self.context(context)[:, None])
            tokens = tokens + self.refine(q, q, q, key_padding_mask=~valid, need_weights=False)[0]
        tokens = (tokens + self.ffn(tokens)) * valid[..., None]
        return tokens, features


class EAHeads(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ground_query = nn.Linear(dim, dim)
        self.ground_key = nn.Linear(dim, dim)
        self.presence = nn.Linear(dim, 1)
        self.track = nn.Linear(2 * dim, 1)
        self.near = nn.Linear(dim, 1)
        self.contact = nn.Linear(dim, 1)
        self.goal = nn.Linear(dim, 1)
        self.plan = nn.Linear(dim, 8)

    def forward(self, tokens, features, arms, height, width):
        b, _, dim = tokens.shape
        logits = torch.einsum("brd,bnd->brn", self.ground_query(tokens[:, :4]), self.ground_key(features)) * dim**-0.5
        logits = logits.reshape(b, 4, 1, height, width)
        relations = tokens[:, 4:8].reshape(b, 2, 2, dim)
        raw = self.plan(tokens[:, 9:]).reshape(b, 3, 2, 2, 4)
        return dict(
            tokens=tokens,
            first_frame_features=features,
            grid=(height, width),
            grounding=dict(
                logits=logits,
                attention=logits.flatten(2).softmax(-1),
                presence_logits=self.presence(tokens[:, :4]).squeeze(-1),
            ),
            track_valid_logits=self.track(tokens[:, :4].reshape(b, 2, 2 * dim)).squeeze(-1),
            arm_present=arms,
            near_logits=self.near(relations[:, :, 0]).squeeze(-1),
            contact_logits=self.contact(relations[:, :, 0]).squeeze(-1),
            goal_proximity=self.goal(relations[:, :, 1]).squeeze(-1).sigmoid(),
            plan_directions=F.normalize(raw[..., :3], dim=-1),
            plan_moving_logits=raw[..., 3],
        )

    @staticmethod
    def losses(output, targets):
        if targets.ndim != 3 or targets.shape[1:] != (1, 130) or not torch.isfinite(targets).all():
            raise ValueError("Sidecar needs finite, separate [B,1,130] auxiliary targets")
        targets = targets.clone()
        arms = output["arm_present"].to(targets.dtype)
        targets[:, 0, :2] *= arms
        targets[:, 0, 118:130] *= arms.repeat_interleave(2, 1).repeat_interleave(3, 1)
        targets[:, 0, 121:124] *= targets[:, 0, 14:15]
        targets[:, 0, 127:130] *= targets[:, 0, 15:16]
        # Reuse the established V3 masked relation/plan definitions; only spatial geometry differs.
        proxy = SimpleNamespace(
            num_views=3,
            near_threshold=0.10,
            near_loss_weight=0.5,
            goal_loss_weight=0.5,
            bbox_gaussian_targets=lambda boxes, valid: canvas_bbox_targets(boxes, valid, *output["grid"]),
        )
        return EARSIGV3Module._dual_track_losses(proxy, output, targets)


class BackboneAuxiliaryHeads(nn.Module):
    """Shared prediction heads applied independently to each backbone tap."""

    def __init__(self, video_dim, dim):
        super().__init__()
        self.projector = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, dim))
        self.role_features = nn.Linear(dim, 15 * dim)
        self.heads = EAHeads(dim)

    def forward(self, current, arms, height, width):
        features = self.projector(current)
        roles = self.role_features(features.mean(dim=1)).reshape(current.shape[0], 15, -1)
        return self.heads(roles, features, arms, height, width)


def normalize_stage_indices(value=None):
    indices = (0, 1, 2) if value is None else tuple(value)
    if (not indices or any(type(i) is not int or i not in (0, 1, 2) for i in indices)
            or tuple(sorted(set(indices))) != indices):
        raise ValueError("Active stage indices must be a nonempty increasing subset of [0,1,2]")
    return indices


class RelationalSidecar(nn.Module):
    TOKEN_GROUPS = {"ground": (0, 4), "relation": (4, 8), "plan": (9, 15)}

    def __init__(
        self,
        video_dim,
        action_dim,
        text_dim,
        *,
        latent_dim=512,
        heads=8,
        num_ea_tokens=15,
        read_gate_init=0.01,
        write_gate_init=0.0,
        action_conditioning=True,
        stage_indices=None,
        disabled_token_group=None,
        refine_attention=True,
    ):
        super().__init__()
        if num_ea_tokens != 15 or latent_dim % heads:
            raise ValueError("Sidecar requires 15 tokens and latent_dim divisible by heads")
        self.action_conditioning = bool(action_conditioning)
        if disabled_token_group is not None and disabled_token_group not in self.TOKEN_GROUPS:
            raise ValueError(f"Unknown Sidecar token group: {disabled_token_group}")
        self.disabled_token_group = disabled_token_group
        self.refine_attention = bool(refine_attention)
        self.role_tokens = nn.Parameter(torch.randn(15, latent_dim) * 0.02)
        self.text = nn.Linear(text_dim, latent_dim)
        self.proprio = nn.Sequential(nn.Linear(160, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        self.stages = nn.ModuleList(
            [SidecarStage(video_dim, action_dim, latent_dim, heads, read_gate_init, write_gate_init) for _ in range(3)]
        )
        self.heads = EAHeads(latent_dim)
        # Select after the original initialization to preserve matching heads and stage parameters.
        self.stage_indices = normalize_stage_indices(stage_indices)
        self.stages = nn.ModuleList([self.stages[i] for i in self.stage_indices])
        if not self.action_conditioning:
            for stage in self.stages:
                stage.write.requires_grad_(False)
        if not self.refine_attention:
            for stage in self.stages:
                for module in (stage.refine, stage.refine_norm, stage.context):
                    module.requires_grad_(False)

    def init_tokens(self, text, text_mask, proprio, proprio_mask):
        b = text.shape[0]
        proprio = proprio.reshape(b, 80)
        mask = proprio_mask.reshape(b, 80).bool()
        if not torch.isfinite(proprio).all() or not torch.isfinite(text).all():
            raise ValueError("Nonfinite current observation")
        arms = torch.stack((mask[:, :10].any(-1), mask[:, 34:44].any(-1)), -1)
        if not arms.any(-1).all():
            raise ValueError("At least one observed arm must be present")
        valid = torch.cat(
            (arms.repeat_interleave(2, 1), arms.repeat_interleave(2, 1), arms.any(-1, keepdim=True), arms.repeat(1, 3)),
            -1,
        )
        if self.disabled_token_group is not None:
            start, end = self.TOKEN_GROUPS[self.disabled_token_group]
            valid[:, start:end] = False
        if text_mask is None:
            text_mask = torch.ones(text.shape[:2], device=text.device, dtype=torch.bool)
        weights = text_mask.to(text.dtype)
        summary = (text * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
        context = self.text(summary) + self.proprio(torch.cat((proprio * mask, mask.to(proprio.dtype)), -1))
        tokens = (self.role_tokens[None].to(context.dtype) + context[:, None]) * valid[..., None]
        return tokens, context, valid, arms

    def read_refine(
        self, index, tokens, current, context, valid, arms, height, width, *,
        detach_head_inputs=False, head_gradient_scale=1.0,
        grounding_output=None, guidance_strength=0.0, uniform_mix=0.5,
    ):
        if current.shape[1] != height * width:
            raise ValueError("Sidecar must read exactly the runtime first-frame grid")
        bias = None
        if grounding_output is not None and guidance_strength > 0:
            bias = grounding_read_bias(
                grounding_output, self.stages[index].read.num_heads, current.dtype, guidance_strength, uniform_mix
            )
        tokens, features = self.stages[index](
            tokens, current, context, valid, height, width, bias, refine_attention=self.refine_attention
        )
        # Keep the original token graph for later stages and Action Write.
        head_tokens = tokens.detach() if detach_head_inputs else tokens
        head_features = features.detach() if detach_head_inputs else features
        if not detach_head_inputs and head_gradient_scale != 1.0:
            # Only the auxiliary branch changes; heads and Write keep their original forward values.
            head_tokens = tokens.detach() + head_gradient_scale * (tokens - tokens.detach())
            head_features = features.detach() + head_gradient_scale * (features - features.detach())
        return tokens, self.heads(head_tokens, head_features, arms, height, width)

    def write_action(self, index, actions, tokens, valid):
        return self.stages[index].write(actions, tokens, valid) if self.action_conditioning else actions
