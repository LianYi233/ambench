"""Training-only extension of the original OpenPI Pi0.5.

No prompt parameters, no extra projections, no CPC, and no inference override.
The state_dict is exactly the original Pi0.5 state_dict. SAP uses the same
action projection, time conditioning, Expert Gemma, and output projection.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


def sample_sap_mask(valid, masked_steps=40):
    """Mask up to 40 valid positions per 50-step chunk, not episode padding."""
    valid = valid.bool()
    if valid.ndim != 2 or not bool(valid.any(dim=1).all()):
        raise ValueError("Every action chunk must have at least one valid step.")
    scores = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, torch.inf)
    ranks = scores.argsort(dim=1).argsort(dim=1)
    return valid & (ranks < valid.sum(dim=1).clamp(max=masked_steps)[:, None])


def action_side_parameter(name):
    """All original Expert-side parameters, including action/time projections."""
    return name.startswith((
        "paligemma_with_expert.gemma_expert.",
        "action_in_proj.", "action_out_proj.", "time_mlp_in.", "time_mlp_out.",
    ))


def parameter_groups(model):
    action, vlm = [], []
    for name, p in model.named_parameters():
        if action_side_parameter(name):
            action.append(p)
        elif name.startswith("paligemma_with_expert.paligemma."):
            vlm.append(p)
        else:
            raise RuntimeError(f"Unclassified Pi0.5 parameter: {name}")
    if not action or not vlm:
        raise RuntimeError("Expected nonempty action and VLM parameter groups.")
    return action, vlm


def freeze_vlm_update(vlm, *, action_only_objective):
    """Freeze weights without changing DDP's parameter registration.

    AdamW skips parameters whose grad is None, including their moments and
    decoupled weight decay. In the matched conditional control VLM gradients
    are computed/all-reduced, then discarded. In SAP they must already be
    absent because the VLM is never called. Both methods leave VLM weights
    unchanged during the first 2000 updates.
    """
    if action_only_objective and any(p.grad is not None for p in vlm):
        raise RuntimeError("SAP unexpectedly produced a VLM gradient.")
    for p in vlm:
        p.grad = None


class ActionFirstPi05(PI0Pytorch):
    """Original Pi0.5 with an optional action-only training objective."""

    def forward(self, observation, actions, noise=None, time=None, *, objective="flow", valid=None):
        if objective == "flow":
            # Keep the original conditional training objective, including
            # the 32D padded flow target and all 50 positions, unchanged.
            return super().forward(observation, actions, noise=noise, time=time)
        if objective != "sap" or observation is not None or valid is None:
            raise ValueError("SAP requires only actions and an episode-validity mask.")
        if actions.ndim != 3 or actions.shape[1:] != (self.config.action_horizon, self.config.action_dim):
            raise ValueError(f"Unexpected actions shape {actions.shape}")
        valid = valid.to(device=actions.device, dtype=torch.bool)
        if valid.shape != actions.shape[:2]:
            raise ValueError("Invalid SAP padding mask.")
        masked = sample_sap_mask(valid)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        actions = torch.where(valid[..., None], actions, 0.0)
        noise = torch.where(valid[..., None], noise, 0.0)
        tau = time[:, None, None]
        # Only the selected temporal tokens are noised; visible tokens
        # are clean expert actions. Episode padding is not context.
        xt = torch.where(masked[..., None], tau * noise + (1 - tau) * actions, actions)
        suffix, pad, _, cond = self.embed_suffix(None, xt, time)
        if suffix.shape[:2] != valid.shape:
            raise RuntimeError("SAP must contain exactly the original action tokens, no prompts.")
        pad = pad & valid
        att = pad[:, :, None] & pad[:, None, :]
        positions = torch.arange(suffix.shape[1], device=suffix.device)[None].expand(suffix.shape[0], -1)
        expert = self.paligemma_with_expert.gemma_expert.model
        expert.config._attn_implementation = "eager"
        dtype = expert.layers[0].self_attn.q_proj.weight.dtype

        def expert_forward(emb, mask4d, pos, tcond):
            (_, out), _ = self.paligemma_with_expert.forward(
                attention_mask=mask4d, position_ids=pos, past_key_values=None,
                inputs_embeds=[None, emb], use_cache=False,
                adarms_cond=[None, tcond],
            )
            return out

        out = self._apply_checkpoint(expert_forward, suffix.to(dtype),
                                     self._prepare_attention_masks_4d(att), positions, cond)
        v = self.action_out_proj(out.float())
        # Same 32D per-action target as the baseline, only masked valid steps.
        return F.mse_loss(v[masked], (noise - actions)[masked])
