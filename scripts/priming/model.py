"""Dual-prompt, action-first adaptation of the pinned OpenPI Pi0.5.

Adapted from LianYi233/PrimingVLA at 9079660d67af57a7b4b5d5a7077a57dc2508f08e.
The backbone is untouched. This module lives outside the OpenPI git submodule.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


def prompt_attention(pad, prefix_length, n_vlm, n_action, query_offset=0):
    """Original PrimingVLA visibility for [obs, VLM prompt, expert prompt, action].

    Expert prompts cannot read the observation prefix, but can read actions.
    Action queries can read all valid keys; observations cannot read prompts.
    This same mask is used in conditional training and cached inference.
    """
    pos = torch.arange(pad.shape[1], device=pad.device)
    q = pos[query_offset:, None]
    k = pos[None, :]
    obs_end = prefix_length - n_vlm
    action_start = prefix_length + n_action
    allowed = torch.where(
        q < obs_end, k < obs_end,
        torch.where(q < prefix_length, k < prefix_length,
                    (q >= action_start) | (k >= prefix_length)),
    )
    return allowed[None] & pad[:, query_offset:, None] & pad[:, None, :]


def sample_mask(valid, masked_steps=40, full_mask=False):
    """Uniformly mask up to 40 valid positions; never select episode padding."""
    if full_mask:
        return valid
    scores = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, torch.inf)
    ranks = scores.argsort(dim=1).argsort(dim=1)
    return valid & (ranks < valid.sum(1).clamp(max=masked_steps)[:, None])


def shuffled_actions(actions, valid):
    """Negative control: shuffle valid time positions only, preserving values."""
    scores = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, torch.inf)
    indices = scores.argsort(dim=1, stable=True)
    return actions.gather(1, indices.unsqueeze(-1).expand_as(actions))


class PrimingPi05(PI0Pytorch):
    """16+16 trainable FP32 soft prompts; the entire pretrained Pi0.5 is frozen."""

    def __init__(self, cfg, n_vlm=16, n_action=16, init_std=0.02):
        if not cfg.pi05 or not cfg.discrete_state_input:
            raise ValueError("Priming requires Pi0.5 discrete state.")
        if cfg.action_horizon != 50 or cfg.action_dim != 32:
            raise ValueError("Expected H50 and the original 32D internal action interface.")
        if min(n_vlm, n_action) < 1:
            raise ValueError("Both prompt banks must be nonempty.")
        super().__init__(cfg)
        self.requires_grad_(False)
        self.n_vlm = n_vlm
        self.n_action = n_action
        vlm_width = self.paligemma_with_expert.paligemma.config.text_config.hidden_size
        expert_width = self.action_in_proj.out_features
        self.vlm_prompt = nn.Parameter(torch.randn(n_vlm, vlm_width, dtype=torch.float32) * init_std)
        self.action_prompt = nn.Parameter(torch.randn(n_action, expert_width, dtype=torch.float32) * init_std)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        # Frozen observation embeddings have no trainable input. Prompts are
        # appended after the entire padded observation prefix.
        with torch.no_grad():
            embs, pad, att = super().embed_prefix(images, img_masks, lang_tokens, lang_masks)
        b = embs.shape[0]
        p = self.vlm_prompt.to(embs.dtype)[None].expand(b, -1, -1)
        ppad = torch.ones((b, self.n_vlm), device=pad.device, dtype=torch.bool)
        patt = torch.zeros_like(ppad)
        patt[:, 0] = True
        return torch.cat((embs, p), 1), torch.cat((pad, ppad), 1), torch.cat((att, patt), 1)

    def embed_suffix(self, state, noisy_actions, timestep):
        # Pi0.5 ignores continuous state here; state tokens are in the prefix.
        embs, pad, _, cond = super().embed_suffix(state, noisy_actions, timestep)
        b = embs.shape[0]
        p = self.action_prompt.to(embs.dtype)[None].expand(b, -1, -1)
        ppad = torch.ones((b, self.n_action), device=pad.device, dtype=torch.bool)
        pad = torch.cat((ppad, pad), 1)
        att = torch.zeros_like(pad)
        att[:, 0] = True
        return torch.cat((p, embs), 1), pad, att, cond

    def _expert_dtype(self):
        return self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype

    def _prefix_dtype(self):
        return self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype

    def _velocity(self, obs, xt, t):
        images, masks, tokens, token_masks, state = self._preprocess_observation(obs, train=True)
        prefix, pp, _ = self.embed_prefix(images, masks, tokens, token_masks)
        suffix, sp, _, cond = self.embed_suffix(state, xt, t)
        pad = torch.cat((pp, sp), 1)
        mask = prompt_attention(pad, pp.shape[1], self.n_vlm, self.n_action)
        positions = pad.long().cumsum(1) - 1
        # Use OpenPI's joint transformer (with its internal layer checkpointing).
        (_, out), _ = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(mask),
            position_ids=positions, past_key_values=None,
            inputs_embeds=[prefix.to(self._prefix_dtype()), suffix.to(self._expert_dtype())],
            use_cache=False, adarms_cond=[None, cond],
        )
        return self.action_out_proj(out[:, -self.config.action_horizon:].float())

    def _sap_velocity(self, xt, t, valid):
        suffix, sp, _, cond = self.embed_suffix(None, xt, t)
        sp = torch.cat((sp[:, :self.n_action], valid), 1)
        mask = prompt_attention(sp, 0, 0, self.n_action)
        positions = torch.arange(sp.shape[1], device=sp.device)[None].expand(sp.shape[0], -1)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

        def expert(emb, mask4d, positions, cond):
            (_, out), _ = self.paligemma_with_expert.forward(
                attention_mask=mask4d, position_ids=positions, past_key_values=None,
                inputs_embeds=[None, emb], use_cache=False, adarms_cond=[None, cond],
            )
            return out

        out = self._apply_checkpoint(
            expert, suffix.to(self._expert_dtype()),
            self._prepare_attention_masks_4d(mask), positions, cond,
        )
        return self.action_out_proj(out[:, -self.config.action_horizon:].float())

    def forward(self, observation, actions, *, valid=None, objective="flow"):
        """Masked flow inpainting for SAP; standard full flow for Bridge/Adaptation."""
        if actions.ndim != 3 or actions.shape[1:] != (50, 32):
            raise ValueError(f"Expected (B,50,32) actions, got {actions.shape}")
        noise = self.sample_noise(actions.shape, actions.device)
        t = self.sample_time(actions.shape[0], actions.device)
        tau = t[:, None, None]
        if objective == "flow":
            if observation is None:
                raise ValueError("Conditional flow requires observations.")
            xt = tau * noise + (1 - tau) * actions
            return F.mse_loss(self._velocity(observation, xt, t), noise - actions)
        if objective not in {"sap", "full_mask", "shuffled"} or valid is None:
            raise ValueError("Action-only SAP requires a valid-position mask.")
        valid = valid.bool()
        if valid.shape != actions.shape[:2] or not bool(valid.any(dim=1).all()):
            raise ValueError("Invalid action padding mask.")
        if objective == "shuffled":
            actions = shuffled_actions(actions, valid)
        actions = torch.where(valid[..., None], actions, 0.0)
        noise = torch.where(valid[..., None], noise, 0.0)
        masked = sample_mask(valid, full_mask=(objective == "full_mask"))
        xt = torch.where(masked[..., None], tau * noise + (1 - tau) * actions, actions)
        v = self._sap_velocity(xt, t, valid)
        loss = (v - (noise - actions)).square()
        # Select only masked, valid positions. Same internal 32D flow target.
        return loss[masked].mean()

    def denoise_step(self, state, prefix_pad_masks, past_key_values, x_t, timestep):
        # Override the upstream suffix mask: expert prompt queries must not
        # attend to prefix keys. Otherwise training and inference differ.
        suffix, sp, _, cond = self.embed_suffix(state, x_t, timestep)
        prefix_len = prefix_pad_masks.shape[1]
        pad = torch.cat((prefix_pad_masks, sp), 1)
        mask = prompt_attention(pad, prefix_len, self.n_vlm, self.n_action, query_offset=prefix_len)
        positions = prefix_pad_masks.long().sum(1)[:, None] + sp.long().cumsum(1) - 1
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
        (_, out), _ = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(mask),
            position_ids=positions, past_key_values=past_key_values,
            inputs_embeds=[None, suffix.to(self._expert_dtype())],
            use_cache=False, adarms_cond=[None, cond],
        )
        return self.action_out_proj(out[:, -self.config.action_horizon:].float())


@torch.no_grad()
def _candidate_rate(p, group, state, lr):
    """Compute relative next AdamW learning update, excluding weight decay.

    Prompts are FP32 and each optimizer group contains exactly one tensor.
    No optimizer state is mutated. foreach/fused are disabled in the trainer.
    """
    if p.grad is None:
        return 0.0
    beta1, beta2 = group["betas"]
    m = state.get("exp_avg", torch.zeros_like(p)).detach().clone()
    v = state.get("exp_avg_sq", torch.zeros_like(p)).detach().clone()
    m.lerp_(p.grad, 1 - beta1)
    v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
    step = int(state.get("step", 0)) + 1
    den = v.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
    candidate = p.detach().clone().addcdiv_(m, den, value=-lr / (1 - beta1 ** step))
    return float((candidate - p).norm() / p.norm().clamp_min(1e-12))


@torch.no_grad()
def cpc_step(optimizer, *, enabled, ratio=2.0):
    """Bound the action-prompt AdamW relative learning update by VLM rate/2.

    Like original CPC/CABO, SAP bypasses this constraint. Decoupled weight
    decay is excluded when measuring candidate rates, but scaled with LR.
    """
    vlm, action = optimizer.param_groups
    p, q = vlm["params"][0], action["params"][0]
    lr = float(action["lr"])
    vr = _candidate_rate(p, vlm, optimizer.state.get(p, {}), float(vlm["lr"]))
    ar = _candidate_rate(q, action, optimizer.state.get(q, {}), lr)
    if not math.isfinite(vr) or not math.isfinite(ar):
        raise FloatingPointError("Nonfinite CPC candidate rate.")
    scale = 1.0
    if enabled and ar > vr / ratio:
        scale = min(1.0, vr / ratio / ar)
        # Check the actual native FP32 candidate; back off for rounding.
        for _ in range(32):
            if _candidate_rate(q, action, optimizer.state.get(q, {}), lr * scale) <= vr / ratio:
                break
            scale *= 0.99
        else:
            scale = 0.0
    action["lr"] = lr * scale
    try:
        optimizer.step()
    finally:
        action["lr"] = lr
    return vr, ar, scale
