from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from model.config import TransformerConfig

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

from flash_attn import flash_attn_func, flash_attn_varlen_func

try:
    from flash_attn.ops.triton.layer_norm import RMSNorm as FusedRMSNorm
    HAS_FUSED_NORM = True
except ImportError:
    HAS_FUSED_NORM = False

HAS_FUSED_CE = False

logger = logging.get_logger(__name__)


# ---------------------------------------------------------------------------
# Rotary Position Embedding
# ---------------------------------------------------------------------------

def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(x, cos, sin):
    """x: (..., seq, heads, dim), cos/sin: (seq, 1, dim)"""
    return x * cos + _rotate_half(x) * sin


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        self.register_buffer("inv_freq", torch.empty(dim // 2, dtype=torch.float32), persistent=False)
        self._cos_cached = None
        self._sin_cached = None
        self._cached_seq_len = 0
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
            self.inv_freq.copy_(inv_freq)
            self._cached_seq_len = 0

    def _update_cache(self, seq_len: int, device, dtype):
        if seq_len <= self._cached_seq_len and self._cos_cached is not None:
            return
        self._cached_seq_len = seq_len
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq, dim)
        self._cos_cached = emb.cos().to(dtype).unsqueeze(-2)  # (seq, 1, dim)
        self._sin_cached = emb.sin().to(dtype).unsqueeze(-2)

    def forward(self, q, k, seqlen_offset=0, max_seqlen=None, cu_seqlens=None):
        # q, k: (batch, seq, heads, dim) or (total_tokens, heads, dim)
        seq_dim = -3
        seq_len = max_seqlen or q.shape[seq_dim]
        self._update_cache(seq_len, q.device, q.dtype)

        if cu_seqlens is not None:
            # Variable length: compute per-token positions from cu_seqlens
            total_len = q.shape[seq_dim]
            global_pos = torch.arange(total_len, device=q.device)
            seq_idx = torch.searchsorted(cu_seqlens, global_pos, right=True) - 1
            positions = global_pos - cu_seqlens[seq_idx]
            cos = self._cos_cached[positions]
            sin = self._sin_cached[positions]
        else:
            end = seqlen_offset + q.shape[seq_dim]
            cos = self._cos_cached[seqlen_offset:end]
            sin = self._sin_cached[seqlen_offset:end]

        return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 32,
        num_kv_heads: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        window_size: int | None = None,
        rope_theta: float | None = 10000.,
        max_position_embeddings: int | None = None,
        layer_idx: int = None,
        depth_temp_gamma: float = 1.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = hidden_size // num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.window_size = window_size
        self.max_position_embeddings = max_position_embeddings
        self.layer_idx = layer_idx
        self.depth_temp_gamma = depth_temp_gamma

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

        self.rotary = RotaryEmbedding(dim=self.head_dim, base=rope_theta or 10000.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        batch_size, q_len, _ = hidden_states.size()

        # (batch, seq, num_heads, head_dim)
        q = rearrange(self.q_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)
        k = rearrange(self.k_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)
        v = rearrange(self.v_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        cu_seqlens = kwargs.get('cu_seqlens')
        seqlen_offset = 0
        max_seqlen = q_len

        if past_key_values is not None:
            seqlen_offset = past_key_values.get_seq_length(self.layer_idx)
            max_seqlen = q_len + seqlen_offset

        if self.max_position_embeddings is not None:
            max_seqlen = max(max_seqlen, self.max_position_embeddings)

        q, k = self.rotary(q, k, seqlen_offset=seqlen_offset, max_seqlen=max_seqlen, cu_seqlens=cu_seqlens)

        if past_key_values is not None:
            cache_has_content = past_key_values.get_seq_length(self.layer_idx) > 0
            k_cached, v_cached = past_key_values.update(
                attn_state=(k.flatten(-2, -1), v.flatten(-2, -1)),
                layer_idx=self.layer_idx,
                offset=q_len,
                cache_kwargs=dict(window_size=self.window_size),
            )['attn_state']
            if cache_has_content:
                k = rearrange(k_cached, '... (h d) -> ... h d', d=self.head_dim)
                v = rearrange(v_cached, '... (h d) -> ... h d', d=self.head_dim)

        window = (-1, -1) if self.window_size is None else (self.window_size - 1, 0)
        scale = (self.head_dim ** -0.5) / (self.depth_temp_gamma ** (self.layer_idx ** 0.5))

        if cu_seqlens is not None:
            o = flash_attn_varlen_func(
                q.squeeze(0), k.squeeze(0), v.squeeze(0),
                cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
                causal=True, window_size=window, softmax_scale=scale,
            ).unsqueeze(0)
        else:
            o = flash_attn_func(q, k, v, causal=True, window_size=window, softmax_scale=scale)

        o = o.reshape(batch_size, q_len, -1)
        o = self.o_proj(o)
        return o, None, past_key_values


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class GatedMLP(nn.Module):
    """SwiGLU / GeGLU gated MLP."""

    def __init__(self, hidden_size: int, hidden_ratio: int = 4, intermediate_size: int | None = None, hidden_act: str = 'swish', act_scale: float = 1.0):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = int(hidden_size * hidden_ratio * 2 / 3)
            intermediate_size = 256 * ((intermediate_size + 256 - 1) // 256)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU() if hidden_act == 'swish' else nn.GELU()
        self.act_scale = act_scale

    def forward(self, x, **kwargs):
        return self.down_proj(self.act_scale * self.act(self.gate_proj(x)) * self.up_proj(x))


class MLP(nn.Module):
    """Simple two-layer MLP (no gating)."""

    def __init__(self, hidden_size: int, hidden_ratio: int = 4, intermediate_size: int | None = None, hidden_act: str = 'swish', act_scale: float = 1.0):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = int(hidden_size * hidden_ratio)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU() if hidden_act == 'swish' else nn.GELU()
        self.act_scale = act_scale

    def forward(self, x, **kwargs):
        return self.down_proj(self.act_scale * self.act(self.up_proj(x)))


# ---------------------------------------------------------------------------
# Initialization helpers
# ---------------------------------------------------------------------------

def get_ortho(dim: int, device=None):
    A = torch.randn(dim, dim, device=device)
    U, _, Vh = torch.linalg.svd(A)
    return U, Vh


def get_ortho_like(dim: int, alpha: float, beta: float, device='cuda'):
    low = -((3 ** 0.5) / (dim ** 0.5))
    high = (3 ** 0.5) / (dim ** 0.5)
    A = alpha * (low + (high - low) * torch.rand(dim, dim, device=device)) + beta * torch.eye(dim, device=device)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    sqrt_S = torch.diag(torch.sqrt(S))
    return U @ sqrt_S, sqrt_S @ Vh


def suo_initialize(m: int, k: int, device='cuda'):
    """SUO (Spectral Uniform Orthogonal) initialization."""
    if m <= k:
        X = torch.randn(m, k, device=device)
        A = X @ X.T
        eigenvalues, eigenvectors = torch.linalg.eigh(A)
        inv_sqrt = eigenvalues.clamp(min=1e-8).rsqrt()
        return (eigenvectors @ torch.diag(inv_sqrt) @ eigenvectors.T) @ X
    else:
        X = torch.randn(k, m, device=device)
        A = X @ X.T
        eigenvalues, eigenvectors = torch.linalg.eigh(A)
        inv_sqrt = eigenvalues.clamp(min=1e-8).rsqrt()
        return ((eigenvectors @ torch.diag(inv_sqrt) @ eigenvectors.T) @ X).T


def apply_mimetic_init(model, config: TransformerConfig):
    """Apply mimetic initialization to attention layers."""
    alpha, beta = config.init_alpha, config.init_beta
    num_heads = config.num_heads
    head_dim = config.hidden_size // num_heads
    device = model.embeddings.weight.device

    for i, layer in enumerate(model.layers):
        for h in range(num_heads):
            Q, K = get_ortho_like(config.hidden_size, alpha, beta, device=device)
            Q, K = Q[:, :head_dim], K.T[:, :head_dim]
            layer.attn.q_proj.weight.data[h * head_dim:(h + 1) * head_dim].copy_(Q.T.contiguous())
            layer.attn.k_proj.weight.data[h * head_dim:(h + 1) * head_dim].copy_(K.T.contiguous())

        V, Proj = get_ortho(config.hidden_size, device=device)
        layer.attn.v_proj.weight.data.copy_(V.T.contiguous())
        layer.attn.o_proj.weight.data.copy_(Proj.contiguous())

    logger.info(f"Applied mimetic init (alpha={alpha}, beta={beta})")


def apply_suo_init(model, config: TransformerConfig):
    """Apply SUO initialization to MLP layers."""
    device = model.embeddings.weight.device
    for layer in model.layers:
        mlp = layer.mlp
        if hasattr(mlp, 'gate_proj'):
            m, k = mlp.gate_proj.weight.shape
            mlp.gate_proj.weight.data.copy_(suo_initialize(m, k, device=device))
        m, k = mlp.up_proj.weight.shape
        mlp.up_proj.weight.data.copy_(suo_initialize(m, k, device=device))
        m, k = mlp.down_proj.weight.shape
        mlp.down_proj.weight.data.copy_(suo_initialize(m, k, device=device))
    logger.info("Applied SUO initialization to MLP layers")


def apply_ortho_qk_init(model, config: TransformerConfig):
    """Orthogonal QK initialization: Q=K=scale*O."""
    scale = config.ortho_init
    num_heads = config.num_heads
    head_dim = config.hidden_size // num_heads
    device = model.embeddings.weight.device

    for layer in model.layers:
        for h in range(num_heads):
            O, _ = get_ortho(config.hidden_size, device=device)
            QK = scale * O[:, :head_dim]
            layer.attn.q_proj.weight.data[h * head_dim:(h + 1) * head_dim].copy_(QK.T.contiguous())
            layer.attn.k_proj.weight.data[h * head_dim:(h + 1) * head_dim].copy_(QK.T.contiguous())
        V, Proj = get_ortho(config.hidden_size, device=device)
        layer.attn.v_proj.weight.data.copy_(V.T.contiguous())
        layer.attn.o_proj.weight.data.copy_(Proj.contiguous())

    logger.info(f"Applied orthogonal QK init (scale={scale})")


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig, layer_idx: int):
        super().__init__()
        self.skipless = config.skipless
        self.fuse_norm = config.fuse_norm and HAS_FUSED_NORM

        if self.fuse_norm:
            self.attn_norm = FusedRMSNorm(config.hidden_size, eps=config.norm_eps)
            self.mlp_norm = FusedRMSNorm(config.hidden_size, eps=config.norm_eps)
        else:
            self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.mlp_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)

        self.attn = Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm,
            window_size=config.window_size,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
            layer_idx=layer_idx,
            depth_temp_gamma=config.depth_temp_gamma,
        )

        act_scale = config.depth_gelu_scale ** (layer_idx ** 0.5)
        self.norm_scale = 1.0 / (config.depth_norm_scale ** (layer_idx ** 0.5))

        if config.hidden_act in ['swish', 'gelu']:
            self.mlp = GatedMLP(
                hidden_size=config.hidden_size,
                hidden_ratio=config.hidden_ratio,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                act_scale=act_scale,
            )
        elif config.hidden_act in ['swishmlp', 'gelumlp']:
            self.mlp = MLP(
                hidden_size=config.hidden_size,
                hidden_ratio=config.hidden_ratio,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act.replace('mlp', ''),
                act_scale=act_scale,
            )
        else:
            raise ValueError(f"Unsupported hidden_act: {config.hidden_act}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states) * self.norm_scale

        hidden_states, attentions, past_key_values = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )

        if not self.skipless:
            if self.fuse_norm:
                hidden_states, residual = self.mlp_norm(hidden_states, residual, True)
                hidden_states = hidden_states * self.norm_scale
            else:
                hidden_states = residual + hidden_states
                residual = hidden_states
                hidden_states = self.mlp_norm(hidden_states) * self.norm_scale
        else:
            residual = hidden_states
            hidden_states = self.mlp_norm(hidden_states) * self.norm_scale

        hidden_states = self.mlp(hidden_states, **kwargs)

        if not self.skipless:
            hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attentions,)
        if use_cache:
            outputs += (past_key_values,)
        return outputs


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class TransformerPreTrainedModel(PreTrainedModel):
    config_class = TransformerConfig
    base_model_prefix = 'model'
    supports_gradient_checkpointing = True
    _no_split_modules = ['TransformerBlock']

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, 'reset_parameters'):
            module.reset_parameters()


class TransformerModel(TransformerPreTrainedModel):

    def __init__(self, config: TransformerConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([TransformerBlock(config, i) for i in range(config.num_hidden_layers)])

        if config.fuse_norm and HAS_FUSED_NORM:
            self.norm = FusedRMSNorm(config.hidden_size, eps=config.norm_eps)
        else:
            self.norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)

        self.gradient_checkpointing = False

        # Print config summary
        use_mimetic = config.init_alpha is not None and config.init_beta is not None
        print("=" * 60)
        print(f"  Transformer: {config.num_hidden_layers}L / {config.hidden_size}H / {config.num_heads}heads")
        print(f"  Skipless: {config.skipless} | MLP: {config.hidden_act}")
        print(f"  Init: mimetic={use_mimetic} | SUO={config.suo} | ortho={config.ortho_init}")
        print("=" * 60)

        # Apply custom initialization after post_init
        self._use_mimetic = use_mimetic
        self._use_suo = config.suo
        self._use_ortho = config.ortho_init
        self.post_init()

    def post_init(self):
        super().post_init()
        if self._use_mimetic:
            apply_mimetic_init(self, self.config)
        if self._use_suo:
            apply_suo_init(self, self.config)
        if self._use_ortho is not None:
            apply_ortho_qk_init(self, self.config)

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        output_attentions = output_attentions or False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_attns = () if output_attentions else None
        next_cache = None

        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    layer, hidden_states, attention_mask, past_key_values,
                    output_attentions, use_cache, use_reentrant=False, **kwargs,
                )
            else:
                layer_outputs = layer(
                    hidden_states, attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache, **kwargs,
                )

            hidden_states = layer_outputs[0]
            if use_cache:
                next_cache = layer_outputs[2 if output_attentions else 1]
            if output_attentions:
                all_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_attns,
        )


class TransformerForCausalLM(TransformerPreTrainedModel):

    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}

    def __init__(self, config: TransformerConfig):
        super().__init__(config)
        self.model = TransformerModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | None = 0,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -logits_to_keep:])

        loss = None
        if labels is not None:
            if self.criterion is None:
                if self.config.fuse_cross_entropy and HAS_FUSED_CE:
                    self.criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    self.criterion = nn.CrossEntropyLoss()

            labels = labels.to(hidden_states.device)
            ignore_index = getattr(self.criterion, 'ignore_index', -100)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], ignore_index)), 1)
            loss = self.criterion(logits.view(labels.numel(), -1), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else None,
            hidden_states=outputs.hidden_states if return_dict else None,
            attentions=outputs.attentions if return_dict else None,
        )