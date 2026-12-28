# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

"""MiniMax-M3 Lightning Indexer block-sparse attention.

The default is the pure-torch reference: it consumes the Lightning Indexer's
left-packed ``block_indices`` (``[B, S_q, topk]`` with ``-1`` right-padding)
through the installed ``MiniMaxM3VLIndexer.build_block_mask`` and reproduces
``eager_attention_forward`` from ``transformers==5.12.0`` exactly, so the
output matches the eager correctness reference.

On CUDA inference with no attention mask, ``enable_minimax_m3_indexer_kernel``
routes supported layouts (block size 128, GQA group <= 16, head dim <= 128)
through the Triton kernel in :mod:`minimax_m3_sparse_triton`, which walks the
selected 128-token key blocks directly with an online softmax. Every other
call -- masks, training/grad, dropout, unsupported dtypes/geometry, CPU or a
missing Triton install -- falls back to the dense reference using the same
module weights.

Newer transformers releases (5.27+) no longer expose ``build_block_mask`` and
delegate the opt-in wrapper to the original Hugging Face eager forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_TRITON_BLOCK_SIZE = 128
_TRITON_MAX_GQA_GROUP = 16
_TRITON_MAX_HEAD_DIM = 128
_TRITON_AVAILABLE: bool | None = None


def _triton_available() -> bool:
    """Whether the Triton runtime is importable (cached)."""
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        try:
            import triton  # noqa: F401
        except Exception:
            _TRITON_AVAILABLE = False
        else:
            _TRITON_AVAILABLE = True
    return _TRITON_AVAILABLE


def _triton_support_reason(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_indices: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    dropout: float = 0.0,
    output_attentions: bool = False,
) -> str | None:
    """Return ``None`` when the Triton fast path supports the call, else why
    it must fall back to the dense reference."""
    if output_attentions:
        return "output_attentions"
    if attention_mask is not None:
        return "attention_mask"
    if getattr(module, "training", True):
        return "training"
    if torch.is_grad_enabled():
        return "grad_enabled"
    if dropout != 0.0:
        return "dropout"
    if not query_states.is_cuda:
        return "not_cuda"
    if query_states.dtype not in (torch.float16, torch.bfloat16):
        return "unsupported_dtype"
    if (
        key_states.dtype != query_states.dtype
        or value_states.dtype != query_states.dtype
    ):
        return "dtype_mismatch"
    device = query_states.device
    if (
        key_states.device != device
        or value_states.device != device
        or block_indices.device != device
        or position_ids.device != device
    ):
        return "device_mismatch"
    if block_indices.ndim != 3:
        return "block_indices_ndim"
    if block_indices.dtype not in (torch.int32, torch.int64):
        return "block_indices_dtype"
    if position_ids.ndim != 2:
        return "position_ids_ndim"
    if position_ids.dtype not in (torch.int32, torch.int64):
        return "position_ids_dtype"
    if query_states.ndim != 4 or key_states.ndim != 4 or value_states.ndim != 4:
        return "input_ndim"
    batch, num_q_heads, q_len, head_dim = query_states.shape
    k_batch, num_kv_heads, k_len, k_dim = key_states.shape
    if (
        k_batch != batch
        or k_dim != head_dim
        or value_states.shape != key_states.shape
    ):
        return "shape_mismatch"
    if q_len <= 0 or k_len <= 0:
        return "empty_sequence"
    if (
        block_indices.shape[0] != batch
        or block_indices.shape[1] != q_len
        or block_indices.shape[2] <= 0
    ):
        return "block_indices_shape"
    if position_ids.shape != (batch, q_len):
        return "position_ids_shape"
    group = getattr(module, "num_key_value_groups", None)
    if (
        not isinstance(group, int)
        or num_kv_heads <= 0
        or group < 1
        or group > _TRITON_MAX_GQA_GROUP
        or num_q_heads != num_kv_heads * group
    ):
        return "gqa_group"
    indexer = getattr(module, "indexer", None)
    block_size = getattr(indexer, "block_size", None)
    if block_size is None:
        config = getattr(module, "config", None)
        block_size = getattr(config, "index_block_size", None)
    if block_size != _TRITON_BLOCK_SIZE:
        return "block_size"
    if head_dim < 16 or head_dim > _TRITON_MAX_HEAD_DIM:
        return "head_dim"
    if (
        query_states.stride(-1) != 1
        or key_states.stride(-1) != 1
        or value_states.stride(-1) != 1
    ):
        return "non_contiguous_head_dim"
    if not _triton_available():
        return "triton_unavailable"
    return None


def _run_triton(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_indices: torch.Tensor,
    position_ids: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, None]:
    from moe_infinity.kernel import minimax_m3_sparse_triton

    return minimax_m3_sparse_triton.minimax_m3_sparse_attention_triton(
        module,
        query_states,
        key_states,
        value_states,
        block_indices,
        position_ids,
        scaling,
    )


def _hf_minimax_module():
    from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl

    return modeling_minimax_m3_vl


def _supports_legacy_indexer_contract(module) -> bool:
    indexer = getattr(module, "indexer", None)
    return indexer is not None and callable(
        getattr(indexer, "build_block_mask", None)
    )


def _unwrap_attention_forward(forward):
    seen = set()
    while forward is not None and id(forward) not in seen:
        seen.add(id(forward))
        wrapped = getattr(forward, "_minimax_m3_indexer_wrapped", None)
        if wrapped is None:
            return forward
        forward = wrapped
    return None


def _delegate_to_hf_forward(
    self, hidden_states, position_embeddings, attention_mask, cache, kwargs
):
    original = _unwrap_attention_forward(getattr(type(self), "forward", None))
    if original is None or original is indexer_attention_forward:
        raise RuntimeError(
            "MiniMax-M3 kernel cannot resolve the original HF forward."
        )
    return original(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        cache,
        **kwargs,
    )


def _dense_minimax_m3_sparse_attention(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_indices: torch.Tensor,
    position_ids: torch.Tensor,
    scaling: float,
    attention_mask: torch.Tensor | None = None,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference block-sparse attention over the indexer-selected key blocks.

    ``block_indices`` is the indexer contract (left-packed valid key-block ids,
    ``-1`` right-padding). It is composed into the additive attention mask by
    the installed ``MiniMaxM3VLIndexer.build_block_mask`` -- the exact function
    the eager path calls -- so the kernel matches eager and stays robust across
    transformers versions that change the indexer selection layout (the
    per-query ``[B, S_q, topk]`` of 5.12 vs the per-head ``[B, H, S_q, topk]``
    of 5.19). The composed mask then feeds the standard scaled-dot-product math.
    """
    hf = _hf_minimax_module()
    dtype = query_states.dtype
    device = query_states.device
    key_length = key_states.shape[2]

    additive_mask = module.indexer.build_block_mask(
        block_indices, attention_mask, key_length, dtype, device, position_ids
    )

    key = hf.repeat_kv(key_states, module.num_key_value_groups)
    value = hf.repeat_kv(value_states, module.num_key_value_groups)

    attn_weights = torch.matmul(query_states, key.transpose(2, 3)) * scaling
    attn_weights = attn_weights + additive_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        dtype
    )
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def minimax_m3_sparse_attention(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_indices: torch.Tensor,
    position_ids: torch.Tensor,
    scaling: float,
    attention_mask: torch.Tensor | None = None,
    dropout: float = 0.0,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Block-sparse attention over the indexer-selected key blocks.

    Dispatches to the Triton fast path only for supported CUDA inference
    without an attention mask, then falls back to the dense reference
    (including the same module weights) for everything else. The fast path
    produces no attention weights, so an explicit ``output_attentions``
    request also takes the dense fallback and returns the weights.
    """
    if (
        _triton_support_reason(
            module,
            query_states,
            key_states,
            value_states,
            block_indices,
            position_ids,
            attention_mask=attention_mask,
            dropout=dropout,
            output_attentions=output_attentions,
        )
        is None
    ):
        return _run_triton(
            module,
            query_states,
            key_states,
            value_states,
            block_indices,
            position_ids,
            scaling,
        )
    return _dense_minimax_m3_sparse_attention(
        module,
        query_states,
        key_states,
        value_states,
        block_indices,
        position_ids,
        scaling,
        attention_mask=attention_mask,
        dropout=dropout,
    )


def indexer_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in ``MiniMaxM3VLAttention.forward`` routed through the kernel.

    Mirrors the recorded hook: projections, QK-norm, partial RoPE, and indexer
    selection are identical to the eager path; only the dense mask build plus
    attention interface is replaced by :func:`minimax_m3_sparse_attention`.
    On newer compression-mask contracts it delegates once to the HF forward.
    """
    if not _supports_legacy_indexer_contract(self):
        cache = kwargs.pop("cache", None)
        if cache is None:
            cache = past_key_values
        return _delegate_to_hf_forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            cache,
            kwargs,
        )

    hf = _hf_minimax_module()
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(
        self.q_proj(hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    key_states = self.k_norm(
        self.k_proj(hidden_states).view(hidden_shape)
    ).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = hf.apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx
        )

    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(
            key_states.shape[2] - query_states.shape[2],
            key_states.shape[2],
            device=query_states.device,
        )
    position_ids = (
        position_ids if position_ids.ndim > 1 else position_ids.unsqueeze(0)
    ).expand(query_states.shape[0], -1)

    block_indices = self.indexer(
        hidden_states, position_embeddings, past_key_values, position_ids
    )

    output_attentions = kwargs.get("output_attentions")
    if output_attentions is None:
        output_attentions = getattr(self.config, "output_attentions", False)

    attn_output, attn_weights = minimax_m3_sparse_attention(
        self,
        query_states,
        key_states,
        value_states,
        block_indices,
        position_ids,
        scaling=self.scaling,
        attention_mask=attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        output_attentions=bool(output_attentions),
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def make_minimax_m3_indexer_forward(original_forward):
    """Wrap ``MiniMaxM3VLAttention.forward`` behind the opt-in flag.

    The wrapper is a verified no-op unless ``enable_minimax_m3_indexer_kernel``
    is set on the module config and the layer owns an indexer; otherwise it
    delegates to the untouched eager ``original_forward``. It also delegates on
    newer compression-mask contracts and unwraps prior wrapper links.
    """
    base_forward = (
        _unwrap_attention_forward(original_forward) or original_forward
    )

    def forward(self, *args, **kwargs):
        if not getattr(self.config, "enable_minimax_m3_indexer_kernel", False):
            return base_forward(self, *args, **kwargs)
        if getattr(self, "indexer", None) is None:
            return base_forward(self, *args, **kwargs)
        if not _supports_legacy_indexer_contract(self):
            return base_forward(self, *args, **kwargs)
        return indexer_attention_forward(self, *args, **kwargs)

    forward._minimax_m3_indexer_wrapped = base_forward
    return forward
