# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

"""Triton block-sparse attention for the MiniMax-M3 Lightning Indexer.

One program handles one (batch, query position, KV head) triple and all query
heads of that KV head's GQA group (16 heads at production geometry, 64 query
heads / 4 KV heads). It walks the indexer's left-packed ``block_indices``
``[B, S_q, topk]`` directly, attending only the selected 128-token key blocks
with an online softmax, causal positions (key slot <= query position) and
``-1`` block padding. The output is written in the ``[B, S_q, H_q, D]``
layout the existing provider returns, without materialising the dense mask or
the dense attention weights.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from moe_infinity.kernel._device import device_guard

_LOG2E = 1.4426950408889634
BLOCK_SIZE = 128
MAX_GQA_GROUP = 16
MAX_HEAD_DIM = 128


def _next_power_of_two(value: int) -> int:
    return 1 << (max(1, value) - 1).bit_length()


@triton.jit
def _minimax_m3_sparse_attention_kernel(
    Q,
    K,
    V,
    BIDX,
    POS,
    OUT,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_ob,
    stride_os,
    stride_oh,
    stride_bb,
    stride_bq,
    stride_bj,
    stride_pb,
    stride_pq,
    q_len,
    num_kv_heads,
    k_len,
    topk,
    scale_log2,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    q_idx = pid % q_len
    bh = pid // q_len
    h_kv = bh % num_kv_heads
    b = bh // num_kv_heads

    b64 = b.to(tl.int64)
    q64 = q_idx.to(tl.int64)
    hkv64 = h_kv.to(tl.int64)

    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D_PAD)
    offs_n = tl.arange(0, BLOCK_N)
    g_ok = offs_g < G
    d_ok = offs_d < D

    q_ptrs = (
        Q
        + b64 * stride_qb
        + (hkv64 * G + offs_g[:, None]) * stride_qh
        + q64 * stride_qs
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=g_ok[:, None] & d_ok[None, :], other=0.0)

    q_pos = tl.load(POS + b64 * stride_pb + q64 * stride_pq)

    k_base = K + b64 * stride_kb + hkv64 * stride_kh
    v_base = V + b64 * stride_vb + hkv64 * stride_vh
    bidx_base = BIDX + b64 * stride_bb + q64 * stride_bq

    m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)

    for j in range(topk):
        block = tl.load(bidx_base + j * stride_bj)
        if block >= 0:
            k_offs = block.to(tl.int64) * BLOCK_N + offs_n.to(tl.int64)
            valid = (k_offs < k_len) & (k_offs <= q_pos)
            k_ptrs = k_base + k_offs[:, None] * stride_ks + offs_d[None, :]
            k = tl.load(k_ptrs, mask=valid[:, None] & d_ok[None, :], other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale_log2
            s = tl.where(valid[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)

            v_ptrs = v_base + k_offs[:, None] * stride_vs + offs_d[None, :]
            v = tl.load(v_ptrs, mask=valid[:, None] & d_ok[None, :], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    out_ptrs = (
        OUT
        + b64 * stride_ob
        + q64 * stride_os
        + (hkv64 * G + offs_g[:, None]) * stride_oh
        + offs_d[None, :]
    )
    tl.store(
        out_ptrs,
        out.to(OUT.dtype.element_ty),
        mask=g_ok[:, None] & d_ok[None, :],
    )


@device_guard
def minimax_m3_sparse_attention_triton(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_indices: torch.Tensor,
    position_ids: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, None]:
    """Run the block-sparse Triton kernel.

    Returns ``(attn_output, None)`` where ``attn_output`` has the provider's
    ``[B, S_q, H_q, D]`` layout. Callers must have checked the support
    predicate (CUDA, no mask, inference, block size 128, supported geometry).
    """
    batch, num_q_heads, q_len, head_dim = query_states.shape
    num_kv_heads = key_states.shape[1]
    k_len = key_states.shape[2]
    topk = block_indices.shape[2]
    group = num_q_heads // num_kv_heads

    g_pad = max(16, _next_power_of_two(group))
    d_pad = max(16, _next_power_of_two(head_dim))

    out = torch.empty(
        (batch, q_len, num_q_heads, head_dim),
        dtype=query_states.dtype,
        device=query_states.device,
    )
    grid = (batch * num_kv_heads * q_len,)
    _minimax_m3_sparse_attention_kernel[grid](
        query_states,
        key_states,
        value_states,
        block_indices,
        position_ids,
        out,
        query_states.stride(0),
        query_states.stride(1),
        query_states.stride(2),
        key_states.stride(0),
        key_states.stride(1),
        key_states.stride(2),
        value_states.stride(0),
        value_states.stride(1),
        value_states.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        block_indices.stride(0),
        block_indices.stride(1),
        block_indices.stride(2),
        position_ids.stride(0),
        position_ids.stride(1),
        q_len,
        num_kv_heads,
        k_len,
        topk,
        float(scaling) * _LOG2E,
        G=group,
        G_PAD=g_pad,
        D=head_dim,
        D_PAD=d_pad,
        BLOCK_N=BLOCK_SIZE,
        num_warps=4,
        num_stages=1,
    )
    return out, None
