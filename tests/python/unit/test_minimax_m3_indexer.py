# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

import types
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl")

from transformers.models.minimax_m3_vl import (  # noqa: E402
    modeling_minimax_m3_vl as minimax,
)
from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (  # noqa: E402
    MiniMaxM3VLTextConfig,
)

from moe_infinity.kernel import (  # noqa: E402
    minimax_m3_sparse_attention as sparse_provider,
)
from moe_infinity.kernel.minimax_m3_sparse_attention import (  # noqa: E402
    indexer_attention_forward,
    make_minimax_m3_indexer_forward,
)

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")

SEQ_LEN = 17
BLOCK_SIZE = 4


def _has_block_mask_builder():
    return callable(
        getattr(minimax.MiniMaxM3VLIndexer, "build_block_mask", None)
    )


def _build_tiny_fixture():
    torch.manual_seed(0)
    layer_type = (
        "minimax_m3_sparse"
        if _has_block_mask_builder()
        else "indexed_attention"
    )
    config = MiniMaxM3VLTextConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=1,
        index_n_heads=2,
        index_head_dim=16,
        index_block_size=BLOCK_SIZE,
        index_topk_blocks=2,
        index_local_blocks=1,
        layer_types=[layer_type],
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        vocab_size=128,
        intermediate_size=64,
    )
    config._attn_implementation = "eager"
    module = (
        minimax.MiniMaxM3VLAttention(config, 0).to(dtype=torch.bfloat16).eval()
    )
    hidden_states = torch.randn(
        1, SEQ_LEN, config.hidden_size, dtype=torch.bfloat16
    )
    rotary = minimax.MiniMaxM3VLRotaryEmbedding(config)
    position_ids = torch.arange(SEQ_LEN).unsqueeze(0)
    cos, sin = rotary(hidden_states, position_ids)
    return config, module, hidden_states, (cos, sin), position_ids


def _fixture_attention_mask(config, hidden_states):
    if _has_block_mask_builder():
        return None
    from transformers.masking_utils import create_compression_mask

    return create_compression_mask(config, hidden_states, attention_mask=None)


def _indexer_selection_is_per_head():
    """Detect via a real tiny indexer call whether selection is per-head."""
    config, module, hidden_states, position_embeddings, position_ids = (
        _build_tiny_fixture()
    )
    attention_mask = _fixture_attention_mask(config, hidden_states)
    with torch.no_grad():
        if _has_block_mask_builder():
            block_indices = module.indexer(
                hidden_states, position_embeddings, None, position_ids
            )
        else:
            block_indices, _ = module.indexer(
                hidden_states,
                position_embeddings,
                attention_mask,
                None,
                position_ids=position_ids,
            )
    return block_indices.ndim == 4


def _unmasked_block_scores(module, hidden_states, position_embeddings):
    indexer = module.indexer
    batch, q_len, _ = hidden_states.shape
    idx_q = indexer.q_proj(hidden_states).view(
        batch, q_len, -1, indexer.head_dim
    )
    idx_q = indexer.q_norm(idx_q).transpose(1, 2)
    idx_k = indexer.k_proj(hidden_states).view(
        batch, q_len, 1, indexer.head_dim
    )
    idx_k = indexer.k_norm(idx_k).transpose(1, 2)
    cos, sin = position_embeddings
    idx_q, idx_k = minimax.apply_rotary_pos_emb(
        idx_q, idx_k, cos[..., : indexer.head_dim], sin[..., : indexer.head_dim]
    )
    scores = torch.matmul(idx_q.float(), idx_k.float().transpose(-1, -2))
    k_len = idx_k.shape[2]
    num_key_blocks = -(-k_len // BLOCK_SIZE)
    pad = num_key_blocks * BLOCK_SIZE - k_len
    if pad:
        scores = torch.nn.functional.pad(scores, (0, pad), value=float("-inf"))
    scores = scores.view(
        batch, indexer.num_heads, q_len, num_key_blocks, BLOCK_SIZE
    )
    return scores.amax(dim=-1)


def _attention_cache(config):
    from transformers.cache_utils import DynamicCache

    return DynamicCache(config=config)


def _cache_kwargs(cache):
    if _has_block_mask_builder():
        return {"past_key_values": cache}
    return {"cache": cache}


def _cache_tensors(cache):
    layer = cache.layers[0]
    tensors = {"keys": layer.keys, "values": layer.values}
    if getattr(layer, "idx_keys", None) is not None:
        tensors["idx_keys"] = layer.idx_keys
    for attr in ("compressed_states", "compression_tails"):
        for name, value in (getattr(layer, attr, None) or {}).items():
            if value is not None:
                tensors[f"{attr}_{name}"] = value
    return tensors


def test_tiny_kernel_matches_hf_eager():
    config, module, hidden_states, position_embeddings, position_ids = (
        _build_tiny_fixture()
    )
    attention_mask = _fixture_attention_mask(config, hidden_states)

    with torch.no_grad():
        eager_out, _ = module(
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
        )
        kernel_out, _ = indexer_attention_forward(
            module,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
        )
        if _has_block_mask_builder():
            block_indices = module.indexer(
                hidden_states, position_embeddings, None, position_ids
            )
            topk_indices = None
        else:
            block_indices, topk_indices = module.indexer(
                hidden_states,
                position_embeddings,
                attention_mask,
                None,
                position_ids=position_ids,
            )

    assert kernel_out.shape == eager_out.shape
    assert kernel_out.shape == (1, SEQ_LEN, config.hidden_size)
    assert torch.allclose(kernel_out, eager_out, rtol=1e-2, atol=1e-2)

    assert bool((block_indices == -1).any())
    assert block_indices.ndim in (3, 4)
    heads = () if block_indices.ndim == 3 else (module.indexer.num_heads,)
    assert block_indices.shape == (1, *heads, SEQ_LEN, config.index_topk_blocks)

    q_block = position_ids[0] // BLOCK_SIZE
    valid = block_indices >= 0
    q_block_rows = q_block.reshape(
        (1,) * (block_indices.ndim - 2) + (SEQ_LEN, 1)
    )
    assert bool((~valid | (block_indices <= q_block_rows)).all())

    unmasked = _unmasked_block_scores(
        module, hidden_states, position_embeddings
    )
    if block_indices.ndim == 3:
        unmasked = unmasked.amax(dim=1)
    unmasked_best = unmasked.argmax(dim=-1)
    q_block_future = q_block.reshape(
        (1,) * (unmasked_best.ndim - 1) + (SEQ_LEN,)
    )
    assert bool((unmasked_best > q_block_future).any())

    if topk_indices is not None:
        assert topk_indices.shape == (
            1,
            module.indexer.num_heads,
            SEQ_LEN,
            block_indices.shape[-1] * BLOCK_SIZE,
        )
        offsets = torch.arange(BLOCK_SIZE)
        expanded = (
            (block_indices[..., None] * BLOCK_SIZE + offsets)
            .flatten(-2)
            .clamp_min(-1)
        )
        assert bool((topk_indices <= position_ids[:, None, :, None]).all())
        in_blocks = (topk_indices[..., None] == expanded[..., None, :]).any(-1)
        assert bool(in_blocks[topk_indices >= 0].all())


def test_kernel_flag_defaults_off_and_is_noop(monkeypatch):
    pytest.importorskip("moe_store.wrappers")
    from moe_infinity.boundary import transformers_model_overrides as overrides

    config, module, hidden_states, position_embeddings, position_ids = (
        _build_tiny_fixture()
    )
    attention_mask = _fixture_attention_mask(config, hidden_states)
    assert not getattr(config, "enable_minimax_m3_indexer_kernel", False)

    with torch.no_grad():
        reference_out, _ = module(
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
        )

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("kernel entry point called while flag is off")

    monkeypatch.setattr(
        "moe_infinity.kernel.minimax_m3_sparse_attention."
        "minimax_m3_sparse_attention",
        _raise_if_called,
    )

    overrides.install_transformers_model_overrides()
    try:
        with torch.no_grad():
            noop_out, _ = module(
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids=position_ids,
            )
    finally:
        overrides.restore_context_transformers_model_overrides()
        overrides.restore_runtime_transformers_model_overrides()

    assert torch.equal(noop_out, reference_out)


def _build_sparse_fixture(
    *,
    seq_len: int = 300,
    num_heads: int = 16,
    num_kv_heads: int = 1,
    index_n_heads: int = 2,
    head_dim: int = 128,
    block_size: int = 128,
    topk_blocks: int = 2,
    local_blocks: int = 1,
    hidden_size: int = 32,
    device: str = "cpu",
):
    torch.manual_seed(0)
    layer_type = (
        "minimax_m3_sparse"
        if _has_block_mask_builder()
        else "indexed_attention"
    )
    config = MiniMaxM3VLTextConfig(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        num_hidden_layers=1,
        index_n_heads=index_n_heads,
        index_head_dim=16,
        index_block_size=block_size,
        index_topk_blocks=topk_blocks,
        index_local_blocks=local_blocks,
        layer_types=[layer_type],
        max_position_embeddings=max(64, seq_len * 2),
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        vocab_size=128,
        intermediate_size=64,
    )
    config._attn_implementation = "eager"
    dtype = torch.bfloat16
    module = (
        minimax.MiniMaxM3VLAttention(config, 0)
        .to(device=device, dtype=dtype)
        .eval()
    )
    hidden_states = torch.randn(
        1, seq_len, config.hidden_size, device=device, dtype=dtype
    )
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    rotary = minimax.MiniMaxM3VLRotaryEmbedding(config).to(device)
    cos, sin = rotary(hidden_states, position_ids)
    return config, module, hidden_states, (cos, sin), position_ids


class _FakeTensor:
    def __init__(
        self,
        shape,
        *,
        dtype=torch.bfloat16,
        device=torch.device("cuda:0"),
        is_cuda=True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = is_cuda

    def stride(self, dim=-1):
        return 1 if dim in (-1, self.ndim - 1) else max(1, self.shape[-1])


def test_dispatch_gates_only_supported_no_mask_inference(monkeypatch):
    monkeypatch.setattr(sparse_provider, "_TRITON_AVAILABLE", True)
    module = SimpleNamespace(
        training=False,
        num_key_value_groups=16,
        indexer=SimpleNamespace(block_size=128),
        config=SimpleNamespace(index_block_size=128),
    )
    query = _FakeTensor((1, 16, 8, 128))
    key = _FakeTensor((1, 1, 8, 128))
    value = _FakeTensor((1, 1, 8, 128))
    block_indices = _FakeTensor((1, 8, 2), dtype=torch.long)
    position_ids = _FakeTensor((1, 8), dtype=torch.long)

    def reason(
        qs=query,
        ks=key,
        vs=value,
        bi=block_indices,
        pi=position_ids,
        **kwargs,
    ):
        return sparse_provider._triton_support_reason(
            module, qs, ks, vs, bi, pi, **kwargs
        )

    with torch.no_grad():
        assert reason() is None
        assert reason(attention_mask=object()) == "attention_mask"
        assert reason(dropout=0.1) == "dropout"
        cpu = torch.device("cpu")
        assert (
            reason(qs=_FakeTensor((1, 16, 8, 128), is_cuda=False, device=cpu))
            == "not_cuda"
        )
        assert (
            reason(qs=_FakeTensor((1, 16, 8, 128), dtype=torch.float32))
            == "unsupported_dtype"
        )
        assert (
            reason(ks=_FakeTensor((1, 1, 8, 128), dtype=torch.float16))
            == "dtype_mismatch"
        )
        assert (
            reason(bi=_FakeTensor((1, 16, 8, 2), dtype=torch.long))
            == "block_indices_ndim"
        )
        assert (
            reason(bi=_FakeTensor((1, 8, 2), dtype=torch.float32))
            == "block_indices_dtype"
        )
        assert (
            reason(pi=_FakeTensor((1, 1), dtype=torch.long))
            == "position_ids_shape"
        )
        assert (
            reason(pi=_FakeTensor((1, 8), dtype=torch.float32))
            == "position_ids_dtype"
        )
        module.training = True
        assert reason() == "training"
        module.training = False
        module.indexer.block_size = 64
        assert reason() == "block_size"
        module.indexer.block_size = 128
        module.num_key_value_groups = 32
        assert reason() == "gqa_group"
        module.num_key_value_groups = 16
        wide_q = _FakeTensor((1, 16, 8, 256))
        wide_k = _FakeTensor((1, 1, 8, 256))
        wide_v = _FakeTensor((1, 1, 8, 256))
        assert reason(qs=wide_q, ks=wide_k, vs=wide_v) == "head_dim"
        monkeypatch.setattr(sparse_provider, "_TRITON_AVAILABLE", False)
        assert reason() == "triton_unavailable"
        monkeypatch.setattr(sparse_provider, "_TRITON_AVAILABLE", True)
    with torch.enable_grad():
        assert reason() == "grad_enabled"


@needs_cuda
def test_cuda_triton_selected_blocks_tails_and_gqa(monkeypatch):
    pytest.importorskip("triton")
    _, module, _, _, _ = _build_sparse_fixture(
        seq_len=300,
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        block_size=128,
        device="cuda",
    )
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, seq_len, num_q_heads, num_kv_heads, head_dim = (
        1,
        300,
        32,
        2,
        128,
    )
    torch.manual_seed(1)
    query = torch.randn(
        batch, num_q_heads, seq_len, head_dim, device=device, dtype=dtype
    )
    key = torch.randn(
        batch, num_kv_heads, seq_len, head_dim, device=device, dtype=dtype
    )
    value = torch.randn(
        batch, num_kv_heads, seq_len, head_dim, device=device, dtype=dtype
    )
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    block_indices = torch.full((batch, seq_len, 3), -1, dtype=torch.long)
    for q_idx in range(seq_len):
        q_block = q_idx // 128
        block_indices[0, q_idx, 0] = q_block
        if q_idx % 3 >= 1:
            block_indices[0, q_idx, 1] = (q_block + 1) % 3
        if q_idx % 3 == 1:
            block_indices[0, q_idx, 2] = (q_block + 2) % 3
    block_indices = block_indices.to(device)
    assert bool((block_indices == -1).any())
    scaling = module.scaling

    num_key_blocks = -(-seq_len // 128)
    block_ids = torch.arange(num_key_blocks, device=device)
    block_membership = (
        (block_indices[..., None] == block_ids)
        & (block_indices[..., None] >= 0)
    ).any(dim=-2)
    key_positions = torch.arange(seq_len, device=device)
    selected = block_membership[..., key_positions // 128]
    causal = key_positions[None, :] <= position_ids[:, :, None]
    keep = selected & causal
    min_dtype = torch.finfo(dtype).min
    additive_mask = torch.zeros(
        keep.shape, dtype=dtype, device=device
    ).masked_fill(~keep, min_dtype)
    key_expanded = key.repeat_interleave(num_q_heads // num_kv_heads, dim=1)
    value_expanded = value.repeat_interleave(num_q_heads // num_kv_heads, dim=1)
    weights = torch.softmax(
        torch.matmul(query, key_expanded.transpose(2, 3)) * scaling
        + additive_mask.unsqueeze(1),
        dim=-1,
        dtype=torch.float32,
    ).to(dtype)
    reference = (
        torch.matmul(weights, value_expanded).transpose(1, 2).contiguous()
    )

    def _raise_dense(*args, **kwargs):
        raise AssertionError("dense fallback used for supported CUDA call")

    monkeypatch.setattr(
        sparse_provider, "_dense_minimax_m3_sparse_attention", _raise_dense
    )
    with torch.no_grad():
        out, attn_weights = sparse_provider.minimax_m3_sparse_attention(
            module,
            query,
            key,
            value,
            block_indices,
            position_ids,
            scaling=scaling,
        )
    assert attn_weights is None
    assert out.shape == reference.shape
    assert torch.allclose(out, reference, rtol=2e-2, atol=2e-2)


@needs_cuda
def test_cuda_triton_indexer_parity_forces_fast_path(monkeypatch):
    pytest.importorskip("triton")
    per_head_selection = _indexer_selection_is_per_head()
    if per_head_selection:
        num_heads, num_kv_heads = 32, 2
    else:
        num_heads, num_kv_heads = 16, 1
    (
        config,
        module,
        hidden_states,
        position_embeddings,
        position_ids,
    ) = _build_sparse_fixture(
        seq_len=300,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        index_n_heads=2,
        head_dim=128,
        block_size=128,
        topk_blocks=2,
        local_blocks=1,
        device="cuda",
    )
    assert module.indexer.num_heads == 2
    attention_mask = _fixture_attention_mask(config, hidden_states)
    with torch.no_grad():
        eager_out, eager_weights = module(
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
        )
    assert eager_weights is not None

    with torch.no_grad():
        dense_out, dense_weights = indexer_attention_forward(
            module,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
            output_attentions=True,
        )
    assert dense_weights is not None
    assert torch.allclose(dense_weights, eager_weights, rtol=2e-2, atol=2e-2)
    assert torch.allclose(dense_out, eager_out, rtol=2e-2, atol=2e-2)

    with torch.no_grad():
        if _has_block_mask_builder():
            block_indices = module.indexer(
                hidden_states, position_embeddings, None, position_ids
            )
        else:
            block_indices, _ = module.indexer(
                hidden_states,
                position_embeddings,
                attention_mask,
                None,
                position_ids=position_ids,
            )
    per_head = block_indices.ndim == 4
    assert per_head == per_head_selection

    calls = []
    original_run_triton = sparse_provider._run_triton

    def _counting_run_triton(*args, **kwargs):
        calls.append(1)
        return original_run_triton(*args, **kwargs)

    def _raise_triton(*args, **kwargs):
        raise AssertionError("fast path used for unsupported indexer contract")

    if not _has_block_mask_builder() or per_head:
        monkeypatch.setattr(sparse_provider, "_run_triton", _raise_triton)
        with torch.no_grad():
            fallback_out, fallback_weights = indexer_attention_forward(
                module,
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids=position_ids,
            )
        assert fallback_weights is not None
        assert torch.allclose(
            fallback_weights, eager_weights, rtol=2e-2, atol=2e-2
        )
        assert torch.allclose(fallback_out, eager_out, rtol=2e-2, atol=2e-2)
        assert calls == []
    else:

        def _raise_dense(*args, **kwargs):
            raise AssertionError(
                "dense fallback used; fast path was not forced"
            )

        monkeypatch.setattr(
            sparse_provider, "_run_triton", _counting_run_triton
        )
        monkeypatch.setattr(
            sparse_provider, "_dense_minimax_m3_sparse_attention", _raise_dense
        )
        with torch.no_grad():
            kernel_out, kernel_weights = indexer_attention_forward(
                module,
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids=position_ids,
            )
        assert calls == [1]
        assert kernel_weights is None
        assert kernel_out.shape == eager_out.shape
        assert torch.allclose(kernel_out, eager_out, rtol=2e-2, atol=2e-2)


def test_requested_flag_falls_back_using_module_weights(monkeypatch):
    pytest.importorskip("moe_store.wrappers")
    from moe_infinity.boundary import transformers_model_overrides as overrides

    config, module, hidden_states, position_embeddings, position_ids = (
        _build_tiny_fixture()
    )
    attention_mask = _fixture_attention_mask(config, hidden_states)
    weights_before = {
        name: param.detach().clone()
        for name, param in module.named_parameters()
    }
    with torch.no_grad():
        eager_out, _ = module(
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
        )
    config.enable_minimax_m3_indexer_kernel = True

    def _raise_triton(*args, **kwargs):
        raise AssertionError("fast path called for unsupported tiny fixture")

    monkeypatch.setattr(sparse_provider, "_run_triton", _raise_triton)
    overrides.install_transformers_model_overrides()
    try:
        with torch.no_grad():
            fallback_out, _ = module(
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids=position_ids,
            )
    finally:
        overrides.restore_context_transformers_model_overrides()
        overrides.restore_runtime_transformers_model_overrides()

    assert torch.allclose(fallback_out, eager_out, rtol=1e-2, atol=1e-2)
    for name, param in module.named_parameters():
        assert torch.equal(param, weights_before[name])


def test_archer_config_indexer_kernel_defaults_off():
    from moe_infinity.utils.config import ArcherConfig

    assert ArcherConfig().enable_minimax_m3_indexer_kernel is False


def test_wrapper_preserves_weights_cache_and_double_wrap():
    config, module, hidden_states, position_embeddings, position_ids = (
        _build_tiny_fixture()
    )
    attention_mask = _fixture_attention_mask(config, hidden_states)
    original_forward = minimax.MiniMaxM3VLAttention.forward
    weights_before = {
        name: param.detach().clone()
        for name, param in module.named_parameters()
    }

    cache_reference = _attention_cache(config)
    with torch.no_grad():
        reference_out, _ = original_forward(
            module,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
            **_cache_kwargs(cache_reference),
        )

    config.enable_minimax_m3_indexer_kernel = True
    module.forward = types.MethodType(
        make_minimax_m3_indexer_forward(
            make_minimax_m3_indexer_forward(original_forward)
        ),
        module,
    )

    cache_wrapped = _attention_cache(config)
    with torch.no_grad():
        wrapped_out, _ = module(
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids=position_ids,
            **_cache_kwargs(cache_wrapped),
        )

    assert torch.allclose(wrapped_out, reference_out, rtol=1e-2, atol=1e-2)
    if not _has_block_mask_builder():
        assert torch.equal(wrapped_out, reference_out)
    reference_cache = _cache_tensors(cache_reference)
    wrapped_cache = _cache_tensors(cache_wrapped)
    assert reference_cache.keys() == wrapped_cache.keys()
    for name, tensor in reference_cache.items():
        assert torch.equal(tensor, wrapped_cache[name]), name
    for name, param in module.named_parameters():
        assert torch.equal(param, weights_before[name]), name
