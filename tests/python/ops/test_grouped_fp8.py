"""Grouped block-128 FP8 SwiGLU routed layer (experimental, sm120)."""

import copy
import pickle

import pytest
import torch

pytest.importorskip("triton")

from moe_infinity.kernel import grouped_fp8 as gf
from tests.python.ops.conftest import (
    requires_cuda,
    requires_fp8,
    requires_triton,
)

E4M3_MAX = 448.0


def _cpu_experts(E=2, I=256, H=128):
    def w(rows, cols):
        return torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)

    def s(rows, cols):
        return torch.zeros((rows // 128, cols // 128), dtype=torch.float32)

    return [
        (w(I, H), s(I, H), w(I, H), s(I, H), w(H, I), s(H, I)) for _ in range(E)
    ]


def test_prepare_fp8_experts_cpu_contract():
    experts = _cpu_experts(E=3, I=256, H=128)
    prepared = gf.prepare_fp8_experts(experts)
    assert isinstance(prepared, gf.PreparedFP8Experts)
    assert prepared.num_experts == 3
    assert prepared.hidden == 128
    assert prepared.intermediate == 256
    assert prepared.device == torch.device("cpu")
    assert prepared._pointer_table.dtype == torch.int64
    assert prepared._pointer_table.shape == (3, 6)
    assert prepared._pointer_table.is_contiguous()
    assert not hasattr(prepared, "pointer_table")
    assert not hasattr(prepared, "experts")
    for e, tensors in enumerate(experts):
        for j, t in enumerate(tensors):
            assert prepared._experts[e][j].data_ptr() == t.data_ptr()
            assert int(prepared._pointer_table[e, j]) == t.data_ptr()


def test_prepare_fp8_experts_validation():
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    s = torch.zeros((1, 1), dtype=torch.float32)
    with pytest.raises(TypeError):
        gf.prepare_fp8_experts(None)
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts([])
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts([(w, s)])
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts([None])
    with pytest.raises(TypeError):
        gf.prepare_fp8_experts(
            [(torch.zeros((128, 128), dtype=torch.bfloat16), s, w, s, w, s)]
        )
    with pytest.raises(TypeError):
        gf.prepare_fp8_experts([(w, s.half(), w, s, w, s)])
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts([(w, torch.zeros((2, 1)), w, s, w, s)])
    noncontig = torch.zeros((128, 256), dtype=torch.float8_e4m3fn)[:, ::2]
    assert not noncontig.is_contiguous()
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts([(noncontig, s, w, s, w, s)])
    bad_dim = torch.zeros((100, 128), dtype=torch.float8_e4m3fn)
    bad_s = torch.zeros((1, 1), dtype=torch.float32)
    with pytest.raises(ValueError):
        gf.prepare_fp8_experts(
            [(bad_dim, bad_s, bad_dim, bad_s, bad_dim, bad_s)]
        )


def test_prepare_fp8_experts_rejects_unaligned_weights():
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    s = torch.zeros((1, 1), dtype=torch.float32)
    buf = torch.zeros(128 * 128 + 1, dtype=torch.float8_e4m3fn)
    unaligned = buf[1:].view(128, 128)
    assert unaligned.is_contiguous()
    assert unaligned.data_ptr() % 16 != 0
    for slot in range(3):
        item = [w, s, w, s, w, s]
        item[slot * 2] = unaligned
        with pytest.raises(ValueError, match="aligned"):
            gf.prepare_fp8_experts([tuple(item)])


def test_prepared_experts_constructor_is_hardened():
    experts = _cpu_experts(E=2)
    prepared = gf.prepare_fp8_experts(experts)
    with pytest.raises(TypeError):
        gf.PreparedFP8Experts(prepared._pointer_table)
    with pytest.raises(TypeError):
        gf.PreparedFP8Experts(experts, prepared._pointer_table)
    with pytest.raises(TypeError):
        gf.PreparedFP8Experts(
            experts=experts, pointer_table=prepared._pointer_table
        )
    with pytest.raises(TypeError):
        gf.PreparedFP8Experts([(1, 2, 3, 4, 5, 6)])
    with pytest.raises(ValueError):
        gf.PreparedFP8Experts([])
    with pytest.raises(AttributeError):
        prepared.num_experts = 1
    with pytest.raises(AttributeError):
        prepared._pointer_table = prepared._pointer_table
    with pytest.raises(AttributeError):
        prepared._experts = ()


def test_prepared_experts_rejects_pickle_and_copy():
    prepared = gf.prepare_fp8_experts(_cpu_experts(E=1))
    with pytest.raises(TypeError):
        pickle.dumps(prepared)
    with pytest.raises(TypeError):
        copy.deepcopy(prepared)
    with pytest.raises(TypeError):
        copy.copy(prepared)


def test_grouped_fp8_rejects_raw_pointers_and_validates_cpu():
    experts = _cpu_experts(E=1, I=128, H=128)
    prepared = gf.prepare_fp8_experts(experts)
    assert gf.grouped_fp8_supported(torch.device("cpu")) is False
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    ids = torch.zeros((2, 1), dtype=torch.int64)
    w = torch.zeros((2, 1), dtype=torch.float32)
    with pytest.raises(TypeError):
        gf.grouped_fp8(x, ids, w, prepared._pointer_table)
    with pytest.raises(TypeError):
        gf.grouped_fp8(x, ids, w, {"experts": experts})
    with pytest.raises(ValueError):
        gf.grouped_fp8(x, ids, w, prepared)
    with pytest.raises(TypeError):
        gf.grouped_fp8(x.float(), ids, w, prepared)
    with pytest.raises(ValueError):
        gf.grouped_fp8(x[:, :64].contiguous(), ids, w, prepared)
    with pytest.raises(ValueError):
        gf.grouped_fp8(x, ids[:1], w, prepared)
    with pytest.raises(TypeError):
        gf.grouped_fp8(x, ids.float(), w, prepared)
    with pytest.raises(TypeError):
        gf.grouped_fp8(x, ids, w.double(), prepared)


def _skip_unless_supported():
    if not gf.grouped_fp8_supported():
        pytest.skip("grouped_fp8 requires sm_120 + RTX PRO 6000")


def _make_experts(E, H, I, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def weight(rows, cols):
        w = (torch.randn(rows, cols, generator=gen, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        s = (
            torch.rand(rows // 128, cols // 128, generator=gen, device="cuda")
            * 0.04
            + 0.01
        )
        return w.contiguous(), s.contiguous()

    experts = []
    for _ in range(E):
        gate, gate_s = weight(I, H)
        up, up_s = weight(I, H)
        down, down_s = weight(H, I)
        experts.append((gate, gate_s, up, up_s, down, down_s))
    return experts


def _dequant(w, s):
    return w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)


def _quant_act(x):
    m, k = x.shape
    g = x.float().view(m, k // 128, 128)
    amax = g.abs().amax(-1, keepdim=True)
    nz = amax > 0
    scale = torch.where(nz, amax / E4M3_MAX, torch.zeros_like(amax))
    inv = torch.where(nz, E4M3_MAX / amax, torch.zeros_like(amax))
    q = (g * inv).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(m, k)


def _reference(x, ids, weights, experts):
    T, H = x.shape
    k = ids.shape[1]
    E = len(experts)
    out = torch.zeros(T, H, dtype=torch.float32, device=x.device)
    xq = _quant_act(x)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        deq = []
        for gate, gs, up, us, down, ds in experts:
            deq.append(
                (_dequant(gate, gs), _dequant(up, us), _dequant(down, ds))
            )
        for j in range(k):
            col = ids[:, j]
            for e in range(E):
                tok = (col == e).nonzero(as_tuple=False).squeeze(1)
                if tok.numel() == 0:
                    continue
                gate, up, down = deq[e]
                xr = xq[tok]
                gate_out = xr @ gate.T
                h = gate_out * torch.sigmoid(gate_out) * (xr @ up.T)
                hq = _quant_act(h)
                y = hq @ down.T
                out.index_add_(0, tok, y * weights[tok, j].unsqueeze(1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return out


def _rel_err(out, ref):
    denom = ref.norm().clamp_min(1e-12)
    return ((out - ref).norm() / denom).item()


@requires_cuda
@requires_fp8
@requires_triton
@pytest.mark.parametrize(
    "T,E,k,H,I",
    [
        (1, 4, 1, 256, 128),
        (17, 3, 2, 256, 256),
        (64, 8, 2, 256, 128),
        (150, 12, 4, 512, 256),
    ],
)
def test_grouped_fp8_matches_dequant_reference(T, E, k, H, I):
    _skip_unless_supported()
    experts = _make_experts(E, H, I, seed=100 + T)
    gen = torch.Generator(device="cuda").manual_seed(200 + T)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    if T > 1:
        x[0] = 0
    ids = torch.randint(
        0, E, (T, k), generator=gen, device="cuda", dtype=torch.int64
    )
    w = torch.rand(T, k, generator=gen, device="cuda", dtype=torch.float32)
    prepared = gf.prepare_fp8_experts(experts)
    out = gf.grouped_fp8(x, ids, w, prepared)
    ref = _reference(x, ids, w, experts)
    assert out.dtype == torch.float32
    assert out.shape == (T, H)
    assert torch.isfinite(out).all()
    assert _rel_err(out, ref) < 1e-2


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_skew_empty_and_duplicate_experts():
    _skip_unless_supported()
    T, E, k, H, I = 257, 8, 4, 256, 256
    experts = _make_experts(E, H, I, seed=7)
    gen = torch.Generator(device="cuda").manual_seed(8)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    ids = torch.full((T, k), 2, dtype=torch.int64, device="cuda")
    ids[:9, 0] = 5
    ids[:9, 1] = 5
    w = torch.rand(T, k, generator=gen, device="cuda", dtype=torch.float32)
    prepared = gf.prepare_fp8_experts(experts)
    out = gf.grouped_fp8(x, ids, w, prepared)
    ref = _reference(x, ids, w, experts)
    assert torch.isfinite(out).all()
    assert _rel_err(out, ref) < 1e-2


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_invalid_ids_zero_contribution():
    _skip_unless_supported()
    T, E, k, H, I = 96, 5, 3, 256, 128
    experts = _make_experts(E, H, I, seed=13)
    gen = torch.Generator(device="cuda").manual_seed(14)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    ids = torch.randint(
        0, E, (T, k), generator=gen, device="cuda", dtype=torch.int64
    )
    ids[::7, 0] = -1
    ids[::5, 1] = E
    ids[1::11, 2] = E + 100
    ids[3, :] = 1
    ids[4, :] = 0
    ids[0, :] = -1
    ids[0, 0] = E + 1
    w = torch.rand(T, k, generator=gen, device="cuda", dtype=torch.float32)
    prepared = gf.prepare_fp8_experts(experts)
    out = gf.grouped_fp8(x, ids, w, prepared)
    ref = _reference(x, ids, w, experts)
    assert torch.isfinite(out).all()
    assert _rel_err(out, ref) < 1e-2
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    half = T // 2
    bad = torch.full((half, k), E, dtype=torch.int64, device="cuda")
    out_bad = gf.grouped_fp8(x[:half], bad, w[:half], prepared)
    assert torch.equal(out_bad, torch.zeros_like(out_bad))


@requires_cuda
@requires_fp8
@requires_triton
def test_slot_reduce_masks_poisoned_invalid_slots():
    _skip_unless_supported()
    T, k, H, E = 4, 3, 256, 4
    KH = H // 128
    # _grouped_down_kernel never writes invalid-route slots, so the reduction
    # must never read them: poison every slot with NaN first.
    slots = torch.full(
        (T * k, H), float("nan"), dtype=torch.float32, device="cuda"
    )
    ids = torch.full((T, k), -1, dtype=torch.int64, device="cuda")
    # Row 0: valid neighbouring slots 0 and 2 around an invalid NaN slot 1.
    ids[0, 0] = 1
    ids[0, 1] = -1
    ids[0, 2] = 3
    slots[0 * k + 0] = 1.5
    slots[0 * k + 2] = 2.25
    # Row 1: invalid ids include a negative and int64 values >= 2**32 (which
    # would alias expert 0 if the id were truncated to int32).
    ids[1, 0] = 2**32
    ids[1, 1] = -7
    ids[1, 2] = 2**32 + 1
    # Row 2: all-invalid row, must reduce to an exact zero row.
    # Row 3: one valid slot surrounded by poisoned invalid slots.
    ids[3, 1] = 0
    slots[3 * k + 1] = -4.75
    out = torch.full((T, H), float("nan"), dtype=torch.float32, device="cuda")
    gf._slot_reduce_kernel[(T, KH)](
        slots, ids, out, H, E, TOP_K=k, BLOCK_H=128, num_warps=4
    )
    expected = torch.zeros((T, H), dtype=torch.float32, device="cuda")
    expected[0] = 1.5 + 2.25
    expected[3] = -4.75
    assert torch.isfinite(out).all()
    assert torch.equal(out, expected)


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_int32_ids_and_pointer_table_contract():
    _skip_unless_supported()
    T, E, k, H, I = 40, 4, 2, 256, 128
    experts = _make_experts(E, H, I, seed=17)
    prepared = gf.prepare_fp8_experts(experts)
    assert prepared._pointer_table.dtype == torch.int64
    assert prepared._pointer_table.shape == (E, 6)
    assert prepared._pointer_table.is_cuda
    for e, tensors in enumerate(experts):
        for j, t in enumerate(tensors):
            assert prepared._experts[e][j].data_ptr() == t.data_ptr()
            assert int(prepared._pointer_table[e, j].item()) == t.data_ptr()
    gen = torch.Generator(device="cuda").manual_seed(41)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    ids = torch.randint(
        0, E, (T, k), generator=gen, device="cuda", dtype=torch.int32
    )
    w = torch.rand(T, k, generator=gen, device="cuda", dtype=torch.float32)
    out = gf.grouped_fp8(x, ids, w, prepared)
    ref = _reference(x, ids, w, experts)
    assert _rel_err(out, ref) < 1e-2


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_chunking_is_bounded_and_consistent(monkeypatch):
    _skip_unless_supported()
    T, E, k, H, I = 200, 6, 3, 256, 128
    experts = _make_experts(E, H, I, seed=19)
    gen = torch.Generator(device="cuda").manual_seed(20)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    ids = torch.randint(
        0, E, (T, k), generator=gen, device="cuda", dtype=torch.int64
    )
    ids[5, 0] = -1
    w = torch.rand(T, k, generator=gen, device="cuda", dtype=torch.float32)
    prepared = gf.prepare_fp8_experts(experts)
    full = gf.grouped_fp8(x, ids, w, prepared)
    assert gf._SCRATCH_BUDGET_BYTES == 4 * 1024**3
    budget = 1 << 16
    chunk = gf._chunk_tokens(k, H, I, budget)
    assert 0 < chunk < T
    monkeypatch.setattr(gf, "_SCRATCH_BUDGET_BYTES", budget)
    chunked = gf.grouped_fp8(x, ids, w, prepared)
    assert _rel_err(chunked, full) < 1e-5


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_empty_batch_and_zero_topk():
    _skip_unless_supported()
    T, E, k, H, I = 4, 2, 2, 256, 128
    experts = _make_experts(E, H, I, seed=23)
    prepared = gf.prepare_fp8_experts(experts)
    x = torch.randn(T, H, device="cuda").bfloat16()
    ids_empty = torch.empty((0, k), dtype=torch.int64, device="cuda")
    w_empty = torch.empty((0, k), dtype=torch.float32, device="cuda")
    out0 = gf.grouped_fp8(x[:0], ids_empty, w_empty, prepared)
    assert out0.shape == (0, H)
    assert out0.dtype == torch.float32
    ids_zero = torch.empty((T, 0), dtype=torch.int64, device="cuda")
    w_zero = torch.empty((T, 0), dtype=torch.float32, device="cuda")
    outz = gf.grouped_fp8(x, ids_zero, w_zero, prepared)
    zeros = torch.zeros((T, H), dtype=torch.float32, device="cuda")
    assert torch.equal(outz, zeros)


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_hardware_gate(monkeypatch):
    I = H = 128
    wg = torch.empty((I, H), dtype=torch.float8_e4m3fn, device="cuda")
    wd = torch.empty((H, I), dtype=torch.float8_e4m3fn, device="cuda")
    s = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    prepared = gf.prepare_fp8_experts([(wg, s, wg, s, wd, s)])
    x = torch.zeros((4, H), dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros((4, 1), dtype=torch.int64, device="cuda")
    w = torch.ones((4, 1), dtype=torch.float32, device="cuda")
    monkeypatch.setattr(gf, "_device_ok", lambda idx: False)
    with pytest.raises(RuntimeError, match="sm_120"):
        gf.grouped_fp8(x, ids, w, prepared)


@requires_cuda
@requires_fp8
@requires_triton
def test_grouped_fp8_rejects_cross_stream_use():
    _skip_unless_supported()
    T, E, k, H, I = 4, 2, 1, 128, 128
    experts = _make_experts(E, H, I, seed=31)
    prepared = gf.prepare_fp8_experts(experts)
    gen = torch.Generator(device="cuda").manual_seed(32)
    x = torch.randn(T, H, generator=gen, device="cuda").bfloat16()
    ids = torch.zeros((T, k), dtype=torch.int64, device="cuda")
    w = torch.ones((T, k), dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with pytest.raises(RuntimeError, match="stream"):
            gf.grouped_fp8(x, ids, w, prepared)
