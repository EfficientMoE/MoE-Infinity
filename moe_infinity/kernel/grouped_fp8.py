"""Standalone grouped block-128 FP8 SwiGLU routed layer (experimental, sm120).

Goal (#351 / #357 prefill): run all routed experts of a token batch in one
grouped launch sequence with no per-expert Python loop and no host sync.

Weight format (checkpoint-native blockwise FP8):
    gate/up  ``[I, H]`` e4m3fn + scale ``[I // 128, H // 128]`` fp32
    down     ``[H, I]`` e4m3fn + scale ``[H // 128, I // 128]`` fp32

Data flow per token chunk (scratch target bounded by
``_SCRATCH_BUDGET_BYTES``, excluding tile padding, sort buffers and routing
metadata):

1. ``_quantize_fp8_kernel``: dynamic per-token, per-128-channel e4m3
   quantisation of ``x`` (fp32 scale = amax / 448).
2. Device-side routing via ``torch.sort`` / ``torch.searchsorted``:
   flattened ``(token, slot)`` routes are sorted by expert; invalid ids
   (``< 0`` or ``>= E``) go to a sentinel bucket that builds no active
   tile. The padded tile list has the fixed upper bound
   ``ceil(routes / BLOCK_M) + E`` and is built vectorised, never per expert.
3. ``_grouped_gemm1_kernel``: fused gate/up e4m3 x e4m3 ``tl.dot`` grouped
   GEMM, block-128 weight scales applied after every K block, SwiGLU, and
   per-row per-128 activation quantisation of the intermediate.
4. ``_grouped_down_kernel``: grouped e4m3 x e4m3 down GEMM, routing weight
   applied, written to the route's original ``[T, k]`` slot (no atomics).
5. ``_slot_reduce_kernel``: stable fp32 reduction over the ``k`` slots in
   original slot order.

No weight is dequantised as a whole and no ``.item()`` / host sync is used
on the hot path. Invalid ids are filtered before any pointer read.

Hardware specificity (docs/hardware-gated-kernels.md): the kernels use
sm_120 FP8 ``tl.dot`` and tile sizes tuned for the RTX PRO 6000 Blackwell
(sm_120, 188 SMs, 128 MiB L2). ``grouped_fp8`` is gated on ``SM120`` and
``RTX_PRO_6000``; other devices raise ``RuntimeError`` and keep their
existing expert path. ``MOE_INFINITY_UNVALIDATED_HW=1`` lifts only the
``RTX_PRO_6000`` gate, never ``SM120``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl

from moe_infinity.kernel._device import device_guard
from moe_infinity.utils.hw_profile import RTX_PRO_6000, SM120, supports

_BLOCK = 128
_E4M3_MAX = 448.0
_PTR_COLS = 6
# Target scratch budget for one token chunk (4 GiB): the [routes, H] fp32
# slot buffer dominates; chunking keeps it bounded for large T. This is a
# target excluding padded intermediate tile buffers, sort buffers and routing
# metadata, so the actual peak allocation can exceed it slightly.
_SCRATCH_BUDGET_BYTES = 4 * 1024**3


@dataclass(frozen=True, init=False)
class PreparedFP8Experts:
    """Validated FP8 experts, private pointer table and preparation stream.

    Construct with ``PreparedFP8Experts(experts)`` (or
    :func:`prepare_fp8_experts`), which runs the full validation internally
    and creates the private ``[E, 6]`` int64 pointer table. Fields are
    read-only.

    Storage is borrowed, not copied: the object retains detached aliases of
    the weight and scale tensors so their storage stays alive for its
    lifetime. Callers must not resize or rebind that storage (e.g.
    ``resize_``, ``set_`` or replacing a tuple entry) while the prepared
    object is alive, or the pointers go stale. Pickling and copying are
    rejected for the same reason.

    CUDA tensors are ``record_stream``-ed onto the preparation stream (the
    current stream at construction); :func:`grouped_fp8` requires callers to
    use that same stream.
    """

    _experts: tuple[tuple[torch.Tensor, ...], ...]
    _pointer_table: torch.Tensor
    _stream: torch.cuda.Stream | None
    num_experts: int
    hidden: int
    intermediate: int
    device: torch.device

    def __init__(self, experts) -> None:
        entries, device, hidden, intermediate = _validate_experts(experts)
        stream = None
        if device.type == "cuda":
            stream = torch.cuda.current_stream(device)
            for tensors in entries:
                for tensor in tensors:
                    tensor.record_stream(stream)
        ptr_rows = [
            [tensor.data_ptr() for tensor in tensors] for tensors in entries
        ]
        pointer_table = torch.tensor(
            ptr_rows, dtype=torch.int64, device=device
        ).contiguous()
        if stream is not None:
            pointer_table.record_stream(stream)
        object.__setattr__(self, "_experts", entries)
        object.__setattr__(self, "_pointer_table", pointer_table)
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "num_experts", len(entries))
        object.__setattr__(self, "hidden", hidden)
        object.__setattr__(self, "intermediate", intermediate)
        object.__setattr__(self, "device", device)

    def __reduce_ex__(self, protocol):
        raise TypeError(
            "PreparedFP8Experts holds raw weight pointers and cannot be "
            "pickled or copied; rebuild it with prepare_fp8_experts on the "
            "target device and stream"
        )


def _check_expert(idx, item, device, hidden, intermediate):
    names = ("gate", "gate_scale", "up", "up_scale", "down", "down_scale")
    if not isinstance(item, (list, tuple)) or len(item) != _PTR_COLS:
        raise ValueError(f"experts[{idx}] must be a six-tensor tuple")
    gate, gate_s, up, up_s, down, down_s = item
    tensors = (gate, gate_s, up, up_s, down, down_s)
    item_device = (
        tensors[0].device if isinstance(tensors[0], torch.Tensor) else None
    )
    for t, name in zip(tensors, names):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"experts[{idx}].{name} must be a torch.Tensor")
        if t.device.type not in ("cpu", "cuda"):
            raise ValueError(f"experts[{idx}].{name} must be CPU or CUDA")
        if t.device != item_device:
            raise ValueError(f"experts[{idx}].{name} device mismatch")
        if device is not None and t.device != device:
            raise ValueError(f"experts[{idx}].{name} device mismatch")
    for w, name in ((gate, "gate"), (up, "up"), (down, "down")):
        if w.dtype != torch.float8_e4m3fn:
            raise TypeError(f"experts[{idx}].{name} must be e4m3fn")
        if w.dim() != 2:
            raise ValueError(f"experts[{idx}].{name} must be 2D")
        if not w.is_contiguous():
            raise ValueError(f"experts[{idx}].{name} must be contiguous")
        if w.data_ptr() % 16:
            raise ValueError(f"experts[{idx}].{name} must be 16-byte aligned")
    for s, name in (
        (gate_s, "gate_scale"),
        (up_s, "up_scale"),
        (down_s, "down_scale"),
    ):
        if s.dtype != torch.float32:
            raise TypeError(f"experts[{idx}].{name} must be float32")
        if s.dim() != 2:
            raise ValueError(f"experts[{idx}].{name} must be 2D")
        if not s.is_contiguous():
            raise ValueError(f"experts[{idx}].{name} must be contiguous")
    if gate.shape != up.shape:
        raise ValueError(f"experts[{idx}] gate/up shape mismatch")
    i_dim, h_dim = gate.shape
    if i_dim <= 0 or h_dim <= 0 or i_dim % _BLOCK or h_dim % _BLOCK:
        raise ValueError(
            f"experts[{idx}] hidden/intermediate must be positive "
            "multiples of 128"
        )
    if down.shape != (h_dim, i_dim):
        raise ValueError(f"experts[{idx}] down shape mismatch")
    exp_gate_s = (i_dim // _BLOCK, h_dim // _BLOCK)
    exp_down_s = (h_dim // _BLOCK, i_dim // _BLOCK)
    if gate_s.shape != exp_gate_s or up_s.shape != exp_gate_s:
        raise ValueError(f"experts[{idx}] gate/up scale shape mismatch")
    if down_s.shape != exp_down_s:
        raise ValueError(f"experts[{idx}] down scale shape mismatch")
    if hidden is not None and (h_dim != hidden or i_dim != intermediate):
        raise ValueError(f"experts[{idx}] shape differs from expert 0")
    return tensors, h_dim, i_dim


def _validate_experts(experts):
    if not isinstance(experts, (list, tuple)):
        raise TypeError("experts must be a list or tuple of tuples")
    if len(experts) == 0:
        raise ValueError("experts must not be empty")
    entries = []
    device = None
    hidden = intermediate = None
    for idx, item in enumerate(experts):
        tensors, h_dim, i_dim = _check_expert(
            idx, item, device, hidden, intermediate
        )
        if device is None:
            device = tensors[0].device
        if hidden is None:
            hidden, intermediate = h_dim, i_dim
        entries.append(tuple(t.detach() for t in tensors))
    return tuple(entries), device, hidden, intermediate


def prepare_fp8_experts(experts) -> PreparedFP8Experts:
    """Validate FP8 experts and build a :class:`PreparedFP8Experts`.

    Args:
        experts: list of ``(gate, gate_scale, up, up_scale, down, down_scale)``.
            Weights are contiguous, 16-byte aligned e4m3fn ``[I, H]`` /
            ``[H, I]``; scales are contiguous fp32
            ``[N // 128, K // 128]``. All tensors of an expert list must
            share one device (CPU or one CUDA device).

    Returns:
        :class:`PreparedFP8Experts` borrowing the tensors (do not resize or
        rebind their storage while in use) with the private int64 pointer
        table recorded on the current stream.
    """
    return PreparedFP8Experts(experts)


def grouped_fp8_supported(device=None) -> bool:
    """True if ``device`` passes both the SM120 and RTX PRO 6000 gates."""
    if not torch.cuda.is_available():
        return False
    return supports(SM120, device) and supports(RTX_PRO_6000, device)


@lru_cache(maxsize=None)
def _device_ok(index: int) -> bool:
    return supports(SM120, index) and supports(RTX_PRO_6000, index)


def _block_m(routes: int, num_experts: int) -> int:
    rows_per_expert = routes / max(1, min(num_experts, routes))
    if rows_per_expert <= 16:
        return 16
    if rows_per_expert <= 32:
        return 32
    return 64


def _chunk_tokens(k, hidden, intermediate, budget) -> int:
    per_token = (
        k * hidden * 4
        + hidden
        + (hidden // _BLOCK) * 4
        + k * intermediate * (1.0 + 4.0 / _BLOCK)
    )
    return max(1, int(budget // per_token))


@triton.jit
def _quantize_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    H,
    KH,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    offs = kb * BLOCK_H + tl.arange(0, BLOCK_H)
    v = tl.load(x_ptr + t * H + offs).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = amax / 448.0
    inv = tl.where(amax > 0.0, 448.0 / amax, 0.0)
    q = tl.clamp(v * inv, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + t * H + offs, q)
    tl.store(s_ptr + t * KH + kb, scale)


@triton.jit
def _grouped_gemm1_kernel(
    ptr_table_ptr,
    order_ptr,
    tile_expert_ptr,
    tile_row_base_ptr,
    tile_nrows_ptr,
    xq_ptr,
    xs_ptr,
    hq_ptr,
    hs_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    KH: tl.constexpr,
    KI: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0) // KI
    pid_n = tl.program_id(0) % KI
    e = tl.load(tile_expert_ptr + pid_m)
    if e < 0:
        return
    rows = tl.arange(0, BLOCK_M)
    nrows = tl.load(tile_nrows_ptr + pid_m)
    row_valid = rows < nrows
    base = tl.load(tile_row_base_ptr + pid_m)
    route = tl.load(order_ptr + base + rows, mask=row_valid, other=0)
    tok = route // TOP_K
    e64 = e.to(tl.int64)
    g_ptr = tl.load(ptr_table_ptr + e64 * 6 + 0).to(
        tl.pointer_type(tl.float8e4nv)
    )
    g_ptr = tl.multiple_of(g_ptr, 16)
    gs_ptr = tl.load(ptr_table_ptr + e64 * 6 + 1).to(
        tl.pointer_type(tl.float32)
    )
    u_ptr = tl.load(ptr_table_ptr + e64 * 6 + 2).to(
        tl.pointer_type(tl.float8e4nv)
    )
    u_ptr = tl.multiple_of(u_ptr, 16)
    us_ptr = tl.load(ptr_table_ptr + e64 * 6 + 3).to(
        tl.pointer_type(tl.float32)
    )
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    rows_n = pid_n * BLOCK_N + offs_n
    tok_off = tok.to(tl.int64) * H
    n_scale = pid_n.to(tl.int64) * KH
    g_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    u_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, KH):
        k0 = kb * BLOCK_K
        x_tile = tl.load(
            xq_ptr + tok_off[:, None] + (k0 + offs_k)[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        xs = tl.load(xs_ptr + tok * KH + kb, mask=row_valid, other=0.0)
        w_off = rows_n[:, None].to(tl.int64) * H + (k0 + offs_k)[None, :]
        g_w = tl.load(g_ptr + w_off)
        u_w = tl.load(u_ptr + w_off)
        g_scale = tl.load(gs_ptr + n_scale + kb)
        u_scale = tl.load(us_ptr + n_scale + kb)
        sx = xs[:, None]
        g_acc += tl.dot(x_tile, tl.trans(g_w)) * (sx * g_scale)
        u_acc += tl.dot(x_tile, tl.trans(u_w)) * (sx * u_scale)
    act = g_acc * tl.sigmoid(g_acc) * u_acc
    amax = tl.max(tl.abs(act), axis=1)
    scale = amax / 448.0
    inv = tl.where(amax > 0.0, 448.0 / amax, 0.0)
    q = tl.clamp(act * inv[:, None], -448.0, 448.0).to(tl.float8e4nv)
    out_rows = (pid_m * BLOCK_M + rows).to(tl.int64)
    cols = pid_n * BLOCK_N + offs_n
    tl.store(
        hq_ptr + out_rows[:, None] * I + cols[None, :],
        q,
        mask=row_valid[:, None],
    )
    tl.store(
        hs_ptr + out_rows * KI + pid_n,
        scale,
        mask=row_valid,
    )


@triton.jit
def _grouped_down_kernel(
    ptr_table_ptr,
    order_ptr,
    tile_expert_ptr,
    tile_row_base_ptr,
    tile_nrows_ptr,
    hq_ptr,
    hs_ptr,
    wroute_ptr,
    slot_out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    KH: tl.constexpr,
    KI: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0) // KH
    pid_n = tl.program_id(0) % KH
    e = tl.load(tile_expert_ptr + pid_m)
    if e < 0:
        return
    rows = tl.arange(0, BLOCK_M)
    nrows = tl.load(tile_nrows_ptr + pid_m)
    row_valid = rows < nrows
    base = tl.load(tile_row_base_ptr + pid_m)
    route = tl.load(order_ptr + base + rows, mask=row_valid, other=0)
    e64 = e.to(tl.int64)
    d_ptr = tl.load(ptr_table_ptr + e64 * 6 + 4).to(
        tl.pointer_type(tl.float8e4nv)
    )
    d_ptr = tl.multiple_of(d_ptr, 16)
    ds_ptr = tl.load(ptr_table_ptr + e64 * 6 + 5).to(
        tl.pointer_type(tl.float32)
    )
    h_rows = (pid_m * BLOCK_M + rows).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    rows_n = pid_n * BLOCK_N + offs_n
    n_scale = pid_n.to(tl.int64) * KI
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, KI):
        k0 = kb * BLOCK_K
        h_tile = tl.load(
            hq_ptr + h_rows[:, None] * I + (k0 + offs_k)[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        hs = tl.load(hs_ptr + h_rows * KI + kb, mask=row_valid, other=0.0)
        w_off = rows_n[:, None].to(tl.int64) * I + (k0 + offs_k)[None, :]
        d_w = tl.load(d_ptr + w_off)
        d_scale = tl.load(ds_ptr + n_scale + kb)
        acc += tl.dot(h_tile, tl.trans(d_w)) * (hs[:, None] * d_scale)
    w = tl.load(wroute_ptr + route, mask=row_valid, other=0.0)
    out_off = route[:, None] * H + (pid_n * BLOCK_N + offs_n)[None, :]
    tl.store(
        slot_out_ptr + out_off,
        acc * w[:, None],
        mask=row_valid[:, None],
    )


@triton.jit
def _slot_reduce_kernel(
    slot_ptr,
    ids_ptr,
    out_ptr,
    H,
    E,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for j in range(0, TOP_K):
        # Invalid routes leave their slots uninitialized. Keep IDs at full
        # width so a large int64 ID cannot wrap to a valid expert.
        expert = tl.load(ids_ptr + t * TOP_K + j)
        valid = mask & (expert >= 0) & (expert < E)
        acc += tl.load(
            slot_ptr + (t * TOP_K + j) * H + offs,
            mask=valid,
            other=0.0,
        )
    tl.store(out_ptr + t * H + offs, acc, mask=mask)


def _validate_call(x, ids, weights, prepared):
    if not isinstance(prepared, PreparedFP8Experts):
        raise TypeError(
            "prepared must be a PreparedFP8Experts from "
            "prepare_fp8_experts (raw pointers are not accepted)"
        )
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(ids, torch.Tensor) or not isinstance(
        weights, torch.Tensor
    ):
        raise TypeError("ids and weights must be torch.Tensors")
    if x.dim() != 2:
        raise ValueError("x must have shape [T, H]")
    if x.dtype != torch.bfloat16:
        raise TypeError("x must be bfloat16")
    if x.shape[1] != prepared.hidden:
        raise ValueError(
            f"x hidden {x.shape[1]} != prepared hidden {prepared.hidden}"
        )
    T = x.shape[0]
    if ids.dim() != 2 or ids.shape[0] != T:
        raise ValueError("ids must have shape [T, k]")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("ids must be int32 or int64")
    if weights.shape != ids.shape:
        raise ValueError("weights must have the same shape as ids")
    if weights.dtype != torch.float32:
        raise TypeError("weights must be float32")
    if not x.is_cuda:
        raise ValueError("grouped_fp8 requires CUDA tensors")
    dev = x.device
    if ids.device != dev or weights.device != dev:
        raise ValueError("x, ids and weights must be on the same CUDA device")
    if prepared.device != dev or prepared._pointer_table.device != dev:
        raise ValueError(
            "prepared experts must be on the same CUDA device as x"
        )
    if torch.cuda.current_stream(dev) != prepared._stream:
        raise RuntimeError(
            "prepared experts must be used on their preparation stream"
        )


def _run_chunk(
    out_c, x_c, ids_c, weights_c, ptr_table, E, I, H, KH, KI, k, dev
):
    T_c = x_c.shape[0]
    routes = T_c * k
    bm = _block_m(routes, E)
    max_blocks = (routes + bm - 1) // bm + E
    ids64 = ids_c.to(torch.int64).reshape(-1)
    weights_flat = weights_c.reshape(-1)
    keys = torch.where(
        (ids64 >= 0) & (ids64 < E),
        ids64,
        torch.full_like(ids64, E),
    )
    _, order = torch.sort(keys, stable=True)
    counts = torch.zeros(E + 1, dtype=torch.int64, device=dev)
    counts.scatter_add_(0, keys, torch.ones_like(keys))
    padded = ((counts + (bm - 1)) // bm) * bm
    tile_counts = padded // bm
    tile_ends = torch.cumsum(tile_counts, dim=0)
    compact_end = torch.cumsum(counts, dim=0)
    compact_start = compact_end - counts
    blocks = torch.arange(max_blocks, dtype=torch.int64, device=dev)
    expert = torch.searchsorted(tile_ends, blocks, right=True)
    valid_block = (blocks < tile_ends[-1]) & (expert < E)
    e_gather = expert.clamp(0, E)
    tile_start = tile_ends - tile_counts
    local = blocks - tile_start[e_gather]
    row_base = compact_start[e_gather] + local * bm
    nrows = (counts[e_gather] - local * bm).clamp(0, bm)
    tile_expert = torch.where(
        valid_block, expert, torch.full_like(expert, -1)
    ).to(torch.int32)
    tile_row_base = torch.where(
        valid_block, row_base, torch.zeros_like(row_base)
    )
    tile_nrows = torch.where(valid_block, nrows, torch.zeros_like(nrows)).to(
        torch.int32
    )

    xq = torch.empty((T_c, H), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((T_c, KH), dtype=torch.float32, device=dev)
    _quantize_fp8_kernel[(T_c, KH)](
        x_c, xq, xs, H, KH, BLOCK_H=_BLOCK, num_warps=4
    )

    inter_rows = max_blocks * bm
    hq = torch.empty((inter_rows, I), dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty((inter_rows, KI), dtype=torch.float32, device=dev)
    warps = 8 if bm >= 64 else 4
    _grouped_gemm1_kernel[(KI * max_blocks,)](
        ptr_table,
        order,
        tile_expert,
        tile_row_base,
        tile_nrows,
        xq,
        xs,
        hq,
        hs,
        H,
        I,
        KH,
        KI,
        TOP_K=k,
        BLOCK_M=bm,
        BLOCK_N=_BLOCK,
        BLOCK_K=_BLOCK,
        num_warps=warps,
        num_stages=2,
    )

    # The down projection writes every valid slot exactly once.
    slot_out = torch.empty((routes, H), dtype=torch.float32, device=dev)
    _grouped_down_kernel[(KH * max_blocks,)](
        ptr_table,
        order,
        tile_expert,
        tile_row_base,
        tile_nrows,
        hq,
        hs,
        weights_flat,
        slot_out,
        H,
        I,
        KH,
        KI,
        TOP_K=k,
        BLOCK_M=bm,
        BLOCK_N=_BLOCK,
        BLOCK_K=_BLOCK,
        num_warps=warps,
        # Extra staging improves prefill throughput but adds decode latency.
        num_stages=3 if bm >= 32 else 2,
    )

    _slot_reduce_kernel[(T_c, KH)](
        slot_out,
        ids_c,
        out_c,
        H,
        E,
        TOP_K=k,
        BLOCK_H=_BLOCK,
        num_warps=4,
    )


@device_guard
def grouped_fp8(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    prepared: PreparedFP8Experts,
) -> torch.Tensor:
    """Grouped block-128 FP8 SwiGLU routed layer, fp32 output.

    Args:
        x: contiguous ``[T, H]`` bf16 activations (copied if non-contiguous).
        ids: ``[T, k]`` int32 or int64 expert ids; invalid ids (``< 0`` or
            ``>= E``) contribute exactly zero and are filtered before any
            pointer lookup. Duplicate ids are separate routes.
        weights: ``[T, k]`` float32 routing weights.
        prepared: object returned by :func:`prepare_fp8_experts`.

    Returns:
        fp32 ``[T, H]``, ``sum_j weights[t, j] * expert[ids[t, j]](x[t])``
        with the slots reduced stably in original order ``j = 0 .. k - 1``.
    """
    _validate_call(x, ids, weights, prepared)
    if not _device_ok(x.get_device()):
        raise RuntimeError(
            "grouped_fp8 is gated to sm_120 + RTX PRO 6000 Blackwell "
            "(SM120 and RTX_PRO_6000 gates); other devices keep the "
            "per-expert path"
        )
    x = x.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    T, H = x.shape
    k = ids.shape[1]
    dev = x.device
    if T == 0:
        return torch.empty((0, H), dtype=torch.float32, device=dev)
    if k == 0:
        return torch.zeros((T, H), dtype=torch.float32, device=dev)
    E = prepared.num_experts
    I = prepared.intermediate
    KH = H // _BLOCK
    KI = I // _BLOCK
    out = torch.empty((T, H), dtype=torch.float32, device=dev)
    chunk = _chunk_tokens(k, H, I, _SCRATCH_BUDGET_BYTES)
    ptr_table = prepared._pointer_table
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        _run_chunk(
            out[t0:t1],
            x[t0:t1],
            ids[t0:t1],
            weights[t0:t1],
            ptr_table,
            E,
            I,
            H,
            KH,
            KI,
            k,
            dev,
        )
    return out
