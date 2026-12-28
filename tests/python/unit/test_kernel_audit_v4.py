"""CPU regression tests for the native FP4 V4 audit cases."""

import sys
from unittest.mock import MagicMock

import pytest

from benchmarks.kernel_audit import suites
from benchmarks.kernel_audit.models import MODELS
from benchmarks.kernel_audit.suites import (
    _W_BYTES,
    BF16,
    expert_cases,
    expert_layer_cases,
)

V4 = "deepseek-v4-flash"
V41 = "deepseek-v4.1-flash"


@pytest.fixture
def fp4_binding(monkeypatch):
    package = MagicMock()
    binding = package._v4_fp4
    monkeypatch.setitem(sys.modules, "moe_infinity", package)
    monkeypatch.setitem(sys.modules, "moe_infinity._v4_fp4", binding)
    monkeypatch.setattr(suites, "torch", MagicMock())
    monkeypatch.setattr(suites, "_rand", MagicMock())
    return binding


@pytest.mark.parametrize("key,act_block", [(V4, 128), (V41, 32)])
def test_native_cases_use_model_act_block(key, act_block, fp4_binding):
    assert MODELS[key].act_block == act_block
    by_impl = {c.impl: c for c in expert_cases([key]) if c.size == "b16"}
    native = by_impl["v4_fp4_native"]
    m, M = MODELS[key], native.meta["M"]
    assert native.meta["act_block"] == act_block
    native.build()()
    expert = fp4_binding.v4_expert_forward_fp4_sm120_pro6000
    assert expert.call_args.args[-1] == act_block
    # single-expert math and other impl metadata are unchanged
    assert native.flops == 2.0 * M * 3 * m.hidden * m.inter
    assert "act_block" not in by_impl["v4_fp4_prod"].meta

    c = next(
        c
        for c in expert_layer_cases([key])
        if c.impl == "v4_fp4_native" and c.size == "b16"
    )
    T, k, H, I = c.meta["tokens"], m.top_k, m.hidden, m.inter
    n_exec = c.meta["n_exec"]
    assert n_exec == max(1, round(m.experts * (1 - (1 - k / m.experts) ** T)))
    assert c.meta["routed_rows"] == T * k == 96  # exact, not M * n_exec
    assert c.meta["act_block"] == act_block
    c.build()()
    grouped = fp4_binding.v4_moe_forward_sm120_pro6000
    assert grouped.call_args.args[-1] == act_block
    assert c.flops == 6 * H * I * T * k
    assert c.bytes_min == (
        3 * H * I * _W_BYTES["v4_fp4_native"] * n_exec + 2 * T * k * H * BF16
    )


def test_v41_b16_grouped_rows_not_rounded_meta():
    c = next(
        c
        for c in expert_layer_cases([V41])
        if c.impl == "v4_fp4_native" and c.size == "b16"
    )
    assert c.meta["n_exec"] == 86
    assert c.meta["M"] * c.meta["n_exec"] != c.meta["routed_rows"] == 96


def test_other_layer_impls_unchanged():
    cases = {c.impl: c for c in expert_layer_cases([V41]) if c.size == "b16"}
    for impl in ("v4_fp4_prod", "cutlass_fused"):
        c = cases[impl]
        assert c.meta["streams"] == (1 if impl == "v4_fp4_prod" else 4)
        assert "act_block" not in c.meta and "routed_rows" not in c.meta
    prod = cases["v4_fp4_prod"]
    m, n_exec = MODELS[V41], prod.meta["n_exec"]
    assert prod.flops == 2.0 * prod.meta["M"] * 3 * m.hidden * m.inter * n_exec
