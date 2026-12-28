"""CPU registry tests for the opt-in fp8_grouped audit suite."""

import pytest
import torch

from benchmarks.kernel_audit import suites
from benchmarks.kernel_audit.models import MODELS, active_experts
from benchmarks.kernel_audit.suites import _W_BYTES, BF16

GLM = "glm-5.3"
FLASH = "glm-5.3-flash"


def test_registry_and_default_sweeps_unaffected():
    assert suites.SUITES["fp8_grouped"] is suites.fp8_grouped_cases
    for key in (
        "expert",
        "expert_layer",
        "expert_layer_graph",
        "expert_grouped",
    ):
        assert key in suites.SUITES
    for key in (GLM, FLASH):
        impls = {c.impl for c in suites.expert_cases([key])}
        assert "fp8_native" in impls
        assert "fp8_grouped" not in impls


def test_fp8_peak():
    pytest.importorskip("pandas")
    from benchmarks.kernel_audit import analyze

    assert analyze.IMPL_PREC["fp8_grouped"] == "fp8"
    assert analyze.IMPL_PREC["cutlass_fused"] == "bf16"


@pytest.mark.parametrize("key", [GLM, FLASH])
def test_cases_reuse_fp8_native_sizes_and_metadata(key):
    native = {
        (c.phase, c.size): c
        for c in suites.expert_cases([key])
        if c.impl == "fp8_native"
    }
    grouped = suites.fp8_grouped_cases([key])
    assert grouped
    assert {c.model for c in grouped} == {key}
    assert {(c.phase, c.size) for c in grouped} == set(native)
    for c in grouped:
        orig = native[(c.phase, c.size)]
        assert c.suite == "fp8_grouped" and c.impl == "fp8_grouped"
        assert c.cid == orig.cid.replace("|", "|layer|", 1).replace(
            "|fp8_native", "|fp8_grouped"
        )
        assert c.layers == orig.layers
        for k, v in orig.meta.items():
            assert c.meta[k] == v


def test_filters_limit_suite_to_glm_models():
    both = suites.fp8_grouped_cases()
    assert {c.model for c in both} == {GLM, FLASH}
    assert {c.model for c in suites.fp8_grouped_cases([FLASH])} == {FLASH}
    assert suites.fp8_grouped_cases(["qwen3-30b-a3b"]) == []
    assert suites.fp8_grouped_cases(["deepseek-v4-flash"]) == []
    mixed = suites.fp8_grouped_cases([GLM, "minimax-m3"])
    assert [c.cid for c in mixed] == [
        c.cid for c in suites.fp8_grouped_cases([GLM])
    ]


@pytest.mark.parametrize("key", [GLM, FLASH])
@pytest.mark.parametrize("size", ["b16", "1K"])
def test_grouped_work_bytes_and_routing_counts(key, size):
    m = MODELS[key]
    c = next(c for c in suites.fp8_grouped_cases([key]) if c.size == size)
    T, k, H, I = c.meta["tokens"], m.top_k, m.hidden, m.inter
    n = max(1, round(active_experts(m, T)))
    assert c.meta["n_exec"] == n
    assert c.meta["routed_rows"] == T * k
    assert c.meta["streams"] == 1
    assert c.flops == 6 * H * I * T * k
    assert c.bytes_min == (
        3 * H * I * _W_BYTES["fp8_native"] * n + 2 * T * k * H * BF16
    )


def test_routing_is_balanced_normalized_and_weights_are_small_finite():
    ids, wts = suites._fp8_grouped_routing(8, 4, 4, device="cpu")
    assert ids.dtype == torch.int32 and ids.shape == (8, 4)
    assert wts.dtype == torch.float32 and wts.shape == (8, 4)
    counts = torch.bincount(ids.flatten().long(), minlength=4)
    assert counts.tolist() == [8, 8, 8, 8]
    assert torch.allclose(wts.sum(-1), torch.ones(8))

    experts = suites._fp8_grouped_weights(2, 128, 256, device="cpu")
    assert len(experts) == 2
    for gate, gs, up, us, down, ds in experts:
        assert gate.shape == up.shape == (256, 128)
        assert gate.dtype == up.dtype == torch.float8_e4m3fn
        assert down.shape == (128, 256)
        assert down.dtype == torch.float8_e4m3fn
        assert gs.shape == us.shape == (2, 1) and gs.dtype == torch.float32
        assert ds.shape == (1, 2) and ds.dtype == torch.float32
        for w in (gate, up, down):
            assert torch.isfinite(w.float()).all()
            assert w.float().abs().max() < 1.0
        for s in (gs, us, ds):
            assert torch.isfinite(s).all() and (s > 0).all()
    assert experts[0][0].data_ptr() != experts[1][0].data_ptr()
