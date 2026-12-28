# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

import math

import pytest
import torch
import torch.nn.functional as F

from benchmarks.adaptive_precision.bench_router_mass import (
    DEFAULT_LAYER,
    DEFAULT_REPEATS,
    ExpertWeightSwapper,
    build_arg_parser,
    compute_eval_metrics,
    default_budget_bytes,
    next_token_predictions,
    observe_gate_metric,
    select_policy_formats,
)
from moe_infinity.memory.adaptive_precision_policy import ExpertKey
from moe_infinity.runtime.expert_precision import ExpertFormat


def test_cli_defaults_and_required_checkpoint():
    parser = build_arg_parser()
    args = parser.parse_args(["--checkpoint", "/tmp/local-olmoe"])

    assert DEFAULT_LAYER == 7
    assert DEFAULT_REPEATS == 5
    assert args.checkpoint == "/tmp/local-olmoe"
    assert args.layer == 7
    assert args.repeats == 5
    assert args.budget_bytes is None


def test_eval_metrics_agreement_nll_and_perplexity():
    input_ids = torch.tensor([[0, 1, 2, 3]])
    reference_logits = torch.zeros(1, 4, 5)
    for position, target in enumerate((1, 2, 3)):
        reference_logits[0, position, target] = 8.0
    reference_predictions = next_token_predictions(reference_logits)
    assert reference_predictions.tolist() == [[1, 2, 3]]

    same = compute_eval_metrics(
        reference_logits, input_ids, reference_predictions
    )
    expected_nll = F.cross_entropy(
        reference_logits[:, :-1, :].reshape(-1, 5).float(),
        input_ids[:, 1:].reshape(-1),
    ).item()
    assert same.next_token_agreement_vs_bf16 == 1.0
    assert same.evaluated_next_tokens == 3
    assert same.nll == pytest.approx(expected_nll)
    assert same.perplexity == pytest.approx(math.exp(same.nll))

    altered = reference_logits.clone()
    altered[0, 0, 4] = 9.0
    changed = compute_eval_metrics(altered, input_ids, reference_predictions)
    assert changed.next_token_agreement_vs_bf16 == pytest.approx(2 / 3)
    assert changed.evaluated_next_tokens == 3


def test_same_budget_policies_differ_only_by_hotness_metric():
    layer_id = 7
    expert_ids = [0, 1, 2, 3]
    bf16_bytes = {eid: 200 for eid in expert_ids}
    fp8_bytes = {eid: 100 for eid in expert_ids}
    catalog = {
        ExpertKey(layer_id, eid): {
            ExpertFormat.FP8_E4M3_BLOCK128: fp8_bytes[eid],
            ExpertFormat.BF16: bf16_bytes[eid],
        }
        for eid in expert_ids
    }
    counts = {
        ExpertKey(layer_id, 0): 10,
        ExpertKey(layer_id, 1): 10,
        ExpertKey(layer_id, 2): 1,
        ExpertKey(layer_id, 3): 1,
    }
    masses = {
        ExpertKey(layer_id, 0): 0.1,
        ExpertKey(layer_id, 1): 5.0,
        ExpertKey(layer_id, 2): 4.0,
        ExpertKey(layer_id, 3): 3.0,
    }
    budget_bytes = 600

    count_selection = select_policy_formats(
        layer_id,
        catalog,
        counts,
        tokens=10,
        budget_bytes=budget_bytes,
        bf16_bytes=bf16_bytes,
        fp8_bytes=fp8_bytes,
        metric="count",
    )
    mass_selection = select_policy_formats(
        layer_id,
        catalog,
        masses,
        tokens=10,
        budget_bytes=budget_bytes,
        bf16_bytes=bf16_bytes,
        fp8_bytes=fp8_bytes,
        metric="router_mass",
    )

    assert count_selection.budget_bytes == mass_selection.budget_bytes == 600
    assert count_selection.bf16_expert_ids == (0, 1)
    assert mass_selection.bf16_expert_ids == (1, 2)
    assert count_selection.modeled_payload_bytes == 600
    assert mass_selection.modeled_payload_bytes == 600
    assert count_selection.accounted_bytes == 600
    assert mass_selection.accounted_bytes == 600
    assert count_selection.metric == "count"
    assert mass_selection.metric == "router_mass"


def test_default_budget_adds_half_of_upgrade_delta():
    bf16_bytes = {0: 200, 1: 200}
    fp8_bytes = {0: 100, 1: 100}

    assert default_budget_bytes(bf16_bytes, fp8_bytes) == 300

    with pytest.raises(ValueError):
        default_budget_bytes({0: 200}, {0: 100, 1: 100})


def test_gate_observations_use_production_count_and_mass_observer():
    logits = torch.zeros(2, 3)
    scores = torch.tensor([[0.6, 0.4], [0.25, 0.75]])
    indices = torch.tensor([[0, 1], [1, 2]])
    gate_output = (logits, scores, indices)

    counts, count_tokens = observe_gate_metric(7, gate_output, 3, "count")
    masses, mass_tokens = observe_gate_metric(7, gate_output, 3, "router_mass")

    assert count_tokens == mass_tokens == 2
    assert counts == {
        ExpertKey(7, 0): 1,
        ExpertKey(7, 1): 2,
        ExpertKey(7, 2): 1,
    }
    assert masses[ExpertKey(7, 0)] == pytest.approx(0.6)
    assert masses[ExpertKey(7, 1)] == pytest.approx(0.65)
    assert masses[ExpertKey(7, 2)] == pytest.approx(0.75)


def test_weight_swapper_restores_original_weights_on_failure():
    class _Experts:
        def __init__(self):
            self.gate_up_proj = torch.nn.Parameter(
                torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
            )
            self.down_proj = torch.nn.Parameter(
                torch.arange(8, dtype=torch.bfloat16).reshape(2, 2, 2)
            )

    experts = _Experts()
    original_gate_up = experts.gate_up_proj.detach().clone()
    original_down = experts.down_proj.detach().clone()
    swapper = ExpertWeightSwapper(experts)
    dequantized = {
        0: (
            torch.zeros(1, 3, dtype=torch.bfloat16),
            torch.zeros(1, 3, dtype=torch.bfloat16),
            torch.zeros(2, 1, dtype=torch.bfloat16),
        ),
        1: (
            torch.zeros(1, 3, dtype=torch.bfloat16),
            torch.zeros(1, 3, dtype=torch.bfloat16),
            torch.zeros(2, 1, dtype=torch.bfloat16),
        ),
    }

    with pytest.raises(RuntimeError, match="simulated failure"):
        try:
            swapper.apply(
                {
                    0: ExpertFormat.FP8_E4M3_BLOCK128,
                    1: ExpertFormat.BF16,
                },
                dequantized,
            )
            assert not torch.equal(experts.gate_up_proj, original_gate_up)
            assert not torch.equal(experts.down_proj, original_down)
            raise RuntimeError("simulated failure after weight swap")
        finally:
            swapper.restore()

    assert torch.equal(experts.gate_up_proj.detach(), original_gate_up)
    assert torch.equal(experts.down_proj.detach(), original_down)
