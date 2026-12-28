# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

import json
import math
from types import SimpleNamespace

import pytest
import torch

from benchmarks.adaptive_precision.bench_model_quality import (
    DEFAULT_DECODE_TOKENS,
    DEFAULT_HELD_OUT_TEXTS,
    ModelWeightSwapper,
    _assert_no_calibration_overlap,
    _format_result_json,
    aggregate_autoregressive_matches,
    aggregate_eval_metrics,
    build_arg_parser,
    collect_bf16_gate_observations,
    compare_greedy_suffix,
    greedy_autoregressive_suffix,
)
from benchmarks.adaptive_precision.bench_router_mass import (
    EvalMetrics,
    compute_eval_metrics,
    next_token_predictions,
)
from moe_infinity.runtime.expert_precision import ExpertFormat


def test_cli_defaults_and_new_quality_flags():
    parser = build_arg_parser()
    args = parser.parse_args(["--checkpoint", "/tmp/local-olmoe"])

    assert DEFAULT_DECODE_TOKENS == 8
    assert len(DEFAULT_HELD_OUT_TEXTS) >= 5
    assert len(set(DEFAULT_HELD_OUT_TEXTS)) == len(DEFAULT_HELD_OUT_TEXTS)
    assert args.checkpoint == "/tmp/local-olmoe"
    assert args.eval_file is None
    assert args.decode_tokens == 8
    assert args.output is None

    custom = parser.parse_args(
        [
            "--checkpoint",
            "/tmp/local-olmoe",
            "--eval-file",
            "/tmp/prompts.txt",
            "--decode-tokens",
            "4",
            "--output",
            "/tmp/result.json",
        ]
    )
    assert custom.eval_file == "/tmp/prompts.txt"
    assert custom.decode_tokens == 4
    assert custom.output == "/tmp/result.json"


def test_token_weighted_aggregation_across_passages():
    passages = [
        EvalMetrics(
            next_token_agreement_vs_bf16=1.0,
            nll=1.0,
            perplexity=math.exp(1.0),
            evaluated_next_tokens=3,
            matched_next_tokens=3,
        ),
        EvalMetrics(
            next_token_agreement_vs_bf16=0.25,
            nll=5.0,
            perplexity=math.exp(5.0),
            evaluated_next_tokens=4,
            matched_next_tokens=1,
        ),
    ]

    aggregated = aggregate_eval_metrics(passages)

    assert aggregated.evaluated_next_tokens == 7
    expected_nll = (3 * 1.0 + 4 * 5.0) / 7
    assert aggregated.nll == pytest.approx(expected_nll)
    assert aggregated.perplexity == pytest.approx(math.exp(expected_nll))
    assert aggregated.next_token_agreement_vs_bf16 == (3 + 1) / 7
    with pytest.raises(ValueError):
        aggregate_eval_metrics([])


def test_aggregated_agreement_sums_integer_counts_before_dividing():
    passages = [
        EvalMetrics(
            next_token_agreement_vs_bf16=15 / 22,
            nll=2.0,
            perplexity=math.exp(2.0),
            evaluated_next_tokens=22,
            matched_next_tokens=15,
        ),
        EvalMetrics(
            next_token_agreement_vs_bf16=0.0,
            nll=2.0,
            perplexity=math.exp(2.0),
            evaluated_next_tokens=16,
            matched_next_tokens=0,
        ),
    ]

    aggregated = aggregate_eval_metrics(passages)

    assert aggregated.evaluated_next_tokens == 38
    assert aggregated.next_token_agreement_vs_bf16 == 15 / 38


def test_aggregation_rejects_impossible_match_counts():
    def _metric(matched: int, evaluated: int) -> EvalMetrics:
        return EvalMetrics(
            next_token_agreement_vs_bf16=0.5,
            nll=1.0,
            perplexity=math.exp(1.0),
            evaluated_next_tokens=evaluated,
            matched_next_tokens=matched,
        )

    for bad in (
        _metric(-1, 4),
        _metric(5, 4),
        _metric(0, 0),
        _metric(1.5, 4),
        _metric(True, 4),
    ):
        with pytest.raises(ValueError):
            aggregate_eval_metrics([bad])


class _ChainedGreedyToyModel:
    """Next token is (last token + 1) modulo vocabulary."""

    def __init__(self, vocab_size: int = 5) -> None:
        self.vocab_size = vocab_size
        self.observed_ids = []

    def __call__(self, *, input_ids, use_cache):
        self.observed_ids.append(input_ids.clone())
        batch, length = input_ids.shape
        logits = torch.full(
            (batch, length, self.vocab_size), -10.0, dtype=torch.float32
        )
        next_tokens = (input_ids[:, -1] + 1) % self.vocab_size
        logits[:, -1, :].scatter_(
            1, next_tokens.unsqueeze(1).to(torch.int64), 5.0
        )
        return SimpleNamespace(logits=logits)


def test_true_autoregressive_suffix_uses_generated_tokens_each_step():
    model = _ChainedGreedyToyModel()
    prompt = torch.tensor([[2]])

    suffix = greedy_autoregressive_suffix(model, prompt, 3)

    assert suffix.tolist() == [[3, 4, 0]]
    assert [int(ids.shape[1]) for ids in model.observed_ids] == [1, 2, 3]
    assert model.observed_ids[1].tolist() == [[2, 3]]
    assert model.observed_ids[2].tolist() == [[2, 3, 4]]

    reference = suffix
    arm = torch.tensor([[3, 0, 0]])
    matches = compare_greedy_suffix(arm, reference)
    assert matches == (True, False, True)
    perfect = compare_greedy_suffix(reference, reference)

    summary = aggregate_autoregressive_matches([matches, perfect], 3)

    assert summary["decode_tokens"] == 3
    assert summary["total_positions"] == 6
    assert summary["matched_positions"] == 5
    assert summary["per_position_match_rate"] == [
        pytest.approx(1.0),
        pytest.approx(0.5),
        pytest.approx(1.0),
    ]
    assert summary["exact_suffix_match_rate"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        greedy_autoregressive_suffix(model, prompt, 0)
    with pytest.raises(ValueError):
        compare_greedy_suffix(torch.zeros(1, 2), torch.zeros(1, 3))


class _FakeExperts:
    def __init__(self) -> None:
        self.gate_up_proj = torch.nn.Parameter(
            torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
        )
        self.down_proj = torch.nn.Parameter(
            torch.arange(8, dtype=torch.bfloat16).reshape(2, 2, 2)
        )


def test_model_swapper_restores_all_layers_after_partial_apply_error():
    layers = [_FakeExperts(), _FakeExperts()]
    originals = [
        (layer.gate_up_proj.detach().clone(), layer.down_proj.detach().clone())
        for layer in layers
    ]
    swapper = ModelWeightSwapper(layers)
    zeros = (
        torch.zeros(1, 3, dtype=torch.bfloat16),
        torch.zeros(1, 3, dtype=torch.bfloat16),
        torch.zeros(2, 2, dtype=torch.bfloat16),
    )
    dequantized = [
        {0: zeros, 1: zeros},
        {0: zeros, 1: zeros},
    ]
    fp8 = ExpertFormat.FP8_E4M3_BLOCK128

    with pytest.raises(ValueError, match="unsupported arm format"):
        swapper.apply(
            [
                {0: fp8, 1: fp8},
                {0: fp8, 1: "not-a-format"},
            ],
            dequantized,
        )

    for layer, (gate_up, down) in zip(layers, originals):
        assert torch.equal(layer.gate_up_proj.detach(), gate_up)
        assert torch.equal(layer.down_proj.detach(), down)


def test_self_agreement_is_exactly_one_and_matches_are_integer_counts():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11, dtype=torch.float32)
    input_ids = torch.randint(0, 11, (2, 6), dtype=torch.long)
    predictions = next_token_predictions(logits)

    metrics = compute_eval_metrics(logits, input_ids, predictions)

    assert metrics.next_token_agreement_vs_bf16 == 1.0
    assert metrics.evaluated_next_tokens == 10
    assert metrics.matched_next_tokens == 10
    assert math.isfinite(metrics.nll)
    assert math.isfinite(metrics.perplexity)

    altered = predictions.clone()
    altered[0, 0] = (altered[0, 0] + 1) % logits.shape[-1]
    partial = compute_eval_metrics(logits, input_ids, altered)
    assert partial.evaluated_next_tokens == 10
    assert partial.matched_next_tokens == 9
    assert partial.next_token_agreement_vs_bf16 == 9 / 10


def test_compute_eval_metrics_rejects_nonfinite_logits():
    torch.manual_seed(1)
    logits = torch.randn(1, 4, 7, dtype=torch.float32)
    input_ids = torch.randint(0, 7, (1, 4), dtype=torch.long)
    predictions = next_token_predictions(logits)

    for bad_value in (float("nan"), float("inf"), float("-inf")):
        bad_logits = logits.clone()
        bad_logits[0, 0, 0] = bad_value
        with pytest.raises(ValueError, match="finite"):
            compute_eval_metrics(bad_logits, input_ids, predictions)


def test_nonfinite_nll_and_result_json_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        aggregate_eval_metrics(
            [
                EvalMetrics(
                    next_token_agreement_vs_bf16=1.0,
                    nll=float("nan"),
                    perplexity=float("nan"),
                    evaluated_next_tokens=2,
                    matched_next_tokens=2,
                )
            ]
        )
    assert json.loads(_format_result_json({"nll": 1.0})) == {"nll": 1.0}
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _format_result_json({"nll": bad_value})


def test_disjoint_calibration_rejects_shared_token_window():
    _assert_no_calibration_overlap([1, 2, 3, 4, 5, 6], [6, 7, 8, 9])
    with pytest.raises(ValueError, match="share a token window"):
        _assert_no_calibration_overlap([1, 2, 3, 4, 5, 6], [3, 4, 5, 6])


def test_gate_hooks_are_removed_when_calibration_forward_fails():
    gate = torch.nn.Linear(2, 2)
    layers = [SimpleNamespace(mlp=SimpleNamespace(gate=gate))]

    class _FailingModel:
        def __call__(self, *, input_ids, use_cache):
            raise RuntimeError("calibration forward failed")

    with pytest.raises(RuntimeError, match="calibration forward failed"):
        collect_bf16_gate_observations(
            _FailingModel(),
            layers,
            torch.zeros(1, 2, dtype=torch.long),
            [2],
        )
    assert gate._forward_hooks == {}
