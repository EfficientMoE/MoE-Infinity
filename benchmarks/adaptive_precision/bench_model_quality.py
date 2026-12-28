# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

"""Offline full-model OLMoE checkpoint quality diagnostic for issue #234.

Diagnostic only. This is separate from the single-layer bench_router_mass
benchmark: it loads one local BF16 OLMoE checkpoint, calibrates every MoE layer
through the production gate observers with hooks removed in a finally block,
and evaluates four arms applied simultaneously to every layer: BF16, static
FP8, count policy, and router-mass policy. Both policies receive the same
per-layer modeled byte budget. FP8 variants are dequantized to BF16 before
evaluation. Reported metrics are diagnostic only and make no release,
serving, or production policy claims.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from benchmarks.adaptive_precision.bench_router_mass import (
    CALIBRATION_OVERLAP_WINDOW,
    CALIBRATION_TEXT,
    DEFAULT_PROMOTION_THRESHOLD,
    EvalMetrics,
    ExpertWeightSwapper,
    _assert_disjoint_token_windows,
    _text_sha256,
    build_expert_variant_data,
    collect_gate_observations,
    compute_eval_metrics,
    default_budget_bytes,
    effective_policy_thresholds,
    next_token_predictions,
    select_policy_formats,
    validate_promotion_threshold,
)
from moe_infinity.memory.adaptive_precision_policy import ExpertKey
from moe_infinity.runtime.expert_precision import ExpertFormat

DEFAULT_DECODE_TOKENS = 8
AUTOREGRESSIVE_PROMPT_TOKENS = 16
_FP8_FORMAT = ExpertFormat.FP8_E4M3_BLOCK128
_ARM_ORDER = (
    "bf16",
    "static_fp8",
    "policy_count",
    "policy_router_mass",
)

# Original, diverse held-out passages. Their raw text is never written to JSON.
DEFAULT_HELD_OUT_TEXTS = (
    (
        "The survey team packed the truck before dawn and drove out to "
        "the dry lake bed. By noon the wind had erased their tracks, but "
        "the orange flags still marked a straight line across the salt."
    ),
    (
        "The baker mixed rye flour with warm water and a spoonful of starter, "
        "then folded chopped walnuts and orange peel into the dough. After an "
        "overnight rise, she scored the crust with a sharp blade and baked it "
        "on a heated stone until the kitchen smelled faintly of caramel."
    ),
    (
        "When the archive received a wooden box of nineteenth-century "
        "letters, the conservator first photographed each brittle sheet. "
        "She then removed iron staples, repaired tears with wheat starch "
        "paste, and stored the documents in acid-free folders beside the "
        "harbor ledgers."
    ),
    (
        "A small spacecraft orbiting Jupiter measured periodic changes in "
        "radio signals as the moon crossed the planet's magnetic field. "
        "Engineers compared those shifts with magnetometer readings and "
        "found that the field wobbled subtly whenever the moon passed "
        "through the plasma torus."
    ),
    (
        "In graph theory, a spanning tree connects every vertex without "
        "forming a cycle. Kruskal's algorithm sorts the edges by weight and "
        "adds each edge whose endpoints lie in different components, using a "
        "disjoint-set structure to test whether a merge is safe."
    ),
    (
        "At dusk the tram climbed slowly past olive terraces and shuttered "
        "houses. Passengers stepped off near a square where a fountain "
        "murmured beneath plane trees, and a violinist tuned her instrument "
        "while children chased pigeons around the statue of a local poet."
    ),
)


@dataclass(frozen=True)
class AggregatedMetrics:
    next_token_agreement_vs_bf16: float
    nll: float
    perplexity: float
    evaluated_next_tokens: int


class ModelWeightSwapper:
    """Apply per-layer expert formats across the model and restore all layers."""

    def __init__(self, layer_experts: Sequence[object]) -> None:
        if not layer_experts:
            raise ValueError("at least one layer is required")
        self.swappers: List[ExpertWeightSwapper] = []
        try:
            for experts in layer_experts:
                self.swappers.append(ExpertWeightSwapper(experts))
        except BaseException:
            self.restore()
            raise

    def apply(
        self,
        formats_by_layer: Sequence[Mapping[int, ExpertFormat]],
        dequantized_by_layer: Sequence[Mapping[int, Tuple[torch.Tensor, ...]]],
    ) -> None:
        if len(formats_by_layer) != len(self.swappers):
            raise ValueError("formats must cover every layer")
        if len(dequantized_by_layer) != len(self.swappers):
            raise ValueError("dequantized weights must cover every layer")
        try:
            for layer_id, swapper in enumerate(self.swappers):
                swapper.apply(
                    formats_by_layer[layer_id],
                    dequantized_by_layer[layer_id],
                )
        except BaseException:
            self.restore()
            raise

    def restore(self) -> None:
        for swapper in self.swappers:
            swapper.restore()


def _validated_token_counts(metric: EvalMetrics) -> Tuple[int, int]:
    evaluated = metric.evaluated_next_tokens
    matched = metric.matched_next_tokens
    if isinstance(evaluated, bool) or not isinstance(evaluated, int):
        raise ValueError("evaluated token count must be an integer")
    if isinstance(matched, bool) or not isinstance(matched, int):
        raise ValueError("matched token count must be an integer")
    if evaluated <= 0:
        raise ValueError("passages must evaluate at least one token")
    if matched < 0 or matched > evaluated:
        raise ValueError("matched token count must lie within evaluated tokens")
    return matched, evaluated


def aggregate_eval_metrics(
    passages: Sequence[EvalMetrics],
) -> AggregatedMetrics:
    if not passages:
        raise ValueError("no passage metrics to aggregate")
    counts = [_validated_token_counts(metric) for metric in passages]
    total_tokens = sum(evaluated for _, evaluated in counts)
    if total_tokens <= 0:
        raise ValueError("passages must evaluate at least one token")
    total_matched = sum(matched for matched, _ in counts)
    for metric in passages:
        if not math.isfinite(float(metric.nll)):
            raise ValueError("passage NLL must be finite")
        if not math.isfinite(float(metric.next_token_agreement_vs_bf16)):
            raise ValueError("passage agreement must be finite")
    weighted_nll = (
        sum(
            float(metric.nll) * evaluated
            for metric, (_, evaluated) in zip(passages, counts)
        )
        / total_tokens
    )
    # Sum integer match counts before dividing once so aggregated agreement
    # carries no per-passage rounding error.
    weighted_agreement = total_matched / total_tokens
    if not math.isfinite(weighted_nll):
        raise ValueError("aggregated NLL must be finite")
    if not math.isfinite(weighted_agreement):
        raise ValueError("aggregated agreement must be finite")
    try:
        perplexity = float(math.exp(weighted_nll))
    except OverflowError as exc:
        raise ValueError("aggregated perplexity overflow") from exc
    if not math.isfinite(perplexity):
        raise ValueError("aggregated perplexity must be finite")
    return AggregatedMetrics(
        next_token_agreement_vs_bf16=weighted_agreement,
        nll=weighted_nll,
        perplexity=perplexity,
        evaluated_next_tokens=int(total_tokens),
    )


def greedy_autoregressive_suffix(
    model,
    prompt_ids: torch.Tensor,
    decode_tokens: int,
) -> torch.Tensor:
    """Run a true forward-argmax loop for a fixed generated suffix length."""
    if int(decode_tokens) < 1:
        raise ValueError("decode_tokens must be >= 1")
    if not torch.is_tensor(prompt_ids) or prompt_ids.dim() != 2:
        raise ValueError("prompt_ids must be a 2D tensor")
    if prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1:
        raise ValueError("prompt_ids must hold one non-empty sequence")
    ids = prompt_ids
    generated: List[torch.Tensor] = []
    with torch.inference_mode():
        for _ in range(int(decode_tokens)):
            outputs = model(input_ids=ids, use_cache=False)
            logits = outputs.logits
            if (
                not torch.is_tensor(logits)
                or logits.dim() != 3
                or logits.shape[:2] != ids.shape
            ):
                raise ValueError("model logits disagree with prompt shape")
            if not torch.isfinite(logits[:, -1, :]).all():
                raise ValueError("Nonfinite logits during greedy generation")
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_id)
            ids = torch.cat((ids, next_id), dim=-1)
    return torch.cat(generated, dim=-1)


def compare_greedy_suffix(
    arm_suffix: torch.Tensor, bf16_suffix: torch.Tensor
) -> Tuple[bool, ...]:
    if arm_suffix.dim() != 2 or bf16_suffix.dim() != 2:
        raise ValueError("suffixes must be two-dimensional")
    if arm_suffix.shape[0] != 1 or bf16_suffix.shape[0] != 1:
        raise ValueError("suffixes must contain one sequence")
    if arm_suffix.shape != bf16_suffix.shape:
        raise ValueError("suffixes must have the same length")
    matches = arm_suffix == bf16_suffix.to(device=arm_suffix.device)
    return tuple(bool(value) for value in matches[0].tolist())


def aggregate_autoregressive_matches(
    matches_by_passage: Sequence[Sequence[bool]], decode_tokens: int
) -> Dict[str, object]:
    if int(decode_tokens) < 1:
        raise ValueError("decode_tokens must be >= 1")
    if not matches_by_passage:
        raise ValueError("no autoregressive matches to aggregate")
    passage_count = len(matches_by_passage)
    for matches in matches_by_passage:
        if len(matches) != int(decode_tokens):
            raise ValueError(
                "match sequence length disagrees with decode_tokens"
            )
    position_matches = [
        sum(1 for matches in matches_by_passage if bool(matches[pos]))
        for pos in range(int(decode_tokens))
    ]
    matched = sum(position_matches)
    return {
        "decode_tokens": int(decode_tokens),
        "prompt_prefix_tokens": AUTOREGRESSIVE_PROMPT_TOKENS,
        "total_positions": passage_count * int(decode_tokens),
        "matched_positions": int(matched),
        "per_position_match_rate": [
            count / passage_count for count in position_matches
        ],
        "exact_suffix_match_rate": (
            sum(
                1
                for matches in matches_by_passage
                if all(bool(value) for value in matches)
            )
            / passage_count
        ),
    }


def _assert_no_calibration_overlap(
    calibration_ids: Sequence[int], eval_ids: Sequence[int]
) -> None:
    _assert_disjoint_token_windows(calibration_ids, eval_ids)
    if len(eval_ids) < CALIBRATION_OVERLAP_WINDOW:
        window = min(
            CALIBRATION_OVERLAP_WINDOW,
            len(calibration_ids),
            len(eval_ids),
        )
        if window >= 2:
            _assert_disjoint_token_windows(
                calibration_ids, eval_ids, window=window
            )


def collect_bf16_gate_observations(
    model,
    layers: Sequence[object],
    input_ids: torch.Tensor,
    expert_counts: Sequence[int],
) -> Tuple[
    Dict[int, Dict[ExpertKey, int]], Dict[int, Dict[ExpertKey, float]], int
]:
    """Capture gate outputs on all layers in BF16 and observe routing."""
    if len(layers) != len(expert_counts):
        raise ValueError("layers and expert counts disagree")
    captured: Dict[int, List[Tuple[torch.Tensor, ...]]] = {
        layer_id: [] for layer_id in range(len(layers))
    }
    handles = []
    try:
        for layer_id, layer in enumerate(layers):
            gate = layer.mlp.gate

            def _capture(_module, _inputs, output, layer_id=layer_id) -> None:
                captured[layer_id].append(output)

            handles.append(gate.register_forward_hook(_capture))
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    counts_by_layer: Dict[int, Dict[ExpertKey, int]] = {}
    masses_by_layer: Dict[int, Dict[ExpertKey, float]] = {}
    calibration_tokens: Optional[int] = None
    for layer_id in range(len(layers)):
        counts, masses, tokens = collect_gate_observations(
            layer_id, captured[layer_id], int(expert_counts[layer_id])
        )
        if calibration_tokens is None:
            calibration_tokens = int(tokens)
        elif int(tokens) != calibration_tokens:
            raise RuntimeError("layers disagree on calibration token count")
        counts_by_layer[layer_id] = counts
        masses_by_layer[layer_id] = masses
    if calibration_tokens is None:
        raise RuntimeError("calibration observed no layers")
    return counts_by_layer, masses_by_layer, calibration_tokens


def _load_eval_texts(
    eval_file: Optional[str],
) -> Tuple[List[str], Optional[str]]:
    if eval_file is None:
        return list(DEFAULT_HELD_OUT_TEXTS), None
    path = Path(eval_file).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"eval file not found: {path}")
    texts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not texts:
        raise ValueError("--eval-file must contain at least one text line")
    return texts, str(path.resolve())


def _tokenize_one(tokenizer, text: str, label: str) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt").input_ids
    if ids.dim() != 2 or ids.shape[0] != 1:
        raise ValueError(f"{label} must tokenize to one sequence")
    if ids.shape[1] < 2:
        raise ValueError(f"{label} must tokenize to at least two tokens")
    return ids


def run_model_quality(args: argparse.Namespace) -> Dict[str, object]:
    promotion = getattr(
        args, "promotion_threshold", DEFAULT_PROMOTION_THRESHOLD
    )
    if promotion is None:
        promotion = DEFAULT_PROMOTION_THRESHOLD
    promotion_threshold, demotion_threshold = effective_policy_thresholds(
        promotion
    )
    decode_tokens = int(args.decode_tokens)
    if decode_tokens < 1:
        raise ValueError("--decode-tokens must be >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this full-model diagnostic")
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"local checkpoint path not found: {checkpoint}"
        )
    checkpoint = checkpoint.resolve()
    eval_texts, eval_file_path = _load_eval_texts(args.eval_file)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    calibration_ids = _tokenize_one(
        tokenizer, CALIBRATION_TEXT, "calibration text"
    )
    eval_ids = [
        _tokenize_one(tokenizer, text, f"eval passage {index}")
        for index, text in enumerate(eval_texts)
    ]
    calibration_list = calibration_ids[0].tolist()
    for ids in eval_ids:
        if ids.size(1) < AUTOREGRESSIVE_PROMPT_TOKENS:
            raise ValueError(
                f"Each passage needs at least {AUTOREGRESSIVE_PROMPT_TOKENS} "
                "tokens for the greedy prompt."
            )
        _assert_no_calibration_overlap(calibration_list, ids[0].tolist())

    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()
    layers = model.model.layers
    num_layers = len(layers)
    if num_layers < 1:
        raise ValueError("checkpoint has no decoder layers")
    expert_counts = []
    layer_experts = []
    for layer in layers:
        gate = layer.mlp.gate
        layer_experts.append(layer.mlp.experts)
        expert_counts.append(int(gate.num_experts))
    num_experts = expert_counts[0]
    if any(count != num_experts for count in expert_counts):
        raise ValueError("all layers must share the same expert count")

    device = torch.device("cuda:0")
    calibration_ids = calibration_ids.to(device)
    eval_ids = [ids.to(device) for ids in eval_ids]

    counts_by_layer, masses_by_layer, calibration_tokens = (
        collect_bf16_gate_observations(
            model, layers, calibration_ids, expert_counts
        )
    )

    swapper = ModelWeightSwapper(layer_experts)
    try:
        variant_data = []
        for layer_id, layer_swapper in enumerate(swapper.swappers):
            variant_data.append(
                build_expert_variant_data(
                    layer_swapper.backup_gate_up,
                    layer_swapper.backup_down,
                )
            )
        dequantized_by_layer = [data.dequantized for data in variant_data]
        layer_reports: List[Dict[str, object]] = []
        count_formats_by_layer: List[Mapping[int, ExpertFormat]] = []
        mass_formats_by_layer: List[Mapping[int, ExpertFormat]] = []
        for layer_id, data in enumerate(variant_data):
            expert_ids = list(range(expert_counts[layer_id]))
            budget_bytes = default_budget_bytes(
                data.bf16_bytes, data.fp8_payload_bytes
            )
            catalog = {
                ExpertKey(layer_id, eid): {
                    _FP8_FORMAT: int(data.fp8_payload_bytes[eid]),
                    ExpertFormat.BF16: int(data.bf16_bytes[eid]),
                }
                for eid in expert_ids
            }
            count_selection = select_policy_formats(
                layer_id,
                catalog,
                counts_by_layer[layer_id],
                calibration_tokens,
                budget_bytes,
                bf16_bytes=data.bf16_bytes,
                fp8_bytes=data.fp8_payload_bytes,
                metric="count",
                promotion_threshold=promotion_threshold,
            )
            mass_selection = select_policy_formats(
                layer_id,
                catalog,
                masses_by_layer[layer_id],
                calibration_tokens,
                budget_bytes,
                bf16_bytes=data.bf16_bytes,
                fp8_bytes=data.fp8_payload_bytes,
                metric="router_mass",
                promotion_threshold=promotion_threshold,
            )
            if count_selection.budget_bytes != mass_selection.budget_bytes:
                raise RuntimeError("policies disagree on per-layer budget")
            count_formats_by_layer.append(count_selection.formats)
            mass_formats_by_layer.append(mass_selection.formats)
            layer_reports.append(
                {
                    "layer": layer_id,
                    "num_experts": expert_counts[layer_id],
                    "budget_bytes": int(budget_bytes),
                    "bf16_modeled_bytes": int(sum(data.bf16_bytes.values())),
                    "static_fp8_modeled_bytes": int(
                        sum(data.fp8_payload_bytes.values())
                    ),
                    "policy_count": {
                        "metric": "count",
                        "bf16_expert_ids": list(
                            count_selection.bf16_expert_ids
                        ),
                        "modeled_payload_bytes": int(
                            count_selection.modeled_payload_bytes
                        ),
                    },
                    "policy_router_mass": {
                        "metric": "router_mass",
                        "bf16_expert_ids": list(mass_selection.bf16_expert_ids),
                        "modeled_payload_bytes": int(
                            mass_selection.modeled_payload_bytes
                        ),
                    },
                }
            )

        arm_formats: Dict[str, List[Mapping[int, ExpertFormat]]] = {
            "bf16": [
                {
                    eid: ExpertFormat.BF16
                    for eid in range(expert_counts[layer_id])
                }
                for layer_id in range(num_layers)
            ],
            "static_fp8": [
                {eid: _FP8_FORMAT for eid in range(expert_counts[layer_id])}
                for layer_id in range(num_layers)
            ],
            "policy_count": count_formats_by_layer,
            "policy_router_mass": mass_formats_by_layer,
        }

        arm_results: Dict[str, Dict[str, object]] = {}
        bf16_predictions: List[torch.Tensor] = []
        bf16_suffixes: List[torch.Tensor] = []
        for arm_name in _ARM_ORDER:
            swapper.apply(arm_formats[arm_name], dequantized_by_layer)
            passage_metrics: List[EvalMetrics] = []
            suffix_matches: List[Tuple[bool, ...]] = []
            for index, ids in enumerate(eval_ids):
                with torch.inference_mode():
                    outputs = model(input_ids=ids, use_cache=False)
                logits = outputs.logits
                if arm_name == "bf16":
                    reference = next_token_predictions(logits)
                    bf16_predictions.append(reference)
                else:
                    reference = bf16_predictions[index]
                passage_metrics.append(
                    compute_eval_metrics(logits, ids, reference)
                )
                prompt_ids = ids[:, :AUTOREGRESSIVE_PROMPT_TOKENS]
                suffix = greedy_autoregressive_suffix(
                    model, prompt_ids, decode_tokens
                )
                if arm_name == "bf16":
                    bf16_suffixes.append(suffix)
                    bf16_suffix = suffix
                else:
                    bf16_suffix = bf16_suffixes[index]
                suffix_matches.append(
                    compare_greedy_suffix(suffix, bf16_suffix)
                )
            aggregated = aggregate_eval_metrics(passage_metrics)
            arm_results[arm_name] = {
                "total_predictions": aggregated.evaluated_next_tokens,
                "token_weighted_nll": aggregated.nll,
                "token_weighted_perplexity": aggregated.perplexity,
                "teacher_forced_next_token_agreement_vs_bf16": (
                    aggregated.next_token_agreement_vs_bf16
                ),
                "autoregressive_greedy_suffix": (
                    aggregate_autoregressive_matches(
                        suffix_matches, decode_tokens
                    )
                ),
            }
    finally:
        swapper.restore()

    return {
        "diagnostic_only": True,
        "issue": 234,
        "release_changes": False,
        "claim_scope": (
            "Diagnostic only; offline full-model checkpoint quality check "
            "with no serving performance or release claims."
        ),
        "checkpoint": str(checkpoint),
        "eval_file": eval_file_path,
        "eval_source": "default" if eval_file_path is None else "file",
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "torch_version": torch.__version__,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "decode_tokens": decode_tokens,
        "promotion_threshold": promotion_threshold,
        "demotion_threshold": demotion_threshold,
        "autoregressive_prompt_prefix_tokens": AUTOREGRESSIVE_PROMPT_TOKENS,
        "calibration": {
            "text_sha256": _text_sha256(CALIBRATION_TEXT),
            "tokens": int(calibration_tokens),
            "layers_observed": num_layers,
            "observer": ("DistributedExpertExecutor._observe_precision_policy"),
        },
        "passages": [
            {
                "index": index,
                "text_sha256": _text_sha256(text),
                "tokens": int(ids.shape[1]),
                "next_tokens_evaluated": int(ids.shape[1] - 1),
            }
            for index, (text, ids) in enumerate(zip(eval_texts, eval_ids))
        ],
        "layers": layer_reports,
        "arms": arm_results,
    }


def _promotion_threshold_argument(value: str) -> float:
    try:
        return validate_promotion_threshold(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #234 diagnostic: offline full-model OLMoE checkpoint "
            "quality for BF16, static FP8, count policy, and router-mass "
            "policy under a shared per-layer budget."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help=(
            "Local OLMoE checkpoint directory; loaded with "
            "local_files_only=True."
        ),
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default=None,
        help=(
            "UTF-8 file with one passage of at least 16 tokens per line. Defaults to "
            "several diverse original passages. Raw text is never emitted."
        ),
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=DEFAULT_DECODE_TOKENS,
        help=(
            "Fixed-length greedy autoregressive suffix tokens per passage "
            f"(default: {DEFAULT_DECODE_TOKENS})."
        ),
    )
    parser.add_argument(
        "--promotion-threshold",
        type=_promotion_threshold_argument,
        default=DEFAULT_PROMOTION_THRESHOLD,
        help=(
            "Promotion hotness threshold in [0, 1] shared by the count and "
            "router-mass policies; effective demotion is "
            "min(0.3, promotion). Zero makes every expert eligible, so "
            "remaining budget slots fill even with zero routing signal "
            f"(default: {DEFAULT_PROMOTION_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON output path; stdout when omitted.",
    )
    return parser


def _format_result_json(result: Mapping[str, object]) -> str:
    """Serialize the diagnostic result, refusing NaN and Infinity values."""
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_model_quality(args)
    text = _format_result_json(result)
    if args.output is not None:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
