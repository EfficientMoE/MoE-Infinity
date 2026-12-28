# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

"""Standalone diagnostic comparing count vs router-mass precision policies.

Issue #234 diagnostic only. It loads a local OLMoE BF16 checkpoint, collects
calibration routing observations through the production gate observers, and
measures held-out next-token behavior for four arms on one configurable layer:
BF16, static FP8, count-policy, and router-mass-policy. Both policies receive
the same HBM byte budget and select per-expert BF16/FP8 representations using
the production AdaptivePrecisionPolicy. FP8 experts are built with
build_fp8_expert_variant and evaluated through dequantized_weights in BF16.
No serving performance or production-policy claims are made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from moe_infinity.distributed.expert_executor import DistributedExpertExecutor
from moe_infinity.memory.adaptive_precision_policy import (
    AdaptivePrecisionPolicy,
    ExpertKey,
)
from moe_infinity.runtime.expert_precision import (
    ExpertFormat,
    ResidentGeneration,
)
from moe_infinity.runtime.expert_quality import (
    build_fp8_expert_variant,
    validate_fp8_expert_variant,
)

DEFAULT_LAYER = 7
DEFAULT_REPEATS = 5
CALIBRATION_OVERLAP_WINDOW = 8
DISJOINT_TEXT_ERROR = "calibration and held-out text share a token window"

CALIBRATION_TEXT = (
    "In a sparse mixture of experts language model, each token is routed to "
    "a small subset of experts chosen by a learned gating network. The router "
    "computes logits for every expert, selects the top few, normalizes their "
    "weights, and combines the expert outputs. Calibration observations should "
    "reflect the routing distribution of the workload."
)
HELD_OUT_TEXT = (
    "The harbor was quiet before sunrise, with fishing boats swaying gently "
    "against the wooden pier. A baker opened the shutters of a small shop and "
    "placed fresh loaves on the counter while gulls circled above the water. "
    "Nobody hurried through the narrow streets, and the morning felt unusually "
    "calm."
)

_POLICY_DECAY = 1.0
_POLICY_PROMOTION_THRESHOLD = 0.7
_POLICY_DEMOTION_THRESHOLD = 0.3
_POLICY_PROMOTE_COOLDOWN = 0
_POLICY_DEMOTE_COOLDOWN = 0
DEFAULT_PROMOTION_THRESHOLD = _POLICY_PROMOTION_THRESHOLD
DEFAULT_DEMOTION_THRESHOLD = _POLICY_DEMOTION_THRESHOLD
_FP8_FORMAT = ExpertFormat.FP8_E4M3_BLOCK128


@dataclass(frozen=True)
class EvalMetrics:
    next_token_agreement_vs_bf16: float
    nll: float
    perplexity: float
    evaluated_next_tokens: int
    matched_next_tokens: int


@dataclass(frozen=True)
class PolicySelection:
    metric: str
    formats: Mapping[int, ExpertFormat]
    bf16_expert_ids: Tuple[int, ...]
    modeled_payload_bytes: int
    accounted_bytes: int
    budget_bytes: int
    promotion_threshold: float = DEFAULT_PROMOTION_THRESHOLD
    demotion_threshold: float = DEFAULT_DEMOTION_THRESHOLD


@dataclass(frozen=True)
class ForwardTiming:
    median_ms: float
    samples_ms: Tuple[float, ...]
    logits: torch.Tensor


@dataclass(frozen=True)
class ExpertVariantData:
    dequantized: Mapping[int, Tuple[torch.Tensor, ...]]
    bf16_bytes: Mapping[int, int]
    fp8_payload_bytes: Mapping[int, int]


class _GateObservationSink:
    epoch_due = False

    def __init__(self) -> None:
        self.observations: Optional[Dict[ExpertKey, object]] = None
        self.tokens: Optional[int] = None

    def observe(self, observations, tokens) -> None:
        self.observations = observations
        self.tokens = int(tokens)


def build_gate_mask_weights(
    gate_output: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(gate_output, (tuple, list)) or len(gate_output) < 3:
        raise ValueError("gate output must be (logits, scores, indices)")
    logits, scores, indices = gate_output[0], gate_output[1], gate_output[2]
    if not torch.is_tensor(logits) or not torch.is_tensor(scores):
        raise ValueError("gate output tensors required")
    if not torch.is_tensor(indices):
        raise ValueError("gate indices tensor required")
    if logits.dim() != 2 or scores.dim() != 2 or indices.dim() != 2:
        raise ValueError("gate output must be two-dimensional")
    if scores.shape != indices.shape or logits.shape[0] != scores.shape[0]:
        raise ValueError("gate output shapes are inconsistent")
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    weights = torch.zeros_like(logits, dtype=scores.dtype)
    weights.scatter_(1, indices, scores)
    return mask, weights


def observe_gate_metric(
    layer_id: int,
    gate_output: Tuple[torch.Tensor, ...],
    num_experts: int,
    metric: str,
) -> Tuple[Dict[ExpertKey, object], int]:
    """Run one gate observation through the production observer path."""
    mask, weights = build_gate_mask_weights(gate_output)
    sink = _GateObservationSink()
    host = object.__new__(DistributedExpertExecutor)
    host.archer_config = SimpleNamespace(adaptive_hotness_metric=metric)
    host.precision_policy = sink
    DistributedExpertExecutor._observe_precision_policy(
        host, layer_id, mask, weights, num_experts
    )
    if sink.observations is None or sink.tokens is None:
        raise RuntimeError(f"production observer skipped {metric} observation")
    return sink.observations, sink.tokens


def collect_gate_observations(
    layer_id: int,
    gate_outputs: Sequence[Tuple[torch.Tensor, ...]],
    num_experts: int,
) -> Tuple[Dict[ExpertKey, int], Dict[ExpertKey, float], int]:
    if not gate_outputs:
        raise ValueError("no gate outputs captured")
    counts: Dict[ExpertKey, int] = {}
    masses: Dict[ExpertKey, float] = {}
    total_tokens = 0
    for output in gate_outputs:
        count_obs, count_tokens = observe_gate_metric(
            layer_id, output, num_experts, "count"
        )
        mass_obs, mass_tokens = observe_gate_metric(
            layer_id, output, num_experts, "router_mass"
        )
        if count_tokens != mass_tokens:
            raise RuntimeError("gate observers disagree on token count")
        total_tokens += count_tokens
        for key, value in count_obs.items():
            counts[key] = counts.get(key, 0) + int(value)
        for key, value in mass_obs.items():
            masses[key] = masses.get(key, 0.0) + float(value)
    if total_tokens <= 0:
        raise RuntimeError("gate observations saw no tokens")
    return counts, masses, total_tokens


def default_budget_bytes(
    bf16_bytes: Mapping[int, int], fp8_bytes: Mapping[int, int]
) -> int:
    if set(bf16_bytes) != set(fp8_bytes):
        raise ValueError("BF16 and FP8 expert catalogs must match")
    if any(int(value) <= 0 for value in bf16_bytes.values()):
        raise ValueError("expert byte sizes must be positive")
    total_bf16 = sum(int(value) for value in bf16_bytes.values())
    total_fp8 = sum(int(value) for value in fp8_bytes.values())
    return total_fp8 + max(0, total_bf16 - total_fp8) // 2


def validate_promotion_threshold(value: object) -> float:
    """Return a finite promotion threshold in [0, 1] or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(
            "promotion threshold must be a finite number in [0, 1]"
        )
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "promotion threshold must be a finite number in [0, 1]"
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "promotion threshold must be a finite number in [0, 1]"
        )
    return threshold


def effective_policy_thresholds(
    promotion_threshold: float,
) -> Tuple[float, float]:
    """Derive effective promotion and demotion thresholds for an experiment.

    Demotion stays at the original 0.3 unless the sweep lowers promotion below
    it, in which case demotion follows promotion down (including zero).
    """
    promotion = validate_promotion_threshold(promotion_threshold)
    demotion = max(0.0, min(DEFAULT_DEMOTION_THRESHOLD, promotion))
    return promotion, demotion


def select_policy_formats(
    layer_id: int,
    catalog: Mapping[ExpertKey, Mapping[ExpertFormat, int]],
    observations: Mapping[ExpertKey, object],
    tokens: int,
    budget_bytes: int,
    *,
    bf16_bytes: Mapping[int, int],
    fp8_bytes: Mapping[int, int],
    metric: str,
    promotion_threshold: float = DEFAULT_PROMOTION_THRESHOLD,
) -> PolicySelection:
    promotion_threshold, demotion_threshold = effective_policy_thresholds(
        promotion_threshold
    )
    if int(tokens) <= 0:
        raise ValueError("tokens must be positive")
    if set(bf16_bytes) != set(fp8_bytes):
        raise ValueError("BF16 and FP8 expert catalogs must match")
    expert_ids = sorted(int(eid) for eid in bf16_bytes)
    if any(ExpertKey(layer_id, eid) not in catalog for eid in expert_ids):
        raise ValueError("catalog is missing a layer expert")
    total_fp8 = sum(int(fp8_bytes[eid]) for eid in expert_ids)
    if int(budget_bytes) < total_fp8:
        raise ValueError("budget_bytes must cover all resident FP8 experts")
    policy = AdaptivePrecisionPolicy(
        int(budget_bytes),
        _POLICY_DECAY,
        promotion_threshold,
        demotion_threshold,
        _POLICY_PROMOTE_COOLDOWN,
        _POLICY_DEMOTE_COOLDOWN,
        catalog,
    )
    resident = {
        ExpertKey(layer_id, eid): ResidentGeneration(
            _FP8_FORMAT, int(fp8_bytes[eid]), 1, "active"
        )
        for eid in expert_ids
    }
    policy.observe(observations, tokens=int(tokens))
    plan = policy.plan(resident, set(resident), 0, 0)
    formats: Dict[int, ExpertFormat] = {}
    for eid in expert_ids:
        fmt = plan.targets.get(ExpertKey(layer_id, eid), _FP8_FORMAT)
        if fmt not in (ExpertFormat.BF16, _FP8_FORMAT):
            raise ValueError(f"unexpected policy format {fmt}")
        formats[eid] = fmt
    bf16_expert_ids = tuple(
        eid for eid in expert_ids if formats[eid] is ExpertFormat.BF16
    )
    payload = sum(
        int(bf16_bytes[eid])
        if formats[eid] is ExpertFormat.BF16
        else int(fp8_bytes[eid])
        for eid in expert_ids
    )
    if payload != plan.accounted_bytes:
        raise RuntimeError("policy accounted bytes disagree with payload model")
    if payload > int(budget_bytes):
        raise RuntimeError("policy selection exceeds budget_bytes")
    return PolicySelection(
        metric=metric,
        formats=MappingProxyType(formats),
        bf16_expert_ids=bf16_expert_ids,
        modeled_payload_bytes=int(payload),
        accounted_bytes=int(plan.accounted_bytes),
        budget_bytes=int(budget_bytes),
        promotion_threshold=promotion_threshold,
        demotion_threshold=demotion_threshold,
    )


def next_token_predictions(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 3 or logits.shape[1] < 2:
        raise ValueError("logits must be [batch, seq, vocab] with seq >= 2")
    return logits[:, :-1, :].argmax(dim=-1)


def compute_eval_metrics(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    bf16_predictions: torch.Tensor,
) -> EvalMetrics:
    if logits.dim() != 3 or input_ids.dim() != 2:
        raise ValueError("logits and input_ids must be batched 3D and 2D")
    if logits.shape[:2] != input_ids.shape or input_ids.shape[1] < 2:
        raise ValueError("logits and input_ids sequence shapes disagree")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite for NLL evaluation")
    predictions = next_token_predictions(logits)
    reference = bf16_predictions.to(predictions.device)
    if reference.shape != predictions.shape:
        raise ValueError("BF16 predictions shape disagrees with logits")
    next_logits = logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    if int(targets.min()) < 0 or int(targets.max()) >= logits.shape[-1]:
        raise ValueError("target token ids must lie within the vocabulary")
    nll_tensor = F.cross_entropy(
        next_logits.reshape(-1, next_logits.shape[-1]),
        targets.reshape(-1),
        reduction="mean",
    )
    nll = float(nll_tensor.item())
    if not math.isfinite(nll):
        raise ValueError("nonfinite NLL in evaluation")
    # Derive agreement from an integer match count so a perfect match is
    # exactly 1.0 instead of a device-dependent floating-point mean.
    matches = predictions == reference
    total = int(matches.numel())
    if total <= 0:
        raise ValueError("no next-token predictions to compare")
    matched = int(matches.sum().item())
    if matched < 0 or matched > total:
        raise ValueError("matched token count out of range")
    agreement = matched / total
    try:
        perplexity = float(math.exp(nll))
    except OverflowError as exc:
        raise ValueError("perplexity overflow in evaluation") from exc
    if not math.isfinite(perplexity):
        raise ValueError("nonfinite perplexity in evaluation")
    return EvalMetrics(
        next_token_agreement_vs_bf16=agreement,
        nll=nll,
        perplexity=perplexity,
        evaluated_next_tokens=int(targets.numel()),
        matched_next_tokens=matched,
    )


class ExpertWeightSwapper:
    """Mutate one layer's expert tensors with guaranteed restoration."""

    def __init__(self, experts) -> None:
        self.experts = experts
        self.gate_up = experts.gate_up_proj
        self.down = experts.down_proj
        self.backup_gate_up = self.gate_up.detach().to(
            device="cpu", dtype=torch.bfloat16, copy=True
        )
        self.backup_down = self.down.detach().to(
            device="cpu", dtype=torch.bfloat16, copy=True
        )
        self.num_experts = int(self.backup_gate_up.shape[0])

    def apply(
        self,
        formats: Mapping[int, ExpertFormat],
        dequantized: Mapping[int, Tuple[torch.Tensor, ...]],
    ) -> None:
        if set(formats) != set(range(self.num_experts)):
            raise ValueError("formats must cover every expert")
        gate_up_data = self.gate_up.data
        down_data = self.down.data
        device = gate_up_data.device
        dtype = gate_up_data.dtype
        with torch.no_grad():
            for eid in range(self.num_experts):
                fmt = formats[eid]
                if fmt is ExpertFormat.BF16:
                    gate_up_data[eid].copy_(
                        self.backup_gate_up[eid].to(device=device, dtype=dtype)
                    )
                    down_data[eid].copy_(
                        self.backup_down[eid].to(device=device, dtype=dtype)
                    )
                elif fmt is _FP8_FORMAT:
                    weights = dequantized[eid]
                    if len(weights) != 3:
                        raise ValueError("dequantized expert needs 3 tensors")
                    gate, up, down = weights
                    row = gate_up_data[eid]
                    half = row.shape[0] // 2
                    row[:half].copy_(gate.to(device=device, dtype=dtype))
                    row[half:].copy_(up.to(device=device, dtype=dtype))
                    down_data[eid].copy_(down.to(device=device, dtype=dtype))
                else:
                    raise ValueError(f"unsupported arm format {fmt}")

    def restore(self) -> None:
        with torch.no_grad():
            self.gate_up.copy_(self.backup_gate_up)
            self.down.copy_(self.backup_down)


def build_expert_variant_data(
    backup_gate_up: torch.Tensor, backup_down: torch.Tensor
) -> ExpertVariantData:
    num_experts = int(backup_gate_up.shape[0])
    dequantized: Dict[int, Tuple[torch.Tensor, ...]] = {}
    bf16_bytes: Dict[int, int] = {}
    fp8_payload_bytes: Dict[int, int] = {}
    for eid in range(num_experts):
        gate_up = backup_gate_up[eid]
        gate, up = gate_up.chunk(2, dim=0)
        down = backup_down[eid]
        source = tuple(
            tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for tensor in (gate, up, down)
        )
        variant = build_fp8_expert_variant(source)
        validate_fp8_expert_variant(source, variant)
        restored = variant.dequantized_weights()
        if len(restored) != 3 or any(
            original.shape != actual.shape
            for original, actual in zip(source, restored)
        ):
            raise ValueError("dequantized expert shape mismatch")
        bf16_bytes[eid] = sum(int(t.numel() * t.element_size()) for t in source)
        fp8_payload_bytes[eid] = sum(
            int(t.numel() * t.element_size())
            for t in (*variant.weights, *variant.scales)
        )
        dequantized[eid] = tuple(
            tensor.detach().to(device="cpu", copy=True) for tensor in restored
        )
    return ExpertVariantData(
        dequantized=MappingProxyType(dequantized),
        bf16_bytes=MappingProxyType(bf16_bytes),
        fp8_payload_bytes=MappingProxyType(fp8_payload_bytes),
    )


def measure_forward(
    model, input_ids: torch.Tensor, repeats: int, *, warmup: int = 1
) -> ForwardTiming:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    for _ in range(warmup):
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
    torch.cuda.synchronize()
    samples: List[float] = []
    logits: Optional[torch.Tensor] = None
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            outputs = model(input_ids=input_ids, use_cache=False)
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
        logits = outputs.logits
    if logits is None:
        raise RuntimeError("forward produced no logits")
    return ForwardTiming(
        median_ms=float(statistics.median(samples)),
        samples_ms=tuple(samples),
        logits=logits,
    )


def _assert_disjoint_token_windows(
    calibration_ids: Sequence[int],
    held_out_ids: Sequence[int],
    window: int = CALIBRATION_OVERLAP_WINDOW,
) -> None:
    if len(calibration_ids) < window or len(held_out_ids) < window:
        return
    calibration_windows = {
        tuple(calibration_ids[i : i + window])
        for i in range(len(calibration_ids) - window + 1)
    }
    held_out_windows = {
        tuple(held_out_ids[i : i + window])
        for i in range(len(held_out_ids) - window + 1)
    }
    if not calibration_windows.isdisjoint(held_out_windows):
        raise ValueError(DISJOINT_TEXT_ERROR)


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_observations(
    observations: Mapping[ExpertKey, object], layer_id: int
) -> Dict[str, object]:
    return {
        str(key.expert_id): value
        for key, value in sorted(observations.items())
        if key.layer_id == layer_id
    }


def run_diagnostic(args: argparse.Namespace) -> Dict[str, object]:
    if int(args.repeats) < 1:
        raise ValueError("--repeats must be >= 1")
    if int(args.layer) < 0:
        raise ValueError("--layer must be >= 0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this CUDA-event diagnostic")
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"local checkpoint path not found: {checkpoint}"
        )
    checkpoint = checkpoint.resolve()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()
    layers = model.model.layers
    layer_id = int(args.layer)
    if layer_id >= len(layers):
        raise ValueError(f"--layer {layer_id} out of range")
    layer = layers[layer_id]
    gate = layer.mlp.gate
    experts = layer.mlp.experts
    num_experts = int(gate.num_experts)

    calibration_ids = tokenizer(CALIBRATION_TEXT, return_tensors="pt").input_ids
    held_out_ids = tokenizer(HELD_OUT_TEXT, return_tensors="pt").input_ids
    if calibration_ids.shape[0] != 1 or held_out_ids.shape[0] != 1:
        raise ValueError("tokenizer must return one sequence per text")
    if calibration_ids.shape[1] < 2 or held_out_ids.shape[1] < 2:
        raise ValueError("texts must tokenize to at least two tokens")
    _assert_disjoint_token_windows(
        calibration_ids[0].tolist(), held_out_ids[0].tolist()
    )
    device = torch.device("cuda:0")
    calibration_ids = calibration_ids.to(device)
    held_out_ids = held_out_ids.to(device)

    captured: List[Tuple[torch.Tensor, ...]] = []

    def _capture_gate(_module, _inputs, output) -> None:
        captured.append(output)

    handle = gate.register_forward_hook(_capture_gate)
    try:
        with torch.inference_mode():
            model(input_ids=calibration_ids, use_cache=False)
    finally:
        handle.remove()
    counts, masses, calibration_tokens = collect_gate_observations(
        layer_id, captured, num_experts
    )
    del captured

    swapper = ExpertWeightSwapper(experts)
    try:
        variant_data = build_expert_variant_data(
            swapper.backup_gate_up, swapper.backup_down
        )
        expert_ids = list(range(num_experts))
        catalog = {
            ExpertKey(layer_id, eid): {
                _FP8_FORMAT: int(variant_data.fp8_payload_bytes[eid]),
                ExpertFormat.BF16: int(variant_data.bf16_bytes[eid]),
            }
            for eid in expert_ids
        }
        if args.budget_bytes is None:
            budget_bytes = default_budget_bytes(
                variant_data.bf16_bytes, variant_data.fp8_payload_bytes
            )
        else:
            budget_bytes = int(args.budget_bytes)
        if budget_bytes < sum(variant_data.fp8_payload_bytes.values()):
            raise ValueError(
                "--budget-bytes must cover all resident FP8 experts"
            )
        count_selection = select_policy_formats(
            layer_id,
            catalog,
            counts,
            calibration_tokens,
            budget_bytes,
            bf16_bytes=variant_data.bf16_bytes,
            fp8_bytes=variant_data.fp8_payload_bytes,
            metric="count",
        )
        mass_selection = select_policy_formats(
            layer_id,
            catalog,
            masses,
            calibration_tokens,
            budget_bytes,
            bf16_bytes=variant_data.bf16_bytes,
            fp8_bytes=variant_data.fp8_payload_bytes,
            metric="router_mass",
        )
        total_bf16 = sum(variant_data.bf16_bytes.values())
        total_fp8 = sum(variant_data.fp8_payload_bytes.values())
        arms = (
            (
                "bf16",
                {eid: ExpertFormat.BF16 for eid in expert_ids},
                tuple(expert_ids),
                int(total_bf16),
            ),
            (
                "static_fp8",
                {eid: _FP8_FORMAT for eid in expert_ids},
                (),
                int(total_fp8),
            ),
            (
                "policy_count",
                count_selection.formats,
                count_selection.bf16_expert_ids,
                count_selection.modeled_payload_bytes,
            ),
            (
                "policy_router_mass",
                mass_selection.formats,
                mass_selection.bf16_expert_ids,
                mass_selection.modeled_payload_bytes,
            ),
        )
        arm_results: Dict[str, Dict[str, object]] = {}
        bf16_predictions: Optional[torch.Tensor] = None
        for name, formats, bf16_ids, payload_bytes in arms:
            swapper.apply(formats, variant_data.dequantized)
            timing = measure_forward(model, held_out_ids, int(args.repeats))
            if bf16_predictions is None:
                bf16_predictions = next_token_predictions(timing.logits)
            metrics = compute_eval_metrics(
                timing.logits, held_out_ids, bf16_predictions
            )
            arm_results[name] = {
                "next_token_agreement_vs_bf16": (
                    metrics.next_token_agreement_vs_bf16
                ),
                "nll": metrics.nll,
                "perplexity": metrics.perplexity,
                "evaluated_next_tokens": metrics.evaluated_next_tokens,
                "median_forward_ms": timing.median_ms,
                "forward_ms_samples": list(timing.samples_ms),
                "bf16_expert_ids": list(bf16_ids),
                "modeled_payload_bytes": int(payload_bytes),
            }
    finally:
        swapper.restore()

    return {
        "diagnostic_only": True,
        "claim_scope": (
            "Diagnostic only; no serving performance or production policy "
            "claims."
        ),
        "issue": 234,
        "checkpoint": str(checkpoint),
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "torch_version": torch.__version__,
        "layer": layer_id,
        "num_experts": num_experts,
        "repeats": int(args.repeats),
        "budget_bytes": int(budget_bytes),
        "calibration": {
            "text_sha256": _text_sha256(CALIBRATION_TEXT),
            "tokens": calibration_tokens,
            "count_observations": _json_observations(counts, layer_id),
            "router_mass_observations": _json_observations(masses, layer_id),
            "observer": ("DistributedExpertExecutor._observe_precision_policy"),
        },
        "held_out": {
            "text_sha256": _text_sha256(HELD_OUT_TEXT),
            "tokens": int(held_out_ids.shape[1]),
            "next_tokens_evaluated": int(held_out_ids.shape[1] - 1),
        },
        "arms": arm_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #234 diagnostic comparing BF16, static FP8, count policy, "
            "and router-mass policy on one local OLMoE layer."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="Local OLMoE checkpoint directory; loaded with local_files_only=True.",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=DEFAULT_LAYER,
        help=f"Single MoE layer to diagnose (default: {DEFAULT_LAYER}).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"CUDA-event timed forwards per arm (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--budget-bytes",
        type=int,
        default=None,
        help=(
            "Shared policy budget bytes for both policies; defaults to all "
            "FP8 payload plus half the BF16 upgrade delta."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON output path; stdout when omitted.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_diagnostic(args)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
