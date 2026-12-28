# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

import random

import pytest

from benchmarks.adaptive_precision.bench_e2e import (
    MEASURED_REPETITIONS,
    MeasurementBundle,
    RepetitionTiming,
    derive_rows,
)
from benchmarks.adaptive_precision.bench_policy import (
    build_catalog,
    replay_adaptive_arm,
    replay_static_arm,
)
from benchmarks.adaptive_precision.bench_transfer import (
    CANONICAL_FORMAT,
    STATIC_LOW_FORMAT,
    aligned_bytes,
)
from benchmarks.adaptive_precision.report import (
    evaluate_performance_gate,
    evaluate_release_gate,
    validate_run,
)
from moe_infinity.runtime.expert_precision import ExpertFormat


def _synthetic_bundle():
    rng = random.Random(1234)
    numel = 768 * 2048 * 3
    expert_numel = {
        (layer, expert): numel for layer in range(4) for expert in range(8)
    }
    hot = [(layer, expert) for layer in range(4) for expert in range(2)]
    all_keys = list(expert_numel.keys())
    routing_trace = []
    for _ in range(32):
        step_keys = []
        for layer in range(4):
            for _ in range(8):
                if rng.random() < 0.6:
                    cand = rng.choice([k for k in hot if k[0] == layer])
                else:
                    cand = rng.choice([k for k in all_keys if k[0] == layer])
                step_keys.append(cand)
        routing_trace.append(step_keys)
    bf16_all = len(all_keys) * aligned_bytes(numel, CANONICAL_FORMAT)
    budget = int(bf16_all * 0.7)
    seconds_per_byte = 1.0 / 20e9
    reps = []
    for _ in range(MEASURED_REPETITIONS):
        base = 6.0 + rng.uniform(-0.2, 0.2)
        samples = [base + rng.uniform(-0.3, 0.3) for _ in range(31)]
        reps.append(
            RepetitionTiming(
                ttft_ms=40.0,
                tpot_samples_ms=tuple(samples),
                decode_tokens=32,
                decode_wall_seconds=sum(samples) / 1000.0 + 0.006,
            )
        )
    return MeasurementBundle(
        model="synthetic-qwen3-moe",
        checkpoint_fingerprint="c" * 64,
        budget_bytes=budget,
        workload_meta={
            "prompt_tokens": 64,
            "decode_tokens": 32,
            "batch_size": 1,
            "seed": 7,
            "workload_sha256": "d" * 64,
        },
        hardware={
            "device_name": "synthetic",
            "compute_capability": [12, 0],
            "peak_torch_allocated_bytes": 123,
        },
        software={
            "torch": "x",
            "cuda": "13.0",
            "python": "3.13",
            "commit": "runtime",
        },
        expert_numel=expert_numel,
        routing_trace=routing_trace,
        per_format_seconds_per_byte={
            CANONICAL_FORMAT.value: seconds_per_byte,
            STATIC_LOW_FORMAT.value: seconds_per_byte,
        },
        repetitions=reps,
        greedy_reference_tokens=[rng.randrange(0, 1000) for _ in range(32)],
    )


def _measured_rows():
    rows = derive_rows(_synthetic_bundle())
    quality = {
        "canonical": {"perplexity": 3.0, "greedy_agreement": 1.0},
        "static_low": {"perplexity": 3.01, "greedy_agreement": 0.995},
        "adaptive": {"perplexity": 3.005, "greedy_agreement": 0.996},
    }
    for row in rows:
        row["evidence"] = "measured"
        row["quality"] = dict(quality[row["mode"]])
    return rows


def test_derive_rows_emits_five_valid_rows_per_arm():
    rows = derive_rows(_synthetic_bundle())
    assert len(rows) == 3 * MEASURED_REPETITIONS
    for row in rows:
        validate_run(row)
        assert row["evidence"] == "replay"
        assert row["quality"] == {
            "perplexity": None,
            "greedy_agreement": None,
        }
    for mode in ("canonical", "static_low", "adaptive"):
        assert sum(1 for row in rows if row["mode"] == mode) == 5


def test_adaptive_h2d_between_static_low_and_canonical():
    bundle = _synthetic_bundle()
    catalog = build_catalog(bundle.expert_numel)
    canonical = replay_static_arm(
        bundle.routing_trace, catalog, CANONICAL_FORMAT, bundle.budget_bytes
    )
    static_low = replay_static_arm(
        bundle.routing_trace, catalog, STATIC_LOW_FORMAT, bundle.budget_bytes
    )
    adaptive = replay_adaptive_arm(
        bundle.routing_trace, catalog, bundle.budget_bytes
    )
    assert (
        static_low.h2d_payload_bytes
        <= adaptive.h2d_payload_bytes
        <= canonical.h2d_payload_bytes
    )
    for arm in (canonical, static_low, adaptive):
        assert arm.peak_accounted_bytes <= bundle.budget_bytes
        assert not arm.fallback_counts


def test_replay_rows_pass_performance_gate_but_fail_release_gate():
    rows = derive_rows(_synthetic_bundle())
    performance = evaluate_performance_gate(rows)
    assert performance == {"performance_gate": "pass", "reasons": []}
    report = evaluate_release_gate(rows)
    assert report["performance_gate"] == "pass"
    assert report["release_gate"] == "fail"
    assert "measured_evidence_required" in report["reasons"]
    assert "missing_quality" in report["reasons"]
    assert len(report["quality_attestation_sha256"]) == 64


def test_release_gate_passes_on_measured_rows():
    report = evaluate_release_gate(_measured_rows())
    assert report["release_gate"] == "pass"
    assert report["reasons"] == []
    assert report["performance_gate"] == "pass"
    assert len(report["quality_attestation_sha256"]) == 64


def test_release_gate_rejects_replay_evidence_even_with_measured_quality():
    rows = _measured_rows()
    rows[0]["evidence"] = "replay"
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert "measured_evidence_required" in report["reasons"]


def test_legacy_rows_are_readable_but_release_ineligible():
    rows = derive_rows(_synthetic_bundle())
    for row in rows:
        row.pop("evidence")
        row["quality"] = {"perplexity": 0.0, "greedy_agreement": 1.0}
        validate_run(row)
    performance = evaluate_performance_gate(rows)
    assert performance["performance_gate"] == "pass"
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert "measured_evidence_required" in report["reasons"]
    assert "invalid_quality" in report["reasons"]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda row: row.__setitem__("checkpoint_fingerprint", "e" * 64),
            "mixed_checkpoint",
        ),
        (
            lambda row: row.__setitem__("model", "other-model"),
            "mixed_model",
        ),
        (
            lambda row: row["workload"].__setitem__("seed", 8),
            "mixed_workload",
        ),
        (
            lambda row: row["hardware"].__setitem__("device_name", "other"),
            "mixed_hardware",
        ),
        (
            lambda row: row["software"].__setitem__("torch", "other"),
            "mixed_software",
        ),
        (
            lambda row: row.__setitem__("converter_version", "other"),
            "mixed_converter",
        ),
        (
            lambda row: row.__setitem__("quality_attestation_sha256", "f" * 64),
            "mixed_attestation",
        ),
    ],
)
def test_release_gate_rejects_mixed_run_context(mutate, reason):
    rows = _measured_rows()
    mutate(rows[0])
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert reason in report["reasons"]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda row: row["quality"].__setitem__("greedy_agreement", True),
            "invalid_quality",
        ),
        (
            lambda row: row["quality"].__setitem__("perplexity", float("nan")),
            "invalid_quality",
        ),
        (
            lambda row: row["quality"].__setitem__("greedy_agreement", 1.5),
            "invalid_quality",
        ),
        (
            lambda row: row["quality"].__setitem__("greedy_agreement", None),
            "missing_quality",
        ),
    ],
)
def test_release_gate_rejects_invalid_or_missing_quality(mutate, reason):
    rows = _measured_rows()
    mutate(rows[0])
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert reason in report["reasons"]


def test_release_gate_checks_per_arm_greedy_agreement():
    rows = _measured_rows()
    for row in rows:
        if row["mode"] == "static_low":
            row["quality"]["greedy_agreement"] = 0.98
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert "greedy_agreement_below_threshold" in report["reasons"]


def test_release_gate_checks_median_perplexity_against_canonical():
    rows = _measured_rows()
    rows[0]["quality"]["perplexity"] = 20.0
    assert evaluate_release_gate(rows)["release_gate"] == "pass"
    for row in rows:
        if row["mode"] == "adaptive":
            row["quality"]["perplexity"] = 3.04
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert "perplexity_regression" in report["reasons"]


def test_release_gate_requires_five_repetitions_per_arm():
    rows = _measured_rows()
    rows.pop(1)
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert report["performance_gate"] == "fail"
    assert "five_repetitions_required" in report["reasons"]


def test_gates_reject_unknown_mode():
    rows = _measured_rows()
    rows[0]["mode"] = "unknown"
    with pytest.raises(ValueError):
        validate_run(rows[0])
    assert evaluate_performance_gate(rows) == {
        "performance_gate": "fail",
        "reasons": ["invalid_row"],
    }
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert report["performance_gate"] == "fail"
    assert report["reasons"] == ["invalid_row"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row.pop("policy"),
        lambda row: row.__setitem__("policy", None),
        lambda row: row.__setitem__("policy", []),
        lambda row: row.__setitem__("policy", {}),
        lambda row: row["policy"].pop("fallback_counts"),
        lambda row: row["policy"].__setitem__("fallback_counts", None),
        lambda row: row["policy"].__setitem__("fallback_counts", []),
    ],
)
def test_gates_reject_missing_or_invalid_policy(mutate):
    rows = _measured_rows()
    mutate(rows[0])
    with pytest.raises(ValueError):
        validate_run(rows[0])
    assert evaluate_performance_gate(rows) == {
        "performance_gate": "fail",
        "reasons": ["invalid_row"],
    }
    assert "invalid_row" in evaluate_release_gate(rows)["reasons"]


def test_missing_quality_field_is_labelled_invalid_row():
    rows = _measured_rows()
    rows[0].pop("quality")
    with pytest.raises(ValueError):
        validate_run(rows[0])
    assert evaluate_performance_gate(rows) == {
        "performance_gate": "fail",
        "reasons": ["invalid_row"],
    }


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("memory", "budget_bytes", -1),
        ("memory", "peak_accounted_bytes", float("inf")),
        ("transfer", "h2d_payload_bytes", -1),
        ("transfer", "h2d_transfers", float("nan")),
        ("transfer", "exposed_fetch_seconds", -0.1),
        ("latency", "ttft_ms", float("inf")),
        ("latency", "tpot_ms_p50", -1.0),
        ("latency", "tpot_ms_p90", float("nan")),
        ("latency", "tpot_ms_p99", -1.0),
        ("throughput", "decode_tokens_per_second", -1.0),
    ],
)
def test_gates_reject_negative_or_nonfinite_metrics(block, key, value):
    rows = _measured_rows()
    rows[0][block][key] = value
    with pytest.raises(ValueError):
        validate_run(rows[0])
    assert evaluate_performance_gate(rows) == {
        "performance_gate": "fail",
        "reasons": ["invalid_row"],
    }
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert report["performance_gate"] == "fail"
    assert "invalid_row" in report["reasons"]


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("checkpoint_fingerprint", "g" * 64),
        ("quality_attestation_sha256", "z" * 64),
        ("checkpoint_fingerprint", "a" * 63),
        ("quality_attestation_sha256", "b" * 65),
    ],
)
def test_gates_reject_malformed_digests(key, bad):
    rows = _measured_rows()
    rows[0][key] = bad
    with pytest.raises(ValueError):
        validate_run(rows[0])
    assert evaluate_performance_gate(rows) == {
        "performance_gate": "fail",
        "reasons": ["invalid_row"],
    }
    assert "invalid_row" in evaluate_release_gate(rows)["reasons"]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda rows: rows[-1].__setitem__("format", "wrong"),
            "mixed_format",
        ),
        (
            lambda rows: rows[-1]["memory"].__setitem__(
                "peak_torch_allocated_bytes", True
            ),
            "invalid_row",
        ),
        (
            lambda rows: rows[-1]["policy"].__setitem__("promotions", False),
            "invalid_row",
        ),
        (
            lambda rows: rows[-1]["latency"].__setitem__("tpot_ms_p99", 0.0),
            "invalid_row",
        ),
    ],
)
def test_release_gate_rejects_invalid_measured_row_details(mutate, reason):
    rows = _measured_rows()
    mutate(rows)
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert reason in report["reasons"]


def test_release_gate_rejects_nonpositive_measured_tpot():
    rows = _measured_rows()
    rows[-1]["latency"].update(
        tpot_ms_p50=0.0, tpot_ms_p90=0.0, tpot_ms_p99=0.0
    )
    report = evaluate_release_gate(rows)
    assert report["release_gate"] == "fail"
    assert "invalid_row" in report["reasons"]


def test_static_low_never_charges_bf16_when_fp8_available():
    bundle = _synthetic_bundle()
    catalog = build_catalog(bundle.expert_numel)
    static_low = replay_static_arm(
        bundle.routing_trace, catalog, STATIC_LOW_FORMAT, bundle.budget_bytes
    )
    fp8_expert = aligned_bytes(
        next(iter(bundle.expert_numel.values())), ExpertFormat.FP8_E4M3_BLOCK128
    )
    assert static_low.h2d_payload_bytes % fp8_expert == 0
