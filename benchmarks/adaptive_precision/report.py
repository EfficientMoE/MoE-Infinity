from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

REQUIRED = set(
    "mode model checkpoint_fingerprint format converter_version "
    "quality_attestation_sha256 hardware software workload quality memory "
    "transfer latency throughput policy".split()
)
ARMS = ("canonical", "static_low", "adaptive")
REPETITIONS_PER_ARM = 5
GREEDY_AGREEMENT_MIN = 0.99
PERPLEXITY_RELATIVE_INCREASE_MAX = 0.01
MEASURED_EVIDENCE = "measured"
_HEX = set("0123456789abcdefABCDEF")

_METRIC_FIELDS = {
    "memory": ("budget_bytes", "peak_accounted_bytes"),
    "transfer": ("h2d_payload_bytes", "h2d_transfers"),
    "latency": ("ttft_ms", "tpot_ms_p50", "tpot_ms_p90", "tpot_ms_p99"),
    "throughput": ("decode_tokens_per_second",),
}
_OPTIONAL_MEMORY_COUNTS = (
    "peak_torch_allocated_bytes",
    "external_shared_resident_bytes",
)
_POLICY_COUNTS = (
    "promotions",
    "demotions",
    "manager_instance_id",
    "pending_transactions",
)
_CONSISTENCY_FIELDS = (
    ("checkpoint_fingerprint", "mixed_checkpoint"),
    ("workload", "mixed_workload"),
    ("hardware", "mixed_hardware"),
    ("software", "mixed_software"),
    ("converter_version", "mixed_converter"),
    ("quality_attestation_sha256", "mixed_attestation"),
    ("model", "mixed_model"),
)


class _InvalidQuality(ValueError):
    label = "invalid_quality"


def _finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _number(value, label: str) -> None:
    if not _finite_number(value) or value < 0:
        raise ValueError(f"invalid numeric metric: {label}")


def _count(value, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid count metric: {label}")


def validate_run(row: dict) -> None:
    missing = REQUIRED - row.keys()
    if missing:
        raise ValueError(f"missing benchmark fields: {sorted(missing)}")
    if row["mode"] not in ARMS:
        raise ValueError("invalid mode")
    fmt = row["format"]
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError("invalid format")
    for key in ("checkpoint_fingerprint", "quality_attestation_sha256"):
        digest = row[key]
        bad = not isinstance(digest, str) or len(digest) != 64
        if bad or not set(digest) <= _HEX:
            raise ValueError("invalid digest")
    evidence = row.get("evidence")
    if evidence is not None and not isinstance(evidence, str):
        raise ValueError("invalid evidence")
    policy = row["policy"]
    if not isinstance(policy, dict):
        raise ValueError("invalid policy")
    counts = policy.get("fallback_counts")
    if not isinstance(counts, dict):
        raise ValueError("invalid policy")
    for key in _POLICY_COUNTS:
        if key in policy:
            _count(policy[key], f"policy.{key}")
    for key, value in counts.items():
        _count(value, f"policy.fallback_counts.{key}")
    for block, keys in _METRIC_FIELDS.items():
        values = row[block]
        if not isinstance(values, dict):
            raise ValueError(f"invalid {block}")
        for key in keys:
            _number(values.get(key), f"{block}.{key}")
    for key in _OPTIONAL_MEMORY_COUNTS:
        if key in row["memory"]:
            _count(row["memory"][key], f"memory.{key}")
    p50, p90, p99 = (
        row["latency"]["tpot_ms_p50"],
        row["latency"]["tpot_ms_p90"],
        row["latency"]["tpot_ms_p99"],
    )
    if not p50 <= p90 <= p99:
        raise ValueError("invalid latency percentile order")
    if evidence == MEASURED_EVIDENCE and p50 <= 0:
        raise ValueError("nonpositive measured tpot")
    transfer = row["transfer"]
    if "exposed_fetch_seconds" in transfer:
        _number(transfer["exposed_fetch_seconds"], "exposed_fetch_seconds")
    if row["memory"]["peak_accounted_bytes"] > row["memory"]["budget_bytes"]:
        raise ValueError("adaptive budget exceeded")
    quality = row["quality"]
    if quality is None:
        return
    if not isinstance(quality, dict):
        raise _InvalidQuality("invalid quality")
    for key in ("perplexity", "greedy_agreement"):
        value = quality.get(key)
        if value is not None and not _finite_number(value):
            raise _InvalidQuality(f"invalid quality metric: {key}")


def _performance_reasons(rows: list[dict]) -> list[str]:
    reasons = []
    by_mode = {m: [r for r in rows if r.get("mode") == m] for m in ARMS}
    if any(len(group) != REPETITIONS_PER_ARM for group in by_mode.values()):
        reasons.append("five_repetitions_required")
    adaptive = by_mode["adaptive"]
    if any(row["policy"]["fallback_counts"] for row in adaptive):
        reasons.append("adaptive_fallback")
    if adaptive and by_mode["canonical"] and by_mode["static_low"]:
        h2d, tpot = [
            {
                mode: median(r[block][key] for r in by_mode[mode])
                for mode in ARMS
            }
            for block, key in (
                ("transfer", "h2d_payload_bytes"),
                ("latency", "tpot_ms_p50"),
            )
        ]
        if h2d["adaptive"] > h2d["canonical"]:
            reasons.append("h2d_regression")
        if tpot["adaptive"] > min(tpot["canonical"], tpot["static_low"]) * 1.05:
            reasons.append("tpot_regression")
    return reasons


def _validation_reasons(rows: list[dict]) -> list[str]:
    reasons = []
    for row in rows:
        try:
            validate_run(row)
        except ValueError as exc:
            reasons.append(getattr(exc, "label", "invalid_row"))
    return list(dict.fromkeys(reasons))


def _canonical_value(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _quality_reasons(rows: list[dict]) -> list[str]:
    reasons = []
    medians = {}
    for mode in ARMS:
        group = [row for row in rows if row.get("mode") == mode]
        missing = invalid = False
        scores = []
        for row in group:
            quality = row.get("quality")
            quality = quality if isinstance(quality, dict) else {}
            greedy = quality.get("greedy_agreement")
            perplexity = quality.get("perplexity")
            if greedy is None or perplexity is None:
                missing = True
            elif not _finite_number(greedy) or not _finite_number(perplexity):
                invalid = True
            elif not 0.0 <= greedy <= 1.0 or perplexity <= 0.0:
                invalid = True
            else:
                scores.append((float(greedy), float(perplexity)))
        if missing:
            reasons.append("missing_quality")
        if invalid:
            reasons.append("invalid_quality")
        if group and len(scores) == len(group):
            if min(greedy for greedy, _ in scores) < GREEDY_AGREEMENT_MIN:
                reasons.append("greedy_agreement_below_threshold")
            medians[mode] = median(perplexity for _, perplexity in scores)
    canonical = medians.get("canonical")
    if canonical is not None:
        threshold = canonical * (1.0 + PERPLEXITY_RELATIVE_INCREASE_MAX)
        for mode in ("static_low", "adaptive"):
            if medians.get(mode, 0.0) > threshold:
                reasons.append("perplexity_regression")
                break
    return reasons


def evaluate_performance_gate(rows: list[dict]) -> dict:
    validation = _validation_reasons(rows)
    reasons = validation or list(dict.fromkeys(_performance_reasons(rows)))
    return {
        "performance_gate": "fail" if reasons else "pass",
        "reasons": reasons,
    }


def evaluate_release_gate(rows: list[dict]) -> dict:
    performance = evaluate_performance_gate(rows)
    performance_reasons = performance["reasons"]
    reasons = list(performance_reasons)
    if not set(reasons) & {"invalid_row", "invalid_quality"}:
        if any(row.get("evidence") != MEASURED_EVIDENCE for row in rows):
            reasons.append("measured_evidence_required")
        for field, reason in _CONSISTENCY_FIELDS:
            if len({_canonical_value(row.get(field)) for row in rows}) > 1:
                reasons.append(reason)
        for mode in ARMS:
            formats = {
                row.get("format") for row in rows if row.get("mode") == mode
            }
            if len(formats) > 1:
                reasons.append("mixed_format")
        reasons += _quality_reasons(rows)
    reasons = list(dict.fromkeys(reasons))
    adaptive = [row for row in rows if row.get("mode") == "adaptive"]
    return {
        "release_gate": "pass" if not reasons else "fail",
        "reasons": reasons,
        "performance_gate": performance["performance_gate"],
        "performance_reasons": performance_reasons,
        "quality_attestation_sha256": (adaptive or [{}])[0].get(
            "quality_attestation_sha256"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    text = Path(args.input).read_text()
    rows = [json.loads(line) for line in text.splitlines() if line]
    report = evaluate_release_gate(rows)
    report["runs"] = len(rows)
    Path(args.output).write_text(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
