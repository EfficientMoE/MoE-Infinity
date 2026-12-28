# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

from fractions import Fraction

import pytest

from moe_infinity.memory.adaptive_precision_policy import (
    AdaptivePrecisionPolicy,
    ExpertKey,
)
from moe_infinity.runtime.expert_precision import (
    ExpertFormat,
    ResidentGeneration,
)


def _variants():
    return {
        ExpertKey(0, 0): {
            ExpertFormat.FP8_E4M3_BLOCK128: 100,
            ExpertFormat.BF16: 200,
        },
        ExpertKey(0, 1): {
            ExpertFormat.FP8_E4M3_BLOCK128: 100,
            ExpertFormat.BF16: 200,
        },
        ExpertKey(0, 2): {
            ExpertFormat.FP8_E4M3_BLOCK128: 100,
            ExpertFormat.BF16: 200,
        },
    }


def test_policy_is_deterministic_and_uses_lexical_tie_break():
    left = AdaptivePrecisionPolicy(300, 1.0, 0.7, 0.3, 0, 0, _variants())
    right = AdaptivePrecisionPolicy(300, 1.0, 0.7, 0.3, 0, 0, _variants())
    resident = {
        ExpertKey(0, 0): ResidentGeneration(
            ExpertFormat.FP8_E4M3_BLOCK128, 100, 1
        ),
        ExpertKey(0, 1): ResidentGeneration(
            ExpertFormat.FP8_E4M3_BLOCK128, 100, 1
        ),
    }
    for policy in (left, right):
        policy.observe(
            {ExpertKey(0, 0): 10, ExpertKey(0, 1): 10, ExpertKey(0, 2): 1},
            tokens=10,
        )
    left_plan = left.plan(resident, set(), 0, 0)
    right_plan = right.plan(resident, set(), 0, 0)
    assert left_plan == right_plan
    assert left_plan.targets[ExpertKey(0, 0)] is ExpertFormat.BF16
    assert left_plan.targets[ExpertKey(0, 1)] is ExpertFormat.FP8_E4M3_BLOCK128
    assert left_plan.accounted_bytes == 300


def test_host_ready_catalog_is_not_charged_to_hbm():
    catalog = {
        ExpertKey(0, expert_id): {
            ExpertFormat.FP8_E4M3_BLOCK128: 100,
            ExpertFormat.BF16: 200,
        }
        for expert_id in range(1000)
    }
    policy = AdaptivePrecisionPolicy(200, 1.0, 0.7, 0.3, 0, 0, catalog)
    resident = {
        ExpertKey(0, 0): ResidentGeneration(
            ExpertFormat.FP8_E4M3_BLOCK128, 100, 1
        )
    }
    plan = policy.plan(resident, set(), 0, 0)
    assert plan.accounted_bytes == 100
    assert ExpertKey(0, 999) not in plan.targets


def test_policy_never_exceeds_budget_during_transition():
    policy = AdaptivePrecisionPolicy(500, 1.0, 0.7, 0.3, 0, 0, _variants())
    policy.observe({ExpertKey(0, 0): 10}, tokens=10)
    resident = {ExpertKey(0, 0): ResidentGeneration(ExpertFormat.BF16, 200, 1)}
    plan = policy.plan(
        resident,
        {ExpertKey(0, 1)},
        transition_reserved_bytes=100,
        workspace_bytes=100,
    )
    assert plan.accounted_bytes <= 500
    assert sum(intent.reserve_bytes for intent in plan.transitions) <= 100


def test_hysteresis_prevents_epoch_to_epoch_flapping():
    policy = AdaptivePrecisionPolicy(500, 0.5, 0.7, 0.3, 2, 2, _variants())
    policy.observe({ExpertKey(0, 0): 10}, tokens=10)
    resident = {
        ExpertKey(0, 0): ResidentGeneration(
            ExpertFormat.FP8_E4M3_BLOCK128, 100, 1
        )
    }
    first = policy.plan(resident, set(), 0, 0)
    policy.commit(first)
    policy.observe({ExpertKey(0, 1): 11}, tokens=10)
    second = policy.plan(resident, {ExpertKey(0, 1)}, 0, 0)
    assert not second.transitions


def test_simulation_replay_is_byte_for_byte_reproducible():
    trace = [
        {ExpertKey(0, 0): 4, ExpertKey(0, 1): 1},
        {ExpertKey(0, 1): 5},
        {ExpertKey(0, 2): 8},
    ]
    one = AdaptivePrecisionPolicy.simulate(trace, _variants(), budget_bytes=400)
    two = AdaptivePrecisionPolicy.simulate(trace, _variants(), budget_bytes=400)
    assert one.to_json() == two.to_json()


def test_cold_resident_is_demoted_one_quality_rank():
    policy = AdaptivePrecisionPolicy(500, 1.0, 0.7, 0.3, 0, 0, _variants())
    policy.observe({ExpertKey(0, 1): 10}, tokens=10)
    resident = {ExpertKey(0, 0): ResidentGeneration(ExpertFormat.BF16, 200, 1)}

    plan = policy.plan(resident, set(), 0, 0)

    assert plan.targets[ExpertKey(0, 0)] is ExpertFormat.FP8_E4M3_BLOCK128
    assert plan.transitions[0].source_format is ExpertFormat.BF16
    assert plan.transitions[0].target_format is ExpertFormat.FP8_E4M3_BLOCK128
    assert plan.transitions[0].reserve_bytes == 0


def test_precision_plan_targets_are_immutable():
    policy = AdaptivePrecisionPolicy(200, 1.0, 0.7, 0.3, 0, 0, _variants())
    resident = {
        ExpertKey(0, 0): ResidentGeneration(
            ExpertFormat.FP8_E4M3_BLOCK128, 100, 1
        )
    }

    plan = policy.plan(resident, set(), 0, 0)

    with pytest.raises(TypeError):
        plan.targets[ExpertKey(0, 0)] = ExpertFormat.BF16


def test_fractional_observations_are_preserved_in_fraction_ema():
    policy = AdaptivePrecisionPolicy(500, 0.5, 0.7, 0.3, 0, 0, _variants())
    key = ExpertKey(0, 0)

    policy.observe({key: 0.125}, tokens=2)
    assert policy.hotness[key] == Fraction(1, 32)

    policy.observe({key: 0.375}, tokens=2)
    expected = (
        Fraction(1, 32) * Fraction(1, 2) + Fraction(1, 2) * Fraction(3, 8) / 2
    )
    assert policy.hotness[key] == expected
    assert policy.hotness[key] > 0


def test_zero_observation_still_creates_hotness_entry():
    policy = AdaptivePrecisionPolicy(500, 1.0, 0.7, 0.3, 0, 0, _variants())
    key = ExpertKey(0, 0)

    policy.observe({key: 0.0}, tokens=1)

    assert key in policy.hotness
    assert policy.hotness[key] == 0


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), -0.1]
)
def test_observe_rejects_nonfinite_or_negative_observations(value):
    policy = AdaptivePrecisionPolicy(500, 1.0, 0.7, 0.3, 0, 0, _variants())

    with pytest.raises(ValueError):
        policy.observe({ExpertKey(0, 0): 10, ExpertKey(0, 1): value}, tokens=1)

    assert policy.observed_tokens == 0
    assert policy.hotness == {}
    assert policy.epoch == 0
    assert not policy.epoch_due
