from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from moe_infinity.distributed.expert_executor import DistributedExpertExecutor
from moe_infinity.memory.adaptive_precision_policy import (
    AdaptivePrecisionPolicy,
    ExpertKey,
)
from moe_infinity.runtime.expert_precision import ExpertFormat
from moe_infinity.utils.config import ArcherConfig


class FakeDispatcher:
    def __init__(self):
        self.calls = []
        self.active = []
        self.routed = []
        self.resident = [1]
        self.resident_calls = []
        self.fused_stats = {}
        self.precision_metrics = {
            "resident_generation_entries": [],
            "transition_reserved_bytes": 0,
            "workspace_bytes": 0,
        }
        self.precision_targets = []

    def __getattribute__(self, name):
        if name == "resident_on_gpu":
            resident = object.__getattribute__(self, "resident")
            if resident is None:
                raise AttributeError(name)
        return object.__getattribute__(self, name)

    def resident_on_gpu(self, layer):
        self.resident_calls.append(layer)
        if self.resident == "raise":
            raise RuntimeError("residency unavailable")
        return self.resident

    def set_inputs(self, hidden, mask, weights):
        self.calls.append(("set_inputs", hidden, mask, weights))

    def set_expected_queue(self, count):
        self.calls.append(("set_expected_queue", count))

    def enqueue_expert(self, layer, expert, gpu, remote, phase=None):
        self.calls.append(("enqueue_expert", layer, expert, gpu, remote))

    def notify_fetch_start(self):
        self.calls.append(("notify_fetch_start",))

    def wait_expert(self):
        set_inputs_call = next(
            (call for call in self.calls if call[0] == "set_inputs"), None
        )
        hidden = (
            set_inputs_call[1]
            if set_inputs_call is not None
            else torch.zeros(1, 1)
        )
        return torch.zeros_like(hidden, dtype=torch.float32)

    def take_last_active_experts(self):
        return list(self.active)

    def take_last_routed_experts(self):
        return list(self.routed)

    def get_fused_drop_stats(self):
        return dict(self.fused_stats)

    def get_precision_metrics(self):
        return self.precision_metrics

    def set_precision_targets(self, targets, epoch):
        self.precision_targets.append((list(targets), epoch))
        return True


class FakePrefetcher:
    def __init__(self):
        self.corrected = []
        self.native_route = []

    def correct_prefetch(self, layer, experts, phase=None):
        self.corrected.append((layer, experts))

    def correct_to_native_route(self, layer, experts):
        self.native_route.append((layer, experts))


def make_executor(policy="off", budget=0.0, hotness_metric="count"):
    config = SimpleNamespace(
        gpu_only_expert_routing=False,
        speculative_prefetch_overlap=False,
        expert_drop_policy=policy,
        expert_drop_mass_budget=budget,
        expert_drop_min_k=1,
        expert_drop_flatness_floor=0.5,
        adaptive_hotness_metric=hotness_metric,
    )
    executor = DistributedExpertExecutor(config)
    dispatcher = FakeDispatcher()
    executor.set_expert_dispatcher(dispatcher)
    return executor, dispatcher


class RecordingPrecisionPolicy:
    epoch_due = False

    def __init__(self):
        self.observations = None
        self.tokens = None

    def observe(self, observations, tokens):
        self.observations = observations
        self.tokens = tokens


def test_precision_policy_observes_active_expert_counts():
    executor, _ = make_executor()
    policy = RecordingPrecisionPolicy()
    executor.set_precision_policy(policy)
    hidden = torch.ones(2, 3)
    mask = torch.tensor(
        [
            [True, False, True],
            [True, True, False],
        ]
    )

    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(5, hidden, mask, mask.float())

    assert policy.observations == {
        ExpertKey(5, 0): 2,
        ExpertKey(5, 1): 1,
        ExpertKey(5, 2): 1,
    }
    assert policy.tokens == 2


def test_precision_observation_is_skipped_without_policy():
    executor, _ = make_executor(hotness_metric="router_mass")
    hidden = torch.ones(1, 2)
    mask = torch.tensor([[True, False]])
    with (
        patch.object(
            executor,
            "_observe_precision_policy",
            side_effect=AssertionError("precision work ran while off"),
        ),
        patch("torch.cuda.device_count", return_value=1),
    ):
        executor.dispatch_local(5, hidden, mask, mask.float())


def test_router_mass_observes_float32_abs_mass_with_flattened_tokens():
    executor, _ = make_executor(hotness_metric="router_mass")
    policy = RecordingPrecisionPolicy()
    executor.set_precision_policy(policy)
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    weights = torch.tensor(
        [[[0.1, -0.25, float("nan")], [0.2, 0.75, 0.0]]],
        dtype=torch.float64,
    )
    hidden = torch.ones(1, 2, 4)

    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(5, hidden, mask, weights)

    expected_mass = float(
        torch.tensor(0.1, dtype=torch.float32)
        + torch.tensor(0.2, dtype=torch.float32)
    )
    assert policy.observations == {
        ExpertKey(5, 0): expected_mass,
        ExpertKey(5, 1): 1.0,
        ExpertKey(5, 2): 0.0,
    }
    assert policy.tokens == 2


@pytest.mark.parametrize(
    ("mask", "weights"),
    [
        (
            torch.tensor([[True, False], [True, False]]),
            torch.ones(2, 3),
        ),
        (
            torch.tensor([[True, False]]),
            torch.tensor([[float("nan"), 1.0]]),
        ),
        (
            torch.tensor([[True, False]]),
            torch.tensor([[float("inf"), 1.0]]),
        ),
        (
            # Two tokens routed to the SAME expert: each float32 weight is
            # finite, but that expert's summed mass overflows to inf.
            torch.tensor([[True], [True]]),
            torch.tensor([[3.0e38], [3.0e38]], dtype=torch.float32),
        ),
        (
            torch.tensor([True, False]),
            torch.tensor([1.0, 0.0]),
        ),
    ],
)
def test_router_mass_guard_skips_unusable_observations(mask, weights):
    executor, _ = make_executor(hotness_metric="router_mass")
    policy = RecordingPrecisionPolicy()
    executor.set_precision_policy(policy)
    token_rows = mask.shape[0] if mask.dim() >= 2 else 1
    hidden = torch.ones(token_rows, 2)

    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(5, hidden, mask, weights)

    assert policy.observations is None


def _real_policy_and_entries():
    catalog = {
        ExpertKey(7, expert_id): {
            ExpertFormat.FP8_E4M3_BLOCK128: 100,
            ExpertFormat.BF16: 200,
        }
        for expert_id in (0, 1)
    }
    generations = {
        (ExpertKey(7, expert_id), fmt): 5
        for expert_id in (0, 1)
        for fmt in (
            ExpertFormat.FP8_E4M3_BLOCK128,
            ExpertFormat.BF16,
        )
    }
    policy = AdaptivePrecisionPolicy(
        400,
        1.0,
        0.7,
        0.3,
        0,
        0,
        catalog,
        generations=generations,
        epoch_tokens=2,
    )
    entries = [
        {
            "logical_expert_key": (7 << 32) | expert_id,
            "state": "active",
            "format": ExpertFormat.FP8_E4M3_BLOCK128.value,
            "aligned_bytes": 100,
            "generation": 1,
        }
        for expert_id in (0, 1)
    ]
    return policy, entries


@pytest.mark.parametrize(
    ("weights", "expected_formats"),
    [
        (
            torch.tensor([[0.9, 0.1], [0.9, 0.1]]),
            ((7, 0, "bf16"), (7, 1, "fp8_e4m3_block128")),
        ),
        (
            torch.tensor([[0.1, 0.9], [0.1, 0.9]]),
            ((7, 0, "fp8_e4m3_block128"), (7, 1, "bf16")),
        ),
    ],
)
def test_equal_counts_different_router_mass_change_precision_targets(
    weights, expected_formats
):
    executor, dispatcher = make_executor(hotness_metric="router_mass")
    policy, entries = _real_policy_and_entries()
    executor.set_precision_policy(policy)
    dispatcher.precision_metrics["resident_generation_entries"] = entries
    mask = torch.tensor([[True, True], [True, True]])
    hidden = torch.ones(2, 4)

    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(7, hidden, mask, weights)

    assert len(dispatcher.precision_targets) == 1
    targets, epoch = dispatcher.precision_targets[0]
    assert epoch == 1
    assert (
        tuple((layer, expert, fmt) for layer, expert, fmt, _ in targets)
        == expected_formats
    )
    assert [generation for *_, generation in targets] == [5, 5]


def test_router_mass_uses_single_host_copy_and_skips_unusable_rows():
    executor, _ = make_executor(hotness_metric="router_mass")
    mask = torch.tensor([[True, False], [True, True]])
    weights = torch.tensor([[0.5, 0.0], [0.25, 0.75]])
    calls = []
    original_cpu = torch.Tensor.cpu

    def counting_cpu(self, *args, **kwargs):
        calls.append(tuple(self.shape))
        return original_cpu(self, *args, **kwargs)

    with patch.object(torch.Tensor, "cpu", counting_cpu):
        routed = executor._router_mass_observations(5, mask, weights, 2)
        empty = executor._router_mass_observations(
            5,
            torch.empty((0, 2), dtype=torch.bool),
            torch.empty((0, 2), dtype=torch.float32),
            2,
        )
        mismatch = executor._router_mass_observations(
            5, mask, weights.to("meta"), 2
        )
        assert len(calls) == 1
    assert routed == ({ExpertKey(5, 0): 0.75, ExpertKey(5, 1): 0.75}, 2)
    assert empty is None
    assert mismatch is None


def test_router_mass_overflow_guard_leaves_policy_untouched():
    executor, dispatcher = make_executor(hotness_metric="router_mass")
    policy, entries = _real_policy_and_entries()
    executor.set_precision_policy(policy)
    dispatcher.precision_metrics["resident_generation_entries"] = entries
    mask = torch.tensor([[True, True], [True, True]])
    weights = torch.tensor([[3.0e38, 1.0], [3.0e38, 1.0]])
    assert torch.isfinite(weights).all()
    hidden = torch.ones(2, 4)

    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(7, hidden, mask, weights)

    assert policy.observed_tokens == 0
    assert policy.hotness == {}
    assert policy.epoch == 0
    assert dispatcher.precision_targets == []


def test_adaptive_hotness_metric_defaults_and_validates(monkeypatch):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    default = ArcherConfig(offload_path="/tmp", use_native_engine=False)
    assert default.adaptive_hotness_metric == "count"

    configured = ArcherConfig(
        offload_path="/tmp",
        use_native_engine=False,
        adaptive_expert_precision=True,
        adaptive_hbm_budget_bytes=2048,
        adaptive_hotness_metric="router_mass",
    )
    assert configured.adaptive_hotness_metric == "router_mass"

    with pytest.raises(ValueError, match="adaptive_hotness_metric"):
        ArcherConfig(
            offload_path="/tmp",
            use_native_engine=False,
            adaptive_expert_precision=True,
            adaptive_hbm_budget_bytes=2048,
            adaptive_hotness_metric="logits",
        )


def test_policy_off_passes_original_tensors():
    mask = torch.tensor([[True, False, True]])
    weights = mask.float()
    executor, dispatcher = make_executor(policy="off")
    hidden = torch.ones(1, 2)
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(3, hidden, mask, weights)
    set_inputs = next(
        call for call in dispatcher.calls if call[0] == "set_inputs"
    )
    assert set_inputs[2] is mask
    assert set_inputs[3] is weights
    assert dispatcher.resident_calls == []
    enqueued = [
        call[2] for call in dispatcher.calls if call[0] == "enqueue_expert"
    ]
    assert enqueued == [0, 2]


def test_on_miss_enqueues_survivors_and_prefetches_original_union():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.25)
    dispatcher.resident = [1, 0, 0, 1]
    prefetcher = FakePrefetcher()
    executor.set_prefetcher(prefetcher)
    hidden = torch.ones(1, 4)
    mask = torch.tensor([[True, True, True, False]])
    weights = torch.tensor([[0.5, 0.25, 0.125, 0.0]])
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(4, hidden, mask, weights)
        executor.wait_dispatch_local()
    enqueued = [
        call[2] for call in dispatcher.calls if call[0] == "enqueue_expert"
    ]
    assert enqueued == [0, 1]
    assert prefetcher.corrected == [(5, [0, 1, 2])]
    stats = executor.get_expert_drop_stats()
    assert stats["experts_dropped"] == 1
    assert stats["drops_by_layer"] == {4: 1}


def test_budget_zero_does_not_probe():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.0)
    hidden = torch.ones(1, 2)
    mask = torch.tensor([[True, True]])
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(0, hidden, mask, mask.float())
    assert dispatcher.resident_calls == []
    assert executor.get_expert_drop_stats()["budget_disabled"] == 1


def test_consecutive_dispatches_reprobe_residency():
    executor, dispatcher = make_executor(policy="on_miss", budget=1.0)
    mask = torch.tensor([[True, True]])
    weights = torch.tensor([[0.75, 0.25]])

    dispatcher.resident = [1, 1]
    first_mask, _, _ = executor._apply_expert_drop(0, mask, weights)
    dispatcher.resident = [1, 0]
    second_mask, _, _ = executor._apply_expert_drop(0, mask, weights)

    assert dispatcher.resident_calls == [0, 0]
    assert first_mask is mask
    assert second_mask.tolist() == [[True, False]]


def test_bad_shape_enqueues_everyone():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.25)
    dispatcher.resident = [0, 0, 0]
    hidden = torch.ones(1, 2, 3)
    mask = torch.ones(1, 2, 3, dtype=torch.bool)
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(1, hidden, mask, mask.float())
    assert any(call[0] == "enqueue_expert" for call in dispatcher.calls)
    assert executor.get_expert_drop_stats()["experts_dropped"] == 0
    assert executor.get_expert_drop_stats()["shape_bypasses"] == 1


@pytest.mark.parametrize("resident", [None, "raise", [1]])
def test_unknown_residency_drops_nothing(resident):
    executor, dispatcher = make_executor(policy="on_miss", budget=1.0)
    dispatcher.resident = resident
    hidden = torch.ones(1, 2)
    mask = torch.tensor([[True, True]])
    weights = torch.tensor([[0.75, 0.25]])
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(0, hidden, mask, weights)
    enqueued = [
        call[2] for call in dispatcher.calls if call[0] == "enqueue_expert"
    ]
    assert enqueued == [0, 1]
    assert executor.get_expert_drop_stats()["residency_unknown"] == 1
    assert executor.get_expert_drop_stats()["experts_dropped"] == 0


def test_native_wait_splits_executed_ids_from_trace_ids():
    executor, dispatcher = make_executor(policy="off")
    dispatcher.active = [0, 1]
    prefetcher = FakePrefetcher()

    def overlap():
        return True

    prefetcher._overlap_active = overlap
    executor.set_prefetcher(prefetcher)
    executor._last_dispatch_used_native_routing = True
    executor._pending_prefetch = (
        prefetcher,
        7,
        None,
        None,
        None,
        [],
        None,
        [0, 1, 2],
    )
    executor.wait_dispatch_local()
    assert prefetcher.native_route == [(7, [0, 1])]
    assert prefetcher.corrected == [(8, [0, 1, 2])]


def test_fused_mode_skips_python_interception():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.25)
    executor.set_fused_expert_drop(True)
    mask = torch.tensor([[True, True, True]])
    weights = torch.tensor([[0.5, 0.25, 0.25]])
    with patch.object(executor, "_can_use_gpu_only_routing", return_value=True):
        out_mask, out_weights, trace_ids = executor._apply_expert_drop(
            1, mask, weights
        )
    assert out_mask is mask
    assert out_weights is weights
    assert trace_ids is None
    assert dispatcher.resident_calls == []
    assert executor.get_expert_drop_stats()["experts_dropped"] == 0


def test_fused_mode_eager_fallback_keeps_host_selection():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.25)
    executor.set_fused_expert_drop(True)
    dispatcher.resident = [1, 0, 0, 1]
    mask = torch.tensor([[True, True, True, False]])
    weights = torch.tensor([[0.5, 0.25, 0.125, 0.0]])
    # CPU mask => native routing unavailable => eager fallback keeps the
    # Python host-loop selection unchanged.
    out_mask, _, _ = executor._apply_expert_drop(4, mask, weights)
    assert out_mask.tolist() == [[True, True, False, False]]
    assert dispatcher.resident_calls == [4]


def test_fused_wait_uses_pre_drop_ids_for_prefetch_correction():
    executor, dispatcher = make_executor(policy="off")
    executor.set_fused_expert_drop(True)
    dispatcher.active = [0, 1]
    dispatcher.routed = [0, 1, 2]
    prefetcher = FakePrefetcher()
    prefetcher._overlap_active = lambda: True
    executor.set_prefetcher(prefetcher)
    executor._last_dispatch_used_native_routing = True
    executor._pending_prefetch = (
        prefetcher,
        7,
        None,
        None,
        None,
        [],
        None,
        None,
    )
    executor.wait_dispatch_local()
    # correct_to_native_route (exact-route cancel) gets the POST-drop
    # survivors; correct_prefetch(layer+1) gets the PRE-drop routed union.
    assert prefetcher.native_route == [(7, [0, 1])]
    assert prefetcher.corrected == [(8, [0, 1, 2])]


def test_fused_stats_merge_native_counters():
    executor, dispatcher = make_executor(policy="on_miss", budget=0.25)
    executor.set_fused_expert_drop(True)
    dispatcher.fused_stats = {
        "tokens_seen": 5,
        "tokens_changed": 2,
        "experts_dropped": 3,
        "flatness_bypasses": 1,
        "residency_unknown": 1,
        "drops_by_layer": {4: 3},
    }
    stats = executor.get_expert_drop_stats()
    assert stats["tokens_seen"] == 5
    assert stats["tokens_changed"] == 2
    assert stats["experts_dropped"] == 3
    assert stats["flatness_bypasses"] == 1
    assert stats["residency_unknown"] == 1
    assert stats["drops_by_layer"] == {4: 3}


def test_reset_clears_drop_stats():
    executor, _dispatcher = make_executor(policy="on_miss", budget=0.0)
    hidden = torch.ones(1, 1)
    mask = torch.tensor([[True]])
    with patch("torch.cuda.device_count", return_value=1):
        executor.dispatch_local(0, hidden, mask, mask.float())
    executor.reset_expert_drop_stats()
    stats = executor.get_expert_drop_stats()
    assert stats["budget_disabled"] == 0
    assert stats["drops_by_layer"] == {}
