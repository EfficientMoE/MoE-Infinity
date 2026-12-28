# Copyright (c) EfficientMoE.
# SPDX-License-Identifier: Apache-2.0

# EfficientMoE Team

from contextlib import nullcontext
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.rpc as rpc

from moe_infinity.memory.expert_policy import (
    ExpertPhase,
    current_expert_phase,
)
from moe_infinity.runtime.expert_drop import (
    select_expert_drops,
    select_expert_drops_device,
)
from moe_infinity.utils import ArcherConfig

try:
    import nvtx  # pyright: ignore[reportMissingTypeStubs]
except Exception:
    nvtx = None

try:
    from moe_infinity.profiling.io_profiler import (  # pyright: ignore[reportMissingImports]
        IOProfiler,
    )
except Exception:
    IOProfiler = None


def _nvtx_ctx(name: str):
    if nvtx is None:
        return nullcontext()

    annotate = getattr(nvtx, "annotate", None)
    if annotate is None:
        return nullcontext()

    return annotate(name, color="green")


def _profiler_instance():
    if IOProfiler is None:
        return None

    instance = getattr(IOProfiler, "instance", None)
    if instance is None:
        return None

    return instance()


_route_ahead_impl = None


def _load_route_ahead_impl():
    # Lazy import: a top-level import would be circular (spec_decode.__init__
    # -> dflash -> big_modeling -> model_offload -> this module). Both targets
    # are leaf modules, so importing them at first dispatch is safe.
    global _route_ahead_impl
    if _route_ahead_impl is None:
        import moe_infinity.spec_decode._route_ahead_ctx as route_ahead_ctx
        from moe_infinity.spec_decode._prefetch_route import (
            union_experts_from_mask,
        )

        _route_ahead_impl = (route_ahead_ctx, union_experts_from_mask)
    return _route_ahead_impl


def _call_expert_dispatcher(method, *args, **kwargs):
    global _expert_dispatcher
    func = getattr(_expert_dispatcher, method)
    return func(*args, **kwargs)


def _layer_expert_nbytes(prefetcher, layer_id, expert_ids):
    """``{expert_id: stored_bytes}`` for this layer's prefetched set, or None.

    Reads the registration-time ``ExpertPrefetcher.expert_nbytes_map`` -- a real
    ``dict`` only on the offloaded native path. Mocks, resident runs, and any
    engine without the map yield ``None`` so the A5 recorder keeps byte-accurate
    absence instead of a fabricated average expert size, and never calls
    ``int()`` on a mock attribute.
    """
    if not expert_ids:
        return None
    nbytes_map = getattr(prefetcher, "expert_nbytes_map", None)
    if not isinstance(nbytes_map, dict) or not nbytes_map:
        return None
    entry = {}
    for expert_id in expert_ids:
        nbytes = nbytes_map.get((layer_id, expert_id))
        if nbytes is not None:
            entry[expert_id] = int(nbytes)
    return entry or None


_TAKE_ACTIVE_FLAGS = None


def _take_active_flags(router_mask):
    """Pinned active-expert flags the fused router produced for this mask."""
    global _TAKE_ACTIVE_FLAGS
    if _TAKE_ACTIVE_FLAGS is None:
        try:
            from moe_infinity.kernel.router import take_active_flags
        except Exception:  # Triton / extension unavailable

            def take_active_flags(_mask):
                return None

        _TAKE_ACTIVE_FLAGS = take_active_flags
    return _TAKE_ACTIVE_FLAGS(router_mask)


def _executor_evidence(**kwargs):
    # Lazy for the same package-cycle reason as ``_load_route_ahead_impl``.
    from moe_infinity.spec_decode.protocols import ExecutorEvidence

    return ExecutorEvidence(**kwargs)


def _prefetcher_hit_rate(prefetcher):
    getter = getattr(prefetcher, "get_hit_rate", None)
    if not callable(getter):
        return None
    try:
        value = getter()
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    rate = float(value)
    return rate if 0.0 <= rate <= 1.0 else None


class DistributedExpertExecutor:
    def __init__(self, archer_config: ArcherConfig):
        self.archer_config = archer_config
        self.expert_dispatcher = cast(Any, None)
        self.device_map_manager = cast(Any, None)
        self.prefetcher = None
        self._speculative_prefetch_overlap = bool(
            getattr(archer_config, "speculative_prefetch_overlap", False)
        )
        self._gpu_only_expert_routing = bool(
            getattr(archer_config, "gpu_only_expert_routing", False)
        )
        self._last_dispatch_used_native_routing = False
        self._dispatch_accepts_flags = None
        self._fused_expert_drop = False
        self._gpu_route_fallback_count = 0
        self._pending_prefetch = None
        self._pending_prefetch_failure_safe = False
        self._expert_drop_stats = {
            "tokens_seen": 0,
            "tokens_changed": 0,
            "experts_dropped": 0,
            "flatness_bypasses": 0,
            "budget_disabled": 0,
            "residency_unknown": 0,
            "shape_bypasses": 0,
            "drops_by_layer": {},
        }
        import os

        self._drop_select_device_enabled = (
            os.environ.get("MOE_EXPERT_DROP_DEVICE_SELECT", "0") == "1"
        )
        self._drop_select_device_max_rows = int(
            os.environ.get("MOE_EXPERT_DROP_DEVICE_MAX_ROWS", "32")
        )
        self._drop_select_compiled = None
        self._drop_dev_stats = {}
        self._drop_dev_stats_by_layer = {}
        self.precision_policy = None
        self.last_executor_evidence = _executor_evidence(
            wiring_reachable=True,
            fallback_reason="context_inactive",
        )

    def set_precision_policy(self, precision_policy):
        self.precision_policy = precision_policy

    def set_expert_dispatcher(self, expert_dispatcher):
        global _expert_dispatcher
        _expert_dispatcher = expert_dispatcher
        self.expert_dispatcher = expert_dispatcher

    def set_device_map_manager(self, device_map_manager):
        self.device_map_manager = device_map_manager

    def set_prefetcher(self, prefetcher):
        self.prefetcher = prefetcher

    def set_fused_expert_drop(self, enabled):
        self._fused_expert_drop = bool(enabled)

    def trigger_speculative_prefetch(
        self, layer_id, router_logits, phase=ExpertPhase.MIXED
    ):
        if self.prefetcher is not None:
            return self.prefetcher.speculative_prefetch(
                layer_id, router_logits, phase=phase
            )
        return None

    @staticmethod
    def _overlap_policy_active(prefetcher) -> bool:
        if prefetcher is None:
            return False
        checker = getattr(prefetcher, "_overlap_active", None)
        if not callable(checker):
            return False
        try:
            return checker() is True
        except Exception:
            return False

    @staticmethod
    def _dispatcher_timing_ready(prefetcher) -> bool:
        if prefetcher is None:
            return False
        caps = getattr(prefetcher, "_overlap_caps", None)
        if caps is None:
            return False
        return getattr(caps, "dispatcher_timing_ready", None) is True

    def _maybe_route_ahead_prefetch(
        self, layer_id, router_mask, num_expert, prefetcher=None
    ):
        """Track A3 route-ahead seam; ``(fired, issued_generations)``.

        Active only inside a DFlash verify forward (``_route_ahead_ctx``).
        Pins the ACTUAL routed union of this layer via
        ``fetch_experts_lock_cache`` and enqueues it through the A2
        explicit-set ``speculative_prefetch`` -- cache warming for the reads
        this dispatch is about to issue, never a routing change. Inactive
        context, no prefetcher (resident mode / ``speculative_prefetch``
        config off), or an empty union returns False so the caller falls
        through to the legacy mean/topk path byte-identically.

        A4: when the context carries a ``RouteAheadStats`` handle, the
        predicted set and this layer's mask are reported to it (read-only
        observation; ``None`` handle = zero overhead). Offloaded
        executor-backed models (DeepSeek/Qwen/Mixtral) reach this seam with
        no resident-only gate; gpt-oss never reaches it at all
        (``model_offload.py`` wires no ``expert_executor`` into
        ``SyncGptOssMLP``).
        """
        ctx, union_experts_from_mask = _load_route_ahead_impl()
        if not ctx.is_active():
            available_prefetcher = prefetcher or self.prefetcher
            self.last_executor_evidence = _executor_evidence(
                wiring_reachable=True,
                prefetcher_present=available_prefetcher is not None,
                fallback_reason="context_inactive",
            )
            return False, []
        stats = ctx.current_stats()
        route_prefetcher = prefetcher
        if route_prefetcher is None:
            route_prefetcher = ctx.current_prefetcher()
        if route_prefetcher is None:
            route_prefetcher = self.prefetcher
        mask_2d = router_mask.reshape(-1, num_expert)
        union_expert_ids = union_experts_from_mask(mask_2d)
        row_union: set[tuple[int, int, int]] = set()
        row_offsets = ctx.current_row_offsets()
        if row_offsets and row_offsets[-1] == int(mask_2d.shape[0]):
            for row in range(len(row_offsets) - 1):
                row_ids = union_experts_from_mask(
                    mask_2d[row_offsets[row] : row_offsets[row + 1]]
                )
                row_union.update(
                    (row, int(layer_id), int(expert_id))
                    for expert_id in row_ids
                )
        fired = False
        fallback_reason = None
        issued_generations: list = []
        predicted_ids: list = []
        expert_nbytes = _layer_expert_nbytes(
            route_prefetcher, layer_id, union_expert_ids
        )
        if route_prefetcher is not None and union_expert_ids:
            # A0 section 2/5 (A4 guard): pin exactly ONE layer's union per
            # dispatch -- ``ReplaceCacheCandidates`` is global and clears the
            # background queues (task_scheduler.h), so folding several layers
            # into one pin would evict candidates the next layer's dispatch
            # still needs. Never batch pins across layers; never pin the
            # empty set (short-circuited above).
            if self._overlap_policy_active(route_prefetcher):
                generation, admitted = route_prefetcher.plan_candidates(
                    layer_id, list(union_expert_ids)
                )
                if admitted:
                    route_prefetcher.fetch_experts_lock_cache(
                        layer_id, list(admitted)
                    )
                if generation is not None:
                    issued_generations.append(generation)
                predicted_ids = list(admitted)
                fired = True
            else:
                try:
                    route_prefetcher.fetch_experts_lock_cache(
                        layer_id, union_expert_ids
                    )
                    route_prefetcher.speculative_prefetch(
                        layer_id,
                        expert_ids=union_expert_ids,
                        prefetch_layer_id=layer_id,
                        phase=ExpertPhase.DECODE,
                    )
                    predicted_ids = union_expert_ids
                    fired = True
                except Exception as exc:
                    # Route-ahead is cache-warming observation only. A prefetch
                    # failure must preserve the legacy expert dispatch path.
                    fallback_reason = f"prefetch_exception:{type(exc).__name__}"
        elif not union_expert_ids:
            fallback_reason = "empty_actual_union"
        else:
            fallback_reason = "prefetcher_missing"

        prefetched_bytes = (
            sum(expert_nbytes.values())
            if fired and expert_nbytes is not None
            else 0
        )
        cache_hit_rate = _prefetcher_hit_rate(route_prefetcher)
        self.last_executor_evidence = _executor_evidence(
            wiring_reachable=True,
            prefetcher_present=route_prefetcher is not None,
            attempted_layers=(int(layer_id),),
            fired_layers=((int(layer_id),) if fired else ()),
            actual_expert_union=frozenset(
                (int(layer_id), int(expert_id))
                for expert_id in union_expert_ids
            ),
            actual_expert_union_by_row=frozenset(row_union),
            prefetched_bytes=prefetched_bytes,
            coverage=(1.0 if fired or not union_expert_ids else 0.0),
            cache_hit_rate=cache_hit_rate,
            fallback_reason=fallback_reason,
        )
        if stats is not None:
            # A5 read-only observation: predicted == the pinned union when
            # the prefetch fired, else [] (coverage 0 for this layer).
            reported_ids = predicted_ids if fired else []
            observe_attempt = getattr(stats, "observe_executor_attempt", None)
            if callable(observe_attempt):
                try:
                    observe_attempt(
                        layer_id,
                        union_expert_ids,
                        actual_ids_by_row=row_union,
                        prefetcher_present=route_prefetcher is not None,
                        fired=fired,
                        fallback_reason=fallback_reason,
                        prefetched_bytes=prefetched_bytes,
                        cache_hit_rate=cache_hit_rate,
                    )
                except Exception:
                    # Observer failures are isolated from expert dispatch.
                    pass
            try:
                stats.observe_layer(
                    layer_id,
                    reported_ids,
                    mask_2d,
                    expert_nbytes=(expert_nbytes if fired else None),
                )
            except Exception:
                # Observer failures are isolated from expert dispatch.
                pass
        return fired, issued_generations

    def _can_use_gpu_only_routing(self, router_mask) -> bool:
        if not self._gpu_only_expert_routing:
            return False
        if not torch.is_tensor(router_mask) or not router_mask.is_cuda:
            return False
        if not hasattr(self.expert_dispatcher, "dispatch_experts"):
            return False
        if not hasattr(self.expert_dispatcher, "take_last_active_experts"):
            return False
        route_ahead_ctx, _ = _load_route_ahead_impl()
        if route_ahead_ctx.is_active():
            return False
        return True

    def _dispatch_native(self, layer_id, router_mask):
        # Flags written by the fused routing kernel together with this exact
        # mask let the dispatcher skip its mask reduction + D2H copy.
        flags = _take_active_flags(router_mask)
        if flags is not None and self._dispatch_accepts_flags is not False:
            try:
                self.expert_dispatcher.dispatch_experts(layer_id, flags)
                self._dispatch_accepts_flags = True
                return
            except TypeError:
                if self._dispatch_accepts_flags:
                    raise
                # Native extension predates the flags argument.
                self._dispatch_accepts_flags = False
        self.expert_dispatcher.dispatch_experts(layer_id)

    def _dispatch_eager_local(
        self, layer_id, router_mask, num_expert, phase=None
    ):
        expert_count = (
            torch.sum(router_mask.view((-1, num_expert)), dim=0)
            .cpu()
            .numpy()
            .flatten()
        )
        expert_list = (
            np.arange(num_expert).astype(int)[expert_count > 0].tolist()
        )
        # Exact-route correction must precede every expert enqueue below so
        # queued false positives for this layer are canceled before dispatch;
        # routing itself is never changed (expert_list stays authoritative).
        if self._overlap_policy_active(self.prefetcher):
            self.prefetcher.correct_to_native_route(layer_id, expert_list)
        self.expert_dispatcher.set_expected_queue(len(expert_list))
        total_gpus = torch.cuda.device_count()
        for expert_id in expert_list:
            if phase is not None:
                self.expert_dispatcher.enqueue_expert(
                    layer_id,
                    expert_id,
                    expert_id % total_gpus,
                    False,
                    int(phase),
                )
            else:
                self.expert_dispatcher.enqueue_expert(
                    layer_id, expert_id, expert_id % total_gpus, False
                )
        self.expert_dispatcher.notify_fetch_start()
        return expert_list

    def get_gpu_routing_stats(self):
        stats = {
            "route_batches": 0,
            "route_failures": 0,
            "last_active_experts": 0,
            "last_route_handoff_us": 0,
            "completion_events_retired": 0,
        }
        getter = getattr(self.expert_dispatcher, "get_routing_stats", None)
        if getter is not None:
            stats.update({key: int(value) for key, value in getter().items()})
        stats["fallback_count"] = int(self._gpu_route_fallback_count)
        return stats

    def get_expert_drop_stats(self):
        self._drain_device_drop_stats()
        stats = {
            key: int(value)
            for key, value in self._expert_drop_stats.items()
            if key != "drops_by_layer"
        }
        stats["drops_by_layer"] = dict(
            self._expert_drop_stats["drops_by_layer"]
        )
        native_getter = getattr(
            self.expert_dispatcher, "get_fused_drop_stats", None
        )
        if callable(native_getter):
            try:
                native = dict(native_getter())
            except Exception:
                native = {}
            for key in (
                "tokens_seen",
                "tokens_changed",
                "experts_dropped",
                "flatness_bypasses",
                "residency_unknown",
            ):
                stats[key] = stats.get(key, 0) + int(native.get(key, 0))
            for layer_id, dropped in (
                native.get("drops_by_layer") or {}
            ).items():
                dropped = int(dropped)
                if dropped:
                    layer_id = int(layer_id)
                    stats["drops_by_layer"][layer_id] = (
                        stats["drops_by_layer"].get(layer_id, 0) + dropped
                    )
        return stats

    def reset_expert_drop_stats(self):
        for key in self._expert_drop_stats:
            if key != "drops_by_layer":
                self._expert_drop_stats[key] = 0
        self._expert_drop_stats["drops_by_layer"] = {}
        self._drop_dev_stats = {}
        self._drop_dev_stats_by_layer = {}

    def _drain_device_drop_stats(self):
        # Stats accumulated as device tensors on the hot path; the host
        # sync happens only here, when stats are actually read.
        for key, value in self._drop_dev_stats.items():
            self._expert_drop_stats[key] += int(value)
        self._drop_dev_stats = {}
        drops_by_layer = self._expert_drop_stats["drops_by_layer"]
        for layer_id, value in self._drop_dev_stats_by_layer.items():
            dropped = int(value)
            if dropped:
                drops_by_layer[layer_id] = (
                    drops_by_layer.get(layer_id, 0) + dropped
                )
        self._drop_dev_stats_by_layer = {}

    def _apply_expert_drop_device(self, layer_id, router_mask, router_weights):
        num_experts = router_mask.shape[-1]
        resident_probe = getattr(
            self.expert_dispatcher, "resident_on_gpu", None
        )
        try:
            if not callable(resident_probe):
                raise RuntimeError("resident_on_gpu is unavailable")
            resident_values = resident_probe(layer_id)
            if len(resident_values) != num_experts:
                raise RuntimeError("resident_on_gpu returned wrong length")
            resident = torch.tensor(resident_values, dtype=torch.bool).to(
                router_mask.device, non_blocking=True
            )
        except Exception:
            self._expert_drop_stats["residency_unknown"] += 1
            resident = torch.ones(
                num_experts, dtype=torch.bool, device=router_mask.device
            )

        if self._drop_select_compiled is None:
            self._drop_select_compiled = torch.compile(
                select_expert_drops_device,
                dynamic=False,
            )
        mask, weights, counts = self._drop_select_compiled(
            router_mask,
            router_weights,
            resident,
            min_k=getattr(self.archer_config, "expert_drop_min_k", 1),
            mass_budget=getattr(
                self.archer_config, "expert_drop_mass_budget", 0.0
            ),
            flatness_floor=getattr(
                self.archer_config, "expert_drop_flatness_floor", 0.5
            ),
        )
        # reduce-overhead reuses CUDA-graph output buffers across replays.
        mask = mask.clone()
        weights = weights.clone()

        dev_stats = self._drop_dev_stats
        for key in (
            "tokens_seen",
            "tokens_changed",
            "experts_dropped",
            "flatness_bypasses",
        ):
            value = getattr(counts, key).detach().clone()
            dev_stats[key] = (
                value if key not in dev_stats else dev_stats[key] + value
            )
        by_layer = self._drop_dev_stats_by_layer
        dropped = counts.experts_dropped.detach().clone()
        by_layer[layer_id] = (
            dropped
            if layer_id not in by_layer
            else by_layer[layer_id] + dropped
        )
        # Pre-drop mask stands in for trace ids; the union is materialized
        # in wait_dispatch_local, after the expert wait already synced.
        return mask, weights, router_mask

    def _apply_expert_drop(self, layer_id, router_mask, router_weights):
        if self._fused_expert_drop and self._can_use_gpu_only_routing(
            router_mask
        ):
            # Fused mode: the native route worker runs the drop selector in
            # C++ (RouteFunc); Python must not double-drop or probe residency.
            return router_mask, router_weights, None
        policy = getattr(self.archer_config, "expert_drop_policy", "off")
        if policy != "on_miss":
            return router_mask, router_weights, None

        mass_budget = getattr(
            self.archer_config, "expert_drop_mass_budget", 0.0
        )
        if mass_budget == 0:
            self._expert_drop_stats["budget_disabled"] += 1
            return router_mask, router_weights, None

        if (
            not torch.is_tensor(router_mask)
            or router_mask.dim() != 2
            or not torch.is_tensor(router_weights)
            or router_weights.shape != router_mask.shape
        ):
            self._expert_drop_stats["shape_bypasses"] += 1
            return router_mask, router_weights, None

        if (
            self._drop_select_device_enabled
            and router_mask.is_cuda
            and router_mask.shape[0] <= self._drop_select_device_max_rows
        ):
            try:
                return self._apply_expert_drop_device(
                    layer_id, router_mask, router_weights
                )
            except (ValueError, RuntimeError):
                import os

                if os.environ.get("MOE_EXPERT_DROP_DEBUG") == "1":
                    import traceback

                    traceback.print_exc()
                self._expert_drop_stats["shape_bypasses"] += 1
                return router_mask, router_weights, None

        num_experts = router_mask.shape[-1]
        resident_probe = getattr(
            self.expert_dispatcher, "resident_on_gpu", None
        )
        try:
            if not callable(resident_probe):
                raise RuntimeError("resident_on_gpu is unavailable")
            resident_values = resident_probe(layer_id)
            if len(resident_values) != num_experts:
                raise RuntimeError("resident_on_gpu returned wrong length")
            resident = torch.tensor(resident_values, dtype=torch.bool)
        except Exception:
            self._expert_drop_stats["residency_unknown"] += 1
            resident = torch.ones(num_experts, dtype=torch.bool)

        try:
            mask, weights, counts = select_expert_drops(
                router_mask,
                router_weights,
                resident,
                min_k=getattr(self.archer_config, "expert_drop_min_k", 1),
                mass_budget=mass_budget,
                flatness_floor=getattr(
                    self.archer_config, "expert_drop_flatness_floor", 0.5
                ),
            )
        except (ValueError, RuntimeError):
            self._expert_drop_stats["shape_bypasses"] += 1
            return router_mask, router_weights, None

        for key in (
            "tokens_seen",
            "tokens_changed",
            "experts_dropped",
            "flatness_bypasses",
        ):
            self._expert_drop_stats[key] += int(getattr(counts, key))

        if counts.experts_dropped == 0:
            return mask, weights, None

        drops_by_layer = self._expert_drop_stats["drops_by_layer"]
        drops_by_layer[layer_id] = (
            drops_by_layer.get(layer_id, 0) + counts.experts_dropped
        )
        _, union_experts_from_mask = _load_route_ahead_impl()
        trace_ids = union_experts_from_mask(router_mask)
        return mask, weights, trace_ids

    def _router_mass_observations(
        self, layer_id, router_mask, router_weights, num_expert
    ):
        from moe_infinity.memory.adaptive_precision_policy import ExpertKey

        if (
            not torch.is_tensor(router_mask)
            or not torch.is_tensor(router_weights)
            or router_mask.dim() < 2
            or router_mask.shape != router_weights.shape
            or router_mask.device != router_weights.device
            or num_expert <= 0
        ):
            return None
        mask_rows = router_mask.reshape(-1, num_expert)
        if mask_rows.shape[0] == 0:
            return None
        weight_rows = router_weights.detach().reshape(-1, num_expert)
        active = mask_rows.bool()
        active_any = active.any(dim=0)
        weights_f32 = weight_rows.to(dtype=torch.float32)
        zero = torch.zeros((), dtype=torch.float32, device=weights_f32.device)
        active_weights = torch.where(active, weights_f32.abs(), zero)
        masses = active_weights.sum(dim=0, dtype=torch.float32)
        # One host copy per observation: never-active experts are encoded as
        # -1 on device and finite/overflow checks happen on the CPU result.
        encoded = masses.masked_fill(~active_any, -1)
        host_masses = encoded.cpu().numpy().flatten()
        if not np.isfinite(host_masses).all():
            return None
        observations = {
            ExpertKey(int(layer_id), expert_id): float(host_masses[expert_id])
            for expert_id in range(num_expert)
            if host_masses[expert_id] >= 0
        }
        return observations, int(mask_rows.shape[0])

    def _observe_precision_policy(
        self, layer_id, router_mask, router_weights, num_expert
    ):
        from moe_infinity.memory.adaptive_precision_policy import ExpertKey

        metric = getattr(self.archer_config, "adaptive_hotness_metric", "count")
        if metric == "router_mass":
            routed = self._router_mass_observations(
                layer_id, router_mask, router_weights, num_expert
            )
            if routed is None:
                return
            observations, tokens = routed
        else:
            precision_expert_count = (
                torch.sum(router_mask.view((-1, num_expert)), dim=0)
                .cpu()
                .numpy()
                .flatten()
            )
            precision_expert_list = (
                np.arange(num_expert)
                .astype(int)[precision_expert_count > 0]
                .tolist()
            )
            observations = {
                ExpertKey(layer_id, expert_id): int(
                    precision_expert_count[expert_id]
                )
                for expert_id in precision_expert_list
            }
            tokens = int(router_mask.shape[0])
        self.precision_policy.observe(observations, tokens=tokens)
        if not self.precision_policy.epoch_due:
            return
        from moe_infinity.runtime.expert_precision import (
            ExpertFormat,
            ResidentGeneration,
        )

        metrics = self.expert_dispatcher.get_precision_metrics()
        resident = {}
        for row in metrics.get("resident_generation_entries", []):
            if row["state"] != "active":
                continue
            logical_key = int(row["logical_expert_key"])
            resident[ExpertKey(logical_key >> 32, logical_key & 0xFFFFFFFF)] = (
                ResidentGeneration(
                    ExpertFormat(row["format"]),
                    int(row["aligned_bytes"]),
                    int(row["generation"]),
                    row["state"],
                )
            )
        plan = self.precision_policy.plan(
            resident=resident,
            admission_candidates=set(observations),
            transition_reserved_bytes=int(
                metrics.get("transition_reserved_bytes", 0)
            ),
            workspace_bytes=int(metrics.get("workspace_bytes", 0)),
        )
        if self.expert_dispatcher.set_precision_targets(
            self.precision_policy.as_native_targets(plan), plan.epoch
        ):
            self.precision_policy.commit(plan)

    def dispatch_local(
        self,
        layer_id,
        hidden_states,
        router_mask,
        router_weights,
        router_logits=None,
        prefetcher=None,
    ):
        profiler = _profiler_instance()
        routing_nvtx_ctx = _nvtx_ctx("moe_routing")
        routing_profiler_ctx = (
            profiler.time("routing", layer=layer_id, expert=-1)
            if profiler is not None
            else nullcontext()
        )
        with routing_nvtx_ctx:
            with routing_profiler_ctx:
                num_expert = router_mask.shape[-1]
                native_requested = bool(
                    self._gpu_only_expert_routing
                    and torch.is_tensor(router_mask)
                    and router_mask.is_cuda
                )
                use_native_routing = self._can_use_gpu_only_routing(router_mask)
                expert_list = None

        if self.precision_policy is not None:
            self._observe_precision_policy(
                layer_id, router_mask, router_weights, num_expert
            )

        router_mask, router_weights, trace_ids = self._apply_expert_drop(
            layer_id, router_mask, router_weights
        )

        phase = current_expert_phase()

        if prefetcher is None:
            prefetcher = self.prefetcher

        if (
            prefetcher is not None
            and phase is ExpertPhase.MIXED
            and torch.is_tensor(router_mask)
            and router_mask.view(-1, num_expert).shape[0] > 1
        ):
            # HF-path prefill (no expert_phase_scope set, so phase stays
            # MIXED): speculative prefetch plus the post-barrier
            # correct_prefetch re-issue flood the expert cache with
            # union-sized admissions per layer. Scheduler-side prefetch
            # evicts outside the dispatcher's cached_experts_ accounting,
            # so at small cache sizes demand fetches deadlock waiting on
            # FindExpertEvict (#285). Only single-token (decode-shaped)
            # dispatches issue prefetch on the MIXED-phase path.
            prefetcher = None

        invocation_id = None
        if self._dispatcher_timing_ready(prefetcher):
            invocation_id = self.expert_dispatcher.set_inputs_with_invocation(
                hidden_states, router_mask.bool(), router_weights
            )
        else:
            self.expert_dispatcher.set_inputs(
                hidden_states, router_mask.bool(), router_weights
            )

        # Route-ahead pin + enqueue must precede every enqueue_expert below
        # (A0 section 2). Inactive context: no-op, legacy flow unchanged.
        route_ahead_handled, issued_generations = (
            self._maybe_route_ahead_prefetch(
                layer_id, router_mask, num_expert, prefetcher
            )
        )
        route_ahead_attempted = bool(
            self.last_executor_evidence.attempted_layers
        )

        dispatch_nvtx_ctx = _nvtx_ctx("expert_dispatch")
        dispatch_profiler_ctx = (
            profiler.time("expert_dispatch", layer=layer_id, expert=-1)
            if profiler is not None
            else nullcontext()
        )
        with dispatch_nvtx_ctx:
            with dispatch_profiler_ctx:
                if use_native_routing:
                    with _nvtx_ctx("gpu_route_submit"):
                        with (
                            profiler.time(
                                "gpu_route_submit", layer=layer_id, expert=-1
                            )
                            if profiler is not None
                            else nullcontext()
                        ):
                            self._dispatch_native(layer_id, router_mask)
                else:
                    if native_requested:
                        self._gpu_route_fallback_count += 1
                    with _nvtx_ctx("gpu_route_fallback"):
                        with (
                            profiler.time(
                                "gpu_route_fallback",
                                layer=layer_id,
                                expert=-1,
                            )
                            if profiler is not None
                            else nullcontext()
                        ):
                            expert_list = self._dispatch_eager_local(
                                layer_id, router_mask, num_expert, phase=phase
                            )

        self._last_dispatch_used_native_routing = use_native_routing

        generations = list(issued_generations)
        if route_ahead_handled:
            # A0 section 3: the exact-union prefetch REPLACES the legacy
            # mean(0)/topk prediction for this dispatch, so neither the
            # overlap-triggered nor the deferred pooled call may fire.
            pending_router_logits = None
        elif (
            self._speculative_prefetch_overlap
            and prefetcher is not None
            and router_logits is not None
        ):
            # Single phase-aware issuance (#253). The generation is tracked
            # only while an overlap policy is active; the failure-safe variant
            # guards the route-ahead-attempted path.
            if route_ahead_attempted:
                try:
                    generation = self.trigger_speculative_prefetch(
                        layer_id, router_logits, phase
                    )
                except Exception:
                    generation = None
            else:
                generation = self.trigger_speculative_prefetch(
                    layer_id, router_logits, phase
                )
            if (
                self._overlap_policy_active(prefetcher)
                and generation is not None
            ):
                generations.append(generation)
            pending_router_logits = None
        else:
            pending_router_logits = router_logits

        self._pending_prefetch = (
            prefetcher,
            layer_id,
            expert_list,
            pending_router_logits,
            phase,
            generations,
            invocation_id,
            trace_ids,
        )
        self._pending_prefetch_failure_safe = route_ahead_attempted

    def wait_dispatch_local(self):
        profiler = _profiler_instance()
        wait_nvtx_ctx = _nvtx_ctx("expert_wait_barrier")
        wait_profiler_ctx = (
            profiler.time("sync_wait", expert=-1)
            if profiler is not None
            else nullcontext()
        )

        pending = getattr(self, "_pending_prefetch", None)
        self._pending_prefetch = None
        failure_safe = self._pending_prefetch_failure_safe
        self._pending_prefetch_failure_safe = False

        def _call_optional(target, name, *args, **kwargs):
            hook = getattr(target, name, None)
            if callable(hook):
                return hook(*args, **kwargs)
            return None

        def finalize_policy(wait_succeeded: bool) -> None:
            if pending is None:
                prefetcher, layer_id, expert_list = None, -1, []
                router_logits, phase, generations = None, None, []
                invocation_id, trace_ids = None, None
            elif len(pending) == 7:
                (
                    prefetcher,
                    layer_id,
                    expert_list,
                    router_logits,
                    phase,
                    generations,
                    invocation_id,
                ) = pending
                trace_ids = None
            else:
                (
                    prefetcher,
                    layer_id,
                    expert_list,
                    router_logits,
                    phase,
                    generations,
                    invocation_id,
                    trace_ids,
                ) = pending
            if torch.is_tensor(trace_ids):
                _, union_experts_from_mask = _load_route_ahead_impl()
                trace_ids = union_experts_from_mask(trace_ids)
            if expert_list is None and self._last_dispatch_used_native_routing:
                expert_list = list(
                    self.expert_dispatcher.take_last_active_experts()
                )
                if self._overlap_policy_active(prefetcher):
                    prefetcher.correct_to_native_route(layer_id, expert_list)
                if trace_ids is None and self._fused_expert_drop:
                    # Tracing contract: correct_prefetch(layer+1) keeps the
                    # PRE-drop routed union; take_last_active_experts stays
                    # the post-drop survivor set dispatched above.
                    routed_getter = getattr(
                        self.expert_dispatcher,
                        "take_last_routed_experts",
                        None,
                    )
                    if callable(routed_getter):
                        routed_ids = list(routed_getter())
                        if routed_ids:
                            trace_ids = routed_ids
            compute_samples = []
            try:
                if prefetcher is not None and not wait_succeeded:
                    _call_optional(
                        prefetcher,
                        "abort_prefetch_generations",
                        generations,
                        reason="wait_expert_error",
                    )
                if prefetcher is not None and invocation_id is not None:
                    drained = self.expert_dispatcher.drain_compute_samples()
                    compute_samples = [
                        sample
                        for sample in drained
                        if sample.invocation_id == invocation_id
                        and sample.layer_id == layer_id
                    ]
                    _call_optional(
                        prefetcher,
                        "record_stale_compute_samples",
                        len(drained) - len(compute_samples),
                    )
                if prefetcher is None:
                    return
                if wait_succeeded and compute_samples:
                    _call_optional(
                        prefetcher, "observe_compute_samples", compute_samples
                    )
                if wait_succeeded:
                    correction_ids = (
                        trace_ids if trace_ids is not None else expert_list
                    )
                    if failure_safe:
                        try:
                            prefetcher.correct_prefetch(
                                layer_id + 1, correction_ids, phase=phase
                            )
                        except Exception:
                            pass
                    else:
                        prefetcher.correct_prefetch(
                            layer_id + 1, correction_ids, phase=phase
                        )
                    if router_logits is not None:
                        if failure_safe:
                            try:
                                self.trigger_speculative_prefetch(
                                    layer_id, router_logits, phase
                                )
                            except Exception:
                                pass
                        else:
                            self.trigger_speculative_prefetch(
                                layer_id, router_logits, phase
                            )
            finally:
                if prefetcher is not None:
                    _call_optional(prefetcher, "drain_native_prefetch_samples")

        with wait_nvtx_ctx:
            with wait_profiler_ctx:
                completion_profiler_ctx = (
                    profiler.time("expert_completion_handoff", expert=-1)
                    if profiler is not None
                    else nullcontext()
                )
                with completion_profiler_ctx:
                    try:
                        result = self.expert_dispatcher.wait_expert()
                    except BaseException:
                        try:
                            finalize_policy(False)
                        except BaseException:
                            pass
                        raise
        finalize_policy(True)
        return result

    def dispatch(self, hidden_states, router_mask, layer_id):
        num_expert = router_mask.shape[-1]
        expert_count = (
            torch.sum(router_mask.view((-1, num_expert)), dim=0)
            .cpu()
            .numpy()
            .flatten()
        )

        expert_list = (
            np.arange(num_expert).astype(int)[expert_count > 0].tolist()
        )

        phase = current_expert_phase()

        # The dispatcher takes (hidden_states, router_mask, router_weight), as
        # dispatch_local passes them: a boolean mask plus the routing weights.
        # This entry point only receives ``router_mask``: a floating-point one
        # carries the routing weights (mask * weight), a boolean one selects
        # experts with weight 1.
        router_weights = (
            router_mask
            if router_mask.is_floating_point()
            else router_mask.to(hidden_states.dtype)
        )
        router_mask = router_mask.bool()

        device_list = self.device_map_manager.get_target_device(expert_list)
        visited_ranks = set()
        rank_wait_cnt = {r: 0 for r in range(dist.get_world_size())}
        for k, device_meta in enumerate(device_list):
            rank, gpu_id, expert_id = device_meta
            visited_ranks.add(rank)
            rank_wait_cnt[rank] += 1

        futures = []
        for rank in visited_ranks:
            if rank != dist.get_rank():
                future = rpc.rpc_async(
                    f"worker_{rank}",
                    _call_expert_dispatcher,
                    args=(
                        "set_inputs",
                        hidden_states.cpu(),
                        router_mask.cpu(),
                        router_weights.cpu(),
                    ),
                )
                futures.append(future)
                future = rpc.rpc_async(
                    f"worker_{rank}",
                    _call_expert_dispatcher,
                    args=("set_expected_queue", rank_wait_cnt[rank]),
                )
                futures.append(future)
            else:
                self.expert_dispatcher.set_inputs(
                    hidden_states, router_mask, router_weights
                )
                self.expert_dispatcher.set_expected_queue(rank_wait_cnt[rank])

        # wait for all futures
        for future in futures:
            future.wait()

        futures = []
        for k, device_meta in enumerate(device_list):
            rank, gpu_id, expert_id = device_meta
            if rank == dist.get_rank():
                self.expert_dispatcher.enqueue_expert(
                    layer_id, expert_id, gpu_id, False, int(phase)
                )
            else:
                future = rpc.rpc_async(
                    f"worker_{rank}",
                    _call_expert_dispatcher,
                    args=(
                        "enqueue_expert",
                        layer_id,
                        expert_id,
                        gpu_id,
                        True,
                        int(phase),
                    ),
                )
                futures.append(future)

        # wait for all futures
        for future in futures:
            future.wait()

        result_list = []
        for rank in visited_ranks:
            if rank != dist.get_rank():
                result = rpc.rpc_sync(
                    f"worker_{rank}",
                    _call_expert_dispatcher,
                    args=("wait_expert",),
                )
                result_list += result
            else:
                result = self.expert_dispatcher.wait_expert()
                result_list += result

        return result_list


# Alias for backward compatibility
ExpertExecutor = DistributedExpertExecutor
