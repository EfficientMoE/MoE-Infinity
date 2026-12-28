// Copyright (c) EfficientMoE.
// SPDX-License-Identifier: Apache-2.0

// EfficientMoE Team

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <optional>
#include "parallel/expert_dispatcher.h"
#include "prefetch/archer_prefetch_handle.h"
#include "model/moe.h"
#include "kernel/ops.h"
#include "kernel/fp8_moe/fp8_moe.h"
#include "kernel/grouped_moe_decode_pro6000.h"
#include "kernel/accum_slots.h"
#include "kernel/fused_moe_mlp.h"
#include "kernel/grouped_moe_prefill.h"

void BindTensorStoreSurface(py::class_<ArcherPrefetchHandle>& cls);

// Makes the device of `t` current for the call and provides that device's
// current stream. The bindings below used to pass
// `at::cuda::getCurrentCUDAStream().stream()` straight to the kernel, i.e. the
// stream of whatever device the calling thread happened to have current, which
// is the wrong stream (or the NULL stream of the wrong device) when the tensors
// live on another GPU.
struct TensorDeviceStream {
  explicit TensorDeviceStream(const at::Tensor& t) {
    if (t.is_cuda()) {
      guard.set_device(t.device());
      stream = at::cuda::getCurrentCUDAStream(t.get_device()).stream();
    } else {
      stream = at::cuda::getCurrentCUDAStream().stream();
    }
  }
  c10::cuda::OptionalCUDAGuard guard;
  cudaStream_t stream = nullptr;
};

// Test/benchmark-only handle that runs the production MoEMLP::forward on
// caller-provided weights, bypassing the tensor store and dispatcher. Staging
// buffers live for the process lifetime (as in ExpertDispatcher), so reuse one
// instance per expert shape.
struct MoEMLPForTest {
  MoEMLPForTest(int dtype, int expert_type)
      : module(std::make_unique<MoEMLP>(dtype, expert_type)) {}

  torch::Tensor Forward(torch::Tensor hidden_states,
                        const std::vector<torch::Tensor>& params) {
    py::gil_scoped_release release;
    TensorDeviceStream ds(hidden_states);
    module->SetTensors(params);
    return module->forward(hidden_states, ds.stream);
  }

  std::unique_ptr<MoEMLP> module;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<MoEMLPForTest>(m, "_moe_mlp_for_test")
      .def(py::init<int, int>(), py::arg("dtype"), py::arg("expert_type"))
      .def("forward", &MoEMLPForTest::Forward, py::arg("hidden_states"),
           py::arg("params"));

  m.def("init_moe_layer", InitMoELayer,
        "Initialize the MoE layer with the specified parameters.");
  m.def("topk_softmax", TopKSoftmax,
        "Perform top-k softmax operation on the MoE layer.");
  m.def("eviction_policy_names", &EvictionPolicyNames,
        "Expert-cache eviction policies accepted besides \"legacy\".");

  py::class_<PrefetchAdmission>(m, "prefetch_admission")
      .def_readonly("accepted_tensor_ids",
                    &PrefetchAdmission::accepted_tensor_ids)
      .def_readonly("accepted_bytes", &PrefetchAdmission::accepted_bytes)
      .def_readonly("rejected_bytes", &PrefetchAdmission::rejected_bytes)
      .def_readonly("inflight_bytes", &PrefetchAdmission::inflight_bytes);

  py::class_<PrefetchSample>(m, "prefetch_sample")
      .def_readonly("generation", &PrefetchSample::generation)
      .def_readonly("layer_id", &PrefetchSample::layer_id)
      .def_readonly("tensor_id", &PrefetchSample::tensor_id)
      .def_readonly("bytes", &PrefetchSample::bytes)
      .def_readonly("queue_wait_ns", &PrefetchSample::queue_wait_ns)
      .def_readonly("transfer_ns", &PrefetchSample::transfer_ns)
      .def_readonly("source_device", &PrefetchSample::source_device)
      .def_readonly("outcome", &PrefetchSample::outcome);

  py::class_<ArcherPrefetchHandle> prefetch_handle_cls(m, "prefetch_handle");
  BindTensorStoreSurface(prefetch_handle_cls);
  prefetch_handle_cls.def(py::init<const std::string&, const double>())
      .def("set_tensor_device",
           (void(ArcherPrefetchHandle::*)(torch::Tensor&, torch::Device)) &
               ArcherPrefetchHandle::SetTensorDevice)
      // .def("begin", (void (ArcherPrefetchHandle::*)(torch::nn::Module&))
      // &ArcherPrefetchHandle::AcquireTensor) .def("end", (void
      // (ArcherPrefetchHandle::*)(torch::nn::Module&))
      // &ArcherPrefetchHandle::ReleaseTensor)
      .def("begin", (void(ArcherPrefetchHandle::*)(
                        std::uint64_t&, torch::Tensor&, std::uint32_t)) &
                        ArcherPrefetchHandle::AcquireTensor)
      .def("end", (void(ArcherPrefetchHandle::*)(std::uint64_t&, torch::Tensor&,
                                                 std::uint32_t)) &
                      ArcherPrefetchHandle::ReleaseTensor)
      // .def("begin",
      //      (void (ArcherPrefetchHandle::*)(torch::Tensor&, const
      //      std::uint32_t)) &
      //          ArcherPrefetchHandle::AcquireTensor)
      // .def("end",
      //      (void (ArcherPrefetchHandle::*)(torch::Tensor&, const
      //      std::uint32_t)) &
      //          ArcherPrefetchHandle::ReleaseTensor)
      //    .def("get_trace",
      //    (torch::Tensor(ArcherPrefetchHandle::*)()) &
      //    ArcherPrefetchHandle::GetTrace)
      .def("get_hit_rate", (torch::Tensor(ArcherPrefetchHandle::*)()) &
                               ArcherPrefetchHandle::GetHitRate)
      .def("get_expert_occupancy_bytes",
           &ArcherPrefetchHandle::GetExpertOccupancyBytes)
      .def("get_resident_expert_count",
           &ArcherPrefetchHandle::GetResidentExpertCount)
      .def("get_wasted_prefetch_bytes",
           &ArcherPrefetchHandle::GetWastedPrefetchBytes)
      .def("get_expert_h2d_bytes_total",
           &ArcherPrefetchHandle::GetExpertH2DBytesTotal)
      .def("reset_expert_transfer_stats",
           &ArcherPrefetchHandle::ResetExpertTransferStats)
      .def("set_trace", (void(ArcherPrefetchHandle::*)(const torch::Tensor&)) &
                            ArcherPrefetchHandle::SetTrace)
      //    .def("trace_request",
      //         (void(ArcherPrefetchHandle::*)(const std::uint64_t, const
      //         std::uint32_t)) &
      //             ArcherPrefetchHandle::TraceRequest)
      .def("set_topology",
           (void(ArcherPrefetchHandle::*)(
               const std::vector<std::tuple<
                   std::string, std::vector<std::vector<TensorID>>>>&)) &
               ArcherPrefetchHandle::SetTopology)
      .def("set_topology_v2",
           (void(ArcherPrefetchHandle::*)(
               const std::vector<std::tuple<std::string, bool,
                                            std::vector<std::vector<TensorID>>,
                                            std::vector<std::uint64_t>>>&)) &
               ArcherPrefetchHandle::SetTopologyV2)
      .def("get_topology_snapshot", &ArcherPrefetchHandle::GetTopologySnapshot)
      .def("get_expert_policy_stats",
           &ArcherPrefetchHandle::GetExpertPolicyStats)
      .def("get_policy_stats", &ArcherPrefetchHandle::GetExpertPolicyStats)
      .def("get_residency_manager_id",
           &ArcherPrefetchHandle::GetResidencyManagerId)
      .def("configure_residency_manager",
           &ArcherPrefetchHandle::ConfigureResidencyManager)
      .def("set_adaptive_hbm_budget_bytes",
           &ArcherPrefetchHandle::SetAdaptiveHbmBudgetBytes)
      .def("prefetch_expert_variants",
           &ArcherPrefetchHandle::PrefetchExpertVariants, py::arg("keys"),
           py::arg("priority") = kBackgroundPrefetchPriority,
           py::arg("phase") = "mixed")
      .def("is_tensor_on_device",
           (bool(ArcherPrefetchHandle::*)(const torch::Tensor&) const) &
               ArcherPrefetchHandle::IsTensorOnDevice)
      .def("is_tensor_on_device",
           (bool(ArcherPrefetchHandle::*)(const std::uint32_t) const) &
               ArcherPrefetchHandle::IsTensorOnDevice)
      .def("get_node_default_device",
           &ArcherPrefetchHandle::GetNodeDefaultDevice)
      .def("get_node_device", &ArcherPrefetchHandle::GetNodeDevice)
      .def("prefetch_tensors", &ArcherPrefetchHandle::EnqueuePrefetchTensors,
           py::arg("tensor_ids"), py::arg("priority") = kRouteAheadPriority,
           py::arg("phase") = static_cast<int>(ExpertPhase::MIXED))
      .def("schedule_prefetch_tensors",
           &ArcherPrefetchHandle::SchedulePrefetchTensors,
           py::arg("tensor_ids"), py::arg("priority"), py::arg("generation"),
           py::arg("layer_id"), py::arg("max_inflight_bytes"))
      .def("cancel_prefetch_generation",
           &ArcherPrefetchHandle::CancelPrefetchGeneration,
           py::arg("generation"), py::arg("layer_id"),
           py::arg("keep_tensor_ids"))
      .def("drain_prefetch_samples",
           &ArcherPrefetchHandle::DrainPrefetchSamples)
      .def("get_inflight_prefetch_bytes",
           &ArcherPrefetchHandle::GetInflightPrefetchBytes)
      .def("replace_cache_candidates",
           &ArcherPrefetchHandle::ReplaceCacheCandidates)
      .def("enqueue_prefetch", &ArcherPrefetchHandle::EnqueuePrefetch)
      .def("fetch_tensors", &ArcherPrefetchHandle::FetchTensors)
      .def("clean_up_resources", &ArcherPrefetchHandle::CleanUpResources)
      .def("resize_expert_cache", &ArcherPrefetchHandle::ResizeExpertCache,
           py::arg("device_id"), py::arg("target_bytes"))
      .def("get_expert_cache_limit", &ArcherPrefetchHandle::GetExpertCacheLimit,
           py::arg("device_id"))
      .def("begin_memory_resize", &ArcherPrefetchHandle::BeginMemoryResize,
           py::arg("device_id"), py::arg("timeout_ms"))
      .def("end_memory_resize", &ArcherPrefetchHandle::EndMemoryResize,
           py::arg("token"))
      .def("configure_phase_policy",
           &ArcherPrefetchHandle::ConfigureExpertPolicy, py::arg("enabled"),
           py::arg("prefill_admission"), py::arg("decode_admission"),
           py::arg("prefill_weight"), py::arg("decode_weight"),
           py::arg("starvation_limit"))
      .def("configure_eviction_policy",
           &ArcherPrefetchHandle::ConfigureEvictionPolicy, py::arg("name"),
           py::arg("num_layers") = 0, py::arg("lcnu_alpha") = 0.3,
           py::arg("lcnu_beta") = 0.5, py::arg("lcnu_prior") = 1.0 / 16)
      .def("get_eviction_policy", &ArcherPrefetchHandle::GetEvictionPolicy)
      .def("get_expert_policy_stats",
           &ArcherPrefetchHandle::GetExpertPolicyStats)
      .def("reset_cache", &ArcherPrefetchHandle::ResetCache);
  //    .def("set_node_cache_priority",
  //    &ArcherPrefetchHandle::SetNodeCachePriority);

  m.def("silu_and_mul", &silu_and_mul, "Fused SiLU(gate) * up");
  m.def(
      "fp8_moe_ffn_sm120_pro6000_into",
      [](const torch::Tensor& hidden, const torch::Tensor& gate_w,
         const torch::Tensor& gate_s, const torch::Tensor& up_w,
         const torch::Tensor& up_s, const torch::Tensor& down_w,
         const torch::Tensor& down_s, torch::Tensor output) {
        TensorDeviceStream ds(hidden);
        fused_fp8_moe_ffn_sm120_pro6000_into(hidden, gate_w, gate_s, up_w, up_s,
                                             down_w, down_s, output, ds.stream);
      },
      "Native FP8 (e4m3, 128x128 block-scaled) SwiGLU expert into output "
      "(RTX PRO 6000 / sm_120 only)");
  m.def("fp8_moe_sm120_pro6000_supported", &fp8_moe_sm120_pro6000_supported,
        py::arg("hidden"), py::arg("inter"), py::arg("device") = -1,
        "Whether the sm120 / RTX PRO 6000 FP8 expert kernels run on device");
  m.def(
      "grouped_moe_decode_pro6000",
      [](const torch::Tensor& hidden, const torch::Tensor& router_mask,
         const torch::Tensor& router_weight, const torch::Tensor& expert_table,
         int64_t inter, int64_t kcap, torch::Tensor out, bool zero_out,
         std::optional<torch::Tensor> slots,
         std::optional<torch::Tensor> slot_rank, int64_t slot_count) {
        TensorDeviceStream ds(hidden);
        grouped_moe_decode_pro6000(
            hidden, router_mask, router_weight, expert_table, inter, kcap, out,
            zero_out, ds.stream, slots.value_or(torch::Tensor()),
            slot_rank.value_or(torch::Tensor()), slot_count);
      },
      py::arg("hidden"), py::arg("router_mask"), py::arg("router_weight"),
      py::arg("expert_table"), py::arg("inter"), py::arg("kcap"),
      py::arg("out"), py::arg("zero_out") = false,
      py::arg("slots") = py::none(), py::arg("slot_rank") = py::none(),
      py::arg("slot_count") = 0,
      "Grouped decode MoE layer: out += sum_e w[:, e] * FFN_e(hidden) over "
      "the experts in expert_table (int64 [n, 4]: gate*, up*, down*, id).");
  m.def(
      "accum_slots_prepare",
      [](const torch::Tensor& router_mask, torch::Tensor slots,
         torch::Tensor slot_index, int64_t slot_count,
         std::optional<torch::Tensor> overflow_counter) {
        TensorDeviceStream ds(router_mask);
        accum_slots_prepare(router_mask, slots, slot_index, slot_count,
                            overflow_counter.value_or(torch::Tensor()),
                            ds.stream);
      },
      py::arg("router_mask"), py::arg("slots"), py::arg("slot_index"),
      py::arg("slot_count"), py::arg("overflow_counter") = py::none(),
      "Deterministic accumulation: rank table, overflow counter and zero fill "
      "of the slot buffer (see kernel/accum_slots.h).");
  m.def(
      "accum_slot_store",
      [](const torch::Tensor& output, const torch::Tensor& token_indices,
         int64_t expert, const torch::Tensor& router_weight,
         const torch::Tensor& slot_index, torch::Tensor slots,
         int64_t slot_count) {
        TensorDeviceStream ds(output);
        accum_slot_store(output, token_indices, expert, router_weight,
                         slot_index, slots, slot_count, ds.stream);
      },
      py::arg("output"), py::arg("token_indices"), py::arg("expert"),
      py::arg("router_weight"), py::arg("slot_index"), py::arg("slots"),
      py::arg("slot_count"),
      "Store float(output) * router_weight[t, expert] into the expert's "
      "slots.");
  m.def(
      "accum_slots_reduce",
      [](const torch::Tensor& slots, int64_t slot_count, bool has_dump_row,
         torch::Tensor out) {
        TensorDeviceStream ds(slots);
        accum_slots_reduce(slots, slot_count, has_dump_row, out, ds.stream);
      },
      py::arg("slots"), py::arg("slot_count"), py::arg("has_dump_row"),
      py::arg("out"), "Fixed-order sum of the slots into out (overwrites it).");
  m.def(
      "fused_moe_ffn_into",
      [](torch::Tensor hidden, torch::Tensor gate_proj, torch::Tensor up_proj,
         torch::Tensor down_proj, torch::Tensor gate_buf,
         torch::Tensor fused_buf, torch::Tensor output, py::object stream,
         int activation, float alpha, float limit) {
        TORCH_CHECK(
            activation >= static_cast<int>(MoEActivationKind::kSiLU) &&
                activation <= static_cast<int>(MoEActivationKind::kSwiGLUOAI),
            "fused_moe_ffn_into: unknown activation kind ", activation);
        TensorDeviceStream ds(hidden);
        cudaStream_t cuda_stream =
            stream.is_none()
                ? ds.stream
                : reinterpret_cast<cudaStream_t>(
                      py::hasattr(stream, "cuda_stream")
                          ? stream.attr("cuda_stream").cast<std::intptr_t>()
                          : stream.cast<std::intptr_t>());
        MoEActivation act{static_cast<MoEActivationKind>(activation), alpha,
                          limit};
        fused_moe_ffn_into(hidden, gate_proj, up_proj, down_proj, gate_buf,
                           fused_buf, output, act, cuda_stream);
      },
      "CUTLASS expert FFN: output = act(x @ gate^T, x @ up^T) @ down^T",
      py::arg("hidden"), py::arg("gate_proj"), py::arg("up_proj"),
      py::arg("down_proj"), py::arg("gate_buf"), py::arg("fused_buf"),
      py::arg("output"), py::arg("stream") = py::none(),
      py::arg("activation") = 0, py::arg("alpha") = 1.0f,
      py::arg("limit") = 0.0f);
  m.def("gelu_and_mul", &gelu_and_mul, "Fused GeLU(gate) * up");
  m.def("gelu_tanh_and_mul", &gelu_tanh_and_mul, "Fused GeLU-tanh(gate) * up");
  m.def("fatrelu_and_mul", &fatrelu_and_mul, "Fused FatReLU(gate) * up");
  m.def(
      "fused_moe_ffn_pro6000",
      [](torch::Tensor hidden, torch::Tensor gate_proj, torch::Tensor up_proj,
         torch::Tensor down_proj, torch::Tensor fused_buf, torch::Tensor output,
         int dual_cfg, int dual_splits, int down_cfg, int down_splits) {
        TensorDeviceStream ds(hidden);
        fused_moe_ffn_pro6000(hidden, gate_proj, up_proj, down_proj, fused_buf,
                              output, ds.stream, dual_cfg, dual_splits,
                              down_cfg, down_splits);
      },
      "fused_moe_ffn_into with an explicit tile config per GEMM (tests)");
  m.def(
      "grouped_moe_prefill",
      [](const torch::Tensor& hidden, const torch::Tensor& router_mask,
         const torch::Tensor& router_weight, const torch::Tensor& expert_table,
         int64_t inter, int64_t kcap, torch::Tensor out, bool zero_out,
         int dual_cfg, int down_cfg, int combine) {
        TensorDeviceStream ds(hidden);
        grouped_moe_prefill_cfg(hidden, router_mask, router_weight,
                                expert_table, inter, kcap, out, zero_out,
                                dual_cfg, down_cfg, combine, ds.stream);
      },
      py::arg("hidden"), py::arg("router_mask"), py::arg("router_weight"),
      py::arg("expert_table"), py::arg("inter"), py::arg("kcap"),
      py::arg("out"), py::arg("zero_out") = false, py::arg("dual_cfg") = -1,
      py::arg("down_cfg") = -1, py::arg("combine") = -1,
      "Grouped prefill MoE layer: out += sum_e w[:, e] * FFN_e(hidden) over "
      "the experts in expert_table (int64 [n, 4]: gate*, up*, down*, id); "
      "same interface as grouped_moe_decode.");
  m.def(
      "fused_moe_ffn_into_generic",
      [](torch::Tensor hidden, torch::Tensor gate_proj, torch::Tensor up_proj,
         torch::Tensor down_proj, torch::Tensor gate_buf,
         torch::Tensor fused_buf, torch::Tensor output) {
        TensorDeviceStream ds(hidden);
        fused_moe_ffn_into_generic(hidden, gate_proj, up_proj, down_proj,
                                   gate_buf, fused_buf, output, ds.stream);
      },
      "fused_moe_ffn_into's fallback on non-RTX PRO 6000 GPUs (tests)");
  m.def(
      "grouped_moe_prefill_per_expert",
      [](const torch::Tensor& hidden, const torch::Tensor& router_mask,
         const torch::Tensor& router_weight, const torch::Tensor& expert_table,
         int64_t inter, torch::Tensor out, bool zero_out) {
        TensorDeviceStream ds(hidden);
        grouped_moe_prefill_per_expert(hidden, router_mask, router_weight,
                                       expert_table, inter, out, zero_out,
                                       ds.stream);
      },
      "grouped_moe_prefill's fallback on non-RTX PRO 6000 GPUs (tests)");
  m.def("fused_moe_ffn_pro6000_enabled", &fused_moe_ffn_pro6000_enabled,
        py::arg("device"),
        "True if fused_moe_ffn_into runs the RTX PRO 6000 path on device");
  m.def("grouped_moe_prefill_pro6000_enabled",
        &grouped_moe_prefill_pro6000_enabled, py::arg("device"),
        "True if grouped_moe_prefill runs the grouped RTX PRO 6000 kernels");
  m.def("fused_moe_ffn_tile_shapes", &fused_moe_ffn_tile_shapes,
        "Threadblock (M, N, K) of every (gate/up, down) config");
  m.def("fused_moe_ffn_num_configs", &fused_moe_ffn_num_configs,
        "(gate/up configs, down configs) of fused_moe_ffn_pro6000");

  py::class_<ExpertDispatcher::ResizeToken>(m, "expert_resize_token")
      .def_readonly("id", &ExpertDispatcher::ResizeToken::id)
      .def_readonly("device_id", &ExpertDispatcher::ResizeToken::device_id)
      .def_readonly("ready", &ExpertDispatcher::ResizeToken::ready)
      .def_readonly("reason", &ExpertDispatcher::ResizeToken::reason);
  py::class_<ExpertComputeSample>(m, "expert_compute_sample")
      .def_readonly("invocation_id", &ExpertComputeSample::invocation_id)
      .def_readonly("layer_id", &ExpertComputeSample::layer_id)
      .def_readonly("expert_id", &ExpertComputeSample::expert_id)
      .def_readonly("gpu_id", &ExpertComputeSample::gpu_id)
      .def_readonly("kernel_start_offset_ns",
                    &ExpertComputeSample::kernel_start_offset_ns)
      .def_readonly("kernel_end_offset_ns",
                    &ExpertComputeSample::kernel_end_offset_ns)
      .def_readonly("kernel_duration_ns",
                    &ExpertComputeSample::kernel_duration_ns)
      .def_readonly("forward_return_host_ns",
                    &ExpertComputeSample::forward_return_host_ns)
      .def_readonly("output_complete_host_ns",
                    &ExpertComputeSample::output_complete_host_ns)
      .def_readonly("output_delay_ns", &ExpertComputeSample::output_delay_ns);

  py::class_<ExpertDispatcher>(m, "expert_dispatcher")
      .def(py::init<int, int, int, int, int>())
      .def("register_expert", &ExpertDispatcher::RegisterExpert)
      .def("enqueue_expert", &ExpertDispatcher::EnqueueExpert,
           py::arg("layer_idx"), py::arg("expert_idx"), py::arg("gpu_id") = -1,
           py::arg("remote") = false,
           py::arg("phase") = static_cast<int>(ExpertPhase::MIXED))
      .def("resident_on_gpu", &ExpertDispatcher::ResidentOnGpu,
           py::arg("layer_idx"))
      .def("set_gptoss_mxfp4_pro6000", &ExpertDispatcher::SetGptOssMxfp4Pro6000,
           py::arg("enabled"))
      .def("set_expert_drop_policy", &ExpertDispatcher::SetExpertDropPolicy,
           py::arg("enabled"), py::arg("min_k"), py::arg("mass_budget"),
           py::arg("flatness_floor"), py::arg("head_budget") = 0.0,
           py::arg("adaptive_slope") = 0.0, py::arg("adaptive_miss0") = 0)
      .def("get_fused_drop_stats",
           [](const ExpertDispatcher& dispatcher) {
             py::dict result;
             for (const auto& stat : dispatcher.GetFusedDropStats())
               result[py::str(stat.first)] = stat.second;
             py::dict by_layer;
             for (const auto& stat : dispatcher.GetFusedDropStatsByLayer())
               by_layer[py::int_(stat.first)] = stat.second;
             result["drops_by_layer"] = by_layer;
             return result;
           })
      .def("take_last_routed_experts", &ExpertDispatcher::TakeLastRoutedExperts)
      .def("dump_expert_drop_trace", &ExpertDispatcher::DumpExpertDropTrace,
           py::arg("path") = std::string())
      .def("set_inputs", &ExpertDispatcher::SetInputs)
      .def("set_inputs_with_invocation",
           &ExpertDispatcher::SetInputsWithInvocation)
      .def("set_overlap_compute_timing_enabled",
           &ExpertDispatcher::SetOverlapComputeTimingEnabled)
      .def("drain_compute_samples", &ExpertDispatcher::DrainComputeSamples)
      .def("set_expected_queue", &ExpertDispatcher::SetExpectedQueue)
      // Release the GIL while blocked: a worker that drops the last C++
      // reference to a Python-owned tensor needs it to finish the layer.
      .def("wait_expert", &ExpertDispatcher::WaitHiddenStates,
           py::call_guard<py::gil_scoped_release>())
      .def("dispatch_experts", &ExpertDispatcher::DispatchExperts,
           py::arg("layer_idx"), py::arg("active_flags_host") = py::none())
      .def("take_last_active_experts", &ExpertDispatcher::TakeLastActiveExperts)
      .def("get_routing_stats", &ExpertDispatcher::GetRoutingStats)
      .def("set_grouped_decode", &ExpertDispatcher::SetGroupedDecode,
           py::arg("enabled"), py::arg("top_k") = 0,
           py::arg("activation_kind") = 0)
      .def("set_deterministic_accum", &ExpertDispatcher::SetDeterministicAccum,
           py::arg("enabled"), py::arg("budget_bytes") = -1)
      .def("_set_dispatch_fault_for_test",
           &ExpertDispatcher::SetDispatchFaultForTest)
      .def("_fail_dispatch_for_test", &ExpertDispatcher::FailDispatchForTest)
      .def("_close_retirement_queue_for_test",
           &ExpertDispatcher::CloseRetirementQueueForTest)
      .def("_set_enqueue_cas_deadline_ms_for_test",
           &ExpertDispatcher::SetEnqueueCasDeadlineMsForTest)
      .def("_stick_expert_for_test", &ExpertDispatcher::StickExpertForTest)
      .def("_expert_exec_state_for_test",
           &ExpertDispatcher::ExpertExecStateForTest)
      .def("notify_fetch_start", &ExpertDispatcher::NotifyFetchStart)
      .def("clear_expert_cache_counts",
           &ExpertDispatcher::ClearExpertCacheCounts)
      .def("get_cache_occupancy_bytes",
           (std::int64_t(ExpertDispatcher::*)()) &
               ExpertDispatcher::GetCacheOccupancyBytes)
      .def("get_cache_occupancy_bytes",
           (std::int64_t(ExpertDispatcher::*)(int)) &
               ExpertDispatcher::GetCacheOccupancyBytes,
           py::arg("device_id"))
      .def("get_cache_hit_rate", &ExpertDispatcher::GetCacheHitRate)
      .def("begin_memory_resize", &ExpertDispatcher::BeginMemoryResize,
           py::arg("device_id"), py::arg("timeout_ms"))
      .def("end_memory_resize", &ExpertDispatcher::EndMemoryResize,
           py::arg("token"))
      .def("set_cache_limit", &ExpertDispatcher::SetCacheLimit,
           py::arg("device_id"), py::arg("target_bytes"), py::arg("token"))
      .def("register_expert_variant", &ExpertDispatcher::RegisterExpertVariant)
      .def("set_precision_targets", &ExpertDispatcher::SetPrecisionTargets,
           py::arg("targets"), py::arg("epoch"))
      .def("set_adaptive_hbm_budget_bytes",
           &ExpertDispatcher::SetAdaptiveHbmBudgetBytes)
      .def("get_precision_metrics",
           [](const ExpertDispatcher& dispatcher) {
             py::dict result;
             const auto metrics = dispatcher.GetPrecisionMetrics();
             for (const auto& metric : metrics)
               result[py::str(metric.first)] = metric.second;
             result["active_format"] = dispatcher.GetActiveFormat();
             py::dict fallback_counts;
             auto failed = metrics.find("transition_failed");
             fallback_counts["transition_failed"] =
                 failed == metrics.end() ? 0 : failed->second;
             result["fallback_counts"] = fallback_counts;
             py::dict leases_by_kind;
             for (const char* kind : {"demand", "prefetch", "transfer",
                                      "execution", "transition"}) {
               const auto found = metrics.find(std::string("leases_") + kind);
               leases_by_kind[kind] =
                   found == metrics.end() ? 0 : found->second;
             }
             result["leases_by_kind"] = leases_by_kind;
             static const char* formats[] = {"bf16",
                                             "fp8_e4m3_block128",
                                             "marlin_int4_group128",
                                             "gpt_oss_mxfp4",
                                             "glm_fp8_block128",
                                             "deepseek_v4_fp4",
                                             "gptq",
                                             "awq"};
             py::list entries;
             py::dict by_format;
             for (const char* format : formats) {
               py::dict aggregate;
               aggregate["resident_generations"] = 0;
               aggregate["resident_bytes"] = 0;
               by_format[format] = aggregate;
             }
             for (const auto& row : dispatcher.GetResidentGenerationEntries()) {
               const auto format_index = std::get<1>(row);
               py::dict item;
               item["logical_expert_key"] = std::get<0>(row);
               item["format"] = formats[format_index];
               item["generation"] = std::get<2>(row);
               item["payload_bytes"] = std::get<3>(row);
               item["aligned_bytes"] = std::get<4>(row);
               item["state"] = std::get<5>(row) == 1 ? "active" : "retiring";
               entries.append(item);
               auto aggregate =
                   by_format[formats[format_index]].cast<py::dict>();
               aggregate["resident_generations"] =
                   aggregate["resident_generations"].cast<std::int64_t>() + 1;
               aggregate["resident_bytes"] =
                   aggregate["resident_bytes"].cast<std::int64_t>() +
                   std::get<4>(row);
             }
             result["resident_generation_entries"] = entries;
             result["by_format"] = by_format;
             return result;
           })
      .def("get_policy_stats", &ExpertDispatcher::GetPrecisionMetrics)
      .def("get_residency_manager_id", &ExpertDispatcher::GetResidencyManagerId)
      .def("configure_residency_manager",
           &ExpertDispatcher::ConfigureResidencyManager)
#ifdef MOE_INFINITY_TESTING
      .def("inject_transition_failure_once_for_test",
           &ExpertDispatcher::InjectTransitionFailureOnceForTest)
#endif
      .def("set_scales", &ExpertDispatcher::SetScales,
           "Store fp8 block scales for dequant-on-copy (fp8-in-store path)")
      .def("set_fp8_sm120_pro6000_experts",
           &ExpertDispatcher::SetFp8Sm120Pro6000Experts, py::arg("allowed"),
           "Allow the sm120 / RTX PRO 6000 native FP8 expert kernels")
      .def("set_expert_activation", &ExpertDispatcher::SetExpertActivation,
           py::arg("kind"), py::arg("alpha") = 1.0f, py::arg("limit") = 0.0f,
           "Set the routed-expert gated activation (0=silu, 1=clamped_silu, "
           "2=swiglu_oai); call before the first dispatch");
}
