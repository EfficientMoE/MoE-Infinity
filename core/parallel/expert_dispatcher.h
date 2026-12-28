// Copyright (c) EfficientMoE.
// SPDX-License-Identifier: Apache-2.0

// EfficientMoE Team

#pragma once

#include <cuda_runtime_api.h>
#include <torch/extension.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef NVTX_DISABLE
  #include <nvtx3/nvtx3.hpp>
#endif

#include "common/sync.h"
#include "base/noncopyable.h"
#include "base/thread.h"
#include "utils/threadsafe_queue.h"
#include "memory/event_pool.h"
#include "expert_drop_select.h"
#include "expert_module.h"
#include "prefetch/expert_residency.h"

enum MUTEX_TYPE {
  INPUT_MUTEX = 0,
  OUTPUT_MUTEX = 1,
  EXEC_MUTEX = 2,
  PENDING_MUTEX = 3
};

struct CUevent_st;
using cudaEvent_t = CUevent_st*;

struct ExpertComputeSample {
  std::uint64_t invocation_id = 0;
  int layer_id = -1;
  int expert_id = -1;
  int gpu_id = -1;
  std::int64_t kernel_start_offset_ns = 0;
  std::int64_t kernel_end_offset_ns = 0;
  std::int64_t kernel_duration_ns = 0;
  std::int64_t forward_return_host_ns = 0;
  std::int64_t output_complete_host_ns = 0;
  std::int64_t output_delay_ns = 0;
};

struct GroupedExecBatch;

class ExpertDispatcher : public base::noncopyable {
 public:
  typedef struct {
    int layer_idx = -1;
    int expert_idx = -1;
    int gpu_id = -1;
    bool remote = false;
    bool wait_for_prefetch = false;
    ExpertPhase phase = ExpertPhase::MIXED;
    std::uint64_t invocation_id = 0;
    // Stamp the creating generation so late workers cannot underflow a failed
    // generation's pending count.
    std::uint64_t generation = 0;
    // Input metadata stamped in Enqueue before the item enters the fetch queue
    // (RouteFunc holds the input lifetime lock through Enqueue). Fetch workers
    // use only these fields and never read hidden_states_, so an item picked up
    // after a failed dispatch was retried still describes its own generation.
    std::int64_t batch_size = 0;
    torch::ScalarType out_dtype = torch::kFloat32;
    torch::Device input_device = torch::Device(torch::kCPU);
    bool cache_slot_reserved = false;
    bool cache_key_inserted = false;
    // Set by Enqueue once this call owns the node's IDLE -> FETCHING claim.
    // A call that did not claim (CAS deadline, queued behind a prefetch, an
    // exception before the claim) must not be "restored" to IDLE by a failure
    // of the dispatch: the node belongs to someone else (a pending retirement
    // or the prefetcher) and publishing IDLE would free it under them.
    bool claimed = false;
  } CallArgs;
  typedef struct {
    torch::Tensor hidden_states =
        torch::empty({0});  // shallow copy, real tensor in python code
    ExpertNodePtr expert_node = nullptr;
    int out_gpu_id = -1;
    torch::ScalarType out_dtype = torch::kFloat32;
    bool evict = false;
    bool hit = false;
    bool managed_transient = false;
    std::uint64_t residency_lease = 0;
    cudaEvent_t transfer_event = nullptr;
    std::uint64_t invocation_id = 0;
    std::uint64_t generation = 0;
    bool cache_slot_reserved = false;
    bool cache_key_inserted = false;
    bool pending_counted_down = false;
    std::uint64_t execution_lease_id = 0;
    ResidencyVariantKey execution_key;
    // Set on the single exec item that runs a whole group of resident experts
    // with the grouped decode kernels (expert_node is then nullptr).
    std::shared_ptr<GroupedExecBatch> group;
  } ExecArgs;
  typedef std::tuple<torch::Tensor, int, int, int> CallResult;

  struct ResizeToken {
    std::uint64_t id = 0;
    int device_id = -1;
    bool ready = false;
    std::string reason;
  };

  typedef struct {
    int layer_idx = -1;
    torch::Tensor active_flags_host;
    // Staged only when the fused expert-drop policy is enabled: pinned host
    // copies of router_mask_ (bool [tokens, E]) and router_weight_ (float32
    // [tokens, E]) landed by the same stream as active_flags_host.
    torch::Tensor router_mask_host;
    torch::Tensor router_weight_host;
    std::uint64_t generation = 0;
  } RouteArgs;

  typedef struct {
    ExpertDispatcher* dispatcher = nullptr;
    RouteArgs route;
  } RouteCallbackArgs;

  enum class DispatchFaultPoint : int {
    NONE = 0,
    ROUTE_CALLBACK = 1,
    ROUTE_WORKER = 2,
    FETCH_WORKER = 3,
    EXEC_WORKER = 4,
    OUTPUT = 5,
    COMPLETION_EVENT_RECORD = 6,
    RETIREMENT_CALLBACK_LAUNCH = 7,
    SUBMISSION = 8,
    RETIREMENT_EVENT_QUERY = 9,
  };

  typedef struct {
    ExpertNodePtr expert_node = nullptr;
    int gpu_id = -1;
    bool cache_slot_reserved = false;
    bool cache_key_inserted = false;
    bool overload_owned = false;
  } FailureContext;

  struct ExpertRetireArgs {
    ExpertDispatcher* dispatcher = nullptr;
    ExpertNodePtr expert_node = nullptr;
    std::uint64_t generation = 0;
    int gpu_id = -1;
    bool evict = false;
    bool managed_transient = false;
    std::uint64_t residency_lease = 0;
    std::uint64_t execution_lease_id = 0;
    ResidencyVariantKey execution_key;
    cudaEvent_t retire_event = nullptr;
    std::vector<ExpertRetireArgs> group_items;
  };

  struct CompletionEventRecord {
    cudaEvent_t event = nullptr;
    std::uint64_t generation = 0;
    int device = 0;
  };
  struct CompletionRetireItem {
    CompletionEventRecord record;
    bool caller_wait_consumed = false;
  };

 public:
  explicit ExpertDispatcher(int num_experts, int num_layers, int dtype,
                            int expert_type, int num_threads = 1);
  ~ExpertDispatcher() {
    // Let any in-flight dispatch finish routing and expert execution before
    // draining callbacks/retirement: OutputFunc enqueues retirement work, so
    // waiting for the pipeline to quiesce prevents new work from being
    // submitted against a half-destroyed dispatcher.
    {
      std::unique_lock<std::mutex> lock(pending_mutex_);
      pending_cv_.wait(lock, [&] {
        return !route_pending_.load(std::memory_order_acquire) &&
               pending_.load(std::memory_order_acquire) == 0;
      });
    }
    {
      std::unique_lock<std::mutex> lock(route_callback_mutex_);
      route_callback_cv_.wait(lock, [&] {
        return pending_route_callbacks_.load(std::memory_order_acquire) == 0;
      });
    }
    {
      std::unique_lock<std::mutex> lock(retirement_callback_mutex_);
      retirement_callback_cv_.wait(lock, [&] {
        return pending_retirement_callbacks_.load(std::memory_order_acquire) ==
               0;
      });
    }
    FlushExpertDropTrace();
    main_thread_stop_flag_.store(true, std::memory_order_release);
    for (int i = 0; i < static_cast<int>(input_queue_.size()); ++i) {
      input_queue_[i].Close();
    }
    for (int i = 0; i < static_cast<int>(exec_queue_.size()); ++i) {
      exec_queue_[i].Close();
    }
    route_queue_.Close();
    completion_retirement_queue_.Close();
    retirement_queue_.Close();
    for (int i = 0; i < static_cast<int>(cache_cv_.size()); ++i) {
      NotifyCacheWaiters(i);
    }
    pending_cv_.notify_all();
    for (auto& t : threads_) {
      if (t) {
        t->join();
      }
    }
    int dtor_previous_device = 0;
    cudaGetDevice(&dtor_previous_device);
    // Destructor-only synchronization: drain every device so no in-flight
    // kernel, stream callback, or completion event still references the
    // modules, streams, or events destroyed below.
    // One fetch stream was created per device. A fresh CUDA enumeration
    // can fail after a device error, even when workers used those devices.
    const int device_count = static_cast<int>(fetch_streams_.size());
    bool drained = device_count > 0;
    for (int device = 0; device < device_count; ++device) {
      if (cudaSetDevice(device) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) {
        drained = false;
      }
    }
    // Eviction may claim IDLE nodes immediately. Keep quarantined nodes
    // claimed unless every worker has stopped and every device has drained.
    if (drained) {
      for (auto& expert_list : experts_) {
        for (auto& expert_node : expert_list) {
          if (expert_node && expert_node->node) {
            expert_node->node->exec_state.store(NodeExecState::IDLE,
                                                std::memory_order_release);
          }
        }
      }
    }
    for (auto& record : completion_events_) {
      if (record.event != nullptr) {
        cudaSetDevice(record.device);
        cudaEventSynchronize(record.event);
        cudaEventDestroy(record.event);
        completion_events_retired_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    for (auto& record : destructor_fallback_events_) {
      if (record.event != nullptr) {
        cudaSetDevice(record.device);
        cudaEventSynchronize(record.event);
        cudaEventDestroy(record.event);
        completion_events_retired_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    // The slot buffer was record_stream'ed on the exec streams: free it while
    // they still exist (freeing records an event on each such stream).
    accum_slots_ = torch::Tensor();
    accum_slot_index_ = torch::Tensor();
    // Destroy every stream/event/module with its own device current (the
    // drain loop above leaves the last device current). Objects were created
    // under cudaSetDevice(i % device_count) in the constructor, or, for the
    // pools, under the device they are keyed by.
    for (auto& completion_pool : completion_event_pool_) {
      cudaSetDevice(completion_pool.first);
      for (auto& event : completion_pool.second) {
        cudaEventDestroy(event);
      }
    }
    for (std::size_t i = 0; i < exec_streams_.size(); ++i) {
      if (device_count > 0) cudaSetDevice(static_cast<int>(i) % device_count);
      cudaStreamDestroy(exec_streams_[i]);
    }
    for (std::size_t i = 0; i < fetch_streams_.size(); ++i) {
      cudaSetDevice(static_cast<int>(i));
      cudaStreamDestroy(fetch_streams_[i]);
    }
    for (std::size_t i = 0; i < exec_done_events_.size(); ++i) {
      if (device_count > 0) cudaSetDevice(static_cast<int>(i) % device_count);
      cudaEventDestroy(exec_done_events_[i]);
    }
    for (std::size_t d = 0; d < input_ready_events_.size(); ++d) {
      if (input_ready_events_[d] == nullptr) continue;
      cudaSetDevice(static_cast<int>(d));
      cudaEventDestroy(input_ready_events_[d]);
    }
    for (std::size_t i = 0; i < modules_.size(); ++i) {
      if (device_count > 0) cudaSetDevice(static_cast<int>(i) % device_count);
      delete modules_[i];
    }
    cudaSetDevice(dtor_previous_device);
  }

  void SetInputs(const torch::Tensor& hidden_states,
                 const torch::Tensor& router_mask,
                 const torch::Tensor& router_weight);

  std::uint64_t SetInputsWithInvocation(const torch::Tensor& hidden_states,
                                        const torch::Tensor& router_mask,
                                        const torch::Tensor& router_weight);
  void SetOverlapComputeTimingEnabled(bool enabled);
  std::vector<ExpertComputeSample> DrainComputeSamples();

  void EnqueueExpert(int layer_idx, int expert_idx, int gpu_id = -1,
                     bool remote = false,
                     int phase = static_cast<int>(ExpertPhase::MIXED));
  void NotifyFetchStart();

  void RegisterExpert(int layer_idx, int expert_idx,
                      const std::vector<std::uint32_t>& tensor_ids,
                      std::string jit_path);
  void ClearExpertCacheCounts();
  // Read-only observability accessors; neither alters routing/dispatch.
  std::int64_t GetCacheOccupancyBytes();
  std::int64_t GetCacheOccupancyBytes(int device_id);
  double GetCacheHitRate() const;
  // Per-layer GPU residency snapshot: one byte per expert (1 == on GPU, 0 ==
  // off GPU). Returns an empty vector when residency is unknown (layer_idx < 0,
  // no experts registered, or any expert lacks a node at that layer).
  std::vector<std::uint8_t> ResidentOnGpu(int layer_idx) const;

  ResizeToken BeginMemoryResize(int device_id, int timeout_ms);
  void EndMemoryResize(const ResizeToken& token);
  void SetCacheLimit(int device_id, std::int64_t target_bytes,
                     const ResizeToken& token);
  void SetExpectedQueue(int expected_pending = 0) {
    pending_.store(expected_pending);
  }

  void SetScales(const std::map<std::string, torch::Tensor>& scales);
  // Allows/denies the sm120 + RTX PRO 6000 FP8 expert kernels on every exec
  // module (decided once at setup by moe_infinity/kernel/fp8_experts.py; the
  // modules still check the hardware gate themselves).
  void SetFp8Sm120Pro6000Experts(bool allowed);
  // Gated activation of the routed experts (kind = MoEActivationKind). Must be
  // called before the first dispatch; exec workers read it without locking.
  void SetExpertActivation(int kind, float alpha, float limit);
  bool RegisterExpertVariant(
      int layer_idx, int expert_idx, const std::string& format,
      std::uint64_t generation, const std::string& execution,
      const std::vector<std::uint32_t>& tensor_ids,
      const std::vector<std::string>& tensor_roles, std::int64_t payload_bytes,
      std::int64_t aligned_bytes, std::int64_t workspace_bytes);
  bool SetPrecisionTargets(
      const std::vector<std::tuple<int, int, std::string, std::uint64_t>>&
          targets,
      std::uint64_t epoch);
  bool SetAdaptiveHbmBudgetBytes(std::int64_t bytes);
  ExpertPolicyStats GetPrecisionMetrics() const;
  std::vector<std::tuple<std::uint64_t, std::uint8_t, std::uint64_t,
                         std::int64_t, std::int64_t, std::uint8_t>>
  GetResidentGenerationEntries() const;
  std::uintptr_t GetResidencyManagerId() const;
  void ConfigureResidencyManager(bool manager_enabled,
                                 bool phase_policy_enabled);
  std::string GetActiveFormat() const;
#ifdef MOE_INFINITY_TESTING
  void InjectTransitionFailureOnceForTest(int layer_idx, int expert_idx,
                                          const std::string& format);
#endif

  std::vector<CallResult> WaitExpert() { return Wait(); }
  torch::Tensor WaitHiddenStates();

  // active_flags_host: optional pinned bool [num_experts] written by the
  // routing kernel on the current stream (moe_infinity._router). When given,
  // the mask reduction + device-to-host copy are skipped.
  void DispatchExperts(
      int layer_idx,
      c10::optional<torch::Tensor> active_flags_host = c10::nullopt);
  std::vector<int> TakeLastActiveExperts();
  std::vector<int> TakeLastRoutedExperts();
  // GPT-OSS offloaded experts: allow the RTX PRO 6000 MXFP4 kernels (set by
  // Python from hw_profile.supports(RTX_PRO_6000); each module re-checks its
  // device). Off: the previous de-quantise + matmul path.
  void SetGptOssMxfp4Pro6000(bool enabled) { gptoss_mxfp4_pro6000_ = enabled; }
  void SetExpertDropPolicy(bool enabled, int min_k, double mass_budget,
                           double flatness_floor, double head_budget = 0.0,
                           double adaptive_slope = 0.0, int adaptive_miss0 = 0);
  // Expert-drop trace tap (enabled by MOE_EXPERT_DROP_TRACE). Writes the
  // buffered pre-drop routing/residency records to `path` (or the env path
  // when empty). No-op when tracing was never enabled.
  void DumpExpertDropTrace(const std::string& path = std::string());
  std::map<std::string, std::int64_t> GetFusedDropStats() const;
  std::map<int, std::int64_t> GetFusedDropStatsByLayer() const;
  std::map<std::string, std::int64_t> GetRoutingStats() const;
  // Grouped decode path (#306): resident experts of a layer run as one group
  // (two kernel launches) when the batch has <= kGroupedMoePro6000MaxTokens
  // tokens. RTX PRO 6000 only (Gate::kRtxPro6000); other devices keep
  // per-expert execution. MOE_GROUPED_DECODE=0 disables it at construction.
  // top_k bounds the routed experts per token and sizes the activation
  // workspace (0 = num_experts). activation_kind follows MoEActivationKind
  // (0 = SiLU, 1 = clamped SiLU, 2 = SwiGLU-OAI, < 0 = unknown); the grouped
  // kernels implement SiLU only, so any other kind keeps per-expert execution.
  void SetGroupedDecode(bool enabled, int top_k, int activation_kind = 0);
  // Order-deterministic accumulation. When enabled and a dispatch's slot buffer
  // (tokens x R x hidden fp32 bytes) fits `budget_bytes`, every expert stores
  // its weighted output into its own (token, rank) slot instead of atomically
  // adding into the shared accumulator, and WaitHiddenStates reduces the slots
  // in a fixed order. MOE_DETERMINISTIC_ACCUM=0 disables it at construction,
  // MOE_DETERMINISTIC_ACCUM_BYTES sets the budget (default 256 MiB);
  // budget_bytes < 0 keeps the current budget. The grouped decode kernel
  // stores into the same slots (its own rank is replaced by the rank table
  // below), so grouped and per-expert items of one layer mix freely.
  void SetDeterministicAccum(bool enabled, std::int64_t budget_bytes = -1);
  void SetDispatchFaultForTest(const std::string& stage);
  // Test hook: closes retirement_queue_ early (normally only the destructor
  // does), to exercise a retirement push that finds the queue closed.
  void CloseRetirementQueueForTest();
  // Test hooks for the Enqueue() CAS deadline: shorten it, and make an expert
  // look stuck in EXECUTING with one retirement pending (stick=true), or undo
  // that (stick=false).
  void SetEnqueueCasDeadlineMsForTest(int deadline_ms);
  void StickExpertForTest(int layer_idx, int expert_idx, bool stick);
  // exec_state of an expert's node (0 IDLE, 1 FETCHING, 2 EXECUTING, 3
  // RESIZE_RESERVED).
  int ExpertExecStateForTest(int layer_idx, int expert_idx) const;
  void FailDispatchForTest(std::uint64_t generation,
                           const std::string& message);

 private:
  void Enqueue(CallArgs& args);
  // Blocks while the target device's resize gate is closed, then counts one
  // in-flight item for that device. Pairs 1:1 with the exec-worker decrement.
  void AdmitAndCount(int device_id);
  std::vector<CallResult> Wait();
  void Start() { start_ = true; }

  void GPUFetchFunc(int gpu_id);
  void GPUExecFunc(int gpu_id, int thread_idx);
  bool ApplyPrecisionTarget(const ExpertNodePtr& expert_node, int gpu_id);

  // void GPUThreadFunc(int gpu_id);

  bool OutputFunc(ExecArgs args, torch::Tensor output, torch::Tensor token_mask,
                  int gpu_id, cudaStream_t exec_stream) noexcept;

  ExpertNodePtr FindExpertEvict(int gpu_id);

  void RouteFunc() noexcept;
  // RouteFunc-thread only. Runs the fused drop selector on the staged pinned
  // buffers, synchronously writes corrected weights back into router_weight_
  // (Task 1 ordering note), and shrinks dispatch_experts to the post-drop
  // survivors. Any failure leaves dispatch_experts at the PRE-drop set.
  void ApplyFusedExpertDrop(const RouteArgs& args,
                            std::vector<int>& dispatch_experts) noexcept;
  static void CUDART_CB RouteReadyCallback(void* opaque);
  void FailDispatch(const std::uint64_t failing_generation,
                    std::exception_ptr error,
                    const std::vector<FailureContext>& contexts = {}) noexcept;
  void RestoreFailureContext(const FailureContext& context) noexcept;
  bool IsStaleGeneration(std::uint64_t generation) const;
  void DropStaleExecArgs(ExecArgs& args, int gpu_id) noexcept;
  // `claimed` (optional) reports whether the call took the node's claim, also
  // when it throws.
  int EnqueueExpertOnDevice(int layer_idx, int expert_idx, int gpu_id,
                            bool remote, int phase, bool* claimed = nullptr);
  void CompleteOne(std::uint64_t generation) noexcept;
  void NotifyPendingWaiters() noexcept;
  void NotifyCacheWaiters(int gpu_id) noexcept;

  void CompletionRetirementFunc();
  void QueueUnwaitedEventsForQuery(
      std::vector<CompletionEventRecord> records) noexcept;

  void EnqueueRetirement(ExpertRetireArgs retire, cudaStream_t stream);
  void RetireOneExpert(const ExpertRetireArgs& args) noexcept;
  void RetirementFunc();

  // Grouped decode path. GroupedEligible is evaluated on the cache-hit
  // enqueue path; eligible experts are parked per device until
  // FlushGroupedExperts (NotifyFetchStart / Wait*) hands each device's group
  // to an exec worker as one item, which GroupedExec runs.
  bool GroupedEligible(const ExpertNodePtr& expert_node, int gpu_id,
                       bool remote);
  void FlushGroupedExperts();
  void GroupedExec(ExecArgs& args, int gpu_id, cudaStream_t stream);

  class DispatchSubmissionGuard {
   public:
    DispatchSubmissionGuard(ExpertDispatcher* dispatcher,
                            const std::uint64_t generation)
        : dispatcher_(dispatcher), generation_(generation) {}
    ~DispatchSubmissionGuard() {
      if (armed_) {
        dispatcher_->FailDispatch(
            generation_, error_ ? error_
                                : std::make_exception_ptr(std::runtime_error(
                                      "dispatch submission failed")));
      }
    }
    void Capture(std::exception_ptr error) noexcept {
      error_ = std::move(error);
    }
    void Release() noexcept { armed_ = false; }

   private:
    ExpertDispatcher* dispatcher_;
    const std::uint64_t generation_;
    std::exception_ptr error_;
    bool armed_ = true;
  };

 private:
  std::vector<std::unique_ptr<base::Thread>> threads_;
  mutable std::mutex mutex_;
  // std::vector<std::deque<CallArgs>> input_queue_;
  std::vector<ThreadSafeQueue<CallArgs>> input_queue_;
  // std::vector<std::deque<ExecArgs>> exec_queue_;
  std::vector<ThreadSafeQueue<ExecArgs>> exec_queue_;
  std::vector<CallResult> output_queue_;
  std::vector<std::vector<ExpertNodePtr>> experts_;
  std::atomic<size_t> num_enqueued_;
  bool start_;
  int expert_type_;
  int dtype_;
  int num_experts_;
  std::atomic<bool> main_thread_stop_flag_;

  std::atomic<size_t> pending_;

  // Per-device admission gate and drain counters for memory resize. Enqueue()
  // blocks on resize_cv_ while a device's gate is closed so no new fetch/exec
  // work is dropped during a maintenance window.
  std::vector<std::uint8_t> admissions_paused_;
  std::vector<std::int64_t> pending_by_device_;
  std::vector<std::int64_t> active_fetch_workers_;
  std::vector<std::int64_t> active_exec_workers_;
  std::vector<std::int64_t> cache_limit_bytes_;
  std::mutex resize_mutex_;
  std::condition_variable resize_cv_;
  std::uint64_t next_resize_token_id_ = 1;

  // Passive counters for GetCacheHitRate(); reset by ClearExpertCacheCounts().
  std::atomic<std::uint64_t> cache_hit_count_{0};
  std::atomic<std::uint64_t> cache_access_count_{0};

  std::mutex pending_mutex_;
  std::condition_variable pending_cv_;

  // std::vector<std::mutex> input_mutex_;
  // std::vector<std::mutex> exec_mutex_;
  // std::vector<std::condition_variable> input_cv_;
  // std::vector<std::condition_variable> exec_cv_;

  std::vector<std::mutex> cache_mutex_;
  std::vector<std::condition_variable> cache_cv_;

  std::mutex output_mutex_;
  std::mutex accum_mutex_;
  // Guards the lifetime of hidden_states_/router_mask_/router_weight_ and the
  // input-ready event against SetInputs replacing or re-recording them while
  // an exec worker has passed its stale-generation check but has not yet read
  // them. GPUExecFunc holds a shared_lock for the whole queued item; SetInputs
  // holds unique_lock from before its failed-generation drain through the
  // replacement (and event record). Lock order: input_lifetime_mutex_ ->
  // accum_mutex_ -> route_state_mutex_.
  std::shared_mutex input_lifetime_mutex_;

  void SyncExecStreamsWithCurrent();

  std::vector<cudaStream_t> exec_streams_;
  std::vector<cudaEvent_t> exec_done_events_;
  // One event per device, each created with that device current and recorded
  // on the caller stream of that device (see SetInputs). Exec streams wait on
  // the event of the device that holds hidden_states_ (input_device_).
  std::vector<cudaEvent_t> input_ready_events_;
  std::atomic<int> input_device_{0};
  cudaEvent_t InputReadyEvent() const {
    const int d = input_device_.load(std::memory_order_acquire);
    return d < static_cast<int>(input_ready_events_.size())
               ? input_ready_events_[d]
               : nullptr;
  }
  std::vector<cudaStream_t> fetch_streams_;

  std::unique_ptr<std::atomic<bool>[]> gpu_overload_;

  torch::Tensor hidden_states_;
  torch::Tensor final_hidden_states_;
  torch::Tensor router_mask_;
  torch::Tensor router_weight_;

  std::vector<int64_t> cache_sizes_;
  std::vector<std::unordered_set<uint64_t>> cached_experts_;

  int cache_capacity_ = 0;
  int num_threads_ = 1;

  std::vector<MoEMLP*> modules_;

  bool fp8_in_store_ = false;
  bool gptoss_mxfp4_pro6000_ = false;
  std::vector<std::vector<std::vector<torch::Tensor>>> fp8_scales_;
  // FP32 copies of fp8_scales_ cached on every CUDA device at SetScales time
  // (~70-90 MB per GPU for a 290 GB FP8 model) so exec workers never pay a
  // blocking pageable H2D upload per expert execution. Indexed
  // [gpu_id][layer][expert][weight].
  std::vector<std::vector<std::vector<std::vector<torch::Tensor>>>>
      fp8_scales_gpu_;
  std::map<ResidencyVariantKey, ResidencyVariant> registered_variants_;
  std::map<ResidencyVariantKey, ExpertExecutionDescriptor>
      execution_descriptors_;
  std::unordered_map<std::uint64_t, ResidencyVariantKey> precision_targets_;
  std::uint64_t precision_epoch_ = 0;
  std::uint64_t published_generation_ = 0;
  std::int64_t adaptive_hbm_budget_bytes_ = 0;
  std::int64_t transition_failed_count_ = 0;
  std::int64_t h2d_payload_bytes_ = 0;
  std::int64_t h2d_transfers_ = 0;
  std::int64_t promotions_ = 0;
  std::int64_t demotions_ = 0;
  std::int64_t representation_hits_ = 0;
  std::int64_t representation_misses_ = 0;
  bool manager_enabled_ = false;
  bool phase_policy_enabled_ = false;
  std::string active_format_ = "bf16";
#ifdef MOE_INFINITY_TESTING
  std::optional<std::pair<std::uint64_t, ExpertFormat>> fail_transition_once_;
#endif

  std::mutex grouped_mutex_;
  std::vector<std::vector<ExecArgs>> grouped_pending_;  // per device
  std::atomic<bool> grouped_enabled_{true};
  // Per device: RTX PRO 6000 gate of the grouped kernels, evaluated once at
  // construction. Other devices keep per-expert execution.
  std::vector<bool> grouped_pro6000_ok_;
  std::atomic<int> grouped_top_k_{0};
  std::atomic<int> grouped_activation_kind_{0};
  std::atomic<std::int64_t> grouped_batches_{0};
  std::atomic<std::int64_t> grouped_experts_{0};
  // Per-device [1] int64 zero index: the single-token accumulate uses an
  // atomic index_add_ so it can run next to the grouped kernel's atomics.
  std::unordered_map<int, torch::Tensor> zero_index_;

  std::atomic<bool> overlap_timing_enabled_{false};
  std::atomic<std::uint64_t> invocation_counter_{0};
  std::uint64_t current_invocation_id_{0};
  std::mutex compute_samples_mutex_;
  std::vector<ExpertComputeSample> compute_samples_;
  ThreadSafeQueue<RouteArgs> route_queue_;
  std::atomic<bool> route_pending_{false};
  std::atomic<std::uint64_t> dispatch_generation_{0};
  std::atomic<std::int64_t> pending_route_callbacks_{0};
  std::mutex route_callback_mutex_;
  std::condition_variable route_callback_cv_;
  mutable std::mutex route_state_mutex_;
  std::exception_ptr route_error_;
  std::atomic<std::uint64_t> current_generation_{0};
  std::atomic<std::uint64_t> failed_generation_{0};
  // Set when a failed grouped dispatch could not be drained by either
  // cudaStreamSynchronize or cudaDeviceSynchronize: leases stay held and
  // SetInputs refuses further retries until the dispatcher is recreated.
  std::atomic<bool> retirement_quarantined_{false};
  std::atomic<int> dispatch_fault_for_test_{0};
  std::vector<int> last_active_experts_;
  std::vector<int> last_routed_experts_;
  std::atomic<bool> expert_drop_enabled_{false};
  moe::ExpertDropParams expert_drop_params_;
  moe::ExpertDropScratch expert_drop_scratch_;
  std::vector<std::uint8_t> expert_drop_resident_;
  std::atomic<std::int64_t> drop_tokens_seen_{0};
  std::atomic<std::int64_t> drop_tokens_changed_{0};
  std::atomic<std::int64_t> drop_experts_dropped_{0};
  std::atomic<std::int64_t> drop_flatness_bypasses_{0};
  std::atomic<std::int64_t> drop_residency_unknown_{0};
  std::atomic<std::int64_t> drop_failures_{0};
  std::map<int, std::int64_t> drop_by_layer_;
  // Expert-drop trace tap state (enabled by MOE_EXPERT_DROP_TRACE). The
  // record callback runs on the off-critical-path route worker and only
  // appends to an in-memory buffer, so it never issues file I/O or CUDA
  // calls on the dispatch path. The buffer is serialized to disk by
  // DumpExpertDropTrace (explicitly from Python, or best-effort at teardown).
  std::atomic<bool> expert_drop_trace_enabled_{false};
  std::string expert_drop_trace_path_;
  mutable std::mutex expert_drop_trace_mutex_;
  std::string expert_drop_trace_buffer_;
  std::int64_t expert_drop_trace_seq_{0};
  bool expert_drop_trace_dumped_{false};
  void RecordExpertDropTrace(const RouteArgs& args);
  void FlushExpertDropTrace() noexcept;
  std::vector<CompletionEventRecord> completion_events_;
  std::vector<CompletionEventRecord> destructor_fallback_events_;
  ThreadSafeQueue<std::vector<CompletionRetireItem>>
      completion_retirement_queue_;

  ThreadSafeQueue<ExpertRetireArgs> retirement_queue_;
  std::atomic<std::int64_t> pending_retirement_callbacks_{0};
  // How long Enqueue() waits for the previous dispatch of an expert to be
  // retired (its node back to IDLE) before it fails the dispatch. A
  // retirement completes when the expert's exec stream reaches its retire
  // event: one expert forward (milliseconds) plus whatever is queued ahead of
  // it on that stream. 30 s is six times the 5 s the repo itself allows
  // exec streams to drain in memory resize (moe_infinity/engine/
  // memory_resize.py timeout_ms) and ~10^4 times a decode expert, so in
  // normal operation it only fires on a retire event that never signals
  // (stream error, lost event). It does fire if a GPU stalls for longer than
  // the deadline; the failure then leaves that expert's node alone (it is
  // published IDLE only by its own retirement when that eventually
  // completes), so a slow-but-live retirement is never overtaken.
  static constexpr int kEnqueueCasDeadlineMs = 30000;
  std::atomic<int> enqueue_cas_deadline_ms_{kEnqueueCasDeadlineMs};
  std::mutex retirement_callback_mutex_;
  std::condition_variable retirement_callback_cv_;

  cudaEvent_t AcquireCompletionEvent(int device);
  void ReleaseCompletionEvent(cudaEvent_t event, int device) noexcept;
  std::mutex completion_event_pool_mutex_;
  std::unordered_map<int, std::vector<cudaEvent_t>> completion_event_pool_;

  std::atomic<std::int64_t> route_batches_{0};
  std::atomic<std::int64_t> route_failures_{0};
  std::atomic<std::int64_t> last_active_experts_count_{0};
  std::atomic<std::int64_t> last_route_handoff_us_{0};
  std::atomic<std::int64_t> completion_events_retired_{0};
  std::atomic<std::int64_t> completion_events_outstanding_{0};
  std::atomic<std::int64_t> stale_failures_quarantined_{0};
  std::atomic<std::int64_t> stale_exec_items_dropped_{0};

  // Deterministic accumulation (see SetDeterministicAccum). The slot state is
  // rebuilt by every SetInputs and only valid for that generation; a failed
  // dispatch leaves nothing the next one can read because the next SetInputs
  // replaces (zero-fills) it. SetInputs holds accum_mutex_ while it switches
  // the generation and replaces accum_slots_/accum_slot_index_/
  // final_hidden_states_, so it is serialized with OutputFunc/GroupedExec
  // writers (which hold accum_mutex_ before touching them; lock order is
  // accum_mutex_ -> route_state_mutex_).
  std::atomic<bool> det_accum_enabled_{true};
  std::atomic<std::int64_t> det_accum_budget_bytes_{256LL << 20};
  // [T, rows, H] fp32 on the accumulator device. rows == R, or R + 1 when R is
  // bounded by the top_k hint (R < num_experts): the extra row is a dump for
  // ranks >= R, whose contributions are added atomically instead (a token with
  // more active experts than the hint; correct, not deterministic).
  torch::Tensor accum_slots_;
  // Mirrors accum_slots_.defined() for readers that do not hold accum_mutex_
  // (OutputFunc decides before its lock whether to convert the expert output
  // to float32 itself; the locked section re-checks accum_slots_ and converts
  // when the hint was stale, so a wrong value costs at most one conversion).
  std::atomic<bool> accum_slot_active_{false};
  // int32 [T, E]: min(rank of expert e among token t's active experts, R)
  torch::Tensor accum_slot_index_;
  std::int64_t accum_slot_count_ = 0;  // R of the current dispatch
  bool accum_slot_guard_ = false;      // R < num_experts: rank >= R possible
  // Per accumulator device: number of dispatches whose rank table exceeded R
  // (device-side counter, read only by get_routing_stats).
  std::unordered_map<int, torch::Tensor> accum_overflow_dev_;
  // The caller thread's cached handle to its device's counter (no lock per
  // dispatch).
  torch::Tensor accum_overflow_cached_;
  int accum_overflow_cached_device_ = -1;
  std::int64_t AccumOverflowCount();
  std::atomic<std::int64_t> accum_slot_dispatches_{0};
  std::atomic<std::int64_t> accum_atomic_dispatches_{0};
  std::atomic<std::int64_t> accum_slot_last_bytes_{0};
  std::atomic<std::int64_t> accum_slot_peak_bytes_{0};
  // Caller holds accum_mutex_.
  void BuildAccumSlots(const torch::Tensor& hidden_states, int device);
  void ReduceAccumSlots(int device, cudaStream_t caller_stream);
};

struct GroupedExecBatch {
  std::vector<ExpertDispatcher::ExecArgs> members;
};

#define SET_TENSORS_AND_MODULE_FROM_BLOB(cls, module, node, device, \
                                         jit_module)                \
  do {                                                              \
    reinterpret_cast<cls*>(module)->SetTensorsFromBlob(             \
        node->device_memory_ptr, node->tensor_ids, device);         \
    reinterpret_cast<cls*>(module)->SetModuleFromBlob(jit_module);  \
  } while (0)
