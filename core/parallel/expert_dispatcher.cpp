// Copyright (c) EfficientMoE.
// SPDX-License-Identifier: Apache-2.0

// EfficientMoE Team

#include "expert_dispatcher.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <optional>
#include "aio/archer_tensor_index.h"
#include "common/pytorch.h"
#include "common/time.h"
#include "memory/event_pool.h"
#include "prefetch/task_scheduler.h"
#include "prefetch/task_thread.h"
#include "utils/cuda_utils.h"
#include "utils/logger.h"
#include "model/model_topology.h"
#include "model/moe.h"
#include "kernel/accum_slots.h"
#include "kernel/grouped_moe_decode_pro6000.h"
#include "kernel/fused_moe_mlp.h"

#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <chrono>
#include <future>
#include <iterator>
#include <regex>
#include <sstream>
#include <thread>

#include <chrono>
#include <cstdint>

namespace {

// Push into a ThreadSafeQueue that must still be open: Push reports a closed
// queue (shutdown) and the item would otherwise be lost, so fail loudly.
template <typename Queue, typename Item>
void PushOrThrow(Queue& queue, Item& item, const char* queue_name) {
  if (!queue.Push(item)) {
    throw std::runtime_error(std::string(queue_name) +
                             " is closed: dispatcher is shutting down");
  }
}

}  // namespace

namespace {

inline std::int64_t SteadyNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Per-worker pool of timing-enabled start/stop event pairs plus a
// timing-enabled epoch, all created lazily after cudaSetDevice and never drawn
// from the disabled-timing kCudaEventPool. Mirrors the free/pending/quarantined
// discipline proven by
// tests/cpp/unit/parallel/test_expert_timing_lifecycle.cpp: a normal pair
// retires only after cudaEventQuery(stop)==cudaSuccess; an exception path
// records a timing-disabled fence on the same stream and holds the pair until a
// fence query or stream synchronization proves the prior work complete.
struct WorkerTiming {
  struct PendingSample {
    ExpertComputeSample sample;
    std::int64_t forward_return_host_ns = 0;
    std::int64_t output_complete_host_ns = 0;
  };
  struct Pair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEvent_t fence = nullptr;
    enum class State { kFree, kPending, kQuarantined } state = State::kFree;
    PendingSample pending;
  };

  bool initialized = false;
  cudaEvent_t epoch = nullptr;
  std::int64_t epoch_host_ns = 0;
  cudaStream_t stream = nullptr;
  std::vector<Pair> pairs;

  void LazyInit(cudaStream_t s, int num_pairs) {
    if (initialized) return;
    stream = s;
    if (cudaEventCreateWithFlags(&epoch, cudaEventDefault) != cudaSuccess) {
      epoch = nullptr;
      initialized = true;
      return;
    }
    cudaEventRecord(epoch, stream);
    cudaStreamSynchronize(stream);
    epoch_host_ns = SteadyNowNs();
    pairs.resize(num_pairs);
    for (auto& pair : pairs) {
      if (cudaEventCreateWithFlags(&pair.start, cudaEventDefault) !=
              cudaSuccess ||
          cudaEventCreateWithFlags(&pair.stop, cudaEventDefault) !=
              cudaSuccess) {
        pair.start = nullptr;
        pair.stop = nullptr;
      }
    }
    initialized = true;
  }

  Pair* AcquireFree() {
    for (auto& pair : pairs) {
      if (pair.state == Pair::State::kFree && pair.start != nullptr &&
          pair.stop != nullptr) {
        return &pair;
      }
    }
    return nullptr;
  }

  void Quarantine(Pair& pair) {
    pair.state = Pair::State::kQuarantined;
    pair.fence = nullptr;
    cudaEvent_t fence = nullptr;
    if (cudaEventCreateWithFlags(&fence, cudaEventDisableTiming) ==
        cudaSuccess) {
      if (cudaEventRecord(fence, stream) == cudaSuccess) {
        pair.fence = fence;
      } else {
        cudaEventDestroy(fence);
      }
    }
  }

  void Poll(std::vector<ExpertComputeSample>* out) {
    for (auto& pair : pairs) {
      if (pair.state == Pair::State::kPending) {
        cudaError_t status = cudaEventQuery(pair.stop);
        if (status == cudaErrorNotReady) continue;
        if (status == cudaSuccess && epoch != nullptr) {
          float start_ms = 0.0f;
          float stop_ms = 0.0f;
          float dur_ms = 0.0f;
          cudaEventElapsedTime(&start_ms, epoch, pair.start);
          cudaEventElapsedTime(&stop_ms, epoch, pair.stop);
          cudaEventElapsedTime(&dur_ms, pair.start, pair.stop);
          ExpertComputeSample s = pair.pending.sample;
          s.kernel_start_offset_ns = static_cast<std::int64_t>(start_ms * 1e6);
          s.kernel_end_offset_ns = static_cast<std::int64_t>(stop_ms * 1e6);
          s.kernel_duration_ns = static_cast<std::int64_t>(dur_ms * 1e6);
          s.forward_return_host_ns =
              pair.pending.forward_return_host_ns - epoch_host_ns;
          s.output_complete_host_ns =
              pair.pending.output_complete_host_ns - epoch_host_ns;
          s.output_delay_ns =
              s.output_complete_host_ns - s.forward_return_host_ns;
          out->push_back(s);
        }
        pair.state = Pair::State::kFree;
      } else if (pair.state == Pair::State::kQuarantined) {
        if (pair.fence != nullptr) {
          cudaError_t status = cudaEventQuery(pair.fence);
          if (status == cudaErrorNotReady) continue;
          if (status == cudaSuccess) {
            cudaEventDestroy(pair.fence);
            pair.fence = nullptr;
            pair.state = Pair::State::kFree;
            continue;
          }
        }
        if (cudaStreamSynchronize(stream) == cudaSuccess) {
          if (pair.fence != nullptr) {
            cudaEventDestroy(pair.fence);
            pair.fence = nullptr;
          }
          pair.state = Pair::State::kFree;
        }
      }
    }
  }

  void Destroy() {
    for (auto& pair : pairs) {
      bool proven = pair.state == Pair::State::kFree ||
                    pair.state == Pair::State::kPending;
      if (!proven && cudaStreamSynchronize(stream) != cudaSuccess) {
        continue;
      }
      if (pair.start != nullptr) cudaEventDestroy(pair.start);
      if (pair.stop != nullptr) cudaEventDestroy(pair.stop);
      if (pair.fence != nullptr) cudaEventDestroy(pair.fence);
    }
    if (epoch != nullptr) cudaEventDestroy(epoch);
  }
};

}  // namespace

extern void fp8_dequant_blockwise_cuda(const void* weight, const void* scale,
                                       void* out, int N, int K,
                                       cudaStream_t stream);

static torch::Tensor _fp8_dequant_on_device(const torch::Tensor& w_fp8,
                                            const torch::Tensor& scale,
                                            cudaStream_t stream) {
  int N = w_fp8.size(0);
  int K = w_fp8.size(1);
  auto out = torch::empty(
      {N, K},
      torch::TensorOptions().dtype(torch::kBFloat16).device(w_fp8.device()));
  auto w_u8 = w_fp8.view(torch::kUInt8).contiguous();
  auto s_f32 = scale.to(torch::kFloat32).contiguous();
  fp8_dequant_blockwise_cuda(w_u8.data_ptr(), s_f32.data_ptr(), out.data_ptr(),
                             N, K, stream);
  return out;
}

namespace {

std::optional<ExpertFormat> ParseExpertFormat(const std::string& value) {
  if (value == "bf16") return ExpertFormat::BF16;
  if (value == "fp8_e4m3_block128") return ExpertFormat::FP8_E4M3_BLOCK128;
  if (value == "marlin_int4_group128")
    return ExpertFormat::MARLIN_INT4_GROUP128;
  if (value == "gpt_oss_mxfp4") return ExpertFormat::GPT_OSS_MXFP4;
  if (value == "glm_fp8_block128") return ExpertFormat::GLM_FP8_BLOCK128;
  if (value == "deepseek_v4_fp4") return ExpertFormat::DEEPSEEK_V4_FP4;
  if (value == "gptq") return ExpertFormat::GPTQ;
  if (value == "awq") return ExpertFormat::AWQ;
  return std::nullopt;
}

std::optional<std::uint8_t> ParseExecutionKind(const std::string& value) {
  if (value == "bf16_gemm") return 0;
  if (value == "fp8_dequant_bf16_gemm") return 1;
  if (value == "marlin_w4a16") return 2;
  if (value == "gpt_oss_mxfp4") return 3;
  if (value == "deepseek_v4_fp4") return 4;
  if (value == "legacy_quantized") return 5;
  return std::nullopt;
}

std::string FormatName(ExpertFormat format) {
  switch (format) {
    case ExpertFormat::BF16:
      return "bf16";
    case ExpertFormat::FP8_E4M3_BLOCK128:
      return "fp8_e4m3_block128";
    case ExpertFormat::MARLIN_INT4_GROUP128:
      return "marlin_int4_group128";
    case ExpertFormat::GPT_OSS_MXFP4:
      return "gpt_oss_mxfp4";
    case ExpertFormat::GLM_FP8_BLOCK128:
      return "glm_fp8_block128";
    case ExpertFormat::DEEPSEEK_V4_FP4:
      return "deepseek_v4_fp4";
    case ExpertFormat::GPTQ:
      return "gptq";
    case ExpertFormat::AWQ:
      return "awq";
  }
  return "unknown";
}

std::uint64_t LogicalExpertKey(int layer_idx, int expert_idx) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_idx))
          << 32) |
         static_cast<std::uint32_t>(expert_idx);
}

bool GenericFormatExecutionPair(ExpertFormat format, std::uint8_t execution) {
  return (format == ExpertFormat::BF16 && execution == 0) ||
         (format == ExpertFormat::FP8_E4M3_BLOCK128 && execution == 1) ||
         (format == ExpertFormat::MARLIN_INT4_GROUP128 && execution == 2);
}

}  // namespace

void ExpertDispatcher::SetFp8Sm120Pro6000Experts(bool allowed) {
  for (auto* module : modules_) {
    if (module != nullptr) module->SetFp8Sm120Pro6000Allowed(allowed);
  }
}

void ExpertDispatcher::SetScales(
    const std::map<std::string, torch::Tensor>& scales) {
  if (scales.empty()) return;

  static const std::regex kLayerRe(R"(layers\.(\d+)\.)");
  static const std::regex kExpertRe(R"(experts\.(\d+)\.)");
  static const std::vector<std::string> kWeightNames = {
      "gate_proj.weight", "up_proj.weight", "down_proj.weight"};

  int max_layer = 0;
  int max_expert = 0;
  for (auto& kv : scales) {
    std::smatch m;
    std::string k = kv.first;
    if (std::regex_search(k, m, kLayerRe)) {
      max_layer = std::max(max_layer, std::stoi(m[1].str()));
    }
    if (std::regex_search(k, m, kExpertRe)) {
      max_expert = std::max(max_expert, std::stoi(m[1].str()));
    }
  }

  fp8_scales_.assign(max_layer + 1,
                     std::vector<std::vector<torch::Tensor>>(
                         max_expert + 1, std::vector<torch::Tensor>(3)));
  fp8_scales_gpu_.assign(
      std::max(kNumDevices(), 1),
      std::vector<std::vector<std::vector<torch::Tensor>>>(
          max_layer + 1, std::vector<std::vector<torch::Tensor>>(
                             max_expert + 1, std::vector<torch::Tensor>(3))));

  for (auto& kv : scales) {
    std::smatch m;
    std::string k = kv.first;
    int layer_idx = -1, expert_idx = -1, weight_idx = -1;
    if (std::regex_search(k, m, kLayerRe)) layer_idx = std::stoi(m[1].str());
    if (std::regex_search(k, m, kExpertRe)) expert_idx = std::stoi(m[1].str());
    for (int wi = 0; wi < 3; ++wi) {
      if (k.find(kWeightNames[wi]) != std::string::npos) {
        weight_idx = wi;
        break;
      }
    }
    if (layer_idx >= 0 && expert_idx >= 0 && weight_idx >= 0) {
      auto cpu_scale = kv.second.to(torch::kFloat32).cpu();
      fp8_scales_[layer_idx][expert_idx][weight_idx] = cpu_scale;
      // Cache the fp32 scale on every device once, at load time, so
      // DequantFp8Params' .to() calls are no-ops on the exec path. Blocking
      // copies are fine here; this runs once before inference starts.
      for (int d = 0; d < kNumDevices(); ++d) {
        c10::cuda::CUDAGuard device_guard(d);
        fp8_scales_gpu_[d][layer_idx][expert_idx][weight_idx] =
            cpu_scale.to(torch::Device(torch::kCUDA, d));
      }
    }
  }

  fp8_in_store_ = true;
}

void ExpertDispatcher::SetExpertActivation(int kind, float alpha, float limit) {
  TORCH_CHECK(kind >= static_cast<int>(MoEActivationKind::kSiLU) &&
                  kind <= static_cast<int>(MoEActivationKind::kSwiGLUOAI),
              "SetExpertActivation: unknown activation kind ", kind);
  MoEActivation activation{static_cast<MoEActivationKind>(kind), alpha, limit};
  check_moe_activation(activation);
  for (auto* module : modules_) {
    if (module != nullptr) module->SetActivation(activation);
  }
}

ExpertDispatcher::ExpertDispatcher(int num_experts, int num_layers, int dtype,
                                   int expert_type, int num_threads)
    : pending_(0),
      num_enqueued_(0),
      start_(false),
      expert_type_(expert_type),
      dtype_(dtype),
      num_experts_(num_experts),
      cache_mutex_(kNumDevices()),
      cache_cv_(kNumDevices()),
      input_queue_(kNumDevices()),
      exec_queue_(kNumDevices()),
      cached_experts_(kNumDevices()),
      num_threads_(num_threads),
      modules_(kNumDevices() * num_threads, nullptr) {
  main_thread_stop_flag_.store(false);
  // The stream/module loops below switch the current device with
  // cudaSetDevice; give the constructing (caller) thread's device back.
  ScopedCudaDevice restore_caller_device;

  if (const char* trace_path = std::getenv("MOE_EXPERT_DROP_TRACE")) {
    if (trace_path[0] != '\0') {
      expert_drop_trace_path_ = trace_path;
      expert_drop_trace_enabled_.store(true, std::memory_order_release);
    }
  }

  if (const char* grouped = std::getenv("MOE_GROUPED_DECODE")) {
    if (std::string(grouped) == "0") grouped_enabled_.store(false);
  }
  if (const char* det = std::getenv("MOE_DETERMINISTIC_ACCUM")) {
    if (std::string(det) == "0") det_accum_enabled_.store(false);
  }
  if (const char* bytes = std::getenv("MOE_DETERMINISTIC_ACCUM_BYTES")) {
    char* end = nullptr;
    const long long value = std::strtoll(bytes, &end, 10);
    if (end != bytes && *end == '\0' && value >= 0) {
      det_accum_budget_bytes_.store(value);
    }
  }
  grouped_pending_.resize(kNumDevices());
  for (int i = 0; i < kNumDevices(); ++i) {
    grouped_pro6000_ok_.push_back(grouped_moe_decode_pro6000_device_ok(i));
  }

  admissions_paused_.assign(kNumDevices(), 0);
  pending_by_device_.assign(kNumDevices(), 0);
  active_fetch_workers_.assign(kNumDevices(), 0);
  active_exec_workers_.assign(kNumDevices(), 0);
  cache_limit_bytes_.assign(kNumDevices(), -1);
  input_ready_events_.assign(std::max(kNumDevices(), 1), nullptr);

  gpu_overload_ = std::make_unique<std::atomic<bool>[]>(kNumDevices());
  for (int i = 0; i < kNumDevices(); ++i) {
    gpu_overload_[i].store(false);
  }

  // Fill every per-device and per-thread container before starting any
  // worker. The workers index fetch_streams_, cache_sizes_ and exec_streams_
  // as soon as they start, so growing those vectors after a worker is running
  // lets it read storage that a concurrent emplace_back has just reallocated
  // and freed.
  const int num_exec_threads = kNumDevices() * num_threads;
  fetch_streams_.reserve(kNumDevices());
  cache_sizes_.reserve(kNumDevices());
  exec_streams_.reserve(num_exec_threads);
  exec_done_events_.reserve(num_exec_threads);

  for (int i = 0; i < kNumDevices(); ++i) {
    cudaSetDevice(i);
    cudaStream_t fetch_stream;
    cudaStreamCreateWithFlags(&fetch_stream, cudaStreamNonBlocking);
    fetch_streams_.emplace_back(fetch_stream);

    auto cache_limit = kTopologyHandle ? kTopologyHandle->GetSparseCacheLimit(
                                             torch::Device(torch::kCUDA, i))
                                       : static_cast<std::int64_t>(-1);
    cache_sizes_.push_back(cache_limit);
  }

  for (int i = 0; i < num_exec_threads; ++i) {
    cudaSetDevice(i % kNumDevices());
    cudaStream_t exec_stream;
    cudaStreamCreateWithFlags(&exec_stream, cudaStreamNonBlocking);
    exec_streams_.emplace_back(exec_stream);
    cudaEvent_t exec_done_event;
    cudaEventCreateWithFlags(&exec_done_event, cudaEventDisableTiming);
    exec_done_events_.emplace_back(exec_done_event);

    modules_[i] = new MoEMLP(dtype, expert_type);
  }

  for (int i = 0; i < kNumDevices(); ++i) {
    auto thread_func = std::bind(&ExpertDispatcher::GPUFetchFunc, this, i);
    std::string thread_name = "GPUFetchFunc" + std::to_string(i);
    threads_.emplace_back(new base::Thread(thread_func, thread_name));
    threads_.back()->start();
  }

  for (int i = 0; i < num_exec_threads; ++i) {
    auto thread_func =
        std::bind(&ExpertDispatcher::GPUExecFunc, this, i % kNumDevices(), i);
    std::string thread_name = "GPUExecFunc" + std::to_string(i);
    threads_.emplace_back(new base::Thread(thread_func, thread_name));
    threads_.back()->start();
  }

  {
    auto route_func = std::bind(&ExpertDispatcher::RouteFunc, this);
    threads_.emplace_back(new base::Thread(route_func, "ExpertRouteFunc"));
    threads_.back()->start();
  }
  {
    auto retire_func =
        std::bind(&ExpertDispatcher::CompletionRetirementFunc, this);
    threads_.emplace_back(
        new base::Thread(retire_func, "CompletionRetirementFunc"));
    threads_.back()->start();
  }
  {
    auto expert_retire_func =
        std::bind(&ExpertDispatcher::RetirementFunc, this);
    threads_.emplace_back(
        new base::Thread(expert_retire_func, "ExpertRetirementFunc"));
    threads_.back()->start();
  }

  at::InferenceMode infer_guard(0);

  for (int i = 0; i < num_experts; ++i) {
    experts_.emplace_back();
    for (int j = 0; j < num_layers; ++j) {
      experts_[i].emplace_back();
      experts_[i][j] = std::make_shared<ExpertNode>();
      experts_[i][j]->expert_type = expert_type;
      int expert_type = expert_type_;
      switch (expert_type) {
        case NLLB_MOE_DENSE_ACT_DENSE:
          experts_[i][j]->module = new NllbMoeDenseActDense(dtype);
          break;
        case FSGPT_MOE_DENSE_ACT_DENSE:
          experts_[i][j]->module = new FSGPTMoEDenseActDense(dtype);
          break;
        case MIXTRAL_MOE_DENSE_ACT_DENSE:
          experts_[i][j]->module = new MixtralMoEDenseActDense(dtype);
          break;
        case DEEPSEEK_MOE_DENSE_ACT_DENSE:
          experts_[i][j]->module = new DeepSeekMoEDenseActDense(dtype);
          break;
        case GPT_OSS_MOE_DENSE_ACT_DENSE:
          experts_[i][j]->module = new GptOssMoeDenseActDense();
          break;
        default:
          DLOG_FATAL("ExpertDispatcher::ExpertDispatcher: unknown expert type ",
                     expert_type);
      }
      experts_[i][j]->module->eval();
      experts_[i][j]->layer_idx = j;
      experts_[i][j]->expert_idx = i;
    }
  }
}

bool ExpertDispatcher::RegisterExpertVariant(
    int layer_idx, int expert_idx, const std::string& format,
    std::uint64_t generation, const std::string& execution,
    const std::vector<std::uint32_t>& tensor_ids,
    const std::vector<std::string>& tensor_roles, std::int64_t payload_bytes,
    std::int64_t aligned_bytes, std::int64_t workspace_bytes) {
  const auto parsed_format = ParseExpertFormat(format);
  const auto parsed_execution = ParseExecutionKind(execution);
  if (!parsed_format.has_value() || !parsed_execution.has_value() ||
      !GenericFormatExecutionPair(*parsed_format, *parsed_execution) ||
      layer_idx < 0 || expert_idx < 0 || tensor_ids.empty() ||
      tensor_ids.size() != tensor_roles.size() || payload_bytes <= 0 ||
      aligned_bytes < payload_bytes || workspace_bytes < 0 ||
      kTopologyHandle == nullptr || kExpertResidencyManager == nullptr) {
    return false;
  }

  NodePtr node;
  try {
    const int gpu_id = expert_idx % std::max(kNumDevices(), 1);
    node = kTopologyHandle->CreateDetachedNode(tensor_ids, gpu_id);
  } catch (const std::exception&) {
    return false;
  }
  if (!node || node->byte_size != aligned_bytes) return false;

  ResidencyVariantKey key{LogicalExpertKey(layer_idx, expert_idx),
                          *parsed_format, generation};
  ResidencyVariant variant{key, node, payload_bytes, aligned_bytes,
                           workspace_bytes};
  ExpertExecutionDescriptor descriptor{key, *parsed_execution, tensor_ids,
                                       tensor_roles};
  std::lock_guard<std::mutex> lock(mutex_);
  if (registered_variants_.count(key) != 0) return false;
  registered_variants_.emplace(key, variant);
  execution_descriptors_.emplace(key, std::move(descriptor));
  kExpertResidencyManager->RegisterVariant(variant);
  return true;
}

bool ExpertDispatcher::SetPrecisionTargets(
    const std::vector<std::tuple<int, int, std::string, std::uint64_t>>&
        targets,
    std::uint64_t epoch) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (epoch <= precision_epoch_) return false;
  std::unordered_map<std::uint64_t, ResidencyVariantKey> validated;
  for (const auto& target : targets) {
    const int layer_idx = std::get<0>(target);
    const int expert_idx = std::get<1>(target);
    const auto format = ParseExpertFormat(std::get<2>(target));
    if (!format.has_value()) return false;
    ResidencyVariantKey key{LogicalExpertKey(layer_idx, expert_idx), *format,
                            std::get<3>(target)};
    if (registered_variants_.count(key) == 0 ||
        validated.count(key.logical_expert_key) != 0) {
      return false;
    }
#ifdef MOE_INFINITY_TESTING
    if (fail_transition_once_.has_value() &&
        fail_transition_once_->first == key.logical_expert_key &&
        fail_transition_once_->second == key.format) {
      ++transition_failed_count_;
      fail_transition_once_.reset();
      continue;
    }
#endif
    validated.emplace(key.logical_expert_key, key);
  }
  precision_targets_ = std::move(validated);
  precision_epoch_ = epoch;
  return true;
}

bool ExpertDispatcher::SetAdaptiveHbmBudgetBytes(std::int64_t bytes) {
  if (bytes <= 0 || kExpertResidencyManager == nullptr) return false;
  for (int gpu_id = 0; gpu_id < std::max(kNumDevices(), 1); ++gpu_id) {
    if (!kExpertResidencyManager->ConfigureCapacity(gpu_id, bytes))
      return false;
  }
  adaptive_hbm_budget_bytes_ = bytes;
  return true;
}

ExpertPolicyStats ExpertDispatcher::GetPrecisionMetrics() const {
  ExpertPolicyStats metrics = kExpertResidencyManager == nullptr
                                  ? ExpertPolicyStats{}
                                  : kExpertResidencyManager->Snapshot();
  metrics["budget_bytes"] = adaptive_hbm_budget_bytes_;
  metrics["published_generation"] =
      static_cast<std::int64_t>(published_generation_);
  metrics["manager_instance_id"] =
      static_cast<std::int64_t>(GetResidencyManagerId());
  metrics["manager_enabled"] = manager_enabled_ ? 1 : 0;
  metrics["phase_policy_enabled"] = phase_policy_enabled_ ? 1 : 0;
  metrics["transition_failed"] = transition_failed_count_;
  metrics["h2d_payload_bytes"] = h2d_payload_bytes_;
  metrics["h2d_transfers"] = h2d_transfers_;
  metrics["promotions"] = promotions_;
  metrics["demotions"] = demotions_;
  metrics["representation_hits"] = representation_hits_;
  metrics["representation_misses"] = representation_misses_;
  metrics["policy_epochs"] = static_cast<std::int64_t>(precision_epoch_);
  for (const char* name :
       {"conversion_input_bytes", "conversion_output_bytes",
        "conversion_seconds", "external_shared_resident_bytes"}) {
    metrics.emplace(name, 0);
  }
  return metrics;
}

std::vector<std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::int64_t,
                       std::int64_t, std::uint8_t>>
ExpertDispatcher::GetResidentGenerationEntries() const {
  std::vector<std::tuple<std::uint64_t, std::uint8_t, std::uint64_t,
                         std::int64_t, std::int64_t, std::uint8_t>>
      rows;
  if (kExpertResidencyManager == nullptr) return rows;
  for (int gpu_id = 0; gpu_id < std::max(kNumDevices(), 1); ++gpu_id) {
    for (const auto& entry :
         kExpertResidencyManager->ResidentGenerations(gpu_id)) {
      rows.emplace_back(entry.key.logical_expert_key,
                        static_cast<std::uint8_t>(entry.key.format),
                        entry.key.generation, entry.payload_bytes, entry.bytes,
                        static_cast<std::uint8_t>(entry.state));
    }
  }
  return rows;
}

std::uintptr_t ExpertDispatcher::GetResidencyManagerId() const {
  return reinterpret_cast<std::uintptr_t>(kExpertResidencyManager.get());
}

void ExpertDispatcher::ConfigureResidencyManager(bool manager_enabled,
                                                 bool phase_policy_enabled) {
  manager_enabled_ = manager_enabled;
  phase_policy_enabled_ = phase_policy_enabled;
}

std::string ExpertDispatcher::GetActiveFormat() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_format_;
}

#ifdef MOE_INFINITY_TESTING
void ExpertDispatcher::InjectTransitionFailureOnceForTest(
    int layer_idx, int expert_idx, const std::string& format) {
  const auto parsed_format = ParseExpertFormat(format);
  TORCH_CHECK(parsed_format.has_value(), "unknown expert format");
  std::lock_guard<std::mutex> lock(mutex_);
  fail_transition_once_ =
      std::make_pair(LogicalExpertKey(layer_idx, expert_idx), *parsed_format);
}
#endif

void ExpertDispatcher::EnqueueExpert(int layer_idx, int expert_idx, int gpu_id,
                                     bool remote, int phase) {
  EnqueueExpertOnDevice(layer_idx, expert_idx, gpu_id, remote, phase);
}

// Returns the device whose queue the item was actually pushed to: a cache-hit
// expert runs where its node resides, which may differ from the requested one.
int ExpertDispatcher::EnqueueExpertOnDevice(int layer_idx, int expert_idx,
                                            int gpu_id, bool remote, int phase,
                                            bool* claimed) {
  ExpertDispatcher::CallArgs args;
  args.layer_idx = layer_idx;
  args.expert_idx = expert_idx;
  args.gpu_id = gpu_id;
  args.remote = remote;
  TORCH_CHECK(phase >= static_cast<int>(ExpertPhase::PREFILL) &&
                  phase <= static_cast<int>(ExpertPhase::MIXED),
              "invalid expert phase: ", phase);
  args.phase = static_cast<ExpertPhase>(phase);
  args.invocation_id = current_invocation_id_;
  args.generation = current_generation_.load(std::memory_order_acquire);
  struct ClaimReport {
    bool* out;
    const CallArgs& call;
    ~ClaimReport() {
      if (out != nullptr) *out = call.claimed;
    }
  } claim_report{claimed, args};
  Enqueue(args);
  return args.gpu_id;
}

void ExpertDispatcher::AdmitAndCount(int device_id) {
  if (device_id < 0 ||
      device_id >= static_cast<int>(admissions_paused_.size())) {
    return;
  }
  std::unique_lock<std::mutex> lock(resize_mutex_);
  resize_cv_.wait(lock, [&] {
    return main_thread_stop_flag_.load(std::memory_order_acquire) ||
           admissions_paused_[device_id] == 0;
  });
  if (!main_thread_stop_flag_.load(std::memory_order_acquire)) {
    pending_by_device_[device_id] += 1;
  }
}

void ExpertDispatcher::Enqueue(CallArgs& args) {
#ifndef NVTX_DISABLE
  nvtx3::scoped_range r("expert_enqueue");
#endif
  // std::unique_lock<std::mutex> lock(mutexes_[MUTEX_TYPE::INPUT_MUTEX]);
  int layer_idx = args.layer_idx;
  int expert_idx = args.expert_idx;
  // Snapshot the input metadata once, before any queue push. RouteFunc holds
  // input_lifetime_mutex_ shared through Enqueue, so hidden_states_ belongs to
  // this item's generation; fetch workers later consume only these fields.
  args.batch_size = hidden_states_.size(0);
  args.out_dtype = c10::typeMetaToScalarType(hidden_states_.dtype());
  args.input_device = args.remote ? CPU_DEVICE : hidden_states_.device();
  auto expert_node = experts_[expert_idx][layer_idx];
  if (manager_enabled_ && !ApplyPrecisionTarget(expert_node, args.gpu_id)) {
    DLOG_WARN("adaptive precision target failed; using current generation");
  }

  // Routed accesses reach the eviction policy in execution order, after the
  // expert is claimed (no longer idle, so no policy picks it as a victim
  // while it is in flight) and before the admission a miss causes.
  {
    // Claim the expert: IDLE -> FETCHING. The CAS can fail because the
    // previous dispatch of this same expert has not been *retired* yet: after
    // an expert's GPU work is queued, OutputFunc / GroupedExec record a retire
    // event on the exec stream and hand it to RetirementFunc, which publishes
    // IDLE (and releases the leases) only once that event has completed, i.e.
    // some time after the caller already got its output. A new dispatch of the
    // same expert (the next decode step, or a layer reusing the node) can
    // therefore arrive while the node is still FETCHING/EXECUTING, and must
    // wait for that IDLE publication instead of treating it as an error.
    // Retries are 10 us apart. They stop (a) when the expert is being
    // prefetched (queued behind the prefetch below), (b) fatally when no
    // retirement is pending, so nothing can ever publish IDLE, and (c) with a
    // failed dispatch when the retirement has not happened within
    // enqueue_cas_deadline_ms_: a retire event that never signals (stream
    // error, lost event) must not spin this thread forever.
    auto expected = NodeExecState::IDLE;
    std::chrono::steady_clock::time_point cas_deadline;
    bool cas_deadline_armed = false;
    while (!expert_node->node->exec_state.compare_exchange_strong(
        expected, NodeExecState::FETCHING, std::memory_order_acq_rel)) {
      if (expert_node->node->is_prefetching.load(std::memory_order_acquire)) {
        expert_node->node->pending_dispatches.fetch_add(
            1, std::memory_order_acq_rel);
        args.wait_for_prefetch = true;
        args.gpu_id = expert_node->node->default_device.index();
        if (kExpertResidencyManager) {
          kExpertResidencyManager->RecordRouted(expert_node->node, args.gpu_id);
        }
        AdmitAndCount(args.gpu_id);
        PushOrThrow(input_queue_[args.gpu_id], args, "input queue");
        return;
      }
      // A retirement publishes IDLE before it drops the pending count, so a
      // zero count observed here does not rule out that the node became IDLE
      // just after our CAS failed. Re-read the node state (acquire, pairing
      // with the retirement's release store): if it is IDLE now the claim can
      // simply be retried instead of aborting. Only a node that is still
      // non-IDLE with no retirement pending can never be released.
      if (pending_retirement_callbacks_.load(std::memory_order_acquire) == 0 ||
          main_thread_stop_flag_.load(std::memory_order_acquire)) {
        if (expert_node->node->exec_state.load(std::memory_order_acquire) ==
            NodeExecState::IDLE) {
          expected = NodeExecState::IDLE;
          continue;
        }
        DLOG_FATAL(
            "ExpertDispatcher::Enqueue: exec_state CAS failed (expert_idx ",
            expert_idx, " layer_idx ", layer_idx, " node ",
            expert_node->node->str(), " state=", static_cast<int>(expected),
            ")");
      }
      const auto now = std::chrono::steady_clock::now();
      if (!cas_deadline_armed) {
        cas_deadline =
            now + std::chrono::milliseconds(
                      enqueue_cas_deadline_ms_.load(std::memory_order_acquire));
        cas_deadline_armed = true;
      } else if (now >= cas_deadline) {
        const char* state_name =
            expected == NodeExecState::FETCHING          ? "FETCHING"
            : expected == NodeExecState::EXECUTING       ? "EXECUTING"
            : expected == NodeExecState::RESIZE_RESERVED ? "RESIZE_RESERVED"
                                                         : "IDLE";
        const std::string message =
            "ExpertDispatcher::Enqueue: expert " + std::to_string(expert_idx) +
            " layer " + std::to_string(layer_idx) + " stuck in exec_state " +
            state_name + " for " +
            std::to_string(
                enqueue_cas_deadline_ms_.load(std::memory_order_acquire)) +
            " ms with " +
            std::to_string(
                pending_retirement_callbacks_.load(std::memory_order_acquire)) +
            " retirement(s) pending: its previous retirement never completed "
            "(retire event not signalled)";
        // Fail the dispatch (records the error for the waiter and zeroes the
        // pending counts), and also throw so the enqueuing caller stops:
        // RouteFunc's catch fails the dispatch again with the routed contexts,
        // a direct caller sees the error immediately.
        FailDispatch(args.generation,
                     std::make_exception_ptr(std::runtime_error(message)));
        throw std::runtime_error(message);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(10));
      expected = NodeExecState::IDLE;
    }
    args.claimed = true;
  }
  if (kExpertResidencyManager) {
    const auto& device = expert_node->node->device;
    kExpertResidencyManager->RecordRouted(
        expert_node->node, device.is_cuda() ? device.index() : args.gpu_id);
  }
  expert_node->node->last_access_time = MCIROSECONDS_SINCE_EPOCH;

  if (expert_node->node->device.is_cuda()) {
    // Cache-hit path: expert already on GPU, skip fetch queue entirely.
    // transfer_event stays nullptr — GPUExecFunc will skip cudaStreamWaitEvent.
    args.gpu_id = expert_node->node->device.index();
    DLOG_DEBUG("cache_hit_immediate: expert_idx ", args.expert_idx,
               " layer_idx ", args.layer_idx, " gpu_id ", args.gpu_id);

    auto original_device = args.input_device;

    ExecArgs exec_args;
    // exec_args.hidden_states = std::move(input);
    exec_args.expert_node = expert_node;
    expert_node->SetTensorsFromBlob(expert_node->node->device);
    exec_args.out_gpu_id = original_device.index();
    exec_args.out_dtype = args.out_dtype;
    exec_args.evict = false;
    exec_args.hit = true;
    exec_args.invocation_id = args.invocation_id;
    exec_args.generation = args.generation;
    if (kExpertResidencyManager &&
        kExpertResidencyManager->ManagedResidency()) {
      kExpertResidencyManager->RecordAccess(expert_node->node, args.phase,
                                            true);
      exec_args.residency_lease = kExpertResidencyManager->AcquireLease(
          expert_node->node, LeaseKind::DEMAND);
    }
    if (manager_enabled_ && kExpertResidencyManager != nullptr) {
      auto active = kExpertResidencyManager->ActiveGeneration(
          args.gpu_id, LogicalExpertKey(layer_idx, expert_idx));
      if (active.has_value()) {
        exec_args.execution_key = *active;
        exec_args.execution_lease_id =
            kDemandResidencyClient->AcquireLease(*active, LeaseKind::EXECUTION);
      }
    }
    cache_hit_count_.fetch_add(1, std::memory_order_relaxed);
    cache_access_count_.fetch_add(1, std::memory_order_relaxed);
    // transfer_event = nullptr: expert is already on GPU, no H2D wait needed

    // module_->SetTensorsFromIds(expert_node->node->tensor_ids);

    // std::unique_lock<std::mutex> lock(exec_mutex_[args.gpu_id]);
    // exec_queue_[args.gpu_id].push_back(std::move(exec_args));
    AdmitAndCount(args.gpu_id);
    if (GroupedEligible(expert_node, args.gpu_id, args.remote)) {
      std::lock_guard<std::mutex> lock(grouped_mutex_);
      grouped_pending_[args.gpu_id].push_back(exec_args);
    } else {
      PushOrThrow(exec_queue_[args.gpu_id], exec_args, "exec queue");
    }
  } else {
    // std::unique_lock<std::mutex> lock(input_mutex_[args.gpu_id]);
    // input_queue_[args.gpu_id].push_back(std::move(args));
    AdmitAndCount(args.gpu_id);
    PushOrThrow(input_queue_[args.gpu_id], args, "input queue");
  }
  // input_cv_[args.gpu_id].notify_all();
  // exec_cv_[args.gpu_id].notify_all();
  // input_queue_.push_back(std::move(args));
  num_enqueued_.fetch_add(1);

  // auto& a = input_queue_.back();
  // if (expert_node->node->device.is_cuda()) {
  //   a.gpu_id = expert_node->node->device.index();
  // }
  // DLOG_TRACE("ExpertDispatcher::Enqueue: num_enqueued_ ",
  // num_enqueued_.load(),
  //            "input_queue_ ", input_queue_.size(), "gpu_id ", a.gpu_id,
  //            "layer_idx ", a.layer_idx, "expert_idx ", a.expert_idx, "remote
  //            ", a.remote);
  // lock.unlock();
  // cvs_[MUTEX_TYPE::INPUT_MUTEX].notify_all();
}

void ExpertDispatcher::RegisterExpert(
    int layer_idx, int expert_idx, const std::vector<std::uint32_t>& tensor_ids,
    std::string jit_path) {
  NodePtr cached_node = nullptr;
  for (auto tensor_id : tensor_ids) {
    auto node = kTopologyHandle->GetNodeFromTensorID(tensor_id);
    if (cached_node == nullptr) {
      cached_node = node;
      experts_[expert_idx][layer_idx]->node = node;
      // experts_[expert_idx][layer_idx]->jit_module =
      //     new torch::jit::script::Module(torch::jit::load(jit_path));
    } else if (cached_node != node) {
      DLOG_FATAL("RegisterExpert: tensor_id has multiple nodes", tensor_id);
    }
  }
  if (cached_node != nullptr && kExpertResidencyManager) {
    kExpertResidencyManager->RegisterExpertKey(cached_node->id, layer_idx,
                                               expert_idx);
  }
}

void ExpertDispatcher::NotifyFetchStart() {
  FlushGroupedExperts();
  for (int i = 0; i < kNumDevices(); ++i) {
    // std::unique_lock<std::mutex> lock(input_mutex_[i]);
    input_queue_[i].NotifyAll();
  }
}

void ExpertDispatcher::ClearExpertCacheCounts() {
  for (auto& expert : experts_) {
    for (auto& expert_node : expert) {
      if (expert_node->node == nullptr) {
        continue;
      }
      expert_node->node->incache_visit_count = 0;
    }
  }
  cache_hit_count_.store(0, std::memory_order_relaxed);
  cache_access_count_.store(0, std::memory_order_relaxed);
}

std::int64_t ExpertDispatcher::GetCacheOccupancyBytes() {
  std::int64_t total = 0;
  for (auto& gpu_cache : cached_experts_) {
    for (auto key : gpu_cache) {
      int layer_idx = static_cast<int>(key >> 32);
      int expert_idx = static_cast<int>(key & 0xFFFFFFFF);
      if (expert_idx < 0 || expert_idx >= static_cast<int>(experts_.size())) {
        continue;
      }
      if (layer_idx < 0 ||
          layer_idx >= static_cast<int>(experts_[expert_idx].size())) {
        continue;
      }
      auto& expert_node = experts_[expert_idx][layer_idx];
      if (expert_node && expert_node->node) {
        total += expert_node->node->byte_size;
      }
    }
  }
  return total;
}

std::int64_t ExpertDispatcher::GetCacheOccupancyBytes(int device_id) {
  std::int64_t total = 0;
  if (device_id < 0 || device_id >= static_cast<int>(cached_experts_.size())) {
    return total;
  }
  for (auto key : cached_experts_[device_id]) {
    int layer_idx = static_cast<int>(key >> 32);
    int expert_idx = static_cast<int>(key & 0xFFFFFFFF);
    if (expert_idx < 0 || expert_idx >= static_cast<int>(experts_.size())) {
      continue;
    }
    if (layer_idx < 0 ||
        layer_idx >= static_cast<int>(experts_[expert_idx].size())) {
      continue;
    }
    auto& expert_node = experts_[expert_idx][layer_idx];
    if (expert_node && expert_node->node) {
      total += expert_node->node->byte_size;
    }
  }
  return total;
}

ExpertDispatcher::ResizeToken ExpertDispatcher::BeginMemoryResize(
    int device_id, int timeout_ms) {
  ResizeToken token;
  token.device_id = device_id;
  if (device_id < 0 ||
      device_id >= static_cast<int>(admissions_paused_.size())) {
    token.ready = false;
    token.reason = "invalid_device";
    return token;
  }

  {
    std::lock_guard<std::mutex> lock(resize_mutex_);
    admissions_paused_[device_id] = 1;
  }

  auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  {
    std::unique_lock<std::mutex> lock(resize_mutex_);
    bool drained = resize_cv_.wait_until(lock, deadline, [&] {
      return input_queue_[device_id].Empty() &&
             exec_queue_[device_id].Empty() &&
             pending_by_device_[device_id] == 0 &&
             active_fetch_workers_[device_id] == 0 &&
             active_exec_workers_[device_id] == 0;
    });
    if (!drained) {
      admissions_paused_[device_id] = 0;
      lock.unlock();
      resize_cv_.notify_all();
      token.ready = false;
      token.reason = "dispatcher_drain_timeout";
      return token;
    }
  }

  cudaEvent_t fetch_event = nullptr;
  std::vector<cudaEvent_t> exec_events;
  {
    // Create each event with the device of the stream it is recorded on
    // current (all of these streams belong to device_id).
    c10::cuda::CUDAGuard device_guard(device_id);
    cudaEventCreateWithFlags(&fetch_event, cudaEventDefault);
    cudaEventRecord(fetch_event, fetch_streams_[device_id]);

    for (int thread_idx = 0;
         thread_idx < static_cast<int>(exec_streams_.size()); ++thread_idx) {
      if (thread_idx % kNumDevices() != device_id) continue;
      cudaEvent_t exec_event = nullptr;
      cudaEventCreateWithFlags(&exec_event, cudaEventDefault);
      cudaEventRecord(exec_event, exec_streams_[thread_idx]);
      exec_events.push_back(exec_event);
    }
  }

  bool events_complete = false;
  while (std::chrono::steady_clock::now() < deadline) {
    bool all_done = (cudaEventQuery(fetch_event) == cudaSuccess);
    for (auto ev : exec_events) {
      all_done = all_done && (cudaEventQuery(ev) == cudaSuccess);
    }
    if (all_done) {
      events_complete = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }

  cudaEventDestroy(fetch_event);
  for (auto ev : exec_events) {
    cudaEventDestroy(ev);
  }

  if (!events_complete) {
    std::lock_guard<std::mutex> lock(resize_mutex_);
    admissions_paused_[device_id] = 0;
    resize_cv_.notify_all();
    token.ready = false;
    token.reason = "cuda_stream_barrier_timeout";
    return token;
  }

  std::lock_guard<std::mutex> lock(resize_mutex_);
  token.id = next_resize_token_id_++;
  token.ready = true;
  token.reason = "ready";
  return token;
}

void ExpertDispatcher::EndMemoryResize(const ResizeToken& token) {
  if (token.device_id < 0 ||
      token.device_id >= static_cast<int>(admissions_paused_.size())) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(resize_mutex_);
    admissions_paused_[token.device_id] = 0;
  }
  resize_cv_.notify_all();
}

void ExpertDispatcher::SetCacheLimit(int device_id, std::int64_t target_bytes,
                                     const ResizeToken& token) {
  if (device_id < 0 ||
      device_id >= static_cast<int>(cache_limit_bytes_.size())) {
    return;
  }
  if (!token.ready || token.device_id != device_id) {
    DLOG_FATAL(
        "ExpertDispatcher::SetCacheLimit: requires a live same-device resize "
        "token (device ",
        device_id, ")");
  }

  std::lock_guard<std::mutex> lock(cache_mutex_[device_id]);
  cache_limit_bytes_[device_id] = target_bytes;
  std::int64_t occupancy = GetCacheOccupancyBytes(device_id);
  std::int64_t free_bytes = std::max<std::int64_t>(0, target_bytes - occupancy);
  (void)free_bytes;
  cache_cv_[device_id].notify_all();
}

double ExpertDispatcher::GetCacheHitRate() const {
  std::uint64_t access = cache_access_count_.load(std::memory_order_relaxed);
  if (access == 0) {
    return 0.0;
  }
  std::uint64_t hits = cache_hit_count_.load(std::memory_order_relaxed);
  return static_cast<double>(hits) / static_cast<double>(access);
}

std::vector<std::uint8_t> ExpertDispatcher::ResidentOnGpu(int layer_idx) const {
  std::vector<std::uint8_t> residency;
  if (layer_idx < 0 || experts_.empty()) {
    return residency;
  }
  residency.reserve(static_cast<std::size_t>(num_experts_));
  for (int expert_idx = 0; expert_idx < num_experts_; ++expert_idx) {
    if (expert_idx >= static_cast<int>(experts_.size())) {
      return {};
    }
    const auto& expert_list = experts_[expert_idx];
    if (layer_idx >= static_cast<int>(expert_list.size())) {
      return {};
    }
    const auto& expert_node = expert_list[layer_idx];
    if (!expert_node || !expert_node->node) {
      return {};
    }
    residency.push_back(
        expert_node->node->resident_on_gpu.load(std::memory_order_acquire) ? 1
                                                                           : 0);
  }
  return residency;
}

// void ExpertDispatcher::GPUThreadFunc(int gpu_id) {
//   while (!main_thread_stop_flag_.load()) {
//   }
// }

ExpertNodePtr ExpertDispatcher::FindExpertEvict(int gpu_id) {
  uint64_t min_visit_count = INT_MAX;
  ExpertNodePtr evict_expert_node = nullptr;

  for (auto& key : cached_experts_[gpu_id]) {
    auto layer_idx = key >> 32;
    auto expert_idx = key & 0xFFFFFFFF;
    auto node = experts_[expert_idx][layer_idx]->node;
    if (node == nullptr) continue;
    if (node->device.is_cuda() && node->incache_visit_count < min_visit_count &&
        node->pending_dispatches.load(std::memory_order_acquire) == 0 &&
        node->exec_state.load(std::memory_order_acquire) ==
            NodeExecState::IDLE) {
      evict_expert_node = experts_[expert_idx][layer_idx];
      min_visit_count = node->incache_visit_count;
    }
  }
  return evict_expert_node;
}

bool ExpertDispatcher::ApplyPrecisionTarget(const ExpertNodePtr& expert_node,
                                            int gpu_id) {
  if (!expert_node || gpu_id < 0 || kExpertResidencyManager == nullptr ||
      kDemandResidencyClient == nullptr) {
    return true;
  }
  const auto logical_key =
      LogicalExpertKey(expert_node->layer_idx, expert_node->expert_idx);
  ResidencyVariant destination;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto target = precision_targets_.find(logical_key);
    if (target == precision_targets_.end()) {
      destination = ResidencyVariant{
          ResidencyVariantKey{logical_key, ExpertFormat::BF16, 0},
          expert_node->node, expert_node->node->byte_size,
          expert_node->node->byte_size, 0};
    } else {
      const auto variant = registered_variants_.find(target->second);
      if (variant == registered_variants_.end()) return false;
      destination = variant->second;
    }
  }
  kExpertResidencyManager->RegisterVariant(destination);
  const auto active =
      kExpertResidencyManager->ActiveGeneration(gpu_id, logical_key);
  if (active.has_value() && *active == destination.key) {
    ++representation_hits_;
    return true;
  }
  ++representation_misses_;

  ResidencyTicket transaction =
      active.has_value()
          ? kDemandResidencyClient->BeginTransition(*active, destination,
                                                    gpu_id, ExpertPhase::MIXED)
          : kDemandResidencyClient->BeginAdmission(
                destination, gpu_id, ExpertPhase::MIXED, AdmissionMode::CACHE);
  if (!transaction.valid) return false;
  if (transaction.reserved_victim_key.has_value() &&
      !kExpertResidencyManager->EvictReserved(transaction)) {
    kExpertResidencyManager->AbortTransaction(transaction);
    return false;
  }

  try {
    cudaEvent_t transfer_done = nullptr;
    destination.node->SetDevice(CUDA_DEVICE(gpu_id), true,
                                fetch_streams_[gpu_id], &transfer_done);
    if (transfer_done != nullptr) {
      cudaEventSynchronize(transfer_done);
      kCudaEventPool->Release(transfer_done);
    }
  } catch (const std::exception&) {
    kExpertResidencyManager->AbortTransaction(transaction);
    ++transition_failed_count_;
    return false;
  }
  if (!kExpertResidencyManager->CommitTransaction(transaction)) return false;
  h2d_payload_bytes_ += destination.payload_bytes;
  ++h2d_transfers_;
  if (active.has_value()) {
    if (static_cast<int>(destination.key.format) <
        static_cast<int>(active->format)) {
      ++promotions_;
    } else if (static_cast<int>(destination.key.format) >
               static_cast<int>(active->format)) {
      ++demotions_;
    }
  }
  expert_node->node = destination.node;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    active_format_ = FormatName(destination.key.format);
    ++published_generation_;
  }
  return true;
}

void ExpertDispatcher::GPUFetchFunc(int gpu_id) {
#ifndef NVTX_DISABLE
  nvtx3::scoped_range r("gpu_fetch");
#endif
  cudaSetDevice(gpu_id);
  cudaStream_t stream = fetch_streams_[gpu_id];

  while (!main_thread_stop_flag_.load(std::memory_order_acquire)) {
    // std::unique_lock<std::mutex> lock(mutexes_[MUTEX_TYPE::INPUT_MUTEX]);
    // if (cache_ == nullptr) {
    //   auto cache_limit =
    //   kDeviceMemoryPool->GetSparseCacheLimit(torch::Device(torch::kCUDA,
    //   gpu_id));
    //   // get any one expert size
    //   auto num_layers = experts_[0].size();
    //   auto num_experts = experts_.size();
    //   auto expert_node = experts_[num_layers-1][num_experts-1];

    //   int cache_capacity = cache_limit / expert_node->node->byte_size;
    //   cache_capacity_ = cache_capacity;
    // }
    // std::unique_lock<std::mutex> lock(input_mutex_[gpu_id]);
    // input_cv_[gpu_id].wait(lock, [&] { return !input_queue_[gpu_id].empty();
    // });

    // CallArgs args = std::move(input_queue_[gpu_id].front());
    // input_queue_[gpu_id].pop_front();

    // lock.unlock();
    CallArgs args;
    if (!input_queue_[gpu_id].Pop(args)) {
      break;
    }

    {
      std::lock_guard<std::mutex> lock(resize_mutex_);
      active_fetch_workers_[gpu_id] += 1;
      // Fetch is the first worker to handle an input-queue item, so it owns
      // the pending decrement. Items it forwards to exec are flagged so the
      // exec worker does not decrement a second time.
      if (pending_by_device_[gpu_id] > 0) {
        pending_by_device_[gpu_id] -= 1;
      }
    }
    struct FetchWorkerGuard {
      ExpertDispatcher* self;
      int gpu_id;
      ~FetchWorkerGuard() {
        std::lock_guard<std::mutex> lock(self->resize_mutex_);
        self->active_fetch_workers_[gpu_id] -= 1;
        self->resize_cv_.notify_all();
      }
    } fetch_guard{this, gpu_id};

    FailureContext failure;
    failure.gpu_id = gpu_id;
    try {
      int fetch_fault = static_cast<int>(DispatchFaultPoint::FETCH_WORKER);
      if (dispatch_fault_for_test_.compare_exchange_strong(
              fetch_fault, 0, std::memory_order_acq_rel)) {
        throw std::runtime_error("injected fetch failure");
      }

      // Fetch uses only the metadata stamped in Enqueue (before the input
      // queue push), never hidden_states_: a late item of a failed generation
      // must not describe the retry's inputs.
      auto device = CUDA_DEVICE(gpu_id);
      auto original_device = args.input_device;
      int64_t layer_idx = args.layer_idx;
      int64_t expert_idx = args.expert_idx;
      int64_t batch_size = args.batch_size;

      auto expert_node = experts_[expert_idx][layer_idx];
      failure.expert_node = expert_node;

      if (args.wait_for_prefetch) {
        while (expert_node->node->exec_state.load(std::memory_order_acquire) !=
                   NodeExecState::IDLE &&
               !main_thread_stop_flag_.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        if (main_thread_stop_flag_.load(std::memory_order_acquire)) break;
        {
          auto expected = NodeExecState::IDLE;
          expert_node->node->exec_state.compare_exchange_strong(
              expected, NodeExecState::FETCHING, std::memory_order_acq_rel);
        }
        expert_node->node->pending_dispatches.fetch_sub(
            1, std::memory_order_acq_rel);
        if (expert_node->node->device.is_cuda()) {
          expert_node->node->incache_visit_count += 1;
          expert_node->SetTensorsFromBlob(expert_node->node->device);
          ExecArgs exec_args;
          exec_args.expert_node = expert_node;
          exec_args.out_gpu_id = original_device.index();
          exec_args.out_dtype = args.out_dtype;
          exec_args.evict = false;
          exec_args.hit = true;
          exec_args.generation = args.generation;
          if (kExpertResidencyManager &&
              kExpertResidencyManager->ManagedResidency()) {
            kExpertResidencyManager->RecordAccess(expert_node->node, args.phase,
                                                  true);
            exec_args.residency_lease = kExpertResidencyManager->AcquireLease(
                expert_node->node, LeaseKind::DEMAND);
          }
          exec_args.invocation_id = args.invocation_id;
          cache_hit_count_.fetch_add(1, std::memory_order_relaxed);
          cache_access_count_.fetch_add(1, std::memory_order_relaxed);
          exec_args.transfer_event = nullptr;
          exec_args.pending_counted_down = true;
          if (manager_enabled_ && kExpertResidencyManager != nullptr) {
            auto active = kExpertResidencyManager->ActiveGeneration(
                gpu_id, LogicalExpertKey(layer_idx, expert_idx));
            if (active.has_value()) {
              exec_args.execution_key = *active;
              exec_args.execution_lease_id =
                  kDemandResidencyClient->AcquireLease(*active,
                                                       LeaseKind::EXECUTION);
            }
          }
          PushOrThrow(exec_queue_[gpu_id], exec_args, "exec queue");
          continue;
        }
      }

      bool cache_hit = expert_node->node->device.is_cuda();
      const bool managed = kExpertResidencyManager &&
                           kExpertResidencyManager->ManagedResidency();
      ResidencyTicket residency_ticket;

      if (managed && !cache_hit) {
        TORCH_CHECK(kExpertResidencyManager->IsCapacityConfigured(gpu_id),
                    "expert residency capacity is not configured for gpu ",
                    gpu_id);
        while (!main_thread_stop_flag_.load(std::memory_order_acquire)) {
          residency_ticket = kExpertResidencyManager->BeginAdmission(
              expert_node->node, gpu_id, args.phase,
              kExpertResidencyManager->AdmissionFor(args.phase),
              AdmissionSource::DEMAND);
          if (residency_ticket.valid &&
              (residency_ticket.reserved_victim == nullptr ||
               kExpertResidencyManager->EvictReserved(residency_ticket))) {
            break;
          }
          // No victim yet, or the reserved one was dispatched or leased
          // after it was picked: release the reservation and pick again.
          if (residency_ticket.valid) {
            kExpertResidencyManager->AbortAdmission(residency_ticket);
          }
          std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        if (main_thread_stop_flag_.load(std::memory_order_acquire)) break;
        expert_node->node->is_overflow = residency_ticket.transient;
      }

      // std::cerr << "ExpertDispatcher::GPUFetchFunc: gpu_id " << gpu_id
      //           << " layer_idx " << layer_idx << " expert_idx " << expert_idx
      //           << " cache_hit " << cache_hit << " node "
      //           << expert_node->node->device.str() << std::endl;
      DLOG_DEBUG("ExpertDispatcher::GPUFetchFunc: gpu_id ", gpu_id,
                 " layer_idx ", layer_idx, " expert_idx ", expert_idx,
                 "cache_hit ", cache_hit, "cache_size ", cache_sizes_[gpu_id],
                 " incache count ", cached_experts_[gpu_id].size());

      if (!managed && !cache_hit &&
          cache_sizes_[gpu_id] < expert_node->node->byte_size) {
        if (batch_size > 1) {
          // force fetch to GPU regardless of cache size, only for prefill
          // only one extra cache slot for prefill
          DLOG_DEBUG("overloading expert cache: gpu_id ", gpu_id,
                     " cache size ", cache_sizes_[gpu_id], " incache count ",
                     cached_experts_[gpu_id].size(), " layer_idx ", layer_idx,
                     " expert_idx ", expert_idx);
          while (gpu_overload_[gpu_id].load(std::memory_order_acquire) &&
                 !main_thread_stop_flag_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::microseconds(1));
          }
          if (main_thread_stop_flag_.load(std::memory_order_acquire)) {
            break;
          }
          gpu_overload_[gpu_id].store(true, std::memory_order_release);
          failure.overload_owned = true;
        } else {
          // find the expert in gpu and min incache_visit_count
          ExpertNodePtr evict_expert_node = FindExpertEvict(gpu_id);
          if (evict_expert_node == nullptr) {
            // wait for notification that cache is available
            DLOG_WARN(
                "All cached expert locked, waiting for cache to be available. "
                "gpu_id ",
                gpu_id, " cache size ", cache_sizes_[gpu_id], " incache count ",
                cached_experts_[gpu_id].size(), " layer_idx ", layer_idx,
                " expert_idx ", expert_idx);
            {
              std::unique_lock<std::mutex> lock(cache_mutex_[gpu_id]);
              cache_cv_[gpu_id].wait(lock, [&] {
                return main_thread_stop_flag_.load(std::memory_order_acquire) ||
                       FindExpertEvict(gpu_id) != nullptr;
              });
            }
            if (main_thread_stop_flag_.load(std::memory_order_acquire)) break;
            evict_expert_node = FindExpertEvict(gpu_id);
          }
          // auto num_layers = experts_[0].size();
          // auto num_experts = experts_.size();

          // for (size_t i = 0; i < num_experts; ++i) {
          //   for (size_t j = 0; j < num_layers; ++j) {
          // auto node = experts_[i][j]->node;
          // if (node == nullptr) {
          //   // std::cerr << "ExpertDispatcher::GPUFetchFunc: node is nullptr"
          //   //           << " layer_idx " << j << " expert_idx " << i <<
          //   //           std::endl;
          //   continue;
          // }
          // if (node->device.is_cuda() &&
          //     node->incache_visit_count < min_visit_count &&
          //     node->mutex.try_lock()) {
          //   evict_node = node;
          //   min_visit_count = node->incache_visit_count;
          //   node->mutex.unlock();
          //   // std::cerr << "ExpertDispatcher::GPUFetchFunc: evict node "
          //   //           << evict_node->device.str() << " incache_visit_count
          //   "
          //   //           << min_visit_count << std::endl;
          // }
          //   }
          // }
          if (evict_expert_node == nullptr) {
            for (int retry = 0;
                 retry < 100 && evict_expert_node == nullptr &&
                 !main_thread_stop_flag_.load(std::memory_order_acquire);
                 ++retry) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
              evict_expert_node = FindExpertEvict(gpu_id);
            }
            if (main_thread_stop_flag_.load(std::memory_order_acquire)) break;
            DLOG_FATAL_IF(
                evict_expert_node == nullptr,
                "ExpertDispatcher::GPUFetchFunc: evict_node is nullptr after "
                "retries, gpu_id",
                gpu_id, "cache size", cache_sizes_[gpu_id], "in cache count",
                cached_experts_[gpu_id].size());
          }

          DLOG_DEBUG("evicting expert: gpu_id ", gpu_id, " cache size ",
                     cache_sizes_[gpu_id], " incache count ",
                     cached_experts_[gpu_id].size(), " layer_idx ", layer_idx,
                     " expert_idx ", expert_idx);

          auto evict_node = evict_expert_node->node;
          evict_node->SetDevice(evict_node->default_host);
          cache_sizes_[gpu_id] += evict_node->byte_size;
          int64_t evict_layer_idx = evict_expert_node->layer_idx;
          int64_t evict_expert_idx = evict_expert_node->expert_idx;

          // std::lock_guard<std::mutex> lock(cache_mutex_[gpu_id]);
          uint64_t evict_key = (evict_layer_idx << 32) + evict_expert_idx;
          auto it = cached_experts_[gpu_id].find(evict_key);
          if (it != cached_experts_[gpu_id].end()) {
            cached_experts_[gpu_id].erase(it);
          } else {
            DLOG_FATAL(
                "ExpertDispatcher::GPUFetchFunc: evict_key not found. "
                "layer_idx ",
                evict_layer_idx, " expert_idx ", evict_expert_idx);
          }
        }
      }

      if (!managed && !gpu_overload_[gpu_id].load(std::memory_order_acquire)) {
        cache_sizes_[gpu_id] -= expert_node->node->byte_size;
        failure.cache_slot_reserved = true;
        uint64_t key = (layer_idx << 32) + expert_idx;
        cached_experts_[gpu_id].insert(key);
        failure.cache_key_inserted = true;
      }

      cudaEvent_t transfer_done = nullptr;
      expert_node->node->SetDevice(device, true, stream, &transfer_done);
      expert_node->node->incache_visit_count += 1;
      expert_node->SetTensorsFromBlob(device);
      // module_->SetTensorsFromIds(expert_node->node->tensor_ids);

      // std::cerr << "ExpertDispatcher::GPUFetchFunc: move to device gpu_id "
      //           << gpu_id << " layer_idx " << layer_idx << " expert_idx "
      //           << expert_idx << " node "
      //           << expert_node->node->device.str() << std::endl;

      // DLOG_TRACE("ExpertDispatcher::GPUFetchFunc gpu_id ", gpu_id, "layer_idx
      // ",
      //            layer_idx, "expert_idx ", expert_idx, "input ",
      //            input.device().str(), "node ",
      //            expert_node->node->device.str());
      {
        ExecArgs exec_args;
        // exec_args.hidden_states = std::move(input);
        exec_args.expert_node = expert_node;
        exec_args.out_gpu_id = original_device.index();
        exec_args.out_dtype = args.out_dtype;
        exec_args.evict = gpu_overload_[gpu_id].load(std::memory_order_acquire);
        if (managed) {
          if (residency_ticket.valid &&
              residency_ticket.outcome != AdmissionOutcome::ALREADY_RESIDENT) {
            TORCH_CHECK(
                kExpertResidencyManager->CommitAdmission(residency_ticket),
                "failed to commit expert admission");
          }
          kExpertResidencyManager->RecordAccess(expert_node->node, args.phase,
                                                cache_hit);
          exec_args.residency_lease = kExpertResidencyManager->AcquireLease(
              expert_node->node, LeaseKind::DEMAND);
          exec_args.managed_transient = residency_ticket.transient;
          exec_args.evict = residency_ticket.transient;
        }
        exec_args.hit = cache_hit;
        exec_args.generation = args.generation;
        exec_args.invocation_id = args.invocation_id;
        exec_args.cache_slot_reserved = failure.cache_slot_reserved;
        exec_args.cache_key_inserted = failure.cache_key_inserted;
        cache_access_count_.fetch_add(1, std::memory_order_relaxed);
        if (cache_hit) cache_hit_count_.fetch_add(1, std::memory_order_relaxed);
        exec_args.transfer_event = transfer_done;
        exec_args.pending_counted_down = true;
        if (manager_enabled_ && kExpertResidencyManager != nullptr) {
          auto active = kExpertResidencyManager->ActiveGeneration(
              gpu_id, LogicalExpertKey(layer_idx, expert_idx));
          if (active.has_value()) {
            exec_args.execution_key = *active;
            exec_args.execution_lease_id = kDemandResidencyClient->AcquireLease(
                *active, LeaseKind::EXECUTION);
          }
        }

        // std::lock_guard<std::mutex> lock(exec_mutex_[gpu_id]);
        // exec_queue_[gpu_id].emplace_back(std::move(exec_args));
        PushOrThrow(exec_queue_[gpu_id], exec_args, "exec queue");
      }
      // exec_cv_[gpu_id].notify_all();
    } catch (...) {
      FailDispatch(args.generation, std::current_exception(), {failure});
    }
  }
}

void ExpertDispatcher::GPUExecFunc(int gpu_id, int thread_idx) {
  cudaSetDevice(gpu_id);
  cudaStream_t stream = exec_streams_[thread_idx];

  thread_local WorkerTiming timing;

  while (!main_thread_stop_flag_.load(std::memory_order_acquire)) {
    ExecArgs args;
    if (!exec_queue_[gpu_id].Pop(args)) {
      break;
    }

    {
      std::lock_guard<std::mutex> lock(resize_mutex_);
      active_exec_workers_[gpu_id] += 1;
      // Direct cache-hit items reach exec without passing through the fetch
      // worker, so exec owns their pending decrement. Fetch-forwarded items
      // were already decremented by the fetch worker.
      const std::int64_t items =
          args.group ? static_cast<std::int64_t>(args.group->members.size())
                     : (args.pending_counted_down ? 0 : 1);
      pending_by_device_[gpu_id] =
          std::max<std::int64_t>(0, pending_by_device_[gpu_id] - items);
    }
    struct ExecWorkerGuard {
      ExpertDispatcher* self;
      int gpu_id;
      ~ExecWorkerGuard() {
        std::lock_guard<std::mutex> lock(self->resize_mutex_);
        self->active_exec_workers_[gpu_id] -= 1;
        self->resize_cv_.notify_all();
      }
    } exec_guard{this, gpu_id};

    // Keep the current inputs alive for the whole item so SetInputs cannot
    // replace hidden_states_/router_mask_/router_weight_ or re-record the
    // input-ready event between the stale check and the reads below.
    // Lock order: input_lifetime_mutex_ -> accum_mutex_ -> route_state_mutex_.
    std::shared_lock<std::shared_mutex> input_lock(input_lifetime_mutex_);

    if (args.group) {
      GroupedExec(args, gpu_id, stream);
      continue;
    }
    if (args.expert_node == nullptr) {
      continue;
    }
    // A failed dispatch zeroes pending_ while its items may still be queued
    // (or just popped); SetInputs may then start the next generation and
    // re-record the input-ready event / replace the input tensors. Drop such
    // an item before it waits on that event or reads those tensors.
    if (IsStaleGeneration(args.generation)) {
      DropStaleExecArgs(args, gpu_id);
      continue;
    }

    bool timing_enabled =
        overlap_timing_enabled_.load(std::memory_order_acquire);
    if (timing_enabled) {
      timing.LazyInit(stream, 4);
      std::vector<ExpertComputeSample> ready;
      timing.Poll(&ready);
      if (!ready.empty()) {
        std::lock_guard<std::mutex> lock(compute_samples_mutex_);
        for (auto& s : ready) compute_samples_.push_back(s);
      }
    }

    WorkerTiming::Pair* timing_pair = nullptr;
    FailureContext failure{
        args.expert_node,        gpu_id,     args.cache_slot_reserved,
        args.cache_key_inserted, args.evict,
    };
    // Releases everything this item owns besides the node: its transfer event,
    // its residency/execution leases and the transient overload flag. Called
    // exactly once per item, either from the catch below or when OutputFunc
    // reports a failed dispatch.
    const auto release_item = [&]() noexcept {
      if (args.transfer_event != nullptr) {
        kCudaEventPool->Release(args.transfer_event);
        args.transfer_event = nullptr;
      }
      if (args.execution_lease_id != 0 && kDemandResidencyClient != nullptr) {
        kDemandResidencyClient->ReleaseLease(args.execution_lease_id);
        args.execution_lease_id = 0;
      }
      if (args.residency_lease != 0 && kExpertResidencyManager) {
        kExpertResidencyManager->ReleaseLease(args.residency_lease);
        args.residency_lease = 0;
      }
      if (args.managed_transient) {
        args.expert_node->node->is_overflow = false;
      }
    };
    try {
      int exec_fault = static_cast<int>(DispatchFaultPoint::EXEC_WORKER);
      if (dispatch_fault_for_test_.compare_exchange_strong(
              exec_fault, 0, std::memory_order_acq_rel)) {
        throw std::runtime_error("injected exec failure");
      }

      c10::cuda::CUDAStream torch_stream =
          c10::cuda::getStreamFromExternal(stream, gpu_id);
      c10::cuda::CUDAStreamGuard guard(torch_stream);

      if (args.transfer_event != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, args.transfer_event, 0));
        kCudaEventPool->Release(args.transfer_event);
        args.transfer_event = nullptr;
      }

      int64_t batch_size = hidden_states_.size(0);
      auto device = CUDA_DEVICE(gpu_id);
      auto expert_idx = args.expert_node->expert_idx;

      // Order the exec stream after the producer stream that wrote
      // hidden_states_/router_mask_ (recorded in SetInputs).
      if (cudaEvent_t input_ready = InputReadyEvent()) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, input_ready, 0));
        const int input_device = input_device_.load(std::memory_order_acquire);
        if (input_device != gpu_id) {
          // hidden_states_/router_mask_ live on another device and are read
          // below on that device's current stream (the caller thread's
          // stream is not ours), so order that stream after the producer too.
          // (stream handle 0 is per-device: make that device current.)
          c10::cuda::CUDAGuard input_guard(input_device);
          CUDA_CHECK(cudaStreamWaitEvent(
              c10::cuda::getCurrentCUDAStream(input_device).stream(),
              input_ready, 0));
        }
      }

      auto token_mask = router_mask_.index({"...", expert_idx});
      torch::Tensor input = (batch_size == 1)
                                ? hidden_states_.to(device)
                                : hidden_states_.index({token_mask}).to(device);

      std::optional<ExpertExecutionDescriptor> descriptor;
      if (manager_enabled_ && kExpertResidencyManager != nullptr) {
        auto active = kExpertResidencyManager->ActiveGeneration(
            gpu_id, LogicalExpertKey(args.expert_node->layer_idx,
                                     args.expert_node->expert_idx));
        if (active.has_value()) {
          std::lock_guard<std::mutex> lock(mutex_);
          const auto found = execution_descriptors_.find(*active);
          if (found != execution_descriptors_.end()) descriptor = found->second;
        }
      }
      if (descriptor.has_value()) {
        modules_[thread_idx]->SetRepresentation(*descriptor);
        modules_[thread_idx]->PrepareRepresentation(stream);
      } else {
        modules_[thread_idx]->SetTensorsFromIds(
            args.expert_node->node->tensor_ids);
      }

      if (fp8_in_store_) {
        int64_t layer_idx = args.expert_node->layer_idx;
        int64_t expert_idx_val = args.expert_node->expert_idx;
        // Use the per-device GPU-resident fp32 scales cached at SetScales
        // time; uploading CPU scales here would be a synchronizing pageable
        // H2D copy per weight per execution (#285).
        const auto& device_scales = (gpu_id < (int)fp8_scales_gpu_.size())
                                        ? fp8_scales_gpu_[gpu_id]
                                        : fp8_scales_;
        if (layer_idx < (int64_t)device_scales.size() &&
            expert_idx_val < (int64_t)device_scales[layer_idx].size()) {
          modules_[thread_idx]->SetFp8Scales(
              device_scales[layer_idx][expert_idx_val]);
          modules_[thread_idx]->DequantFp8Params(stream);
        }
      }

      if (expert_type_ == GPT_OSS_MOE_DENSE_ACT_DENSE) {
        modules_[thread_idx]->DequantMxfp4Params(stream, gptoss_mxfp4_pro6000_);
      }

      cudaEvent_t kernel_start = nullptr;
      cudaEvent_t kernel_stop = nullptr;
      if (timing_enabled && args.invocation_id != 0) {
        timing_pair = timing.AcquireFree();
        if (timing_pair != nullptr) {
          kernel_start = timing_pair->start;
          kernel_stop = timing_pair->stop;
          timing_pair->pending.sample = ExpertComputeSample{};
          timing_pair->pending.sample.invocation_id = args.invocation_id;
          timing_pair->pending.sample.layer_id = args.expert_node->layer_idx;
          timing_pair->pending.sample.expert_id = args.expert_node->expert_idx;
          timing_pair->pending.sample.gpu_id = gpu_id;
        }
      }

      torch::Tensor output;
      {
#ifndef NVTX_DISABLE
        nvtx3::scoped_range r("expert_compute");
#endif
        output = modules_[thread_idx]->forward(input, stream, kernel_start,
                                               kernel_stop);
      }
      std::int64_t forward_return_host_ns = SteadyNowNs();
      const bool output_ok =
          OutputFunc(args, output, token_mask, gpu_id, stream);
      std::int64_t output_complete_host_ns = SteadyNowNs();
      if (!output_ok) {
        // OutputFunc failed the dispatch (it drained exec_stream before
        // restoring the node). Release this item's event and leases once
        // here instead of falling through as if the output had succeeded.
        if (timing_pair != nullptr) {
          timing.Quarantine(*timing_pair);
          timing_pair = nullptr;
        }
        if (!retirement_quarantined_.load(std::memory_order_acquire)) {
          release_item();
        }
        continue;
      }

      if (timing_pair != nullptr) {
        timing_pair->pending.forward_return_host_ns = forward_return_host_ns;
        timing_pair->pending.output_complete_host_ns = output_complete_host_ns;
        timing_pair->state = WorkerTiming::Pair::State::kPending;
      }
    } catch (...) {
      if (timing_pair != nullptr) {
        timing.Quarantine(*timing_pair);
      }
      release_item();
      FailDispatch(args.generation, std::current_exception(), {failure});
    }
  }

  timing.Destroy();
}

bool ExpertDispatcher::IsStaleGeneration(std::uint64_t generation) const {
  return current_generation_.load(std::memory_order_acquire) != generation ||
         failed_generation_.load(std::memory_order_acquire) == generation;
}

// Drops an item whose generation was failed or superseded before it waits on
// any event or reads hidden_states_/router_*_ (which by now may belong to a
// newer dispatch). Mirrors what the failure path of GPUExecFunc releases for
// its own item (transfer event, leases, transient flag) and restores the
// node / cache state through RestoreFailureContext. It never touches pending_:
// FailDispatch already zeroed the failed generation's count and the new
// generation's items are counted separately.
void ExpertDispatcher::DropStaleExecArgs(ExecArgs& args, int gpu_id) noexcept {
  stale_exec_items_dropped_.fetch_add(1, std::memory_order_relaxed);
  if (args.transfer_event != nullptr) {
    kCudaEventPool->Release(args.transfer_event);
    args.transfer_event = nullptr;
  }
  if (args.execution_lease_id != 0 && kDemandResidencyClient != nullptr) {
    kDemandResidencyClient->ReleaseLease(args.execution_lease_id);
    args.execution_lease_id = 0;
  }
  if (args.residency_lease != 0 && kExpertResidencyManager) {
    kExpertResidencyManager->ReleaseLease(args.residency_lease);
    args.residency_lease = 0;
  }
  if (args.managed_transient && args.expert_node != nullptr &&
      args.expert_node->node != nullptr) {
    args.expert_node->node->is_overflow = false;
  }
  RestoreFailureContext(FailureContext{args.expert_node, gpu_id,
                                       args.cache_slot_reserved,
                                       args.cache_key_inserted, args.evict});
}

bool ExpertDispatcher::OutputFunc(ExecArgs args, torch::Tensor output,
                                  torch::Tensor token_mask, int gpu_id,
                                  cudaStream_t exec_stream) noexcept {
  FailureContext failure{
      args.expert_node,        gpu_id,     args.cache_slot_reserved,
      args.cache_key_inserted, args.evict,
  };
  try {
    int output_fault = static_cast<int>(DispatchFaultPoint::OUTPUT);
    if (dispatch_fault_for_test_.compare_exchange_strong(
            output_fault, 0, std::memory_order_acq_rel)) {
      throw std::runtime_error("injected output failure");
    }

    auto output_device =
        (args.out_gpu_id < 0) ? CPU_DEVICE : CUDA_DEVICE(args.out_gpu_id);
    // Slot mode stores the expert output (any float dtype) with its own
    // conversion inside the store kernel; the atomic path converts here.
    torch::Tensor output_tensor = output.to(output_device);
    if (!accum_slot_active_.load(std::memory_order_acquire)) {
      output_tensor = output_tensor.to(torch::kFloat32);
    }

    int64_t expert_idx = args.expert_node->expert_idx;

    bool stale_straggler = false;
    {
      std::lock_guard<std::mutex> lock(accum_mutex_);
      // Drop stragglers from a failed or superseded generation: after
      // FailDispatch zeros pending_, a late worker must not accumulate into a
      // reused final_hidden_states_ or leave a stray completion event that
      // would trip the next dispatch's empty-events check. It still launches
      // the retirement callback below, which returns the expert node to IDLE
      // (and releases its leases) once the GPU work already queued on
      // exec_stream is done; without it the node would stay claimed and the
      // next dispatch of this expert would fail its exec_state CAS.
      stale_straggler = IsStaleGeneration(args.generation);
      if (!stale_straggler) {
        {
          // Record on the actual accumulator stream, including peer output.
          const auto exec = c10::cuda::getCurrentCUDAStream(
                                final_hidden_states_.device().index())
                                .unwrap();
          if (accum_slots_.defined()) {
            accum_slots_.record_stream(exec);
            accum_slot_index_.record_stream(exec);
          }
        }
        int64_t batch_size = hidden_states_.size(0);
        if (output_tensor.device() != final_hidden_states_.device()) {
          // Host-staging / overflow fallback can land an expert output on CPU
          // (out_gpu_id < 0) or on another GPU; co-locate with the accumulator
          // before combining, else add_ faults on a host/cross-device pointer.
          output_tensor = output_tensor.to(final_hidden_states_.device());
        }
        if (accum_slots_.defined()) {
          // Deterministic accumulation: one kernel stores float(output) *
          // router weight into this expert's own (token, rank) slots (or the
          // dump row for a rank beyond the slot count). Each pair is written
          // by exactly one expert, so no ordering between experts matters.
          torch::Tensor token_indices =
              batch_size == 1
                  ? zero_index_.at(final_hidden_states_.device().index())
                  : torch::nonzero(token_mask).squeeze(1);
          if (!output_tensor.is_contiguous()) {
            output_tensor = output_tensor.contiguous();
          }
          const auto out_type = output_tensor.scalar_type();
          if (out_type != torch::kFloat32 && out_type != torch::kBFloat16 &&
              out_type != torch::kFloat16) {
            output_tensor = output_tensor.to(torch::kFloat32);
          }
          const int acc_device_index = final_hidden_states_.device().index();
          accum_slot_store(
              output_tensor, token_indices, expert_idx, router_weight_,
              accum_slot_index_, accum_slots_, accum_slot_count_,
              c10::cuda::getCurrentCUDAStream(acc_device_index).stream());
        } else if (batch_size == 1) {
          output_tensor = output_tensor.to(torch::kFloat32);
          // index_add_ accumulates with atomics, so it is race-free against
          // other exec streams and the grouped kernel adding into the same row.
          final_hidden_states_.index_add_(
              0, zero_index_.at(final_hidden_states_.device().index()),
              output_tensor *
                  router_weight_.index({torch::indexing::Slice(), expert_idx})
                      .unsqueeze(1));
        } else {
          output_tensor = output_tensor.to(torch::kFloat32);
          auto token_indices = torch::nonzero(token_mask).squeeze(1);
          auto weights =
              router_weight_.index({token_mask, expert_idx}).unsqueeze(1);
          auto weighted_output = output_tensor * weights;
          final_hidden_states_.index_add_(0, token_indices, weighted_output);
        }

        const int acc_device = final_hidden_states_.device().index();
        if (acc_device != gpu_id) {
          // The accumulate ran on the accumulator device's current stream, not
          // on exec_stream (a stream of gpu_id). Chain exec_stream after it so
          // the completion event recorded on exec_stream below covers it.
          cudaEvent_t accumulated = kCudaEventPool->Acquire(acc_device);
          c10::cuda::CUDAGuard acc_guard(acc_device);  // stream 0 is per-device
          cudaError_t acc_status = cudaEventRecord(
              accumulated,
              c10::cuda::getCurrentCUDAStream(acc_device).stream());
          if (acc_status == cudaSuccess) {
            acc_status = cudaStreamWaitEvent(exec_stream, accumulated, 0);
          }
          kCudaEventPool->Release(accumulated);
          if (acc_status != cudaSuccess) {
            throw std::runtime_error(
                std::string("OutputFunc: cross-device accumulate ordering "
                            "failed: ") +
                cudaGetErrorString(acc_status));
          }
        }

        cudaEvent_t output_done = AcquireCompletionEvent(gpu_id);
        int event_fault =
            static_cast<int>(DispatchFaultPoint::COMPLETION_EVENT_RECORD);
        if (dispatch_fault_for_test_.compare_exchange_strong(
                event_fault, 0, std::memory_order_acq_rel)) {
          ReleaseCompletionEvent(output_done, gpu_id);
          throw std::runtime_error("injected completion_event failure");
        }
        cudaError_t record_status = cudaEventRecord(output_done, exec_stream);
        if (record_status != cudaSuccess) {
          ReleaseCompletionEvent(output_done, gpu_id);
          throw std::runtime_error(
              std::string("OutputFunc: cudaEventRecord failed: ") +
              cudaGetErrorString(record_status));
        }
        {
          std::lock_guard<std::mutex> state_lock(route_state_mutex_);
          completion_events_.push_back(
              CompletionEventRecord{output_done, args.generation, gpu_id});
          completion_events_outstanding_.fetch_add(1,
                                                   std::memory_order_relaxed);
        }
      }  // !stale_straggler
    }

    EnqueueRetirement(
        ExpertRetireArgs{this, args.expert_node, args.generation, gpu_id,
                         args.evict, args.managed_transient,
                         args.residency_lease, args.execution_lease_id,
                         args.execution_key},
        exec_stream);

    CompleteOne(args.generation);
    return true;
  } catch (...) {
    // The expert forward (and any accumulation) was already enqueued on
    // exec_stream, so it may still be reading this expert's device memory and
    // the dispatch's tensors. Publishing IDLE (FailDispatch) now would hand
    // the node to a new dispatch or eviction while that GPU work is still in
    // flight. Keep the node claimed and the leases held until the stream has
    // drained, then fail the dispatch; GPUExecFunc releases this item's
    // leases once we return false.
    if (exec_stream != nullptr) {
      cudaError_t sync_status = cudaStreamSynchronize(exec_stream);
      if (sync_status != cudaSuccess &&
          cudaDeviceSynchronize() != cudaSuccess) {
        // Completion cannot be proven. Keep the node claimed and its leases
        // pinned until teardown, as on the grouped error path.
        retirement_quarantined_.store(true, std::memory_order_release);
        DLOG_ERROR("OutputFunc: failed to drain GPU work: ",
                   cudaGetErrorString(sync_status));
        FailDispatch(args.generation, std::current_exception());
        return false;
      }
    }
    FailDispatch(args.generation, std::current_exception(), {failure});
    return false;
  }
}

namespace {

// gate [I, H], up [I, H], down [H, I] of a gated-SiLU expert, in the order of
// MoEMLP::ForwardHelper (Mixtral stores w1/w2/w3 = gate/down/up).
bool ResolveGatedExpert(int expert_type, const NodePtr& node,
                        std::array<torch::Tensor, 3>& gate_up_down) {
  if (node == nullptr || node->tensor_ids.size() != 3) return false;
  std::array<torch::Tensor, 3> params;
  auto& index = GetTensorStore()->index();
  for (std::size_t i = 0; i < 3; ++i) {
    auto it = index.find(node->tensor_ids[i]);
    if (it == index.end()) return false;
    params[i] = it->second.tensor;
  }
  const bool mixtral = expert_type == MIXTRAL_MOE_DENSE_ACT_DENSE;
  gate_up_down = {params[0], mixtral ? params[2] : params[1],
                  mixtral ? params[1] : params[2]};
  return true;
}

bool GroupedWeightOk(const torch::Tensor& w, int device, int64_t rows,
                     int64_t cols) {
  return w.defined() && w.is_cuda() && w.device().index() == device &&
         w.scalar_type() == torch::kBFloat16 && w.is_contiguous() &&
         w.dim() == 2 && w.size(0) == rows && w.size(1) == cols &&
         reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16 == 0;
}

}  // namespace

void ExpertDispatcher::SetGroupedDecode(bool enabled, int top_k,
                                        int activation_kind) {
  grouped_activation_kind_.store(activation_kind, std::memory_order_release);
  grouped_enabled_.store(enabled, std::memory_order_release);
  grouped_top_k_.store(std::max(0, top_k), std::memory_order_release);
}

void ExpertDispatcher::SetDeterministicAccum(bool enabled,
                                             std::int64_t budget_bytes) {
  det_accum_enabled_.store(enabled, std::memory_order_release);
  if (budget_bytes >= 0) {
    det_accum_budget_bytes_.store(budget_bytes, std::memory_order_release);
  }
}

// Builds the slot state of the dispatch SetInputs is preparing (accumulator
// device current, caller stream current, accum_mutex_ held by the caller:
// replacing accum_slots_/accum_slot_index_ must be serialized with OutputFunc
// and GroupedExec writers of a failed or superseded generation).
// Everything here is enqueued on the caller stream before the input-ready
// event is recorded, so the exec streams that wait on that event see a
// zero-filled buffer and the rank table.
//
// R (slots per token) is an upper bound, not the exact maximum number of
// active experts per token: the exact value needs a device-to-host read of the
// mask, which the caller must not do. R = min(top_k hint, num_experts), or
// num_experts when no hint was set. With a hint a token may still have more
// active experts than R (a mask wider than the hint); the slot buffer then has
// one extra row for ranks >= R, OutputFunc and the grouped kernel add those
// contributions atomically, and the dispatch is counted as an overflow.
void ExpertDispatcher::BuildAccumSlots(const torch::Tensor& hidden_states,
                                       int device) {
  accum_slots_ = torch::Tensor();
  accum_slot_active_.store(false, std::memory_order_release);
  accum_slot_index_ = torch::Tensor();
  accum_slot_count_ = 0;
  accum_slot_guard_ = false;
  auto fall_back = [&]() {
    accum_atomic_dispatches_.fetch_add(1, std::memory_order_relaxed);
  };
  if (!det_accum_enabled_.load(std::memory_order_acquire) ||
      !hidden_states.is_cuda() || hidden_states.dim() != 2 ||
      hidden_states.size(0) == 0 || !router_mask_.defined() ||
      !router_mask_.is_cuda() || router_mask_.dim() != 2 ||
      router_mask_.size(1) != num_experts_ ||
      router_mask_.size(0) != hidden_states.size(0) ||
      router_mask_.device().index() != device) {
    fall_back();
    return;
  }
  const std::int64_t tokens = hidden_states.size(0);
  const std::int64_t hidden = hidden_states.size(1);
  const int hint = grouped_top_k_.load(std::memory_order_acquire);
  const std::int64_t slots = hint <= 0
                                 ? static_cast<std::int64_t>(num_experts_)
                                 : std::min<std::int64_t>(hint, num_experts_);
  const bool guard = slots < num_experts_;
  const std::int64_t rows = guard ? slots + 1 : slots;
  const std::int64_t bytes =
      tokens * rows * hidden * static_cast<std::int64_t>(sizeof(float));
  if (bytes > det_accum_budget_bytes_.load(std::memory_order_acquire)) {
    fall_back();
    return;
  }
  auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(CUDA_DEVICE(device));
  // The slot buffer is not zero-filled here: accum_slots_prepare does that,
  // together with the rank table and the per-token counts, in one launch.
  torch::Tensor slots_buffer = torch::empty({tokens, rows, hidden}, options);
  torch::Tensor slot_index =
      torch::empty({tokens, num_experts_}, options.dtype(torch::kInt32));
  torch::Tensor counter;
  if (guard) {
    // Counts tokens whose mask is wider than the hint, on the device (no host
    // read here; get_routing_stats reads it).
    if (accum_overflow_cached_device_ != device) {
      auto& entry = accum_overflow_dev_[device];
      if (!entry.defined()) {
        entry = torch::zeros({1}, options.dtype(torch::kLong));
      }
      accum_overflow_cached_ = entry;
      accum_overflow_cached_device_ = device;
    }
    counter = accum_overflow_cached_;
  }
  accum_slots_prepare(router_mask_, slots_buffer, slot_index, slots, counter,
                      c10::cuda::getCurrentCUDAStream(device).stream());
  accum_slots_ = std::move(slots_buffer);
  accum_slot_active_.store(true, std::memory_order_release);
  accum_slot_index_ = std::move(slot_index);
  accum_slot_count_ = slots;
  accum_slot_guard_ = guard;
  accum_slot_dispatches_.fetch_add(1, std::memory_order_relaxed);
  accum_slot_last_bytes_.store(bytes, std::memory_order_relaxed);
  std::int64_t peak = accum_slot_peak_bytes_.load(std::memory_order_relaxed);
  while (bytes > peak && !accum_slot_peak_bytes_.compare_exchange_weak(
                             peak, bytes, std::memory_order_relaxed)) {
  }
}

// Fixed-order reduction of the slots into the accumulator, on the caller
// stream after it waited for every expert's completion event: one launch that
// adds, per element, the dump row (zero unless a token overflowed) and then
// the token's slots in ascending rank order, and overwrites the accumulator
// (which slot mode allocates without a zero fill). The order is the rank order,
// so the result does not depend on which exec stream finished first.
void ExpertDispatcher::ReduceAccumSlots(int /*device*/,
                                        cudaStream_t caller_stream) {
  accum_slots_reduce(accum_slots_, accum_slot_count_, accum_slot_guard_,
                     final_hidden_states_, caller_stream);
}

std::int64_t ExpertDispatcher::AccumOverflowCount() {
  std::vector<torch::Tensor> counters;
  {
    std::lock_guard<std::mutex> lock(accum_mutex_);
    for (auto& entry : accum_overflow_dev_) counters.push_back(entry.second);
  }
  std::int64_t total = 0;
  for (auto& counter : counters) total += counter.item<std::int64_t>();
  return total;
}

bool ExpertDispatcher::GroupedEligible(const ExpertNodePtr& expert_node,
                                       int gpu_id, bool remote) {
  if (!grouped_enabled_.load(std::memory_order_acquire) || remote) {
    return false;
  }
  // The grouped kernels are tuned for the RTX PRO 6000 (Gate::kRtxPro6000).
  if (gpu_id < 0 || gpu_id >= static_cast<int>(grouped_pro6000_ok_.size()) ||
      !grouped_pro6000_ok_[gpu_id]) {
    return false;
  }
  if (expert_type_ != DEEPSEEK_MOE_DENSE_ACT_DENSE &&
      expert_type_ != MIXTRAL_MOE_DENSE_ACT_DENSE) {
    return false;
  }
  // The grouped kernels implement silu(gate) * up only.
  if (grouped_activation_kind_.load(std::memory_order_acquire) != 0) {
    return false;
  }
  if (fp8_in_store_ || dtype_to_torch(dtype_) != torch::kBFloat16 ||
      overlap_timing_enabled_.load(std::memory_order_acquire)) {
    return false;
  }
  const auto& h = hidden_states_;
  if (!h.defined() || !h.is_cuda() || h.device().index() != gpu_id ||
      h.dim() != 2 || h.scalar_type() != torch::kBFloat16 || h.stride(1) != 1 ||
      h.stride(0) % 8 != 0 ||
      reinterpret_cast<std::uintptr_t>(h.data_ptr()) % 16 != 0) {
    return false;
  }
  const int64_t tokens = h.size(0);
  // Prefill-sized batches never qualify; skip the tensor lookups below.
  if (tokens > kGroupedMoePro6000MaxTokens) return false;
  const int64_t hidden = h.size(1);
  const auto& out = final_hidden_states_;
  if (!out.defined() || out.device() != h.device() || out.stride(1) != 1) {
    return false;
  }
  const auto rw_type =
      router_weight_.defined() ? router_weight_.scalar_type() : torch::kInt;
  if (!router_mask_.defined() || !router_mask_.is_cuda() ||
      router_mask_.device() != h.device() || router_mask_.dim() != 2 ||
      router_mask_.size(0) != tokens || router_mask_.size(1) != num_experts_ ||
      (router_mask_.scalar_type() != torch::kBool &&
       router_mask_.scalar_type() != torch::kByte) ||
      !router_weight_.defined() || !router_weight_.is_cuda() ||
      router_weight_.device() != h.device() ||
      router_weight_.sizes() != router_mask_.sizes() ||
      (rw_type != torch::kFloat32 && rw_type != torch::kBFloat16 &&
       rw_type != torch::kFloat16)) {
    return false;
  }
  if (manager_enabled_ && kExpertResidencyManager != nullptr) {
    // Alternate representations (e.g. FP8 variants) need PrepareRepresentation
    // and stay on the per-expert path.
    auto active = kExpertResidencyManager->ActiveGeneration(
        gpu_id,
        LogicalExpertKey(expert_node->layer_idx, expert_node->expert_idx));
    if (active.has_value()) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (execution_descriptors_.count(*active) != 0) return false;
    }
  }
  std::array<torch::Tensor, 3> w;
  if (!ResolveGatedExpert(expert_type_, expert_node->node, w)) return false;
  const int64_t inter = w[0].defined() ? w[0].size(0) : 0;
  if (!GroupedWeightOk(w[0], gpu_id, inter, hidden) ||
      !GroupedWeightOk(w[1], gpu_id, inter, hidden) ||
      !GroupedWeightOk(w[2], gpu_id, hidden, inter) ||
      !grouped_moe_decode_pro6000_supported(tokens, hidden, inter)) {
    return false;
  }
  // Every expert can occupy a row for each token, regardless of top-k.
  return tokens * num_experts_ * inter * 2 <= (int64_t(1) << 30);
}

void ExpertDispatcher::FlushGroupedExperts() {
  std::vector<std::vector<ExecArgs>> batches(grouped_pending_.size());
  {
    std::lock_guard<std::mutex> lock(grouped_mutex_);
    for (std::size_t i = 0; i < grouped_pending_.size(); ++i) {
      batches[i].swap(grouped_pending_[i]);
    }
  }
  for (std::size_t i = 0; i < batches.size(); ++i) {
    if (batches[i].empty()) continue;
    ExecArgs item;
    item.group = std::make_shared<GroupedExecBatch>();
    item.group->members = std::move(batches[i]);
    item.generation = item.group->members.front().generation;
    item.pending_counted_down = true;
    if (!exec_queue_[i].Push(item)) {
      // Closed (shutdown): fail the dispatch through the existing path, which
      // restores the members' nodes and surfaces the error at the wait.
      std::vector<FailureContext> contexts;
      for (const ExecArgs& m : item.group->members) {
        contexts.push_back(FailureContext{m.expert_node, static_cast<int>(i),
                                          m.cache_slot_reserved,
                                          m.cache_key_inserted, m.evict});
        if (m.transfer_event != nullptr) {
          kCudaEventPool->Release(m.transfer_event);
        }
      }
      FailDispatch(item.generation,
                   std::make_exception_ptr(std::runtime_error(
                       "exec queue is closed; grouped experts not run")),
                   contexts);
    }
  }
}

void ExpertDispatcher::GroupedExec(ExecArgs& args, int gpu_id,
                                   cudaStream_t stream) {
  auto& members = args.group->members;
  const std::uint64_t generation = args.generation;
  if (IsStaleGeneration(generation)) {
    // Same early drop as the per-expert path in GPUExecFunc.
    for (ExecArgs& m : members) DropStaleExecArgs(m, gpu_id);
    return;
  }
  std::vector<FailureContext> contexts;
  contexts.reserve(members.size());
  for (const ExecArgs& m : members) {
    contexts.push_back(FailureContext{m.expert_node, gpu_id,
                                      m.cache_slot_reserved,
                                      m.cache_key_inserted, m.evict});
  }
  try {
    int exec_fault = static_cast<int>(DispatchFaultPoint::EXEC_WORKER);
    if (dispatch_fault_for_test_.compare_exchange_strong(
            exec_fault, 0, std::memory_order_acq_rel)) {
      throw std::runtime_error("injected exec failure");
    }
#ifndef NVTX_DISABLE
    nvtx3::scoped_range r("expert_compute_grouped");
#endif
    c10::cuda::CUDAStream torch_stream =
        c10::cuda::getStreamFromExternal(stream, gpu_id);
    c10::cuda::CUDAStreamGuard guard(torch_stream);
    for (ExecArgs& m : members) {
      if (m.transfer_event != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, m.transfer_event, 0));
        kCudaEventPool->Release(m.transfer_event);
        m.transfer_event = nullptr;
      }
    }
    if (cudaEvent_t input_ready = InputReadyEvent()) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, input_ready, 0));
    }

    // Expert table {gate*, up*, down*, expert_id}: one pinned async H2D copy.
    const int64_t n = static_cast<int64_t>(members.size());
    auto table_host = torch::empty({n, 4}, torch::kLong);
    auto* rows = table_host.data_ptr<int64_t>();
    int64_t inter = -1;
    for (int64_t j = 0; j < n; ++j) {
      std::array<torch::Tensor, 3> w;
      TORCH_CHECK(
          ResolveGatedExpert(expert_type_, members[j].expert_node->node, w),
          "grouped decode: expert tensors not found");
      TORCH_CHECK(inter < 0 || inter == w[0].size(0),
                  "grouped decode: experts of one group differ in shape");
      inter = w[0].size(0);
      for (int k = 0; k < 3; ++k) {
        rows[j * 4 + k] = reinterpret_cast<int64_t>(w[k].data_ptr());
      }
      rows[j * 4 + 3] = members[j].expert_node->expert_idx;
    }
    auto table = table_host.pin_memory().to(CUDA_DEVICE(gpu_id),
                                            /*non_blocking=*/true);
    const int top_k = grouped_top_k_.load(std::memory_order_acquire);
    const int64_t kcap =
        top_k > 0 ? std::min(top_k, num_experts_) : num_experts_;

    bool stale_group = false;
    {
      std::lock_guard<std::mutex> lock(accum_mutex_);
      int output_fault = static_cast<int>(DispatchFaultPoint::OUTPUT);
      if (dispatch_fault_for_test_.compare_exchange_strong(
              output_fault, 0, std::memory_order_acq_rel)) {
        throw std::runtime_error("injected output failure");
      }
      // Same straggler rule as OutputFunc.
      stale_group = IsStaleGeneration(generation);
      if (!stale_group) {
        {
          // Internal slot tensors are released before stream destruction.
          const auto exec =
              c10::cuda::getStreamFromExternal(stream, gpu_id).unwrap();
          if (accum_slots_.defined()) {
            accum_slots_.record_stream(exec);
            accum_slot_index_.record_stream(exec);
          }
        }
        grouped_moe_decode_pro6000(hidden_states_, router_mask_, router_weight_,
                                   table, inter, kcap, final_hidden_states_,
                                   false, stream, accum_slots_,
                                   accum_slot_index_, accum_slot_count_);

        cudaEvent_t output_done = AcquireCompletionEvent(gpu_id);
        int event_fault =
            static_cast<int>(DispatchFaultPoint::COMPLETION_EVENT_RECORD);
        if (dispatch_fault_for_test_.compare_exchange_strong(
                event_fault, 0, std::memory_order_acq_rel)) {
          ReleaseCompletionEvent(output_done, gpu_id);
          throw std::runtime_error("injected completion_event failure");
        }
        cudaError_t record_status = cudaEventRecord(output_done, stream);
        if (record_status != cudaSuccess) {
          ReleaseCompletionEvent(output_done, gpu_id);
          throw std::runtime_error(
              std::string("GroupedExec: cudaEventRecord failed: ") +
              cudaGetErrorString(record_status));
        }
        std::lock_guard<std::mutex> state_lock(route_state_mutex_);
        completion_events_.push_back(
            CompletionEventRecord{output_done, generation, gpu_id});
        completion_events_outstanding_.fetch_add(1, std::memory_order_relaxed);
      }  // !stale_group
    }
    if (stale_group) {
      // No kernel was launched for this group, so the members can be
      // released right away (outside accum_mutex_).
      for (ExecArgs& m : members) DropStaleExecArgs(m, gpu_id);
      return;
    }

    ExpertRetireArgs retire;
    retire.dispatcher = this;
    retire.generation = generation;
    retire.gpu_id = gpu_id;
    retire.group_items.reserve(members.size());
    for (const ExecArgs& m : members) {
      retire.group_items.push_back(
          ExpertRetireArgs{this, m.expert_node, m.generation, gpu_id, m.evict,
                           m.managed_transient, m.residency_lease,
                           m.execution_lease_id, m.execution_key});
    }
    EnqueueRetirement(std::move(retire), stream);
    grouped_batches_.fetch_add(1, std::memory_order_relaxed);
    grouped_experts_.fetch_add(n, std::memory_order_relaxed);
    for (std::int64_t j = 0; j < n; ++j) CompleteOne(generation);
  } catch (...) {
    // The grouped kernel may already have been launched on `stream` before the
    // failure (completion-event or retirement-callback launch). Drain the
    // stream before releasing any lease or restoring IDLE, so the GPU work no
    // longer references weights a lease release could let another admission
    // evict and a retry cannot reuse nodes while the kernel is still reading.
    cudaError_t sync_status = cudaStreamSynchronize(stream);
    if (sync_status != cudaSuccess) {
      // Stream drain failed: fall back to draining the whole device so no
      // in-flight kernel can still read weights whose leases are released.
      cudaSetDevice(gpu_id);
      cudaError_t device_status = cudaDeviceSynchronize();
      if (device_status != cudaSuccess) {
        // Neither the stream nor the device can be drained. Releasing leases
        // or restoring IDLE would let another admission evict weights the GPU
        // may still be reading, so keep every lease and the node state held:
        // quarantine retirement and reject retries until the dispatcher is
        // recreated (SetInputs).
        DLOG_ERROR(
            "ExpertDispatcher::GroupedExec: cudaStreamSynchronize failed: ",
            cudaGetErrorString(sync_status), "; cudaDeviceSynchronize failed: ",
            cudaGetErrorString(device_status));
        retirement_quarantined_.store(true, std::memory_order_release);
        FailDispatch(generation, std::current_exception());
        return;
      }
      DLOG_ERROR(
          "ExpertDispatcher::GroupedExec: cudaStreamSynchronize failed: ",
          cudaGetErrorString(sync_status),
          "; drained with cudaDeviceSynchronize");
    }
    for (ExecArgs& m : members) {
      if (m.transfer_event != nullptr) {
        kCudaEventPool->Release(m.transfer_event);
        m.transfer_event = nullptr;
      }
      if (m.execution_lease_id != 0 && kDemandResidencyClient != nullptr) {
        kDemandResidencyClient->ReleaseLease(m.execution_lease_id);
        m.execution_lease_id = 0;
      }
      if (m.residency_lease != 0 && kExpertResidencyManager) {
        kExpertResidencyManager->ReleaseLease(m.residency_lease);
        m.residency_lease = 0;
      }
      if (m.managed_transient) m.expert_node->node->is_overflow = false;
    }
    FailDispatch(generation, std::current_exception(), contexts);
  }
}

std::vector<ExpertDispatcher::CallResult> ExpertDispatcher::Wait() {
  // int wait_count = 0;
  FlushGroupedExperts();

  std::unique_lock<std::mutex> lock(pending_mutex_);
  pending_cv_.wait(lock, [&] { return pending_.load() == 0; });
  SyncExecStreamsWithCurrent();

  num_enqueued_.store(0);
  std::vector<CallResult> output_queue;
  {
    std::lock_guard<std::mutex> lock(output_mutex_);
    output_queue.swap(output_queue_);
  }

  return output_queue;
}

torch::Tensor ExpertDispatcher::WaitHiddenStates() {
#ifndef NVTX_DISABLE
  nvtx3::scoped_range range("expert_completion_handoff");
#endif
  // Safety net for callers that enqueue without NotifyFetchStart. While the
  // route worker is still enqueueing it flushes the group itself.
  // EXP-795: active work-stealing wait. While the drain is pending, pop
  // GROUPED exec items and run GroupedExec inline on the caller thread
  // instead of sleeping through the route->exec-worker->cv round trip.
  // Kill-switch: MOE_INLINE_WAIT=0 restores the legacy passive wait.
  static const bool kInlineWait = []() {
    const char* e = std::getenv("MOE_INLINE_WAIT");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  if (kInlineWait) {
    for (;;) {
      if (!route_pending_.load(std::memory_order_acquire))
        FlushGroupedExperts();
      {
        std::unique_lock<std::mutex> lock(pending_mutex_);
        if (!route_pending_.load(std::memory_order_acquire) &&
            pending_.load(std::memory_order_acquire) == 0) {
          break;
        }
      }
      bool stole = false;
      for (int dev = 0; dev < static_cast<int>(exec_queue_.size()); ++dev) {
        ExecArgs args;
        if (!exec_queue_[dev].TryPopIf(
                args, [](const ExecArgs& a) { return a.group != nullptr; })) {
          continue;
        }
        {
          std::lock_guard<std::mutex> lock(resize_mutex_);
          const std::int64_t items =
              static_cast<std::int64_t>(args.group->members.size());
          pending_by_device_[dev] =
              std::max<std::int64_t>(0, pending_by_device_[dev] - items);
        }
        // exec_streams_[dev] (dev < kNumDevices) was created on device `dev`;
        // the guard restores the caller thread's current device afterwards.
        c10::cuda::CUDAGuard inline_guard(dev);
        GroupedExec(args, dev, exec_streams_[dev]);
        stole = true;
        break;
      }
      if (!stole) {
        std::unique_lock<std::mutex> lock(pending_mutex_);
        pending_cv_.wait_for(lock, std::chrono::microseconds(200), [&] {
          return !route_pending_.load(std::memory_order_acquire) &&
                 pending_.load(std::memory_order_acquire) == 0;
        });
      }
    }
  } else {
    std::unique_lock<std::mutex> lock(pending_mutex_);
    pending_cv_.wait(lock, [&] {
      return !route_pending_.load(std::memory_order_acquire) &&
             pending_.load(std::memory_order_acquire) == 0;
    });
    lock.unlock();
  }

  const std::uint64_t generation =
      current_generation_.load(std::memory_order_acquire);
  std::exception_ptr route_error;
  std::vector<CompletionEventRecord> events;
  {
    // Wait for any writer that passed its stale check before FailDispatch.
    std::lock_guard<std::mutex> writer_lock(accum_mutex_);
    std::lock_guard<std::mutex> state_lock(route_state_mutex_);
    route_error.swap(route_error_);
    auto it = completion_events_.begin();
    while (it != completion_events_.end()) {
      if (it->generation == generation) {
        events.push_back(*it);
        it = completion_events_.erase(it);
      } else {
        ++it;
      }
    }
  }

  const int device = final_hidden_states_.device().index();
  c10::cuda::CUDAGuard device_guard(device);
  auto caller_stream = c10::cuda::getCurrentCUDAStream(device).stream();
  std::size_t waits_inserted = 0;
  try {
    for (const CompletionEventRecord& record : events) {
      CUDA_CHECK(cudaStreamWaitEvent(caller_stream, record.event, 0));
      ++waits_inserted;
    }
    // Waits are already enqueued on caller_stream; per CUDA semantics a
    // later re-record of the event cannot affect them, so the event may
    // return to the pool once its own record has completed.
    QueueUnwaitedEventsForQuery(std::move(events));
  } catch (...) {
    std::exception_ptr cleanup_error = std::current_exception();
    std::vector<CompletionEventRecord> unwaited(
        std::make_move_iterator(events.begin() + waits_inserted),
        std::make_move_iterator(events.end()));
    events.erase(events.begin() + waits_inserted, events.end());
    QueueUnwaitedEventsForQuery(std::move(unwaited));
    {
      std::lock_guard<std::mutex> state_lock(route_state_mutex_);
      destructor_fallback_events_.insert(
          destructor_fallback_events_.end(),
          std::make_move_iterator(events.begin()),
          std::make_move_iterator(events.end()));
    }
    std::exception_ptr error = route_error ? route_error : cleanup_error;
    FailDispatch(generation, error);
    std::rethrow_exception(error);
  }
  if (!route_error && accum_slots_.defined()) {
    // Fixed-order reduction on the caller stream, after the waits above (which
    // order it after every expert's slot store). No host synchronisation.
    try {
      ReduceAccumSlots(device, caller_stream);
    } catch (...) {
      std::exception_ptr reduce_error = std::current_exception();
      FailDispatch(generation, reduce_error);
      std::rethrow_exception(reduce_error);
    }
  }
  num_enqueued_.store(0, std::memory_order_release);
  if (route_error) std::rethrow_exception(route_error);
  return final_hidden_states_;
}

void ExpertDispatcher::SetInputs(const torch::Tensor& hidden_states,
                                 const torch::Tensor& router_mask,
                                 const torch::Tensor& router_weight) {
  current_invocation_id_ = 0;
  TORCH_CHECK(!route_pending_.load(std::memory_order_acquire) &&
                  pending_.load(std::memory_order_acquire) == 0,
              "SetInputs: previous dispatch is still active");
  // A failed launch can leave GPU work without a completion event.
  // Caller-owned tensors may outlive our private streams, so never attach
  // those streams to their allocator records. Only on retry, wait for the
  // last writer to finish submitting, then drain the previous accumulator
  // device without holding accum_mutex_. The normal dispatch path stays
  // asynchronous. Held exclusively across the drain and the replacement so no
  // exec worker is still reading the old inputs (see input_lifetime_mutex_).
  // Lock order: input_lifetime_mutex_ -> accum_mutex_ -> route_state_mutex_.
  std::unique_lock<std::shared_mutex> input_lock(input_lifetime_mutex_);
  TORCH_CHECK(!retirement_quarantined_.load(std::memory_order_acquire),
              "SetInputs: an irrecoverable CUDA sync failure quarantined the "
              "previous dispatch's leases; recreate the dispatcher");
  if (failed_generation_.load(std::memory_order_acquire) != 0 &&
      final_hidden_states_.defined()) {
    c10::cuda::CUDAGuard previous(final_hidden_states_.device());
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  // Everything below belongs to the device that holds hidden_states: the
  // accumulator, the zero index and the input-ready event are created with that
  // device current, and the event is recorded on that device's current stream.
  // (The calling thread's current device may be a different GPU when the
  // model's layers are spread over several.)
  const int device = hidden_states.is_cuda() ? hidden_states.device().index()
                                             : at::cuda::current_device();
  TORCH_CHECK(
      device >= 0 && device < static_cast<int>(input_ready_events_.size()),
      "SetInputs: device ", device, " is out of range");
  c10::cuda::CUDAGuard device_guard(device);
  auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(CUDA_DEVICE(device));
  {
    // FailDispatch clears pending_ without waiting for OutputFunc/GroupedExec
    // writers of the failed generation to leave their accumulation section.
    // Switch the generation and replace the slot/accumulator tensors under
    // accum_mutex_ so a writer either finishes against the old generation's
    // tensors (and records their streams) or sees the generation stale and
    // drops its output; it can never write into the retry's tensors.
    // Lock order: accum_mutex_ first, then route_state_mutex_ (same as
    // OutputFunc and GroupedExec).
    std::lock_guard<std::mutex> lock(accum_mutex_);
    current_generation_.store(
        dispatch_generation_.fetch_add(1, std::memory_order_acq_rel) + 1,
        std::memory_order_release);
    failed_generation_.store(0, std::memory_order_release);
    {
      std::lock_guard<std::mutex> state_lock(route_state_mutex_);
      route_error_ = nullptr;
    }
    hidden_states_ = hidden_states;
    // router_mask_ / router_weight_ must be on the accumulator device: the
    // weighting and index_add_ in OutputFunc mix them with the accumulator.
    router_mask_ =
        (router_mask.is_cuda() && router_mask.device().index() != device)
            ? router_mask.to(CUDA_DEVICE(device))
            : router_mask;
    router_weight_ =
        (router_weight.is_cuda() && router_weight.device().index() != device)
            ? router_weight.to(CUDA_DEVICE(device))  // this can be float32
            : router_weight;
    // Slot buffer + rank table (or none: atomic path), enqueued on the caller
    // stream before the input-ready event below. Caller holds accum_mutex_.
    BuildAccumSlots(hidden_states, device);
    // Slot mode: WaitHiddenStates' reduction overwrites the accumulator, so it
    // needs no zero fill; the atomic path accumulates into zeros.
    // By shape, not empty_like: the reduction kernel needs a contiguous
    // accumulator whatever strides hidden_states has.
    final_hidden_states_ = accum_slots_.defined()
                               ? torch::empty(hidden_states.sizes(), options)
                               : torch::zeros_like(hidden_states, options);
    // Created on the caller stream before the input-ready event, which every
    // exec stream waits on before its first use.
    auto& zero_index = zero_index_[device];
    if (!zero_index.defined()) {
      zero_index = torch::zeros({1}, options.dtype(torch::kLong));
    }
  }

  // The event is created lazily with `device` current (guard above) and is
  // only ever recorded on a stream of `device`.
  if (input_ready_events_[device] == nullptr) {
    CUDA_CHECK(cudaEventCreateWithFlags(&input_ready_events_[device],
                                        cudaEventDisableTiming));
  }
  input_device_.store(device, std::memory_order_release);
  CUDA_CHECK(cudaEventRecord(input_ready_events_[device],
                             c10::cuda::getCurrentCUDAStream(device)));
}

void ExpertDispatcher::SyncExecStreamsWithCurrent() {
  // The caller stream of the device holding the hidden states (the one the
  // consumer of the accumulator runs on), not the default device's stream.
  const int device =
      final_hidden_states_.defined() && final_hidden_states_.is_cuda()
          ? final_hidden_states_.device().index()
          : at::cuda::current_device();
  c10::cuda::CUDAGuard device_guard(device);  // stream 0 is per-device
  auto current = c10::cuda::getCurrentCUDAStream(device);
  for (size_t i = 0; i < exec_streams_.size(); ++i) {
    // exec_done_events_[i] was created on device i % kNumDevices(), the
    // device of exec_streams_[i].
    CUDA_CHECK(cudaEventRecord(exec_done_events_[i], exec_streams_[i]));
    CUDA_CHECK(cudaStreamWaitEvent(current.stream(), exec_done_events_[i], 0));
  }
}

void ExpertDispatcher::DispatchExperts(
    int layer_idx, c10::optional<torch::Tensor> active_flags_host) {
  TORCH_CHECK(router_mask_.defined(),
              "DispatchExperts: SetInputs must be called first");
  TORCH_CHECK(router_mask_.is_cuda(),
              "DispatchExperts: router_mask must be CUDA-resident");
  TORCH_CHECK(router_mask_.dim() == 2 && router_mask_.size(1) == num_experts_,
              "DispatchExperts: router_mask must be [tokens, num_experts]");

  bool expected = false;
  TORCH_CHECK(route_pending_.compare_exchange_strong(expected, true,
                                                     std::memory_order_acq_rel),
              "DispatchExperts: previous dispatch has not been waited");
  const std::uint64_t generation =
      current_generation_.load(std::memory_order_acquire);
  DispatchSubmissionGuard submission(this, generation);
  try {
    int submission_fault = static_cast<int>(DispatchFaultPoint::SUBMISSION);
    if (dispatch_fault_for_test_.compare_exchange_strong(
            submission_fault, 0, std::memory_order_acq_rel)) {
      throw std::runtime_error("injected submission failure");
    }
    {
      std::lock_guard<std::mutex> lock(route_state_mutex_);
      TORCH_CHECK(completion_events_.empty(),
                  "DispatchExperts: unreaped completion events remain active");
      completion_events_.reserve(num_experts_);
    }
    const int device = final_hidden_states_.device().index();
    c10::cuda::CUDAGuard device_guard(device);
    auto host_options = torch::TensorOptions()
                            .dtype(torch::kBool)
                            .device(torch::kCPU)
                            .pinned_memory(true);
    torch::Tensor flags_host;
    if (active_flags_host.has_value() && active_flags_host->defined()) {
      flags_host = *active_flags_host;
      TORCH_CHECK(flags_host.device().is_cpu() &&
                      flags_host.scalar_type() == torch::kBool &&
                      flags_host.numel() == num_experts_,
                  "DispatchExperts: active_flags_host must be a CPU bool "
                  "tensor of num_experts elements");
    } else {
      auto active_flags = router_mask_.to(torch::kBool).any(0).contiguous();
      flags_host = torch::empty({num_experts_}, host_options);
      flags_host.copy_(active_flags, true);
    }
    auto stream = c10::cuda::getCurrentCUDAStream(device).stream();

    RouteArgs args;
    args.layer_idx = layer_idx;
    args.active_flags_host = flags_host;
    args.generation = generation;
    if ((expert_drop_enabled_.load(std::memory_order_acquire) ||
         expert_drop_trace_enabled_.load(std::memory_order_acquire)) &&
        router_weight_.defined()) {
      auto mask_src = router_mask_.to(torch::kBool).contiguous();
      auto weight_src = router_weight_.to(torch::kFloat32).contiguous();
      auto router_mask_host =
          torch::empty(mask_src.sizes(), host_options.dtype(torch::kBool));
      auto router_weight_host =
          torch::empty(weight_src.sizes(), host_options.dtype(torch::kFloat32));
      router_mask_host.copy_(mask_src, true);
      router_weight_host.copy_(weight_src, true);
      args.router_mask_host = router_mask_host;
      args.router_weight_host = router_weight_host;
    }
    auto callback_args = std::make_unique<RouteCallbackArgs>(
        RouteCallbackArgs{this, std::move(args)});
    pending_route_callbacks_.fetch_add(1, std::memory_order_acq_rel);
    cudaError_t status = cudaLaunchHostFunc(
        stream, &ExpertDispatcher::RouteReadyCallback, callback_args.get());
    if (status != cudaSuccess) {
      pending_route_callbacks_.fetch_sub(1, std::memory_order_acq_rel);
      throw std::runtime_error(
          std::string("DispatchExperts: cudaLaunchHostFunc failed: ") +
          cudaGetErrorString(status));
    }
    callback_args.release();
    submission.Release();
  } catch (...) {
    submission.Capture(std::current_exception());
    throw;
  }
}

// Restores the node / cache bookkeeping one in-flight item owns after its
// dispatch failed or was superseded. Shared by FailDispatch and by workers that
// drop a stale item before running it.
void ExpertDispatcher::RestoreFailureContext(
    const FailureContext& context) noexcept {
  if (context.expert_node && context.expert_node->node) {
    auto node = context.expert_node->node;
    if (context.overload_owned && node->device.is_cuda()) {
      try {
        node->SetDevice(node->default_host, true, nullptr);
      } catch (...) {
        // FailDispatch is noexcept; preserve the first dispatch exception
        // while still restoring terminal state below.
      }
    }
    if (context.gpu_id >= 0) {
      try {
        uint64_t key =
            (static_cast<uint64_t>(context.expert_node->layer_idx) << 32) |
            static_cast<uint32_t>(context.expert_node->expert_idx);
        std::lock_guard<std::mutex> cache_lock(cache_mutex_[context.gpu_id]);
        if (node->device.is_cuda() && !context.overload_owned) {
          cached_experts_[context.gpu_id].insert(key);
        } else if (context.cache_key_inserted) {
          cached_experts_[context.gpu_id].erase(key);
          if (context.cache_slot_reserved) {
            cache_sizes_[context.gpu_id] += node->byte_size;
          }
        }
      } catch (...) {
        // FailDispatch is noexcept; continue terminal restoration.
      }
    }
    node->exec_state.store(NodeExecState::IDLE, std::memory_order_release);
  }
  if (context.overload_owned && context.gpu_id >= 0) {
    gpu_overload_[context.gpu_id].store(false, std::memory_order_release);
  }
  if (context.gpu_id >= 0) NotifyCacheWaiters(context.gpu_id);
}

void ExpertDispatcher::FailDispatch(
    const std::uint64_t failing_generation, std::exception_ptr error,
    const std::vector<FailureContext>& contexts) noexcept {
  const std::uint64_t current =
      current_generation_.load(std::memory_order_acquire);
  if (failing_generation != current) {
    stale_failures_quarantined_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(route_state_mutex_);
    if (failing_generation !=
        current_generation_.load(std::memory_order_acquire)) {
      stale_failures_quarantined_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (!route_error_) route_error_ = std::move(error);
    last_active_experts_.clear();
  }
  failed_generation_.store(failing_generation, std::memory_order_release);
  for (const FailureContext& context : contexts) {
    RestoreFailureContext(context);
  }
  route_failures_.fetch_add(1, std::memory_order_relaxed);
  last_active_experts_count_.store(0, std::memory_order_relaxed);
  pending_.store(0, std::memory_order_release);
  route_pending_.store(false, std::memory_order_release);
  NotifyPendingWaiters();
  route_callback_cv_.notify_all();
  retirement_callback_cv_.notify_all();
}

void ExpertDispatcher::NotifyPendingWaiters() noexcept {
  // pending_ and route_pending_ change outside pending_mutex_. Taking it
  // here orders the change against a waiter's predicate check, so the
  // notification cannot land between that check and the wait (lost wakeup).
  { std::lock_guard<std::mutex> lock(pending_mutex_); }
  pending_cv_.notify_all();
}

void ExpertDispatcher::NotifyCacheWaiters(int gpu_id) noexcept {
  // Same ordering for the legacy cache-full wait in GPUFetchFunc: the node
  // state its FindExpertEvict predicate reads changes outside cache_mutex_.
  { std::lock_guard<std::mutex> lock(cache_mutex_[gpu_id]); }
  cache_cv_[gpu_id].notify_all();
}

void ExpertDispatcher::CompleteOne(std::uint64_t generation) noexcept {
  if (current_generation_.load(std::memory_order_acquire) != generation) return;
  if (failed_generation_.load(std::memory_order_acquire) == generation) return;
  size_t previous = pending_.fetch_sub(1, std::memory_order_acq_rel);
  if (previous <= 1) {
    pending_.store(0, std::memory_order_release);
    NotifyPendingWaiters();
  }
}

void CUDART_CB ExpertDispatcher::RouteReadyCallback(void* opaque) {
  std::unique_ptr<RouteCallbackArgs> callback(
      static_cast<RouteCallbackArgs*>(opaque));
  ExpertDispatcher* dispatcher = callback->dispatcher;
  try {
    int callback_fault = static_cast<int>(DispatchFaultPoint::ROUTE_CALLBACK);
    if (dispatcher->dispatch_fault_for_test_.compare_exchange_strong(
            callback_fault, 0, std::memory_order_acq_rel)) {
      throw std::runtime_error("injected callback routing failure");
    }
    if (!dispatcher->route_queue_.Push(callback->route)) {
      throw std::runtime_error("route queue is closed; dispatch not routed");
    }
  } catch (...) {
    dispatcher->FailDispatch(callback->route.generation,
                             std::current_exception());
    // Hand the pinned RouteArgs to the route worker so its owning
    // torch::Tensor is destroyed off the CUDA host-callback thread, where a
    // pinned free would issue a forbidden CUDA call. RouteFunc drops already
    // failed generations without routing. The destructor waits for
    // pending_route_callbacks_ == 0 (decremented below) before it closes
    // route_queue_, so this push cannot find the queue closed.
    if (!dispatcher->route_queue_.Push(callback->route)) {
      DLOG_ERROR("RouteReadyCallback: route queue closed before the hand-off");
    }
  }
  if (dispatcher->pending_route_callbacks_.fetch_sub(
          1, std::memory_order_acq_rel) == 1) {
    // Serialize with the destructor's predicate load to close the
    // notify-after-check lost-wakeup window on the drain condition variable.
    std::lock_guard<std::mutex> lock(dispatcher->route_callback_mutex_);
    dispatcher->route_callback_cv_.notify_all();
  }
}

void ExpertDispatcher::RouteFunc() noexcept {
  RouteArgs args;
  while (route_queue_.Pop(args)) {
    // Held through the Enqueue handoff so every item's metadata snapshot sees
    // this generation's hidden_states_; SetInputs takes the unique lock before
    // replacing it.
    std::shared_lock<std::shared_mutex> input_lock(input_lifetime_mutex_);
    if (args.generation != 0 && IsStaleGeneration(args.generation)) {
      args.active_flags_host = torch::Tensor();
      args.router_mask_host = torch::Tensor();
      args.router_weight_host = torch::Tensor();
      continue;
    }
    std::vector<FailureContext> routed_contexts;
    try {
#ifndef NVTX_DISABLE
      nvtx3::scoped_range range("gpu_route_handoff");
#endif
      int worker_fault = static_cast<int>(DispatchFaultPoint::ROUTE_WORKER);
      if (dispatch_fault_for_test_.compare_exchange_strong(
              worker_fault, 0, std::memory_order_acq_rel)) {
        throw std::runtime_error("injected worker routing failure");
      }
      const auto started = std::chrono::steady_clock::now();
      std::vector<int> active_experts;
      const bool* flags = args.active_flags_host.data_ptr<bool>();
      for (int expert_idx = 0; expert_idx < num_experts_; ++expert_idx) {
        if (flags[expert_idx]) active_experts.push_back(expert_idx);
      }
      std::vector<int> dispatch_experts = active_experts;
      if (expert_drop_trace_enabled_.load(std::memory_order_acquire)) {
        RecordExpertDropTrace(args);
      }
      if (expert_drop_enabled_.load(std::memory_order_acquire) &&
          args.router_mask_host.defined() &&
          args.router_weight_host.defined()) {
        {
          std::lock_guard<std::mutex> lock(route_state_mutex_);
          last_routed_experts_ = active_experts;
        }
        ApplyFusedExpertDrop(args, dispatch_experts);
      }
      pending_.store(dispatch_experts.size(), std::memory_order_release);
      {
        std::lock_guard<std::mutex> lock(route_state_mutex_);
        last_active_experts_ = dispatch_experts;
      }
      for (int expert_idx : dispatch_experts) {
        // Default device for the failure context if Enqueue throws: where the
        // expert will run (its node's device when resident).
        const auto& expert = experts_[expert_idx][args.layer_idx];
        int gpu_id = (expert && expert->node && expert->node->device.is_cuda())
                         ? expert->node->device.index()
                         : expert_idx % kNumDevices();
        routed_contexts.push_back(
            FailureContext{expert, gpu_id, false, false, false});
        // Record the device the item was really enqueued on. A call that did
        // not take the node's claim (CAS deadline, queued behind a prefetch)
        // owns nothing to restore: a failure must not publish IDLE on a node
        // whose previous retirement (or prefetch) is still outstanding.
        bool claimed = false;
        try {
          routed_contexts.back().gpu_id = EnqueueExpertOnDevice(
              args.layer_idx, expert_idx, expert_idx % kNumDevices(), false,
              static_cast<int>(ExpertPhase::MIXED), &claimed);
        } catch (...) {
          if (!claimed) routed_contexts.pop_back();
          throw;
        }
        if (!claimed) routed_contexts.pop_back();
      }
      NotifyFetchStart();
      route_batches_.fetch_add(1, std::memory_order_relaxed);
      last_active_experts_count_.store(dispatch_experts.size(),
                                       std::memory_order_relaxed);
      const auto elapsed =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - started);
      last_route_handoff_us_.store(elapsed.count(), std::memory_order_relaxed);
      route_pending_.store(false, std::memory_order_release);
      NotifyPendingWaiters();
    } catch (...) {
      FailDispatch(args.generation, std::current_exception(), routed_contexts);
    }
  }
}

void ExpertDispatcher::SetEnqueueCasDeadlineMsForTest(int deadline_ms) {
  enqueue_cas_deadline_ms_.store(
      deadline_ms > 0 ? deadline_ms : kEnqueueCasDeadlineMs,
      std::memory_order_release);
}

void ExpertDispatcher::StickExpertForTest(int layer_idx, int expert_idx,
                                          bool stick) {
  auto node = experts_.at(expert_idx).at(layer_idx)->node;
  if (stick) {
    node->exec_state.store(NodeExecState::EXECUTING, std::memory_order_release);
    pending_retirement_callbacks_.fetch_add(1, std::memory_order_acq_rel);
  } else {
    node->exec_state.store(NodeExecState::IDLE, std::memory_order_release);
    if (pending_retirement_callbacks_.fetch_sub(1, std::memory_order_acq_rel) ==
        1) {
      std::lock_guard<std::mutex> lock(retirement_callback_mutex_);
      retirement_callback_cv_.notify_all();
    }
  }
}

int ExpertDispatcher::ExpertExecStateForTest(int layer_idx,
                                             int expert_idx) const {
  return static_cast<int>(
      experts_.at(expert_idx)
          .at(layer_idx)
          ->node->exec_state.load(std::memory_order_acquire));
}

void ExpertDispatcher::CloseRetirementQueueForTest() {
  retirement_queue_.Close();
}

void ExpertDispatcher::SetDispatchFaultForTest(const std::string& stage) {
  static const std::map<std::string, DispatchFaultPoint> faults = {
      {"callback", DispatchFaultPoint::ROUTE_CALLBACK},
      {"worker", DispatchFaultPoint::ROUTE_WORKER},
      {"fetch", DispatchFaultPoint::FETCH_WORKER},
      {"exec", DispatchFaultPoint::EXEC_WORKER},
      {"output", DispatchFaultPoint::OUTPUT},
      {"completion_event", DispatchFaultPoint::COMPLETION_EVENT_RECORD},
      {"retirement_launch", DispatchFaultPoint::RETIREMENT_CALLBACK_LAUNCH},
      {"submission", DispatchFaultPoint::SUBMISSION},
      {"retirement_query", DispatchFaultPoint::RETIREMENT_EVENT_QUERY},
  };
  auto it = faults.find(stage);
  TORCH_CHECK(it != faults.end(), "unknown dispatch fault stage: ", stage);
  dispatch_fault_for_test_.store(static_cast<int>(it->second),
                                 std::memory_order_release);
}

std::vector<int> ExpertDispatcher::TakeLastActiveExperts() {
  std::lock_guard<std::mutex> lock(route_state_mutex_);
  return last_active_experts_;
}

std::vector<int> ExpertDispatcher::TakeLastRoutedExperts() {
  std::lock_guard<std::mutex> lock(route_state_mutex_);
  return last_routed_experts_;
}

void ExpertDispatcher::SetExpertDropPolicy(
    bool enabled, int min_k, double mass_budget, double flatness_floor,
    double head_budget, double adaptive_slope, int adaptive_miss0) {
  {
    std::lock_guard<std::mutex> lock(route_state_mutex_);
    expert_drop_params_.min_k = min_k;
    expert_drop_params_.mass_budget = mass_budget;
    expert_drop_params_.flatness_floor = flatness_floor;
    expert_drop_params_.head_budget = head_budget;
    expert_drop_params_.adaptive_slope = adaptive_slope;
    expert_drop_params_.adaptive_miss0 = adaptive_miss0;
  }
  expert_drop_enabled_.store(enabled, std::memory_order_release);
}

std::map<std::string, std::int64_t> ExpertDispatcher::GetFusedDropStats()
    const {
  return {
      {"tokens_seen", drop_tokens_seen_.load(std::memory_order_relaxed)},
      {"tokens_changed", drop_tokens_changed_.load(std::memory_order_relaxed)},
      {"experts_dropped",
       drop_experts_dropped_.load(std::memory_order_relaxed)},
      {"flatness_bypasses",
       drop_flatness_bypasses_.load(std::memory_order_relaxed)},
      {"residency_unknown",
       drop_residency_unknown_.load(std::memory_order_relaxed)},
      {"drop_failures", drop_failures_.load(std::memory_order_relaxed)},
  };
}

std::map<int, std::int64_t> ExpertDispatcher::GetFusedDropStatsByLayer() const {
  std::lock_guard<std::mutex> lock(route_state_mutex_);
  return drop_by_layer_;
}

void ExpertDispatcher::ApplyFusedExpertDrop(
    const RouteArgs& args, std::vector<int>& dispatch_experts) noexcept {
  try {
    moe::ExpertDropParams params;
    {
      std::lock_guard<std::mutex> lock(route_state_mutex_);
      params = expert_drop_params_;
    }
    const int layer_idx = args.layer_idx;
    expert_drop_resident_.assign(static_cast<std::size_t>(num_experts_), 0);
    bool residency_known = !experts_.empty() && layer_idx >= 0;
    for (int e = 0; residency_known && e < num_experts_; ++e) {
      if (e >= static_cast<int>(experts_.size()) ||
          layer_idx >= static_cast<int>(experts_[e].size()) ||
          !experts_[e][layer_idx] || !experts_[e][layer_idx]->node) {
        residency_known = false;
        break;
      }
      expert_drop_resident_[e] =
          experts_[e][layer_idx]->node->resident_on_gpu.load(
              std::memory_order_acquire)
              ? 1
              : 0;
    }
    if (!residency_known) {
      // Fail open: without a residency snapshot the selector could drop a
      // cache-hit expert, so keep the PRE-drop set untouched.
      drop_residency_unknown_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    TORCH_CHECK(
        args.router_mask_host.dim() == 2 &&
            args.router_mask_host.size(1) == num_experts_ &&
            args.router_weight_host.sizes() == args.router_mask_host.sizes(),
        "fused expert drop: staged routing tensors have unexpected shape");
    const int rows = static_cast<int>(args.router_mask_host.size(0));
    // torch kBool is one byte per element, so the pinned staging buffers are
    // reused directly as the selector's in-place uint8 mask/float32 weights.
    auto* mask = static_cast<std::uint8_t*>(args.router_mask_host.data_ptr());
    auto* weights = args.router_weight_host.data_ptr<float>();
    const moe::ExpertDropCounts counts = moe::SelectExpertDrops(
        rows, num_experts_, weights, mask, expert_drop_resident_.data(), params,
        &expert_drop_scratch_);
    drop_tokens_seen_.fetch_add(counts.tokens_seen, std::memory_order_relaxed);
    drop_flatness_bypasses_.fetch_add(counts.flatness_bypasses,
                                      std::memory_order_relaxed);
    if (counts.experts_dropped == 0) return;
    {
      // Task 1 decision note (a'): one synchronous tiny H2D. When copy_
      // returns, the corrected weights are globally visible, and every
      // survivor kernel is launched by exec work enqueued strictly after
      // this point on this thread, so no event ordering is needed.
      c10::cuda::CUDAGuard device_guard(router_weight_.device());
      router_weight_.copy_(args.router_weight_host, /*non_blocking=*/false);
    }
    std::vector<int> survivors;
    survivors.reserve(dispatch_experts.size());
    for (int expert_idx : dispatch_experts) {
      bool active = false;
      for (int r = 0; r < rows; ++r) {
        if (mask[static_cast<std::size_t>(r) * num_experts_ + expert_idx]) {
          active = true;
          break;
        }
      }
      if (active) survivors.push_back(expert_idx);
    }
    drop_tokens_changed_.fetch_add(counts.tokens_changed,
                                   std::memory_order_relaxed);
    drop_experts_dropped_.fetch_add(counts.experts_dropped,
                                    std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(route_state_mutex_);
      drop_by_layer_[layer_idx] += counts.experts_dropped;
    }
    dispatch_experts = std::move(survivors);
  } catch (...) {
    // Fail open: enqueue the PRE-drop set, exactly today's behavior. A
    // partially applied write-back is still correct because dropped experts
    // then execute with weight zero and survivors stay renormalized.
    drop_failures_.fetch_add(1, std::memory_order_relaxed);
  }
}

void ExpertDispatcher::RecordExpertDropTrace(const RouteArgs& args) {
  if (!expert_drop_trace_enabled_.load(std::memory_order_acquire)) return;
  try {
    if (!args.router_mask_host.defined() || !args.router_weight_host.defined())
      return;
    const int layer_idx = args.layer_idx;
    if (layer_idx < 0) return;
    if (args.router_mask_host.dim() != 2 ||
        args.router_mask_host.size(1) != num_experts_ ||
        args.router_weight_host.sizes() != args.router_mask_host.sizes())
      return;
    const int rows = static_cast<int>(args.router_mask_host.size(0));
    // Residency snapshot at dispatch (same lock-free atomic reads as the
    // fused selector). residency_known == 0 marks records the offline parser
    // must discard, since a zeroed bitmap would look like an all-miss layer.
    std::vector<std::uint8_t> resident(static_cast<std::size_t>(num_experts_),
                                       0);
    bool residency_known = !experts_.empty();
    for (int e = 0; residency_known && e < num_experts_; ++e) {
      if (e >= static_cast<int>(experts_.size()) ||
          layer_idx >= static_cast<int>(experts_[e].size()) ||
          !experts_[e][layer_idx] || !experts_[e][layer_idx]->node) {
        residency_known = false;
        break;
      }
      resident[e] = experts_[e][layer_idx]->node->resident_on_gpu.load(
                        std::memory_order_acquire)
                        ? 1
                        : 0;
    }
    const auto* weights = args.router_weight_host.data_ptr<float>();
    const auto* mask =
        static_cast<const std::uint8_t*>(args.router_mask_host.data_ptr());
    const std::size_t cells =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(num_experts_);
    std::lock_guard<std::mutex> lock(expert_drop_trace_mutex_);
    std::string& buf = expert_drop_trace_buffer_;
    const std::int64_t seq = expert_drop_trace_seq_++;
    const std::int32_t layer32 = layer_idx;
    const std::int32_t rows32 = rows;
    const std::uint8_t residency_flag = residency_known ? 1 : 0;
    buf.append(reinterpret_cast<const char*>(&seq), sizeof(seq));
    buf.append(reinterpret_cast<const char*>(&layer32), sizeof(layer32));
    buf.append(reinterpret_cast<const char*>(&rows32), sizeof(rows32));
    buf.append(reinterpret_cast<const char*>(&residency_flag),
               sizeof(residency_flag));
    buf.append(reinterpret_cast<const char*>(weights), sizeof(float) * cells);
    buf.append(reinterpret_cast<const char*>(mask),
               sizeof(std::uint8_t) * cells);
    buf.append(reinterpret_cast<const char*>(resident.data()),
               sizeof(std::uint8_t) * static_cast<std::size_t>(num_experts_));
  } catch (...) {
    // Tracing must never perturb dispatch correctness.
  }
}

void ExpertDispatcher::DumpExpertDropTrace(const std::string& path) {
  const std::string out_path = path.empty() ? expert_drop_trace_path_ : path;
  if (out_path.empty()) return;
  int num_layers = 0;
  if (!experts_.empty() && !experts_.front().empty())
    num_layers = static_cast<int>(experts_.front().size());
  std::lock_guard<std::mutex> lock(expert_drop_trace_mutex_);
  std::ofstream os(out_path, std::ios::binary | std::ios::trunc);
  if (!os) return;
  const char magic[8] = {'M', 'O', 'E', 'D', 'R', 'O', 'P', 'T'};
  const std::int32_t version = 1;
  const std::int32_t ne = num_experts_;
  const std::int32_t nl = num_layers;
  const std::int32_t reserved = 0;
  const std::int64_t nrec = expert_drop_trace_seq_;
  os.write(magic, sizeof(magic));
  os.write(reinterpret_cast<const char*>(&version), sizeof(version));
  os.write(reinterpret_cast<const char*>(&ne), sizeof(ne));
  os.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
  os.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));
  os.write(reinterpret_cast<const char*>(&nrec), sizeof(nrec));
  // Per-(layer, expert) fetch size in bytes, written once (static per node).
  for (int l = 0; l < num_layers; ++l) {
    for (int e = 0; e < num_experts_; ++e) {
      std::int64_t bytes = 0;
      if (e < static_cast<int>(experts_.size()) &&
          l < static_cast<int>(experts_[e].size()) && experts_[e][l] &&
          experts_[e][l]->node)
        bytes = experts_[e][l]->node->byte_size;
      os.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    }
  }
  os.write(expert_drop_trace_buffer_.data(),
           static_cast<std::streamsize>(expert_drop_trace_buffer_.size()));
  os.flush();
  expert_drop_trace_dumped_ = true;
}

void ExpertDispatcher::FlushExpertDropTrace() noexcept {
  try {
    if (!expert_drop_trace_enabled_.load(std::memory_order_acquire)) return;
    bool already = false;
    {
      std::lock_guard<std::mutex> lock(expert_drop_trace_mutex_);
      already = expert_drop_trace_dumped_;
    }
    if (!already) DumpExpertDropTrace(std::string());
  } catch (...) {
  }
}

std::map<std::string, std::int64_t> ExpertDispatcher::GetRoutingStats() const {
  // Read the device-side overflow counters before taking route_state_mutex_
  // (OutputFunc takes accum_mutex_ first, then route_state_mutex_).
  const std::int64_t accum_overflow_count =
      const_cast<ExpertDispatcher*>(this)->AccumOverflowCount();
  std::lock_guard<std::mutex> state_lock(route_state_mutex_);
  return {
      {"route_batches", route_batches_.load(std::memory_order_relaxed)},
      {"route_failures", route_failures_.load(std::memory_order_relaxed)},
      {"last_active_experts",
       last_active_experts_count_.load(std::memory_order_relaxed)},
      {"last_route_handoff_us",
       last_route_handoff_us_.load(std::memory_order_relaxed)},
      {"completion_events_retired",
       completion_events_retired_.load(std::memory_order_relaxed)},
      {"completion_events_outstanding",
       completion_events_outstanding_.load(std::memory_order_relaxed)},
      {"stale_failures_quarantined",
       stale_failures_quarantined_.load(std::memory_order_relaxed)},
      {"pending_retirement_callbacks",
       pending_retirement_callbacks_.load(std::memory_order_acquire)},
      {"stale_exec_items_dropped",
       stale_exec_items_dropped_.load(std::memory_order_relaxed)},
      {"accum_slot_dispatches",
       accum_slot_dispatches_.load(std::memory_order_relaxed)},
      {"accum_atomic_dispatches",
       accum_atomic_dispatches_.load(std::memory_order_relaxed)},
      {"accum_slot_last_bytes",
       accum_slot_last_bytes_.load(std::memory_order_relaxed)},
      {"accum_slot_peak_bytes",
       accum_slot_peak_bytes_.load(std::memory_order_relaxed)},
      {"accum_slot_overflow", accum_overflow_count},
      {"current_generation", static_cast<std::int64_t>(current_generation_.load(
                                 std::memory_order_acquire))},
      {"pending",
       static_cast<std::int64_t>(pending_.load(std::memory_order_acquire))},
      {"route_pending", route_pending_.load(std::memory_order_acquire) ? 1 : 0},
      {"grouped_batches", grouped_batches_.load(std::memory_order_relaxed)},
      {"grouped_experts", grouped_experts_.load(std::memory_order_relaxed)},
      {"retirement_quarantined",
       retirement_quarantined_.load(std::memory_order_acquire) ? 1 : 0},
  };
}

void ExpertDispatcher::FailDispatchForTest(std::uint64_t generation,
                                           const std::string& message) {
  FailDispatch(generation,
               std::make_exception_ptr(std::runtime_error(message)));
}

void ExpertDispatcher::QueueUnwaitedEventsForQuery(
    std::vector<CompletionEventRecord> records) noexcept {
  if (records.empty()) return;
  std::vector<CompletionRetireItem> items;
  items.reserve(records.size());
  for (const CompletionEventRecord& record : records) {
    items.push_back(CompletionRetireItem{record, false});
  }
  bool queued = false;
  try {
    queued = completion_retirement_queue_.Push(items);
  } catch (...) {
  }
  if (!queued) {
    // Push threw, or the queue is closed: hand the events to the destructor's
    // fallback drain so they are synchronized and destroyed, not leaked.
    std::lock_guard<std::mutex> lock(route_state_mutex_);
    destructor_fallback_events_.insert(destructor_fallback_events_.end(),
                                       std::make_move_iterator(records.begin()),
                                       std::make_move_iterator(records.end()));
  }
}

void ExpertDispatcher::CompletionRetirementFunc() {
  std::vector<CompletionRetireItem> pending;
  std::vector<CompletionRetireItem> incoming;
  while (true) {
    if (pending.empty()) {
      if (!completion_retirement_queue_.Pop(incoming)) {
        break;
      }
      pending = std::move(incoming);
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    while (completion_retirement_queue_.TryPop(incoming)) {
      pending.insert(pending.end(), std::make_move_iterator(incoming.begin()),
                     std::make_move_iterator(incoming.end()));
      incoming.clear();
    }

    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < pending.size(); ++i) {
      CompletionRetireItem& item = pending[i];
      cudaError_t status = item.caller_wait_consumed
                               ? cudaSuccess
                               : cudaEventQuery(item.record.event);
      if (status == cudaErrorNotReady) {
        if (write_idx != i) {
          pending[write_idx] = std::move(item);
        }
        ++write_idx;
        continue;
      }
      if (status != cudaSuccess) {
        auto error = std::make_exception_ptr(
            std::runtime_error(std::string("completion event query failed: ") +
                               cudaGetErrorString(status)));
        FailDispatch(item.record.generation, error);
        std::lock_guard<std::mutex> lock(route_state_mutex_);
        destructor_fallback_events_.push_back(std::move(item.record));
        continue;
      }
      ReleaseCompletionEvent(item.record.event, item.record.device);
      completion_events_retired_.fetch_add(1, std::memory_order_relaxed);
      completion_events_outstanding_.fetch_sub(1, std::memory_order_relaxed);
    }
    pending.resize(write_idx);
  }
}

cudaEvent_t ExpertDispatcher::AcquireCompletionEvent(int device) {
  {
    std::lock_guard<std::mutex> lock(completion_event_pool_mutex_);
    auto it = completion_event_pool_.find(device);
    if (it != completion_event_pool_.end() && !it->second.empty()) {
      cudaEvent_t event = it->second.back();
      it->second.pop_back();
      return event;
    }
  }
  c10::cuda::CUDAGuard device_guard(device);
  cudaEvent_t event = nullptr;
  CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  return event;
}

void ExpertDispatcher::ReleaseCompletionEvent(cudaEvent_t event,
                                              int device) noexcept {
  if (event == nullptr) return;
  std::lock_guard<std::mutex> lock(completion_event_pool_mutex_);
  completion_event_pool_[device].push_back(event);
}

void ExpertDispatcher::EnqueueRetirement(ExpertRetireArgs retire,
                                         cudaStream_t stream) {
  int retirement_fault =
      static_cast<int>(DispatchFaultPoint::RETIREMENT_CALLBACK_LAUNCH);
  if (dispatch_fault_for_test_.compare_exchange_strong(
          retirement_fault, 0, std::memory_order_acq_rel)) {
    throw std::runtime_error("injected retirement_launch failure");
  }
  const int gpu_id = retire.gpu_id;
  cudaEvent_t retire_event = AcquireCompletionEvent(gpu_id);
  cudaError_t ev_status = cudaEventRecord(retire_event, stream);
  if (ev_status != cudaSuccess) {
    ReleaseCompletionEvent(retire_event, gpu_id);
    throw std::runtime_error(
        std::string("expert retirement cudaEventRecord failed: ") +
        cudaGetErrorString(ev_status));
  }
  retire.retire_event = retire_event;
  pending_retirement_callbacks_.fetch_add(1, std::memory_order_acq_rel);
  // Undo the registration above: give the retire event back to the pool and
  // restore the pending count (waking the destructor's wait if it was the
  // last one).
  const auto undo_registration = [&]() noexcept {
    ReleaseCompletionEvent(retire_event, gpu_id);
    if (pending_retirement_callbacks_.fetch_sub(1, std::memory_order_acq_rel) ==
        1) {
      std::lock_guard<std::mutex> lock(retirement_callback_mutex_);
      retirement_callback_cv_.notify_all();
    }
  };
  bool queued = false;
  try {
    queued = retirement_queue_.Push(retire);
  } catch (...) {
    undo_registration();
    throw;
  }
  if (!queued) {
    // The queue is closed: nobody will ever retire this expert. Surface it
    // as a dispatch failure (callers fail the dispatch and restore the
    // expert's state) instead of leaking the event and the pending count.
    undo_registration();
    throw std::runtime_error(
        "EnqueueRetirement: retirement queue is closed; expert retirement "
        "was not queued");
  }
}

void ExpertDispatcher::RetireOneExpert(const ExpertRetireArgs& args) noexcept {
  try {
    if (args.evict) {
      args.expert_node->node->SetDevice(args.expert_node->node->default_host,
                                        true, nullptr);
      gpu_overload_[args.gpu_id].store(false, std::memory_order_release);
    }
    if (args.managed_transient) {
      args.expert_node->node->is_overflow = false;
    }
    args.expert_node->node->exec_state.store(NodeExecState::IDLE,
                                             std::memory_order_release);
    // Leases release only after the IDLE publish: a zero lease count then
    // implies the node is enqueueable again, so callers may use lease
    // drain as the retirement barrier.
    if (args.execution_lease_id != 0 && kDemandResidencyClient != nullptr) {
      kExpertResidencyManager->RecordLastUse(args.execution_key, nullptr);
      kDemandResidencyClient->ReleaseLease(args.execution_lease_id);
      kDemandResidencyClient->ReapWorkspace(args.gpu_id);
      kDemandResidencyClient->ReapRetired(args.gpu_id);
    }
    if (args.residency_lease != 0 && kExpertResidencyManager) {
      kExpertResidencyManager->ReleaseLease(args.residency_lease);
    }
    NotifyCacheWaiters(args.gpu_id);
  } catch (...) {
    FailDispatch(args.generation, std::current_exception(),
                 {FailureContext{args.expert_node, args.gpu_id, false, false,
                                 args.evict}});
  }
}

void ExpertDispatcher::RetirementFunc() {
  std::vector<ExpertRetireArgs> pending;
  ExpertRetireArgs incoming;
  while (true) {
    if (pending.empty()) {
      if (!retirement_queue_.Pop(incoming)) {
        break;
      }
      pending.push_back(std::move(incoming));
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    while (retirement_queue_.TryPop(incoming)) {
      pending.push_back(std::move(incoming));
    }

    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < pending.size(); ++i) {
      ExpertRetireArgs& args = pending[i];
      cudaError_t st = cudaSuccess;
      if (args.retire_event != nullptr) {
        int query_fault =
            static_cast<int>(DispatchFaultPoint::RETIREMENT_EVENT_QUERY);
        if (dispatch_fault_for_test_.compare_exchange_strong(
                query_fault, 0, std::memory_order_acq_rel)) {
          st = cudaErrorUnknown;
        } else {
          st = cudaEventQuery(args.retire_event);
        }
      }
      if (st == cudaErrorNotReady) {
        // No synchronization on the fast path: poll again on a later pass.
        if (write_idx != i) {
          pending[write_idx] = std::move(args);
        }
        ++write_idx;
        continue;
      }
      bool drain_failed = false;
      if (st != cudaSuccess) {
        // The retire event errored, so the GPU work it guards may still be in
        // flight and the event itself is not trustworthy. Never pool it for
        // reuse; hand it to the destructor's device drain instead.
        if (args.retire_event != nullptr) {
          std::lock_guard<std::mutex> lock(route_state_mutex_);
          destructor_fallback_events_.push_back(CompletionEventRecord{
              args.retire_event, args.generation, args.gpu_id});
          args.retire_event = nullptr;
        }
        // Drain the device that owns the work (not the caller's current one):
        // if the drain proves the work complete, retirement may proceed
        // normally; otherwise keep the node claimed and its leases held.
        cudaError_t drain_status = cudaSetDevice(args.gpu_id);
        if (drain_status == cudaSuccess) {
          drain_status = cudaDeviceSynchronize();
        }
        if (drain_status != cudaSuccess) {
          drain_failed = true;
          retirement_quarantined_.store(true, std::memory_order_release);
          DLOG_ERROR(
              "ExpertDispatcher::RetirementFunc: retirement event query "
              "failed: ",
              cudaGetErrorString(st),
              "; device drain failed: ", cudaGetErrorString(drain_status));
          FailDispatch(
              args.generation,
              std::make_exception_ptr(std::runtime_error(
                  std::string("expert retirement event query failed: ") +
                  cudaGetErrorString(st) + "; device drain failed: " +
                  cudaGetErrorString(drain_status))));
        } else {
          DLOG_ERROR(
              "ExpertDispatcher::RetirementFunc: retirement event query "
              "failed: ",
              cudaGetErrorString(st), "; drained with cudaDeviceSynchronize");
        }
      } else if (args.retire_event != nullptr) {
        ReleaseCompletionEvent(args.retire_event, args.gpu_id);
        args.retire_event = nullptr;
      }
      if (!drain_failed) {
        if (args.group_items.empty()) {
          RetireOneExpert(args);
        } else {
          for (const auto& item : args.group_items) {
            RetireOneExpert(item);
          }
        }
      }
      if (pending_retirement_callbacks_.fetch_sub(
              1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(retirement_callback_mutex_);
        retirement_callback_cv_.notify_all();
      }
    }
    pending.resize(write_idx);
  }
}

std::uint64_t ExpertDispatcher::SetInputsWithInvocation(
    const torch::Tensor& hidden_states, const torch::Tensor& router_mask,
    const torch::Tensor& router_weight) {
  SetInputs(hidden_states, router_mask, router_weight);
  current_invocation_id_ =
      invocation_counter_.fetch_add(1, std::memory_order_acq_rel) + 1;
  return current_invocation_id_;
}

void ExpertDispatcher::SetOverlapComputeTimingEnabled(bool enabled) {
  overlap_timing_enabled_.store(enabled, std::memory_order_release);
}

std::vector<ExpertComputeSample> ExpertDispatcher::DrainComputeSamples() {
  std::lock_guard<std::mutex> lock(compute_samples_mutex_);
  std::vector<ExpertComputeSample> drained;
  drained.swap(compute_samples_);
  return drained;
}
