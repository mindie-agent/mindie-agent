---
category: workflow
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
domain_path: xllm/runtime/graph-and-xtensor
evidence_strength: software_contract
id: unit-xllm-mspti-mstx-range-and-profile-manager-calibration-workflow
inherits_from:
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/profile/profile_manager.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/npu/npu_profiler.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/common/mspti_helper.cpp#L1-L120
  source_digest: 54e5bcd19ae1a7c8b1f89992e7e9382c13279f1b8eff68b001a9015fb7b0a8b7
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/profile/profile_manager.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L3
title: xLLM NpuProfiler (aclprof), MSPTI/MSTX Range Tracing, and ProfileManager Startup
  Calibration Workflow
triggers:
  error_signatures:
  - libmspti.so dlopen failed
  - mstxRangeStartA symbol not found
  - ProfileManager polynomial curve fit singular matrix
  keywords:
  - MsptiHelper
  - MstxRange
  - ProfileManager
  - TimePredictor
  - colPivHouseholderQr
  - profile_step
---
## Workflow Goal & Applicability

This end-to-end workflow governs startup latency/memory calibration and ACL graph warmup in `ProfileManager`, online NPU trace capture via `NpuProfiler` (`aclprof`), and stream-accurate operator/HCCL activity tracing via `MstxRange` and `MsptiMetrics`.

## End-to-End Execution Steps

1. **Stage 1: `ProfileManager` Startup Calibration & ACLGraph Warmup (`profile_manager.cpp`)**:
   - **Global Decode Batch Cap**: Bound `max_decode_batch_size` by `min(max_seqs_per_batch, max_concurrent_requests)` and clamp via `npu::acl_graph_max_global_batch_size(max_decode_batch_size, acl_graph_decode_batch_size_limit, dp_size)`.
   - **Decode Graph Warmup Plan**: Build `decode_graph_warmup_plan_` via `build_profile_decode_warmup_plan(options_, max_decode_batch_size)`. When `Platform::is_npu()`, `dp_size == 1`, `is_python_model_impl`, and `enable_graph_mode_decode_no_padding` hold, expand `plan.batch_sizes` to every exact integer `1..limit` so intermediate sequence counts (e.g., `3`) are captured ahead of serving.
   - **Step-Time & Token-Budget Fitting**:
     - If `enable_profile_step_time()` is enabled, run `profile_step_time(false)` over odd batch sizes `1, 3, ..., min(max_seqs_per_batch, 23)` (`build_step_time_profile_batch_sizes`) to fit quadratic prefill (`TimePredictor(..., is_prefill=true)`) and decode (`is_prefill=false`) latency models.
     - If `enable_profile_token_budget()` is enabled, run `profile_token_budget()` to solve max prefill tokens under `max_global_tpot_ms`.
   - **Graph vs Eager Warmup & Speculative Calibration**:
     - Under `enable_graph() && !disable_graph_warmup()`, execute `warmup_for_graph()` using `warmup_decode_seq_len(fia_enabled, max_context_len)` (`2048` when `fia_enabled == true`, `16` otherwise) so FusedInferAttention dynamic workspace allocations are sized accurately.
     - When `enable_adaptive_target_verify()` or `enable_adaptive_draft_step()` is active, force greedy sampling (`sampling.temperature = 0.0F` in `configure_profile_sampling`) and execute `calibrate_spec_startup()` / `calibrate_draft_step_startup()`.

2. **Stage 2: Online `aclprof` Session Capture & Finalization (`npu_profiler.cpp`)**:
   - Start capture via `NpuProfiler::get_instance().start(profile_dir, device_id)`:
     1. Create a collision-free session directory `xllm_npu_<pid>_XXXXXX` via `mkdtemp` and call `aclprofInit(output_dir_.c_str(), output_dir_.size())`.
     2. Create device config via `aclprofCreateConfig(&device, 1, ACL_AICORE_NONE, nullptr, kProfilingActivities)` where `kProfilingActivities = ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_HCCL_TRACE`, then call `aclprofStart`.
   - Stop capture via `NpuProfiler::get_instance().stop(device_id)`:
     1. Call `aclprofStop(capture.config.get())`. If `aclprofStop` fails, retain ownership in `configs_` (`capture.stopped = false`) so `/stop_profile` can be retried; **never** call `aclprofFinalize()` while any device remains unstopped.
     2. Once all devices in `configs_` are stopped and destroyed (`aclprofDestroyConfig`), `finalize_if_idle()` invokes `aclprofFinalize()` and logs the export command: `msprof --export=on --output=<output_dir_>`.

3. **Stage 3: Fine-Grained `MstxRange` & `MsptiMetrics` Callback Tracing (`mspti_helper.cpp`)**:
   - Wrap critical runtime regions with `MstxRange(name)`: constructor resolves `c10_npu::getCurrentNPUStream(dev_id)` and starts `mstxRangeStartA(name, stream_)`; destructor calls `aclrtSynchronizeStream(stream_)` before `mstxRangeEnd(mstx_id_)`.
   - When compiled with `USE_MSPTI`, `MsptiMetrics::register_subscriber()` subscribes `user_buffer_request` (`5 MiB` buffer aligned to `ALIGN_SIZE = 64` bytes) and `user_buffer_complete` callbacks for `MSPTI_ACTIVITY_KIND_{MARKER,MEMORY,HCCL,KERNEL}`, emitting structured JSON records (`AscendKind: "MARKER" | "MEMORY" | "HCCL" | "KERNEL"`).

## Verification & Troubleshooting

- **Verification**: Confirm `NPU profiling data flushed to: <dir>` in logs after stopping all ranks, and verify `msprof --export=on --output=<dir>` produces timeline JSONs containing `ACL_API`, `TASK_TIME`, and `HCCL_TRACE` tracks.
- **Troubleshooting**: If `start()` logs `"Previous NPU profiling session has not finalized. Retry /stop_profile before starting another session"`, one or more NPU devices failed `aclprofStop` or have not yet called `stop(device_id)`; retry `/stop_profile` across all worker devices before starting a new window.
