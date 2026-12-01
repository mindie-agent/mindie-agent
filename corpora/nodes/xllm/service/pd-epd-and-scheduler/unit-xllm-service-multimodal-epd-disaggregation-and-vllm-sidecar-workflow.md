---
category: workflow
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm-service
  revision: a1251f453dd1c601bab17fba7badd523f843c518
domain_path: xllm/service/pd-epd-and-scheduler
evidence_strength: software_contract
id: unit-xllm-service-multimodal-epd-disaggregation-and-vllm-sidecar-workflow
inherits_from:
- unit-xllm-service-etcd-pd-epd-and-hybrid-slo-scheduling-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:vllm_sidecar/sidecar.py#L1-L120
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/examples/vllm_backend/README.md#L1-L84
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/managers/instance_mgr.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/distributed_runtime/vlm_master.cpp#L1-L120
  source_digest: e40ce52a203de806cd90fed5086f7a3577c18c94fe4e816b26c5497df073586e
  source_locator: xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:vllm_sidecar/sidecar.py
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L3
title: xLLM multimodal VLM/EPD disaggregation constraints, offline prompt-as-is guard,
  and vllm_sidecar etcd lease workflow
triggers:
  error_signatures:
  - VLM disaggregated PD does not support KV cache PULL
  - use_prompt_as_is expects exactly 1 message holding the final prompt
  - Fail to initialize channel for
  - heartbeat 409 (stale/unknown), re-registering
  keywords:
  - VLMMaster
  - vllm_sidecar
  - backend_type
  - use_prompt_as_is
  - max_encoder_cache_size
  - max_processor_cache_items
  - X-Internal-Token
  - VllmMetricsScraper
  - VllmHealthProbe
  - enable_mmrs_fusion
---
## Multi-Stage Multimodal VLM/EPD Disaggregation & `vllm_sidecar` Integration Workflow

### Step 1: Validate VLM / Multimodal Disaggregated Startup Invariants (`VLMMaster`)
1. When initializing `VLMMaster` (`xllm/core/distributed_runtime/vlm_master.cpp`), enforce the five startup guards before launching workers:
   - **Push-Only Disaggregated KV Transfer**: `CHECK(!options_.enable_disagg_pd() || options_.kv_cache_transfer_mode() != "PULL")` — VLM disaggregated PD requires `PUSH` mode because `PULL` is unsupported on `VLMEngine`.
   - **No EPLB on VLM**: `CHECK(!EPLBConfig::get_instance().enable_eplb())` because `VLMEngine` has no EPLB control plane.
   - **Task Pipeline Isolation**: When `enable_task_pipeline()` is enabled, enforce `dp_size == 1 && cp_size == 1 && !enable_disagg_pd()`.
   - **No Basic Host KV Offload**: Enforce `host_blocks_factor() <= 1.0`.
   - **Speculative VLM Isolation**: When `should_use_vlm_speculative_engine(options)` is true (`SpeculativeEngineBase<VLMEngine>`), disable `enable_disagg_pd()`, `enable_service_routing()`, and `enable_adaptive_target_verify()`.
2. Size multimodal encoder/processor caches explicitly via `--max_encoder_cache_size`, `--max_processor_cache_items`, and `--limit_image_per_prompt`, and enable multimodal sequence reduction fusion via `--enable_mmrs_fusion` (`--mmrs_comm_mode`) when applicable.

### Step 2: Prevent Vision Placeholder Duplication Between Online and Offline VLM Paths
1. **Online Serving Path (`use_prompt_as_is = false`)**: Pass structured multi-turn `std::vector<Message>` through `VLMRequestFactory`, which applies `JinjaChatTemplate` and `MultimodalProcessorBase` once to insert vision token placeholders.
2. **Offline Batch Path (`handle_batch_request_with_image_urls`, `use_prompt_as_is = true`)**:
   - Offline callers (`vllm-ascend`-compatible entrypoint) supply prompts that already contain expanded chat-template vision placeholders. Applying `JinjaChatTemplate` a second time duplicates vision placeholders and crashes prompt processing.
   - Enforce `join_message_texts(messages)` (`messages.size() == 1` containing the final prompt text plus non-text `image_url` items); if a caller passes multi-turn messages with `use_prompt_as_is=true`, fail immediately on the caller thread via `throw_prompt_as_is_error()`.

### Step 3: Register External `vLLM` / Multimodal Sidecar Backends in `xllm-service` (`vllm_sidecar/sidecar.py`)
1. Launch `python -m vllm_sidecar.sidecar` alongside the external `vLLM` (or `vLLM-Ascend` / `vLLM-Omni`) HTTP server with `--etcd-endpoints`, `--vllm-url http://127.0.0.1:18000`, `--register-addr 127.0.0.1:18000` (bare `host:port` with **no `http://` scheme**), `--backend-type vllm`, `--instance-type DEFAULT`, and `--xllm-service-url http://127.0.0.1:9998`.
2. **Bare `host:port` Requirement for `brpc::Channel::Init` (`instance_mgr.cpp`)**:
   - When `info.backend_type == "vllm"`, `InstanceMgr::init_brpc_channel()` sets `options.protocol = "http"`, `options.max_retry = 0`, and passes `instance_name` directly to `channel->Init()`. Passing a `http://` prefix causes bRPC to treat `http` as a naming service and fail with `Unknown naming service`; `gather_link_operations()` also skips `DisaggPDService::LinkInstance` RPCs for `backend_type == "vllm"`.

### Step 4: Maintain Health-Gated Lease Keepalive & `409` Incarnation Resync (`Sidecar.run`)
1. `Sidecar.run()` waits for `VllmHealthProbe.is_healthy()` (`/health` + `/v1/models` `served_model()`), grants an etcd lease (`--lease-ttl 6`), and writes `XLLM:DEFAULT:<register_addr>` with a fresh 12-hex-char `incarnation_id`.
2. Every `--keepalive-interval` (`2.0s`), refresh the etcd lease (`lease_keepalive`) and scrape Prometheus `/metrics` via `VllmMetricsScraper` to POST `load_metrics` and `latency_metrics` to `/v1/internal/heartbeat` (attaching `X-Internal-Token` when `--internal-token` is set).
3. If `vLLM` fails `--health-fail-threshold` (`3`) consecutive probes, immediately revoke the etcd lease (`_deregister()`); if `/v1/internal/heartbeat` returns HTTP `409` (master has evicted or does not recognize `incarnation_id`), drop `_lease_id` and call `_register()` to mint a new incarnation and resynchronize with `xllm-service`.
