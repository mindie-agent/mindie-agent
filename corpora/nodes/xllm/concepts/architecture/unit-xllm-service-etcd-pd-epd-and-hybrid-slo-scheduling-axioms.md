---
category: axiom
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/concepts/architecture
evidence_strength: software_contract
id: unit-xllm-service-etcd-pd-epd-and-hybrid-slo-scheduling-axioms
inherits_from: []
provenance:
  repository: xLLM-AI/xllm-service
  revision: a1251f453dd1c601bab17fba7badd523f843c518
  evidence_refs:
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/managers/instance_mgr.cpp#L1-L120
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/loadbalance_policy/cache_aware_routing.cpp#L1-L120
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/scheduler.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/disagg_pd_scheduler.cpp#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/runtime/mm_embed_vlm_worker_impl.cpp#L1-L111
  source_digest: 09cfcaf3c86d4f6f0e4d6dfe87f0939d29c9a1e7beb028eaeb090651ea93f77b
  source_locator: xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/managers/instance_mgr.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L1
title: xLLM-Service brpc+etcd cluster coordination, KVDirectory cache-aware routing,
  online/offline SLO preemption, adaptive PD switching, and EPD disaggregation axioms
triggers:
  error_signatures:
  - EtcdClient watch lease expired
  - DisaggPDScheduler KV transfer route failed
  - ZeroEvictionScheduler watermark exceeded
  keywords:
  - xllm_http_server
  - EtcdClient
  - LoadBalancePolicy
  - DisaggPD
  - EPDScheduler
  - ZeroEvictionScheduler
---
## Core Invariants

1. **`brpc` + `etcd` Instance Lifecycle, Incarnation Binding, and Suspect Window (`InstanceMgr`)**:
   - `xllm_service::InstanceMgr` discovers and watches `DEFAULT`, `PREFILL`, `DECODE`, and `MIX` instances in `etcd` (`ETCD_KEYS_PREFIX_MAP` and `ETCD_LOADMETRICS_PREFIX`), automatically orchestrating `LinkInstance` / `UnlinkInstance` (`DisaggPDService_Stub`) across P/D peers upon registration or removal.
   - Every instance registration carries an `incarnation_id` and `InstanceRuntimeState` (`ACTIVE` vs `SUSPECT`). When an etcd lease/heartbeat times out, the instance enters `SUSPECT` (`suspect_instances_`) and is excluded from scheduling (`is_instance_schedulable`); only after `suspect_interval_ms` expires without heartbeat recovery does `deregister_instance` unlink peers and abort in-flight requests under `scheduler_->admission_mutex_`.
   - Before dispatching any request, `bind_request_instance_incarnations` pins `prefill_incarnation_id` and `decode_incarnation_id`, and `request_instances_match` re-verifies them under `admission_mutex_` so stale routing decisions cannot land on a restarted or deregistered instance.

2. **Cache-Aware Routing (`KVDirectory` & `CacheAwareRouting`)**:
   - `KVDirectory` maintains an asynchronous prefix index updated by KV cache events. In `CacheAwareRouting::select_instances_pair` (`cache_aware_routing.cpp`), `prefix_benefits` credits prefix cache hits (`(device_hit_tokens + host_hit_weight * host_only_hit_tokens) / prompt_tokens`) **only** when `match.prefix.synchronized == true`, `match.incarnation_id == candidate.incarnation_id`, and every DP rank (`matched_ranks == candidate.dp_size`) reports a match, taking the minimum benefit across all DP ranks because the service protocol does not pin a local DP rank.
   - Prefill instance selection minimizes `prefill_lambda_ * (1.0 - kv_hit_ratio) + (1.0 - prefill_lambda_) * queue_cost`, while decode instance selection minimizes `gpu_cache_usage_perc + queue_cost`.

3. **SLO-Aware Routing, Adaptive P$\leftrightarrow$D Role Switching, and Online/Offline Preemption (`SloAwarePolicy` & `DisaggPDScheduler`)**:
   - `InstanceMgr::select_instance_pair_on_slo` uses per-instance `TimePredictor` models (`ttft_profiling_data` and `tpot_profiling_data` calibrated at startup by `DisaggPDScheduler::profile_ttft()` / `profile_tpot()`) to estimate TTFT and TPOT against `FLAGS_target_ttft` and `FLAGS_target_tpot`.
   - **Adaptive PD Role Switching**: When prefill instances exceed `FLAGS_target_ttft` while a decode instance has spare TPOT headroom (`min_estimated_tpot < FLAGS_target_tpot * (N_d - 1) / N_d`), prefill is offloaded to that decode instance. When no decode instance meets `FLAGS_target_tpot` and prefill has surplus capacity, `flip_prefill_to_decode` converts a prefill instance into `InstanceType::DECODE` (preserving at least 1 schedulable prefill instance); when a decode instance drains to `decode_request_num == 0`, `flip_decode_to_prefill` returns it to `PREFILL` (preserving at least 1 decode instance).
   - **Online/Offline Priority & Zero-Eviction Restore**: `DisaggPDScheduler` orders dispatch queues via `RequestPriorityComparator` (`!a->offline()` strictly precedes offline requests, breaking ties by earliest `created_time()`), and `ContinuousSchedulerBase` enforces a `60s` timeout (`kDecodeRestoreTimeout`) when restoring preempted decode KV cache blocks before failing with `RESOURCE_EXHAUSTED`.

4. **Multimodal EPD 3-Stage Disaggregation (`MMEmbedVLMWorkerImpl` & `mm_embed`)**:
   - Multimodal requests support 3-stage Encode-Prefill-Decode (EPD) disaggregation where dedicated vision encoder instances run with `task="mm_embed"` (`MMEmbedVLMWorkerImpl::init_model` sets `context.set_encoder_embedding_mode(true)`).
   - `MMEmbedVLMWorkerImpl::step` executes `vlm_model->encode(execution_params)` to extract `"image|embedding"` tensors and groups them by sequence (`sample_output.mm_embeddings`), which are then forwarded to downstream Prefill and Decode instances without duplicating ViT weights or vision compute on LLM nodes.
