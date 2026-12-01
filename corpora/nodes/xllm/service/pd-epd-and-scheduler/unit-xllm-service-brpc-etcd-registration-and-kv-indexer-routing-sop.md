---
category: sop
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
id: unit-xllm-service-brpc-etcd-registration-and-kv-indexer-routing-sop
inherits_from:
- unit-xllm-service-etcd-pd-epd-and-hybrid-slo-scheduling-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/loadbalance_policy/cache_aware_routing.cpp#L1-L120
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/managers/instance_mgr.cpp#L1-L120
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/kv_indexer/kv_directory.h#L1-L115
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:docs/zh/kv_events.md#L1-L120
  source_digest: c2ceec9236b55bab077559e97f01e23a3bbb8c8482a0ce028953cebf0831e6c6
  source_locator: xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/loadbalance_policy/cache_aware_routing.cpp
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM-Service bRPC/etcd registration, incarnation-bound state reconciliation,
  ZMQ KVDirectory, and Cache-Aware Routing (CAR) SOP
triggers:
  error_signatures:
  - CAR has no KV event directory; prefill hit ratios are zero
  - Instance lease deleted, probe failed, enter suspect state
  - car_host_hit_weight must be in [0, 1]
  - car_prefill_lambda must be in [0, 1]
  keywords:
  - InstanceMgr
  - KVDirectory
  - CacheAwareRouting
  - kv_events_config_file
  - incarnation_id
  - LEASE_LOST
  - SUSPECT
  - event_port_offset
  - replay_port_offset
  - car_prefill_lambda
---
## Standard Operating Procedure

1. **Enforce Incarnation-Bound Etcd Registration & 3-State Liveness Reconciliation (`InstanceMgr`)**:
   - `InstanceMgr` watches etcd prefixes `XLLM:DEFAULT:`, `XLLM:PREFILL:`, `XLLM:DECODE:`, and `XLLM:MIX:` (plus `XLLM:LOADMETRICS:` on non-master replicas) while maintaining a strict two-level lock hierarchy (`L1: cluster_mutex_` $\to$ `L2: metrics_mutex_`, never calling `brpc::Channel::Init` or `LinkInstance` RPCs while holding `cluster_mutex_`).
   - Bind every routed request to its selected `prefill_incarnation_id` and `decode_incarnation_id` via `bind_request_instance_incarnations()` before dispatch, and revalidate under `scheduler_->admission_mutex_` via `request_instances_match()` so an address-reusing restart (`new incarnation_id`) never inherits stale routing or metrics.
   - **Three-State Instance Lifecycle (`ACTIVE` $\to$ `LEASE_LOST` $\to$ `SUSPECT`)**:
     - When an etcd `DELETE` event arrives, run an immediate HTTP `/health` probe (`probe_instance_health`). If `/health` returns `200`, transition to `LEASE_LOST` (still schedulable while heartbeats continue within `lease_lost_heartbeat_timeout_ms`).
     - If the health probe fails or `LEASE_LOST` heartbeats time out, `mark_instance_suspect()` transitions the instance to `SUSPECT` (excluded from scheduling and KV indexing). Only after `detect_disconnected_instance_interval` expires in `reconcile_instance_states()` is `deregister_instance()` invoked to issue `UnlinkInstance` RPCs and cancel in-flight requests.

2. **Configure Background ZMQ KV Event Discovery & Full-Snapshot Recovery (`KVDirectory`)**:
   - Enable ZMQ KV event publishing on `xllm` engines (`--enable_prefix_cache=true --block_size=128 --kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:18000","replay_endpoint":"tcp://*:38000","topic":"xllm-kv"}'`) and pass `--kv_events_config_file=<path>` (a JSON file path, unlike the engine's JSON string) to `xllm_master_serving`.
   - With `discovery.enabled=true` (`event_port_offset=10000`, `replay_port_offset=30000`, `refresh_interval_ms=1000`), `KVDirectory` reconciles the local `InstanceMgr` snapshot off the request path and derives per-DP endpoints from the registered HTTP `<host>:<port>`:
     - Live event SUB endpoint: `tcp://<host>:(port + event_port_offset + dp_rank)` (3-frame envelope: `topic | big-endian uint64 seq | MessagePack [timestamp, events, dp_rank]`).
     - Snapshot recovery DEALER endpoint: `tcp://<host>:(port + replay_port_offset + dp_rank)` (sends `[empty_delimiter, 8-byte start_seq]`, receives `[empty_delimiter, watermark_seq, MessagePack]` until `UINT64_MAX`/empty terminator, and merges buffered live increments up to `max_buffered_bytes = 16 MiB`).
   - Only `DEFAULT`, `PREFILL`, and `MIX` (currently acting as `PREFILL`) instances are indexed (up to `max_streams = 128`, `max_blocks_per_stream = 262144`); any sequence gap or parent-chain miss invalidates `synchronized` to `false` until snapshot resync completes.

3. **Route Prefill & Decode Candidates via Cache-Aware Routing (`CacheAwareRouting`)**:
   - Activate with `--load_balance_policy=CAR --car_prefill_lambda=0.5 --car_host_hit_weight=0.5`.
   - **Conservative Multi-DP Prefix Credit (`prefix_benefits`)**: Because the service-to-engine routing protocol selects an instance rather than pinning a specific `dp_rank`, `prefix_benefits()` requires **all `dp_size` ranks** of the matching `incarnation_id` to report `synchronized == true` (`matched_ranks == candidate.dp_size`) and takes the **minimum** `kv_hit_ratio` across all DP ranks:
     $$\text{kv\_hit\_ratio} = \operatorname{clamp}\left(\frac{\text{device\_hit\_tokens} + w_{\text{host}} \cdot \text{host\_only\_hit\_tokens}}{\text{prompt\_tokens}}, 0.0, 1.0\right)$$
   - **Prefill vs Decode Cost Functions**:
     - Select the `PREFILL`/`DEFAULT` candidate minimizing $\lambda \cdot (1 - \text{kv\_hit\_ratio}) + (1 - \lambda) \cdot \frac{\text{waiting\_requests\_num}}{\max \text{waiting\_requests\_num}}$.
     - Select the `DECODE` candidate minimizing $\text{gpu\_cache\_usage\_perc} + \frac{\text{waiting\_requests\_num}}{\max \text{waiting\_requests\_num}}$ (never treating decode reserved blocks as reusable prefill prefixes).
