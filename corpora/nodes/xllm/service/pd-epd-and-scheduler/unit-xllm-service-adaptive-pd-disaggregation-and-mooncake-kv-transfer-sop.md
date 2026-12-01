---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/service/pd-epd-and-scheduler
evidence_strength: software_contract
id: unit-xllm-service-adaptive-pd-disaggregation-and-mooncake-kv-transfer-sop
inherits_from:
- unit-xllm-service-etcd-pd-epd-and-hybrid-slo-scheduling-axioms
provenance:
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/disagg_pd_scheduler.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kv_cache/transfer/mooncake_kv_cache_transfer.h#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kv_cache/transfer/pd_topology_guard.h#L1-L53
  - xLLM-AI/xllm-service@a1251f453dd1c601bab17fba7badd523f843c518:xllm_service/scheduler/managers/instance_mgr.cpp#L1-L120
  source_digest: 22ac0f77ac8bd568afa828c68275cfebf3122f7ac1261c02b8c86a3fb5e9403e
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/scheduler/disagg_pd_scheduler.h
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L2
title: xLLM adaptive PD disaggregation (PREFILL/DECODE/MIX role flip), DisaggPDScheduler,
  and Mooncake KV transfer SOP
triggers:
  error_signatures:
  - Instance type is not set in disagg pd mode
  - Disaggregated PD requires a KV cache transfer coordinator
  - Fail to link instance during registration
  keywords:
  - DisaggPDScheduler
  - MooncakeKVCacheTransferDefault
  - MooncakeVirtualKVCacheTransfer
  - KVCacheTransferCoordinator
  - flip_prefill_to_decode
  - flip_decode_to_prefill
  - check_pd_topo
  - transfer_listen_port
  - disagg_pd_port
  - hccn.conf
---
## Standard Operating Procedure

1. **Configure Disaggregated PD Roles, RoCE `/etc/hccn.conf` & Cluster Linking (`DisaggPDScheduler`)**:
   - Launch each `xllm` PD instance with `--enable_disagg_pd=true`, explicit `--instance_role=PREFILL|DECODE|MIX`, `--etcd_addr=<host>:<port>`, distinct `--transfer_listen_port` (Mooncake/HCCL data plane), and distinct `--disagg_pd_port` (bRPC `DisaggPDService` control plane). On Ascend NPU containers, bind-mount `/etc/hccn.conf` from the host so RoCE NIC discovery succeeds.
   - Upon etcd registration in `InstanceMgr::register_instance()`, `gather_link_operations()` builds the peer link list (`PREFILL` links to all `DECODE` instances; `DECODE` links to all `PREFILL` instances; `MIX` links to all non-self peers) and executes `call_link_instance()` outside `cluster_mutex_`. If any `LinkInstance` RPC fails, `run_link_operations()` rolls back already-linked peers via `call_unlink_instance()`.
   - Before transferring KV across instances, validate `(dp_size, tp_size)` compatibility via `check_pd_topo(local, remote, kv_mode)` (`ALLOW_HOMO`, `ALLOW_HETERO`, or `DENY_HETERO`).

2. **Execute Two-Phase Prefill-to-Decode Handoff & Reservation Release (`disagg_pd_scheduler.h`)**:
   - **Phase 1 (`dispatch_requests` $\to$ `decode_schedule`)**: The Prefill instance reserves destination KV blocks on the selected Decode instance (`try_allocate(sequence)`). Permanent capacity violations (`exceeds_decode_capacity`, accounting for flat block `0` reserved for padding so only `num_blocks - 1` blocks are usable) return HTTP `413` (`kDecodeAddNewPromptTooLongStatusCode`) or `400` (`kDecodeAddNewInvalidRequestStatusCode`) via `do_permanent_rejection()` without retry.
   - **Phase 2 (`prefill_send_first_generation` $\to$ `decode_recv_first_generation`)**: After Prefill computes the prompt KV cache and first token, it sends `(req_id, reservation_id, token_id, kv_cache_transfer_mode, src_cluster_ids, src_addrs, source_mappings, src_dp_size, src_dp_rank, mtp_bootstrap_embedding, num_cached_tokens)` to Decode.
   - **Asynchronous Reservation Cleanup**: If Prefill fails or cancels after Phase 1, dispatch `release_reservation(req_id, reservation_id)` on the dedicated `reservation_release_threadpool_` so retry/cleanup never blocks `FirstGeneration` or local KV reclamation.

3. **Transfer KV Blocks via Default or VirtualMemory Mooncake Transfer (`mooncake_kv_cache_transfer.h`)**:
   - **`MooncakeKVCacheTransferDefault`**: Registers per-layer main KV tensors first (`main_layout_`, offset `0`) and appends speculative draft KV tensors after (`spec_layout_`) in `MooncakeKVCacheTransferEngine`. Supports both `pull_kv_blocks()` (Decode pulls via `KVCacheTransferCoordinator`) and NPU/MLU/DCU layer-synchronized `push_kv_blocks()` (`KVPushSynchronizerImpl` with `kv_split_rank` / `kv_split_size`).
   - **`MooncakeVirtualKVCacheTransfer`**: Registers the unified VMM shared memory region via `VirtualKVCacheTransferMemoryProvider` and translates block transfers into `ExplicitResourceMapping` offsets (`VirtualKVCacheLayerGlobalOffsets`).

4. **Dynamically Flip `MIX` Instances Between Prefill and Decode Under `SLO_AWARE` (`instance_mgr.cpp`)**:
   - When `--load_balance_policy=SLO_AWARE` is active, `select_instance_pair_on_slo()` evaluates `estimated_prefill_time` against `FLAGS_target_ttft` and `time_predictor.predict_tpot()` against `FLAGS_target_tpot`:
     - **Prefill Overload Spillover**: If `min_prefill_time > FLAGS_target_ttft` and the least-loaded Decode instance satisfies `min_estimated_tpot < FLAGS_target_tpot * ((N_decode - 1) / N_decode)`, route the new request's prefill to `min_decode_instance`.
     - **Prefill $\to$ Decode Flip (`flip_prefill_to_decode`)**: If no Decode instance meets `FLAGS_target_tpot` (`target_decode_instance.empty()`) and Prefill has headroom (`avg_prefill_time < FLAGS_target_ttft * ((N_prefill - 1) / N_prefill)` or `N_decode < N_prefill`), flip `current_type` to `DECODE` (preserving at least 1 Prefill instance).
     - **Decode $\to$ Prefill Flip (`flip_decode_to_prefill`)**: In `update_request_metrics()`, as soon as a `MIX` Decode instance drains to `decode_request_num == 0` (and `count_schedulable_instances(decode_index_) > 1`), flip it back to `PREFILL`.
