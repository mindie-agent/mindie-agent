---
category: sop
conditions:
  accelerator: ascend
  communication_stack: hccl
  runtime:
  - torch_npu
  - mindie
domain_path: hccl/topology-and-network/roce-hccs-diagnostics
evidence_strength: reproduced_empirical
id: unit-ascend-hccl-comm-group-construction-and-buffsize-rdma-sop
inherits_from:
- unit-ascend-hccl-roce-hccs-topology-and-ranktable-axioms
- unit-ascend-hccl-notify-wait-timeout-and-hccn-link-triage-sop
provenance:
  evidence_refs:
  - https://www.hiascend.com/doc_center/source/zh/canncommercial/850/commlib/hixlug/llmcdv2_42_23.html
  - https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/apiref/envvar/envref_07_0083.html
  - https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/hccl_comm_group_construction_pitfalls.md
  - https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/hccl_buffsize_too_small.md
  - https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/moe_dispatch_combine_hccl_buffsize.md
  - https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/pd_kv_transfer_timeout_from_hccl_rdma_budget.md
  - https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/tensor_prep_before_hccl_collective.md
  - https://gitcode.com/cann/cannbot-skills/blob/f305e200aa4b1e1fed73cd21ff1f083b8df25a1e/communication/hccl-env-config/SKILL.md
  - https://gitcode.com/cann/cannbot-skills/blob/f305e200aa4b1e1fed73cd21ff1f083b8df25a1e/communication/hccl-env-debug/SKILL.md
  source_digest: d6c40aa1ba022f59bcc69f94a43215e9f01f4bdb22fe4627a493db48c4376def
  source_locator: https://gitcode.com/cann/cannbot-knowledge/blob/be5882ef29fa9943305085652d2025a038ba491c/knowledge/model/inference/runbooks/compilation/hccl_comm_group_construction_pitfalls.md
  source_type: curated_repo
revision: 5
schema: mindie-graded-unit/1
status: active
supersedes: []
tier: L2
title: Ascend HCCL Communicator Group Construction, HCCL_BUFFSIZE Sizing, and PD KV-Transfer
  RDMA Budget SOP
triggers:
  error_signatures:
  - 'HCCL_BUFFSIZE is too SMALL or operator tiling/buffer-size error'
  - 'EI0006: socket acquisition timeout during HCCL setup'
  - Notify wait timeout during first collective on sub-group
  - PD disaggregated KV transfer RDMA timeout under burst load
  - hcclCommInitRootInfo rank order mismatch across sub-groups
  keywords:
  - HCCL_BUFFSIZE
  - hccl_buffsize_too_small
  - new_group global creation order
  - tensor_prep_before_hccl_collective
  - pd_kv_transfer_timeout_from_hccl_rdma_budget
  - HCCL_RDMA_TIMEOUT
  - HCCL_RDMA_RETRY_CNT
---
## HCCL Communicator Group Construction, Buffer Sizing, and RDMA Budget SOP

### Step 1: Enforce Deterministic Communicator Group Construction (`torch.distributed.new_group`)

1. **Identical Global Call Order for `new_group`**:
   - Every rank in `WORLD` must invoke `torch.distributed.new_group(ranks=...)` in the **exact same global sequence**, even for sub-groups to which the calling rank does not belong.
   - **Forbidden Anti-Pattern**: Calling `new_group` conditionally inside `if my_rank in tp_group:` causes rank-to-communicator root handshakes to cross-wire or deadlock at the first collective launch.
2. **Monotonically Sorted Rank Lists & Explicit Warmup**:
   - Always sort `ranks` in ascending global rank order (`sorted(sub_ranks)`) so Rank 0 of the sub-group is deterministic across all nodes.
   - Because `torch_npu` lazily initializes the underlying `HcclComm` handle on the **first collective call** on that group, run an explicit 1-element `dist.all_reduce(dummy_tensor, group=g)` followed by `torch.npu.synchronize()` during model startup to separate communicator creation errors from inference execution.
3. **Contiguous Device Tensor Preparation Before Any HCCL Collective**:
   - Ensure every tensor passed to `dist.all_reduce`, `dist.all_gather_into_tensor`, `dist.reduce_scatter_tensor`, or `dist.all_to_all_single` is on the bound NPU device (`tensor.is_npu`), non-empty (`tensor.numel() > 0`), and memory-contiguous (`tensor = tensor.contiguous()`). Non-contiguous views (e.g., transposed attention heads before projection) trigger hidden host-dispatched copies or misaligned DMA reads.

### Step 2: Size `HCCL_BUFFSIZE` for MoE AllToAll & Multi-Communicator Workloads

1. **Prevent Undersized HCCL Buffers and Silent Multi-Chunk Serialization**:
   - Each active `HcclComm` allocates $2 \times \text{HCCL\_BUFFSIZE}$ of NPU HBM (`HCCL_BUFFSIZE` defaults to `200 MB` per send/receive buffer, i.e., `~400 MB` total per communicator for the pair). Note that `EI0006` is a socket acquisition timeout in HCOMM; diagnose undersized buffers from operator buffer-size or tiling errors (such as `HCCL_BUFFSIZE is too SMALL`).
   - For MoE models using `npu_moe_distribute_dispatch_v2` / `npu_moe_distribute_combine_v2` or large-batch `AlltoAllV`, compute the required buffer from the specific product, operator, and communication branch (for example, the `aclnnMoeDistributeDispatchV2` formula for worst-case token routing imbalance) rather than copying a fixed number across models.
   - Audit total HBM footprint across TP + DP + EP + PP communicators before raising `HCCL_BUFFSIZE` (e.g., `512`–`768 MB` for wide EP):
     $$\text{Total HCCL HBM} \approx N_{\text{active\_comms}} \times 2 \times \text{HCCL\_BUFFSIZE}$$

### Step 3. Check the RoCE retry budget for PD KV transfer

1. Confirm which transport handles the KV payload. Apply these settings only to a path that uses the HCCL RDMA controls. Check the supported ranges in the installed CANN release for the device.
2. Let `t = HCCL_RDMA_TIMEOUT` and `r = HCCL_RDMA_RETRY_CNT`. The configured minimum interval is `4.096e-6 × 2^t` seconds. The nominal budget for the initial attempt and all retries is `(r + 1) × 4.096e-6 × 2^t` seconds. Actual timing depends on network conditions.
3. For CANN 8.5 LLM-DataDist, derive `t = ceil(log2(T × 1e6 / ((r + 1) × 4.096)))` for a positive KV pull timeout `T` in seconds. With `T = 1` and `r = 7`, `t = 15` gives about 1.074 s across eight attempts. With `t = 20`, one interval alone is about 4.295 s.
4. Compare the effective P and D settings, queue delays and link counters with the observed failure time. Match `HCCL_RDMA_TC` and `HCCL_RDMA_SL` to the fabric QoS policy. Test fault detection as well as transient congestion because larger retry budgets delay detection of persistent faults.
