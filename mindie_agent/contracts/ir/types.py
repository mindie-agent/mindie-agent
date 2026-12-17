# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Preserve the existing enum string representation.

from __future__ import annotations

from enum import Enum, StrEnum
from typing import Literal

from .spine import DType as DType
from .spine import PrecisionSpec as PrecisionSpec


class ExecBoundary(str, Enum):
    """Execution boundary strictly distinguishing bare kernels from wrappers/subgraphs (A8/A9/A15)."""

    DEVICE_KERNEL = "device_kernel"  # Single bare device kernel launch (expected_launch_count == 1)
    COMPOSITE = "composite"  # Explicit multi-kernel / framework wrapper (e.g. causal_conv1d_fn)
    SUBGRAPH = "subgraph"  # Multi-node stream-coupled DAG cut
    STEP = "step"  # Full model forward step


class RooflineVerdict(StrEnum):
    PASS = "pass"
    WARN_HEADROOM = "warn_headroom"
    FAIL_BELOW_BAR = "fail_below_bar"
    FAIL_PHYSICS_INVERSION = "fail_physics_inversion"
    UNMEASURED = "unmeasured"

    @property
    def failed(self) -> bool:
        return self in (self.FAIL_BELOW_BAR, self.FAIL_PHYSICS_INVERSION)


class BoundRegime(str, Enum):
    COMPUTE_CUBE = "compute_cube"
    COMPUTE_VECTOR = "compute_vector"
    MEMORY_HBM = "memory_hbm"
    MEMORY_UB = "memory_ub"
    COMM_LINK = "comm_link"
    LAUNCH_HOST = "launch_host"
    BALANCED = "balanced"


class StageKind(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"
    ENCODE = "encode"
    DRAFT = "draft"


class CollectiveKind(str, Enum):
    ALL_REDUCE = "all_reduce"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_TO_ALL = "all_to_all"
    ALL_TO_ALL_V = "all_to_all_v"
    BROADCAST = "broadcast"
    P2P_SEND_RECV = "p2p_send_recv"
    MC2_DISPATCH = "mc2_dispatch"
    MC2_COMBINE = "mc2_combine"
    MC2_FUSED_MATMUL_RS = "mc2_fused_matmul_rs"
    MC2_FUSED_AG_MATMUL = "mc2_fused_ag_matmul"


class TimingMode(str, Enum):
    EAGER = "eager"
    STREAM_SATURATED = "stream_saturated"
    ACLGRAPH_REPLAY = "aclgraph_replay"
    SUPERKERNEL = "superkernel"
    TRACE_MSPROF = "trace_msprof"


class QualificationStatus(str, Enum):
    QUALIFIED = "qualified"
    UNQUALIFIED_BINDING_MISMATCH = "unqualified_binding_mismatch"
    UNQUALIFIED_BLOCKER_EXPIRED = "unqualified_blocker_expired"
    UNQUALIFIED_CLOCK_DRIFT = "unqualified_clock_drift"
    UNQUALIFIED_INCOMPLETE_RANKS = "unqualified_incomplete_ranks"
    UNQUALIFIED_BIMODAL_OR_NOISY = "unqualified_bimodal_or_noisy"
    OVER_BUDGET = (
        "over_budget"  # Includes eager OOM, admission OOM, ACLGraph capture OOM (A17/A18/A19)
    )
    UNSUPPORTED_ABI = (
        "unsupported_abi"  # Unsupported dtype/width/symbol on target stack (A8/A9/A10/A11)
    )
    COLLECTIVE_FAILED = "collective_failed"  # Coordinated HCCL runtime/rendezvous error (A5)
    FAILED = "failed"
    SKIPPED_NON_PARTICIPANT = "skipped_non_participant"


class MeasurementOrigin(str, Enum):
    MICROBENCH_LIVE = "microbench_live"
    MICROBENCH_CACHED = "microbench_cached"
    MSPROF_TRACE = "msprof_trace"
    FABRIC_PROBE = "fabric_probe"
    SIM_ANALYTICAL = "sim_analytical"
    SIM_CALIBRATED = "sim_calibrated"


# --- Supporting Closed Enums ---


class CaptureMode(str, Enum):
    EAGER = "eager"
    ACLGRAPH = "aclgraph"
    ACLGRAPH_PIECEWISE = "aclgraph_piecewise"
    SUPERKERNEL = "superkernel"


class ResidencyMode(str, Enum):
    COLD_HBM = "cold_hbm"
    HOT_L2 = "hot_l2"
    FIXED_ADDRESS = "fixed_address"


class TensorLayout(str, Enum):
    ND = "nd"
    FRACTAL_NZ = "fractal_nz"
    FRACTAL_ZZ = "fractal_zz"
    BNSD = "bnsd"
    BSND = "bsnd"
    TND = "tnd"
    BSH = "bsh"
    NZ_PACKED = "nz_packed"


class TensorRole(str, Enum):
    INPUT = "input"
    WEIGHT = "weight"
    OUTPUT = "output"
    ACT_SCALE = "act_scale"
    WEIGHT_SCALE = "weight_scale"
    WEIGHT_OFFSET = "weight_offset"
    BIAS = "bias"
    KV_CACHE = "kv_cache"
    BLOCK_TABLE = "block_table"
    Q_LENS = "q_lens"
    KV_LENS = "kv_lens"
    START_POS = "start_pos"
    CU_SEQLENS = "cu_seqlens"
    ROUTING_INDICES = "routing_indices"
    ROUTING_WEIGHTS = "routing_weights"
    SCORES = "scores"
    INDICES = "indices"
    STATE_CACHE = "state_cache"
    COMM_SEND = "comm_send"
    COMM_RECV = "comm_recv"
    WORKSPACE = "workspace"


class QuantMode(str, Enum):
    NONE = "none"
    PERTENSOR = "pertensor"
    PERCHANNEL = "perchannel"
    PERTOKEN_PERCHANNEL = "pertoken_perchannel"
    PERGROUP = "pergroup"
    MX_MICROSCALE = "mx_microscale"
    DYNAMIC_INT8 = "dynamic_int8"
    KV_INT8 = "kv_int8"
    KV_FP8 = "kv_fp8"


class KernelBackend(str, Enum):
    CANN_ACLNN = "cann_aclnn"
    TORCH_NPU = "torch_npu"
    TRITON_ASCEND = "triton_ascend"
    VLLM_ASCEND = "vllm_ascend"
    FLA_NPU = "fla_npu"
    HCCL = "hccl"
    CUSTOM_ASCENDC = "custom_ascendc"
    COMPOSITE_PYTHON = "composite_python"


class HardwareLinkTier(str, Enum):
    HCCS_INTRA_PACKAGE = "hccs_intra_package"  # A3 dual-Die intra-package HCCS
    HCCS_INTRA_NODE = "hccs_intra_node"  # Intra-node HCCS full-mesh / ring
    UB_SUPERPOD = "ub_superpod"  # A3/A5 UnifiedBus superpod fabric
    ROCE_INTER_NODE = "roce_inter_node"  # Cross-node RoCE RDMA
    PCIE_HOST = "pcie_host"  # Host-device PCIe


class CollectiveRendezvousKind(str, Enum):
    NONE = "none"
    SAME_STREAM_ALL_REDUCE = "same_stream_all_reduce"
    TIMED_GROUP_BARRIER = "timed_group_barrier"


class ClockSourceKind(str, Enum):
    LIVE_TORCH_NPU = "live_torch_npu"
    LIVE_NPU_SMI = "live_npu_smi"
    TRACE_DEVICE_TICK = "trace_device_tick"
    NOMINAL_SPEC = "nominal_spec"


class AttentionKind(str, Enum):
    MHA = "mha"
    GQA = "gqa"
    MQA = "mqa"
    MLA = "mla"
    DSA_SPARSE_MLA = "dsa_sparse_mla"
    GDN_LINEAR = "gdn_linear"
    SLIDING_WINDOW = "sliding_window"


class FfnKind(str, Enum):
    DENSE_SWIGLU = "dense_swiglu"
    DENSE_GELU = "dense_gelu"
    MOE_SWIGLU = "moe_swiglu"
    SHARED_PLUS_ROUTED_MOE = "shared_plus_routed_moe"


class MeshAxis(str, Enum):
    WORLD = "world"
    EXTERNAL_DP = "external_dp"
    DP = "dp"
    PP = "pp"
    CP = "cp"
    PCP = "pcp"
    DCP = "dcp"
    TP = "tp"
    EP = "ep"
    LOCAL_TP = "local_tp"
    EXPERT_TP = "expert_tp"
    EXPERT_DP = "expert_dp"
    REPLICATED = "replicated"
    CUSTOM_SUBGROUP = "custom_subgroup"


MeshAxisName = Literal[
    "world",
    "external_dp",
    "dp",
    "pp",
    "cp",
    "pcp",
    "dcp",
    "tp",
    "ep",
    "local_tp",
    "expert_tp",
    "expert_dp",
    "replicated",
    "custom_subgroup",
]


class KvTransferProtocol(str, Enum):
    NONE = "none"
    HCCS_DIRECT = "hccs_direct"
    UB_DIRECT = "ub_direct"
    ROCE_RDMA = "roce_rdma"
    HOST_DRAM_STAGED = "host_dram_staged"
    SSD_OFFLOAD = "ssd_offload"


AccuracyTier = Literal[
    "tier1_single_op_2pct",
    "tier2_in_domain_step_6pct",
    "tier3_blind_ood_12pct",
]

ArtifactRetentionClass = Literal[
    "user_deliverable_immutable",
    "p8_ephemeral_spill",
]

# Widened Phase supports LLM + DiT (text_encode/denoise_step/vae_decode) + VLM (vision_encode)!
Phase = Literal[
    "prefill",
    "decode",
    "denoise_step",
    "text_encode",
    "vae_decode",
    "vision_encode",
]
DeploymentRole = Literal["colocated", "pd_disaggregated", "pd_prefill", "pd_decode", "diffusion"]
FeatureTrack = Literal["raw_eager", "shipping", "proposed", "target"]
LinkTier = Literal["sio", "hccs", "hccs_sw", "ub_direct", "ub_k8", "ub_superpod", "roce", "pcie"]
