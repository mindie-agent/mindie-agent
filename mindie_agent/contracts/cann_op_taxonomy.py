# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical CANN operator families for modeled and captured kernels."""

from dataclasses import dataclass
from re import IGNORECASE, compile
from typing import Literal, get_args

__all__ = [
    "CANN_OP_FAMILIES",
    "CannOpClassification",
    "CannOpFamily",
    "classify_cann_broadcast",
    "classify_cann_op",
    "extract_cann_compound_api_stem",
    "is_cann_host_api_symbol",
    "strip_cann_host_api_prefix",
]

CannOpFamily = Literal[
    "GEMM_FFN",
    "Attention_MLA_LinearAttn",
    "MoE_GMM",
    "MoE_MC2",
    "MoE_Routing",
    "Norm_Quant",
    "HCCL_Comm",
    "HCCL_AICPU_Sched",
    "Copy_Layout",
    "SDMA",
    "Framework_Overhead",
]
CANN_OP_FAMILIES: tuple[CannOpFamily, ...] = get_args(CannOpFamily)


@dataclass(frozen=True, slots=True)
class CannOpClassification:
    family: CannOpFamily | None
    status: Literal["classified", "unknown_abi"]


_HOST_API_PREFIX = "aclnn"
_HOST_API_SUFFIX = compile(r"[a-zA-Z][a-zA-Z0-9_]*")
_SEPARATOR = compile(r"[^a-z0-9]+")
_DEEP_GEMM = compile(r"zn9deepgemm(?:14bf16|13fp8)gemmimpl.*gemmtypee([01])e")
_SUPER_KERNEL = compile(r"sk[0-9]+fullmodelstartstatickernel")
# cannbot-dsl/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py:3375-3398
_MQSMLA_LAUNCHER = compile(r"^(?:_Z\d+)?kernel_MqsmlaKernel(?:___call__\w*|$)")
_TENSOR_BROADCAST = compile(r"(?:^|[.:_/])(?:aclnn)?(?:npu_?)?broadcast_?to", IGNORECASE)
_COLLECTIVES = (
    "allreduce", "allgather", "reducescatter", "alltoall", "sendrecv",
    "ringsendrecv", "matmulallreduce", "matmulreducescatter", "allgathermatmul",
)
_MC2 = (
    "moedistributedispatch", "moedistributecombine", "dispatchffncombine", "mc2",
    "megamoe", "zn7deepep",
)
_PREFIXES: tuple[tuple[CannOpFamily, tuple[str, ...]], ...] = (
    ("MoE_GMM", (
        "groupedmatmul", "groupedgemm", "catlassgroupedgemm", "kgrouped", "mgrouped",
    )),
    ("MoE_Routing", (
        "moeinitrouting", "moegatingtopk", "moetokenpermute", "moetokenunpermute",
        "moefinalizerouting", "moetopksoftmax", "maptophysicalkernel", "recordexperttokenskernel",
        "moetopkdatagather", "moecombine",
    )),
    ("Attention_MLA_LinearAttn", (
        "fusedinferattentionscore", "flashattention", "promptflashattention", "increflashattention",
        "fusionattention", "sparseflashattention", "pagedattention", "blocksparseattention",
        "mlaprolog", "mlapreprocess", "flashmla", "pagedmla", "sparseflashmla", "mqsmla",
        "lightningindexer", "quantlightningindexer", "quantsparselightningindexer",
        "chunkkda", "recurrentkda", "fusedrecurrentkda", "gateddeltanet", "gateddeltarule",
        "chunkgateddeltarule", "recurrentgateddeltarule", "fusedrecurrentgateddeltarule",
        "gdn", "linearattention", "causalconv1d", "mamba",
        "preparegdnkernel", "fusedqkvzbasplitreshapecatkernel", "fusedmergekernel",
        "dcplocalseqlenskernel", "writeoutput",
        "fusedkdagating", "keypool", "poolkeyindexer", "indexerquantcache", "kvcompress",
        "scatterpakvcache", "compressor", "mixedquantsparseflashmla", "kvrmsnormropecache",
        "inplacepartialrotarymul", "partialrotarymul",
    )),
    ("GEMM_FFN", (
        "matmul", "batchmatmul", "gemm", "quantmatmul", "quantbatchmatmul", "weightquantmatmul",
        "weightquantbatchmatmul", "transposebatchmatmul", "transposequantbatchmatmul",
        "catlassgemm", "bf16gemm", "fp8fp4gemm", "addmm", "geglu", "gelu", "silu",
        "dequantmatmul", "dynamicquantmatmul", "quantdequantgemm",
    )),
    ("Norm_Quant", (
        "addrmsnorm", "rmsnorm", "layernorm", "addlayernorm", "l2norm", "normforwardkernel",
        "splitqkvrmsnorm", "splitqkvnormrope", "dynamicquant", "dynamicblockquant",
        "dynamicmxquant", "quantize", "dequantize", "ascendquant", "antiquant", "flatquant",
        "swigluquant", "dequantswigluquant", "hcpre", "hcpost", "hcgatemix", "hccombine",
        "mhcpre", "mhcpost", "hyperconnection", "streammix", "foreachadd", "foreachmul", "foreachsub",
    )),
    ("GEMM_FFN", ("swiglu",)),
    ("Copy_Layout", (
        "memcpy", "memset", "contiguous", "transpose", "viewcopy", "tensorcopy",
        "tensormove", "reshape", "scatterpacache", "scattercache", "swapblocks",
        "kvtransfer", "scatter", "nonzero", "searchsorted", "cast", "concat",
        "copy", "inplacecopy", "foreachcopy", "transdata", "slice", "gather", "pad", "permute", "split",
        "tritonrope", "rotarymul", "rotarypositionembedding", "ropewithsincoscache",
        "roepwithsincoscache",
    )),
    ("Framework_Overhead", (
        "eventwait", "notifywait", "notifyrecord", "aclgraphlaunch", "hostdispatch", "barrier",
        "postupdatenumcomputedtokenskernel", "ngramscankernel", "ngramfinalizekernel",
        "selectorwalkkernelascend",
    )),
)


def is_cann_host_api_symbol(symbol: str) -> bool:
    """Recognize a CANN host API or a compound profiler label with that prefix."""
    label = symbol.strip()
    return label.lower().startswith(_HOST_API_PREFIX) and (
        _HOST_API_SUFFIX.fullmatch(label, len(_HOST_API_PREFIX)) is not None
    )


def strip_cann_host_api_prefix(symbol: str) -> str:
    """Return the case-preserving operator spelling of a CANN host API."""
    return symbol.strip()[len(_HOST_API_PREFIX):] if is_cann_host_api_symbol(symbol) else symbol


def extract_cann_compound_api_stem(symbol: str) -> str | None:
    """Extract the leading host API from a compound profiler kernel name."""
    stem, _, suffix = symbol.strip().partition("_")
    return stem if suffix and is_cann_host_api_symbol(symbol) else None


def classify_cann_broadcast(
    name: str, kernel_type: str = "", *, core: str = "",
) -> Literal["Copy_Layout", "HCCL_Comm", "HCCL_AICPU_Sched"] | None:
    """Recognize local tensor broadcasts and explicit HCCL broadcasts."""
    labels = (kernel_type.strip(), name.strip())
    tokens = tuple(_SEPARATOR.sub("", label.casefold()).removeprefix("aclnn") for label in labels)
    if any(token.startswith(("hcclbroadcast", "hcombroadcast")) for token in tokens):
        if any("aicpukernel" in token for token in tokens):
            return "HCCL_AICPU_Sched"
        return "HCCL_Comm"
    if "broadcastaicpukernel" in tokens:
        return "HCCL_AICPU_Sched"
    if "broadcast" in tokens or any(_TENSOR_BROADCAST.search(label) for label in labels):
        if core.strip().casefold() in {"hccl", "communication"} or {"hccl", "communication"}.intersection(tokens):
            return "HCCL_Comm"
        return "Copy_Layout"
    return None


def classify_cann_op(name: str, kernel_type: str = "") -> CannOpClassification:
    """Classify both trace labels, retaining unrecognized signatures as unknown ABI."""
    tokens = tuple(_SEPARATOR.sub("", label.lower()) for label in (kernel_type, name))
    operators = tuple(t.removeprefix("aclnn").removeprefix("npu") for t in tokens)
    hccl = any(op.startswith(("hcom", "hccl", *_COLLECTIVES)) for op in operators)
    if hccl and any("aicpu" in op for op in operators):
        return CannOpClassification("HCCL_AICPU_Sched", "classified")
    if any(t.startswith("sdma") for t in tokens):
        return CannOpClassification("SDMA", "classified")
    names = tuple(op.removeprefix("hccl").removeprefix("hcom") for op in operators)
    if any(name.startswith(_MC2) for name in names):
        return CannOpClassification("MoE_MC2", "classified")
    if hccl:
        return CannOpClassification("HCCL_Comm", "classified")
    if broadcast := classify_cann_broadcast(name, kernel_type):
        return CannOpClassification(broadcast, "classified")

    for op in names:
        if gemm := _DEEP_GEMM.match(op):
            grouped: str = gemm[1]
            return CannOpClassification("MoE_GMM" if grouped == "1" else "GEMM_FFN", "classified")
        if op == "mm":
            return CannOpClassification("GEMM_FFN", "classified")
        if _SUPER_KERNEL.match(op) or op.startswith("superkernel"):
            return CannOpClassification("Framework_Overhead", "unknown_abi")
        for family, prefixes in _PREFIXES:
            if op.startswith(prefixes):
                return CannOpClassification(family, "classified")
    if any(_MQSMLA_LAUNCHER.match(label.strip()) for label in (kernel_type, name)):
        return CannOpClassification("Attention_MLA_LinearAttn", "classified")
    return CannOpClassification(None, "unknown_abi")
