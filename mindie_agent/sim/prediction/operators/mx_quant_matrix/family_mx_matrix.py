# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit prepared MX32 matrix representation and AIC output boundary.

[Role] Bind selected ordinary projections to prepared E8M0 scales and Fixpipe.
[Invariants] Checkpoint bytes remain separate from runtime residency. Input and
  output permutations are strides, never invented GM copies. One matrix keeps
  one invocation and the existing finite owner/K pipeline; no timing fitting.
[Timeouts & Locks] O(selected projections/layers), no I/O or locks.
[Side-Effect Policy] Creates immutable metadata, weight views and programs only.
"""
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.operators.matrix.matrix_mapping_owners import is_arch35_context
from mindie_agent.sim.prediction.operators.matrix.matrix_steady import SteadyMatmul
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.prediction.values.typed import rebind_op_precision
from .mxfp8_grouped import (
    BF16_ELEMENT_BYTES,
    MX_SCALE_GROUP,
    MX_SCALE_GROUP_PAIR,
    MX_SCALE_PAIR_BYTES,
    NZ_N_GRANULE,
)

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCE_REFS: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py",
        source_sha256="f9d03f16ae93fb678da5ff0135848226b585960dc1abe45252719ce7eb29e65a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/attention/dsa_v1.py",
        source_sha256="8683fcf83e4b38890035af373e185c001cc874eae055b11554c88e98148edc65",
    ),
    SourceRef(
        repository="cann/ops-nn",
        revision="238f76a06d0cfc5ee90071e2c08310e2b517c3a6",
        relative_path="matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_mx_tensor_api_blaze.h",
        source_sha256="310fff478163b1d24bf742de94ddaa56310dd8ad04670a2418ee3c1d07c233d5",
    ),
    SourceRef(
        repository="cann/ops-nn",
        revision="238f76a06d0cfc5ee90071e2c08310e2b517c3a6",
        relative_path="matmul/quant_batch_matmul_v3/op_host/mx_scale_nz_shape.h",
        source_sha256="5c76d054d77c49de33efb3a1dbe740f7ea01af4904e93388b963410f22c55f29",
    ),
)

IMPLEMENTATION = "ascend_prepared_mx32_matrix"
PROFILE = "prepared_mx32_aic_matrix"
ROLES = {"q_b": "q_b", "grouped_output_a": "wo_a", "grouped_output_b": "wo_b"}
# CANN 9.3.0 TransQuantParamV2 (trans_quant_param_v2.h:129-233):
# Single-AIV (GetBlockIdx() > 0 returns) scalar loop executing
# scaleGm_.GetValue(gmIdx) -> CalQuantPreScaleValue(FP32->FP19 uint64) ->
# resTensor.SetValue(idx, quantPre) -> DataCopyPad UB->GM when QuantMatmulV5 /
# QuantBatchMatmulV3 receives un-packed FP32 per-channel weight_scale.
# Native fp8_e8m0 MXFP8/MXFP4 and pre-packed int64/uint64 scales bypass it.
TRANS_QUANT_PARAM_V2_FP32_SCALE_DTYPES = frozenset({"fp32", "float32", "float"})
TRANS_QUANT_PARAM_V2_LOWBIT_DTYPES = frozenset({"mxfp4", "fp4", "fp4_e2m1", "int4", "w4a8"})
TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES = frozenset({
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "int8",
})
TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM = 38
TRANS_QUANT_PARAM_V2_INPUT_BYTES = 4
TRANS_QUANT_PARAM_V2_OUTPUT_BYTES = 8
_P15_PRIMITIVE_ID = "P15_rts_stars"
_P15_AIV_FIRST_ISSUE_METRIC = "aiv_first_issue_ns"
_P11_PRIMITIVE_ID = "P11_simt"
_P11_SIMT_OPS_METRIC = "simt_ops_per_s_per_aiv"
_P04_PRIMITIVE_ID = "P04_mte3_store"
_P04_MTE3_STORE_METRIC = "mte3_store_bytes_per_s_per_aiv"
_P01_PRIMITIVE_ID = "P01_datacopy"
_P01_HBM_WRITE_METRIC = "hbm_write_bytes_per_s"
_NS_PER_MS = 1e6
_MS_PER_SECOND = 1e3
_HZ_PER_GHZ = 1e9


def _primitive_p50(context, primitive_id: str, metric: str) -> float | None:
    """Return positive calibrated p50 value from context PrimitiveTable, or None."""
    table = getattr(context, "primitive_table", None)
    if table is None or not hasattr(table, "cell"):
        return None
    try:
        cell = table.cell(primitive_id)
        band = cell.band(metric)
    except ModelingError:
        return None
    if not cell.supported or band.p50 is None or float(band.p50) <= 0.0:
        return None
    return float(band.p50)


def needs_trans_quant_param_v2(op, context=None) -> bool:
    """Return True iff CANN 9.3 Arch35 dispatches TransQuantParamV2 for ``op``."""
    md = dict(getattr(op, "metadata", ()) or ())
    if md.get("weight_scale_prepacked"):
        return False
    pabi = getattr(op, "precision_abi", None)
    wt_dtype = str(
        md.get("weight_dtype")
        or md.get("weight_format")
        or (getattr(pabi, "weight_dtype", "") if pabi is not None else "")
        or getattr(op, "dtype", "")
        or ""
    ).strip().lower()
    in_dtype = str(
        md.get("input_format")
        or md.get("activation_format")
        or (getattr(pabi, "input_dtype", "") if pabi is not None else "")
        or getattr(op, "dtype", "")
        or ""
    ).strip().lower()
    if wt_dtype in TRANS_QUANT_PARAM_V2_LOWBIT_DTYPES or in_dtype in TRANS_QUANT_PARAM_V2_LOWBIT_DTYPES:
        return False
    if wt_dtype not in TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES:
        return False
    scale_fmt = str(
        md.get("weight_scale_format")
        or md.get("weight_scale_dtype")
        or (getattr(pabi, "weight_scale_dtype", "") if pabi is not None else "")
        or ""
    ).strip().lower()
    if scale_fmt not in TRANS_QUANT_PARAM_V2_FP32_SCALE_DTYPES:
        return False
    if context is not None and not is_arch35_context(context):
        return False
    return True


def trans_quant_param_v2_prologue_ms(scale_elements: int, context) -> float:
    """1-AIV CANN 9.3 TransQuantParamV2 latency (ms) from calibrated primitives."""
    count = int(scale_elements)
    if count <= 0:
        return 0.0
    aiv_issue_ns = _primitive_p50(context, _P15_PRIMITIVE_ID, _P15_AIV_FIRST_ISSUE_METRIC) or 0.0
    simt_hz = _primitive_p50(context, _P11_PRIMITIVE_ID, _P11_SIMT_OPS_METRIC)
    if simt_hz is None:
        datapath = getattr(context, "datapath", None)
        clk_ghz = float(getattr(datapath, "clock_ghz", 0.0) or 0.0)
        simt_hz = clk_ghz * _HZ_PER_GHZ if clk_ghz > 0.0 else None
    if simt_hz is None or simt_hz <= 0.0:
        return 0.0
    scalar_loop_ms = (float(count * TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM) / simt_hz) * _MS_PER_SECOND
    out_bytes = float(count * TRANS_QUANT_PARAM_V2_OUTPUT_BYTES)
    store_bps = (
        _primitive_p50(context, _P04_PRIMITIVE_ID, _P04_MTE3_STORE_METRIC)
        or _primitive_p50(context, _P01_PRIMITIVE_ID, _P01_HBM_WRITE_METRIC)
    )
    store_ms = (out_bytes / store_bps) * _MS_PER_SECOND if store_bps and store_bps > 0.0 else 0.0
    return (aiv_issue_ns / _NS_PER_MS) + scalar_loop_ms + store_ms


def trans_quant_param_v2_prologue_stage(
    scale_elements: int, context, *, name: str = "trans_quant_param_v2",
) -> Stage | None:
    """Build single-AIV TransQuantParamV2 Stage conserving GM scale traffic and serial latency."""
    latency_ms = trans_quant_param_v2_prologue_ms(scale_elements, context)
    if latency_ms <= 0.0:
        return None
    count = int(scale_elements)
    hbm_bytes = float(count * (TRANS_QUANT_PARAM_V2_INPUT_BYTES + TRANS_QUANT_PARAM_V2_OUTPUT_BYTES))
    out_bytes = float(count * TRANS_QUANT_PARAM_V2_OUTPUT_BYTES)
    names = getattr(context, "resource_names", {}) or {}
    work: dict[str, float] = {}
    if "hbm" in names:
        work[names["hbm"]] = hbm_bytes
    if "mte3" in names:
        work[names["mte3"]] = out_bytes
    aiv_units = max(1, int(getattr(context, "effective_aiv_cores", 1) or 1))
    placement = (
        {k: v for k, v in context.owned(0, aiv_units, ("mte3",)).items() if k in work}
        if hasattr(context, "owned") and "mte3" in names
        else {}
    )
    return Stage(name, work, placement=placement, latency=latency_ms)
SOURCE = {
    "preparation": {
        "path": "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py",
        "lines": "493-555",
        "sha256": "9f01afd72f299e3617d4e89059840102fd7df93358f82f372daede7a723aaa16",
        "scope": "retained ds_linear expands checkpoint scales and replaces .data; "
                 "the retained hardcoded128 path does not establish captured32 preparation",
    },
    "caller": {"path": "vllm_ascend/attention/dsa_v1.py", "lines": "1464-1487",
               "sha256": "3fb4e94672e6adb931cb2e2a164201000822fe89250fd3bfd3585ba397acf52e",
               "scope": "dynamic MX quant, strided grouped matmul, BF16 output"},
    "matrix": {"path": "samples/matmul/quant_matmul/quant_batch_matmul_mx.py",
               "sha256": "37c9d7f034ae249d2d8fcfe5b310ec6197a6df711736e2ab04ae7e2cdb3ed74e",
               "lines": "1560-1627", "scope": "independent MX scale consumption and Fixpipe GM publication"},
    "identity": "source_semantics_and_explicit_runtime_representation; not_capture_binary_dispatch",
}


def _roles(selection):
    roles = tuple(selection.options.get("projection_recipes", ()))
    if not roles or len(set(roles)) != len(roles) or set(roles) - ROLES.keys():
        raise ModelingError("prepared_mx32_requires_unique_supported_projection_recipes")
    if selection.options.get("scale_storage") != "replace_checkpoint_scales":
        raise ModelingError("prepared_mx32_requires_explicit_scale_storage_replacement")
    return roles


def runtime_quant(quant, category):
    resolved = quant.for_category(category)
    if (resolved.format_for(category) != "fp8_e4m3"
            or resolved.activation_format != "fp8_e4m3"
            or resolved.activation_group_size != MX_SCALE_GROUP
            or resolved.activation_scale_format != "fp8_e8m0"):
        raise ModelingError("prepared_mx32_requires_e4m3_operands_e8m0_activation_scales")
    return replace(resolved, weight_block=(1, MX_SCALE_GROUP), scale_format="fp8_e8m0", scale_bytes=1)


def prepare_model(model, runtime, selection):
    roles = _roles(selection)
    from mindie_agent.sim.catalog.quant import projection_quant
    layers = {}
    for plan in model.layer_plans:
        if plan.attention != "mla":
            continue
        supported = [r for r in roles if (r == "q_b" and plan.q_lora_rank)
                     or (r != "q_b" and plan.o_groups > 0)]
        for role in supported:
            category = {"q_b": "mla.q_b", "grouped_output_a": "mla.o_a",
                        "grouped_output_b": "mla.o_b"}[role]
            runtime_quant(projection_quant(model.quant, plan), category)
        layers[str(plan.index)] = tuple(ROLES[r] for r in supported)
    metadata = {**dict(model.metadata), "prepared_mx32_matrix": {
        "layers": layers, "projection_recipes": roles,
        "scale_storage": "replace_checkpoint_scales", "source": SOURCE,
        "preparation_boundary": "declared_post_load_residency; preparation_latency_outside_body",
    }}
    return replace(model, metadata=tuple(sorted(metadata.items())))


def apply(ops, selection, *, local_tokens=None):
    roles = set(_roles(selection))
    result, seen = [], set()
    for op in ops:
        if op.recipe not in roles:
            result.append(op)
            continue
        seen.add(op.recipe)
        md = dict(op.metadata)
        if (len(op.local_shape) != 3 or md.get("program_kind") != "matmul"
                or op.plan_required or md.get("implementation_binding")
                or md.get("matrix_epilogue") or md.get("bias")):
            raise ModelingError("prepared_mx32_requires_unbound_bias_free_matrix:" + op.op_id)
        m, n, k = op.local_shape
        groups = int(md.get("matrix_groups", 1))
        if k % MX_SCALE_GROUP_PAIR or n % NZ_N_GRANULE or m % groups:
            raise ModelingError("prepared_mx32_requires_K64_N32_integer_groups:" + op.op_id)
        if ((md.get("activation_format"), md.get("weight_format")) != ("fp8_e4m3", "fp8_e4m3")
                or md.get("activation_group_size") != MX_SCALE_GROUP
                or md.get("activation_scale_format") != "fp8_e8m0"
                or md.get("output_format") != "bf16"):
            raise ModelingError("prepared_mx32_requires_e4m3_mx32_bf16_output:" + op.op_id)
        original = md["packed_weight_bytes"]
        payload = groups * n * k if m else 0
        scales = groups * n * (k // MX_SCALE_GROUP_PAIR) * MX_SCALE_PAIR_BYTES if m else 0
        delta = payload + scales - original
        md.update(semantic_recipe=op.recipe, prepared_weight_original_bytes=original,
                  packed_weight_bytes=payload + scales, weight_bytes=payload + scales,
                  weight_representation="fp8_block1x32_fp8_e8m0",
                  prepared_weight_scale_bytes=scales,
                  prepared_scale_storage="replace_checkpoint_scales",
                  matrix_output_contract="aic_fixpipe_bf16_to_gm",
                  fixpipe_bytes=op.mte3_bytes,
                  implementation_binding={"selector": "mx_matrix", "implementation": IMPLEMENTATION},
                  source=SOURCE,
                  limitations=("generic_finite_mapping_not_captured_host_dispatch",
                               "MX_scale_load_pooled_with_operands_no_instruction_issue_model",
                               "transposed_ND_stride_declared_no_transaction_granule_model"))
        if "native_tensor_view" in md:
            view = dict(md["native_tensor_view"])
            view.update(input_stride=(groups*k, k, 1), output_stride=(groups*n, n, 1),
                        weight_stride=(k*n, n, 1),
                        permutation_scope="native_strided_addressing; no_GM_transpose_copy")
            md["native_tensor_view"] = view
        if "weight_block" in md:
            md["prepared_checkpoint_weight_block"] = md["weight_block"]
        if "weight_scale_format" in md:
            md["prepared_checkpoint_weight_scale_format"] = md["weight_scale_format"]
        if "weight_scale_bytes" in md:
            md["prepared_checkpoint_weight_scale_bytes"] = md["weight_scale_bytes"]
        md["weight_block"] = (1, MX_SCALE_GROUP)
        md["weight_scale_format"] = "fp8_e8m0"
        md["weight_scale_bytes"] = 1
        updated = replace(op, recipe=PROFILE, layout=md["weight_representation"], mte3_bytes=0,
                          hbm_bytes=op.hbm_bytes + delta, mte2_bytes=op.mte2_bytes + delta,
                          metadata=tuple(md.items()))
        if op.precision_abi is not None:
            md.setdefault("prepared_checkpoint_weight_block", op.precision_abi.weight_block)
            md.setdefault("prepared_checkpoint_weight_scale_format", op.precision_abi.weight_scale_dtype)
            md.setdefault("prepared_checkpoint_weight_scale_bytes", op.precision_abi.weight_scale_bytes)
            md["prepared_checkpoint_weight_layout"] = op.precision_abi.weight_layout
            new_abi = replace(
                op.precision_abi,
                weight_layout=md["weight_representation"],
                weight_block=(1, MX_SCALE_GROUP),
                weight_scale_dtype="fp8_e8m0",
                weight_scale_bytes=1,
            )
            updated = rebind_op_precision(updated, new_abi, metadata=md)
        result.append(updated)
    if roles - seen and local_tokens != 0:
        raise ModelingError("prepared_mx32_projection_unmatched:" + ",".join(sorted(roles-seen)))
    return tuple(result)


class FixpipeOutput:
    def lower(self, context, *, core, rows, columns, **kwargs):
        if "fixpipe" not in context.resource_names:
            raise ModelingError("prepared_mx32_fixpipe_rate_required")
        names = context.resource_names
        volume = BF16_ELEMENT_BYTES * rows * columns
        work = {names["fixpipe"]: volume}
        work[names["hbm"]] = work.get(names["hbm"], 0) + volume
        return KernelProgram((Stage("fixpipe_output", work,
            placement=context.owned(core, context.core_count, ("fixpipe",))),))


class MXMatrix:
    def lower(self, context):
        # SteadyMatmul natively routes epilogue-free Cube stores through
        # ``plain_store_role`` -> ``fixpipe`` without submitting AIV MTE3 on
        # non-Split-K paths, while keeping ``output=None`` so DAV_3510 MXFP8
        # Stream-K and L0C double-buffered continuous tiles remain active.
        meta = dict(context.op.metadata)
        fixpipe = context.resource_names.get("fixpipe")
        if fixpipe is None:
            raise ModelingError("prepared_mx32_fixpipe_rate_required")
        raw_fixpipe = meta.get("fixpipe_bytes", context.op.mte3_bytes)
        fixpipe_bytes = float(raw_fixpipe or 0.0)
        inner_work = {k: v for k, v in context.work.items() if k != fixpipe}
        if fixpipe_bytes > 0:
            inner_work[fixpipe] = fixpipe_bytes
        inner = replace(
            context,
            op=replace(context.op, mte3_bytes=fixpipe_bytes),
            work=inner_work,
        )
        body = SteadyMatmul().lower(inner)
        if (
            not any(stage.name == "trans_quant_param_v2" for stage in body.stages)
            and needs_trans_quant_param_v2(context.op, context)
        ):
            shape = getattr(context.op, "local_shape", ()) or ()
            n_cols = int(shape[-2]) if len(shape) >= 2 else 0
            prologue = trans_quant_param_v2_prologue_stage(n_cols, context)
            if prologue is not None:
                return KernelProgram((
                    prologue,
                    Stage("quant_matmul_body", after=(prologue.name,), program=body),
                ))
        return body


def recipes():
    return {PROFILE: MXMatrix()}
