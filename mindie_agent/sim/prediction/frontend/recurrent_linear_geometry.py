# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical GDN and KDA operator declarations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from mindie_agent.sim.catalog.attention_common import AttentionResult
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, PortName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_LOWERING_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.recurrent_builders import (
    gdn_record_head_bytes,
    record_head_bytes,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import GDN_CHUNK32_TOKENS
from mindie_agent.sim.prediction.operators.recurrent.leaf import (
    COMMIT_INTENT_STAGE,
    is_recover_ssm_verify_view,
)
from mindie_agent.sim.prediction.program.implementation_audit import add_input_ports
from mindie_agent.sim.prediction.structure_groups import declare_group, source_reference
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from collections.abc import Callable, MutableSequence

    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackValue

    class _RecurrentBuilder(Protocol):
        @property
        def prefix(self) -> str: ...
        @property
        def plan(self) -> LayerPlan: ...
        @property
        def model(self) -> ModelSpec: ...
        @property
        def ops(self) -> list[OpSpec]: ...

        def work(
            self, name: str, deps: Sequence[str], shape: tuple[int, ...], /, *,
            flops: float = ..., vector: float = ..., read: float = ..., write: float = ...,
            family: str = ..., dtype: str = ..., recipe: str = ..., ports: OpPortContract = ...,
            execution: OpExecutionContract = ...,
        ) -> str: ...

        def vector(
            self, name: str, deps: Sequence[str], elements: int, operations: float, /, *,
            shape: Slot[tuple[int, ...]], family: str = ..., dtype: str = ...,
            read_bytes_override: Slot[float] = ..., write_bytes_override: Slot[float] = ...,
            ports: OpPortContract = ..., execution: OpExecutionContract = ...,
        ) -> str: ...

        def matrix(
            self, name: str, deps: Sequence[str], m: int, n: int, k: int, /, *, category: str,
        ) -> str: ...

        def communicate(
            self, name: str, deps: Sequence[str], volume: float, family: str, /, *, dtype: str,
        ) -> str: ...

    class _DeclareRecurrentGroup(Protocol):
        def __call__(
            self, ops: MutableSequence[OpSpec], /, *, key: str, role: str, family: str,
            members: Sequence[str], entries: Sequence[str], anchor: str,
            view: StackValue | None, implementation: StackValue,
            source: StackValue | None = ..., block: str | None = ...,
            scope_role: str | None = ..., coverage: StackValue | None = ...,
            fusion_status: str | None = ..., fusion_reason: str | None = ...,
            native_fusion_eligible: bool = ...,
        ) -> None: ...


_declare_group: _DeclareRecurrentGroup = declare_group
_source_reference: Callable[[str, str], dict[str, str]] = source_reference


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


SOURCES = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/ops/gdn.py",
        source_sha256="b170b30626cf46bc4ec1e47080f9487c1e5443e51add42bb8c67bfd20a79fac4",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/ops/triton/kda/kda.py",
        source_sha256="1e45592a0675af7dfcc879368f3d1f4ec0065455b2f49109c27a11a586516d5e",
    ),
)


CONV = "ascend_causal_conv1d_update"


GATING = "ascend_gdn_decode_gating"


GDN_RECURRENT_RECIPE = "ascend_recurrent_gdn_fp32_state"
GDN_RECOVER_SSM_RECIPE = "recurrent_gated_delta_rule_arch35_fp32_recover_ssm"


KDA_RECURRENT_ARCH35 = "ascend_recurrent_kda_arch35"


KDA_RECURRENT_ARCH22 = "ascend_recurrent_kda_arch22"


KDA_PREFILL_STATE = "ascend_kda_fwd_h"


QK_INPUTS = 2


DEFAULT_CHUNK_TOKENS = 64


GDN_GATING_OPS_PER_HEAD = 12


CONV_OPS_PER_TAP = 2


SILU_OPS_PER_ELEMENT = 5


DECODE_OPS_PER_STATE_ELEMENT = 7


PREFILL_OPS_PER_STATE_ELEMENT = 4


KDA_BETA_OPS = 5


KDA_DECAY_OPS = 5


KDA_PRODUCT_COUNT = 2


KDA_SOLVE_COST_EXPONENT: Final = 3


FLOPS_PER_MAC = 2


OUTPUT_NORM_GATE_OPS_PER_ELEMENT = 9


GDN_STATE_BLOCK_ELEMENTS = 1024


SWAP_SEQUENCE_AND_HEAD_AXES = (0, 2, 1, 3)


GDN_L2_NORM_OPS = 5


GDN_PREPARE_SCALE_OPS = 6


GDN_GATE_CUMSUM_OPS = 4


GDN_CAUSAL_DECAY_OPS = 7


GDN_CHUNK32_INVERSE_OPS = 66464


GDN_MAX_TASK_GROUP_HEADS = 4


GDN_CHUNK32_AIC_CORES = 32


GDN_STATE_GEMMS_PER_CHUNK = 2


GDN_OUTPUT_FUSE_OPS = 5


GDN_GATE_TILE_ROWS = 64


GDN_GATE_TILE_HEADS = 8


GDN_GATE_ELEMENT_OPS = 16


GDN_GATING_SOURCE = MappingProxyType({
    "path": "data/observations/sources/gdn-image-c3d00a196905/fused_gdn_gating.py.txt",
    "sha256": "5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
    "kernel_lines": (14, 56), "wrapper_lines": (59, 101),
})


GDN_CONV_UPDATE_TAP_OPS = 3


BF16_BYTES = dtype_bytes("bf16")


KDA_SCORE_GATE_OPS_PER_LANE = 3


GDN_SCORE_EPILOGUE_OPS = 4


KDA_SCORE_INPUT_TENSORS = 3


TRIANGULAR_FLOP_COEFFICIENT = 2.0 / KDA_SOLVE_COST_EXPONENT


KDA_SOLVE_OPS_PER_PAIR = 256


KDA_SOLVE_BYTES_PER_PAIR = 32


KDA_WY_KEY_TENSORS = 3


KDA_WY_OPS_PER_ELEMENT = 4


KDA_CHUNK_OPS_PER_STATE_ELEMENT = 6


KDA_OUTPUT_OPS_PER_PAIR = 6


KDA_OUTPUT_OPS_PER_VALUE_ELEMENT = 4


KDA_MAX_QUERY_ROWS = 8


KDA_HEAD_TILE_ALIGNMENT = 16


KDA_VALUE_TILE_ALIGNMENT = 8


KDA_BETA_ALIGN = 8


KDA_SYNC_BUFFER_BYTES = 64


KDA_HOST_UB_GUARD_BYTES = 2048


KDA_DECLARED_UB_BYTES = 253_952


KDA_HOST_KEY_WORKSPACE_ROWS = 3


KDA_GATE_QUEUE_OPS = 3


KDA_SAFE_GATE_OPS = 7


KDA_GATE_OPS = 4


KDA_A_LOG_OPS = 3


KDA_QK_PREP_OPS = 3


KDA_QK_NORM_EXTRA_OPS = 6


def emit_commit_op(
    b: _RecurrentBuilder, scan: str, views: Sequence[RequestView], keys: int, heads: int, dk: int, dv: int,
) -> None:
    """Declare state ownership and leave accepted-token work to service binding."""
    verify = tuple(view for view in views if is_recover_ssm_verify_view(view))
    if not verify:
        return
    owner = f"layer{b.plan.index}"
    versions = tuple((view.request_id, view.state_version) for view in verify)
    base_version = max(version for _, version in versions)
    input_version = f"{owner}:v{base_version}"
    if any(version != base_version for _, version in versions):
        input_version = f"{owner}:per_request[" + ",".join(f"{req}:v{ver}" for req, ver in versions) + "]"
    publications = tuple((view.request_id, view.previous_state_publication)
                         for view in verify if view.previous_state_publication)
    dependencies = tuple(dict.fromkeys((f"state_input.{pub}" for _, pub in publications), False))
    scan_op = b.ops[-1]
    if scan_op.op_id != scan:
        raise ModelingError(f"recover_ssm_scan_must_precede_intent:{scan}")
    state_dtype = b.plan.recurrent_state_dtype
    state = TensorGeometry(PortName("state"), dtype=Slot.of(DTypeCode(state_dtype)),
                           data_version=Slot.of(input_version))
    ports = replace(scan_op.ports, tensor_inputs=(*scan_op.ports.tensor_inputs, state))
    rewrite = scan_op.execution.rewrite.value_or(RewriteExecutionDeclaration())
    b.ops[-1] = replace(
        scan_op, deps=tuple(dict.fromkeys((*scan_op.deps, *dependencies), False)), ports=ports,
        execution=replace(scan_op.execution, rewrite=Slot.of(replace(rewrite, owner_id=Slot.of(NodeId(owner))))),
    )
    kind = b.plan.attention
    dtype = b.model.activation_dtype
    record = gdn_record_head_bytes(dk, dv) if kind == "gdn" else record_head_bytes(dk, dv, dtype)
    requests = tuple(view.request_id for view in verify)
    width = b.plan.conv_kernel
    kernel = RecurrentKernelSpec(
        variant="recover_ssm_commit", dtype=dtype, state_dtype=state_dtype,
        gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv)) if kind == "gdn" else EMPTY_SLOT,
        kda=Slot.of(KdaParams(heads, keys, dk, dv)) if kind == "kda" else EMPTY_SLOT,
        causal_conv=Slot.of(CausalConvParams(
            QK_INPUTS * keys * dk + heads * dv, width, state_history_slots=max(0, width - 1),
        )),
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=len(verify), record_bytes_per_token=heads * record,
            kg_dtype="fp32" if kind == "gdn" else dtype,
        )),
        cache_indices=tuple(view.state_slot for view in verify),
    )
    b.work(
        "recover_ssm_commit", (scan, *dependencies), (len(verify), heads, dk, dv), family="elementwise",
        ports=OpPortContract(tensor_inputs=(state,)),
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                dk=Slot.of(dk), dv=Slot.of(dv), recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)),
                state_contract=Slot.of(op_enums.parse_recurrent_state_contract(COMMIT_INTENT_STAGE)), recover_ssm=Slot.of(True),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
            rewrite=Slot.of(RewriteExecutionDeclaration(owner_id=Slot.of(NodeId(owner)), state_effect=Slot.of(True))),
        ),
    )
    b.ops[-1] = replace(b.ops[-1], requests=requests)


def _analytical_prefill_views(
    b: _RecurrentBuilder, views: Sequence[RequestView], normalized: str, gated: str,
    chunk: int, keys: int, heads: int, dk: int, dv: int,
    *, gdn_initial_state: str = "",
) -> tuple[str, ...]:
    """Declare request-local score products, WY transform, state scan, and output."""
    kda = b.plan.attention == "kda"
    item = dtype_bytes(b.model.activation_dtype)
    fp32 = dtype_bytes("fp32")
    state_elements = heads * dk * dv
    state_bytes = state_elements * dtype_bytes(b.plan.recurrent_state_dtype)
    first = len(b.ops)
    outputs: list[str] = []
    for index, view in enumerate(views):
        q = view.q_len
        if q == 0:
            continue
        full, tail = divmod(q, chunk)
        chunks = full + bool(tail)
        execution = OpExecutionContract(
            attention=OpAttentionContract(heads=Slot.of(heads), sequence_tokens=(q,)),
            recurrent=OpRecurrentContract(
                chunk=Slot.of(chunk), chunks=Slot.of(chunks), dk=Slot.of(dk), dv=Slot.of(dv),
                recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(b.plan.attention)),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                key_heads=Slot.of(keys), lengths=Slot.of((q,)),
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="kda_chunk_prefill" if kda else
                    "gdn_prefill_chunk32" if chunk == GDN_CHUNK32_TOKENS else "gdn_prefill_chunk64",
                    lengths=(q,), dtype=b.model.activation_dtype, state_dtype=b.plan.recurrent_state_dtype,
                    cache_indices=(view.state_slot,),
                    has_initial_state=(bool(view.context or view.state_version),),
                    gdn=EMPTY_SLOT if kda else Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk)),
                    kda=Slot.of(KdaParams(heads, keys, dk, dv, chunk_size=chunk)) if kda else EMPTY_SLOT,
                )),
            )),
        )
        pairs = full * chunk**2 + tail**2
        cubes = full * chunk**KDA_SOLVE_COST_EXPONENT + tail**KDA_SOLVE_COST_EXPONENT
        shape = (q, heads, dk, dv)
        issued_pairs = pairs if kda else chunks * chunk * chunk
        stored_pairs = pairs if kda else q * chunk
        products = KDA_PRODUCT_COUNT if kda else 1
        product_write = stored_pairs * heads * products * fp32
        product = b.work(
            f"chunk_products{index}", (gated, normalized), shape, family="recurrent_local",
            flops=FLOPS_PER_MAC * products * issued_pairs * heads * dk,
            vector=stored_pairs * heads * (KDA_SCORE_GATE_OPS_PER_LANE * dk if kda else GDN_SCORE_EPILOGUE_OPS),
            read=q * heads * (KDA_SCORE_INPUT_TENSORS if kda else QK_INPUTS) * dk * item,
            write=product_write, execution=execution,
        )
        solved = b.work(
            f"triangular_solve{index}", (product,), (chunks, heads, chunk, chunk),
            family="triangular_solve", flops=TRIANGULAR_FLOP_COEFFICIENT * cubes * heads,
            vector=pairs * heads * (KDA_SOLVE_OPS_PER_PAIR if kda else QK_INPUTS),
            read=pairs * heads * KDA_SOLVE_BYTES_PER_PAIR if kda else product_write,
            write=pairs * heads * (KDA_SOLVE_BYTES_PER_PAIR if kda else QK_INPUTS),
            execution=execution,
        )
        wy_width = (KDA_WY_KEY_TENSORS if kda else 1) * dk + dv
        wy = b.work(
            f"wy_transform{index}", (solved,), shape, family="recurrent_local",
            flops=FLOPS_PER_MAC * pairs * heads * (dk + dv),
            vector=q * heads * (QK_INPUTS * dk + dv) * KDA_WY_OPS_PER_ELEMENT if kda else 0,
            read=((products * pairs) + q * wy_width) * heads * item,
            write=q * heads * wy_width * item, execution=execution,
        )
        chunk_vec = chunks * (KDA_CHUNK_OPS_PER_STATE_ELEMENT if kda else QK_INPUTS) * state_elements
        token_vec = q * heads * (dk * dv if kda else QK_INPUTS * (1 + dv))
        scan_deps = (wy, normalized, gdn_initial_state) if gdn_initial_state else (wy, normalized)
        scan = b.work(
            f"recurrent_scan{index}", scan_deps, shape, family="recurrent_scan",
            recipe="chunk_fwd_h" if gdn_initial_state else f"recurrent_scan{index}",
            flops=PREFILL_OPS_PER_STATE_ELEMENT * q * state_elements,
            vector=token_vec + chunk_vec,
            read=(QK_INPUTS if kda else 1) * chunks * state_bytes
            + q * heads * ((QK_INPUTS * dk + dv) * BF16_BYTES + (dk * fp32 if kda else 0)),
            write=(QK_INPUTS if kda else 1) * (chunks * state_bytes + q * heads * dv * BF16_BYTES),
            execution=replace(execution, recurrent=replace(execution.recurrent, chunk_vector_ops=Slot.of(float(chunk_vec)))),
        )
        if gdn_initial_state:
            b.ops[-1] = replace(b.ops[-1], source_boundary="kernel")
        output = b.work(
            f"recurrent_output{index}", (scan, normalized), shape, family="recurrent_output",
            flops=FLOPS_PER_MAC * (q * state_elements + pairs * heads * (dv if kda else dk + dv)),
            vector=(pairs * heads * KDA_OUTPUT_OPS_PER_PAIR + q * heads * dv * KDA_OUTPUT_OPS_PER_VALUE_ELEMENT
                    if kda else pairs * heads),
            read=chunks * state_bytes + ((pairs if kda else 0) + q * (QK_INPUTS * dk + dv)) * heads * BF16_BYTES,
            write=q * heads * dv * BF16_BYTES,
            execution=execution, ports=OpPortContract(output_shape=Slot.of((q, heads, dv))),
        )
        outputs.append(output)
    if not outputs:
        return ()
    core = b.ops[first:]
    members = tuple(op.op_id for op in core)
    tensor_view: dict[str, StackValue] = {
        "tokens": sum(request.q_len for request in views), "heads": heads,
        "key_heads": keys, "key_width": dk, "value_width": dv,
        "dtype": b.model.activation_dtype, "state_dtype": b.plan.recurrent_state_dtype,
        "sequence_tokens": tuple(request.q_len for request in views), "chunk": chunk,
    }
    if kda:
        _declare_group(
            b.ops, key=b.prefix + ".kda_core", role="kda_chunk", family="kda",
            members=members, entries=(members[0],), anchor=members[-1],
            view=project_json({**tensor_view, "in_kernel_gate_source": False, "beta_dtype": "fp32"}),
            implementation=project_json({"native_kind": "ChunkKdaFwd", "selection": None,
                            "conditions": {"scope": "recurrent_algorithm_with_external_gate_prefix", "state_output": True}}),
            source=project_json(_source_reference("", "ChunkKdaFwd")),
            coverage={"kind": "multi_launch_stage_unknown", "limitations": [
                "capture_ABI_has_identical_descriptors_for_multiple_stage_launches",
                "native_stage_scalar_not_observed",
                "source_wrapper_gate_placement_depends_on_implementation_revision",
            ]},
            fusion_status="unfused_decomposed", fusion_reason="analytical_kda_decomposition",
        )
    else:
        core_ids = set(members)
        _declare_group(
            b.ops, key=b.prefix + ".gdn_chunk", role="gdn_chunk", family="gdn",
            members=members, entries=tuple(op.op_id for op in core if any(dep not in core_ids for dep in op.deps)),
            anchor=members[-1], view=project_json(tensor_view),
            implementation={
                "native_kind": "ChunkGatedDeltaRuleFwd",
                "selection": "compatible_recurrent_algorithm; native_kernel_not_selected",
                "conditions": {"qk_l2norm": "external", "delta_gates": "external", "native_wrapper_state_dtype": "bf16"},
            },
            source=project_json(_source_reference(
                SOURCES[0].relative_path, "AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused")),
            coverage={"kind": "native_boundary_unverified", "limitations": [
                "wrapper_and_retained_native_source_have_different_tensor_ABIs",
                "native_kernel_launch_decomposition_not_verified",
                "wrapper_state_cast_and_sequence_metadata_conversion_not_selected",
            ]},
            fusion_status="unfused_decomposed", fusion_reason="analytical_gdn_chunk_decomposition",
        )
    return tuple(outputs)


def _layout_fields(layout: TensorLayout) -> FrozenJsonMapping:
    return FrozenJsonMapping((
        ("shape", layout.shape), ("strides", layout.strides),
        ("offset", layout.offset), ("storage_shape", layout.storage_shape),
    ))


def _tensor_layout(layout: TensorLayout) -> TensorLayoutDeclaration:
    return TensorLayoutDeclaration(
        shape=Slot.of(layout.shape), strides=layout.strides, offset=layout.offset,
        storage_shape=Slot.of(layout.storage_shape),
    )


def _value_geometry(value: TensorValue, role: str) -> TensorGeometry:
    return TensorGeometry(
        PortName(role), dtype=Slot.of(DTypeCode(value.dtype)), shape=Slot.of(value.layout.shape),
        layout=Slot.of(_tensor_layout(value.layout)), data_version=value.state_version,
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT,
        producer_port=Slot.of(PortName(value.output)) if isinstance(value.output, str) else EMPTY_SLOT,
    )


def _linear_output(
    b: _RecurrentBuilder, deps: tuple[str, ...], gate: str, tokens: int, heads: int, dv: int,
    tp: int, *, gate_output: str | int = 0, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    lowering: OpLoweringContract = EMPTY_OP_LOWERING_CONTRACT,
) -> AttentionResult:
    kind, hidden = b.plan.attention, b.model.hidden_size
    dtype = b.model.activation_dtype
    item = dtype_bytes(dtype)
    width = heads * dv
    normalized = b.vector(
        "linear_output_norm_gate", (*deps, gate), tokens * width,
        OUTPUT_NORM_GATE_OPS_PER_ELEMENT, shape=Slot.of((tokens * heads, dv)),
        read_bytes_override=Slot.of((QK_INPUTS * tokens * width + dv) * item),
        write_bytes_override=Slot.of(tokens * width * item),
        ports=ports,
        execution=OpExecutionContract(
            lowering=lowering, recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind))),
            pointwise=OpPointwiseContract(norm_type=Slot.of("rmsnorm"), norm_has_weight=Slot.of(True),
                                          norm_has_bias=Slot.of(False), reduction_width=Slot.of(dv),
                                          gate_present=Slot.of(True)),
        ),
    )
    if isinstance(gate_output, str):
        b.ops[-1] = add_input_ports(b.ops[-1], ({"op": gate, "output": gate_output},))
    native_kind = "_layer_norm_fwd_1pass_kernel_npu" if kind == "gdn" else "layer_norm_gated_fwd_kernel"
    _declare_group(
        b.ops, key=b.prefix + ".gated_rmsnorm", role="gated_rmsnorm", family="norm_gate",
        members=(normalized,), entries=(normalized,), anchor=normalized, block="attention",
        view={"tokens": tokens, "heads": heads, "width": dv, "dtype": dtype, "attention_kind": kind},
        implementation={"native_kind": native_kind, "native_kinds": [native_kind, "FusedRMSNormGated"]},
        source=project_json(_source_reference(SOURCES[0].relative_path, "FusedRMSNormGated") if kind == "gdn"
                else _source_reference("", native_kind)),
        fusion_status="fused_existing", fusion_reason="triton_fused_rmsnorm_gated_kernel",
        native_fusion_eligible=False,
    )
    last = b.matrix("linear_output", (normalized,), tokens, hidden, width, category=f"{kind}.o")
    if tp > 1:
        last = b.communicate("linear_reduce", (last,), QK_INPUTS * (tp - 1) / tp * tokens * hidden * item,
                             "allreduce", dtype=dtype)
    return AttentionResult(ops=b.ops, last=last)
