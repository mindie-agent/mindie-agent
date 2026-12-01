# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from mindie_agent.integrations.context import parse_launch_script
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.runtime import resolve_case_contracts
from mindie_agent.sim.prediction.body_evaluation import _declared_graphs
from mindie_agent.sim.prediction.frontend.body import _emit_pipeline_transfer
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import parse_runtime_env_semantics
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import _resolve_int_tag_to_abi

pytestmark = pytest.mark.tier0


def test_launch_partition_and_boolean_flags():
    ingress = parse_launch_script('''
export VLLM_PP_LAYER_PARTITION="32,29"
export HCCL_BUFFSIZE=1024
vllm serve deepseek-v3 --pipeline-parallel-size 2 --enable-prefix-caching \\
  --no-enable-chunked-prefill --async-scheduling --enable-dbo --enable-eplb \\
  --compilation-config.cudagraph_mode FULL_AND_PIECEWISE
''')
    flags = dict(ingress.raw_stack_flags)
    env = parse_runtime_env_semantics(dict(flags["env_vars"]), soc_arch="A3", pipeline_size=ingress.parallel.pp)
    assert flags["pp_layer_partition"] == env.pp_layer_partition == (32, 29)
    assert flags["enable_prefix_caching"] is True
    assert flags["enable_chunked_prefill"] is False
    assert flags["async_scheduling"] is True
    assert flags["enable_dbo"] is True
    assert flags["enable_eplb"] is True
    assert dict(flags["compilation_config"])["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert env.hccl_op_expansion_mode == "AIV"
    assert env.effective_buffsize_bytes("pp") == 1024 * 1024**2
    assert parse_runtime_env_semantics({}, soc_arch="A5").hccl_op_expansion_mode == "CCU_SCHED"


@pytest.mark.parametrize(("role", "phase", "dynamic"), [
    ("pd_decode", "prefill", False), ("pd_prefill", "decode", True), ("colocated", "decode", True),
])
def test_pdmix_selects_activation_quant_by_worker_role(role, phase, dynamic):
    abi = _resolve_int_tag_to_abi(
        "W8A8_PDMIX", nat="bf16", role=role, phase=phase,
        is_moe=False, use_nz=True, k_dim=128, n_dim=128, group_size=(),
    )
    assert abi is not None
    assert dict(abi.weight_metadata)["dynamic_act"] is dynamic


def test_capture_mode_and_compile_are_independent():
    case = compose_case(
        "qwen3-32b", "a3", tp=1, dp=1, ep=1, pp=1, layers=1,
        graph_capture_mode="full_and_piecewise", enable_torch_compile=False,
    )
    runtime = case["runtime"]
    assert runtime["metadata"]["captured_execution_mode"] == "FULL_AND_PIECEWISE"
    assert runtime["enable_torch_compile"] is False
    assert runtime["enable_npugraph_ex"] is False


def test_declared_graph_cache_concurrent_misses():
    case = compose_case("qwen3-32b", "a3", tp=1, dp=1, ep=1, pp=1, layers=1)
    start = Barrier(4)

    def build(context):
        start.wait(timeout=5)
        _, graphs = _declared_graphs(
            case, phase="decode", tokens=1, context=context, sequences=1,
            scope="body", apply_body_defaults=True, padded_idle=False,
        )
        return graphs

    with ThreadPoolExecutor(max_workers=4) as pool:
        graphs = tuple(pool.map(build, (32, 64, 96, 128)))
    assert len(graphs) == 4
    assert all(graph[0] for graph in graphs)


def test_turboquant_compose_publishes_exact_packed_row():
    case = compose_case(
        "deepseek-v4-flash", "a3", tp=1, dp=1, ep=1, pp=1, layers=1,
        kv_cache_dtype="turboquant_4bit_nc",
    )
    assert case["model"]["quant"]["kv_dtype"] == "turboquant_4bit_nc"
    _, quant_plan, _ = resolve_case_contracts(case)
    assert any(
        abi.recipe_abi_id == "turboquant_v4" and abi.planes[0].bytes_per_unit == 258
        for abi in quant_plan.kv_cache_abi
    )


def test_pipeline_non_sp_slices_payload_and_restores_on_destination():
    ops = []
    output = _emit_pipeline_transfer(
        ops, op_id="pp", source="producer", stage=0, destination=1, layer=0,
        requests=("r",), mode="prefill", recipe="pipeline_send",
        rows=8192, width=6144, dtype="bf16", tp=4,
    )
    send, gather = ops
    assert send.link_bytes == 24 * 1024**2
    assert gather.link_bytes == 72 * 1024**2
    assert (gather.stage, gather.deps, output) == (1, (send.op_id,), gather.op_id)
