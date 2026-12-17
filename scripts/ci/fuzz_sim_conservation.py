# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fuzz Ascend Sim receipts using deterministic catalog-backed serving workloads."""

from __future__ import annotations

import argparse
import cProfile
import csv
import faulthandler
import json
import math
import multiprocessing
import random
import re
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypeVar
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

# Support both `python -m scripts.ci.fuzz_sim_conservation` and direct execution.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.backends.ascend_channels import default_ranks_per_node
from mindie_agent.sim.catalog.context_parallel import legal_dcp_values
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, load_model
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation
from scripts.ci.sim.math_fuzz_pairs import (
    MATH_FUZZ_LAWS,
    MATH_FUZZ_WITNESS_SCHEMA,
    SERVING_MATH_LAW,
    SERVING_PAIRS,
    MathFuzzWitness,
    PairResult,
    Violation,
    check_comm_group_algebra,
    check_host_wall,
    check_pd_pair,
    check_sparse_pair,
    check_spec_bounds,
    check_speculative_cycle,
    check_speculative_pair,
    check_subgraph_conservation,
    check_zero_leak,
    evaluate_pair,
    shrink_pair_failure,
)

if TYPE_CHECKING:
    from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
    from mindie_agent.sim.schema.bench_matrix import OperatorMatrixManifest, OperatorMatrixRow
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.report import EvaluationReceipt, OriginReceipt
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import StepEvaluation, StepRequest
    from mindie_agent.sim.spec import SimulationSpec, StepWorkloadRequest


def infer_workload_domain(model: ModelSpec) -> str:
    """Infer workload domain (diffusion/vlm/llm) from clean-sheet ModelSpec."""
    if model.domain == "diffusion":
        return "diffusion"
    if model.domain == "vlm" or model.vision.present or dict(model.catalog_facts).get("vision_declared") is True:
        return "vlm"
    return "llm"


_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

SEED = 20261130
MIN_SEQ = 128
OUTPUT_TOKENS = 16
MODELS = tuple(sorted(CATALOG.keys() | ARCHITECTURE_PRESET_CATALOG.keys()))
SKUS = tuple(sorted(sku for sku in profiles() if sku.startswith(
    ("Ascend910B", "Ascend910_93", "Ascend950"),
)))
INT_QUANTS = ("bf16", "w8a8", "w4a8", "c8")
MX_QUANTS = ("bf16", "w8a8_mxfp8", "w4a4_mxfp4", "w4a8_mxfp")


@dataclass(frozen=True, slots=True)
class Config:
    model: str
    sku: str
    phase: Literal["prefill", "decode", "denoise_step"] = "decode"
    quant: str = "bf16"
    layers: int = 1
    batch: int = 1  # Global sequences across the DP replicas.
    seq_len: int = MIN_SEQ
    dp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    sp: bool = False
    spec_method: str = "none"
    proposals: int = 0
    accepted: int = 0  # Accepted draft tokens, excluding the target/bonus token.
    expected_rejection: str = field(default="", compare=False)

    @property
    def local_batch(self) -> int:
        return self.batch // self.dp

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp * self.pcp

    @property
    def is_dp_check(self) -> bool:
        return self.dp in (2, 4, 8) and self.tp == self.pcp == self.dcp == 1 and not self.sp

    @property
    def is_a5(self) -> bool:
        return self.sku.startswith("Ascend950")

    @property
    def spec_label(self) -> str:
        return f"{self.proposals}->{self.accepted}" if self.proposals else "none"

    def to_spec(self, *, shared_expert_overlap: bool | None = None) -> SimulationSpec:
        from mindie_agent.sim.spec import (
            UNSET,
            ExpertOverrides,
            HardwareTarget,
            OptimizationSpec,
            ParallelSpec,
            SimulationSpec,
            SpeculationSpec,
            WorkloadSpec,
        )

        model = load_model(self.model)
        lm_only = (
            infer_workload_domain(model) == "vlm"
            or dict(model.catalog_facts).get("vision_declared") is True
        )
        return SimulationSpec(
            model=self.model,
            hardware=HardwareTarget(sku=self.sku, num_devices=self.world_size),
            parallel=ParallelSpec(
                tp=self.tp, dp=self.dp, ep=self.ep, pp=self.pp,
                pcp=self.pcp, dcp=self.dcp, sp=self.sp,
            ),
            opt=OptimizationSpec(
                quant="bf16" if self.quant == "c8" else self.quant,
                kv_cache_dtype="c8" if self.quant == "c8" else UNSET,
                multistream_shared_expert=(
                    shared_expert_overlap if shared_expert_overlap is not None else UNSET
                ),
            ),
            speculation=SpeculationSpec(
                method=self.spec_method if self.spec_method != "none" else UNSET,
                proposal_tokens=self.proposals if self.proposals else UNSET,
                acceptance_length=float(self.accepted + 1) if self.proposals else UNSET,
            ),
            workload=WorkloadSpec(
                prompt_tokens=self.seq_len,
                output_tokens=OUTPUT_TOKENS,
                concurrency=self.local_batch,
            ),
            expert=ExpertOverrides(
                layers=self.layers,
                language_model_only=True if lm_only else UNSET,
            ),
            admission_tier="structural_probe",
        )

    def _step_workload(self) -> StepWorkloadRequest:
        from mindie_agent.sim.spec import DecodeRequest, DenoiseRequest, PrefillRequest

        if self.phase == "prefill":
            return PrefillRequest(bs=self.batch, prompt_len=self.seq_len, prefix_len=0)
        if self.phase == "denoise_step":
            return DenoiseRequest(bs=self.batch, latent_tokens=self.seq_len, step_index=0, total_steps=1)
        return DecodeRequest(bs=self.batch, ctx=self.seq_len)

    def compose(self, *, shared_expert_overlap: bool | None = None) -> tuple[Case, StepRequest]:
        from mindie_agent.sim.resolve import resolve_scenario
        from mindie_agent.sim.resolve.deployment import resolve_deployment
        from mindie_agent.sim.schema.step import StepRequest

        scenario = resolve_scenario(self.to_spec(shared_expert_overlap=shared_expert_overlap))
        case = resolve_deployment(scenario).as_case()
        has_context = self.phase == "decode"
        request = StepRequest(
            self.phase, tokens=self.proposals + 1 if has_context else self.seq_len,
            context=self.seq_len if has_context else 0,
            sequences=(self.local_batch,) * self.dp, scope="model",
            admission_mode=_PROBE,
        )
        return case, request

    def evaluate_step(
        self,
        *,
        shared_expert_overlap: bool | None = None,
        poisoned_legacy_overlap: bool = False,
    ) -> tuple[Case, StepRequest, OriginStepEvaluation]:
        from mindie_agent.sim.frontend import compile_logical_step
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine, project_origin_step
        from mindie_agent.sim.ir.provenance import OpaqueProvenance
        from mindie_agent.sim.resolve import resolve_scenario, resolve_step

        scenario = resolve_scenario(self.to_spec(shared_expert_overlap=shared_expert_overlap))
        resolved_step = resolve_step(scenario, self._step_workload())
        compiled = compile_logical_step(resolved_step)
        from mindie_agent.sim.resolve.deployment import deployment_primitives

        built = compiled.build_result
        case = built.deployment.as_case()
        if poisoned_legacy_overlap and case.runtime.spine_contract.present:
            receipt = case.runtime.spine_contract.value
            poisoned_notes = OpaqueProvenance.from_pairs((
                ("overlap_shared_expert", "True"),
                ("enable_shared_expert_overlap", "True"),
            ))
            requested = replace(
                receipt.requested_options,
                unmapped_legacy_notes=receipt.requested_options.unmapped_legacy_notes.merged(poisoned_notes),
            )
            case = replace(
                case,
                runtime=replace(
                    case.runtime,
                    spine_contract=Slot.of(replace(receipt, requested_options=requested)),
                ),
            )
        table = deployment_primitives(built.step.scenario)
        table_slot = Slot.of(table) if table.sku == case.machine.sku else EMPTY_SLOT
        spine = CanonicalOriginSpine(case, primitive_table=table_slot, resource_fusion=False)
        origin_receipt = spine.evaluate(compiled.physical_plan, scope=built.request.scope)
        step = project_origin_step(
            case,
            built.request,
            compiled.environment,
            compiled.physical_plan,
            origin_receipt,
            primitive_table=table,
            logical_nodes=compiled.verified_program.graph.nodes_by_rank,
        )
        return case, built.request, step


# Front-load the export strata and all three TP=1 data-parallel widths.
ANCHORS = (
    Config("qwen3-32b", "Ascend910B4-1", batch=6, dp=2),
    Config("qwen3-32b", "Ascend910_9362", "prefill", "w8a8", batch=8, dp=4),
    Config("qwen3-32b", "Ascend950DT_9582", quant="w8a8_mxfp8", batch=8, dp=8),
    Config("qwen3-30b-a3b", "Ascend910_9362", quant="w4a8", tp=2, ep=2, sp=True),
    Config("deepseek-v3", "Ascend910_9362", quant="c8", layers=4, tp=2),
    Config("deepseek-v3.2", "Ascend910_9382", layers=4, tp=2, dcp=2),
    Config("qwen3.5-35b-a3b", "Ascend950DT_9582", quant="w4a4_mxfp4", layers=4,
           spec_method="mtp", proposals=3, accepted=2),
    Config("minimax-m3.1-flash", "Ascend950DT_9582", quant="w8a8_mxfp8", layers=2, tp=4),
    Config("kimi-k3", "Ascend950DT_9582", layers=2, tp=2),
    Config("qwen3-32b", "Ascend910B3", "prefill", layers=2, pp=2, pcp=2),
    Config("qwen3-32b", "Ascend910_9382", batch=6, dp=2),
    Config("qwen3-32b", "Ascend950DT_9582", quant="w8a8_mxfp8", batch=6, dp=2),
)
DEFAULT_COUNT = len(ANCHORS) + len(MODELS) + len(SKUS)
DEFAULT_EXPORT_SAMPLE = 3
DEFAULT_WORKERS = 8

# These catalog cells exercise the Stage-E rejection path. Keep their exact
# errors pinned independently of the admission code under test.
_CATALOG_REJECTION_PROBES = {
    "bailing-v3": "model_shipping_architecture_unmerged:bailing_v3",
    "kimi-k3-dspark": "model_standalone_draft_unsupported:kimi-k3-dspark",
    "kimi-k3-dspark-block5": "model_standalone_draft_unsupported:kimi-k3-dspark-block5",
}


@cache
def layer_choices(model_id: str) -> tuple[int, ...]:
    model = load_model(model_id)
    first: dict[tuple[str, str, bool, str], int] = {}
    for plan in model.layer_plans:
        first.setdefault((plan.attention, plan.ffn, plan.indexer, plan.cache_kind), plan.index + 1)
    return tuple(sorted({1, min(2, model.layers), min(4, model.layers), max(first.values())}))


def topology(config: Config, rng: random.Random) -> Config:
    model = load_model(config.model)
    plans = model.layer_plans[:config.layers]
    widths = (1, 2, 4, 8)
    node = default_ranks_per_node(config.sku)
    tp = rng.choice([n for n in widths if model.num_heads % n == 0 and all(
        (not p.num_heads or p.num_heads % n == 0)
        and (not p.num_kv_heads or p.num_kv_heads % n == 0 or n % p.num_kv_heads == 0)
        for p in plans
    )])
    pp = rng.choice([n for n in (1, 1, 2) if config.layers % n == 0 and tp * n <= node])
    pcp = 2 if tp * pp * 2 <= node and rng.randrange(3 if config.phase == "prefill" else 8) == 0 else 1
    dp = rng.choice([n for n in (1, 1, 2, 4, 8) if n * tp * pp * pcp <= node])
    dcp = (rng.choice(legal_dcp_values(model, tp=tp, pcp=pcp))
           if config.phase == "decode" else 1)
    experts = [p.num_experts for p in plans if p.ffn == "moe"]
    ep = rng.choice([n for n in widths if n == 1 or (
        experts and dp * tp % n == 0 and all(e % n == 0 for e in experts)
    )])
    sp = pp == pcp == dcp == 1 and tp > 1 and ep % tp == 0 and rng.randrange(4) == 0
    return replace(config, tp=tp, pp=pp, pcp=pcp, dp=dp, dcp=dcp, ep=ep, sp=sp)


def native_spec_method(config: Config) -> str:
    if config.phase != "decode" or config.pp != 1 or config.sp or config.pcp != 1 or config.dcp != 1:
        return "none"
    model = load_model(config.model)
    aux = slot_value(model.auxiliary)
    if aux and aux.standalone_draft:
        return "none"
    if aux:
        dspark = slot_value(aux.dspark)
        mtp = slot_value(aux.mtp)
        if config.is_a5 and dspark and not dspark.is_synthetic and dspark.num_heads % config.tp == 0:
            return "dspark"
        if mtp and not mtp.is_synthetic and mtp.kind == "mtp":
            return "mtp" if mtp.num_heads % config.tp == 0 else "none"
    if dict(model.catalog_facts).get("num_nextn_predict_layers") and any(
        p.attention == "mla" and p.ffn == "moe" for p in model.layer_plans[:config.layers]
    ):
        return "mtp"
    return "none"


def sample_size(rng: random.Random, lower: int, upper: int) -> int:
    """Cover the full interval while reserving most draws for cheaper shapes."""
    if upper <= lower:
        return lower
    if rng.randrange(16) == 0:
        return upper
    ceiling = min(upper, lower << rng.randrange(max(1, (upper // lower).bit_length())))
    return rng.randint(lower, ceiling)


def sample_workload(rng: random.Random, model: ModelSpec, config: Config) -> tuple[int, int]:
    """Sample realistic serving (batch, seq_len) spanning 1..128 x 128..32768 without O(B*S^2) blowup."""
    fact_limit = dict(model.catalog_facts).get("max_position_embeddings")
    if fact_limit is not None and fact_limit:
        model_limit = int(str(fact_limit))
    elif model.max_position_embeddings > 0:
        model_limit = model.max_position_embeddings
    else:
        model_limit = 32768 + OUTPUT_TOKENS
    upper_seq = min(32768, model_limit - OUTPUT_TOKENS)
    max_local = max(1, 128 // config.dp)
    has_gqa = any(p.attention in {"gqa", "mha", "mqa"} for p in model.layer_plans[:config.layers])
    if config.phase == "prefill":
        seq_cap = min(upper_seq, 1024 if has_gqa else 2048)
        seq_len = sample_size(rng, MIN_SEQ, seq_cap)
        local_cap = min(max_local, max(1, (1024 if has_gqa else 2048) // seq_len))
        return config.dp * rng.randint(1, local_cap), seq_len
    mode = rng.randrange(10)
    if mode == 0:
        local = sample_size(rng, 1, max_local)
        seq_cap = min(upper_seq, 256 if has_gqa and local > 8 else 2048)
        return config.dp * local, sample_size(rng, MIN_SEQ, seq_cap)
    if mode == 1:
        seq_len = sample_size(rng, min(2048, upper_seq), upper_seq)
        local_cap = 1 if has_gqa and seq_len > 4096 else min(max_local, 4 if has_gqa else 16)
        return config.dp * rng.randint(1, local_cap), seq_len
    seq_len = sample_size(rng, MIN_SEQ, min(upper_seq, 2048 if has_gqa else 8192))
    local_cap = min(max_local, max(1, 4096 // seq_len) if has_gqa else 16)
    return config.dp * rng.randint(1, local_cap), seq_len


def mandatory_grid(seed: int) -> tuple[Config, ...]:
    rng = random.Random(seed)
    models, skus = list(MODELS), list(SKUS)
    rng.shuffle(models)
    rng.shuffle(skus)
    baselines = []
    for index, model_id in enumerate(models):
        model = load_model(model_id)
        sku = skus[index % len(skus)]
        seq_len = rng.randrange(MIN_SEQ, 513, 16)
        if infer_workload_domain(model) == "diffusion":
            baseline = Config(model_id, "Ascend950DT_9582", "denoise_step", seq_len=seq_len)
        elif model_id == "longcat-flash-lite":
            # The admitted grouped GEMM shape uses two TP/EP ranks.
            baseline = Config(model_id, "Ascend950DT_9582", seq_len=seq_len, tp=2, ep=2)
        elif model_id.startswith("gemma-4") or any(
            layer.cache_kind == "window_compressed" for layer in model.layer_plans
        ):
            # A5 supplies the router ABI and compressed-window cache alternatives.
            baseline = Config(model_id, "Ascend950DT_9582", seq_len=seq_len)
        else:
            baseline = Config(model_id, sku, seq_len=seq_len)
        expected = _CATALOG_REJECTION_PROBES.get(model_id, "")
        baselines.append(replace(baseline, expected_rejection=expected))
    sku_baselines = tuple(Config("qwen3-32b", sku, seq_len=rng.randrange(544, 769, 16)) for sku in skus)
    return (*ANCHORS, *baselines, *sku_baselines)


def candidates(seed: int) -> Iterator[Config]:
    rng = random.Random(seed)
    models, skus = list(MODELS), list(SKUS)
    rng.shuffle(models)
    rng.shuffle(skus)
    phases: tuple[Literal["prefill", "decode"], ...] = ("prefill", "decode")
    while True:
        for index, model_id in enumerate(models):
            model = load_model(model_id)
            sku = skus[index % len(skus)]
            phase = rng.choice(phases)
            if infer_workload_domain(model) == "diffusion":
                yield Config(model_id, "Ascend950DT_9582", "denoise_step", layers=rng.choice((1, 2)),
                             batch=rng.randint(1, 4), seq_len=rng.randrange(MIN_SEQ, 2049))
                continue
            quants: tuple[str, ...] = MX_QUANTS if sku.startswith("Ascend950") else INT_QUANTS
            if quants == INT_QUANTS and any(p.cache_kind == "window_compressed" for p in model.layer_plans):
                quants = INT_QUANTS[:-1]
            quant = rng.choice(quants)
            config = topology(Config(model_id, sku, phase, quant, rng.choice(layer_choices(model_id))), rng)
            method = native_spec_method(config)
            proposals, accepted = rng.choice(((0, 0), (3, 2), (7, 4))) if method != "none" else (0, 0)
            batch, seq_len = sample_workload(rng, model, config)
            yield replace(config, batch=batch, seq_len=seq_len, proposals=proposals, accepted=accepted,
                          spec_method=method if proposals else "none")
        rng.shuffle(skus)


@dataclass(frozen=True, slots=True)
class Incomplete:
    law_id: str
    root_signature: str
    detail: str
    status: Literal["INCOMPLETE"] = "INCOMPLETE"


_SlotT = TypeVar("_SlotT")


def slot_value(slot: Slot[_SlotT] | None) -> _SlotT | None:
    return slot.value if slot is not None and slot.present else None


def check_timing(origin: OriginReceipt, step: StepEvaluation) -> Iterator[Violation]:
    bundle = origin.bundle
    if not (math.isfinite(bundle.step_span_ns) and 0 <= bundle.step_l_star_ns <= bundle.step_span_ns
            and bundle.step_span_ns > 0 and bundle.idle_or_wait_ns >= 0):
        yield Violation("1", "step-bound", f"floor={bundle.step_l_star_ns} ns, step={bundle.step_span_ns} ns, "
                        f"idle={bundle.idle_or_wait_ns} ns")
    # The export subtracts separately rounded endpoints. Check the bound
    # against the continuous duration and allow its 1 ns projection difference.
    for row in bundle.operators:
        if not (math.isfinite(row.dur_us) and row.dur_us >= 0 and math.isfinite(row.l_star_lean_us)
                and row.l_star_lean_us >= 0 and 0 <= row.l_star_ns <= row.dur_ns + 1):
            yield Violation("1", f"operator-bound/{row.family}/{row.recipe}",
                            f"{row.op_id}: exported floor={row.l_star_ns} ns, duration={row.dur_ns} ns")
    if isinstance(step, OriginStepEvaluation):
        for kernel in step.evaluated_origin.kernels:
            if not 0 <= kernel.l_star_us <= kernel.duration_us + 1e-6:
                yield Violation("1", f"kernel-bound/{kernel.family}",
                                f"{kernel.occurrence_key}: floor={kernel.l_star_us} µs, duration={kernel.duration_us} µs")


def resident_memory(step: StepEvaluation) -> ResidentMemoryLedger:
    if not isinstance(step, OriginStepEvaluation) or not step.evaluated_origin.memory.ledger.present:
        raise RuntimeError("missing evaluated Origin memory ledger")
    return step.evaluated_origin.memory.ledger.value


def check_memory(origin: OriginReceipt, receipt: ResidentMemoryLedger) -> Iterator[Violation]:
    ledger = origin.bundle.memory_ledger
    if tuple(stage.stage for stage in ledger.stage_budgets) != tuple(range(ledger.pp)):
        yield Violation("2", "missing-stage-budget", f"Expected {ledger.pp} ordered stage budgets")
    for stage in ledger.stage_budgets:
        # Origin selects the die with the least headroom across runtime and load.
        die = min((die for die in receipt.dies if die.stage == stage.stage), default=None,
                  key=lambda die: die.usable_hbm_budget_bytes - max(die.total_used_bytes, die.load_peak_bytes))
        if die is None:
            yield Violation("2", "missing-stage-die", f"No memory evidence for stage {stage.stage}")
            continue
        terms = (stage.weight_payload_bytes, stage.weight_scale_aux_bytes, stage.engram_ple_hbm_bytes,
                 stage.cache_bytes, stage.workspace_peak_bytes, stage.reserve_bytes)
        if not all(term >= 0 and math.isfinite(term) and term == int(term) for term in terms) or sum(terms) != stage.total_hbm_bytes:
            yield Violation("2", "stage-peak-components", f"stage {stage.stage}: {terms} != {stage.total_hbm_bytes}")
        expected = (die.weights.resident_hbm_total_bytes, die.state_planes.total_hbm_allocated_bytes,
                    die.transient_workspace.peak_hbm_bytes,
                    die.persistent_buffers.total_bytes + die.state_planes.total_hbm_staging_bytes)
        projected = (sum(terms[:3]), *terms[3:])
        if projected != expected:
            yield Violation("2", "stage-component-origin-parity",
                            f"stage {stage.stage} (weights, cache, workspace, reserve): {projected} != {expected}")
        if stage.total_hbm_bytes != die.total_used_bytes:
            yield Violation("2", "stage-peak-origin-parity", f"stage {stage.stage}: {stage.total_hbm_bytes} != {die.total_used_bytes}")
    peak = max((stage.total_hbm_bytes for stage in ledger.stage_budgets), default=0)
    if ledger.max_stage_hbm_bytes != peak:
        yield Violation("2", "peak-origin-parity", f"{ledger.max_stage_hbm_bytes} != {peak}")


_QUERY_PORT_ROLES = frozenset({"query", "q", "query_nope", "q_nope"})


def check_dp(config: Config, case: Case, step: StepEvaluation) -> Iterator[Violation | Incomplete]:
    from mindie_agent.sim.prediction.execution.dispatch import cohorts
    from mindie_agent.sim.prediction.topology import Topology

    for row in step.operators:
        node = slot_value(row.logical_op)
        if node is None:
            continue
        axis = slot_value(node.sharding.group_axis)
        rw = node.execution.lowering.resource_work
        link_bytes = max(
            float(node.sharding.wire_bytes.value_or(0.0)),
            float(rw.value.hccl_bytes) if rw.present else 0.0,
        )
        if axis is not None and axis.value == "tp" and link_bytes > 0:
            yield Violation("4", f"tp-collective/{row.family}/{row.recipe}", str(row.occurrence))

    # Fixed-step replay seals the primary cohort, including any replicas coupled
    # by collective execution. The request assignment is local to that cohort.
    primary = set(cohorts(case.runtime.parallel, case.machine)[0])
    if not isinstance(step, OriginStepEvaluation):
        yield Incomplete("4", "missing-request-to-replica", "Step has no sealed physical plan")
        return
    plan = step.physical_plan
    requests = plan.request_views
    missing_replicas = {replica for replica in primary if not requests.get(replica)}
    if missing_replicas:
        yield Incomplete("4", "missing-request-to-replica", f"Missing replicas {sorted(missing_replicas)}")
    local_batches: dict[int, int] = {}
    for replica, views in requests.items():
        if not views:
            continue
        local = sum(view.logical_q_len > 0 for view in views)
        local_batches[replica] = local
        if local != config.local_batch:
            yield Violation("4", "request-to-replica-batch",
                            f"replica {replica}: {local} != {config.local_batch}")
    request_ids = [view.request_id for views in requests.values() for view in views if not view.padding]
    if len(set(request_ids)) != len(request_ids) or len(requests) != len(plan.requests_by_replica):
        yield Violation("4", "duplicate-request-to-replica", "Sealed assignment contains duplicate IDs or replicas")

    topology = Topology(case.machine, case.runtime.parallel)
    expected_ranks = {(replica, stage, rank) for replica in primary for stage in range(config.pp)
                      for rank in topology.ranks(replica, stage)}
    # Model stages without attention have no rank-local attention obligation.
    plans = case.model.layer_plans
    expected_ranks = {key for key in expected_ranks if any(
        layer.attention in {"gqa", "mha", "mqa", "mla"}
        for layer in plans[key[1] * config.layers // config.pp:(key[1] + 1) * config.layers // config.pp]
    )}
    if not expected_ranks:
        yield Incomplete("4", "missing-rank-batch-evidence", "No attention stages in the evaluated cohort")
        return
    checked: set[tuple[int, int, int]] = set()
    missing_sequences = []
    missing_query = []
    for _, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            spec = kernel.spec
            if not isinstance(spec, AttentionKernelSpec) or spec.variant == "mla_prolog" or spec.phase == "draft":
                continue
            replica, stage, rank, op_id = kernel.occurrence_key
            if replica not in local_batches:
                continue
            if spec.sequences:
                checked.add((replica, stage, rank))
                local = sum(q > 0 for q, _ in spec.sequences)
                if local != local_batches[replica]:
                    yield Violation("4", "rank-local-batch",
                                    f"{kernel.occurrence_key}: {local} != {local_batches[replica]}")
            else:
                missing_sequences.append(op_id)
            query_ports = [port for port in kernel.input_ports if port.port_name in _QUERY_PORT_ROLES]
            if not query_ports:
                query_ports = [port for port in kernel.input_ports if port.producer_port_name in _QUERY_PORT_ROLES]
            if len(query_ports) != 1 or not query_ports[0].logical_shape:
                missing_query.append(op_id)
                continue
            query, = query_ports
            # Flattened ND and TND query ports store the local token rows on axis zero.
            shape = query.logical_shape
            if (query.storage_format, len(shape)) not in {("ND", 2), ("TND", 3)}:
                missing_query.append(op_id)
            elif shape[0] != spec.query_tokens:
                yield Violation("4", "rank-local-query-tokens",
                                f"{kernel.occurrence_key}: {shape[0]} != {spec.query_tokens}")
    if missing_sequences or expected_ranks - checked:
        yield Incomplete("4", "missing-rank-batch-evidence",
                         f"Missing ranks {sorted(expected_ranks - checked)} and operators {sorted(set(missing_sequences))}")
    if missing_query:
        yield Incomplete("4", "missing-rank-query-geometry",
                         f"Missing query port or token-axis geometry for operators {sorted(set(missing_query))}")


LEGACY_ISA = re.compile(r"arch_?(?:20|22)|(?:dav|npu_arch)_?(?:2002|2201)|910b|910_93|(?<![a-z0-9])a[23](?![a-z0-9])", re.I)
NATIVE_MX = re.compile(r"mx_?fp[48]|fp8|float8|e[458]m[023]|arch_?35|(?:dav|npu_arch)_?3510|ascend950|(?<![a-z0-9])a5(?![a-z0-9])", re.I)
NZ_LAYOUT = re.compile(r"fractal[_ -]?nz|(?:^|[_ :])(?:nd2nz|nz2nd|nd_to_nz|nz_to_nd|nz)(?:$|[_ :])", re.I)


def check_precision(config: Config, step: StepEvaluation) -> Iterator[Violation]:
    patterns = (("legacy-isa", LEGACY_ISA), ("nz-layout", NZ_LAYOUT)) if config.is_a5 else (("native-mx", NATIVE_MX),)
    for row in step.operators:
        node = slot_value(row.logical_op)
        fields = [row.occurrence.op_id, row.family, row.implementation, row.recipe, row.dtype]
        fields.extend(work.dtype.text_or() for work in row.work)
        if node is not None:
            fields.extend(t.dtype.value for t in (*node.logical_inputs, *node.logical_outputs))
            if node.execution.lowering.resource_work.present:
                fields.extend(dt for dt, _ in node.execution.lowering.resource_work.value.aic_flops)
            fields.extend(str(value) for declaration in (node.ports, node.quant)
                          for key, value in declaration.canonical_fields(canonical_json_value).items()
                          if any(token in key for token in ("layout", "format", "dtype", "cast", "tensor_view")))
        binding = slot_value(row.kernel_binding)
        if binding is not None:
            fields.extend((binding.arch_family, binding.kernel_id, binding.template_id, binding.recipe_id))
        abi = slot_value(row.precision_abi)
        if abi is not None:
            fields.extend(str(value) for value in abi.to_dict().values())
        if node is not None and node.quant.precision_abi_signature.present:
            fields.append(node.quant.precision_abi_signature.value)
        for label, pattern in patterns:
            match = pattern.search("\n".join(fields))
            if match:
                yield Violation("5", f"{label}/{row.family}/{row.recipe}", f"{row.occurrence}: {match[0]}")
    for pipe in step.pipelines:
        pipe_fields = (pipe.family, pipe.implementation, *pipe.member_op_ids, *(
            work.dtype.text_or() for phase in pipe.phases for work in phase.work
        ))
        for label, pattern in patterns:
            match = pattern.search("\n".join(pipe_fields))
            if match:
                yield Violation("5", f"{label}/pipeline/{pipe.family}", f"{pipe.owner}: {match[0]}")


WATCHED = frozenset({
    "lower", "evaluate_plan", "evaluate_step", "evaluate_origin", "run_step", "run_service",
    "finalize_evaluation", "prepare_origin_reports", "evaluate_macro_wall_trigger", "_build_operator_scaling_curves",
})
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
GIB = 1 << 30


def export_value(field: str, actual: object, expected: object) -> Iterator[Violation]:
    if actual != expected:
        yield Violation("3", field, f"{actual!r} != {expected!r}")


def xlsx_values(path: Path) -> tuple[float, float]:
    from mindie_agent.sim.export.xlsx_summary import SUM_KPI_STEP_ROW

    with ZipFile(path) as archive:
        damaged = archive.testzip()
        if damaged is not None:
            raise BadZipFile(f"XLSX CRC failure at {damaged}")
        summary = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        memory = ElementTree.fromstring(archive.read("xl/worksheets/sheet5.xml"))
    step = summary.findtext(f".//x:c[@r='B{SUM_KPI_STEP_ROW}']/x:v", namespaces=NS)
    peak_label = next(i for i, cell in enumerate(strings) if "".join(cell.itertext()) == "Max Stage HBM (GiB)")
    cells = {cell.attrib["r"]: cell.findtext("x:v", namespaces=NS) for cell in memory.findall(".//x:c", NS)}
    row = next(cell.attrib["r"][1:] for cell in memory.findall(".//x:c[@t='s']", NS)
               if cell.attrib["r"].startswith("E") and cells[cell.attrib["r"]] == str(peak_label))
    peak = cells[f"F{row}"]
    if step is None or peak is None:
        raise ValueError("XLSX is missing a step duration or HBM peak")
    return float(step), float(peak) * GIB


def matrix_manifest(config: Config, case: Case, request: StepRequest, origin: OriginReceipt,
                    memory: ResidentMemoryLedger) -> OperatorMatrixManifest:
    from mindie_agent.sim.export import matrix_projection as matrix_origin
    from mindie_agent.sim.prediction.topology import Topology
    from mindie_agent.sim.schema.bench_matrix import (
        HardwareNominalSpec,
        HbmAdmissibilityReceipt,
        MatrixSpec,
        ParallelArmSpec,
    )

    bundle = origin.bundle
    arm = ParallelArmSpec.create(
        arm_id="receipt", dp=config.dp, tp=config.tp, ep=config.ep, pp=config.pp,
        pcp=config.pcp, dcp=config.dcp, sp=config.sp, num_devices=Slot.of(config.world_size),
    )
    nominal = HardwareNominalSpec.from_ascend_profile(config.sku, profiles()[config.sku])
    spec = MatrixSpec.create(
        models=(config.model,), skus=(config.sku,), phases=(config.phase,),
        seq_min=config.seq_len, seq_max=config.seq_len, anchor_ladder=(config.seq_len,),
        auto_physical_cliffs=False, concurrencies=(config.local_batch,), parallel_arms=(arm,),
        quant_policy=config.quant, mtp_proposal_tokens=config.proposals,
        mtp_acceptance_length=Slot.of(config.accepted + 1),
    )
    rows, reverse, keys, step, dag = matrix_origin.project_matrix_cell(
        bundle, parsed_case=case, topology=Topology(case.machine, case.runtime.parallel), step_req=request, cell_id=bundle.case_digest,
        model_id=config.model, sku=config.sku, nominal_spec=nominal, phase=config.phase,
        seq_len=config.seq_len, cliff_kind="anchor", concurrency=config.local_batch,
        arm=arm, arm_display_id=arm.arm_id, stage="before",
    )
    usable = min(d.usable_hbm_budget_bytes for d in memory.dies)
    runtime_peaks = tuple(d.total_used_bytes for d in memory.dies)
    load_peaks = tuple(d.load_peak_bytes for d in memory.dies)
    admissible = max(*runtime_peaks, *load_peaks) <= usable
    hbm = HbmAdmissibilityReceipt.create(
        admissible, "ADMISSIBLE" if admissible else "INFEASIBLE", usable, runtime_peaks, load_peaks,
        evaluated_concurrency=config.local_batch, cell_id=step.cell_id,
        max_admissible_concurrency=bundle.memory_ledger.max_hbm_concurrency_per_dp,
    )
    return matrix_origin.finalize_operator_matrix_manifest(
        spec=spec, nominal_specs={config.sku: nominal}, cliffs=(), hbm_receipts=(hbm,), rows=rows,
        step_summaries=(replace(step, admissible=admissible),), reverse_index=reverse,
        canonical_keys=keys, step_dags={step.cell_id: dag},
    )


def check_matrix(manifest: OperatorMatrixManifest, origin: OriginReceipt, evaluation: EvaluationReceipt,
                 directory: Path, plan: Path) -> Iterator[Violation]:
    from mindie_agent.contracts.wire import read_bench_plan

    bundle = origin.bundle
    step = manifest.step_summaries[0]
    yield from export_value("matrix/cell-id", step.cell_id, evaluation.cohort_id)
    yield from export_value("matrix/step-us", step.sim_step_us.value, bundle.step_span_us)
    yield from export_value("matrix/peak-bytes", manifest.hbm_receipts[0].max_runtime_peak_hbm_bytes,
                            bundle.memory_ledger.max_stage_hbm_bytes)
    index = json.loads((directory / "manifest.json").read_bytes())
    model, = index["models"]
    with ZipFile(directory / model["operator_breakdown_xlsx"]) as archive:
        yield from export_value("matrix/xlsx-crc", archive.testzip(), None)
    with (directory / index["summary"]["model_step_summary_csv"]).open(encoding="utf-8", newline="") as stream:
        record, = csv.DictReader(stream)
    yield from export_value("matrix/csv-step-us", float(record["Predicted Step Duration(us)"]), bundle.step_span_us)
    yield from export_value("matrix/csv-peak-gib", float(record["Runtime Peak HBM(GiB)"]),
                            round(bundle.memory_ledger.max_stage_hbm_bytes / GIB, 3))
    raw = plan.read_bytes()
    document = read_bench_plan(raw, blind=True)
    yield from export_value("blind-plan/schema", document.source_schema, "mindie-bench-plan/2")
    by_id: dict[str, OperatorMatrixRow] = {}
    for row in manifest.rows:
        by_id.setdefault(row.bench_case_id, row)
    cases = json.loads(raw)["cases"]
    yield from export_value("blind-plan/case-ids", sorted(entry["case_id"] for entry in cases), sorted(by_id))
    for entry in cases:
        row = by_id[entry["case_id"]]
        yield from export_value("blind-plan/work-hbm", entry["work_hbm_bytes"], row.hbm_total_bytes)
        yield from export_value("blind-plan/link-payload", entry["work_link_payload_bytes"], row.link_bytes)


def _project_origin_receipt(
    config: Config, request: StepRequest, step: OriginStepEvaluation,
) -> OriginReceipt:
    from mindie_agent.contracts.ir.spine import (
        EvaluationReceipt,
        FractionMetric,
        Interval,
        OpEvalMetrics,
        PhysicalBound,
    )
    from mindie_agent.sim.export.bundle import project_sealed_winner
    from mindie_agent.sim.schema.report import OriginReceipt

    bundle = project_sealed_winner(
        step.evaluated_origin,
        step.physical_plan,
        request,
        prompt_tokens=config.seq_len,
        output_tokens=OUTPUT_TOKENS,
        model_name=config.model,
    )
    if config.phase == "decode":
        bundle = replace(
            bundle,
            spec_proposals=config.proposals,
            avg_accepted_tokens=float(config.accepted + 1),
        )

    def _ratio_metric(val: float) -> FractionMetric:
        return FractionMetric(numerator=val, denominator=1.0, unit="ratio", value=val, unavailable=None)

    summary = step.evaluated_origin.summary
    step_metrics = OpEvalMetrics(
        occurrence_id="step",
        eligible_owners=(),
        supply_id="origin",
        evidence_kind="origin_receipt",
        window=Interval(begin_ns=0, end_ns=max(1, bundle.step_span_ns)),
        duration_ns=bundle.step_span_ns,
        exposed_ns=bundle.step_span_ns,
        hidden_ns=0,
        useful_cube_ops=0,
        issued_cube_ops=0,
        useful_vector_ops=0,
        issued_vector_ops=0,
        hbm_read_bytes=0,
        hbm_write_bytes=0,
        cube_mfu=_ratio_metric(summary.mfu),
        vector_util=_ratio_metric(summary.vec_mfu),
        read_mbu=_ratio_metric(summary.read_mbu),
        write_mbu=_ratio_metric(summary.write_mbu),
        total_mbu=_ratio_metric(summary.mbu),
        two_row_mbu=_ratio_metric(summary.mbu),
        directed_link_util=(),
        logical_link_payload_bytes=sum(k.link_bytes for k in step.evaluated_origin.kernels),
        cube_vector_overlap=(),
        overlap_ratio=_ratio_metric(summary.overlap_efficiency),
        bound=PhysicalBound(
            graph_sha256=bundle.graph_id,
            scope=request.scope,
            dispatch="origin",
            unavailable=None,
            lower_ns=float(bundle.step_l_star_ns),
            feasible_ns=float(bundle.step_span_ns),
            gap_ns=float(max(0, bundle.step_span_ns - bundle.step_l_star_ns)),
            headroom=0.0,
            residual_ns=0.0,
            proof_id=None,
        ),
    )
    eval_receipt = EvaluationReceipt(
        graph_sha256=bundle.graph_id,
        cohort_id=bundle.case_digest,
        occurrence_metrics=(),
        layer_metrics=(),
        phase_metrics=(),
        step_metrics=step_metrics,
        memory_peaks=(),
        service=None,
        bench_case_ids=(),
    )
    return OriginReceipt(
        evaluation=Slot.of(eval_receipt),
        bundle=bundle,
        resident_memory=EMPTY_SLOT,
        occurrence_work=(),
    )


def check_exports(config: Config, case: Case, request: StepRequest, origin: OriginReceipt,
                  memory: ResidentMemoryLedger, out: Path) -> Iterator[Violation]:
    from mindie_agent.sim.export import (
        build_bench_plans_by_sku,
        export_comparison_xlsx,
        export_msprof_trace,
        export_operator_matrix,
    )
    from mindie_agent.sim.export.html_report import export_html_workbench
    from mindie_agent.sim.export.matrix_writer import prepare_operator_matrix
    from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx
    from mindie_agent.sim.reporting import prepare_blind_plan, prepare_msprof_trace

    bundle = origin.bundle
    evaluation = slot_value(origin.evaluation)
    if evaluation is None:
        yield Violation("3", "missing-origin-evaluation", "Origin returned no evaluation receipt")
        return
    yield from export_value("origin/graph-id", bundle.graph_id, evaluation.graph_sha256)
    yield from export_value("origin/span-ns", bundle.step_span_ns, evaluation.step_metrics.duration_ns)
    yield from export_value("origin/span-us", bundle.step_span_us, evaluation.step_metrics.duration_ns / 1000)
    workbook, brief = out / "report.xlsx", out / "agent_brief.json"
    trace, matrix_path = out / "trace_view.json", out / "matrix"
    xlsx_proj = prepare_comparison_xlsx(
        bundle, artifact_names={"xlsx": workbook.name, "agent_brief": brief.name}, lang="en",
    )
    trace_proj = prepare_msprof_trace(bundle)
    with cProfile.Profile() as profiler:
        xlsx = export_comparison_xlsx(xlsx_proj, workbook, agent_brief_path=brief, lang="en")
        trace_summary = export_msprof_trace(trace_proj, trace)
        report = export_html_workbench(bundle, out / "report.html")
    peak = bundle.memory_ledger.max_stage_hbm_bytes
    step_ms, xlsx_peak = xlsx_values(workbook)
    yield from export_value("xlsx/step-ms", step_ms, bundle.step_span_ns / 1_000_000)
    yield from export_value("xlsx/graph-id", xlsx.graph_id, evaluation.graph_sha256)
    yield from export_value("xlsx/peak-bytes", xlsx_peak, peak)
    document = json.loads(brief.read_bytes())
    yield from export_value("agent-brief/schema", document["schema"], "mindie-sim.agent-brief/2")
    yield from export_value("agent-brief/step-ns", document["kpis"]["step_span_ns"], bundle.step_span_ns)
    yield from export_value("agent-brief/origin-digest", document["origin_receipt_sha256"], bundle.origin_receipt_sha256)
    yield from export_value("agent-brief/fits-hbm", document["delivery"]["hbm_feasible"], memory.fits_hbm)
    events = json.loads(trace.read_bytes())
    yield from export_value("trace/event-count", len(events), trace_summary.total_events)
    event, = (event for event in events if event["name"] == "mindie_sim_run_metadata")
    yield from export_value("trace/step-ns", event["args"]["step_span_ns"], bundle.step_span_ns)
    yield from export_value("trace/step-us", trace_summary.step_span_us, bundle.step_span_us)
    yield from export_value("trace/graph-id", trace_summary.graph_id, evaluation.graph_sha256)
    html = report.read_text(encoding="utf-8")
    embedded = re.search(r'<script type="application/json" id="workbench-data">(.*?)</script>', html)
    if embedded is None:
        yield Violation("3", "html/missing-workbench-data", "HTML did not embed its report receipt")
    else:
        summary = json.loads(embedded[1])["summary"]
        yield from export_value("html/case-digest", summary["case_sha256"], bundle.case_digest)
        yield from export_value("html/origin-digest", summary["origin_receipt_sha256"], bundle.origin_receipt_sha256)
        yield from export_value("html/step-ns", summary["step_span_ns"], bundle.step_span_ns)
        yield from export_value("html/fits-hbm", summary["hbm_feasible"], memory.fits_hbm)
    manifest = matrix_manifest(config, case, request, origin, memory)
    plans_by_sku = build_bench_plans_by_sku(manifest, include_fabric=False)
    blind_plans = tuple(
        (f"bench_plan_{sku}.json", prepare_blind_plan(plan_doc, manifest))
        for sku, plan_doc in sorted(plans_by_sku.items())
    )
    prepared = prepare_operator_matrix(manifest, plans=blind_plans)
    with profiler:
        matrix = export_operator_matrix(prepared, matrix_path, emit_bench_plan_dir=out / "plans")
    calls = {f"{entry.code.co_filename}:{entry.code.co_name}": entry.callcount
             for entry in profiler.getstats() if not isinstance(entry.code, str)
             and "mindie_agent" in entry.code.co_filename and (
                 entry.code.co_name in WATCHED or (entry.code.co_name == "__init__"
                 and Path(entry.code.co_filename).as_posix().endswith("/runtime/engine.py")))}
    yield from export_value("writer/recompute-calls", calls, {})
    yield from export_value("matrix/step-count", matrix.step_count, 1)
    yield from export_value("matrix/row-count", matrix.row_count, len(manifest.rows))
    plan, = matrix.bench_plan_paths
    yield from check_matrix(manifest, origin, evaluation, matrix_path, Path(plan))


# These are declared input-domain limits in compose/topology validation.
# Other ModelingErrors carry an internal invariant failure until triaged.
DOMAIN_REJECTIONS = frozenset({
    "aliased_window_compressed_rejects_int8_kv",
    "cp_exceeds_gqa_decode_domain", "cp_layer_tp_incompatible", "cp_requires_context_attention",
    "draft_structure_incompatible_for_speculative_method", "draft_structure_required_for_speculative_method",
    "kv_cache_dtype_unsupported_on_hardware", "pcp_requires_declared_query_shard_builder",
    "model_coverage_incomplete", "model_shipping_architecture_unmerged", "model_standalone_draft_unsupported",
    "model_vision_unmodeled",
    "quant_unsupported_on_hardware", "speculative_tokens_exceed_companion_limit",
    "standalone_draft_requires_target_model", "v41_replicated_cache_requires_dcp_1",
    "workload_exceeds_model_max_position_embeddings",
})
RECORDED_ERRORS = (
    ArithmeticError, AssertionError, AttributeError, ImportError, LookupError, OSError,
    RuntimeError, StopIteration, TypeError, ValueError, BadZipFile, ElementTree.ParseError,
)


@dataclass(frozen=True, slots=True)
class Assessment:
    violations: tuple[Violation, ...]
    checked: tuple[str, ...]
    rejection: str = ""
    incomplete: tuple[Incomplete, ...] = ()
    crashed: bool = False
    rejection_detail: str = ""
    serving_checked: tuple[str, ...] = ()


def assess(config: Config, export: bool = False, out: Path | None = None) -> Assessment:
    violations: list[Violation] = []
    checked: list[str] = []
    incomplete: list[Incomplete] = []
    serving_checked: list[str] = []
    stage = "pair-2"
    try:
        for pair, check in zip(SERVING_PAIRS, (check_pd_pair, check_sparse_pair, check_speculative_pair), strict=True):
            stage = pair.pair_id
            violations.extend(check(config))
            serving_checked.append(stage)
        serving_checked.append(SERVING_MATH_LAW.law_id)
        stage = "lower/evaluate"
        case, request, step = config.evaluate_step()
        if isinstance(step, OriginStepEvaluation):
            stage = "6"
            violations.extend(check_subgraph_conservation(step.physical_plan, step.evaluated_origin))
            checked.append(stage)
            stage = "7"
            violations.extend(check_comm_group_algebra(case.runtime.parallel.rank_lattice, step.physical_plan))
            checked.append(stage)
            stage = "8"
            violations.extend(check_zero_leak(step.physical_plan, step.evaluated_origin))
            if config.proposals > 0:
                pmf = tuple(float(i == config.accepted) for i in range(config.proposals + 1))
                violations.extend(check_spec_bounds(SpeculativeSpec(config.proposals, accepted_distribution=Slot.of(pmf))))
            violations.extend(check_spec_bounds(SpeculativeSpec(2, accepted_distribution=Slot.of((0.0, 5e-9, 1.0)))))
            checked.append(stage)
            stage = SERVING_MATH_LAW.law_id
            wall = step.evaluated_origin.summary.obs_wall
            if wall.present:
                violations.extend(check_host_wall(wall.value))
            else:
                violations.append(Violation(stage, "missing-origin-wall-timing", "Origin omitted host wall timing"))
            stage = "pair-4"
            violations.extend(check_speculative_cycle(config, step.evaluated_origin.summary))
        else:
            violations.append(Violation("internal", "missing-origin-step", type(step).__name__))
        if config.is_dp_check:
            stage = "4"
            for finding in check_dp(config, case, step):
                if isinstance(finding, Incomplete):
                    incomplete.append(finding)
                else:
                    violations.append(finding)
            if not incomplete:
                checked.append(stage)
        if not config.is_a5 or "mxfp" in config.quant:
            stage = "5"
            violations.extend(check_precision(config, step))
            checked.append(stage)
        stage = "origin"
        origin = _project_origin_receipt(config, request, step)
        stage = "1"
        violations.extend(check_timing(origin, step))
        checked.append(stage)
        if config.phase == "decode" and (
            origin.bundle.spec_proposals != config.proposals or not math.isclose(
                origin.bundle.avg_accepted_tokens, config.accepted + 1, rel_tol=0, abs_tol=1e-12,
            )
        ):
            violations.append(Violation("internal", "speculative-geometry", f"Origin recorded "
                                        f"{origin.bundle.spec_proposals} proposals and "
                                        f"{origin.bundle.avg_accepted_tokens} committed tokens"))
        stage = "2"
        memory = resident_memory(step)
        violations.extend(check_memory(origin, memory))
        checked.append(stage)
        if export:
            stage = "3"
            with tempfile.TemporaryDirectory(prefix="sim-fuzz-") if out is None else nullcontext(out) as directory:
                violations.extend(check_exports(config, case, request, origin, memory, Path(directory)))
            checked.append(stage)
    except RECORDED_ERRORS as exc:
        code = str(exc).partition(":")[0]
        if stage in {"compose", "lower/evaluate", "origin"} and (
            isinstance(exc, UnmodeledCapabilityError)
            or isinstance(exc, ModelingError) and code in DOMAIN_REJECTIONS
        ):
            return Assessment(
                tuple(violations), tuple(checked), code, tuple(incomplete), rejection_detail=str(exc),
                serving_checked=tuple(serving_checked),
            )
        frames = traceback.extract_tb(exc.__traceback__)
        frame = next((f for f in reversed(frames) if "mindie_agent" in Path(f.filename).parts), frames[-1])
        root = f"{stage}/{type(exc).__name__}/{Path(frame.filename).name}:{frame.name}:{frame.lineno}"
        if isinstance(exc, ModelingError) and re.fullmatch(r"[a-z][a-z0-9_]*", code):
            root += f"/{code}"
        law = stage if stage in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "pair-2", "pair-3", "pair-4"} else "internal"
        if isinstance(exc, ModelingError) and stage == "lower/evaluate":
            if code == "subgraph_conservation_violation":
                law = "6"
                root += "/" + str(exc).split(":", 2)[1]
            elif code == "disabled_feature_leak":
                law = "8"
        detail = traceback.format_exc() if law in {"6", "7", "8"} else f"{frame.line}\n{exc}"
        violations.append(Violation(law, root, detail))
        return Assessment(tuple(violations), tuple(checked), incomplete=tuple(incomplete), crashed=True,
                          serving_checked=tuple(serving_checked))
    unique = {(item.law_id, item.root_signature): item for item in reversed(violations)}
    return Assessment(tuple(reversed(unique.values())), tuple(checked), incomplete=tuple(incomplete),
                      serving_checked=tuple(serving_checked))


def reductions(config: Config, law: str, *, joint_first: bool = True) -> Iterator[Config]:
    # First try the smallest joint geometry because PP, CP and EP constrain
    # reductions on the individual axes.
    min_dp = 2 if law == "4" else 1
    joint = replace(config, layers=1, batch=min_dp, seq_len=min(MIN_SEQ, config.seq_len), tp=1, dp=min_dp,
                    ep=1, pp=1, pcp=1, dcp=1, sp=False)
    if joint_first:
        yield joint
    if config.layers > 1:
        yield replace(config, layers=1, pp=1)
    layer_moves = {config.pp, (config.layers // (2 * config.pp)) * config.pp}
    batch_moves = {config.dp, config.dp * (config.local_batch // 2)}
    if law == "pair-1":
        layer_moves.add(config.layers - config.pp)
        batch_moves.add(config.batch - config.dp)
    for layers in sorted(layer_moves):
        if config.pp <= layers < config.layers:
            yield replace(config, layers=layers)
    for batch in sorted(batch_moves):
        if config.dp <= batch < config.batch:
            yield replace(config, batch=batch)
    for seq in sorted({MIN_SEQ, config.seq_len // 2}):
        if MIN_SEQ <= seq < config.seq_len:
            yield replace(config, seq_len=seq)
    def widths(current: int, minimum: int = 1) -> Iterator[int]:
        if law == "pair-1":
            yield from (width for width in range(minimum, current) if current % width == 0)
        elif current > minimum:
            yield minimum

    yield from (replace(config, ep=width) for width in widths(config.ep))
    yield from (replace(config, dcp=width) for width in widths(config.dcp))
    yield from (replace(config, pcp=width) for width in widths(config.pcp))
    yield from (replace(config, pp=width) for width in widths(config.pp))
    yield from (replace(config, tp=width) for width in widths(config.tp))
    yield from (replace(config, dp=width, batch=width * config.local_batch) for width in widths(config.dp, min_dp))
    if config.sp:
        yield replace(config, sp=False)
    if not joint_first:
        yield joint


def valid_reduction(config: Config) -> bool:
    model = load_model(config.model)
    plans = model.layer_plans[:config.layers]
    experts = [p.num_experts for p in plans if p.ffn == "moe"]
    return (
        config.layers % config.pp == config.batch % config.dp == 0
        and (config.dp * config.tp) % config.ep == 0
        and (config.ep == 1 or bool(experts) and all(n % config.ep == 0 for n in experts))
        and config.dcp in legal_dcp_values(model, tp=config.tp, pcp=config.pcp)
        and (not config.sp or config.pp == 1 and config.tp > 1 and config.ep % config.tp == 0)
        and (not config.proposals or native_spec_method(config) == config.spec_method)
    )


def minimize(config: Config, violation: Violation, export: bool) -> Config:
    key = (violation.law_id, violation.root_signature)
    visited = {config}
    while True:
        for smaller in reductions(config, violation.law_id):
            if smaller in visited or not valid_reduction(smaller):
                continue
            visited.add(smaller)
            result = assess(smaller, export)
            if not result.rejection and any((v.law_id, v.root_signature) == key for v in result.violations):
                config = smaller
                break
        else:
            return config


def reproducer(config: Config, violation: Violation, export: bool) -> str:
    return (
        "# Run from the checkout root with Python 3.11 or newer.\n"
        "import sys\nfrom pathlib import Path\n\n"
        "sys.path.insert(0, str(Path.cwd()))\n"
        "from scripts.ci.fuzz_sim_conservation import Config, assess\n\n"
        f"config = {config!r}\n"
        f"result = assess(config, export={export!r})\n"
        f"key = {(violation.law_id, violation.root_signature)!r}\n"
        "match = [v for v in result.violations if (v.law_id, v.root_signature) == key]\n"
        "assert match, result\n"
        "print(match[0].detail)\n"
    )


def init_worker() -> None:
    faulthandler.enable()


def assess_job(job: tuple[Config, bool]) -> Assessment:
    return assess(*job)


def isolate_crash_job(job: tuple[Config, bool]) -> Assessment:
    config, export = job
    code = (
        "import faulthandler, json; faulthandler.enable(); "
        "from dataclasses import asdict; "
        "from scripts.ci.fuzz_sim_conservation import Config, assess; "
        f"r = assess(Config(**{asdict(config)!r}), export={export!r}); "
        "print('__FUZZ_OK__' + json.dumps(asdict(r)))"
    )
    proc = run_owned(ProcessSpec(
        (sys.executable, "-c", code), Deadline.from_timeout(30), cwd=Path(__file__).resolve().parents[2],
    ))
    if proc.timed_out:
        return Assessment((Violation("internal", "worker-timeout-30s", f"Timed out on {config}"),), (), crashed=True)
    if proc.exit_code == 0:
        for line in reversed(proc.stdout.decode(errors="replace").splitlines()):
            if line.startswith("__FUZZ_OK__"):
                payload = json.loads(line.removeprefix("__FUZZ_OK__"))
                return Assessment(
                    tuple(Violation(**item) for item in payload["violations"]),
                    tuple(payload["checked"]), payload["rejection"],
                    tuple(Incomplete(**item) for item in payload["incomplete"]), payload["crashed"],
                    payload["rejection_detail"],
                )
    code_or_signal = proc.exit_code
    sig = f"sig{-code_or_signal}" if code_or_signal is not None and code_or_signal < 0 else f"rc{code_or_signal}"
    detail = (proc.stderr or proc.stdout).decode(errors="replace").strip()[-1200:] or f"worker exited with {sig}"
    return Assessment((Violation("internal", f"native-crash/{sig}", detail),), (), crashed=True)


def run_batch(jobs: list[tuple[Config, bool]], workers: int,
              pool: ProcessPoolExecutor | None) -> tuple[list[Assessment], ProcessPoolExecutor | None, bool]:
    if pool is None:
        return [assess_job(job) for job in jobs], None, False
    try:
        return list(pool.map(assess_job, jobs, chunksize=1)), pool, False
    except BrokenProcessPool:
        pool.shutdown(wait=False, cancel_futures=True)
        mp_ctx = multiprocessing.get_context("spawn")
        fresh = ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_ctx,
            max_tasks_per_child=128, initializer=init_worker,
        )
        return [isolate_crash_job(job) for job in jobs], fresh, True


def minimize_job(job: tuple[Config, Violation, bool, int]) -> dict:
    config, violation, export, occurrences = job
    if violation.root_signature.startswith(("native-crash/", "worker-timeout-")):
        use_export = export
        smaller = config
    else:
        # Preserve the writer path for failures originating after prepare_origin_reports.
        use_export = export and violation.law_id in {"3", "internal"}
        smaller = minimize(config, violation, use_export)
    return {**asdict(violation), "occurrences": occurrences, "original_config": asdict(config),
            "minimized_config": asdict(smaller), "reproducer": reproducer(smaller, violation, use_export)}


_EvaluatedCell = tuple[Config, bool, Assessment]


def sweep(
    count: int, seed: int, workers: int, export_sample: int, *, mandatory_configs: tuple[Config, ...] | None = None,
) -> dict:
    start = perf_counter()
    mandatory = (mandatory_grid(seed) if mandatory_configs is None else mandatory_configs)[:count]
    source = candidates(seed)
    seen = set(mandatory)
    results: list[_EvaluatedCell] = []
    rejected: Counter[str] = Counter()
    unique: dict[tuple[str, str], tuple[Config, Violation, bool]] = {}
    occurrences: Counter[tuple[str, str]] = Counter()
    selected = 0
    next_log = 1000
    draws = 0
    broken_batches: list[list[dict[str, object]]] = []
    mp_ctx = multiprocessing.get_context("spawn")
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx,
                                max_tasks_per_child=128, initializer=init_worker)
            if workers > 1 else None)
    try:
        while len(results) < count:
            first = len(results)
            remaining = count - first
            pending_export = export_sample - selected
            batch_size = min(remaining, workers * 8, pending_export if pending_export else remaining)
            mandatory_batch = mandatory[first:first + batch_size]
            if mandatory_batch:
                batch = list(mandatory_batch)
            else:
                batch = []
                while len(batch) < batch_size and draws < 5 * count:
                    candidate = next(source)
                    draws += 1
                    if candidate not in seen:
                        seen.add(candidate)
                        batch.append(candidate)
            if not batch:
                break
            jobs = [(config, pending_export > 0 and not config.expected_rejection) for config in batch]
            checks, pool, pool_broken = run_batch(jobs, workers, pool)
            if pool_broken:
                broken_batches.append([asdict(config) for config in batch])
            for (config, export), result in zip(jobs, checks, strict=True):
                if result.rejection:
                    rejected[result.rejection] += 1
                    if not mandatory_batch and not result.violations:
                        continue
                selected += int(export)
                results.append((config, export, result))
                for key, violation in {(v.law_id, v.root_signature): v for v in result.violations}.items():
                    occurrences[key] += 1
                    unique.setdefault(key, (config, violation, export))
            if len(results) >= next_log:
                print(f"[fuzz] {len(results)}/{count} evaluated ({perf_counter() - start:.1f}s, "
                      f"unique_violations={len(unique)})", file=sys.stderr, flush=True)
                next_log += 1000
        evaluated_seconds = perf_counter() - start
        minimizations = [(*unique[key], occurrences[key]) for key in sorted(unique)]
        minimized = list(pool.map(minimize_job, minimizations) if pool else map(minimize_job, minimizations))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    pair_config = Config("kimi-k3", "Ascend910_9362", layers=2, batch=2, tp=2, ep=2)
    pair = evaluate_pair(pair_config, pair_config)
    witnesses = tuple(shrink_pair_failure(pair_config, pair_config, finding) for finding in pair.violations)
    return report_data(count, seed, workers, export_sample, results, len(mandatory), rejected, minimized,
                       evaluated_seconds, perf_counter() - start, broken_batches, pair, witnesses)


def cell_status(
    config: Config, result: Assessment,
) -> Literal["CRASHED", "REJECTED", "FAIL", "INCOMPLETE", "PASS", "EXPECTED_REJECTION", "UNEXPECTED_ADMISSION"]:
    if result.crashed:
        return "CRASHED"
    if result.violations:
        return "FAIL"
    if config.expected_rejection:
        if not result.rejection:
            return "UNEXPECTED_ADMISSION"
        if result.rejection_detail == config.expected_rejection and not result.checked and not result.incomplete:
            return "EXPECTED_REJECTION"
    if result.rejection:
        return "REJECTED"
    if result.incomplete:
        return "INCOMPLETE"
    return "PASS"


def report_data(count: int, seed: int, workers: int, export_sample: int,
                results: list[_EvaluatedCell], mandatory_count: int, rejected: Counter[str],
                minimized: list[dict], evaluated: float, elapsed: float,
                broken_batches: list[list[dict[str, object]]], pair: PairResult,
                witnesses: tuple[MathFuzzWitness, ...]) -> dict:
    configs = [config for config, _, _ in results]
    exports = [config for config, export, _ in results if export]
    checked = Counter(law for _, _, result in results for law in result.checked)
    failed = Counter(law for _, _, result in results for law in {v.law_id for v in result.violations})
    checked["pair-1"] = int(pair.delta is not None)
    failed["pair-1"] = int(bool(pair.violations))
    law_ids = ("1", "2", "3", "4", "5")
    math_ids = (*(law.law_id for law in MATH_FUZZ_LAWS), "pair-1")
    serving_ids = (SERVING_MATH_LAW.law_id, *(pair.pair_id for pair in SERVING_PAIRS))
    serving_checks = Counter(law for _, _, result in results for law in result.serving_checked)
    models = sorted({c.model for c in configs})
    skus = sorted({c.sku for c in configs})
    mandatory_cells = [
        {"config": asdict(config), "export": export, "status": cell_status(config, result),
         "checked": result.checked, "serving_checked": result.serving_checked,
         "rejection": result.rejection, "rejection_detail": result.rejection_detail,
         "violations": [asdict(v) for v in result.violations], "incomplete": [asdict(v) for v in result.incomplete]}
        for config, export, result in results[:mandatory_count]
    ]
    return {
        "seed": seed, "workers": workers, "requested_configs": count, "total_configs_evaluated": len(configs),
        "origin_checks_completed": checked["1"], "unique_models": len(models), "registered_models": len(MODELS),
        "models_covered": models, "models_missing": sorted(set(MODELS) - set(models)),
        "skus_covered": skus, "skus_missing": sorted(set(SKUS) - set(skus)),
        "quant_breakdown": dict(Counter(c.quant for c in configs)),
        "spec_breakdown": dict(Counter(c.spec_label for c in configs)),
        "spec_methods": dict(Counter(c.spec_method for c in configs)),
        "phase_breakdown": dict(Counter(c.phase for c in configs)),
        "topologies": dict(Counter(f"dp{c.dp}-tp{c.tp}-ep{c.ep}-pp{c.pp}-pcp{c.pcp}-dcp{c.dcp}-sp{int(c.sp)}"
                                   for c in configs)),
        "batch_range": [min((c.batch for c in configs), default=0), max((c.batch for c in configs), default=0)],
        "sequence_range": [min((c.seq_len for c in configs), default=0), max((c.seq_len for c in configs), default=0)],
        "exports_requested": export_sample, "exports_selected": len(exports),
        "export_skus": sorted({c.sku for c in exports}), "export_models": sorted({c.model for c in exports}),
        "export_spec_breakdown": dict(Counter(c.spec_label for c in exports)),
        "evaluation_seconds": round(evaluated, 6), "runtime_seconds": round(elapsed, 6),
        "checks_by_law": {law: checked[law] for law in law_ids},
        "violations_by_law": {law: failed[law] for law in (*law_ids, "internal")},
        "math_witness_schema": MATH_FUZZ_WITNESS_SCHEMA,
        "math_checks_by_law": {law: checked[law] for law in math_ids},
        "math_violations_by_law": {law: failed[law] for law in math_ids},
        "serving_checks_by_law": {law: serving_checks[law] for law in serving_ids},
        "serving_violations_by_law": {law: failed[law] for law in serving_ids},
        "pair_checks": checked["pair-1"],
        "pair_delta": asdict(pair.delta) if pair.delta is not None else None,
        "pair_violations": [asdict(witness) for witness in witnesses],
        "domain_rejections": dict(rejected), "violations": minimized,
        "crashes": sum(result.crashed for _, _, result in results) + len(broken_batches),
        "worker_crash_batches": broken_batches,
        "incomplete": [{"config": asdict(config), **asdict(finding)}
                       for config, _, result in results for finding in result.incomplete],
        "mandatory_cells": mandatory_cells,
        "mandatory_failures": sum(
            cell["status"] in {"CRASHED", "REJECTED", "FAIL", "UNEXPECTED_ADMISSION"} for cell in mandatory_cells
        ),
    }


def markdown(report: dict) -> str:
    lines = [
        "# Sim metamorphic and conservation sweep", "",
        f"Evaluated **{report['total_configs_evaluated']:,}/{report['requested_configs']:,}** configurations "
        f"in **{report['runtime_seconds']:.2f}s** with seed `{report['seed']}` and {report['workers']} workers.",
        f"Covered **{report['unique_models']}/{report['registered_models']}** catalog models and "
        f"**{len(report['skus_covered'])}/{len(SKUS)}** Ascend SKUs.",
        f"Quantization counts `{report['quant_breakdown']}` and speculative widths `{report['spec_breakdown']}`.",
        f"Selected **{report['exports_selected']}/{report['exports_requested']}** export samples.",
        f"Domain rejections `{report['domain_rejections']}`. "
        f"Mandatory failures {report['mandatory_failures']}. Crashes {report['crashes']}. "
        f"Incomplete findings {len(report['incomplete'])}.", "",
        "| Law | Completed checks | Configs with violations |", "| --- | ---: | ---: |",
    ]
    checks = {**report["checks_by_law"], **report["math_checks_by_law"], **report["serving_checks_by_law"]}
    failures = {**report["violations_by_law"], **report["math_violations_by_law"], **report["serving_violations_by_law"]}
    for law, violations in failures.items():
        completed = "—" if law == "internal" else checks[law]
        lines.append(f"| {law} | {completed} | {violations} |")
    for cell in report["mandatory_cells"]:
        if cell["status"] not in {"PASS", "EXPECTED_REJECTION"}:
            lines.append(f"- Mandatory cell {cell['status']} {cell['config']}. {cell['rejection_detail']}")
    if report["violations"]:
        lines.extend(("", "## Minimized reproducers for `flywheel-ea98d63a`", ""))
        for item in report["violations"]:
            lines.extend((f"### Law {item['law_id']} · `{item['root_signature']}`", "",
                          f"{item['occurrences']} configs. {item['detail']}", "",
                          "```python", item["reproducer"].rstrip(), "```", ""))
    for witness in report["pair_violations"]:
        finding = witness["violation"]
        lines.extend(("", f"### {finding['pair_id']} · `{finding['root_signature']}`", "",
                      finding["detail"], "", "```python", witness["reproducer"].rstrip(), "```", ""))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--export-sample", type=int, help=f"sample size (default: up to {DEFAULT_EXPORT_SAMPLE})")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--witness-out", type=Path, help="JSON violations, incomplete evidence and failed mandatory cells")
    args = parser.parse_args(argv)
    if args.export_sample is None:
        args.export_sample = min(DEFAULT_EXPORT_SAMPLE, args.count)
    if args.count < 1 or args.workers < 1 or not 0 <= args.export_sample <= args.count:
        parser.error("require positive count and workers and 0 <= export-sample <= count")
    outputs = [path for path in (args.json_out, args.md_out, args.witness_out) if path is not None]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("report outputs must be different files")
    report = sweep(args.count, args.seed, args.workers, args.export_sample)
    write_json(args.json_out, report)
    if args.witness_out is not None:
        write_json(args.witness_out, {
            **({"math_witness": {"schema": MATH_FUZZ_WITNESS_SCHEMA,
                                 "pair_violations": report["pair_violations"]}} if report["pair_violations"] else {}),
            "seed": args.seed, "crashes": report["crashes"], "violations": report["violations"],
            "worker_crash_batches": report["worker_crash_batches"],
            "incomplete": report["incomplete"],
            "mandatory_cells": [
                cell for cell in report["mandatory_cells"] if cell["status"] not in {"PASS", "EXPECTED_REJECTION"}
            ],
        })
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown(report), encoding="utf-8")
    missing = args.count >= DEFAULT_COUNT and (report["models_missing"] or report["skus_missing"])
    return int(bool(report["violations"] or report["pair_violations"] or report["crashes"]
                    or report["mandatory_failures"] or missing
                    or any(checked != args.count for checked in report["serving_checks_by_law"].values())
                    or report["total_configs_evaluated"] != args.count
                    or report["exports_selected"] != args.export_sample))


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
