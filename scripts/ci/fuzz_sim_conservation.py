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
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

# Support both `python -m scripts.ci.fuzz_sim_conservation` and direct execution.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.backends.ascend_channels import default_ranks_per_node
from mindie_agent.sim.catalog.context_parallel import legal_dcp_values
from mindie_agent.sim.compose.inputs import infer_workload_domain
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, load_model
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.capacity.ledger import ResidentMemoryReceipt
    from mindie_agent.sim.schema.bench_matrix import OperatorMatrixManifest
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.report import OriginReceipt
    from mindie_agent.sim.schema.step import StepEvaluation, StepRequest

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
    phase: Literal["prefill", "decode"] = "decode"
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

    def compose(self) -> tuple[Case, StepRequest]:
        from mindie_agent.sim import api
        from mindie_agent.sim.schema.step import StepRequest

        case = api.compose_case(self.model, self.sku, options={
            "tp": self.tp, "dp": self.dp, "ep": self.ep, "pp": self.pp,
            "pcp": self.pcp, "dcp": self.dcp, "sp": self.sp, "num_devices": self.world_size,
            "quant": "bf16" if self.quant == "c8" else self.quant,
            "kv_cache_dtype": "c8" if self.quant == "c8" else None,
            "layers": self.layers, "prompt_tokens": self.seq_len,
            "output_tokens": OUTPUT_TOKENS, "concurrency": self.local_batch,
            "mtp_proposal_tokens": self.proposals, "mtp_acceptance_length": self.accepted + 1,
            "spec_method": self.spec_method,
        })
        prefill = self.phase == "prefill"
        request = StepRequest(
            self.phase, tokens=self.seq_len if prefill else self.proposals + 1,
            context=0 if prefill else self.seq_len,
            sequences=(self.local_batch,) * self.dp, scope="model",
        )
        return case, request


# Front-load the export strata and all three TP=1 data-parallel widths.
ANCHORS = (
    Config("qwen3-32b", "Ascend910B4-1", batch=6, dp=2),
    Config("qwen3-32b", "Ascend910_9362", "prefill", "w8a8", batch=8, dp=4),
    Config("qwen3-32b", "Ascend950DT_9582", quant="w8a8_mxfp8", batch=8, dp=8),
    Config("qwen3-30b-a3b", "Ascend910B2", quant="w4a8", tp=2, ep=2, sp=True),
    Config("deepseek-v3", "Ascend910_9362", quant="c8", layers=4, tp=2),
    Config("deepseek-v3.2", "Ascend910_9382", layers=4, tp=2, dcp=2),
    Config("qwen3.5-35b-a3b", "Ascend950DT_9582", quant="w4a4_mxfp4", layers=4,
           spec_method="mtp", proposals=3, accepted=2),
    Config("minimax-m3.1-flash", "Ascend950DT_9582", quant="w8a8_mxfp8", layers=2, tp=4,
           spec_method="dspark", proposals=7, accepted=4),
    Config("kimi-k3", "Ascend950DT_9582", layers=2, tp=2),
    Config("qwen3-32b", "Ascend910B3", "prefill", layers=2, pp=2, pcp=2),
)


@cache
def layer_choices(model_id: str) -> tuple[int, ...]:
    model = load_model(model_id)
    first = {}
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
    aux = model.auxiliary
    if aux and aux.standalone_draft:
        return "none"
    if aux:
        if (config.is_a5 and aux.dspark and not aux.dspark.is_synthetic
                and aux.dspark.num_heads % config.tp == 0):
            return "dspark"
        if aux.mtp and not aux.mtp.is_synthetic and aux.mtp.kind == "mtp":
            return "mtp" if aux.mtp.num_heads % config.tp == 0 else "none"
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


def sample_workload(rng: random.Random, model: object, config: Config) -> tuple[int, int]:
    """Sample realistic serving (batch, seq_len) spanning 1..128 x 128..32768 without O(B*S^2) blowup."""
    model_limit = int(dict(model.catalog_facts).get("max_position_embeddings") or
                      dict(model.metadata).get("max_position_embeddings") or 32768 + OUTPUT_TOKENS)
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


def candidates(seed: int) -> Iterator[Config]:
    rng = random.Random(seed)
    models, skus = list(MODELS), list(SKUS)
    rng.shuffle(models)
    rng.shuffle(skus)
    yield from ANCHORS
    for index, model_id in enumerate(models):
        # Baselines reserve coverage before drawing cross-model topology variations.
        model = load_model(model_id)
        sku = skus[index % len(skus)]
        if infer_workload_domain(model) == "diffusion":
            sku = next(s for s in skus if s.startswith("Ascend950"))
        yield Config(model_id, sku, seq_len=rng.randrange(MIN_SEQ, 513, 16))
    for sku in skus:
        yield Config("qwen3-32b", sku, seq_len=rng.randrange(544, 769, 16))
    while True:
        for index, model_id in enumerate(models):
            model = load_model(model_id)
            sku = skus[index % len(skus)]
            phase = rng.choice(("prefill", "decode"))
            if infer_workload_domain(model) == "diffusion":
                yield Config(model_id, "Ascend950DT_9582", layers=rng.choice((1, 2)),
                             batch=rng.randint(1, 4), seq_len=rng.randrange(MIN_SEQ, 2049))
                continue
            quants = MX_QUANTS if sku.startswith("Ascend950") else INT_QUANTS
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
class Violation:
    law_id: str
    root_signature: str
    detail: str


def check_timing(origin: OriginReceipt) -> Iterator[Violation]:
    bundle = origin.bundle
    if not (math.isfinite(bundle.step_span_ns) and 0 <= bundle.step_l_star_ns <= bundle.step_span_ns
            and bundle.step_span_ns > 0 and bundle.idle_or_wait_ns >= 0):
        yield Violation("1", "step-bound", f"floor={bundle.step_l_star_ns} ns, step={bundle.step_span_ns} ns, "
                        f"idle={bundle.idle_or_wait_ns} ns")
    for row in bundle.operators:
        if not (math.isfinite(row.dur_us) and row.dur_us >= 0 and 0 <= row.l_star_lean_us <= row.dur_us + 1e-6):
            yield Violation("1", f"operator-bound/{row.family}/{row.recipe}",
                            f"{row.op_id}: floor={row.l_star_lean_us} µs, predicted={row.dur_us} µs")


def resident_memory(case: Case, origin: OriginReceipt) -> ResidentMemoryReceipt:
    from mindie_agent.sim.prediction.capacity import Memory
    from mindie_agent.sim.prediction.capacity.residency import resolve_ledger_workspace_tokens

    if origin.resident_memory is not None:
        return origin.resident_memory
    # Shipping Origin exposes the workbook ledger. Read the underlying capacity
    # receipt for the same geometry and compare the two projections in bytes.
    ledger = origin.bundle.memory_ledger
    workspace = resolve_ledger_workspace_tokens(
        case, phase=ledger.phase, resolved_seq=ledger.seq_len, resolved_conc=ledger.concurrency,
    )
    memory = Memory(case, workspace_tokens=workspace)
    return memory.cache_ledger_projection(
        scenario=case.model.name, phase=ledger.phase, sequence_tokens=ledger.seq_len,
        batch_per_dp=ledger.concurrency, vision_accounting=memory.vision_accounting,
    ).receipt


def check_memory(origin: OriginReceipt, receipt: ResidentMemoryReceipt) -> Iterator[Violation]:
    ledger = origin.bundle.memory_ledger
    if not receipt.dies or len(ledger.stage_budgets) != ledger.pp:
        yield Violation("2", "missing-stage-or-die", f"{len(receipt.dies)} dies, {len(ledger.stage_budgets)} stages")
        return
    for die in receipt.dies:
        terms = (die.checkpoint_weight_bytes, die.prepared_weight_bytes, die.vision_weight_bytes,
                 die.kv_cache_allocated_bytes, die.index_cache_allocated_bytes, die.recurrent_state_bytes,
                 die.draft_cache_bytes, die.workspace_bytes, die.reserve_bytes, die.staging_bytes,
                 die.dynamic_grant_bytes)
        # The component counters describe live residency. The peak carries any
        # historical high-water mark in excess of that live allocation.
        if min(terms) < 0 or sum(terms) != die.simultaneous_live_hbm_bytes:
            yield Violation("2", "die-live-components", f"die {die.die_id}: {terms} != {die.simultaneous_live_hbm_bytes}")
        if die.simultaneous_live_hbm_bytes > die.simultaneous_peak_hbm_bytes:
            yield Violation("2", "die-live-exceeds-peak", f"die {die.die_id}: {die.simultaneous_live_hbm_bytes} > "
                            f"{die.simultaneous_peak_hbm_bytes}")
    for stage in ledger.stage_budgets:
        terms = (stage.weight_payload_bytes, stage.weight_scale_aux_bytes, stage.engram_ple_hbm_bytes,
                 stage.cache_bytes, stage.workspace_peak_bytes, stage.reserve_bytes)
        if not all(term >= 0 and math.isfinite(term) and term == int(term) for term in terms) or sum(terms) != stage.total_hbm_bytes:
            yield Violation("2", "stage-peak-components", f"stage {stage.stage}: {terms} != {stage.total_hbm_bytes}")
        die = max((d for d in receipt.dies if d.stage == stage.stage),
                  key=lambda d: (d.simultaneous_peak_hbm_bytes, d.simultaneous_live_hbm_bytes))
        peak = die.simultaneous_peak_hbm_bytes
        expected = (die.checkpoint_weight_bytes + die.prepared_weight_bytes + die.vision_weight_bytes,
                    die.kv_cache_allocated_bytes + die.index_cache_allocated_bytes + die.recurrent_state_bytes
                    + die.draft_cache_bytes, die.workspace_bytes,
                    die.reserve_bytes + die.staging_bytes + die.dynamic_grant_bytes
                    + peak - die.simultaneous_live_hbm_bytes)
        projected = (sum(terms[:3]), *terms[3:])
        if projected != expected:
            yield Violation("2", "stage-component-origin-parity", f"stage {stage.stage}: {projected} != {expected}")
        if stage.total_hbm_bytes != peak:
            yield Violation("2", "stage-peak-origin-parity", f"stage {stage.stage}: {stage.total_hbm_bytes} != {peak}")
    if ledger.max_stage_hbm_bytes != receipt.peak_die_hbm_bytes:
        yield Violation("2", "peak-origin-parity", f"{ledger.max_stage_hbm_bytes} != {receipt.peak_die_hbm_bytes}")


def check_dp(config: Config, case: Case, step: StepEvaluation) -> Iterator[Violation]:
    from mindie_agent.sim.prediction.execution.dispatch import cohorts

    dense_gqa = all(plan.ffn == "dense" and plan.attention == "gqa"
                    for plan in case.model.layer_plans)
    checked = set()
    for row in step.operators:
        op = row.op_spec
        if op is None:
            continue
        collective = op.sharding.collective.value_or(row.family).lower().replace("_", "")
        group_axis = op.sharding.group_axis
        if (collective.startswith("allreduce") and (dense_gqa or "attn" in op.op_id or "attention" in op.recipe)
                or group_axis.present and group_axis.value.value == "tp" and op.link_bytes > 0):
            yield Violation("4", f"tp-collective/{row.family}/{op.recipe}", str(row.occurrence))
        geometry = op.execution.attention.attention_contract
        if dense_gqa and geometry.present and geometry.value.geometry.sequences:
            checked.add(row.occurrence.replica)
            local = sum(query > 0 for query, _ in geometry.value.geometry.sequences)
            if local != config.local_batch:
                yield Violation("4", "rank-local-batch", f"{row.occurrence}: {local} != {config.local_batch}")
    # A fixed-step evaluation lowers the primary dispatch cohort. Independent
    # replicas have the same input tuple and share its rank-local geometry.
    primary = set(cohorts(case.runtime.parallel, case.machine)[0])
    if dense_gqa and checked != primary:
        yield Violation("4", "missing-rank-batch-evidence", f"replicas {sorted(checked)} != {sorted(primary)}")


LEGACY_ISA = re.compile(r"arch_?(?:20|22)|(?:dav|npu_arch)_?(?:2002|2201)|910b|910_93|(?<![a-z0-9])a[23](?![a-z0-9])", re.I)
NATIVE_MX = re.compile(r"mx_?fp[48]|fp8|float8|e[458]m[023]|arch_?35|(?:dav|npu_arch)_?3510|ascend950|(?<![a-z0-9])a5(?![a-z0-9])", re.I)
NZ_LAYOUT = re.compile(r"fractal[_ -]?nz|(?:^|[_ :])(?:nd2nz|nz2nd|nd_to_nz|nz_to_nd|nz)(?:$|[_ :])", re.I)


def check_precision(config: Config, step: StepEvaluation) -> Iterator[Violation]:
    patterns = (("legacy-isa", LEGACY_ISA), ("nz-layout", NZ_LAYOUT)) if config.is_a5 else (("native-mx", NATIVE_MX),)
    for row in step.operators:
        op = row.op_spec
        fields = [row.occurrence.op_id, row.family, row.implementation, row.recipe, row.dtype]
        fields.extend(work.dtype or "" for work in row.work)
        if op is not None:
            fields.extend((op.dtype, op.layout, *(requirement.dtype.value for requirement in op.port_precision_reqs),
                           *(dt for dt, _ in op.matrix_flops)))
            fields.extend(str(value) for declaration in (op.ports, op.quant)
                          for key, value in declaration.canonical_fields(canonical_json_value).items()
                          if any(token in key for token in ("layout", "format", "dtype", "cast", "tensor_view")))
        binding = row.kernel_binding or (op.kernel_binding if op is not None else None)
        if binding is not None:
            fields.extend((binding.arch_family, binding.kernel_id, binding.template_id, binding.recipe_id))
        abi = row.precision_abi or (op.precision_abi if op is not None else None)
        if abi is not None:
            fields.extend(str(value) for value in abi.to_dict().values())
        for label, pattern in patterns:
            match = pattern.search("\n".join(fields))
            if match:
                yield Violation("5", f"{label}/{row.family}/{row.recipe}", f"{row.occurrence}: {match[0]}")
    for pipe in step.pipelines:
        fields = (pipe.family, pipe.implementation, *pipe.member_op_ids, *(
            work.dtype or "" for phase in pipe.phases for work in phase.work
        ))
        for label, pattern in patterns:
            match = pattern.search("\n".join(fields))
            if match:
                yield Violation("5", f"{label}/pipeline/{pipe.family}", f"{pipe.owner}: {match[0]}")


WATCHED = frozenset({
    "lower", "run_step", "run_service", "finalize_evaluation", "prepare_origin_reports",
    "prepare_trace", "prepare_blind_plan", "prepare_operator_matrix_export", "prepare_comparison_xlsx",
    "_populate_workbook_sheets", "evaluate_macro_wall_trigger", "_build_operator_scaling_curves",
    "_iter_msprof_trace_json_lines",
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
    return float(step), float(peak) * GIB


def matrix_manifest(config: Config, case: Case, request: StepRequest, origin: OriginReceipt,
                    memory: ResidentMemoryReceipt) -> OperatorMatrixManifest:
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
        mtp_acceptance_length=Slot.of(mtp_acceptance_length_value) if (mtp_acceptance_length_value := config.accepted + 1) is not None else EMPTY_SLOT,
    )
    rows, reverse, keys, step, dag = matrix_origin.project_matrix_cell(
        bundle, parsed_case=case, topology=Topology(case.machine, case.runtime.parallel), step_req=request, cell_id=bundle.case_digest,
        model_id=config.model, sku=config.sku, nominal_spec=nominal, phase=config.phase,
        seq_len=config.seq_len, cliff_kind="anchor", concurrency=config.local_batch,
        arm=arm, arm_display_id=arm.arm_id, stage="before",
    )
    usable = min(d.usable_hbm_bytes for d in memory.dies)
    runtime_peaks = tuple(d.simultaneous_peak_hbm_bytes for d in memory.dies)
    load_peaks = tuple(d.load_peak_hbm_bytes for d in memory.dies)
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


def check_matrix(manifest: OperatorMatrixManifest, origin: OriginReceipt, directory: Path,
                 plan: Path) -> Iterator[Violation]:
    from mindie_agent.contracts.wire import read_bench_plan

    bundle = origin.bundle
    step = manifest.step_summaries[0]
    yield from export_value("matrix/cell-id", step.cell_id, origin.evaluation.cohort_id)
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
    by_id = {}
    for row in manifest.rows:
        by_id.setdefault(row.bench_case_id, row)
    cases = json.loads(raw)["cases"]
    yield from export_value("blind-plan/case-ids", sorted(entry["case_id"] for entry in cases), sorted(by_id))
    for entry in cases:
        row = by_id[entry["case_id"]]
        yield from export_value("blind-plan/work-hbm", entry["work_hbm_bytes"], row.hbm_total_bytes)
        yield from export_value("blind-plan/link-payload", entry["work_link_payload_bytes"], row.link_bytes)


def check_exports(config: Config, case: Case, request: StepRequest, origin: OriginReceipt,
                  memory: ResidentMemoryReceipt, out: Path) -> Iterator[Violation]:
    from mindie_agent.sim import api
    from mindie_agent.sim.public import reporting

    bundle = origin.bundle
    evaluation = origin.evaluation
    if evaluation is None:
        yield Violation("3", "missing-origin-evaluation", "Origin returned no evaluation receipt")
        return
    yield from export_value("origin/graph-id", bundle.graph_id, evaluation.graph_sha256)
    yield from export_value("origin/span-ns", bundle.step_span_ns, evaluation.step_metrics.duration_ns)
    yield from export_value("origin/span-us", bundle.step_span_us, evaluation.step_metrics.duration_ns / 1000)
    workbook, brief = out / "report.xlsx", out / "agent_brief.json"
    trace, matrix_path = out / "trace_view.json", out / "matrix"
    with cProfile.Profile() as profiler:
        xlsx = api.export_comparison_xlsx(origin, workbook, agent_brief_path=brief)
        trace_summary = api.export_msprof_trace(origin, trace)
        report = api.export_html_report(origin, out / "report.html")
    peak = bundle.memory_ledger.max_stage_hbm_bytes
    step_ms, xlsx_peak = xlsx_values(workbook)
    yield from export_value("xlsx/step-ms", step_ms, bundle.step_span_ns / 1_000_000)
    yield from export_value("xlsx/graph-id", xlsx.graph_id, evaluation.graph_sha256)
    yield from export_value("xlsx/peak-bytes", xlsx_peak, peak)
    document = json.loads(brief.read_bytes())
    yield from export_value("agent-brief/step-ms", document["kpis_before_vs_after"]["after"]["step_ms"],
                            bundle.step_span_us / 1000)
    scen = document["scenario_and_parallelism"]
    yield from export_value("agent-brief/fits-hbm", scen["fits_hbm"], bundle.memory_ledger.fits_hbm)
    yield from export_value("agent-brief/weight-gib", scen["quantized_weight_gib_per_die"],
                            round(bundle.memory_ledger.weight_footprint_per_die_bytes / GIB, 2))
    events = json.loads(trace.read_bytes())
    yield from export_value("trace/event-count", len(events), trace_summary.total_events)
    event, = (event for event in events if event["name"] == "mindie_sim_step_receipt")
    yield from export_value("trace/step-ns", event["args"]["step_span_ns"], bundle.step_span_ns)
    yield from export_value("trace/step-us", trace_summary.step_span_us, bundle.step_span_us)
    yield from export_value("trace/graph-id", trace_summary.graph_id, evaluation.graph_sha256)
    html = report.read_text(encoding="utf-8")
    for label, expected in (("Graph ID", evaluation.graph_sha256), ("Predicted step (µs)", bundle.step_span_us),
                            ("Peak HBM use (bytes)", peak)):
        match = re.search(rf"<td>{re.escape(label)}</td><td>([^<]*)</td>", html)
        yield from export_value(f"html/{label}", match[1] if match else None, str(expected))
    manifest = matrix_manifest(config, case, request, origin, memory)
    prepared = reporting.prepare_operator_matrix_export(manifest, include_fabric=False, emit_bench_plan=True)
    with profiler:
        matrix = api.export_operator_matrix(prepared, matrix_path, emit_bench_plan_dir=out / "plans")
    calls = {f"{entry.code.co_filename}:{entry.code.co_name}": entry.callcount
             for entry in profiler.getstats() if not isinstance(entry.code, str)
             and "mindie_agent" in entry.code.co_filename and (
                 entry.code.co_name in WATCHED or (entry.code.co_name == "__init__"
                 and Path(entry.code.co_filename).as_posix().endswith("/runtime/engine.py")))}
    yield from export_value("writer/recompute-calls", calls, {})
    yield from export_value("matrix/step-count", matrix.step_count, 1)
    yield from export_value("matrix/row-count", matrix.row_count, len(manifest.rows))
    plan, = matrix.bench_plan_paths
    yield from check_matrix(manifest, origin, matrix_path, Path(plan))


# These are declared input-domain limits in compose/topology validation.
# Other ModelingErrors carry an internal invariant failure until triaged.
DOMAIN_REJECTIONS = frozenset({
    "cp_exceeds_gqa_decode_domain", "cp_layer_tp_incompatible", "cp_requires_context_attention",
    "draft_structure_incompatible_for_speculative_method", "draft_structure_required_for_speculative_method",
    "kv_cache_dtype_unsupported_on_hardware", "pcp_requires_declared_query_shard_builder",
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


def assess(config: Config, export: bool = False, out: Path | None = None) -> Assessment:
    from mindie_agent.sim import api, reporting

    violations: list[Violation] = []
    checked: list[str] = []
    stage = "compose"
    try:
        case, request = config.compose()
        stage = "lower/evaluate"
        step = api.evaluate_step(case, request)
        if config.is_dp_check:
            stage = "4"
            violations.extend(check_dp(config, case, step))
            checked.append(stage)
        if not config.is_a5 or "mxfp" in config.quant:
            stage = "5"
            violations.extend(check_precision(config, step))
            checked.append(stage)
        stage = "origin"
        evaluate = api.evaluate_origin if export else reporting.evaluate_origin
        origin = evaluate(case, step_eval=step)
        stage = "1"
        violations.extend(check_timing(origin))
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
        if step.effective_case is None:
            raise RuntimeError("missing evaluated case for resident memory")
        memory = resident_memory(step.effective_case, origin)
        violations.extend(check_memory(origin, memory))
        checked.append(stage)
        if export:
            stage = "3"
            with tempfile.TemporaryDirectory(prefix="sim-fuzz-") if out is None else nullcontext(out) as directory:
                violations.extend(check_exports(config, case, request, origin, memory, Path(directory)))
            checked.append(stage)
    except RECORDED_ERRORS as exc:
        code = str(exc).partition(":")[0]
        if stage in {"compose", "origin"} and isinstance(exc, ModelingError) and code in DOMAIN_REJECTIONS:
            return Assessment((), (), code)
        frames = traceback.extract_tb(exc.__traceback__)
        frame = next((f for f in reversed(frames) if "mindie_agent" in Path(f.filename).parts), frames[-1])
        root = f"{stage}/{type(exc).__name__}/{Path(frame.filename).name}:{frame.name}:{frame.lineno}"
        if isinstance(exc, ModelingError) and re.fullmatch(r"[a-z][a-z0-9_]*", code):
            root += f"/{code}"
        law = stage if stage in {"1", "2", "3", "4", "5"} else "internal"
        violations.append(Violation(law, root, f"{frame.line}\n{exc}"))
    unique = {(item.law_id, item.root_signature): item for item in reversed(violations)}
    return Assessment(tuple(reversed(unique.values())), tuple(checked))


def reductions(config: Config, law: str) -> Iterator[Config]:
    # First try the smallest joint geometry because PP, CP and EP constrain
    # reductions on the individual axes.
    min_dp = 2 if law == "4" else 1
    yield replace(config, layers=1, batch=min_dp, seq_len=MIN_SEQ, tp=1, dp=min_dp,
                  ep=1, pp=1, pcp=1, dcp=1, sp=False)
    if config.layers > 1:
        yield replace(config, layers=1, pp=1)
    for layers in sorted({config.pp, (config.layers // (2 * config.pp)) * config.pp}):
        if config.pp <= layers < config.layers:
            yield replace(config, layers=layers)
    for batch in sorted({config.dp, config.dp * (config.local_batch // 2)}):
        if config.dp <= batch < config.batch:
            yield replace(config, batch=batch)
    for seq in sorted({MIN_SEQ, config.seq_len // 2}):
        if MIN_SEQ <= seq < config.seq_len:
            yield replace(config, seq_len=seq)
    for name, minimum in (("ep", 1), ("dcp", 1), ("pcp", 1), ("pp", 1), ("tp", 1), ("dp", min_dp)):
        if asdict(config)[name] > minimum:
            edits = {name: minimum}
            if name == "dp":
                edits["batch"] = minimum * config.local_batch
            yield replace(config, **edits)
    if config.sp:
        yield replace(config, sp=False)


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
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired:
        return Assessment((Violation("internal", "worker-timeout-30s", f"Timed out >30s on {config}"),), ())
    if proc.returncode == 0:
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__FUZZ_OK__"):
                payload = json.loads(line.removeprefix("__FUZZ_OK__"))
                return Assessment(
                    tuple(Violation(**item) for item in payload["violations"]),
                    tuple(payload["checked"]), payload["rejection"],
                )
    sig = f"sig{-proc.returncode}" if proc.returncode < 0 else f"rc{proc.returncode}"
    detail = (proc.stderr or proc.stdout or f"worker exited with {sig}").strip()[-1200:]
    return Assessment((Violation("internal", f"native-crash/{sig}", detail),), ())


def run_batch(jobs: list[tuple[Config, bool]], workers: int,
              pool: ProcessPoolExecutor | None) -> tuple[list[Assessment], ProcessPoolExecutor | None]:
    if pool is None:
        return [assess_job(job) for job in jobs], None
    try:
        return list(pool.map(assess_job, jobs, chunksize=1)), pool
    except BrokenProcessPool:
        pool.shutdown(wait=False, cancel_futures=True)
        mp_ctx = multiprocessing.get_context("spawn")
        fresh = ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_ctx,
            max_tasks_per_child=128, initializer=init_worker,
        )
        return [isolate_crash_job(job) for job in jobs], fresh


def minimize_job(job: tuple[Config, Violation, bool, int]) -> dict:
    config, violation, export, occurrences = job
    if violation.root_signature.startswith("native-crash/"):
        use_export = export
        smaller = config
    else:
        # Preserve the writer path for failures originating after prepare_origin_reports.
        use_export = export and violation.law_id in {"3", "internal"}
        smaller = minimize(config, violation, use_export)
    return {**asdict(violation), "occurrences": occurrences, "original_config": asdict(config),
            "minimized_config": asdict(smaller), "reproducer": reproducer(smaller, violation, use_export)}


def sweep(count: int, seed: int, workers: int, export_sample: int) -> dict:
    start = perf_counter()
    source = candidates(seed)
    seen: set[Config] = set()
    results: list[tuple[Config, bool, Assessment]] = []
    rejected: Counter[str] = Counter()
    unique: dict[tuple[str, str], tuple[Config, Violation, bool]] = {}
    occurrences: Counter[tuple[str, str]] = Counter()
    selected = 0
    next_log = 1000
    mp_ctx = multiprocessing.get_context("spawn")
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx,
                                max_tasks_per_child=128, initializer=init_worker)
            if workers > 1 else None)
    try:
        while len(results) < count and len(seen) < 5 * count:
            remaining = count - len(results)
            jobs = []
            while len(jobs) < min(remaining, workers * 8):
                candidate = next(source)
                if candidate not in seen:
                    seen.add(candidate)
                    jobs.append((candidate, selected + len(jobs) < export_sample))
            checks, pool = run_batch(jobs, workers, pool)
            for (config, export), result in zip(jobs, checks, strict=True):
                if result.rejection:
                    rejected[result.rejection] += 1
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
    return report_data(count, seed, workers, export_sample, results, rejected, minimized,
                       evaluated_seconds, perf_counter() - start)


def report_data(count, seed, workers, export_sample, results, rejected, minimized, evaluated, elapsed) -> dict:
    configs = [config for config, _, _ in results]
    exports = [config for config, export, _ in results if export]
    checked = Counter(law for _, _, result in results for law in result.checked)
    failed = Counter(law for _, _, result in results for law in {v.law_id for v in result.violations})
    models = sorted({c.model for c in configs})
    skus = sorted({c.sku for c in configs})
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
        "checks_by_law": {str(law): checked[str(law)] for law in range(1, 6)},
        "violations_by_law": {law: failed[law] for law in ("1", "2", "3", "4", "5", "internal")},
        "domain_rejections": dict(rejected), "violations": minimized,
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
        f"Domain rejections `{report['domain_rejections']}`.", "",
        "| Law | Completed checks | Configs with violations |", "| --- | ---: | ---: |",
    ]
    for law, violations in report["violations_by_law"].items():
        lines.append(f"| {law} | {report['checks_by_law'].get(law, '—')} | {violations} |")
    if report["violations"]:
        lines.extend(("", "## Minimized reproducers for `flywheel-ea98d63a`", ""))
        for item in report["violations"]:
            lines.extend((f"### Law {item['law_id']} · `{item['root_signature']}`", "",
                          f"{item['occurrences']} configs. {item['detail']}", "",
                          "```python", item["reproducer"].rstrip(), "```", ""))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--export-sample", type=int, help="sample size (default: up to 64)")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.export_sample is None:
        args.export_sample = min(64, args.count)
    if args.count < 1 or args.workers < 1 or not 0 <= args.export_sample <= args.count:
        parser.error("require positive count and workers and 0 <= export-sample <= count")
    if args.json_out.resolve() == args.md_out.resolve():
        parser.error("JSON and Markdown outputs must be different files")
    report = sweep(args.count, args.seed, args.workers, args.export_sample)
    for path, content in ((args.json_out, json.dumps(report, indent=2, sort_keys=True) + "\n"),
                          (args.md_out, markdown(report))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    missing = args.count >= len(MODELS) + len(SKUS) + len(ANCHORS) and (
        report["models_missing"] or report["skus_missing"]
    )
    return int(bool(report["violations"] or missing or report["total_configs_evaluated"] != args.count
                    or report["exports_selected"] != args.export_sample))


if __name__ == "__main__":
    raise SystemExit(main())
