# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Export typed, standalone Lean obligations. Only natural numbers enter source.

Matrix shapes, causal visits and placement are premises. Each paid vertex,
stage, SLO, gap and finite-domain result must follow from those premises.
The process runner checks the kernel exit status and every axiom report.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import groupby
from typing import cast, get_args

from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

from .decision import LANES
from .domain import Choice, Work, mechanisms
from .domain import _record as parse_record
from .graph import Graph, Kind, Record, read_graph
from .hardware import MODES, WIDTH, envelope
from .interval_proof import IntervalProof
from .lean import Writer, _bool, _fields, _list, _nat, _nums, _record, _rows, _source, _tuple, _vec
from .planner import ingredients
from .quantization import Packing, Precision, Recipe, recipe
from .reconciliation import SCHEMA as TRACE_SCHEMA
from .residual_proof import ResidualProof

_STATUS = ("excluded", "open", "witness")
_LANES = (
    "hbm_bytes",
    "host_bytes",
    "prefill_ns",
    "decode_ns",
    "shared_window",
    *(f"{side}.{k}" for side in ("prefill", "decode") for k in LANES),
)
_MESH = ("tp", "dp", "pcp", "dcp", "ep", "etp", "pp")
_WORK = (
    *LANES,
    "rounds",
    "fixed_ns",
    "cube_ticks",
    "dequant_bytes",
    "mte1_bytes",
    "mte2_bytes",
    "mte3_bytes",
    "fixpipe_bytes",
    "effective_cube_ops",
    "egress",
    "mte1_input_bytes",
    "mte2_vector_bytes",
    "fixpipe_input_bytes",
)


def _layout(raw: object) -> str:
    p = parse_record(Packing, raw)
    return _tuple(
        (
            p.bits,
            p.group_size,
            p.scale_bits,
            p.zero_bits,
            p.alignment_bytes,
            p.group_rows,
            p.c0,
            p.auxiliary_row_bits,
            p.auxiliary_bytes,
            MODES.index(p.mode),
        )
    )


def _codes(names: object) -> str:
    return _nums([MODES.index(cast(str, x)) for x in _list(names)])


def _gap(g: Record) -> str:
    key = _LANES.index(str(g["resource"]))
    return f"⟨{key},{_nat(g['demand'])},{_nat(g['limit'])},{_tuple(_list(g['reduce_by']))}⟩"


class _Export(Writer):
    def __init__(self, report: Record) -> None:
        super().__init__()
        self.data = report
        self.plans = _rows(report["plans"])
        self.meshes = _rows(report["topologies"])
        self.space = _record(report["space"])
        self.baseline = _record(report["baseline"])
        self.layers = sum(_nat(n) for n in _record(_record(report["graph"])["layers"]).values())
        self.gen = _nat(_record(report["workload"])["output_tokens"]) > 1
        self.lines = [
            "namespace Replay",
            "open FeatureDesign",
            "set_option maxRecDepth 65536",
            "set_option maxHeartbeats 40000000",
        ]
        self.symbols: dict[tuple[str, object], int] = {}
        self.axes = sorted(
            (
                *self.baseline,
                *mechanisms({}),
                "weight_quantized",
                "kv_quantized",
                *(f"{s}.{k}" for s in ("prefill", "decode") for k in _MESH),
            )
        )
        self.numeric = [
            i for i, k in enumerate(self.axes) if "." in k or type(self.baseline.get(k)) is int
        ]
        self.seen: dict[tuple[str, str], str] = {}
        self.clocks: set[int] = set()
        self.layouts: dict[str, tuple[str, str, int]] = {}
        self.jobs = _rows(_record(report["ledger"])["jobs"])
        self.storage = _rows(_record(report["ledger"])["storage"])
        self.quant = _rows(report["quantization"])
        self.quant_ids = {str(x["name"]): i for i, x in enumerate(self.quant)}
        self.bindings: dict[tuple[int, int, str], str] = {}
        self.bound: set[tuple[int, int, int, int, int]] = set()
        self.packs: dict[str, str] = {}
        self.wide = bool(_record(report["hardware"])["sku"])
        self.bound_checks: set[str] = set()
        self.launch: dict[int, tuple[str, ...]] = {}
        self.references: dict[str, tuple[Graph, Recipe]] = {}

    def inputs(self) -> None:
        q, w, s = (_record(self.data[k]) for k in ("hardware", "workload", "slo"))
        host = "none" if q["host_bytes"] is None else f"(some {_nat(q['host_bytes'])})"
        rate = 1000 if w["accepted_per_mille"] is None else _nat(w["accepted_per_mille"])
        derived = self.data["derived_draft"] is True
        self.define(
            "budget",
            "Case",
            f"⟨{_nat(q['devices'])},{_fields(w, ('batch', 'input_tokens', 'output_tokens'))},"
            f"{_fields(s, ('ttft_ns', 'tpot_ns', 'prefill_tps', 'decode_tps'))},{_bool(s['simultaneous'])},"
            f"{_nat(q['hbm_bytes'])},{host},{rate},{_bool(q['collective_round_ns'] is not None)},"
            f"{_bool(w['accepted_per_mille'] is not None)},{_bool(derived or w['draft_weight_bytes'] is not None)},"
            f"{_bool(derived or bool(w['draft_step_ns'] or w['draft_mac_per_token']))},{_nat(self.data['proposal_positions'])}⟩",
        )
        rates = _list(_record(self.data["ledger"])["rates"])
        self.define("rates", "Rates", _tuple(rates))
        graph = _record(self.data["graph"])
        length = _nat(w["output_tokens"])
        block = (
            min(_nat(graph["block_size"]), length - 1)
            if length > 1 and graph["prediction"] == "dspark"
            else 1
        )
        self.check(f"budget.proposals == {block}")
        self.silicon(q, rates)
        self.precisions()
        topo_refs = []
        for i, topo in enumerate(self.meshes):
            for label in ("prefill", "decode"):
                mesh = _record(topo[label])
                self.define(
                    f"m{i}{label[0]}",
                    "Mesh",
                    "⟨" + _fields(mesh, _MESH) + "," + _nums(mesh["cuts"]) + "⟩",
                )
            topo_refs.append(f"({_bool(topo['mode'] == 'disaggregated')},m{i}p,m{i}d)")
        grids = []
        for grid in ("mesh", "prefill", "decode"):
            value = _record(self.space[grid])
            grids.append("⟨" + ",".join(_nums(value[k]) for k in (*_MESH, "cuts")) + "⟩")
        moe = _bool("moe" in _list(_record(self.data["graph"])["traits"]))
        modes = _list(self.space["deployments"])
        deployments = _vec(_bool(k == "disaggregated") for k in modes)
        self.check(
            f"groups budget.devices {self.layers} {moe} {deployments} {_nums(self.space['prefill_devices'])} "
            f"{' '.join(grids)} == {_vec(topo_refs)}"
        )
        self.check(
            f"{_bool(self.baseline['disaggregate'])} == {_bool(modes[0] == 'disaggregated')}"
        )
        self.define(
            "choices",
            "List (Nat × List Nat)",
            self.options(_list(a) for a in _list(self.space["axes"])),
        )
        self.define("base", "List (Nat × Nat)", self.settings(self.baseline))
        if self.space["prune"]:
            axes = (
                "local_tp",
                "output_tp",
                "shared_tp",
                "vocab_tp",
                "weight_offload",
                "kv",
                "lookup",
                "drafts",
                "lookup_tp",
                "quantization",
                "mega_moe",
                "overlap",
            )
            indices = [self.axes.index(k) if k in self.axes else len(self.axes) for k in axes]
            selectors = [
                self.code(k, v)
                for k, v in (
                    ("mega_moe", True),
                    ("overlap", True),
                    ("weight_offload", True),
                    ("kv", "resident"),
                    ("lookup", "host"),
                    ("lookup", "shard"),
                )
            ]
            self.define("keys", "AxisKeys", _tuple([*indices, *selectors]))
            for name, entry in _record(_record(self.data["ledger"])["lower_bounds"]).items():
                idx = self.quant_ids[name]
                basis = _record(entry)
                atoms = _vec(_tuple(_list(a)) for a in _list(basis["atoms"]))
                factors = ",".join(str(_nat(x)) for x in _list(basis["reductions"]))
                self.define(
                    f"basis{idx}",
                    "Basis",
                    f"⟨{atoms},{factors},{_nat(basis['batch'])},{_nat(basis['steps'])}⟩",
                )
                self.floor_reference(name, idx, w)
                self.check(f"basis{idx}.batch == budget.batch*{_nat(w['cfg_branches'])}")
                self.check(f"basis{idx}.steps == {_nat(w['steps'])}")
        self.statistics()
        self.flush()

    def statistics(self) -> None:
        """Account for the complete product and all leaves removed before or after costing."""
        stats = _record(self.space["statistics"])
        universe = [len(_list(_list(pair)[1])) for pair in _list(self.space["raw_axes"])]
        raw = _nat(stats["raw_combinations"])
        folded = _nat(stats["structurally_folded"])
        meshes = len(self.meshes)
        self.check(f"({_nums(universe)} : List Nat).foldl Nat.mul {meshes} == {raw}")
        self.check(f"cardinality choices*{meshes} == {folded}")
        self.check(f"({_nat(stats['collapsed'])} : Nat)+{folded} == {raw}")
        self.check(f"({_nat(stats['certificate_rows'])} : Nat) == {len(self.plans)}")
        lower = hardware = illegal = exact = 0
        for row in self.plans:
            mult = _nat(row["multiplicity"])
            if row["screen"]:
                lower += mult
            elif row["unsupported_modes"]:
                hardware += mult
            elif row["conflict"]:
                illegal += mult
            else:
                exact += 1
        observed = [
            _nat(stats[k])
            for k in ("lower_bound_pruned", "hardware_excluded", "illegal", "exact_candidates")
        ]
        self.check(f"({_nums(observed)} : List Nat) == {_nums([lower, hardware, illegal, exact])}")
        self.check(f"({_nums(observed)} : List Nat).sum == {folded}")
        joint = _record(self.data["joint"])
        count = len(_list(_record(joint["can"])["witnesses"]))
        frontier = len(_list(_record(joint["worth"])["pareto"]))
        self.check(f"({_nat(stats['surviving_witnesses'])} : Nat) == {count}")
        self.check(f"({_nat(stats['pareto_plans'])} : Nat) == {frontier}")
        self.check(f"({_nat(stats['dominance_pruned'])} : Nat)+{frontier} == {count}")

    def floor_reference(self, name: str, idx: int, inputs: Record) -> None:
        original, recipe_spec = self.references[name]
        axes = {
            str(key): tuple(cast(list[int | bool | str], _list(options)))
            for key, options in (_list(row) for row in _list(self.space["axes"]))
        }
        groups, counts = ingredients(original, parse_record(Work, inputs), axes, recipe_spec)
        entries = []
        for (kind, param), items in sorted(groups.items()):
            shapes = _vec(
                f"⟨{x.rows},{x.cols},{x.copies},{x.bits},{_bool(x.mandatory)},{n}⟩"
                for x, n in items.items()
            )
            entries.append(f"aggregate {kind} {param} {shapes}")
        factors = ",".join(map(str, counts))
        self.check(
            f"basis{idx} == (⟨{_vec(entries)},{factors},budget.batch*{_nat(inputs['cfg_branches'])},{_nat(inputs['steps'])}⟩ : Basis)"
        )

    def silicon(self, q: Record, rates: list[object]) -> None:
        entries = [_list(x) for x in _list(_record(self.data["ledger"])["lanes"])]
        self.define("silicon", "List Lane", _vec(_tuple(x) for x in entries))
        self.define("supported", "List Nat", _codes(q["supported_modes"]))
        self.define("denied", "List Nat", _codes(q["unsupported_modes"]))
        self.check("admission silicon supported denied rates.tickRate")
        expected = [
            q[k] if q[k] is not None else 0
            for k in (
                "mac_per_s",
                "hbm_bytes_per_s",
                "fabric_bytes_per_s",
                "ingress_bytes_per_s",
                "collective_round_ns",
            )
        ]
        ports = [0] * 10
        if self.wide:
            source = envelope(str(q["sku"]))
            declared = _record(q["cube_ops_per_s"])
            overrides = _record(q["overrides"])
            actual = _rows(q["lanes"])
            ref = _rows(_record(q["certified"])["lanes"])
            for lane, raw, cert, entry in zip(source.lanes, actual, ref, entries, strict=True):
                nominal = _nat(overrides.get(lane.mode, lane.ops_per_s))
                lanespec = [lane.code, lane.cube_k, nominal, WIDTH[lane.code]]
                self.check(f"({_nums(entry)} : List Nat) == {_nums(lanespec)}")
                self.check(f"({_nat(declared[lane.mode])} : Nat) == {nominal}")
                for item, rate in ((raw, nominal), (cert, lane.ops_per_s)):
                    fields = [MODES.index(str(item["mode"])), item["cube_k"], item["ops_per_s"]]
                    self.check(
                        f"({_nums(fields)} : List Nat) == {_nums([lane.code, lane.cube_k, rate])}"
                    )
            self.check(f"denied == {_codes(list(source.unsupported_modes))}")
            self.check(f"({_nat(q['mac_per_s'])} : Nat) == {_nat(declared['bf16'])} / 2")
            expected[0] = max(_nat(x) for x in declared.values()) // 2
            ports = [
                _nat(q[k])
                for k in (
                    "tick_rate",
                    "vector_cast_bytes_per_s",
                    "mte1_bytes_per_s",
                    "mte2_bytes_per_s",
                    "mte3_bytes_per_s",
                    "fixpipe_bytes_per_s",
                    "egress_bytes_per_s",
                )
            ]
            ports.extend((source.mte1_a, source.mte2_aiv, source.fixpipe_in))
            nominal_ports = {
                "hbm_bytes": source.hbm_bytes,
                "hbm_bytes_per_s": source.hbm_bytes_per_s,
                "fabric_bytes_per_s": source.fabric_bytes_per_s,
                "collective_round_ns": source.collective_round_ns,
                "ingress_bytes_per_s": source.ingress_bytes_per_s,
                "egress_bytes_per_s": source.egress_bytes_per_s,
                "vector_cast_bytes_per_s": source.vector_cast_bytes_per_s,
                "mte1_bytes_per_s": source.mte1_b,
                "mte2_bytes_per_s": source.mte2_aic,
                "mte3_bytes_per_s": source.mte3,
                "fixpipe_bytes_per_s": source.fixpipe,
            }
            changes = _record(q["counterfactual"])
            self.check(
                f"{_nums([q[k] for k in nominal_ports])} == {_nums([changes.get(k, v) for k, v in nominal_ports.items()])}"
            )
        self.check(f"{_nums(rates)} == {_nums([*expected, *ports])}")
        self.flush()

    def pack(self, raw: object) -> str:
        value = _layout(raw)
        if value not in self.packs:
            name = f"pack{len(self.packs)}"
            self.define(name, "Pack", value)
            self.packs[value] = name
            self.check(f"{name}.ok")
        return self.packs[value]

    def precisions(self) -> None:
        graph = _record(self.data["graph"])
        identifier = str(graph["identifier"])
        draft = graph["draft"]
        model: Record = {"catalog": identifier}
        if draft and _record(draft)["identifier"]:
            model["draft"] = _record(draft)["identifier"]
        # Named inputs have a second source of truth: re-resolve all layer
        # exceptions directly from the shipped descriptor, not the ledger.
        if graph["effective_fanout"] is not None:
            model["routed"] = _nat(graph["effective_fanout"])
        original = read_graph(model if identifier else _record(graph["inline"]))
        truth = original.summary()
        for field in (
            "mode",
            "prediction",
            "target_layer_ids",
            "traits",
            "producer_layers",
            "patch_elements",
            "layers",
            "block_size",
        ):
            actual_id = self.symbol(field, json.dumps(graph[field], sort_keys=True))
            source_id = self.symbol(field, json.dumps(truth[field], sort_keys=True))
            self.check(f"({actual_id} : Nat) == {source_id}")
        w = _record(self.data["workload"])
        derive = (
            original.draft is not None
            and w["draft_step_ns"] is None
            and not w["draft_mac_per_token"]
        )
        self.check(f"{_bool(self.data['derived_draft'])} == {_bool(derive)}")
        for idx, spec in enumerate(self.quant):
            name = str(spec["name"])
            precision = parse_record(Precision, spec["precision"])
            reference = recipe(original, name, precision)
            self.references[name] = (original, reference)
            anchor = reference.report()
            self.check(
                f"({_nat(self.symbol('checkpoint', spec['checkpoint']))} : Nat) == {self.symbol('checkpoint', anchor['checkpoint'])}"
            )
            for field in ("descriptor", "notes"):
                actual_id = self.symbol(field, json.dumps(spec[field], sort_keys=True))
                source_id = self.symbol(field, json.dumps(anchor[field], sort_keys=True))
                self.check(f"({actual_id} : Nat) == {source_id}")
            self.check(
                f"({_nat(self.symbol('prediction', spec['prediction']))} : Nat) == {self.symbol('prediction', anchor['prediction'])}"
            )
            for k in ("target", "draft"):
                self.check(f"({_nums(spec[k])} : List Nat) == {_nums(anchor[k])}")
            for k in ("modes", "draft_modes"):
                self.check(f"({_codes(spec[k])} : List Nat) == {_codes(anchor[k])}")
            for k in (
                "weight_quantized",
                "kv_quantized",
                "fixed_quantized",
                "has_experts",
                "has_kv",
            ):
                self.check(f"{_bool(spec[k])} == {_bool(anchor[k])}")
            self.define(f"native{idx}", "List Nat", _codes(spec["modes"]))
            self.define(f"predict{idx}", "List Nat", _codes(spec["draft_modes"]))
            for kind, (value, ref) in enumerate(
                zip(_rows(spec["layouts"]), _rows(anchor["layouts"]), strict=True)
            ):
                for a, b in zip(_rows(value["weights"]), _rows(ref["weights"]), strict=True):
                    key = (idx, kind, str(a["module"]))
                    pack = self.pack(a["pack"])
                    self.bindings[key] = pack
                    tags = ("module", "source", "tag", "original")
                    actual = [self.symbol(k, a[k]) for k in tags]
                    expected = [self.symbol(k, b[k]) for k in tags]
                    check = f"({pack} == ({_layout(b['pack'])} : Pack) && ({_nums(actual)} : List Nat) == {_nums(expected)})"
                    if check not in self.bound_checks:
                        self.check(check)
                        self.bound_checks.add(check)
                lookup = self.pack(value["lookup"])
                self.bindings[idx, kind, "@lookup"] = lookup
                self.check(f"{lookup} == ({_layout(ref['lookup'])} : Pack)")
                for k in ("kv", "index"):
                    c, d = _record(value[k]), _record(ref[k])
                    pack = self.pack(c["pack"])
                    lhs = [
                        self.symbol("cache", c["tag"]),
                        c["static_bits"],
                        int(c["split"] is True),
                    ]
                    rhs = [
                        self.symbol("cache", d["tag"]),
                        d["static_bits"],
                        int(d["split"] is True),
                    ]
                    self.check(
                        f"({pack} == ({_layout(d['pack'])} : Pack) && ({_nums(lhs)} : List Nat) == {_nums(rhs)})"
                    )
        self.flush()

    def admit(self, row: Record, flags: Choice) -> None:
        idx = self.quant_ids[str(row["quantization"])]
        spec = self.quant[idx]
        if flags.get("quantization", "explicit") != row["quantization"]:
            raise ValueError("candidate uses another precision")
        need = f"native{idx}"
        if flags.get("drafts") and self.data["derived_draft"]:
            need = f"(native{idx} ++ predict{idx})"
        if self.wide:
            denied = _codes(row["unsupported_modes"])
            self.check(f"allowed silicon {need} == {_bool(not row['unsupported_modes'])}")
            self.check(
                f"({denied} : List Nat).all (fun m => denied.contains m && {need}.contains m)"
            )
            self.check(
                f"{need}.all (fun m => supported.contains m || ({denied} : List Nat).contains m)"
            )
            if row["unsupported_modes"]:
                self.check(_bool(row["can"] == "excluded" and bool(row["conflict"])))
        for field, axis in (("weight_quantized", "expert_bits"), ("kv_quantized", "kv_bits")):
            bits = int(flags.get(axis, 0))
            enabled = bool(spec[field])
            if bits:
                enabled = (
                    bool(spec["fixed_quantized"]) or bool(spec["has_experts"]) and bits < 16
                    if axis == "expert_bits"
                    else bool(spec["has_kv"]) and bits < 16
                )
            self.check(f"{_bool(_record(row['quantized'])[field])} == {_bool(enabled)}")

    def cell(self, i: int, s: Record, job: int) -> None:
        banks = [_list(x) for x in _list(s["banks"])]
        refs = _vec(_tuple(x[:18]) for x in banks)
        draft = _vec(f"l{_nat(x)}" for x in _list(s["draft_layers"]))
        extra = " ".join(str(_nat(x)) for x in _list(s["nonbank"]))
        tables = _vec(_tuple(_list(t)) for t in _list(s["tables"]))
        others = " ".join(str(_nat(x)) for x in _list(s["other_traffic"]))
        # The bank rows must match the actual attention and selector kernels.
        # Visit the main wave once. A nested predictor is checked separately.
        kernels: dict[str, list[str]] = {"attention": [], "selection": []}

        def visit(index: int) -> None:
            x = self.jobs[index]
            op = str(x["op"])
            if op in kernels:
                kernels[op].append(f"j{index}")
            for c in _list(x["children"]):
                visit(_nat(c))

        visit(_nat(s["main_job"]) or job)
        self.check(
            f"checkBanks l{i} {refs} {draft} {tables} {extra} {others} "
            f"{_vec(kernels['attention'])} {_vec(kernels['selection'])}"
        )
        if s["draft_layers"]:
            args = " ".join(
                f"j{_nat(s[k])}" for k in ("main_job", "feature_job", "draft_job", "feedback_job")
            )
            self.check(
                f"checkPrediction l{i} {draft} {_nums(s['draft_order'])} {args} {_nat(s['draft'])}"
            )
        if _nat(s["iterations"]) > 1:
            self.check(
                f"j{job} == serial (repeated j{_nat(s['main_job'])} {_nat(s['iterations'])}) j{_nat(s['feedback_job'])}"
            )
            self.check(
                f"({_nat(s['iterations'])} : Nat) == {_nat(_record(self.data['workload'])['steps'])}"
            )

    def bind_row(self, row: Record, flags: Choice) -> None:
        idx = self.quant_ids[str(row["quantization"])]
        spec = self.quant[idx]
        layouts = _rows(spec["layouts"])
        precision = _record(spec["precision"])
        expert_bits, kv_bits = _nat(flags.get("expert_bits", 0)), _nat(flags.get("kv_bits", 0))

        def bind(cell: int, kind: int, kinds: list[object]) -> None:
            key = idx, cell, kind, expert_bits, kv_bits
            if key in self.bound:
                return
            self.bound.add(key)
            storage = self.storage[cell]
            for ref, module in zip(
                _list(storage["terms"]), _list(storage["bindings"]), strict=True
            ):
                tid = _nat(_list(ref)[0])
                if module == "@prepared":
                    pack = self.pack({"bits": 32})
                else:
                    pack = self.bindings[idx, kind, str(module)]
                bits = expert_bits if str(module).startswith(("experts.", "@expert")) else 0
                check = f"binding t{tid} {pack} {bits}"
                if check not in self.bound_checks:
                    self.check(check)
                    self.bound_checks.add(check)
            for entry in _list(storage["tables"]):
                width, _, row, *_extra = _list(entry)
                check = (
                    f"{self.bindings[idx, kind, '@lookup']}.storage 1 {_nat(width)} == {_nat(row)}"
                )
                if check not in self.bound_checks:
                    self.check(check)
                    self.bound_checks.add(check)
            for entry in _list(storage["banks"]):
                b = _list(entry)
                ch, owner = _nat(b[18]), _nat(b[19])
                layout = layouts[_nat(kinds[owner - 1]) if owner else kind]
                cache = _record(layout["index" if ch == 1 else "kv"])
                raw = _record(cache["pack"])
                if ch > 1 and cache["tag"] == "default":
                    raw = _record(precision["c1" if ch == 2 else "c2"])
                if kv_bits and ch != 1:
                    raw = raw | {"bits": kv_bits}
                pack = self.pack(raw)
                check = f"region {_tuple(b[:18])} {pack} {_nat(cache['static_bits'])} {int(cache['split'] is True)}"
                if check not in self.bound_checks:
                    self.check(check)
                    self.bound_checks.add(check)
            for j, inner in enumerate(_list(storage["draft_layers"])):
                ds = _list(spec["draft"])
                bind(_nat(inner), _nat(ds[j]), ds)

        kinds = _list(spec["target"])
        for side in ("prefill", "decode"):
            offset = 0
            for pair in _list(_record(row[side])["layers"]):
                layer, length = map(_nat, _list(pair))
                for value in set(kinds[offset : offset + length]):
                    bind(layer, _nat(value), kinds)
                offset += length
            if offset and offset != len(kinds):
                raise ValueError("incomplete layer precision coverage")

    def prediction(self, row: Record, flags: Choice, topo: int) -> None:
        """Tie exported draft summaries to the paid, ordered subgraph."""
        graph, spec = self.references[str(row["quantization"])]
        work = _record(self.data["workload"])
        decode = _record(row["decode"])
        drafts = _nat(flags.get("drafts", 0))
        if graph.iteration:
            steps = _nat(work["steps"])
            cells = [_nat(_list(x)[0]) for x in _list(_record(row["prefill"])["layers"])]
            feedback = _nat(self.storage[cells[-1]]["feedback_job"])
            self.check(
                f"({_nums(sorted({_nat(self.storage[k]['iterations']) for k in cells}))} : List Nat) == [{steps}]"
            )
            self.check(
                f"iterationWire rates m{topo}p budget.batch (budget.prompt-{_nat(work['text_tokens'])}) "
                f"{graph.iteration.patch_elements} {spec.fmt.activation_bytes} {steps} j{feedback}"
            )
        nested = drafts > 0 and self.data["derived_draft"] is True
        if graph.prediction == "none" and not nested:
            self.check(_bool("prediction" not in row))
            return
        d = _record(row["prediction"])
        job = _nat(d["job"])
        self.check(f"j{job}.work == ({_tuple(_record(d['work'])[k] for k in _WORK)} : Work)")
        self.check(f"j{job}.ns == {_nat(d['serial_ns'])}")
        values = [
            _nat(d[k])
            for k in ("parallel_positions", "serial_steps", "resident_bytes", "cache_bytes")
        ]
        if nested:
            head = spec.predictor
            if head is None:
                raise ValueError("missing draft layout")
            tail = self.storage[_nat(_list(_list(decode["layers"])[-1])[0])]
            ids = [_nat(x) for x in _list(tail["draft_layers"])]
            order = [_nat(x) for x in _list(tail["draft_order"])]
            block = head.prediction == "dspark"
            paid = _nat(tail["draft_job"])
            parts = _vec(f"l{k}" for k in ids)
            jobs = (
                [paid]
                if block
                else [
                    _nat(_list(_list(_record(self.data["ledger"])["layers"])[ids[j]])[7])
                    for j in order
                ]
            )
            self.check(f"({_nums(d['step_jobs'])} : List Nat) == {_nums(jobs)}")
            self.check(
                f"({_nums(order)} : List Nat) == {_nums(list(range(len(head.layers))) if block else [i % len(head.layers) for i in range(drafts)])}"
            )
            self.check(
                f"({_nums(values)} : List Nat) == [{drafts if block else 1},{1 if block else drafts},"
                f"{_nat(tail['draft'])},(({parts} : List Cell).map Cell.cache).sum]"
            )
            self.check(
                f"({_nat(d['feature_bytes'])} : Nat)*2 == j{_nat(tail['feature_job'])}.work.hbm"
            )
            self.check(
                f"({_nat(d['feedback_bytes'])} : Nat) == j{_nat(tail['feedback_job'])}.work.net"
            )
            self.check(
                f"({_nat(d['feedback_bytes'])} : Nat) == (if m{topo}d.pp > 1 then 4 * up budget.batch m{topo}d.dp * {drafts} else 0)"
            )
            kind = head.prediction
        else:
            phase = decode if decode["layers"] else _record(row["prefill"])
            paid = _nat(phase["job"])
            parts = _vec(f"({n},l{i})" for i, n in map(_list, _list(phase["layers"])))
            self.check(
                f"standalone ({parts} : List (Nat × Cell)) {_nums(values)} "
                f"{'budget.proposals' if decode['layers'] else 'budget.prompt'}"
            )
            kind = graph.prediction
        self.check(f"({job} : Nat) == {paid}")
        self.check(
            f"({self.symbol('prediction', d['kind'])} : Nat) == {self.symbol('prediction', kind)}"
        )

    def ledger(self) -> None:
        data = _record(self.data["ledger"])
        for i, x in enumerate(_list(data["terms"])):
            self.define(f"t{i}", "Term", _tuple(_list(x)))
            self.check(f"t{i}.ok silicon")
        self.flush()
        for i, j in enumerate(self.jobs):
            work = _list(j["work"])
            name = f"j{i}"
            self.define(name, "Bill", f"⟨{_tuple(work)},{_nat(j['ns'])}⟩")
            children = [_nat(c) for c in _list(j["children"])]
            if any(c >= i for c in children):
                raise ValueError("noncausal ledger")
            if j["op"] == "serial":
                grouped = (f"repeated j{c} {len(list(v))}" for c, v in groupby(children))
                expr = f"({_vec(grouped)} : List Bill).foldl serial empty"
            elif j["op"] == "parallel":
                a, b = children
                expr = f"branch rates j{a} j{b}"
            else:
                if children:
                    raise ValueError("unexpected children in a kernel")
                terms = _vec(f"t{_nat(t)}" for t in _list(j.get("terms", [])))
                extra = _list(j["extra"]) if "terms" in j else work[:2]
                expr = f"kernel rates silicon {_tuple([*extra, *work[2:6], *([0] * 7), work[13], 0, 0, 0])} {terms}"
                self.check(f"FeatureDesign.atomic {name}")
            self.check(f"{name} == {expr}")
        self.flush()
        for i, (layer, storage) in enumerate(
            zip(_list(data["layers"]), _rows(data["storage"]), strict=True)
        ):
            body = _list(layer)
            values = ",".join(str(_nat(v)) for v in body[:7])
            self.define(f"l{i}", "Cell", f"⟨{values},j{_nat(body[7])}⟩")
            refs = _vec(
                f"(t{_nat(t)},{_nat(slots)})" for t, slots in map(_list, _list(storage["terms"]))
            )
            self.check(
                f"stored l{i} {refs} {_nat(storage['host_copies'])} {_nat(storage['draft'])}"
            )
            self.cell(i, storage, _nat(body[7]))
            self.experts(
                _nat(storage["main_job"]) or _nat(body[7]), _list(_list(data["routing"])[i])
            )
        self.flush()

    def experts(self, root: int, routes: list[object]) -> None:
        # Repeated references pay once per invocation, including two
        # identical microbatches. Never deduplicate calls by job ID here.
        stats = []
        for item in routes:
            values, inputs = _list(item)
            stats.append(_tuple(_list(values)))
            args = " ".join(str(_nat(x)) for x in _list(inputs))
            self.check(f"routed {stats[-1]} {args}")
        dispatch = []
        combine = []
        tiles = []

        def visit(i: int) -> None:
            j = self.jobs[i]
            if j["op"] == "dispatch":
                dispatch.append(f"j{i}")
            elif j["op"] == "combine":
                combine.append(f"j{i}")
            elif j["op"] == "routed":
                tiles.append(_vec(f"t{_nat(k)}" for k in _list(j["terms"])))
            for v in _list(j["children"]):
                visit(_nat(v))

        visit(root)
        self.check(f"conserveExperts {_vec(stats)} {_vec(dispatch)} {_vec(combine)} {_vec(tiles)}")

    def clock(self, i: int) -> str:
        name = f"time{i}"
        if i in self.clocks:
            return name
        job = self.jobs[i]
        kids = [_nat(k) for k in _list(job["children"])]
        if job["op"] == "parallel":
            a, b = map(self.clock, kids)
            value = f"max (max ({a} r) ({b} r)) (j{i}.work.floor r)"
        elif kids:
            value = " + ".join(f"{n} * {self.clock(k)} r" for k, n in Counter(kids).items())
        else:
            value = f"max (j{i}.work.floor r) j{i}.work.fixed"
        self.lines.append(f"def {name} (r : Rates) : Nat := {value}")
        self.clocks.add(i)
        return name

    def thresholds(self, row: Record, p: str, d: str, split: bool) -> None:
        a = self.clock(_nat(_record(row["prefill"])["job"]))
        b = self.clock(_nat(_record(row["decode"])["job"]))
        window = _record(row["window_capacity_tps"])
        joint = f"(budget.simultaneous && {_bool(not split)})"
        self.check(f"windowCapacity {joint} {p} {d} budget.dtps == {_nat(window['prefill'])}")
        self.check(f"windowCapacity {joint} {d} {p} budget.ptps == {_nat(window['decode'])}")
        for lane, threshold in (
            _record(row["minimum_bandwidths"]) | {"round": row["max_collective_round_ns"]}
        ).items():
            if threshold is None and lane == "round":
                self.check(f"({p}.job.work.rounds+{d}.job.work.rounds) == 0")
                continue
            idx = (*LANES, "round").index(lane)
            value = "none" if threshold == -1 else f"(some {_nat(threshold)})"
            self.check(f"switchAt rates budget {_bool(split)} {p} {d} {a} {b} {idx} {value}")

    def phase(self, name: str, data: Record, other: Record, mesh: Record) -> str:
        def ids(obj: Record) -> list[int]:
            result = []
            for run in _list(obj["layers"]):
                v, n = _list(run)
                if _nat(n) > self.layers:
                    raise ValueError("oversized layer run")
                result.extend([_nat(v)] * _nat(n))
            return result

        xs = ids(data)
        ys = ids(other) if xs and _list(other["stages"]) else xs
        paired = list(zip(xs, ys, strict=True))
        stages = _rows(data["stages"])
        refs = []
        for j, stage in enumerate(stages):
            a, b = _nat(stage["start"]), _nat(stage["stop"])
            values = _fields(
                stage,
                (
                    "start",
                    "stop",
                    "hbm_bytes",
                    "host_bytes",
                    "state_bytes",
                    "prompt_state_bytes",
                    "boundary_bytes",
                ),
            )
            spec = f"⟨{values},j{_nat(stage['job'])},{_nat(stage['duration_ns'])}⟩"
            runs = _vec(f"⟨l{x},l{y},{len(list(group))}⟩" for (x, y), group in groupby(paired[a:b]))
            key = spec, runs
            if key not in self.seen:
                ref = f"{name}s{j}"
                self.seen[key] = ref
                self.define(ref, "Stage", spec)
                self.check(f"checkStage rates {ref} {runs}")
            refs.append(self.seen[key])
        peak = max((_nat(t["hbm_bytes"]) for t in stages), default=0)
        host = sum(_nat(t["host_bytes"]) for t in stages)
        edges = []
        for edge in _list(data["crossings"]):
            src, last, kind, size = _list(edge)
            edges.append(_tuple([src, last, get_args(Kind).index(kind), size]))
        profile = _vec(f"⟨l{x},l{y},{len(list(group))}⟩" for (x, y), group in groupby(paired))
        self.layouts[name] = (profile, _vec(edges), _nat(data["residual_bytes"]))
        pp = _nat(mesh["pp"]) if stages else 0
        if stages and mesh["cuts"]:
            self.check(f"{_nums(mesh['cuts'])} == {_nums(data['cuts'])}")
        endpoint = max((_nat(t["prompt_state_bytes"]) for t in stages), default=0)
        self.define(
            name,
            "Phase",
            f"⟨{peak},{host},{_fields(data, ('boundary_bytes', 'handoff_bytes'))},{endpoint},"
            f"j{_nat(data['job'])},{_fields(data, ('tokens_milli', 'limit_ns'))}⟩",
        )
        work = _tuple(_record(data["work"])[k] for k in _WORK)
        self.check(f"{name}.job.work.mac == {_nat(_record(data['work'])['raw_mac'])}")
        top, bot = _list(data["tps_upper"]) if data["tps_upper"] is not None else [0, 0]
        self.check(
            f"checkPhase rates {self.layers if stages else 0} {pp} {name} {_vec(refs)} "
            f"{_nums(data['cuts'])} {_vec(edges)} {_nat(data['residual_bytes'])} {work} "
            f"{_nat(data['time_ns'])} {_nat(top)} {_nat(bot)}"
        )
        return name

    def layout(self, name: str, mesh: Record, other: str = "") -> None:
        pp = _nat(mesh["pp"])
        if pp == 1 or mesh["cuts"]:
            return
        profile, edges, residual = self.layouts[name]
        wire = f"{name}.wire"
        if other:
            _, more, extra = self.layouts[other]
            edges = f"({edges} ++ {more})"
            residual += extra
            wire = f"({wire}+{other}.wire)"
        self.check(f"optimal {profile} {edges} {residual} {pp} budget.hbm {name}.hbm {wire}")

    def phases(
        self, tag: str, pre: Record, dec: Record, mesh: Record, split: bool
    ) -> tuple[str, str]:
        pm, dm = _record(mesh["prefill"]), _record(mesh["decode"])
        p = self.phase(f"p{tag}", pre, pre if split else dec, pm)
        d = self.phase(f"d{tag}", dec, dec if split else pre, dm)
        if self.gen:
            self.check(f"protectedCuts {_nums(pre['cuts'])} {_nums(dec['cuts'])} {_bool(split)}")
        self.layout(p, pm, "" if split or not self.gen else d)
        if split:
            self.layout(d, dm)
        return p, d

    def symbol(self, k: str, v: object) -> int:
        return self.symbols.setdefault((k, v), len(self.symbols))

    def code(self, k: str, v: object) -> int:
        return _nat(v) if type(v) is int else self.symbol(k, v)

    def options(self, items: Iterable[Iterable[object]]) -> str:
        pairs = []
        for key, values in items:
            k = str(key)
            pairs.append(
                f"({self.axes.index(k)},{_nums([self.code(k, v) for v in _list(values)])})"
            )
        return _vec(pairs)

    def settings(self, values: Record) -> str:
        return _vec(f"({self.axes.index(k)},{self.code(k, values[k])})" for k in sorted(values))

    def row(self, i: int, row: Record) -> None:
        topo = _nat(row["topology"])
        mesh = self.meshes[topo]
        split = mesh["mode"] == "disaggregated"
        flags = cast(Choice, _record(row["features"])) | {"disaggregate": split}
        edits = self.settings({k: v for k, v in flags.items() if v != self.baseline[k]})
        settings = self.settings(
            flags
            | mechanisms(flags)
            | cast(Choice, _record(row["quantized"]))
            | {f"{s}.{k}": _record(mesh[s])[k] for s in ("prefill", "decode") for k in _MESH}
        )
        code = _STATUS.index(str(row["can"]))
        legal = not row["conflict"]
        missing = set(_list(row["missing"]))
        pending = bool(missing)
        self.flush()
        self.check(f"({_nat(row['id'])} : Nat) == {i}")
        self.admit(row, flags)
        if legal:
            self.bind_row(row, flags)
            self.prediction(row, flags, topo)
            pre, dec = _record(row["prefill"]), _record(row["decode"])
            gaps = _vec(_gap(g) for g in _rows(row["violations"]))
            info = f"{_fields(row, ('hbm_bytes', 'host_bytes'))},{_nat(pre['time_ns'])},{_tuple(_list(row['tpot_ns']))},{gaps}"
        else:
            info = "0,0,0,⟨0,1⟩,[]"
            self.check(f"({code} : Nat) == 0")
        self.define(
            f"r{i}",
            "Row",
            f"⟨{i},{code},{_bool(legal)},{_bool(pending)},{info},{edits},{settings}⟩",
        )
        if row["screen"]:
            screen = _list(row["screen"])
            is_decode, why = map(_nat, screen[:2])
            idx = self.quant_ids[str(row["quantization"])]
            side = "d" if is_decode else "p"
            self.check(
                f"screened budget rates m{topo}{side} basis{idx} keys choices r{i} "
                f"{_nat(row['prefix_length'])} {why} {_bool(bool(is_decode))} {_tuple(screen[2:6])} "
                f"{_nat(screen[6])} {_tuple(screen[7:])}"
            )
        elif _nat(row["multiplicity"]) > 1:
            idx = self.quant_ids[str(row["quantization"])]
            self.check(
                f"rejectedBlock silicon native{idx} m{topo}p m{topo}d keys choices r{i} {_nat(row['prefix_length'])}"
            )
        if legal:
            p, d = self.phases(str(i), pre, dec, mesh, split)
            self.flush()
            self.check(
                f"checkRow rates budget m{topo}p m{topo}d {_bool(split)} {p} {d} r{i} "
                f"{_nat(flags.get('drafts', 0))} {_nat(row['commits_milli'])}"
            )
            services = (
                "hardware.host_bytes",
                "hardware.fabric_bytes_per_s",
                "hardware.ingress_bytes_per_s",
                "hardware.collective_round_ns",
                "workload.accepted_per_mille",
                "workload.draft_weight_bytes",
                "workload.draft_step_ns",
            )
            bits = _vec(_bool(k in missing) for k in services)
            structural = _bool(bool(missing.difference(services)))
            self.check(
                f"complete rates budget r{i} {p} {d} {_nat(flags.get('drafts', 0))} {bits} {structural}"
            )
            self.thresholds(row, p, d, split)
            mtp = _record(row["mtp"])
            if mtp:
                job = _nat(mtp["baseline_job"])
                self.check(f"({_nat(mtp['drafts'])} : Nat) == {_nat(flags['drafts'])}")
                self.check(f"j{job}.ns == {_nat(mtp['baseline_ns'])}")
                self.check(
                    f"checkDraft j{job}.ns {d}.job.ns {_nat(flags['drafts'])} "
                    f"{_nat(mtp['minimum_accepted'])} {_nat(mtp['minimum_per_mille'])} {_bool(mtp['possible'])}"
                )
            elif flags.get("drafts", 0):
                raise ValueError("missing speculation baseline")
            if "source_bounds" in row:
                bounds = _record(row["source_bounds"])
                a, b = _record(bounds["robust_prefill"]), _record(bounds["robust_decode"])
                pa, db = self.phases(f"o{i}", a, b, mesh, split)
                self.check(f"{p}.wire+{d}.wire == {_nat(bounds['optimistic_bytes'])}")
                self.check(f"{pa}.wire+{db}.wire == {_nat(bounds['robust_bytes'])}")
                robust_gaps = _vec(_gap(g) for g in _rows(bounds["robust_violations"]))
                hbm = f"max {pa}.hbm {db}.hbm"
                host = f"{pa}.host+{db}.host" if split else f"max {pa}.host {db}.host"
                commits = _nat(row["commits_milli"])
                status = 0 if _list(bounds["robust_violations"]) else (1 if pending else 2)
                spec = f"{{r{i} with hbm := {hbm}, host := {host}, ttft := {pa}.job.ns, tpot := ⟨{db}.job.ns*1000,{commits}⟩, gaps := {robust_gaps}, status := {status}}}"
                self.check(
                    f"checkRow rates budget m{topo}p m{topo}d {_bool(split)} {pa} {db} {spec} {_nat(flags.get('drafts', 0))} {commits}"
                )
        self.flush()

    def scope(self, data: Record, ids: list[int], fixed: bool = False) -> None:
        can, must, worth = (_record(data[k]) for k in ("can", "must", "worth"))
        rows = _vec(f"r{i}" for i in ids)
        self.check(f"{_bool(worth['quality_equivalence_assumed'])} == {_bool(len(self.quant) > 1)}")
        self.check(f"({_nums(data['plans'])} : List Nat) == {_nums(ids)}")
        if fixed:
            if self.space["prune"]:
                coverage = _vec(
                    f"(r{i},{_nat(self.plans[i]['prefix_length'])},{_nat(self.plans[i]['multiplicity'])})"
                    for i in ids
                )
                self.check(f"coveredBlocks choices {coverage} base")
            else:
                self.check(f"covered choices {rows} base")
        options = self.options(_record(must["remaining_alternatives"]).items())
        self.check(f"alternatives {rows} ({rows}.filter positive) {options}")
        self.check(f"{_bool(must['conditional'])} == {_bool(can['status'] == 'open')}")
        edits = []
        for e in _rows(must["minimal_feature_sets"]):
            i = _nat(e["plan"])
            edits.append(f"r{i}")
            self.check(f"r{i}.edits == {self.settings(_record(e['changes']))}")
        rec = _record(must["minimum_bottleneck_reduction"])
        best = f"(some ({_nat(rec['plan'])},{_gap(rec)}))" if rec else "none"
        common = _vec(_gap(g) for g in _rows(must["common_reductions"]))
        steps = []
        for step in _rows(_record(worth["switching_thresholds"])["hbm_bytes"]):
            steps.append(
                f"⟨{_nat(step['hbm_bytes'])},{_tuple(_list(step['latency_ns']))},{_nums(step['plans'])}⟩"
            )
        self.check(f"({_nums(worth['pending'])} : List Nat) == {_nums(can['open'])}")
        self.switches(_record(worth["switching_thresholds"]), ids)
        self.check(
            f"domain {_bool(self.gen)} {rows} {_STATUS.index(str(can['status']))} {_nums(can['witnesses'])} "
            f"{_nums(can['open'])} {_nums(can['excluded'])} {_nums(self.numeric)} "
            f"{self.settings(_record(must['forced_mechanisms']))} {self.settings(_record(must['minimum_values']))} "
            f"{_vec(edits)} {best} {common} {_nums(worth['pareto'])} {_vec(steps)}"
        )
        self.flush()

    def switches(self, data: Record, ids: list[int]) -> None:
        """Bind the compact, agent-facing summaries to the checked plan values."""

        def mtp(i: int, m: Record) -> str:
            return (
                "["
                + str(i)
                + ","
                + _fields(
                    m,
                    (
                        "baseline_job",
                        "baseline_ns",
                        "drafts",
                        "minimum_accepted",
                        "minimum_per_mille",
                    ),
                )
                + ","
                + str(int(_bool(m["possible"]) == "true"))
                + "]"
            )

        actual = _vec(mtp(_nat(m["plan"]), m) for m in _rows(data["mtp"]))
        expected = _vec(mtp(i, m) for i in ids if (m := _record(self.plans[i].get("mtp", {}))))
        self.check(f"({actual} : List (List Nat)) == {expected}")

        def rate(v: object) -> int:
            return 0 if v == -1 else 1 + _nat(v)

        reports = _record(data["bandwidth_bytes_per_s"])
        if set(reports) != set(_list(self.space["bandwidths"])):
            raise ValueError("bandwidth axes disagree with the declared domain")
        for lane, series in reports.items():
            actual = _vec(f"({_nat(x['plan'])},{rate(x['at'])})" for x in _rows(series))
            expected = _vec(
                f"({i},{rate(v)})"
                for i in ids
                if (v := _record(self.plans[i].get("minimum_bandwidths", {})).get(lane)) is not None
            )
            self.check(f"({actual} : List (Nat × Nat)) == {expected}")

    def emit(self) -> str:
        self.inputs()
        self.ledger()
        groups: list[list[int]] = [[] for _ in self.meshes]
        for i, row in enumerate(self.plans):
            self.row(i, row)
            groups[_nat(row["topology"])].append(i)
        for scope, ids in zip(_rows(self.data["fixed"]), groups, strict=True):
            self.scope(scope, ids, True)
        self.scope(_record(self.data["joint"]), list(range(len(self.plans))))
        self.lines.append("end Replay")
        return "\n".join(self.lines) + "\n"


def emit_lean_certificate(report: Mapping[str, object]) -> str:
    """A portable proof script requiring only the pinned Lean standard library."""
    if report.get("schema") == TRACE_SCHEMA:
        return ResidualProof(dict(report)).emit()
    if report.get("schema") == "feature-design/3":
        return IntervalProof(dict(report)).emit()
    if report.get("schema") != "feature-design/2":
        raise ValueError("expected a feature-design/2 report")
    return _source() + "\n" + _Export(dict(report)).emit()


def verify_with_lean(
    report: Mapping[str, object], *, lean: str = "lean", timeout: int = 900
) -> str:
    """Require kernel acceptance and a complete axiom audit. No native decision oracle."""
    if timeout <= 0:
        raise ValueError("Lean timeout must be positive")
    source = emit_lean_certificate(report)

    expected = re.findall(r"^#print axioms (\w+)", source, re.M)
    theorems = re.findall(r"^theorem (\w+)", source, re.M)
    if (
        len(theorems) != len(set(theorems))
        or sorted(theorems) != sorted(expected)
        or re.search(r"\b(?:sorry|admit|native_decide|axiom)\b", source)
    ):
        raise RuntimeError("unreviewed Lean proof declaration")

    def run(args: tuple[str, ...], stdin: bytes = b"") -> str:
        p = run_owned(ProcessSpec((lean, *args), Deadline.from_timeout(timeout), stdin_bytes=stdin))
        text = (p.stdout + p.stderr).decode(errors="replace")
        if p.exit_code != 0 or p.timed_out or p.stdout_truncated or p.stderr_truncated:
            raise RuntimeError(f"Lean verification failed ({p.outcome}): {text[-4500:]}")
        return text

    version = run(("--version",))
    if "version 4.14.0," not in version:
        raise RuntimeError(f"Lean 4.14.0 required, found {version.strip()}")
    result = run(("-s131072", "--stdin"), source.encode())
    audits = re.findall(
        r"^'([\w.]+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
        result,
        re.M,
    )
    if [name.split(".")[-1] for name, _ in audits] != expected or not expected:
        raise RuntimeError("incomplete Lean axiom audit")
    if any(
        set(re.findall(r"[\w.]+", names)) - {"propext", "Quot.sound", "Classical.choice"}
        for _, names in audits
    ):
        raise RuntimeError("nonstandard Lean axiom dependency")
    if report.get("schema") == TRACE_SCHEMA:
        return f"Lean 4.14.0 accepted {len(_list(report['events']))} events, {len(audits)} axiom audits"
    return f"Lean 4.14.0 accepted {len(_list(report['plans']))} plans, {len(audits)} axiom audits"
