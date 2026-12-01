# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Check Sim feature ownership, causal effects, and receipt fidelity."""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from typing import NamedTuple

if __package__:
    from . import check_sim_hub_dag as dag
else:
    import check_sim_hub_dag as dag

RULES = {
    "F1": "ZERO_ORPHAN_STACK_BINDINGS",
    "F2": "ZERO_UNDECLARED_FEATURE_PROBES",
    "F3": "ZERO_INVALID_UPSTREAM_ADDITIONAL_KEYS",
    "F4": "ZERO_DECLARATIVE_FEATURE_REPORTING",
    "F5": "ZERO_SHADOW_SURFACE_FEATURE_LOGIC",
    "F6": "ZERO_LOSSY_OPTION_ALLOWLISTS",
    "F7": "ZERO_DEAD_SOFTWARE_FEATURE_FIELDS",
    "F8": "PURE_HARDWARE_PRIMITIVE_DATA_BOUNDARY",
    "F9": "100PCT_CAUSAL_ON_VS_OFF_EFFECT",
    "F10": "100PCT_RECEIPT_REPORT_BIJECTION",
    "F11": "100PCT_FAIL_CLOSED_MUTEX_AND_PURE_REGRESSIONS",
}
HUB_PROBES = {"hub/spine.py", "hub/lowering.py", "hub/evaluator.py"}
PROBE_PREFIXES = (
    "prediction/transforms", "prediction/spine", "prediction/rewrite", "prediction/fusion",
    "prediction/sharding", "prediction/frontend", "rewrite/", "optimization/", "sweep/",
)
KERNEL_PROBES = {"lowerings", "force_eplb_source", "sequence_parallel"}
INVALID_KEYS = {"enable_mega_moe", "force_eplb", "enable_eplb", "enable_group_send"}
LOSSY_NAMES = {"_COMPOSE_PASSTHROUGH_KEYS", "_COMPOSE_FORWARD_KEYS"}
DEAD_SCRIPT_KEYS = {"script_additional_config", "script_compilation_config"}
DATA_NAMESPACES = {"profiles", "primitives", "abi", "model_configs", "checkpoints", "stacks"}
BLACKBOX_KEYS = {"speedup_factor", "fusion_discount", "op_latency_lut", "attainment_ratios_vs_ascendc_l0"}
CONSUMERS = ("hub/graph_rewrite.py", "hub/abi_resolver.py", "prediction/frontend", "prediction/sharding")
TRACKS = {"eager", "shipping", "proposed", "target"}
ROLES = {"colocated", "pd_prefill", "pd_decode"}
MUTEX_IDS = {f"MX-{number:02d}" for number in range(1, 16)}
PURE_IDS = {"PURE-002", "PURE-003", "PURE-007", "PURE-010", "PURE-011"}


class Finding(NamedTuple):
    rule: str
    path: str
    line: int
    detail: str


@dataclass(frozen=True, slots=True)
class Execution:
    """Observable plan, timing and reporting values for one actual evaluation."""

    op_ids: tuple[str, ...]
    physical_bytes: tuple[int, ...]
    stream_assignments: tuple[str, ...]
    capture_modes: tuple[str, ...]
    duration_us: tuple[float, ...]
    executed_ids: frozenset[str]
    unexecuted: tuple[tuple[str, str | None], ...]
    exported_ids: frozenset[str]
    active_launch_flags: frozenset[str]
    parsed_flags: frozenset[str]
    codec_verified: bool

    def physics(self) -> tuple:
        return self.op_ids, self.physical_bytes, self.stream_assignments, self.capture_modes, self.duration_us


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    track: str
    role: str
    run: Callable[[tuple[str, ...]], Execution]


@dataclass(frozen=True, slots=True)
class Oracle:
    """Executable fixtures. Regressions assert their expected physics and raise on failure."""

    causal: Mapping[str, Case]
    receipts: tuple[Case, ...]
    mutex: Mapping[str, Callable[[], object]]
    regressions: Mapping[str, Callable[[], None]]


def assigned_values(node: ast.AST) -> Iterator[tuple[str, ast.AST]]:
    match node:
        case ast.Assign(targets=targets, value=value):
            for target in targets:
                yield dag.dotted(target), value
        case ast.AnnAssign(target=target, value=value) if value is not None:
            yield dag.dotted(target), value
        case ast.NamedExpr(target=target, value=value):
            yield dag.dotted(target), value


def string_values(node: ast.AST) -> set[str]:
    return {value for child in ast.walk(node) if (value := dag.literal(child))}


def registry_ids(node: ast.AST) -> set[str]:
    match node:
        case ast.Dict(keys=keys, values=values):
            return {key for item in keys if (key := dag.literal(item))}.union(
                *(registry_ids(value) for key, value in zip(keys, values, strict=True) if key is None)
            )
        case ast.List(elts=items) | ast.Tuple(elts=items) | ast.Set(elts=items):
            return set().union(*(registry_ids(item) for item in items))
        case ast.Call(args=args, keywords=keywords):
            return registry_ids(args[0]) if args else set().union(*(registry_ids(kw) for kw in keywords))
        case ast.DictComp(key=key, generators=generators):
            return registry_ids(key).union(*(registry_ids(gen.iter) for gen in generators))
        case ast.keyword(arg="feature_id", value=value):
            return {name} if (name := dag.literal(value)) else set()
        case ast.Constant(value=str() as value):
            return {value}
        case _:
            return set().union(*(registry_ids(child) for child in ast.iter_child_nodes(node)))


def declared_ids(trees: Mapping[str, ast.Module], name: str) -> set[str]:
    identifiers = set()
    for tree in trees.values():
        for node in tree.body:
            for target, value in assigned_values(node):
                if target == name:
                    identifiers.update(registry_ids(value) if name == "FEATURE_REGISTRY" else string_values(value))
            if isinstance(node, ast.ClassDef) and node.name == name:
                identifiers.update(dag.literal(value) for item in node.body for _, value in assigned_values(item))
    return identifiers - {""}


def binding_consumers(trees: Mapping[str, ast.Module]) -> set[str]:
    ids = set()
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if path.startswith(CONSUMERS) and isinstance(node, (ast.Compare, ast.Call, ast.Subscript, ast.Dict, ast.MatchValue)):
                ids.update(string_values(node))
            if isinstance(node, ast.keyword) and node.arg == "declared_feature_flags":
                ids.update(string_values(node.value))
    return ids


def feature_probes(path: str, families: frozenset[str]) -> bool:
    prefix = "prediction/operators/"
    if path.startswith(prefix):
        return path[len(prefix):].split("/", 1)[0].removesuffix(".py") in families
    return path in HUB_PROBES or path.startswith(PROBE_PREFIXES)


def access(node: ast.AST) -> tuple[ast.AST | None, str]:
    match node:
        case ast.Subscript(value=value, slice=key):
            return value, dag.literal(key)
        case ast.Call(func=ast.Attribute(value=value, attr=method), args=[key, *_]) if method in {
            "get", "pop", "setdefault", "__getitem__", "__setitem__",
        }:
            return value, dag.literal(key)
        case _:
            return None, ""


def source_tags(node: ast.AST | None, aliases: Mapping[str, set[str]]) -> set[str]:
    match node:
        case ast.Name(id=name):
            return {name} | aliases.get(name, set())
        case ast.Attribute(value=value, attr=attr):
            return {attr, *(f"{tag}.{attr}" for tag in source_tags(value, aliases))}
        case ast.Call(func=ast.Name(id="dict"), args=[value, *_]):
            return source_tags(value, aliases)
        case ast.AST():
            _, key = access(node)
            return {key} if key else set()
        case _:
            return set()


def collect_aliases(nodes: list[ast.AST]) -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {}
    sources = {"additional_config", "feature_track_report", "runtime", "kernels", "parallel", "par"}
    assignments = [assignment for node in nodes for assignment in assigned_values(node) if assignment[0]]
    while True:
        before = sum(map(len, aliases.values()))
        for name, value in assignments:
            tags = source_tags(value, aliases)
            aliases.setdefault(name, set()).update(tags & sources)
            if any(tag.endswith("runtime.metadata") for tag in tags):
                aliases[name].add("runtime.metadata")
        if before == sum(map(len, aliases.values())):
            return aliases


def additional_keys(node: ast.AST, aliases: Mapping[str, set[str]]) -> set[str]:
    match node:
        case ast.Dict():
            return {dag.literal(key) for key in node.keys}
        case ast.Call(func=ast.Name(id="dict"), keywords=keywords):
            return {kw.arg for kw in keywords if kw.arg}
        case ast.Call(func=ast.Attribute(value=base, attr="update"), args=args, keywords=keywords):
            if "additional_config" in source_tags(base, aliases):
                return {kw.arg for kw in keywords if kw.arg}.union(*(additional_keys(arg, aliases) for arg in args))
    return set()


def invalid_additional_keys(node: ast.AST, receiver: set[str], key: str, aliases: Mapping[str, set[str]]) -> set[str]:
    keys = {key} if "additional_config" in receiver else set()
    keys.update(*(additional_keys(value, aliases) for target, value in assigned_values(node)
                  if target.split(".")[-1] == "additional_config" or "additional_config" in aliases.get(target, set())))
    match node:
        case ast.keyword(arg="additional_config", value=value):
            keys.update(additional_keys(value, aliases))
        case ast.Dict(keys=fields, values=values):
            keys.update(*(additional_keys(value, aliases) for field, value in zip(fields, values, strict=True)
                          if dag.literal(field) == "additional_config"))
        case ast.Assign(targets=targets, value=value):
            if any(access(target)[1] == "additional_config" for target in targets):
                keys.update(additional_keys(value, aliases))
        case ast.Call():
            keys.update(additional_keys(node, aliases))
    return INVALID_KEYS & keys


def source_findings(
    path: str, tree: ast.Module, feature_ids: set[str], families: frozenset[str],
) -> Iterator[Finding]:
    module = f"{dag.SIM}.{path.removesuffix('.py').replace('/', '.')}"
    reporting = any(dag.within(module, prefix) for prefix in dag.PROJECTIONS | dag.SURFACES)
    shadow = reporting and path.startswith(("cli/", "public/", "reporting.py", "export/"))
    scan_probes = feature_probes(path, families)
    nodes = list(ast.walk(tree))
    aliases = collect_aliases(nodes)
    for node in nodes:
        base, key = access(node)
        receiver = source_tags(base, aliases)
        string = dag.literal(node)
        match node:
            case ast.Attribute(attr=attr, ctx=ast.Load()):
                tags = source_tags(node, aliases)
            case _:
                attr, tags = "", set()
        if scan_probes and (
            (tags & {"runtime.metadata", "rt.metadata"} or attr in {"additional_config", "feature_track_report"})
            or key in {"additional_config", "feature_track_report"}
            or key == "metadata" and "runtime" in receiver
            or key in KERNEL_PROBES and "kernels" in receiver
            or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            and node.id in {"additional_config", "feature_track_report"}
        ):
            yield Finding("F2", path, node.lineno, key or dag.dotted(node))
        for invalid in sorted(invalid_additional_keys(node, receiver, key, aliases)):
            yield Finding("F3", path, node.lineno, invalid)
        if reporting and (key == "feature_track_report" or attr == "feature_track_report" or stack_path(node, string)):
            yield Finding("F4", path, node.lineno, key or attr or "stack manifest path")
        if shadow and (string in feature_ids or shadow_branch(node)):
            yield Finding("F5", path, node.lineno, string or "surface feature exclusion or conflict")
        if (
            key == "dcp" and receiver & {"par", "parallel"}
            or string in DEAD_SCRIPT_KEYS or dag.dotted(node).split(".")[-1] in LOSSY_NAMES
        ):
            yield Finding("F6", path, node.lineno, key or string or dag.dotted(node))


def stack_path(node: ast.AST, value: str) -> bool:
    if "_data/stacks" in value.replace("\\", "/"):
        return True
    if isinstance(node, (ast.BinOp, ast.Call, ast.JoinedStr)):
        parts = string_values(node)
        return {"_data", "stacks"} <= parts or any("_data/stacks" in part for part in parts)
    return False


def shadow_branch(node: ast.AST) -> bool:
    match node:
        case ast.If(test=test) | ast.IfExp(test=test):
            return any(dag.dotted(part).split(".")[-1] in {
                "exclude_optimizations", "excluded_mechanisms", "feature_conflicts", "excluded_features",
            } for part in ast.walk(test))
        case _:
            return False


def feature_fields(trees: Mapping[str, ast.Module]) -> dict[str, set[str]]:
    fields: dict[str, set[str]] = {}
    definitions = [node for path, tree in trees.items() if path.startswith(("ir/", "schema/"))
                   for node in tree.body]
    enum_types = {"bool", "Literal"}
    for node in definitions:
        if isinstance(node, ast.ClassDef) and any(dag.dotted(base).endswith("Enum") for base in node.bases):
            enum_types.add(node.name)
    while True:
        before = len(enum_types)
        for node in definitions:
            for target, value in assigned_values(node):
                if annotation_names(value) & enum_types:
                    enum_types.add(target)
        if before == len(enum_types):
            break
    for path, tree in trees.items():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in {"Software", "ResolvedFeaturePlan"}:
                fields.setdefault(path, set()).update(
                    field.target.id for field in node.body
                    if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                    and not field.target.id.startswith("_") and field.target.id != "schema_version"
                    and annotation_names(field.annotation) & enum_types
                )
    return fields


def annotation_names(node: ast.AST) -> set[str]:
    match node:
        case ast.Name() | ast.Attribute():
            return {dag.dotted(node).split(".")[-1]}
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            return annotation_names(left) | annotation_names(right)
        case ast.Subscript(value=value, slice=item):
            names = annotation_names(value)
            return names | annotation_names(item) if names & {"Optional", "Union", "Annotated"} else names
        case ast.Tuple(elts=items):
            return set().union(*(annotation_names(item) for item in items))
        case _:
            return set()


def feature_readers(trees: Mapping[str, ast.Module]) -> set[str]:
    return {
        name for path, tree in trees.items()
        if not path.startswith(("schema/", "ir/", "compose/")) and path != "rewrite/_stack.py"
        for node in ast.walk(tree)
        for name in (
            node.attr if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) else "",
        ) if name
    }


def stack_findings(
    path: str, data: object, features: set[str], passes: set[str], consumers: set[str],
) -> Iterator[Finding]:
    match data:
        case dict():
            feature = data.get("feature_id", data.get("mechanism_id"))
            for key in ("feature_id", "mechanism_id", "lowering_pass_id"):
                if key in data and data[key] not in (features if key != "lowering_pass_id" else passes):
                    yield Finding("F1", path, 0, f"unknown {key} {data[key]!r}")
            if feature and feature not in consumers:
                yield Finding("F1", path, 0, f"unconsumed feature {feature!r}")
            if "lowering_pass_id" in data and data["lowering_pass_id"] not in consumers:
                yield Finding("F1", path, 0, f"unconsumed pass {data['lowering_pass_id']!r}")
            for value in data.values():
                yield from stack_findings(path, value, features, passes, consumers)
        case list():
            for value in data:
                yield from stack_findings(path, value, features, passes, consumers)


def data_findings(sim: Path, trees: Mapping[str, ast.Module], features: set[str]) -> Iterator[Finding]:
    passes = declared_ids(trees, "CanonicalPassId")
    consumers = binding_consumers(trees)
    data_root = sim / "_data"
    if not list((data_root / "stacks").glob("*.json")) or not features or not passes:
        yield Finding("F1", "_data/stacks", 0, "stack manifests, FEATURE_REGISTRY and CanonicalPassId are required")
    for path in sorted(data_root.rglob("*.json")):
        relative = path.relative_to(data_root)
        namespace = relative.parts[0]
        report_path = f"_data/{relative.as_posix()}"
        if namespace not in DATA_NAMESPACES:
            yield Finding("F8", report_path, 0, "unknown data namespace")
        data = json.loads(path.read_bytes())
        if namespace == "stacks":
            yield from stack_findings(report_path, data, features, passes, consumers)
        for key, location in dag.json_keys(data):
            if key.casefold() in BLACKBOX_KEYS:
                yield Finding("F8", report_path, 0, location)


def read_sources(sim: Path) -> dict[str, ast.Module]:
    trees = {path.relative_to(sim).as_posix(): ast.parse(path.read_bytes(), filename=str(path))
             for path in sorted(sim.rglob("*.py"))}
    if not trees:
        raise ValueError(f"No Python modules under {sim}")
    return trees


def static_findings(
    sim: Path, trees: Mapping[str, ast.Module], features: set[str], mode: str,
    ratcheted_families: frozenset[str],
) -> Iterator[Finding]:
    if mode == "baseline":
        for path, tree in trees.items():
            if path.startswith("prediction/operators/") and feature_probes(path, ratcheted_families):
                yield from (item for item in source_findings(path, tree, features, ratcheted_families)
                            if item.rule == "F2")
        return
    families = dag.ALL_LEAF_FAMILIES if mode == "all" else ratcheted_families
    for path, tree in trees.items():
        yield from source_findings(path, tree, features, families)
    readers = feature_readers(trees)
    for path, fields in feature_fields(trees).items():
        for field in sorted(fields - readers):
            yield Finding("F7", path, 0, f"unread feature field {field}")
    yield from data_findings(sim, trees, features)


def receipt_errors(run: Execution) -> Iterator[str]:
    if run.exported_ids != run.executed_ids:
        yield "exported mechanisms differ from executed receipt"
    if any(not reason or not reason.strip() or name in run.executed_ids for name, reason in run.unexecuted):
        yield "declared-but-unexecuted feature lacks an unmatched reason or appears as executed"
    if not run.codec_verified or run.active_launch_flags != run.parsed_flags:
        yield "launch codec lost active flags or failed verification"


def coverage_errors(actual: set[str], expected: set[str], label: str) -> Iterator[str]:
    if actual != expected:
        yield f"{label} coverage missing={sorted(expected - actual)} unexpected={sorted(actual - expected)}"


def causal_findings(features: set[str], oracle: Oracle) -> Iterator[Finding]:
    for error in coverage_errors(set(oracle.causal), features, "causal feature"):
        yield Finding("F9", "oracle", 0, error)
    for feature, case in sorted(oracle.causal.items()):
        on, off = case.run(()), case.run((feature,))
        if feature not in on.executed_ids or feature in off.executed_ids or on.physics() == off.physics():
            yield Finding("F9", case.name, 0, f"{feature} has no causal on/off execution delta")
        for run in (on, off):
            for error in receipt_errors(run):
                yield Finding("F10", case.name, 0, error)


def behavioral_findings(features: set[str], oracle: Oracle) -> Iterator[Finding]:
    if not features:
        yield Finding("F9", "oracle", 0, "FEATURE_REGISTRY is missing or empty")
    yield from causal_findings(features, oracle)
    for actual, expected, label in (
        ({case.track for case in oracle.receipts}, TRACKS, "receipt track"),
        ({case.role for case in oracle.receipts}, ROLES, "receipt role"),
    ):
        for error in coverage_errors(actual, expected, label):
            yield Finding("F10", "oracle", 0, error)
    for case in oracle.receipts:
        for error in receipt_errors(case.run(())):
            yield Finding("F10", case.name, 0, error)
    yield from regression_findings(oracle)


def regression_findings(oracle: Oracle) -> Iterator[Finding]:
    for actual, expected, label in (
        (set(oracle.mutex), MUTEX_IDS, "mutex"), (set(oracle.regressions), PURE_IDS, "PURE regression"),
    ):
        for error in coverage_errors(actual, expected, label):
            yield Finding("F11", "oracle", 0, error)
    for mutex, run in sorted(oracle.mutex.items()):
        try:
            run()
        except ValueError as error:
            if str(error).partition(":")[0].strip() != mutex:
                yield Finding("F11", mutex, 0, f"wrong rejection: {error}")
        else:
            yield Finding("F11", mutex, 0, "invalid configuration was accepted")
    for regression, run in sorted(oracle.regressions.items()):
        try:
            run()
        except (AssertionError, ValueError) as error:
            yield Finding("F11", regression, 0, str(error) or "regression assertion failed")


def audit(
    root: Path, mode: str, oracle: Oracle | None = None,
    *, ratcheted_families: frozenset[str] = dag.REFACTORED_LEAF_FAMILIES,
) -> list[Finding]:
    sim = root / dag.SIM_PATH
    trees = read_sources(sim)
    features = declared_ids(trees, "FEATURE_REGISTRY")
    findings = set()
    if mode != "behavioral":
        findings.update(static_findings(sim, trees, features, mode, ratcheted_families))
    if mode in {"all", "behavioral"}:
        if oracle is None:
            findings.update(Finding(rule, "oracle", 0, "missing executable feature oracle")
                            for rule in ("F9", "F10", "F11"))
        else:
            findings.update(behavioral_findings(features, oracle))
    return sorted(findings)


def self_test() -> None:
    from dataclasses import replace
    from functools import partial

    good = Execution(("fused",), (128,), ("cube",), ("full",), (1.0,), frozenset({"fused"}), (),
                     frozenset({"fused"}), frozenset({"fused"}), frozenset({"fused"}), True)
    off = replace(good, op_ids=("unfused",), executed_ids=frozenset(), exported_ids=frozenset(),
                  active_launch_flags=frozenset(), parsed_flags=frozenset())

    def run(excluded: tuple[str, ...]) -> Execution:
        return off if "fused" in excluded else good

    def reject(mutex: str) -> None:
        raise ValueError(mutex)

    def regression() -> None:
        assert run(("fused",)).op_ids == ("unfused",)

    case = Case("fused", "shipping", "colocated", run)
    oracle = Oracle(
        {"fused": case}, tuple(replace(case, track=track, role=role) for track in TRACKS for role in ROLES),
        {mutex: partial(reject, mutex) for mutex in MUTEX_IDS}, dict.fromkeys(PURE_IDS, regression),
    )
    with TemporaryDirectory(prefix="sim-feature-truth-") as directory:
        root = Path(directory)
        sim = root / dag.SIM_PATH
        files = {
            "ir/feature_plan.py": 'CanonicalPassId = Literal["fusion"]\n',
            "hub/feature_resolver.py": 'FEATURE_REGISTRY = {"fused": object()}\n',
            "hub/graph_rewrite.py": 'lower("fused", "fusion")\n',
            "_data/stacks/stack.json": '{"bindings": [{"feature_id": "fused", "lowering_pass_id": "fusion"}]}',
        }
        write_fixture(sim, files)
        assert not audit(root, "all", oracle)
        write_fixture(sim, {
            "_data/stacks/stack.json": '{"feature_id": "unknown", "speedup_factor": 2}',
            "hub/spine.py": 'config = runtime.metadata\n',
            "compose/ingress.py": 'additional_config = {"enable_mega_moe": True}\n',
            "reporting.py": 'name = "fused"\nproject(metadata["feature_track_report"])\n',
            "cli/compose.py": '_COMPOSE_FORWARD_KEYS = ("tp",)\n',
            "schema/case.py": 'class Software:\n    unused: bool = False\n',
        })
        bad = replace(oracle, causal={}, receipts=(), mutex={}, regressions={})
        assert {item.rule for item in audit(root, "all", bad)} == set(RULES)


def write_fixture(sim: Path, files: Mapping[str, str]) -> None:
    for relative, text in files.items():
        path = sim / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=dag.REPO_ROOT)
    parser.add_argument("--mode", choices=("baseline", "static", "behavioral", "all"), default="baseline")
    parser.add_argument("--oracle", type=Path, help="Python fixture suite exporting an ORACLE instance")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-report", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("SIM_FEATURE_TRUTH_SELF_TEST=PASS")
        return 0
    try:
        oracle_path = args.oracle or args.root / "tests/sim/feature_truth_oracle.py"
        oracle = run_path(str(oracle_path))["ORACLE"] if args.oracle or (
            args.mode in {"all", "behavioral"} and oracle_path.is_file()
        ) else None
        findings = audit(args.root.resolve(), args.mode, oracle)
        verdict = "FAIL" if findings else "PASS"
        if args.json_report:
            payload = {"status": verdict, "mode": args.mode, "findings": [entry._asdict() for entry in findings]}
            args.json_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except TimeoutError:
        raise
    except (OSError, SyntaxError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"SIM_FEATURE_TRUTH_SCAN_ERROR {error}\n")
    for rule, path, line, detail in findings:
        print(f"{path}:{line} {rule} {RULES[rule]} {detail}")
    print(f"SIM_FEATURE_TRUTH_VERDICT={verdict} mode={args.mode} findings={len(findings)}")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
