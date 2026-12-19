# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for manifest-scoped plugins_gen (P0-1) and DSH/OC/Codex/Optimize templates (P1-10..P1-13)."""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path
from string import Template

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import plugins_gen
from mindie_agent.install.api import ALL_HOST_IDS

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATED_ROOT = REPO_ROOT / "plugins" / "generated"


@pytest.mark.tier0
def test_p0_1_refuses_non_empty_unowned_dir_and_docs_without_modifications(tmp_path: Path) -> None:
    """P0-1: compile_all_plugins refuses unowned non-empty dirs (e.g. docs/) before touching files."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    arch_md = docs_dir / "architecture.md"
    arch_md.write_text("# Architecture\n", encoding="utf-8", newline="\n")
    nested = docs_dir / "guides" / "keep.md"
    nested.parent.mkdir()
    nested.write_text("keep\n", encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match=r"\.mindie-plugins-manifest\.json"):
        plugins_gen.compile_all_plugins(docs_dir, check_only=False)

    assert arch_md.read_text(encoding="utf-8") == "# Architecture\n"
    assert nested.read_text(encoding="utf-8") == "keep\n"
    assert sorted(p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*") if p.is_file()) == [
        "architecture.md",
        "guides/keep.md",
    ]

    # Real repo docs/ must also be refused before writing or deleting anything.
    real_docs = REPO_ROOT / "docs"
    if real_docs.is_dir() and any(real_docs.iterdir()):
        with pytest.raises(ValueError, match=r"\.mindie-plugins-manifest\.json"):
            plugins_gen.compile_all_plugins(real_docs, check_only=False)


@pytest.mark.tier0
@pytest.mark.parametrize(
    "bad_manifest",
    [
        "not-json{{{",
        json.dumps({"schema": "wrong/1", "generator": "mindie_agent.install.plugins_gen", "files": []}),
        json.dumps({"schema": plugins_gen.PLUGINS_MANIFEST_SCHEMA, "generator": "other", "files": []}),
        json.dumps({"schema": plugins_gen.PLUGINS_MANIFEST_SCHEMA, "generator": "mindie_agent.install.plugins_gen", "files": ["../escape.txt"]}),
        json.dumps({"schema": plugins_gen.PLUGINS_MANIFEST_SCHEMA, "generator": "mindie_agent.install.plugins_gen", "files": ["/etc/passwd"]}),
        json.dumps({"schema": plugins_gen.PLUGINS_MANIFEST_SCHEMA, "generator": "mindie_agent.install.plugins_gen", "files": [plugins_gen.PLUGINS_MANIFEST_FILENAME]}),
    ],
    ids=["corrupt-json", "wrong-schema", "wrong-generator", "dotdot-traversal", "abs-path", "self-manifest"],
)
def test_p0_1_refuses_corrupt_or_unsafe_manifest(tmp_path: Path, bad_manifest: str) -> None:
    """P0-1: corrupt, unrecognized, or traversal-bearing manifests are rejected before mutation."""
    out_dir = tmp_path / "target"
    out_dir.mkdir()
    user_file = out_dir / "precious.txt"
    user_file.write_text("do-not-delete\n", encoding="utf-8", newline="\n")
    (out_dir / plugins_gen.PLUGINS_MANIFEST_FILENAME).write_text(
        bad_manifest, encoding="utf-8", newline="\n"
    )

    with pytest.raises(ValueError):
        plugins_gen.compile_all_plugins(out_dir, check_only=False)

    assert user_file.read_text(encoding="utf-8") == "do-not-delete\n"


@pytest.mark.tier0
def test_p0_1_refuses_non_directory_and_symlink_output_dir(tmp_path: Path) -> None:
    """P0-1: regular files and symlinked output_dir targets are rejected before writes."""
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("hello\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="non-directory"):
        plugins_gen.compile_all_plugins(reg_file, check_only=False)
    assert reg_file.read_text(encoding="utf-8") == "hello\n"

    real_dir = tmp_path / "real_docs"
    real_dir.mkdir()
    (real_dir / "a.md").write_text("keep\n", encoding="utf-8", newline="\n")
    link_dir = tmp_path / "link_out"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="non-directory"):
        plugins_gen.compile_all_plugins(link_dir, check_only=False)
    assert (real_dir / "a.md").read_text(encoding="utf-8") == "keep\n"


@pytest.mark.tier0
def test_p0_1_manifest_scoped_pruning_idempotence_and_check_mode(tmp_path: Path) -> None:
    """P0-1: compile writes manifest, is idempotent, prunes only prior manifest files, and --check verifies zero drift."""
    out_dir = tmp_path / "gen_out"

    r1 = plugins_gen.compile_all_plugins(out_dir, check_only=False)
    assert r1.ok is True
    assert plugins_gen.PLUGINS_MANIFEST_FILENAME in r1.files_written
    manifest_path = out_dir / plugins_gen.PLUGINS_MANIFEST_FILENAME
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_doc["schema"] == plugins_gen.PLUGINS_MANIFEST_SCHEMA
    assert manifest_doc["generator"] == "mindie_agent.install.plugins_gen"
    assert manifest_doc["hosts"] == list(ALL_HOST_IDS)
    assert len(manifest_doc["files"]) > 0
    assert plugins_gen.PLUGINS_MANIFEST_FILENAME not in manifest_doc["files"]

    # Idempotent second run writes 0 files and check_only passes with 0 drift.
    r2 = plugins_gen.compile_all_plugins(out_dir, check_only=False)
    assert r2.ok is True
    assert r2.files_written == ()

    chk_ok = plugins_gen.compile_all_plugins(out_dir, check_only=True)
    assert chk_ok.ok is True
    assert chk_ok.drifted_files == ()
    assert chk_ok.extra_files == ()

    # Add BOTH an unowned user file AND a stale manifest-tracked file.
    unowned_root = out_dir / "user_notes.txt"
    unowned_nested = out_dir / "user_dir" / "keep.md"
    unowned_nested.parent.mkdir(parents=True)
    unowned_root.write_text("user root\n", encoding="utf-8", newline="\n")
    unowned_nested.write_text("user nested\n", encoding="utf-8", newline="\n")

    stale_rel = "legacy_host/obsolete/old_plugin.json"
    stale_file = out_dir / stale_rel
    stale_file.parent.mkdir(parents=True)
    stale_file.write_text("{}\n", encoding="utf-8", newline="\n")

    manifest_doc["files"] = sorted([*manifest_doc["files"], stale_rel])
    manifest_path.write_text(
        json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Re-compile: must delete ONLY stale_rel (+ its empty parent dirs) and NEVER delete unowned files!
    r3 = plugins_gen.compile_all_plugins(out_dir, check_only=False)
    assert r3.ok is True
    assert not stale_file.exists()
    assert not (out_dir / "legacy_host").exists()
    assert unowned_root.read_text(encoding="utf-8") == "user root\n"
    assert unowned_nested.read_text(encoding="utf-8") == "user nested\n"

    # check_only catches extra unowned files & missing/drifted manifest without writing.
    chk_extra = plugins_gen.compile_all_plugins(out_dir, check_only=True)
    assert chk_extra.ok is False
    assert "user_notes.txt" in chk_extra.extra_files

    unowned_root.unlink()
    unowned_nested.unlink()
    unowned_nested.parent.rmdir()
    manifest_path.unlink()
    chk_missing_manifest = plugins_gen.compile_all_plugins(out_dir, check_only=True)
    assert chk_missing_manifest.ok is False
    assert plugins_gen.PLUGINS_MANIFEST_FILENAME in chk_missing_manifest.drifted_files
    assert not manifest_path.exists()

    # Committed plugins/generated/ has manifest and 0 drift.
    repo_chk = plugins_gen.compile_all_plugins(GENERATED_ROOT, check_only=True)
    assert repo_chk.ok is True, f"drift={repo_chk.drifted_files} extra={repo_chk.extra_files}"
    assert (GENERATED_ROOT / plugins_gen.PLUGINS_MANIFEST_FILENAME).is_file()


@pytest.mark.tier0
def test_p1_10_dsh_index_mjs_surfaces_import_attach_and_dispose_errors() -> None:
    """P1-10: generated dsh/index.mjs logs and propagates import/attach failures instead of swallowing them."""
    index_mjs = GENERATED_ROOT / "dsh" / "index.mjs"
    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")
    probe_js = f"""
const mod = await import({json.dumps(index_mjs.resolve().as_uri())});
const logs = [];
const makeLoggerCtx = (extra = {{}}) => ({{
  logger: (scope) => ({{ error: (msg) => logs.push({{ scope, msg }}) }}),
  agents: {{ list: () => [] }},
  on: () => {{}},
  effect: () => {{}},
  ...extra,
}});

// 1. Import failure must log via host logger AND reject (never silently return).
let importRejected = false;
try {{
  await mod.apply(makeLoggerCtx(), {{ mcpPluginUrl: "file:///nonexistent-mindie-dsh-plugin-000.mjs" }});
}} catch (err) {{
  importRejected = Boolean(err);
}}

// 2. Initial attach failure must log AND reject out of apply().
const stubUrl = "data:text/javascript,export function apply() {{}}";
let attachRejected = false;
try {{
  await mod.apply(
    makeLoggerCtx({{
      agents: {{
        list: () => [{{
          session: {{ id: "s-fail" }},
          ctx: {{ plugin: async () => {{ throw new Error("attach boom"); }} }},
        }}],
      }},
    }}),
    {{ mcpPluginUrl: stubUrl }},
  );
}} catch (err) {{
  attachRejected = String(err.message).includes("attach boom");
}}

// 3. Async agent/created attach error & effect dispose error must log (not silently swallowed).
const handlers = {{}};
let cleanupFn = null;
const retOk = await mod.apply(
  makeLoggerCtx({{
    agents: {{
      list: () => [{{
        session: {{ id: "s-ok" }},
        ctx: {{
          plugin: async () => ({{
            dispose: async () => {{ throw new Error("dispose boom"); }},
          }}),
        }},
      }}],
    }},
    on: (ev, fn) => {{ handlers[ev] = fn; }},
    effect: (fn) => {{ cleanupFn = fn(); }},
  }}),
  {{ mcpPluginUrl: stubUrl }},
);
await handlers["agent/created"]({{
  agent: {{
    session: {{ id: "s-async-fail" }},
    ctx: {{ plugin: async () => {{ throw new Error("async attach boom"); }} }},
  }},
}});
let ready;
const fiberReady = new Promise((resolve) => {{ ready = resolve; }});
let attached = false;
const attaching = handlers["agent/created"]({{
  agent: {{
    session: {{ id: "s-wait" }},
    ctx: {{ plugin: async () => ({{ await: () => fiberReady }}) }},
  }},
}});
attaching.then(() => {{ attached = true; }});
await new Promise((resolve) => setImmediate(resolve));
const waitedForFiber = !attached;
ready();
await attaching;
if (typeof cleanupFn === "function") await cleanupFn();

console.log(JSON.stringify({{
  importRejected,
  attachRejected,
  retOkIsUndefined: retOk === undefined,
  waitedForFiber,
  logMessages: logs.map((x) => x.msg),
}}));
"""
    proc = run_owned(
        ProcessSpec((node_bin, "--input-type=module", "-e", probe_js), Deadline.from_timeout(15))
    )
    assert proc.exit_code == ExitCode.OK, f"Node DSH probe failed: {proc}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["importRejected"] is True
    assert data["attachRejected"] is True
    assert data["retOkIsUndefined"] is True
    assert data["waitedForFiber"] is True
    msgs = data["logMessages"]
    assert any("import failed" in m for m in msgs), msgs
    assert any("attach failed" in m and "attach boom" in m for m in msgs), msgs
    assert any("attach failed" in m and "async attach boom" in m for m in msgs), msgs
    assert any("dispose failed" in m and "dispose boom" in m for m in msgs), msgs


@pytest.mark.tier0
def test_p1_11_oc_index_mjs_v2_only_plugin_define_contract(tmp_path: Path) -> None:
    """P1-11: generated oc/index.mjs implements OpenCode V2 (`Plugin.define` + `editor.set`)."""
    index_mjs = GENERATED_ROOT / "oc" / "index.mjs"
    skill_file = tmp_path / "SKILL.md"
    skill_file.write_text("# MindIE Skill\n", encoding="utf-8", newline="\n")

    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")
    probe_js = f"""
import defaultV2, {{
  Plugin,
  defineOpenCodeV2Plugin,
  createOpenCodeV2Plugin,
  createOpenCodePlugin,
  pluginV2,
}} from {json.dumps(index_mjs.resolve().as_uri())};

const skillPath = {json.dumps(str(skill_file))};
const env = {{ MINDIE_DATA_HOME: {json.dumps(str(tmp_path / "data"))} }};

// 1. Explicit V2 Plugin.define + editor.set (both transform editor and direct ctx.editor).
let defineCalled = false;
const hostPluginApi = {{
  define(spec) {{
    defineCalled = true;
    return {{ ...spec, definedByHost: true }};
  }},
}};
const v2 = defineOpenCodeV2Plugin(hostPluginApi, {{ skillPath, env, platform: "linux" }});
const transformSets = {{}};
const editorSets = {{}};
v2.setup({{
  mcp: {{ transform: (fn) => fn({{ set: (k, v) => {{ transformSets[k] = v; }} }}) }},
  editor: {{ set: (k, v) => {{ editorSets[k] = v; }} }},
}});

// 2. Default export implements V2 contract.
const defaultV2Sets = {{}};
defaultV2.setup({{
  mcp: {{ transform: (fn) => fn({{ set: (k, v) => {{ defaultV2Sets[k] = v; }} }}) }},
}});

const namedV2 = createOpenCodePlugin({{ skillPath, env, platform: "linux" }});

console.log(JSON.stringify({{
  defineCalled,
  v2ApiVersion: v2.apiVersion,
  v2DefinedByHost: v2.definedByHost,
  pluginV2ApiVersion: pluginV2.apiVersion,
  defaultV2ApiVersion: defaultV2.apiVersion,
  defaultIsPluginV2: defaultV2 === pluginV2,
  namedV2ApiVersion: namedV2.apiVersion,
  transformSets,
  editorSets,
  defaultV2Sets,
  v2FactoryName: createOpenCodeV2Plugin().name,
}}));
"""
    proc = run_owned(
        ProcessSpec((node_bin, "--input-type=module", "-e", probe_js), Deadline.from_timeout(15))
    )
    assert proc.exit_code == ExitCode.OK, f"Node OC probe failed: {proc}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["defineCalled"] is True
    assert data["v2ApiVersion"] == 2
    assert data["v2DefinedByHost"] is True
    assert data["pluginV2ApiVersion"] == 2
    assert data["defaultV2ApiVersion"] == 2
    assert data["defaultIsPluginV2"] is True
    assert data["namedV2ApiVersion"] == 2

    v2_srv = data["transformSets"]["mindie-agent"]
    assert v2_srv["type"] == "local"
    assert isinstance(v2_srv["command"], list) and "--host" in v2_srv["command"] and "oc" in v2_srv["command"]
    assert v2_srv["enabled"] is True
    assert v2_srv["timeout"] == {"startup": 660_000, "catalog": 660_000, "execution": 660_000}
    assert "environment" in v2_srv and "args" not in v2_srv
    assert data["editorSets"]["mcp.servers.mindie-agent"] == v2_srv
    assert data["editorSets"]["skills.mindie-agent"] == "# MindIE Skill\n"
    assert data["defaultV2Sets"]["mindie-agent"]["type"] == "local"


@pytest.mark.tier0
def test_p1_12_codex_hooks_json_matches_event_keyed_schema_with_turn_id() -> None:
    """P1-12: Codex hooks.json uses event-keyed Interrupt matcher-group targeting mindie_agent with turn_id."""
    hooks_path = GENERATED_ROOT / "codex" / "plugins" / "mindie-agent" / "hooks.json"
    doc = json.loads(hooks_path.read_text(encoding="utf-8"))
    expected = {
        "hooks": {
            "Interrupt": [
                {
                    "hooks": [
                        {
                            "type": "mcp_tool",
                            "server": plugins_gen.CODEX_MCP_SERVER_KEY,
                            "tool": "mindie_interrupt",
                            "arguments": {"turn_id": "${turn_id}"},
                            "timeout": 3,
                        }
                    ]
                }
            ]
        }
    }
    assert doc == expected
    mcp = json.loads(hooks_path.with_name(".mcp.json").read_text(encoding="utf-8"))
    assert doc["hooks"]["Interrupt"][0]["hooks"][0]["server"] in mcp["mcpServers"]
    ssot = plugins_gen.load_ssot()
    assert plugins_gen.render_codex_hooks_payload(ssot.hosts["codex"].hooks[0]) == expected
    # Other 7 hosts strictly have 0 hooks.json files.
    for hid in ALL_HOST_IDS:
        if hid == "codex":
            continue
        assert list((GENERATED_ROOT / hid).rglob("hooks.json")) == []


@pytest.mark.tier0
def test_generated_codex_skill_and_mcp_config_match_compiler_bytes() -> None:
    bundle = plugins_gen.compile_host_plugin("codex")
    for artifact in (".mcp.json", "skills/mindie-agent/SKILL.md"):
        relative_path = f"plugins/mindie-agent/{artifact}"
        compiled_bytes = bundle[relative_path].encode("utf-8")
        assert (GENERATED_ROOT / "codex" / relative_path).read_bytes() == compiled_bytes, relative_path


@pytest.mark.tier0
@pytest.mark.parametrize("host", ALL_HOST_IDS)
def test_routing_skill_requires_an_identified_remote_host(host: str) -> None:
    skill, = (GENERATED_ROOT / host).rglob("skills/mindie-agent/SKILL.md")
    guide = skill.read_text(encoding="utf-8")
    assert "Use local tools for local files" in guide
    assert "Never guess targets" in guide
    assert "[user@]host:port[/container][:cwd]" in guide
    assert "one pinned ref at a time" in guide
    assert 'refs=["id@REV"]' in guide and "continuation_hint" in guide
    assert 'intent="reference"' in guide
    assert 'mode="explore"' in guide
    assert 'intent="explore"' not in guide


@pytest.mark.tier0
def test_p1_13_mindie_swarm_skill_includes_required_lease_file_flag() -> None:
    """Validate lean manual swarm Skill, progressive worker guides, live CLI parsing, and multi-host sync."""
    from mindie_agent.cli.guide import GUIDE_TOPICS, _build_guide_parser, list_guides, load_guide
    from mindie_agent.cli.kernel import parser as build_kernel_parser
    from mindie_agent.coord.cli import build_coord_parser
    from mindie_agent.debugger.cli import _build_exception_parser, _build_sanitize_parser
    from mindie_agent.exp.cli import build_parser as build_exp_parser
    from mindie_agent.profiler.cli.capture import build_capture_parser
    from mindie_agent.profiler.cli.compare import _parser as compare_parser
    from mindie_agent.profiler.cli.main import (
        _analyze_parser,
        _correlate_parser,
        _inventory_parser,
        _op_pipe_parser,
    )
    from mindie_agent.sim.cli.parser import build_parser as build_sim_parser

    src_skill = (REPO_ROOT / "skills" / "mindie-swarm" / "SKILL.md").read_text(encoding="utf-8")
    assert "mindie-agent guide show" in src_skill
    assert "Coordinator" in src_skill
    assert "work/BOARD.md" in src_skill
    assert "M_fit" in src_skill and "M_target" in src_skill
    assert "mindie-agent lease" in src_skill
    assert "event-driven" in src_skill and "End-State" in src_skill
    assert "No-Black-Box-Surrender" in src_skill
    assert "wait_agent" not in src_skill and "spawn_teammate" not in src_skill
    assert "profiler bench pr-ab" not in src_skill and "pr-ab-submit.json" not in src_skill
    assert "sim screen" not in src_skill

    listed = list_guides()
    assert len(listed) == 6
    assert [item["topic"] for item in listed] == [
        "bootstrap",
        "profile",
        "model",
        "stack",
        "replay",
        "verify",
    ]
    assert all(isinstance(item["summary"], str) and len(item["summary"]) > 15 for item in listed)

    guide_texts = {topic: load_guide(topic) for topic, _ in GUIDE_TOPICS}
    assert set(guide_texts) == {"bootstrap", "profile", "model", "stack", "replay", "verify"}
    assert "model-advisor" not in guide_texts["model"]
    assert "sim ceiling" in guide_texts["model"]
    assert "work/BOTTLENECKS.md" in guide_texts["bootstrap"]
    assert "acc_holdout" in guide_texts["bootstrap"]
    assert "disjoint request slices" in guide_texts["bootstrap"]
    assert "VLLM_CACHE_ROOT" in guide_texts["bootstrap"]
    assert "mindie-agent lease" in guide_texts["bootstrap"]
    assert "globalTaskId" in guide_texts["profile"]
    assert "repeated_sequences" in guide_texts["profile"]
    assert "torch.npu.synchronize()" in guide_texts["replay"]
    assert "non-contiguous" in guide_texts["replay"]
    assert "slim-moe" in guide_texts["replay"]
    assert "evaluate_formula_kernel" in guide_texts["model"]
    assert "score_measured_kernel" in guide_texts["model"]
    assert "kb_query" in guide_texts["model"]
    assert "--tpot-slo-ms" in guide_texts["model"]
    assert "--tpot-sla-ms" not in guide_texts["model"]
    assert "https://gitcode.com/cann/ops-transformer.git" in guide_texts["stack"]
    assert "https://gitcode.com/cann/hccl.git" in guide_texts["stack"]
    assert "https://gitcode.com/Ascend/AscendNPU-IR.git" in guide_texts["stack"]
    assert "https://github.com/deepseek-ai/DeepGEMM-Ascend.git" in guide_texts["stack"]
    assert "https://github.com/deepseek-ai/DeepEP-Ascend.git" in guide_texts["stack"]
    assert "https://github.com/deepseek-ai/TileKernels.git" in guide_texts["stack"]
    assert "https://github.com/deepseek-ai/DeepSelect.git" in guide_texts["stack"]
    assert "https://github.com/deepseek-ai/FlashMLA.git" in guide_texts["stack"]
    assert "MindIE-LLM" not in guide_texts["stack"] and "MindIE-Motor" not in guide_texts["stack"]
    assert "ASCEND_CUSTOM_OPP_PATH" in guide_texts["stack"]
    assert "No-Black-Box-Surrender" in guide_texts["stack"]
    assert "--pr-ab-file" in guide_texts["verify"]
    assert "mindie-bench-pr-ab/1" in guide_texts["verify"]
    assert "mindie-agent profiler capture --lease-file lease.json" in guide_texts["verify"]
    assert "acc_holdout" in guide_texts["verify"]
    assert "Batch-and-Gate" in guide_texts["verify"]
    assert "Binary-Search" in guide_texts["verify"]
    assert "median_steady_decode_tps" not in guide_texts["verify"]
    assert "qa.orig_tags" not in guide_texts["verify"]

    guide_parser = _build_guide_parser()
    kernel_parser = build_kernel_parser()
    exp_parser = build_exp_parser()
    coord_parser = build_coord_parser()
    sim_parser = build_sim_parser()
    commands: set[str] = set()
    subs = dict(
        TRACE_DIR="/trace",
        trace="/trace",
        TIMINGS_DIR="/timings",
        OUT="/out",
        ORDERS="/orders",
        SRC="/work/kernel.asc",
        LOG="/work/fault.log",
        BIN="/work/kernel.so",
        ABLATION="/work/ablation.json",
        BIU_DB="/work/biu_perf.db",
        REP="/work/report.npu-rep",
        CYCLE_RING="/work/cycle_ring.bin",
        CYCLE_META="/work/cycle_ring.meta.json",
        BENCH="/work/bench.py",
        BENCH_JSON="/work/universal_bench.json",
        CAPTURE_OPS="/work/capture_ops.json",
        ELF="/work/kernel.elf",
        ENTRY="kernel_main",
        ABI="/work/abi.json",
        BUNDLE="/work/bundle",
        TIMINGS="/work/timings.json",
        PHYSICS="/work/physics.json",
        BASE_PKG="/work/base_pkg",
        LAYER_SPEC="moe:ops/moe.py=/work/patch.py",
        RECEIPT="/work/hits.json",
        KERNEL_ID="mega_moe",
        RUN_ID="run_001",
        SHA="a" * 64,
        BEGIN_NS=5000,
        END_NS=8000,
        KERNEL="MatMulV2",
        KERNEL_CSV="/trace/kernel_details.csv",
        MODEL_DIR="/model",
        MODEL="qwen3-8b",
        SKU="Ascend910_9362",
        SKU_HINT="a3",
        MODEL_HINT="qwen",
        CARDS=8,
        PROMPT_TOK=1024,
        OUT_TOK=128,
        TPOT_SLO=50.0,
        TP=2,
        DP=4,
        EP=8,
        PP=1,
        QUANT="w8a8",
        BATCH=16,
        CTX=1024,
        slots=2,
        devices="2,3",
        seconds=600,
        ratio=1.02,
        hbm=40960,
        spec="/work/spec.json",
        idem="idem-001",
        contrast_id="fc-001",
        WORKER_ID="worker-0",
        LAUNCHER_SO="/work/libmindie_acl_elf.so",
        PLAN="/work/plan.json",
        PROBLEM="/work/tile_problem.json",
        TRACE="/work/overlap_trace.json",
    )

    for text in (src_skill, *guide_texts.values()):
        tokens: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("mindie ", "mindie-agent ")):
                tokens.append(stripped)
        for inline in text.split("`")[1::2]:
            if inline.startswith(("mindie ", "mindie-agent ")) and "<topic>" not in inline:
                tokens.append(inline)
        for command in tokens:
            argv = shlex.split(Template(command).safe_substitute(subs))
            if argv[1] == "guide":
                gargs = guide_parser.parse_args(argv[2:])
                valid_topics = {"bootstrap", "profile", "model", "stack", "replay", "verify"}
                assert gargs.action in ({"list", "show"} | valid_topics)
                if gargs.action == "show":
                    assert gargs.topic in valid_topics
                commands.add("guide")
            elif argv[1] == "exp":
                args = exp_parser.parse_args(argv[2:])
                commands.add(f"exp {args.subcommand}")
                if args.subcommand == "init":
                    assert args.min_speedup == 1.02
                    assert args.metric_name == "$metric"
                    assert args.unit == "$unit"
                elif args.subcommand == "propose":
                    assert args.campaign == "$campaign"
                    assert args.repo == "$repo"
                elif args.subcommand == "gate":
                    assert args.slots == 2
                    assert args.duration_seconds == 600
                    assert args.exp_id == "$exp_id"
                elif args.subcommand == "record":
                    assert args.evidence_file == "$evidence"
                    assert args.exp_id == "$exp_id"
                elif args.subcommand == "verify":
                    assert args.exp_id == "$exp_id"
                elif args.subcommand == "status":
                    assert args.campaign == "$campaign"
            elif argv[1] == "lease":
                lease_argv = argv[1:]
                trailing_cmd: list[str] = []
                if (
                    len(lease_argv) >= 2
                    and lease_argv[1] in ("compile", "run")
                    and "--" in lease_argv
                ):
                    dash_idx = lease_argv.index("--")
                    trailing_cmd = lease_argv[dash_idx + 1 :]
                    lease_argv = lease_argv[:dash_idx]
                args = coord_parser.parse_args(lease_argv)
                if trailing_cmd:
                    args.command = list(getattr(args, "command", []) or []) + trailing_cmd
                commands.add(f"lease {args.action}")
                if args.action == "acquire":
                    assert args.count == 2
                elif args.action == "run":
                    assert args.count == 2
                    assert args.timeout == 600
                    assert args.service_port == "auto"
                    assert args.command == ["bash", "$launch", "$run_id"]
                elif args.action == "release":
                    assert args.lease_id == "$lease_id"
            elif argv[1:3] == ["profiler", "inventory"]:
                args = _inventory_parser().parse_args(argv[3:])
                assert args.phases is True
                assert args.root == "/trace"
                assert args.decode_requests in (None, "/timings")
                commands.add("profiler inventory")
            elif argv[1:3] == ["profiler", "analyze"]:
                args = _analyze_parser().parse_args(argv[3:])
                assert args.skip_db_pmu is True
                assert args.root == "/trace"
                commands.add("profiler analyze")
            elif argv[1:3] == ["profiler", "correlate"]:
                args = _correlate_parser().parse_args(argv[3:])
                assert args.unit == "ns"
                assert args.window == "5000:8000"
                assert args.kernel_name == "MatMulV2"
                commands.add("profiler correlate")
            elif argv[1:3] == ["profiler", "advisor"]:
                args = _analyze_parser(command="advisor").parse_args(argv[3:])
                assert args.unit == "ns"
                assert args.window == ["5000:8000"]
                commands.add("profiler advisor")
            elif argv[1:3] == ["profiler", "compare"]:
                args = compare_parser().parse_args(argv[3:])
                assert args.target == "$data_host"
                assert args.output == "$comparison"
                if args.request_kind:
                    assert args.positional_reports == ["$log_a", "$log_b"]
                    commands.add("profiler compare client")
                else:
                    assert args.diff_mode == "strict"
                    commands.add("profiler compare reports")
            elif argv[1:3] == ["profiler", "capture"]:
                args = build_capture_parser().parse_args(argv[3:])
                assert args.lease_file == "lease.json"
                assert args.command == ["--", "bash", "$replay"]
                commands.add("profiler capture")
            elif argv[1:3] == ["profiler", "op-pipe"]:
                if len(argv) <= 3:
                    continue
                _op_pipe_parser().parse_args(argv[3:])
                commands.add("profiler op-pipe")
            elif argv[1:3] == ["dbg", "exception"]:
                if len(argv) <= 3:
                    continue
                _build_exception_parser().parse_args(argv[3:])
                commands.add("dbg exception")
            elif argv[1:3] == ["dbg", "sanitize"]:
                if len(argv) <= 3:
                    continue
                _build_sanitize_parser().parse_args(argv[3:])
                commands.add("dbg sanitize")
            elif argv[1:3] == ["dbg", "triage"]:
                if len(argv) <= 3:
                    continue
                from mindie_agent.debugger.cli import _build_triage_parser

                _build_triage_parser().parse_args(argv[3:])
                commands.add("dbg triage")
            elif argv[1] == "kernel":
                if len(argv) <= 3 or any(tok.startswith("{") or tok == "..." for tok in argv[2:]):
                    continue
                kargs = kernel_parser.parse_args(argv[2:])
                assert kargs.action in {
                    "scaffold",
                    "init",
                    "tile-solve",
                    "check",
                    "build",
                    "jit",
                    "comm-fusion",
                    "verify",
                    "overlay",
                }
                commands.add(f"kernel {kargs.action}")
            elif argv[1] == "sim":
                if len(argv) <= 2 or (len(argv) == 4 and argv[2:4] == ["sweep", "--override-grid"]):
                    continue
                sargs = sim_parser.parse_args(argv[2:])
                assert sargs.command in {"ceiling", "catalog", "predict", "explain", "compare", "sweep", "reconcile", "formula-score"}
                if sargs.command == "formula-score":
                    assert sargs.formula_json == "kernel.json"
                    assert sargs.hardware == "Ascend910_9362" and sargs.measured_us == 330
                    assert sargs.tier == "deepseek_strict"
                commands.add(f"sim {sargs.command}")

    expected = {
        "profiler inventory",
        "profiler analyze",
        "profiler correlate",
        "profiler advisor",
        "profiler compare client",
        "profiler compare reports",
        "profiler capture",
        "profiler op-pipe",
        "dbg exception",
        "dbg sanitize",
        "dbg triage",
        "sim ceiling",
        "sim formula-score",
        "sim catalog",
        "sim predict",
        "sim explain",
        "sim compare",
        "sim sweep",
        "sim reconcile",
        "lease acquire",
        "lease run",
        "lease release",
        "exp init",
        "exp propose",
        "exp gate",
        "exp record",
        "exp verify",
        "exp status",
        "exp journal",
        "exp factor-contrast",
        "exp promote",
        "kernel scaffold",
        "kernel init",
        "kernel tile-solve",
        "kernel check",
        "kernel build",
        "kernel jit",
        "kernel comm-fusion",
        "kernel verify",
        "kernel overlay",
    }
    assert expected <= commands, f"Missing parsed commands: {expected - commands}"

    # Ensure compiled copy across all hosts stays in sync with source skill + per-host manual-only & lifecycle policy.
    expected_host_tokens = {
        "codex": "close_agent",
        "agy": "manage_subagents",
        "cc": "Bash(run_in_background=True)",
        "zcode": "Bash(run_in_background=True)",
        "wb": "Bash(run_in_background=True)",
        "dsh": 'action="wait"',
        "kimi": "Bash(run_in_background=True)",
        "oc": "Bash(run_in_background=True)",
        "omp": "close/retire",
    }
    for hid in ALL_HOST_IDS:
        matches = list((GENERATED_ROOT / hid).rglob("mindie-swarm/SKILL.md"))
        assert len(matches) == 1, f"{hid} missing mindie-swarm/SKILL.md"
        expected_skill = plugins_gen._render_on_demand_skill_for_host(hid, "mindie-swarm", src_skill)
        assert matches[0].read_bytes() == expected_skill.encode("utf-8")
        assert f"**Host runtime ({hid})**:" in expected_skill
        assert expected_host_tokens[hid] in expected_skill
        if hid in ("agy", "cc", "wb", "dsh", "zcode", "omp"):
            assert "disable-model-invocation: true\n" in expected_skill
        else:
            assert "disable-model-invocation:" not in expected_skill
        if hid == "codex":
            openai_yaml = GENERATED_ROOT / "codex" / "plugins/mindie-agent/skills/mindie-swarm/agents/openai.yaml"
            assert openai_yaml.is_file()
            assert "allow_implicit_invocation: false" in openai_yaml.read_text(encoding="utf-8")

    # R49: all 17 operational flags and all 5 exp factor-contrast leaves are present in SKILL.md & 9/9 hosts.
    required_r49_flags = (
        "--debug-trace",
        "--bench-2die",
        "--verify-overlap",
        "--sanitizer-report",
        "--require-sanitizer-check",
        "--expected-calls",
        "--worker-id",
        "--collect",
        "--cycle-meta",
        "--launcher-so",
        "--no-graph-capture",
        "--low-bit-dtype",
        "--credit-depth",
        "--build-purpose",
        "--experiment-class",
        "--expected-journal-rev",
        "--require-serving-acceptance",
        "--promotion-scope",
        "--baseline",
        "--baseline-exp-id",
        "--launch-cmd-sha256",
        "--workload-digest",
        "--overlay-sha256",
        "--evidence-rev",
    )
    required_fc_leaves = ("factors", "record", "list", "show", "serving-accept")
    for flag in required_r49_flags:
        assert flag in src_skill, f"skills/mindie-swarm/SKILL.md missing R49 flag {flag}"
    for leaf in required_fc_leaves:
        assert leaf in src_skill, f"skills/mindie-swarm/SKILL.md missing exp factor-contrast leaf {leaf}"
    for hid in ALL_HOST_IDS:
        host_skill = next((GENERATED_ROOT / hid).rglob("mindie-swarm/SKILL.md")).read_text(encoding="utf-8")
        for flag in required_r49_flags:
            assert flag in host_skill, f"plugins/generated/{hid} mindie-swarm/SKILL.md missing {flag}"
        for leaf in required_fc_leaves:
            assert leaf in host_skill, f"plugins/generated/{hid} mindie-swarm/SKILL.md missing {leaf}"


@pytest.mark.tier0
def test_claude_manifests_use_native_owner_and_author_shapes() -> None:
    bundle = plugins_gen.compile_host_plugin("cc")
    marketplace = json.loads(bundle[".claude-plugin/marketplace.json"])
    plugin = json.loads(bundle[".claude-plugin/plugin.json"])
    assert marketplace["owner"] == plugin["author"] == {"name": "Ascend MindIE"}
    assert "cache-keys" not in plugin
