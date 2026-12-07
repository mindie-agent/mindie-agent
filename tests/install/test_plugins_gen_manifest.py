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
import shutil
from pathlib import Path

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
    assert node_bin and Path(node_bin).is_file(), "node binary required for DSH ESM verification"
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
    assert node_bin and Path(node_bin).is_file(), "node binary required for OpenCode ESM verification"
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
def test_p1_13_mindie_optimize_skill_includes_required_lease_file_flag() -> None:
    """P1-13: mindie-optimize SKILL.md passes --lease-file lease.json to profiler capture/pr-ab examples."""
    src_skill = (REPO_ROOT / "skills" / "mindie-optimize" / "SKILL.md").read_text(encoding="utf-8")
    assert "mindie profiler capture --lease-file lease.json" in src_skill
    assert "sim screen" not in src_skill and "pr-ab-submit.json" not in src_skill
    assert '--lease-file lease.json --trial-cmd "<cmd>" --out /tmp/pr-ab-result.json' in src_skill
    assert "--pr-ab-file /tmp/pr-ab-result.json" in src_skill
    # Ensure compiled copy across all 8 hosts stays in sync with source skill.
    for hid in ALL_HOST_IDS:
        matches = list((GENERATED_ROOT / hid).rglob("mindie-optimize/SKILL.md"))
        assert len(matches) == 1, f"{hid} missing mindie-optimize/SKILL.md"
        assert matches[0].read_bytes() == src_skill.encode("utf-8")


@pytest.mark.tier0
def test_claude_manifests_use_native_owner_and_author_shapes() -> None:
    bundle = plugins_gen.compile_host_plugin("cc")
    marketplace = json.loads(bundle[".claude-plugin/marketplace.json"])
    plugin = json.loads(bundle[".claude-plugin/plugin.json"])
    assert marketplace["owner"] == plugin["author"] == {"name": "Ascend MindIE"}
    assert "cache-keys" not in plugin
