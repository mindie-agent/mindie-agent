# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for the 4D Surface Alignment CI Gate and Slice 02 stack.md veto."""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from string import Template

import pytest
from mindie_agent.cli.main import _CANONICAL_ALIAS_MAP
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_surface_alignment.py"
SELECT_SCRIPT = REPO_ROOT / "scripts" / "ci" / "select_tests.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier1
def test_surface_alignment_passes_clean_repo_and_self_test() -> None:
    mod = _load_module(GATE_SCRIPT, "check_surface_alignment_under_test")
    report = mod.check_repo(REPO_ROOT)
    assert report.ok is True, f"surface alignment violations: {report.violations}"
    assert report.discovered_commands >= 150
    assert report.checked_doc_commands >= 100
    assert report.checked_guide_commands >= 80
    assert report.checked_skill_commands >= 15
    assert report.checked_hosts == 9

    res = run_owned(
        ProcessSpec(
            argv=(sys.executable, str(GATE_SCRIPT), "--self-test"),
            deadline=Deadline.from_timeout(30.0),
            cwd=REPO_ROOT,
        )
    )
    assert res.exit_code == 0, (res.stdout.decode(), res.stderr.decode())


@pytest.mark.tier0
def test_veto_old_stack_md_shared_ablate_all_is_caught_and_fixed_version_passes() -> None:
    """Slice 02 Veto #4: old stack.md:61 `--kind shared --ablate-all` MUST be caught by check_surface_alignment."""
    mod = _load_module(GATE_SCRIPT, "check_surface_alignment_veto")
    discovered, disc_violations = mod.discover_all_command_parsers(REPO_ROOT)
    assert not disc_violations
    extra = mod.discover_extra_combo_validators()

    old_snippet = 'mindie-agent kernel build --source "$SRC" --kind shared --output "$OUT" --ablate-all --json'
    veto_hits = mod.validate_command_snippet(
        "mindie_agent/_guides/stack.md",
        61,
        old_snippet,
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert veto_hits, "Gate failed to reject old stack.md:61 '--kind shared --ablate-all'!"
    assert any("--kind shared cannot be combined with --ablate or --ablate-all" in msg for msg in veto_hits)

    # Verify the actual checked-in stack.md:61 uses the fixed --kind elf + explicit --sku invocation and passes cleanly.
    stack_lines = (REPO_ROOT / "mindie_agent" / "_guides" / "stack.md").read_text(encoding="utf-8").splitlines()
    line61 = stack_lines[60]
    assert "--kind shared" not in line61
    assert '--kind elf --source "$SRC" --sku Ascend950DT_9582 --entry "$ENTRY" --abi "$ABI" --output "$OUT" --ablate-all' in line61
    assert "scalar MIX" in line61

    fixed_snippet = (
        'mindie-agent kernel build --kind elf --source "$SRC" --sku Ascend950DT_9582 --entry "$ENTRY" '
        '--abi "$ABI" --output "$OUT" --ablate-all --json'
    )
    assert (
        mod.validate_command_snippet(
            "mindie_agent/_guides/stack.md",
            61,
            fixed_snippet,
            from_fence=False,
            discovered=discovered,
            alias_map=_CANONICAL_ALIAS_MAP,
            extra_validators=extra,
        )
        == []
    )


@pytest.mark.tier0
def test_surface_alignment_rejects_unknown_flags_bad_quotes_stale_doc_and_dogma(tmp_path: Path) -> None:
    mod = _load_module(GATE_SCRIPT, "check_surface_alignment_neg")
    discovered, _ = mod.discover_all_command_parsers(REPO_ROOT)
    extra = mod.discover_extra_combo_validators()

    # Unknown flag in executable command -> caught:
    assert mod.validate_command_snippet(
        "guide.md",
        1,
        "mindie-agent profiler op-pipe --biu-db /abs/biu.db --bogus-flag",
        from_fence=True,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )

    # Unknown flag in reference fragment -> caught (zero silent skips!):
    assert mod.validate_command_snippet(
        "guide.md",
        2,
        "mindie-agent profiler op-pipe --bogus-flag <path>",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )

    # Invalid choice inside {a,b} reference fragment -> caught:
    assert mod.validate_command_snippet(
        "SKILL.md",
        3,
        "mindie-agent kernel init --motif {mix_1c2v_gemm_epilogue,not_a_real_motif}",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )

    # Reference-fragment `<placeholder>` combo bypass MUST be caught (not silently skipped):
    ref_bad_shared = mod.validate_command_snippet(
        "guide.md",
        61,
        "mindie-agent kernel build --source <src> --kind shared --output <out> --ablate-all",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert any("--kind shared cannot be combined with --ablate or --ablate-all" in msg for msg in ref_bad_shared)

    ref_bad_opt_tail = mod.validate_command_snippet(
        "guide.md",
        62,
        "mindie-agent kernel build --source <src> --kind shared --output <out> --ablate-all [--json]",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert any("--kind shared cannot be combined with --ablate or --ablate-all" in msg for msg in ref_bad_opt_tail)

    ref_bad_mix_oppipe = mod.validate_command_snippet(
        "guide.md",
        63,
        "mindie-agent profiler op-pipe --biu-db <db> --collect npu-compute -- <cmd>",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert any("cannot be combined" in msg for msg in ref_bad_mix_oppipe)

    # Valid reference fragments with placeholders and `|` alternatives still pass cleanly:
    assert (
        mod.validate_command_snippet(
            "guide.md",
            64,
            "mindie-agent kernel build --kind elf --source <src> --entry <entry> --abi <abi> --output <out> --ablate-all [--json]",
            from_fence=False,
            discovered=discovered,
            alias_map=_CANONICAL_ALIAS_MAP,
            extra_validators=extra,
        )
        == []
    )
    assert (
        mod.validate_command_snippet(
            "guide.md",
            65,
            "mindie-agent profiler op-pipe [--biu-db <db> | --npu-rep <rep>]",
            from_fence=False,
            discovered=discovered,
            alias_map=_CANONICAL_ALIAS_MAP,
            extra_validators=extra,
        )
        == []
    )

    # Cross-slice pure combo validators from S01 (kernel_requests + debugger.cli) are wired & active:
    assert {("kernel", "build"), ("kernel", "verify"), ("dbg", "exception"), ("dbg", "sanitize")} <= set(extra)
    assert mod.validate_command_snippet(
        "guide.md",
        66,
        'mindie-agent kernel build --explain-log "$LOG" --source "$SRC" --json',
        from_fence=True,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert mod.validate_command_snippet(
        "guide.md",
        67,
        'mindie-agent dbg exception --fault-log "$LOG" --json',
        from_fence=True,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert mod.validate_command_snippet(
        "guide.md",
        68,
        'mindie-agent dbg sanitize --backend mssanitizer --tool memcheck --json',
        from_fence=True,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )

    # Unclosed shell quote -> caught (never silently skipped):
    assert mod.validate_command_snippet(
        "guide.md",
        4,
        'mindie-agent profiler op-pipe --biu-db "/unterminated',
        from_fence=True,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )

    # Line continuations + repeated flags + --flag=-lineinfo + -- tail args all parse cleanly:
    md_text = (
        "```bash\n"
        "mindie-agent profiler op-pipe \\\n"
        '  --biu-db "$BIU_DB" \\\n'
        "  --expected-lane 0:aic \\\n"
        "  --expected-lane 0:aiv0 \\\n"
        '  --output "$OUT/report.json"\n'
        "```\n"
    )
    extracted = mod._extract_markdown_commands(md_text)
    assert len(extracted) == 1
    assert (
        mod.validate_command_snippet(
            "doc.md",
            extracted[0][0],
            extracted[0][1],
            from_fence=extracted[0][2],
            discovered=discovered,
            alias_map=_CANONICAL_ALIAS_MAP,
            extra_validators=extra,
        )
        == []
    )

    # Anti-hardcoding catches parallelism dogma while permitting ABI constants & URLs:
    assert mod.check_anti_hardcoding("guide.md", "Always use TP=8 for every workload.\n")
    assert mod.check_anti_hardcoding("guide.md", "Strictly ban DP on all multi-die clusters.\n")
    assert not mod.check_anti_hardcoding("guide.md", "Align GM buffers to 32B boundaries on Ascend 950 dav-3510.\n")
    assert not mod.check_anti_hardcoding("guide.md", "Repo: https://github.com/deepseek-ai/DeepGEMM-Ascend.git\n")

    # Stale doc subcommand in synthetic docs/cli-and-mcp*.md caught:
    temp_docs = tmp_path / "docs"
    temp_docs.mkdir()
    zh = (REPO_ROOT / "docs" / "cli-and-mcp.md").read_text(encoding="utf-8")
    en = (REPO_ROOT / "docs" / "cli-and-mcp.en.md").read_text(encoding="utf-8")
    mutated_zh = zh.replace("op-pipe", "op-pipe \\| deleted-ghost-cmd", 1)
    assert mutated_zh != zh
    (temp_docs / "cli-and-mcp.md").write_text(mutated_zh, encoding="utf-8")
    (temp_docs / "cli-and-mcp.en.md").write_text(en, encoding="utf-8")
    _, doc_v = mod.check_bilingual_cli_docs(tmp_path, discovered, _CANONICAL_ALIAS_MAP, extra)
    assert any("deleted-ghost-cmd" in msg for msg in doc_v), f"expected deleted-ghost-cmd in {doc_v}"


@pytest.mark.tier1
def test_select_tests_routes_guides_cpp_and_surface_alignment() -> None:
    sel_mod = _load_module(SELECT_SCRIPT, "select_tests_under_test")
    sel_guide = sel_mod.select_tests(REPO_ROOT, ["mindie_agent/_guides/stack.md"], tier="standard")
    assert "tests/gates/test_surface_alignment.py" in sel_guide["tests"]
    assert "tests/install/test_plugins_gen_manifest.py" in sel_guide["tests"]
    assert "python3 scripts/ci/check_surface_alignment.py --self-test" in sel_guide["extra_commands"]

    sel_hpp = sel_mod.select_tests(REPO_ROOT, ["mindie_agent/kernel/native/cycle_timer.hpp"], tier="standard")
    assert "tests/kernel/" in sel_hpp["tests"]
    assert "tests/profiler/test_op_pipe.py" in sel_hpp["tests"]

    sel_matrix = sel_mod.select_tests(REPO_ROOT, ["tests/live_npu_surface_matrix.json"], tier="standard")
    assert "tests/gates/test_live_npu_surface_matrix.py" in sel_matrix["tests"]
    assert "tests/gates/test_surface_alignment.py" in sel_matrix["tests"]


@pytest.mark.tier0
def test_r49_surface_inventory_emits_leaf_contracts_and_vetoes_omissions(tmp_path: Path) -> None:
    """R49: machine-readable leaf-level inventory captures all 5 factor-contrast leaves & catches flag/leaf omissions."""
    mod = _load_module(GATE_SCRIPT, "check_surface_alignment_r49")
    inv_out = tmp_path / "surface_inventory.json"
    proc = run_owned(
        ProcessSpec(
            argv=(sys.executable, str(GATE_SCRIPT), "--root", str(REPO_ROOT), "--inventory-out", str(inv_out), "--emit-inventory"),
            deadline=Deadline.from_timeout(30.0),
            cwd=REPO_ROOT,
        )
    )
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    assert inv_out.is_file()
    inv = json.loads(proc.stdout.decode("utf-8"))
    assert inv["schema"] == mod.SURFACE_INVENTORY_SCHEMA
    assert inv["leaf_commands"] >= 150
    for leaf in ("factors", "record", "list", "show", "serving-accept"):
        key = f"exp factor-contrast {leaf}"
        assert key in inv["commands"], f"missing leaf {key}"
        assert inv["commands"][key]["is_leaf"] is True
        assert inv["commands"][key]["output_contract"]["supports_json"] is True
    assert "Ascend950DT_9582" in inv["capabilities"]["canonical_skus"]
    assert "mix_1c2v_gemm_epilogue/tilelang/Ascend950DT_9582" in inv["capabilities"]["motif_backend_sku_supported"]

    # Build a clean synthetic mirror of docs/, _guides/, skills/, plugins/generated/ and mutate omissions.
    mirror = tmp_path / "repo"
    for rel_src in (
        "docs/cli-and-mcp.md",
        "docs/cli-and-mcp.en.md",
        "skills/mindie-swarm/SKILL.md",
    ):
        dst = mirror / rel_src
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((REPO_ROOT / rel_src).read_text(encoding="utf-8"), encoding="utf-8")
    for guide in (REPO_ROOT / "mindie_agent" / "_guides").glob("*.md"):
        dst = mirror / "mindie_agent" / "_guides" / guide.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(guide.read_text(encoding="utf-8"), encoding="utf-8")
    for host_skill in (REPO_ROOT / "plugins" / "generated").rglob("mindie-swarm/SKILL.md"):
        rel = host_skill.relative_to(REPO_ROOT)
        dst = mirror / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(host_skill.read_text(encoding="utf-8"), encoding="utf-8")

    assert mod.check_inventory_coverage(mirror, inv) == []

    # Veto A: dropping a flag (--require-serving-acceptance) from English doc fails coverage.
    en_doc = mirror / "docs" / "cli-and-mcp.en.md"
    orig_en = en_doc.read_text(encoding="utf-8")
    en_doc.write_text(orig_en.replace("--require-serving-acceptance", "--removed-flag"), encoding="utf-8")
    v_flag = mod.check_inventory_coverage(mirror, inv)
    assert any("docs/cli-and-mcp.en.md" in msg and "--require-serving-acceptance" in msg for msg in v_flag), v_flag
    en_doc.write_text(orig_en, encoding="utf-8")

    # Veto B: dropping a nested exp factor-contrast leaf (`show`) from source SKILL.md fails coverage,
    # even when bare English prose mentions both "factor-contrast" and "show" on the same line!
    sk = mirror / "skills" / "mindie-swarm" / "SKILL.md"
    orig_sk = sk.read_text(encoding="utf-8")
    mutated_sk = orig_sk.replace("`show`", "`omitted`") + "\nNote: factor-contrast experiments show gains.\n"
    assert mutated_sk != orig_sk
    sk.write_text(mutated_sk, encoding="utf-8")
    v_leaf = mod.check_inventory_coverage(mirror, inv)
    assert any("skills/mindie-swarm/SKILL.md" in msg and "exp factor-contrast show" in msg for msg in v_leaf), v_leaf
    sk.write_text(orig_sk, encoding="utf-8")

    # Veto C: dropping --collect from profile.md fails coverage.
    prof_guide = mirror / "mindie_agent" / "_guides" / "profile.md"
    orig_prof = prof_guide.read_text(encoding="utf-8")
    prof_guide.write_text(orig_prof.replace("--collect", "--removed"), encoding="utf-8")
    v_guide = mod.check_inventory_coverage(mirror, inv)
    assert any("profile.md" in msg and "--collect" in msg for msg in v_guide), v_guide


@pytest.mark.tier0
def test_r50_bilingual_cli_build_ablation_sequence_is_executable_and_non_clobbering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R50: bilingual MegaKernel CLI sequences use distinct starter dirs, execute cleanly, and honor 5-pipe rules."""
    fence_re = re.compile(r"```bash\n(.*?)\n```", re.DOTALL)

    extracted_blocks: dict[str, list[str]] = {}
    for rel_doc in ("docs/cli-and-mcp.md", "docs/cli-and-mcp.en.md"):
        doc_text = (REPO_ROOT / rel_doc).read_text(encoding="utf-8")
        target_block = None
        for m in fence_re.finditer(doc_text):
            block = m.group(1)
            if "kernel init --motif mix_1c2v_gemm_epilogue" in block:
                target_block = block
                break
        assert target_block is not None, f"MegaKernel bash sequence block not found in {rel_doc}"
        cmds: list[str] = []
        buf = ""
        for raw_line in target_block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.endswith("\\"):
                buf += line[:-1].rstrip() + " "
            else:
                cmds.append((buf + line).strip())
                buf = ""
        extracted_blocks[rel_doc] = cmds

    # Both zh and en docs must contain the exact same executable command sequence!
    assert extracted_blocks["docs/cli-and-mcp.md"] == extracted_blocks["docs/cli-and-mcp.en.md"]
    cmds = extracted_blocks["docs/cli-and-mcp.en.md"]

    # 1. Separate output directories for Direct-ELF vs TileLang starters; --ablate-all NEVER targets scalar MIX starter.
    init_cmds = [c for c in cmds if "kernel init " in c]
    assert len(init_cmds) >= 2
    elf_init = next(c for c in init_cmds if "--backend tilelang" not in c)
    tl_init = next(c for c in init_cmds if "--backend tilelang" in c)
    elf_out_tok = shlex.split(elf_init)[shlex.split(elf_init).index("--out") + 1]
    tl_out_tok = shlex.split(tl_init)[shlex.split(tl_init).index("--out") + 1]
    assert elf_out_tok != tl_out_tok, f"Direct-ELF and TileLang starters clobber same --out dir: {elf_out_tok}"

    ablate_cmd = next(c for c in cmds if "--ablate-all" in c)
    ablate_src_tok = shlex.split(ablate_cmd)[shlex.split(ablate_cmd).index("--source") + 1]
    assert elf_out_tok not in ablate_src_tok, (
        f"--ablate-all must not target scalar MIX starter {elf_out_tok}, got {ablate_src_tok}"
    )

    # 2. Actually execute the offline CLI steps from the extracted documentation sequence in tmp_path!
    elf_dir = tmp_path / "elf_starter"
    tl_dir = tmp_path / "tilelang_starter"
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    compile_log = tmp_path / "compile.log"
    compile_log.write_text(
        "/work/kernel.asc:10:5: error: unknown type name 'CastTrait'\n",
        encoding="utf-8",
    )
    ablation_json = tmp_path / "ablation.json"
    ablation_json.write_text(
        json.dumps(
            {
                "samples": [
                    {"pipe": "baseline", "median_us": 100.0, "samples_us": [99.0, 100.0, 101.0]},
                    {"pipe": "drop_mte2", "median_us": 72.0, "samples_us": [71.0, 72.0, 73.0]},
                    {"pipe": "drop_cube", "median_us": 60.0, "samples_us": [59.0, 60.0, 61.0]},
                    {"pipe": "drop_fixpipe", "median_us": 88.0, "samples_us": [87.0, 88.0, 89.0]},
                    {"pipe": "drop_vec", "median_us": 90.0, "samples_us": [89.0, 90.0, 91.0]},
                    {"pipe": "drop_mte3", "median_us": 85.0, "samples_us": [84.0, 85.0, 86.0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    subs = {
        "elf_starter": str(elf_dir),
        "tilelang_starter": str(tl_dir),
        "out": str(out_dir),
        "compile_log": str(compile_log),
        "ABLATION": str(ablation_json),
    }

    for cmd_str in (
        elf_init,
        tl_init,
        next(c for c in cmds if "kernel build --explain-log" in c),
        next(c for c in cmds if "kernel comm-fusion --probe-capabilities" in c),
        next(c for c in cmds if "profiler op-pipe --ablation-json" in c),
        next(c for c in cmds if "exp factor-contrast factors" in c),
    ):
        argv = shlex.split(Template(cmd_str).safe_substitute(subs))[1:]
        rc = cli_main(argv)
        out_text = capsys.readouterr().out
        assert rc == 0, f"Documented CLI command failed (rc={rc}): {argv}\n{out_text}"
        env = json.loads(out_text)
        if "is_error" in env:
            assert env["is_error"] is False, env
        elif "verdict" in env:
            assert env["verdict"] == "pass", env

    # Both starters coexist cleanly with their respective backend sources intact!
    assert (elf_dir / "kernel.asc").is_file()
    assert (tl_dir / "kernel.py").is_file()
    assert not (tl_dir / "kernel.asc").exists()

    # 3. Verify with host C++ preprocessor that scalar MIX starter rejects MINDIE_DROP_PIPE_CUBE=1 while
    #    a genuinely 5-pipe-capable source accepts all 5 drop macros cleanly.
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is not None:
        host_inc = tmp_path / "host_inc"
        (host_inc / "c_api").mkdir(parents=True, exist_ok=True)
        (host_inc / "c_api" / "asc_simd.h").write_text("// empty preprocess-only host include\n", encoding="utf-8")
        native_inc = REPO_ROOT / "mindie_agent" / "kernel" / "native"

        mix_drop = run_owned(
            ProcessSpec(
                argv=(
                    cxx,
                    "-E",
                    "-x",
                    "c++",
                    f"-I{host_inc}",
                    f"-I{native_inc}",
                    "-DMINDIE_DROP_PIPE_CUBE=1",
                    str(elf_dir / "kernel.asc"),
                ),
                deadline=Deadline.from_timeout(15.0),
                cwd=tmp_path,
            )
        )
        assert mix_drop.exit_code != 0, "Expected scalar MIX starter to reject MINDIE_DROP_PIPE_CUBE=1"
        assert b"mix_1c2v_gemm_epilogue scalar starter does not support hardware 5-pipe ablation" in mix_drop.stderr

        from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES
        from mindie_agent.kernel.motif_generator import _shared_asc_preamble

        five_pipe_src = tmp_path / "five_pipe_kernel.asc"
        five_pipe_src.write_text(
            _shared_asc_preamble(CANONICAL_SKU_PROFILES["Ascend950DT_9582"])
            + "int run_five_pipe() {\n"
            "  int acc = 0;\n"
            "  MINDIE_IF_PIPE_MTE2(acc += 1);\n"
            "  MINDIE_IF_PIPE_CUBE(acc += 2);\n"
            "  MINDIE_IF_PIPE_FIXPIPE(acc += 4);\n"
            "  MINDIE_IF_PIPE_VEC(acc += 8);\n"
            "  MINDIE_IF_PIPE_MTE3(acc += 16);\n"
            "  return acc;\n"
            "}\n",
            encoding="utf-8",
            newline="\n",
        )
        for macro in (
            "MINDIE_DROP_PIPE_MTE2=1",
            "MINDIE_DROP_PIPE_CUBE=1",
            "MINDIE_DROP_PIPE_FIXPIPE=1",
            "MINDIE_DROP_PIPE_VEC=1",
            "MINDIE_DROP_PIPE_MTE3=1",
        ):
            ok_drop = run_owned(
                ProcessSpec(
                    argv=(
                        cxx,
                        "-E",
                        "-x",
                        "c++",
                        f"-I{host_inc}",
                        f"-I{native_inc}",
                        f"-D{macro}",
                        str(five_pipe_src),
                    ),
                    deadline=Deadline.from_timeout(15.0),
                    cwd=tmp_path,
                )
            )
            assert ok_drop.exit_code == 0, f"5-pipe source failed under -D{macro}: {ok_drop.stderr.decode()}"


@pytest.mark.tier0
def test_r2_30_command_scoped_flag_coverage_and_producer_consumer_contracts(tmp_path: Path) -> None:
    """R2-30: automatic command-scoped per-parser flag coverage and producer/consumer example contracts fail closed."""
    mod = _load_module(GATE_SCRIPT, "check_surface_alignment_r2_30")
    discovered, disc_v = mod.discover_all_command_parsers(REPO_ROOT)
    assert disc_v == []

    targets = set(mod.get_command_scoped_doc_targets(discovered))
    assert {
        ("kernel", "build"),
        ("kernel", "comm-fusion"),
        ("kernel", "jit"),
        ("kernel", "verify"),
        ("dbg", "exception"),
        ("dbg", "sanitize"),
        ("profiler", "op-pipe"),
        ("exp", "record"),
        ("exp", "promote"),
        ("exp", "factor-contrast", "list"),
        ("exp", "factor-contrast", "serving-accept"),
    } <= targets

    # Clean repository passes both new R2-30 gates.
    assert mod.check_command_scoped_doc_flag_coverage(REPO_ROOT, discovered, _CANONICAL_ALIAS_MAP) == []
    assert mod.check_example_contracts(REPO_ROOT, discovered, _CANONICAL_ALIAS_MAP) == []

    # Build a synthetic mirror of docs + guides for targeted mutation vetoes.
    mirror = tmp_path / "mirror"
    for rel in ("docs/cli-and-mcp.md", "docs/cli-and-mcp.en.md"):
        dst = mirror / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
    for guide in (REPO_ROOT / "mindie_agent" / "_guides").glob("*.md"):
        dst = mirror / "mindie_agent" / "_guides" / guide.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(guide.read_text(encoding="utf-8"), encoding="utf-8")

    assert mod.check_command_scoped_doc_flag_coverage(mirror, discovered, _CANONICAL_ALIAS_MAP) == []
    assert mod.check_example_contracts(mirror, discovered, _CANONICAL_ALIAS_MAP) == []

    # Veto 1 (context sensitivity): strip `--artifact-sha256` ONLY from `kernel verify` while keeping it on `dbg sanitize`!
    zh_path = mirror / "docs" / "cli-and-mcp.md"
    orig_zh = zh_path.read_text(encoding="utf-8")
    mut_lines = []
    for line in orig_zh.splitlines():
        if line.startswith("| `mindie kernel verify` |") or "kernel verify --universal-bench" in line:
            line = line.replace("`--artifact-sha256`、", "").replace(" --artifact-sha256 \"$release_artifact_sha\"", "")
        mut_lines.append(line)
    mut_zh = "\n".join(mut_lines) + "\n"
    assert "--artifact-sha256" in mut_zh  # still present globally on dbg sanitize!
    zh_path.write_text(mut_zh, encoding="utf-8")
    v_ctx = mod.check_command_scoped_doc_flag_coverage(mirror, discovered, _CANONICAL_ALIAS_MAP)
    assert any("kernel verify" in msg and "--artifact-sha256" in msg for msg in v_ctx), v_ctx
    zh_path.write_text(orig_zh, encoding="utf-8")

    # Veto 2 (missing newly audited flags + stale table flag in English doc):
    en_path = mirror / "docs" / "cli-and-mcp.en.md"
    orig_en = en_path.read_text(encoding="utf-8")
    en_mut = (
        orig_en.replace("`--biu-db`, ", "")
        .replace('--biu-db "$BIU_DB" ', "")
        .replace("`--num-chunks`, ", "")
        .replace("--num-chunks 4 ", "")
        .replace("`--factor`, ", "")
        .replace("| `mindie kernel comm-fusion` | ", "| `mindie kernel comm-fusion` | `--ghost-stale-flag`, ")
    )
    en_path.write_text(en_mut, encoding="utf-8")
    v_en = mod.check_command_scoped_doc_flag_coverage(mirror, discovered, _CANONICAL_ALIAS_MAP)
    assert any("profiler op-pipe" in msg and "--biu-db" in msg for msg in v_en), v_en
    assert any("kernel comm-fusion" in msg and "--num-chunks" in msg for msg in v_en), v_en
    assert any("exp factor-contrast list" in msg and "--factor" in msg for msg in v_en), v_en
    assert any("kernel comm-fusion" in msg and "--ghost-stale-flag" in msg for msg in v_en), v_en
    en_path.write_text(orig_en, encoding="utf-8")

    # Veto 3 (standalone `--ablate-all` omitting `--sku` in stack.md):
    stack_path = mirror / "mindie_agent" / "_guides" / "stack.md"
    orig_stack = stack_path.read_text(encoding="utf-8")
    stack_path.write_text(orig_stack.replace(" --sku Ascend950DT_9582", ""), encoding="utf-8")
    v_sku = mod.check_example_contracts(mirror, discovered, _CANONICAL_ALIAS_MAP)
    assert any("stack.md" in msg and "--ablate-all" in msg and "--sku" in msg for msg in v_sku), v_sku
    stack_path.write_text(orig_stack, encoding="utf-8")

    # Veto 4 (sanitizer producer missing mandatory identity field in en doc):
    en_path.write_text(orig_en.replace('--source-sha256 "$source_sha" ', ""), encoding="utf-8")
    v_id = mod.check_example_contracts(mirror, discovered, _CANONICAL_ALIAS_MAP)
    assert any("cli-and-mcp.en.md" in msg and "--source-sha256" in msg for msg in v_id), v_id
    en_path.write_text(orig_en, encoding="utf-8")

    # Veto 5 (sanitizer producer variant mismatch vs consumer `--require-sanitizer-check` tuple in replay.md):
    replay_path = mirror / "mindie_agent" / "_guides" / "replay.md"
    orig_replay = replay_path.read_text(encoding="utf-8")
    replay_path.write_text(orig_replay.replace("--variant candidate", "--variant wrong_variant"), encoding="utf-8")
    v_tup = mod.check_example_contracts(mirror, discovered, _CANONICAL_ALIAS_MAP)
    assert any("replay.md" in msg and "does not match" in msg for msg in v_tup), v_tup
    replay_path.write_text(orig_replay, encoding="utf-8")
