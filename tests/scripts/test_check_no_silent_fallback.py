# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Unit & contract tests for permanent CI silent-fallback gate (`scripts/ci/check_no_silent_fallback.py`).

[Invariants]
- Tests BOTH positive smoking-gun bugs across `SFG-001`..`SFG-012` AND negative legitimate explicit patterns
  (documented SSH key lookup, `--source auto` DB/CSV dispatch, `receipt_warning`, optional `FileNotFoundError`,
  narrow scalar parsing, `BlockingIOError` lock probes, and `SystemExit(None)`).
- Covers all Gate #27 V3-B regressions: `except*` (`TryStar`), comment-immune reporting checks, `_is_numeric_zero`
  (`False` != `0`), exit-2 on non-UTF-8 / unreadable files, and `tmp_path`-isolated multi-file CLI checks.
- Pure CPU Tier 0/1 tests with full `tmp_path` isolation; zero writes to repo tree.
[Timeouts & Locks] Fast static AST tests (<2s).
[Side-Effect Policy] Strictly read-only on repository files; writes only inside pytest `tmp_path`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_DIR = REPO_ROOT / "scripts" / "ci"
if str(CI_DIR) not in sys.path:
    sys.path.insert(0, str(CI_DIR))

import check_no_silent_fallback as sfg  # noqa: E402


def _rules_for(source: str, rel: str = "mindie_agent/sim/sample.py") -> set[str]:
    return {f.rule for f in sfg.scan_source(source, rel)}


@pytest.mark.parametrize(
    ("rule", "rel", "snippet"),
    [
        (
            "SFG-001",
            "mindie_agent/sim/prediction/operators/sharedkv/l0_sync.py",
            "def p50(table):\n    try:\n        return table.cell('P12').p50\n    except ModelingError:\n        return 0.0\n",
        ),
        (
            "SFG-001",
            "mindie_agent/core/host_spec.py",
            "def probe():\n    try:\n        return read_dev()\n    except OSError:\n        return ('none', ())\n",
        ),
        (
            "SFG-001",
            "mindie_agent/core/host_spec.py",
            "def comment_bypass():\n    try:\n        return read_dev()\n    except OSError:\n        # no receipt_warning needed\n        return {}\n",
        ),
        (
            "SFG-001",
            "mindie_agent/core/host_spec.py",
            "def trystar_swallow():\n    try:\n        return read_dev()\n    except* ValueError:\n        return 0.0\n",
        ),
        (
            "SFG-001",
            "mindie_agent/core/host_spec.py",
            "def non_scalar_parse():\n    try:\n        return load_json(path)\n    except ValueError:\n        return None\n",
        ),
        (
            "SFG-001",
            "mindie_agent/core/host_spec.py",
            "def scalar_parse_zero_fallback(s):\n    try:\n        return float(s)\n    except ValueError:\n        return 0.0\n",
        ),
        (
            "SFG-002",
            "mindie_agent/profiler/bench/campaign_runner.py",
            "def gather(fn, group_id, obj):\n    try:\n        return fn(obj, group=group_id)\n    except TypeError:\n        return fn(obj)\n",
        ),
        (
            "SFG-003",
            "mindie_agent/exp/cli.py",
            "def check(evidence):\n    return bool(evidence.get('generalization_ok', True))\n",
        ),
        (
            "SFG-003",
            "mindie_agent/profiler/bench/subgraph_runtime.py",
            "def make_res():\n    return {'minimum_ms': 0.0, 'validated': True}\n",
        ),
        (
            "SFG-004",
            "mindie_agent/sim/hub/abi_resolver.py",
            "def resolve(logical_op):\n    implementation = f'{logical_op.semantic_kind}_composite'\n    return _Abi(implementation, '', 'torch_composite')\n",
        ),
        (
            "SFG-004",
            "mindie_agent/sim/prediction/runtime/host_submission.py",
            "class SubmissionPolicy:\n    framework_dispatch_ms: float = 0.0\n",
        ),
        (
            "SFG-004",
            "mindie_agent/workflows/calibrate_stack.py",
            "def sku(env_doc):\n    return str(env_doc.get('sku') or 'Ascend910_9392')\n",
        ),
        (
            "SFG-004",
            "mindie_agent/sim/onboarding/profiler_normalizer.py",
            "def arch(sku):\n    return 'A3' if sku.startswith('Ascend910_93') else 'A2'\n",
        ),
        (
            "SFG-005",
            "mindie_agent/sim/prediction/operator_analysis.py",
            "def _ep_owner_for_replica(phys_rank, ep_degree):\n    try:\n        return lookup(phys_rank)\n    except ModelingError:\n        return int(phys_rank) % ep_degree\n",
        ),
        (
            "SFG-006",
            "mindie_agent/sim/hub/evaluator.py",
            "def evaluate(plan):\n    return _typed_replay(plan) if ok else _legacy_replay(plan)\n",
        ),
        (
            "SFG-006",
            "mindie_agent/sim/public/sdk.py",
            "def evaluate_step(req):\n    spine = default_spine()\n    return spine.run(req)\n",
        ),
        (
            "SFG-007",
            "mindie_agent/cli/main.py",
            "def finish(result):\n    return normalize_exit_code(result) if result is None or isinstance(result, int) else 1\n",
        ),
        (
            "SFG-007",
            "mindie_agent/remote/subreaper_daemon.py",
            "def wait_child():\n    try:\n        return wait()\n    except ChildProcessError:\n        rc = 0\n",
        ),
        (
            "SFG-007",
            "mindie_agent/workflows/model_advisor.py",
            "def rank():\n    try:\n        return run_sim()\n    except Exception:\n        res = analytical()\n        return res\n",
        ),
        (
            "SFG-008",
            "mindie_agent/core/sqlite.py",
            "def open_db(conn, mode):\n    conn.execute(f'PRAGMA journal_mode = {mode};')\n",
        ),
        (
            "SFG-008",
            "mindie_agent/core/sqlite.py",
            "def ro_uri(db_path, uri):\n    if not Path(f'{db_path}-wal').exists():\n        uri = f'{uri}?immutable=1'\n",
        ),
        (
            "SFG-009",
            "mindie_agent/remote/auth.py",
            "def fingerprint(key_path):\n    return hashlib.sha256(str(key_path).encode('utf-8')).hexdigest()\n",
        ),
        (
            "SFG-009",
            "mindie_agent/sim/public/calibration_bundle.py",
            "def verify(doc, bundle_sha):\n    return doc.get('bundle_sha256', bundle_sha) == bundle_sha\n",
        ),
        (
            "SFG-010",
            "mindie_agent/profiler/abi/tensor_contracts.py",
            "def __getattr__(name):\n    return getattr(import_module('mindie_agent.contracts.signatures'), name)\n",
        ),
        (
            "SFG-010",
            "mindie_agent/sim/prediction/engine.py",
            "from .runtime.contracts import *\n",
        ),
        (
            "SFG-011",
            "mindie_agent/check/checkpoint.py",
            "def build_remote_checkpoint_script() -> str:\n    return '''\nimport json\n"
            + "\n".join(f"x{i} = {i}" for i in range(36))
            + "\ndef run():\n    pass\n'''\n",
        ),
        (
            "SFG-012",
            "mindie_agent/contracts/wire.py",
            "def check_nodes(nodes, timed):\n    return list(zip(nodes, timed, strict=False))\n",
        ),
    ],
)
def test_catches_positive_smoking_guns(rule: str, rel: str, snippet: str) -> None:
    assert rule in _rules_for(snippet, rel), f"Expected {rule} in {rel}, got {sfg.scan_source(snippet, rel)}"


@pytest.mark.parametrize(
    ("desc", "rel", "snippet"),
    [
        (
            "documented_ssh_default_key_lookup",
            "mindie_agent/remote/ssh_pool.py",
            """
def resolve_key(auth_dir, ssh_cfg_entry):
    resolved_identity = None
    if not ssh_cfg_entry:
        for fallback_key in (auth_dir / "keys" / "id_ed25519", auth_dir / "ssh" / "id_ed25519"):
            if fallback_key.is_file():
                resolved_identity = str(fallback_key)
                break
    return resolved_identity
""",
        ),
        (
            "documented_source_auto_db_csv_dispatch",
            "mindie_agent/profiler/analyze/segment.py",
            """
def discover_rank_sources(root, *, source="auto"):
    if source not in {"auto", "db", "csv", "trace"}:
        raise ProfilerUsageError(f"unknown source mode {source!r}")
    if source == "db":
        return load_db(root)
    return load_csv(root) if has_csv(root) else load_db(root)
""",
        ),
        (
            "explicit_receipt_warning_after_remote_success",
            "mindie_agent/remote/ops_files.py",
            """
def read_with_ledger(remote_res, ledger):
    try:
        ledger.record(remote_res)
    except OSError as exc:
        return ReadResult(ok=True, data=remote_res, receipt_unconfirmed=True, receipt_warning=str(exc))
    return ReadResult(ok=True, data=remote_res)
""",
        ),
        (
            "explicit_optional_file_not_found_returns_none_or_false",
            "mindie_agent/core/artifacts.py",
            """
def read_optional_manifest(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None

def has_optional_marker(path):
    try:
        path.read_text(encoding="utf-8")
        return True
    except FileNotFoundError:
        return False
""",
        ),
        (
            "narrow_scalar_parsing_exempt",
            "mindie_agent/core/cli_kit.py",
            """
def parse_opt_float(raw):
    try:
        return float(str(raw).strip())
    except (ValueError, TypeError):
        return None
""",
        ),
        (
            "narrow_decimal_is_finite_exempt",
            "mindie_agent/profiler/sources/sources_csv.py",
            """
def parse_opt_decimal(s):
    try:
        value = Decimal(s)
        return float(value) if value.is_finite() else None
    except (InvalidOperation, ValueError):
        return None
""",
        ),
        (
            "typeerror_with_builtin_conversion_not_retry",
            "mindie_agent/coord/fleet_probe.py",
            """
def parse_val(raw):
    try:
        return decode(raw)
    except (KeyError, TypeError, ValueError):
        return str(raw)
""",
        ),
        (
            "blocking_io_lock_probe_true",
            "mindie_agent/coord/host_queue_remote.py",
            """
def is_locked(fd):
    try:
        flock_nb(fd)
        return False
    except BlockingIOError:
        return True
""",
        ),
        (
            "sysexit_none_is_exit_zero",
            "mindie_agent/cli/main.py",
            """
def run_main(fn):
    try:
        return fn()
    except SystemExit as exc:
        return normalize_exit_code(exc.code) if exc.code is None or isinstance(exc.code, int) else 1
""",
        ),
        (
            "bool_false_not_confused_with_numeric_zero",
            "mindie_agent/profiler/bench/subgraph_runtime.py",
            """
def make_policy():
    return {"minimum_ms": False, "validated": True}
""",
        ),
        (
            "timeout_raised_before_oserror_raising_domain_error",
            "mindie_agent/core/host_spec.py",
            """
def detect_npu():
    try:
        return scan_dev()
    except TimeoutError:
        raise
    except OSError as exc:
        raise HostProbeError("NPU probe failed") from exc
""",
        ),
        (
            "verified_wal_pragma_fetch",
            "mindie_agent/core/sqlite.py",
            """
def enable_wal(conn):
    row = conn.execute("PRAGMA journal_mode = wal;").fetchone()
    if row is None or str(row[0]).lower() != "wal":
        raise RuntimeError("WAL unavailable")
""",
        ),
        (
            "adjacent_pair_slice_zip",
            "mindie_agent/contracts/ascend_topology.py",
            """
def is_contiguous(phy_ids):
    return bool(phy_ids) and all(a + 1 == b for a, b in zip(phy_ids, phy_ids[1:], strict=False))
""",
        ),
        (
            "pep562_init_lazy_export",
            "mindie_agent/coord/__init__.py",
            """
def __getattr__(name):
    return getattr(import_module(".api", __name__), name)
""",
        ),
        (
            "spine_owner_allowed_eval",
            "mindie_agent/sim/hub/evaluator.py",
            """
def run_hub(case, recipes, primitives):
    return EvaluationContext.create(case, recipes, primitives)
""",
        ),
        (
            "strict_gate_boolean_check",
            "mindie_agent/exp/cli.py",
            """
def check_gate(evidence):
    if evidence.get("generalization_ok") is not True:
        raise GateError("missing generalization_ok=True")
""",
        ),
    ],
)
def test_zero_false_positives_on_legitimate_explicit_patterns(desc: str, rel: str, snippet: str) -> None:
    hits = sfg.scan_source(snippet, rel)
    assert hits == [], f"Unexpected false positive for {desc}: {hits}"


def test_cli_json_exit_codes_and_io_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clean_file = tmp_path / "mindie_agent" / "clean.py"
    clean_file.parent.mkdir(parents=True)
    clean_file.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")

    rc_clean = sfg.main(["--root", str(tmp_path), "--path", str(clean_file), "--json"])
    assert rc_clean == 0
    clean_doc = json.loads(capsys.readouterr().out)
    assert clean_doc["ok"] is True
    assert clean_doc["files_scanned"] == 1
    assert clean_doc["summary"]["total"] == 0

    bad_file = tmp_path / "mindie_agent" / "bad.py"
    bad_file.write_text("def f(d):\n    return d.get('qualified', True)\n", encoding="utf-8")
    rc_bad = sfg.main(["--root", str(tmp_path), "--path", str(bad_file), "--json"])
    assert rc_bad == 1
    bad_doc = json.loads(capsys.readouterr().out)
    assert bad_doc["ok"] is False
    assert bad_doc["summary"]["by_rule"] == {"SFG-003": 1}
    assert bad_doc["findings"][0]["file"] == "mindie_agent/bad.py"

    # Missing path -> exit 2
    rc_missing = sfg.main(["--root", str(tmp_path), "--path", str(tmp_path / "missing.py"), "--json"])
    assert rc_missing == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Non-UTF-8 file -> exit 2 (both JSON and stderr modes)
    non_utf8 = tmp_path / "mindie_agent" / "bad_enc.py"
    non_utf8.write_bytes(b"# \xff\xfe\nx = 1\n")
    rc_enc_json = sfg.main(["--root", str(tmp_path), "--path", str(non_utf8), "--json"])
    assert rc_enc_json == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    rc_enc_txt = sfg.main(["--root", str(tmp_path), "--path", str(non_utf8)])
    assert rc_enc_txt == 2
    assert "check_no_silent_fallback:" in capsys.readouterr().err

    # Unreadable file (OSError / PermissionError) -> exit 2
    unreadable = tmp_path / "mindie_agent" / "locked.py"
    unreadable.write_text("x = 1\n", encoding="utf-8")
    real_read_text = Path.read_text

    def deny_locked(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "locked.py":
            raise PermissionError(f"permission denied: {self}")
        return real_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", deny_locked)
    rc_perm = sfg.main(["--root", str(tmp_path), "--path", str(unreadable), "--json"])
    assert rc_perm == 2
    perm_doc = json.loads(capsys.readouterr().out)
    assert perm_doc["ok"] is False
    assert "permission denied" in perm_doc["error"]


def test_dogfood_self_is_clean_and_multifile_fixture_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_self = sfg.main(["--root", str(REPO_ROOT), "--path", "scripts/ci/check_no_silent_fallback.py", "--json"])
    self_doc = json.loads(capsys.readouterr().out)
    assert rc_self == 0, self_doc
    assert self_doc["summary"]["total"] == 0

    eval_fixture = tmp_path / "mindie_agent" / "sim" / "hub" / "evaluator.py"
    eval_fixture.parent.mkdir(parents=True)
    eval_fixture.write_text(
        "def run(plan):\n    return _legacy_replay(plan)\n",
        encoding="utf-8",
    )
    auth_fixture = tmp_path / "mindie_agent" / "remote" / "auth.py"
    auth_fixture.parent.mkdir(parents=True)
    auth_fixture.write_text(
        "def fp(key_path):\n    return hashlib.sha256(str(key_path).encode('utf-8')).hexdigest()\n",
        encoding="utf-8",
    )
    rc_multi = sfg.main([
        "--root",
        str(tmp_path),
        "--path",
        "mindie_agent/sim/hub/evaluator.py",
        "--path",
        "mindie_agent/remote/auth.py",
        "--json",
    ])
    multi_doc = json.loads(capsys.readouterr().out)
    assert rc_multi == 1
    assert multi_doc["files_scanned"] == 2
    assert set(multi_doc["summary"]["by_rule"]) == {"SFG-006", "SFG-009"}
