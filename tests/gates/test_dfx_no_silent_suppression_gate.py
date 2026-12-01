# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-3 TRUE-RED tests for 7th CI AST gate `scripts/ci/check_dfx_no_silent_suppression.py` (DFX001-005 + all 6 RTA-11 anti-bypass checks)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from mindie_agent.core.io import atomic_write_text

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_dfx_no_silent_suppression.py"


def _load_gate() -> ModuleType:
    assert GATE_SCRIPT.is_file(), f"Missing 7th CI AST gate: {GATE_SCRIPT}"
    spec = importlib.util.spec_from_file_location("check_dfx_no_silent_suppression", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier0
def test_dfx001_catches_broad_suppression_multi_stmt_conditional_raise_and_falsy_rhs() -> None:
    """DFX001 + RTA-11 #1/#2: Catch pass/comment/multi-stmt, conditional `if cond: raise; return {}`, and falsy RHS `last_error = None`."""
    gate = _load_gate()

    # 1. Bare except and broad except pass / return {} / return [] / return None / multi-statement comment
    for bad in (
        "try:\n    work()\nexcept:\n    pass\n",
        "try:\n    work()\nexcept Exception:\n    # ignore me\n    return {}\n",
        "try:\n    work()\nexcept Exception:\n    x = 1\n    return []\n",
        "try:\n    work()\nexcept (OSError, Exception):\n    return None\n",
        # RTA-11 #1: conditional raise followed by silent fallback return {}
        "def q(flag):\n    try:\n        work()\n    except Exception:\n        if flag:\n            raise\n        return {}\n",
        # RTA-11 #2: falsy RHS error assignment bypass
        "def f():\n    try:\n        work()\n    except Exception:\n        last_error = None\n        degraded = False\n",
    ):
        hits = gate.scan_source(bad, 'mindie_agent/demo/mod.py')
        assert any("DFX001" in h for h in hits), f"Expected DFX001 for:\n{bad}\nGot: {hits}"

    # Valid unconditional raise, explicit logging, or non-falsy error recording pass cleanly
    for good in (
        "def f():\n    try:\n        work()\n    except Exception:\n        raise\n",
        "def f(flag):\n    try:\n        work()\n    except Exception:\n        if flag:\n            raise\n        else:\n            raise RuntimeError('boom')\n",
        "def f(logger):\n    try:\n        work()\n    except Exception as exc:\n        logger.warning('failed: %s', exc)\n        return None\n",
        "def f():\n    try:\n        work()\n    except Exception as exc:\n        last_error = str(exc)\n        return {'ok': False, 'error': last_error}\n",
    ):
        hits = gate.scan_source(good, 'mindie_agent/demo/mod.py')
        assert hits == [], f"Unexpected DFX hit on valid code:\n{good}\nGot: {hits}"


@pytest.mark.tier0
def test_dfx002_catches_fake_green_dict_tuple_kw_optimistic_true_and_fake_degraded_false() -> None:
    """DFX002 + RTA-11 #3/#4: Catch fake-green dicts/tuples/kwargs, fake `degraded: False`, and optimistic `return True`."""
    gate = _load_gate()

    for bad in (
        # Dict fake green
        "def f():\n    try:\n        probe()\n    except OSError:\n        return {'status': 'healthy'}\n",
        # Tuple fake green (RTA-11 #3)
        "def f():\n    try:\n        probe()\n    except OSError:\n        return ('healthy', 'ok')\n",
        # Keyword fake green
        "def f():\n    try:\n        probe()\n    except OSError:\n        return LockInfo(locked=True)\n",
        # Fake degraded=False bypass (RTA-11 #4)
        "def f():\n    try:\n        probe()\n    except OSError:\n        return {'status': 'healthy', 'degraded': False}\n",
        # Empty degraded_reasons bypass (RTA-11 #4)
        "def f():\n    try:\n        probe()\n    except OSError:\n        return {'status': 'ok', 'degraded': True, 'degraded_reasons': []}\n",
        # Optimistic return True in validation/feasibility/health function
        "def _minimum_request_fits():\n    try:\n        check()\n    except ValueError:\n        return True\n",
        "def check_health():\n    try:\n        check()\n    except OSError:\n        return True\n",
    ):
        hits = gate.scan_source(bad, 'mindie_agent/demo/mod.py')
        assert any("DFX002" in h for h in hits), f"Expected DFX002 for:\n{bad}\nGot: {hits}"

    # Valid P4.1 receipt_unconfirmed=True and explicit degraded=True with non-empty degraded_reasons pass
    for good in (
        "def f(res):\n    try:\n        write_receipt()\n    except OSError as exc:\n        return attach_receipt_warning(res, str(exc))\n",
        "def f():\n    try:\n        probe()\n    except OSError as exc:\n        return {'status': 'ok', 'degraded': True, 'degraded_reasons': [str(exc)]}\n",
        "def f():\n    try:\n        write_receipt()\n    except OSError as exc:\n        return {'status': 'completed', 'receipt_unconfirmed': True, 'receipt_warning': str(exc)}\n",
    ):
        hits = gate.scan_source(good, 'mindie_agent/demo/mod.py')
        assert hits == [], f"Unexpected DFX002 hit on valid degraded/P4.1 code:\n{good}\nGot: {hits}"


@pytest.mark.tier0
def test_dfx003_catches_suppress_including_aliases() -> None:
    """DFX003 + RTA-11: Catch contextlib.suppress(Exception|BaseException) including aliased imports."""
    gate = _load_gate()

    for bad in (
        "import contextlib\nwith contextlib.suppress(Exception):\n    close_fd()\n",
        "from contextlib import suppress\nwith suppress(BaseException):\n    close_fd()\n",
        "from contextlib import suppress as sup\nwith sup(Exception):\n    close_fd()\n",
        "import contextlib as cl\nwith cl.suppress(OSError, Exception):\n    close_fd()\n",
    ):
        hits = gate.scan_source(bad, 'mindie_agent/demo/mod.py')
        assert any("DFX003" in h for h in hits), f"Expected DFX003 for:\n{bad}\nGot: {hits}"

    # Narrow specific exception suppress is allowed
    narrow = "from contextlib import suppress\nwith suppress(FileNotFoundError):\n    unlink_tmp()\n"
    assert gate.scan_source(narrow, 'mindie_agent/demo/mod.py') == []


@pytest.mark.tier0
def test_dfx004_and_dfx005_catch_json_sqlite_and_timeout_swallows() -> None:
    """DFX004 (JSON/SQLite silent swallow incl. conditional raise) and DFX005 (TimeoutError silent swallow)."""
    gate = _load_gate()

    for bad_004 in (
        "import json\ndef f(s):\n    try:\n        return json.loads(s)\n    except json.JSONDecodeError:\n        return {}\n",
        "import sqlite3\ndef f(conn, strict):\n    try:\n        conn.execute('SELECT 1')\n    except sqlite3.OperationalError:\n        if strict:\n            raise\n        return {}\n",
        "import sqlite3\ndef f(conn):\n    try:\n        conn.execute('SELECT 1')\n    except sqlite3.DatabaseError:\n        pass\n",
    ):
        hits = gate.scan_source(bad_004, 'mindie_agent/demo/mod.py')
        assert any("DFX004" in h for h in hits), f"Expected DFX004 for:\n{bad_004}\nGot: {hits}"

    # Explicit corrupt return is allowed for DFX004
    ok_004 = (
        "import json\ndef f(s):\n    try:\n        return json.loads(s)\n"
        "    except json.JSONDecodeError as exc:\n        return ('corrupt', str(exc))\n"
    )
    assert gate.scan_source(ok_004, 'mindie_agent/demo/mod.py') == []

    for bad_005 in (
        "def f():\n    try:\n        work()\n    except TimeoutError:\n        pass\n",
        "from contextlib import suppress\ndef f():\n    with suppress(TimeoutError, OSError):\n        work()\n",
    ):
        hits = gate.scan_source(bad_005, 'mindie_agent/demo/mod.py')
        assert any("DFX005" in h for h in hits), f"Expected DFX005 for:\n{bad_005}\nGot: {hits}"

    ok_005 = "def f():\n    try:\n        work()\n    except TimeoutError:\n        raise\n"
    assert gate.scan_source(ok_005, 'mindie_agent/demo/mod.py') == []


@pytest.mark.tier0
def test_dfx_allow_validation_blacklists_stale_allow_and_ratchet(tmp_path: Path) -> None:
    """RTA-11 #5/#6: Enforce strict # dfx-allow syntax, double blacklists, stale-allow, and MAX_DFX_ALLOW_ANNOTATIONS=30 ratchet."""
    gate = _load_gate()
    assert gate.MAX_DFX_ALLOW_ANNOTATIONS == 30

    # Valid annotation on best-effort cleanup outside blacklists passes
    valid_cleanup = (
        "def close_stream(s):\n"
        "    try:\n"
        "        s.close()\n"
        "    except Exception:  # dfx-allow: best-effort-cleanup (stream already torn down on exit)\n"
        "        pass\n"
    )
    assert gate.scan_source(valid_cleanup, 'mindie_agent/demo/cleanup.py') == []

    # Invalid category / short reason -> DFX-BAD-ALLOW
    bad_reason = (
        "def f():\n"
        "    try:\n"
        "        work()\n"
        "    except Exception:  # dfx-allow: best-effort-cleanup (short)\n"
        "        pass\n"
    )
    assert any("DFX-BAD-ALLOW" in h for h in gate.scan_source(bad_reason, 'mindie_agent/demo/a.py'))

    bad_cat = (
        "def f():\n"
        "    try:\n"
        "        work()\n"
        "    except Exception:  # dfx-allow: custom-hack (trying to bypass gate)\n"
        "        pass\n"
    )
    assert any("DFX-BAD-ALLOW" in h for h in gate.scan_source(bad_cat, 'mindie_agent/demo/a.py'))

    # best-effort-cache-read forbidden in functions that write/persist
    cache_in_writer = (
        "def save_state(p):\n"
        "    atomic_write_text(p, 'x')\n"
        "    try:\n"
        "        read_cache()\n"
        "    except Exception:  # dfx-allow: best-effort-cache-read (cache lookup may miss)\n"
        "        pass\n"
    )
    assert any("DFX-FORBIDDEN-ALLOW" in h for h in gate.scan_source(cache_in_writer, 'mindie_agent/demo/a.py'))

    # Forbidden path blacklist (install/hosts.py, coord/machines.py, sql.py)
    for forbidden_rel in (
        'mindie_agent/install/hosts.py',
        'mindie_agent/coord/machines.py',
        'mindie_agent/bridges/sql.py',
    ):
        hits = gate.scan_source(valid_cleanup, forbidden_rel)
        assert any("DFX-FORBIDDEN-ALLOW" in h for h in hits), f"Expected blacklist hit for {forbidden_rel}: {hits}"

    # Forbidden function token blacklist (verify_, upsert_, run_doctor)
    for fn_name in ("verify_checksum", "upsert_record", "run_doctor"):
        src = valid_cleanup.replace("close_stream", fn_name)
        hits = gate.scan_source(src, 'mindie_agent/demo/a.py')
        assert any("DFX-FORBIDDEN-ALLOW" in h for h in hits), f"Expected fn blacklist hit for {fn_name}: {hits}"

    # Stale allow on already-valid handler -> DFX-STALE-ALLOW
    stale = (
        "def f():\n"
        "    try:\n"
        "        work()\n"
        "    except Exception:  # dfx-allow: best-effort-cleanup (unnecessary annotation here)\n"
        "        raise\n"
    )
    assert any("DFX-STALE-ALLOW" in h for h in gate.scan_source(stale, 'mindie_agent/demo/a.py'))

    # Ratchet breach (> MAX_DFX_ALLOW_ANNOTATIONS=30) -> DFX-RATCHET-EXCEEDED
    fake_repo = tmp_path / "repo"
    mod_file = fake_repo / "mindie_agent" / "demo" / "many.py"
    mod_file.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"def cleanup_{i}(s):\n    try:\n        s.close()\n"
        f"    except Exception:  # dfx-allow: best-effort-cleanup (teardown handle number {i:02d})\n        pass\n"
        for i in range(31)
    ]
    atomic_write_text(mod_file, "\n".join(blocks))
    repo_hits = gate.check_repo(fake_repo)
    assert any("DFX-RATCHET-EXCEEDED" in h for h in repo_hits), f"Expected ratchet breach, got: {repo_hits}"


@pytest.mark.tier0
@pytest.mark.case_timeout(120)
def test_production_package_passes_dfx_gate_with_zero_violations() -> None:
    """Check every production module and enforce the repository-wide annotation ratchet."""
    violations = _load_gate().check_repo(REPO_ROOT)
    assert violations == [], "DFX silent suppression violations:\n" + "\n".join(violations)
