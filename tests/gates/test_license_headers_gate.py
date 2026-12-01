# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit & repo-wide tests for CI gate `scripts/ci/check_license_headers.py`."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"

_HASH_HEADER_2026 = (
    "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
    "# MindIE is licensed under Mulan PSL v2.\n"
    "# You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
    "# You may obtain a copy of Mulan PSL v2 at:\n"
    "#          http://license.coscl.org.cn/MulanPSL2\n"
    '# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n'
    "# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
    "# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
    "# See the Mulan PSL v2 for more details.\n"
)

_BLOCK_HEADER_2026 = (
    "/*\n"
    " * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
    " * MindIE is licensed under Mulan PSL v2.\n"
    " * You can use this software according to the terms and conditions of the Mulan PSL v2.\n"
    " * You may obtain a copy of Mulan PSL v2 at:\n"
    " *          http://license.coscl.org.cn/MulanPSL2\n"
    ' * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,\n'
    " * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,\n"
    " * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.\n"
    " * See the Mulan PSL v2 for more details.\n"
    " */\n"
)


def _load_gate() -> ModuleType:
    assert GATE_SCRIPT.is_file(), f"Missing license header CI gate: {GATE_SCRIPT}"
    spec = importlib.util.spec_from_file_location("check_license_headers", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier0
def test_accepts_valid_year_ranges_and_rejects_invalid_headers(tmp_path: Path) -> None:
    """Valid 2026-2026 and 2024-2026 pass; reversed 2027-2026 and missing Mulan text fail."""
    gate = _load_gate()
    src_dir = tmp_path / "mindie_agent"
    src_dir.mkdir(parents=True)

    valid_2026 = src_dir / "ok_2026.py"
    valid_2026.write_text(_HASH_HEADER_2026 + '\n"""Doc."""\nX = 1\n', encoding="utf-8")

    valid_2024 = src_dir / "ok_2024.py"
    valid_2024.write_text(
        _HASH_HEADER_2026.replace("2026-2026", "2024-2026") + "\nX = 2\n",
        encoding="utf-8",
    )

    valid_c = src_dir / "ok.c"
    valid_c.write_text(
        _BLOCK_HEADER_2026.replace("2026-2026", "2024-2026") + "\nint main(void) { return 0; }\n",
        encoding="utf-8",
    )

    violations, _ = gate.scan_tree(tmp_path, fix=False)
    assert violations == [], f"Unexpected violations: {violations}"

    bad_years = src_dir / "reversed_years.py"
    bad_years.write_text(
        _HASH_HEADER_2026.replace("2026-2026", "2027-2026") + "\nX = 3\n",
        encoding="utf-8",
    )

    missing_mulan = src_dir / "missing_mulan.py"
    missing_mulan.write_text(
        "# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        "# Some custom notice only.\n\nX = 4\n",
        encoding="utf-8",
    )

    buried = src_dir / "buried_after_code.py"
    buried.write_text("X = 5\n" + _HASH_HEADER_2026, encoding="utf-8")

    violations, _ = gate.scan_tree(tmp_path, fix=False)
    joined = "\n".join(violations)
    assert "reversed_years.py" in joined
    assert "missing_mulan.py" in joined
    assert "buried_after_code.py" in joined
    assert len(violations) == 3


@pytest.mark.tier0
def test_fix_preserves_shebang_docstring_future_and_replaces_spdx(tmp_path: Path) -> None:
    """--fix preserves shebang/encoding/docstring/future imports and replaces bare SPDX lines."""
    gate = _load_gate()
    scripts_dir = tmp_path / "scripts"
    src_dir = tmp_path / "mindie_agent"
    packages_dir = tmp_path / "packages"
    scripts_dir.mkdir()
    src_dir.mkdir()
    packages_dir.mkdir()

    py_shebang = scripts_dir / "tool.py"
    py_shebang.write_text(
        "#!/usr/bin/env python3\n"
        "# SPDX-License-Identifier: MulanPSL-2.0\n"
        '"""Tool module docstring."""\n'
        "from __future__ import annotations\n"
        "VALUE = 1\n",
        encoding="utf-8",
    )

    py_coding = src_dir / "encoded.py"
    py_coding.write_text(
        "#!/usr/bin/env python3\n"
        "# -*- coding: utf-8 -*-\n"
        "X = 'ok'\n",
        encoding="utf-8",
    )

    py_keep_2024 = src_dir / "keep_2024.py"
    original_2024 = _HASH_HEADER_2026.replace("2026-2026", "2024-2026") + "\nKEEP = True\n"
    py_keep_2024.write_text(original_2024, encoding="utf-8")

    sh_file = tmp_path / "install.sh"
    sh_file.write_text("#!/usr/bin/env sh\n# Bootstrap comment\nset -eu\n", encoding="utf-8")

    ps1_file = tmp_path / "install.ps1"
    ps1_file.write_text("<#\n.SYNOPSIS\nTest\n#>\n$ErrorActionPreference = 'Stop'\n", encoding="utf-8")

    c_file = src_dir / "shim.c"
    c_file.write_text("/* SPDX-License-Identifier: MulanPSL-2.0 */\n/* Impl */\nint f(void) { return 0; }\n", encoding="utf-8")

    js_file = packages_dir / "mod.mjs"
    js_file.write_text("// SPDX-License-Identifier: MulanPSL-2.0\nexport const x = 1;\n", encoding="utf-8")

    ts_file = packages_dir / "types.d.ts"
    ts_file.write_text("export type Id = string;\n", encoding="utf-8")

    rc = gate.main(["--root", str(tmp_path), "--fix"])
    assert rc == 0

    # Verify Python shebang, SPDX removal, module __doc__, and valid syntax
    fixed_py = py_shebang.read_text(encoding="utf-8")
    assert fixed_py.startswith("#!/usr/bin/env python3\n" + _HASH_HEADER_2026)
    assert "SPDX-License-Identifier" not in fixed_py
    tree = ast.parse(fixed_py)
    assert ast.get_docstring(tree) == "Tool module docstring."

    # Verify encoding cookie stays in top 2 lines before header
    fixed_coding = py_coding.read_text(encoding="utf-8")
    assert fixed_coding.startswith("#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n" + _HASH_HEADER_2026)

    # Verify existing valid 2024-2026 header is not overwritten
    assert py_keep_2024.read_text(encoding="utf-8") == original_2024

    # Verify shell and ps1 headers
    fixed_sh = sh_file.read_text(encoding="utf-8")
    assert fixed_sh.startswith("#!/usr/bin/env sh\n" + _HASH_HEADER_2026)
    assert "# Bootstrap comment\nset -eu\n" in fixed_sh
    assert ps1_file.read_text(encoding="utf-8").startswith(_HASH_HEADER_2026)

    # Verify C/JS/TS block comments & SPDX removal
    fixed_c = c_file.read_text(encoding="utf-8")
    assert fixed_c.startswith(_BLOCK_HEADER_2026)
    assert "SPDX-License-Identifier" not in fixed_c
    assert "/* Impl */" in fixed_c

    fixed_js = js_file.read_text(encoding="utf-8")
    assert fixed_js.startswith(_BLOCK_HEADER_2026)
    assert "SPDX-License-Identifier" not in fixed_js
    assert "export const x = 1;" in fixed_js

    assert ts_file.read_text(encoding="utf-8").startswith(_BLOCK_HEADER_2026)

    # Idempotent second pass makes 0 changes and 0 violations
    violations, fixed_count = gate.scan_tree(tmp_path, fix=True)
    assert violations == []
    assert fixed_count == 0


@pytest.mark.tier0
def test_strip_license_header_preserves_shebang_and_business_lines() -> None:
    """strip_license_header strips only the standard leading Mulan block + <=1 blank line."""
    gate = _load_gate()

    py_src = "#!/usr/bin/env python3\n" + _HASH_HEADER_2026 + '\n"""Doc."""\n\nX = 1\n'
    assert gate.strip_license_header(py_src) == '#!/usr/bin/env python3\n"""Doc."""\n\nX = 1\n'

    py_2024 = _HASH_HEADER_2026.replace("2026-2026", "2024-2026") + "\nA = 1\nB = 2\n"
    assert gate.strip_license_header(py_2024) == "A = 1\nB = 2\n"

    # Preserves extra blank lines beyond 1
    py_double_blank = _HASH_HEADER_2026 + "\n\nA = 1\n"
    assert gate.strip_license_header(py_double_blank) == "\nA = 1\n"

    js_src = _BLOCK_HEADER_2026 + "\nexport const a = 1;\n"
    assert gate.strip_license_header(js_src) == "export const a = 1;\n"

    js_shebang = "#!/usr/bin/env node\n" + _BLOCK_HEADER_2026 + "\nconsole.log(1);\n"
    assert gate.strip_license_header(js_shebang) == "#!/usr/bin/env node\nconsole.log(1);\n"

    # Untouched when no standard Mulan license header is present
    regular_comment = "# Regular comment\n# Not a license\nX = 1\n"
    assert gate.strip_license_header(regular_comment) == regular_comment
    block_comment = "/* Normal doc block */\nint x = 1;\n"
    assert gate.strip_license_header(block_comment) == block_comment


@pytest.mark.tier0
def test_exclude_prefix_skips_only_matching_paths(tmp_path: Path) -> None:
    """Repeatable --exclude-prefix skips exact matching subtrees while keeping default full scan."""
    gate = _load_gate()
    (tmp_path / "mindie_agent" / "sim").mkdir(parents=True)
    (tmp_path / "mindie_agent" / "mindie_sim_extra").mkdir(parents=True)
    (tmp_path / "tests" / "sim").mkdir(parents=True)
    (tmp_path / "mindie_agent").mkdir(parents=True, exist_ok=True)

    (tmp_path / "mindie_agent" / "sim" / "copied.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "sim" / "test_copied.py").write_text("Y = 2\n", encoding="utf-8")
    (tmp_path / "mindie_agent" / "mindie_sim_extra" / "other.py").write_text("Z = 3\n", encoding="utf-8")
    (tmp_path / "mindie_agent" / "ok.py").write_text(_HASH_HEADER_2026 + "\nOK = True\n", encoding="utf-8")

    # Default empty exclude scans everything
    default_violations, _ = gate.scan_tree(tmp_path, fix=False)
    assert len(default_violations) == 3

    # Excluding src/mindie_sim/ and tests/sim/ must NOT exclude src/mindie_sim_extra/
    filtered, _ = gate.scan_tree(
        tmp_path, fix=False, exclude_prefixes=['mindie_agent/sim/', "tests/sim/"]
    )
    assert len(filtered) == 1
    assert filtered[0].startswith('mindie_agent/mindie_sim_extra/other.py:')

    # Adding valid header to mindie_sim_extra/other.py makes CLI exit 0 under exclusions
    (tmp_path / "mindie_agent" / "mindie_sim_extra" / "other.py").write_text(
        _HASH_HEADER_2026 + "\nZ = 3\n", encoding="utf-8"
    )
    rc = gate.main(
        [
            "--root",
            str(tmp_path),
            "--exclude-prefix",
            'mindie_agent/sim/',
            "--exclude-prefix",
            "tests/sim/",
        ]
    )
    assert rc == 0


@pytest.mark.tier0
def test_repo_license_headers_gate_zero_violations() -> None:
    """Repository scan via CLI passes with exit 0 and 0 violations."""
    assert GATE_SCRIPT.is_file(), f"Missing license header CI gate: {GATE_SCRIPT}"
    gate = _load_gate()
    # Option-A S_base..S_final replay fence; remove after 08:00 bulk SPDX pass
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--root",
            str(REPO_ROOT),
            "--exclude-prefix",
            'mindie_agent/sim/',
            "--exclude-prefix",
            "tests/sim/",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"License header gate failed:\n{proc.stdout}\n{proc.stderr}"

    # Newly authored Stage 2B files inside src/mindie_sim/ must carry valid Mulan headers
    for rel in (
        'mindie_agent/sim/_dfx_trace.py',
        'mindie_agent/sim/public/workflow_facade.py',
    ):
        path = REPO_ROOT / rel
        if path.is_file():
            err = gate.validate_source(path.read_text(encoding="utf-8"), path.suffix)
            assert err is None, f"{rel} failed license header validation: {err}"
