# Release Process, Packaging & CI Gates

MindIE-Agent ships as a compact, auditable pure-Python wheel (`mindie-agent`) backed by offline wheelhouses, `< 30`-line `release-channel.json` manifests, deterministic `SHA256SUMS`, automated consumer/smoke release gates (`R3`, `R7`), and static CI gates under `scripts/ci/`.

## 1. Packaging & Dependency Ceilings (`pyproject.toml`)

- **Build Backend**: `hatchling>=1.25.0` targeting `Python >=3.11` (`3.11`, `3.12`, `3.13`), exposing console scripts `mindie-agent`, `mindie`, and `mindie-askpass`.
- **Wheel Size Ceiling (`<= 12 MiB` compressed / `<= 45 MiB` unpacked)**: Compressed `.whl` size is enforced `< 12 MiB` (`12,582,912 B`) and unpacked archive size `< 45 MiB` (`47,185,920 B`) in `scripts/release/build_release.py` and `scripts/verify_host_surface.py`.
- **Strictly 2 Runtime Dependencies**:
  - `PyYAML>=6.0,<7`
  - `packaging>=24.0`
  *(Optional extras `dev` (`pytest`, `ruff`) and `streaming` (`ijson`) are excluded from core runtime metadata.)*
- **Bundled Static Assets (`force-include` into `mindie_agent/install/_bundled/`)**:
  - `plugins/ssot.yaml` & `plugins/templates/SKILL.md.tmpl`
  - `packages/mindie-host-js/{package.json,index.mjs,win_process.mjs,paths.mjs,index.d.ts}`
  - `skills/mindie-optimize/SKILL.md` & `skills/mindie-workflows/SKILL.md`
- **Forbidden Wheel Contents**: `build_release.py` rejects any wheel containing `tests/`, `docs/`, `scripts/`, `corpora/`, `AGENTS.md`, `__pycache__/`, `.pyc`, `.pyo`, `.DS_Store`, `test.mjs`, leaked local user home paths, or PEM private key blocks.

## 2. Release Artifact Build (`scripts/release/build_release.py`)

`scripts/release/build_release.py` builds and audits release artifacts strictly inside `--output-dir` (never polluting repository `dist/` or `build/`, cleaning all staging directories in `finally`):

1. Builds the `mindie-agent` wheel and runs `validate_wheel()` (`< 12 MiB` compressed & `< 45 MiB` unpacked, exact 2 core deps, forbidden-file & secret/path scan).
2. Packages the offline wheelhouse archive (`.tar.gz`) containing `mindie-agent`, `PyYAML`, and `packaging`.
3. Emits deterministic `SHA256SUMS` covering all published release artifacts.
4. Generates `< 30`-line `release-channel.json` (`mindie-release-channel/1`) with HTTPS-only URLs, forward SemVer compatibility ranges for all 8 hosts, and corpus metadata, validated directly through `mindie_agent.install.channel.parse_release_channel()`.

## 3. Release Gates (`R3` Consumer Gate & `R7` Isolated Wheel Smoke)

### `R3` Release Consumer Gate (`scripts/release/check_r3_consumer.py`)
Calls the **real** `mindie_agent.install.channel` consumer code against `--release-dir` without mutating it:
- Verifies `< 30`-line `release-channel.json`, exact 8-host forward SemVer ranges, HTTPS-only URLs, `<= 128 MiB` download cap, and streaming `SHA256SUMS` digest verification.
- Executes 3 active negative self-checks confirming the real consumer rejects:
  1. Tampered artifact bytes / mismatched `SHA256SUMS`,
  2. `http://` downgrade URLs, and
  3. Declared payloads exceeding `128 MiB`.

### `R7` Isolated Wheel Smoke Gate (`scripts/release/check_r7_wheel_smoke.py`)
Runs end-to-end verification inside a single isolated `TemporaryDirectory` (isolating `HOME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `XDG_*`, `MINDIE_*`, `REMOTE_DEV_AUTH_DIR`, `UV_CACHE_DIR`, `TMPDIR`/`TEMP`/`TMP`) cleaned up unconditionally:
1. **Clean Venv Install & Import Purity**: Zero stdout bytes on import, zero `torch`/`torch_npu` in `sys.modules`, bundled `_bundled/` assets intact, zero leaked `AGENTS.md`, and zero-write `mindie-agent doctor`.
2. **10x Cold-Start Benchmark**: `mindie-agent --version` median `< 25 ms` on POSIX (`< 50 ms` on Windows) with zero forbidden cold-import modules (`torch`, `torch_npu`, `sqlite3`, `yaml`, `packaging`, `json`, `argparse`).
3. **Live MCP Stdio Handshake**: Clean first byte (`{` or `C`), `initialize`, `tools/list` strictly `<= 6,500 B` / `<= 1,800` tokens (KB SSOT `952 B`), and zero-`_meta` cold `kb_query`.
4. **End-to-End `n -> n+1 -> n+2` CAS & GC**: Exercises the installed wheel's `mindie_agent.install.updater` through atomic CAS pointer switching, `.inuse`-protected `<= 2`-generation GC, stable shim launch, and `< 1 s` corrupt-candidate probe rejection preserving active pointers.

## 4. Static CI Gates, Linting & Four-Tier Testing

Every commit and pre-release check should pass the static CI gates in `scripts/ci/`, Ruff linting, JS host-library tests, and affected pytest tiers:

```bash
# Core static CI gates
python3 scripts/ci/check_docs_and_agents.py         # AGENTS.md <=40L & <=800 tok, valid links, zero local paths
python3 scripts/ci/check_lf_eol.py                  # Unix LF line endings (exempts *.cmd, *.bat, binaries)
python3 scripts/ci/check_monorepo_isolation.py      # Acyclic layer graph & 100% production reachability
python3 scripts/ci/check_data_sha256.py             # Immutable runtime JSON inventory integrity
python3 scripts/ci/check_no_raw_kill0.py            # Zero raw os.kill(pid, 0) across mindie_agent/ & tests/
python3 scripts/ci/check_win_no_window.py           # Subprocess ownership in core/process.py & zero Win popups
python3 scripts/ci/check_timeout_before_oserror.py  # `except TimeoutError: raise` before `except OSError:`
python3 scripts/ci/check_cross_platform_safety.py   # Cross-platform POSIX/Windows/WSL2 safety invariants
python3 scripts/ci/check_dfx_no_silent_suppression.py
python3 scripts/ci/check_enterprise_net_invariants.py
python3 scripts/ci/check_license_headers.py

# Linter & JS host library tests
ruff check mindie_agent tests scripts
node --test packages/mindie-host-js/test.mjs

# Python test suite (isolated without creating uv.lock)
pytest -q -m "not live_npu and not live_host"
```

### Four-Tier Pytest Markers (`pyproject.toml`)
- `tier0` (`< 5 s`): Pure in-memory unit tests and golden fixtures.
- `tier1` (`< 15 s`): Local process, SQLite, and filesystem integration tests (all host/XDG/MindIE env vars isolated via `tests/conftest.py`).
- `live_npu` (`< 25 s`): Live Ascend A2/A3/A5 hardware integration (skipped unless explicitly enabled).
- `live_host` (`< 90 s`): Live 8-host CLI and canary smoke tests.

## 5. Licensing, CLA & Fork Workflow Discipline

- **License & CLA**: Distributed under [MulanPSL-2.0](../LICENSE). Every commit MUST carry a signed Ascend CLA author identity, Unix LF line endings, and explicitly staged file paths (`git add <paths>`) with zero `uv.lock` or untracked scratch artifacts.
- **Personal Fork Pull-Request Discipline**:
  - Upstream organization remotes have push explicitly disabled (`git remote set-url --push origin DISABLED_NO_PUSH_TO_ASCEND_ORG`) so contributors and automated tools never push directly to `Ascend/MindIE-Agent`.
  - Develop and verify on isolated feature branches (`feat/*`, `fix/*`) and submit Pull Requests from a personal fork for maintainer review and CI verification.
