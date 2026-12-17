# Open-Source Release Process, Packaging & Quality Gates

[简体中文](./release-process.md) | **English** · [Docs Home](./README.en.md) · [Architecture](./architecture.en.md) · [Install & Update](./install-and-update.en.md) · [Verification](./verification.en.md) · [Contributing](../CONTRIBUTING.en.md)

> [!TIP]
> **Single-Package Delivery, Air-Gap Ready, Reproducible Gates**: MindIE-Agent ships as an auditable pure-Python wheel (`mindie-agent`) accompanied by a self-contained five-file offline release bundle, a compact `< 30`-line `release-channel.json` manifest, and deterministic `SHA256SUMS` digests — verified end to end by consumer contract checks, isolated sandbox smoke tests, and open-source red-team gates.

---

## Release Artifacts & Minimal Dependency Contract

MindIE-Agent builds with `hatchling>=1.25.0` as a universal `py3-none-any` wheel targeting `Python >= 3.11` (`3.11`, `3.12`, `3.13`), exposing console entrypoints `mindie-agent`, `mindie`, and `mindie-askpass`:

| Artifact / Constraint | Specification | Engineering Rationale |
| --- | --- | --- |
| **Core Runtime Dependencies** | Strictly **`PyYAML>=6.0,<7`** and **`packaging>=24.0`** | Zero control-plane `torch` / `torch_npu` imports; trivial enterprise mirror approval |
| **Wheel Size Ceilings** | `<= 50 MiB` compressed / `<= 200 MiB` unpacked | Fast downloads and sub-second slot switches; blocks accidental fixture bloat |
| **Bundled Host & Skill Assets** | `plugins/ssot.yaml`, `SKILL.md.tmpl`, zero-dep `@mindie-agent/host-js`, and on-demand skills | Single wheel compiles and registers all 9 AI coding hosts offline |
| **Forbidden Wheel Contents** | Rejects `tests/`, `docs/`, `scripts/`, `corpora/`, `AGENTS.md`, `__pycache__`, local home paths, or private keys | Audited entry-by-entry during `build_release.py` before emitting artifacts |
| **Five-File Offline Bundle** | `install.py` + `SHA256SUMS` + `release-channel.json` + `*-wheelhouse.tar.gz` + `mindie-corpora-*.tar.gz` | Identical artifacts power both 1-line online installs and zero-network air-gapped drops |

---

## Semantic Versioning & Nine-Host Compatibility Policy

- **Monotonic SemVer & Channel Revisions**: Follows Semantic Versioning alongside a monotonically increasing integer `revision` inside `release-channel.json`, preventing rollback/downgrade replay attacks on untrusted networks.
- **Forward-Compatible Nine-Host Ranges**: `release-channel.json` (`< 30` lines, strictly `https://` URLs) embeds verified SemVer compatibility ranges sourced directly from `plugins/ssot.yaml` for all 9 AI coding hosts (`codex`, `cc`, `agy`, `dsh`, `kimi`, `wb`, `oc`, `omp`, `zcode`).
- **Non-Destructive Corpus Updates**: Public corpus archives atomically refresh `feeds/` while preserving user-distilled private units under `local/`.

---

## Building & Auditing Release Bundles

`scripts/release/build_release.py` builds and audits the complete release drop inside `--output-dir` without writing to repository `dist/` or `build/` directories, cleaning up all staging folders unconditionally:

```bash
# Build and audit wheel, offline wheelhouse, corpus archive, SHA256SUMS, and release-channel.json
python3 scripts/release/build_release.py \
  --output-dir /tmp/mindie-release-v0.2.0 \
  --corpora-dir ./corpora \
  --revision 1 \
  --json
```

Each build executes four automated checks before succeeding:
1. Builds the `mindie-agent` wheel and runs `validate_wheel()` (size caps, exact 2 core dependencies, forbidden-path and secret/home-path scan);
2. Packages the offline wheelhouse archive containing `mindie-agent`, `PyYAML`, and `packaging`;
3. Deterministically archives the Four-Tier Graded Knowledge corpus and writes filename-bound `SHA256SUMS`;
4. Generates `release-channel.json` and validates it through the real client parser `mindie_agent.install.channel.parse_release_channel()`.

---

## Pre-Release Quality, Security & Smoke Gates

Every release candidate and tagged build must pass all four automated verification suites (see [Verification Methodology](./verification.en.md) and [Documentation Governance](./doc-governance.en.md)):

### 1. Release Consumer Contract Gate & Isolated Wheel Smoke Gate

- **Release Consumer Contract Gate (`check_r3_consumer.py`)**: Exercises the real `mindie_agent.install.channel` consumer against `--release-dir` and runs 3 active negative self-checks confirming tampered `SHA256SUMS`, `http://` downgrade URLs, and oversized (`> 128 MiB`) payloads are rejected.
- **Isolated Wheel Smoke Gate (`check_r7_wheel_smoke.py`)**: Installs the wheel inside a fully env-isolated temporary directory and verifies zero import stdout noise, zero `torch`/`torch_npu` imports, cold-start latency (`< 25 ms` POSIX / `< 50 ms` Windows), live MCP stdio handshake + `kb_query`, and end-to-end dual-slot upgrade, corrupt-candidate rejection, and rollback.

```bash
# Run the Release Consumer Contract Gate and Isolated Wheel Smoke Gate
python3 scripts/release/check_r3_consumer.py --release-dir /tmp/mindie-release-v0.2.0
python3 scripts/release/check_r7_wheel_smoke.py \
  --wheel /tmp/mindie-release-v0.2.0/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl

# Verify host-surface integration inside an isolated sandbox (0 writes to real host configs)
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel /tmp/mindie-release-v0.2.0/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl \
  --json
```

### 2. Static Architecture, Bilingual Docs & Open-Source Red-Team Gates

```bash
# Fast unified pre-gate runner (syntax, LF EOL, license headers, bilingual H2 parity, links, SHA-256, layering)
python3 scripts/ci/pre_gate_check.py

# Dedicated architecture, enterprise network, and open-source release red-team audits
python3 scripts/ci/check_docs_and_agents.py && python3 scripts/ci/check_lf_eol.py
python3 scripts/ci/check_monorepo_isolation.py && python3 scripts/ci/check_enterprise_net_invariants.py
python3 scripts/ci/check_oss_release_redteam.py
python3 scripts/ci/sim/check_arch_governance.py

# Linter, zero-dependency JS host library tests, and offline pytest suites
ruff check mindie_agent tests scripts
node --test packages/mindie-host-js/test.mjs
pytest -q -m "not live_npu and not live_host"
```

> **Four-Tier Pytest Markers (`pyproject.toml`)**: `tier0` (`< 5 s` pure in-memory unit tests & golden fixtures), `tier1` (`< 15 s` isolated local process/SQLite/filesystem integration), `live_npu` (`< 25 s` live Ascend A2/A3/A5 hardware tests), and `live_host` (`< 90 s` live 9-host CLI smoke tests).

---

## Open-Source Licensing, CLA & Contribution Workflow

- **License & Third-Party Notices**: Distributed under [MulanPSL-2.0](../LICENSE) with third-party attributions tracked in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Standard license headers are enforced across source and script files by `check_license_headers.py`.
- **Signed CLA & Clean Commits**: Every commit requires a signed Ascend CLA author email, Unix LF line endings, and explicit file staging (`git add <paths>`) with zero `uv.lock` or untracked scratch files.
- **Personal-Fork Pull Request Workflow**: Direct pushes to the upstream organization repository (`https://gitcode.com/Ascend/MindIE-Agent`) are disabled (`DISABLED_NO_PUSH_TO_ASCEND_ORG`). Develop on isolated feature branches (`feat/*`, `fix/*`, `docs/*`) in a personal fork and open a Pull Request — see [CONTRIBUTING.en.md](../CONTRIBUTING.en.md) for full details.
