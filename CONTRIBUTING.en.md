# Contributing to MindIE-Agent

[简体中文](./CONTRIBUTING.md) · **English** · [Back to Home](./README.en.md) · [Docs Portal](./docs/README.en.md) · [System Architecture](./docs/architecture.en.md) · [Glossary](./docs/glossary.en.md) · [Documentation Governance](./docs/doc-governance.en.md)

Welcome to the **MindIE-Agent** open-source community!

MindIE-Agent builds **the Agent-Native AI Infrastructure Platform for Huawei Ascend**—turning hard-won NPU troubleshooting pitfalls, operator ABI contracts, and first-principles performance models into reusable intelligence for every engineer and AI coding assistant. Whether you build Ascend kernels and serving engines, research performance modeling, or ship systems software with AI agents, your contributions are welcome.

---

## 1. Ways to Contribute & One-Sentence AI Agent Workflow

You can contribute across four main areas:

| Area | Target Paths | Typical Contributions |
| --- | --- | --- |
| **Ascend Engineering Knowledge** | `corpora/` | Author or refine Four-Tier Graded Knowledge Units (hardware/software axioms, troubleshooting SOPs, end-to-end workflows, verified optimization patterns) and empirical evidence records. |
| **Core Platform & 9-Host Integrations** | `mindie_agent/` (`remote`, `coord`, `mcp`, `install`, `debugger`, `diagnostics`) | Improve remote NPU operations, daemonless device leases (`HostQueue`), 9-host coding agent integrations, or cross-platform installer reliability. |
| **Profiler & Causal Performance Simulator** | `mindie_agent/{contracts,profiler,sim}/` | Add versioned operator ABI signature templates, in-place `msprof` analysis capabilities, model catalog architectures, or hardware primitive models. |
| **Bilingual Docs & Verification Suites** | `docs/`, `tests/`, `scripts/` | Expand scenario guides, isolated multi-platform tests, and mechanical anti-drift CI checks. |

### Contribute in One Sentence with Your AI Coding Agent

MindIE-Agent is designed from the ground up as an **Agent-Native codebase**. Open **Claude Code**, **OpenAI Codex CLI**, **Google Antigravity**, **Kimi CLI**, **OpenCode**, **DSH**, **WorkBuddy**, **OMP**, or **ZCode**, and paste:

```text
I want to contribute an improvement to MindIE-Agent: <describe your feature, bug fix, or Ascend knowledge unit in one sentence>.
Please follow AGENTS.md and CONTRIBUTING.en.md in the repository root:
1. Inspect the relevant <pkg>/api.py, contracts/, and tests read-only first to honor single-package acyclic layering;
2. Implement the change cleanly, delete superseded code directly (subtraction-first), and update paired bilingual living docs (.md and .en.md with exact 1:1 H2 parity and canonical terms from docs/glossary.en.md);
3. Run the affected isolated pytest tiers and scripts/ci/pre_gate_check.py until every gate passes with 0 violations.
```

---

## 2. Local Setup & Personal Fork Workflow

### Editable Development Environment

MindIE-Agent ships as a single pure-Python package (`Python >= 3.11`) with strictly two runtime dependencies (`PyYAML>=6.0,<7` and `packaging>=24.0`), zero local daemons, and zero `torch`/`torch_npu` imports in the control plane:

```bash
# 1. Clone your personal fork and lock upstream push protection
git clone https://gitcode.com/<your_account>/MindIE-Agent.git
cd MindIE-Agent
git remote add upstream https://gitcode.com/Ascend/MindIE-Agent.git
git remote set-url --push upstream DISABLED_NO_PUSH_TO_ASCEND_ORG

# 2. Create an isolated virtual environment and install dev dependencies
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

# 3. Create a focused feature or bugfix branch
git checkout -b feat/<short-topic>
```

> [!IMPORTANT]
> **Workspace Hygiene**: Always stage explicit file paths (`git add <paths>`). Never commit `uv.lock`, build artifacts, untracked scratch files, or local machine caches, and keep all text files formatted with Unix `LF` line endings.

---

## 3. Single-Package Layering & Coding Guardrails

Every change to `mindie_agent/` is checked statically against the architectural invariants documented in [System Architecture](./docs/architecture.en.md) and [`AGENTS.md`](./AGENTS.md):

1. **Strict Acyclic Package Layering (`scripts/ci/check_monorepo_isolation.py`)**:
   - **Shared Foundation**: `contracts/` imports Python stdlib only; `core/` imports only `contracts/` and `core/`.
   - **Domain Services**: `remote`, `knowledge`, `coord` (`-> remote`), `diagnostics` (`-> remote`), `check` (`-> remote`), `debugger` (`-> remote`), and `offload` (`-> remote, coord`) follow declared one-way edges.
   - **Isolated Engines & Orchestration**: `profiler/` and `sim/` import only `contracts/`, `core/`, and themselves (zero cross-imports); `integrations/` is the sole cross-engine layer and must import `sim`/`profiler` lazily inside call sites; `exp/` and `workflows/` sit above services and `integrations/`.
   - **Client & Protocol Surfaces**: `cli/` (`< 25 ms` lazy router), `mcp/` (11 resident zero-binding tools), and `install/`. Control-plane modules never import `torch` or `torch_npu`.
2. **Frozen Typed Contracts & Subtraction-First Cleanup**:
   - Declare public module boundaries in `<pkg>/api.py` and `contracts/` using `@dataclass(frozen=True, slots=True)` and `Literal`/`Enum`—never pass untyped state via `dict[str, Any]`.
   - Delete obsolete code and orphan modules directly; every production module must remain reachable from declared entrypoints.
3. **Cross-Platform Safety & Single Infrastructure Gatekeepers**:
   - Route all subprocesses through `core.process` (windowless `CREATE_NO_WINDOW` on Windows; zero raw `os.kill(pid, 0)`; zero Windows `os.execv`/`os.execve`).
   - Open all SQLite databases through `core.sqlite.open_database` (WAL + `busy_timeout=5000`, upfront WSL2 DrvFS `/mnt/c` rejection, zero file creation on read-only checks when absent).
   - Route all HTTP/TLS traffic through `core.net` (zero `verify=False` or silent TLS bypasses).
   - Always place `except TimeoutError: raise` before `except OSError:` and never mask failures behind silent fallbacks.
4. **License Headers**:
   - Stamp new `.py`, `.sh`, `.ps1`, `.mjs`, and `.ts` source files with the standard Mulan PSL v2 header (`python3 scripts/ci/pre_gate_check.py --fix-headers`).

---

## 4. Contributing Ascend Engineering Knowledge (`corpora/`)

When you solve a non-trivial Ascend bring-up bug, collective hang, or operator bottleneck, distilling it into `corpora/` (`mindie-graded-unit/1`) helps every future developer and AI agent avoid rediscovering it from scratch:

1. **Choose the Appropriate Evidence Tier**:
   - **Hardware & Software Axioms (`L1`)**: Silicon specifications, CANN/framework invariants, or reproducible micro-measurements;
   - **Troubleshooting SOPs (`L2`)**: Condition-matched diagnostic checklists keyed by error codes, logs, and runtime symptoms;
   - **Engineering Workflows (`L3`)**: End-to-end playbooks for 0-day model adaptation, accuracy alignment, or deployment;
   - **Verified Optimization Patterns (`L4`)**: Hardware-verified kernel or serving optimizations, including `rejected_history` entries documenting suboptimal attempts that were ruled out.
2. **State Explicit Preconditions**: Bind each unit to concrete Ascend hardware generations (`A2`, `A3`, `A5`), CANN versions, and serving framework versions so matching remains precise.
3. **Validate & Redact Locally**:
   ```bash
   # Validate schema integrity, references, and publication readiness
   mindie kb lint --json
   mindie kb publication-check --json

   # Run fail-closed redaction verification across the repository
   mindie kb redact --check --repo-root . --json
   ```

---

## 5. Bilingual Living-Doc Sync & Terminology Checklist

Documentation in MindIE-Agent is governed by automated anti-drift gates (see [Documentation Anti-Drift Governance](./docs/doc-governance.en.md)). Before opening a Pull Request, verify:

- [ ] **Same-PR Code-to-Doc Sync**: Changes to CLI commands/flags, MCP tools, `plugins/ssot.yaml`, security/consent rules, installers, or architecture boundaries update both `.md` and `.en.md` docs in the same PR.
- [ ] **Exact 1:1 `##` H2 Parity**: Every touched `<name>.md` and `<name>.en.md` pair reads naturally in both languages and has identical `## ` H2 section counts.
- [ ] **Zero Internal Jargon**: Prose uses official terms from the [Glossary & Core Concepts Reference](./docs/glossary.en.md) with zero internal sprint labels, postmortem IDs, or unexplained bare tier codes.
- [ ] **Anchor & Manifest Integrity**:
  - `docs/install/enterprise-network.md` preserves all explicit `<a id="..."></a>` diagnostic anchors (`ENT005`);
  - `docs/architecture/mindie-sim.md` and `.en.md` keep the `ag015:architecture-manifest` JSON block and following canonical Mermaid flowchart identical (`AG015`).
- [ ] **Zero Private Infrastructure Leaks**: Examples use only RFC 5737 documentation IPs (`192.0.2.10`), `.example` domains, and generic usernames—never workstation user-home absolute paths.

---

## 6. Pre-PR Verification Suite & Licensing (CLA & MulanPSL-2.0)

### Pre-PR Local Gate Commands

Run the following verification suite from the repository root and confirm every command exits `0` (see [Multi-Platform & Live Cluster Verification](./docs/verification.en.md) for full four-tier and live cluster verification):

```bash
# 1. Fast unified pre-gate (syntax, headers, LF EOL, bilingual H2 parity, doc links, AST safety)
python3 scripts/ci/pre_gate_check.py --full

# 2. Simulator architecture bijection & open-source release red-team audit
python3 scripts/ci/sim/check_arch_governance.py
python3 scripts/ci/check_oss_release_redteam.py

# 3. Ruff lint, bundled JS host helper tests, and isolated offline Python test suite
ruff check mindie_agent scripts tests
node --test packages/mindie-host-js/test.mjs
pytest -q -m "not live_npu and not live_host"
```

### Open-Source License & Contributor License Agreement (CLA)

- **License**: MindIE-Agent is licensed under the [Mulan Permissive Software License, Version 2 (MulanPSL-2.0)](./LICENSE). Any change affecting third-party notices must keep [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) accurate and permissive-compliant.
- **Ascend CLA**: Every Git commit must be authored with an email address covered by a signed Ascend Contributor License Agreement (CLA). Automated CI gates verify CLA status alongside all static and unit checks on every Pull Request.
