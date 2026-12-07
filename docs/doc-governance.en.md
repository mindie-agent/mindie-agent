# Documentation Anti-Drift Governance

[简体中文](./doc-governance.md) · **English** · [Back to Home](../README.en.md) · [Docs Portal](./README.en.md) · [Glossary](./glossary.en.md) · [Contributing Guide](../CONTRIBUTING.en.md)

In fast-moving systems engineering and multi-agent development, the biggest documentation failure mode is not missing prose—it is **silent documentation drift**: stale CLI flags, outdated plugin compatibility tables, and leftover internal shorthand that mislead developers and cause AI coding agents to hallucinate non-existent interfaces.

This specification defines **MindIE-Agent's Anti-Drift Documentation Architecture**: combining a **Single-Source-of-Truth (SSOT) taxonomy**, **mandatory code-to-doc PR triggers**, **deterministic stdlib CI gates**, and an **AI-Agent maintenance playbook** so public documentation never diverges from repository truth.

```mermaid
flowchart LR
    subgraph CodeSSOT["1. Code & Manifest Truth (SSOT)"]
        PY["mindie_agent/ Contracts & Code<br/>(contracts/, cli/, mcp/, sim/)"]
        YAML["plugins/ssot.yaml<br/>(8-Host Specs & SemVer Ranges)"]
        CORP["corpora/ Manifests<br/>(corpus-manifest.json)"]
    end

    subgraph DocTiers["2. Layered Documentation"]
        AG["AGENTS.md (Root<=40L / Scoped<=60L)<br/>Hierarchical Charters & Contracts"]
        SK["Resident SKILL.md (<=20L)<br/>Silent Routing Cues"]
        DOCS["Bilingual Living Docs (.md + .en.md)<br/>README / Architecture / Guides / Glossary"]
    end

    subgraph Gates["3. Automated Anti-Drift CI Gates"]
        G1["check_docs_and_agents.py<br/>Budgets · Relative Links · Zero Local Paths"]
        G2["pre_gate_check.py<br/>Bilingual H2 Parity · LF EOL · Isolation"]
        G3["check_enterprise_net_invariants.py<br/>ENT004 Skill Budget · ENT005 Anchor Sync"]
        G4["check_arch_governance.py (AG015)<br/>Sim Source <-> Bilingual Manifest Bijection"]
        G5["check_oss_release_redteam.py<br/>Zero Private IPs · Zero Internal Hosts/Secrets"]
    end

    PY & YAML & CORP --> AG & SK & DOCS
    AG & SK & DOCS --> G1 & G2 & G3 & G4 & G5
```

---

## 1. Why Documentation Drifts: Single-Source-of-Truth (SSOT) Taxonomy

Documentation drifts whenever mutable facts are hand-copied across multiple files without clear ownership. MindIE-Agent partitions repository artifacts into four strict layers, assigning **one authoritative owner** to every class of truth:

| Artifact Tier | Repository Paths | Authoritative Scope (SSOT) | Strictly Prohibited |
| --- | --- | --- | --- |
| **Code Contracts & Declarative Manifests** | `mindie_agent/**/api.py`, `contracts/`, `cli/main.py`, `mcp/schemas.py`, `plugins/ssot.yaml`, `pyproject.toml` | CLI subcommands, flags, exit codes, MCP tool JSON schemas, 8-host SemVer compatibility ranges, passthrough environment variables, and runtime dependency bounds. | Never invent undocumented flags, phantom MCP tools, or stale consent tiers in Markdown prose. |
| **Hierarchical AI Charters** | `AGENTS.md`, `**/AGENTS.md` | Package-layering boundaries, subtree domain contracts, and fast diff-scoped verification commands. Budgets: **root `<= 40` lines / `<= 800` tokens; scoped `<= 60` lines / `<= 900` tokens**. | State engineering contracts positively (reserving hard prohibitions strictly for copyright/licensing); omit tutorials or sprint scratchpads. |
| **Resident & On-Demand Skills** | `plugins/templates/SKILL.md.tmpl`, `skills/*/SKILL.md` | Compact in-session routing cues for host coding agents. Resident `SKILL.md` hard budget: **`<= 20` lines and `<= 600` tokens**. | Never place installation guides, proxy setup, `--ca-bundle`, `--airgap`, or `SHA256SUMS` prose inside skills (enforced by `ENT004`). |
| **Public Bilingual Living Docs** | `README.{md,en.md}`, `CONTRIBUTING.{md,en.md}`, `corpora/README.{md,en.md}`, `docs/**/*.{md,en.md}` | Product vision, system architecture, end-to-end user workflows, enterprise network setup, security/privacy posture, verification runbooks, and the project glossary. | Never leave broken relative links, workstation paths, private IPs, internal hostnames, or unexplained internal jargon. |

---

## 2. Code-to-Documentation Change Trigger Matrix

Any Pull Request that changes runtime behavior, public surfaces, or host integration contracts **must update the corresponding bilingual living docs (both `.md` and `.en.md`) in the exact same PR**:

| Touched Source / Manifest Path | Living Docs Required in the Same PR (`.md` + `.en.md`) | Verification Focus & Governing Gate |
| --- | --- | --- |
| `mindie_agent/cli/**` or package `cli.py` modules | `docs/cli-and-mcp.{md,en.md}`, `README.{md,en.md}` | Verify all 22 canonical subcommands, short aliases, key flags, and exit codes (`core/outcome.py`). |
| `mindie_agent/mcp/**`, `knowledge/api.py` | `docs/cli-and-mcp.{md,en.md}`, `docs/architecture/agent-integration.{md,en.md}` | Verify the 11 resident MCP tool names, 5 host-dialect adapter mappings, and `<= 6,500 B` `tools/list` ceiling. |
| `plugins/ssot.yaml`, `mindie_agent/install/**`, `packages/mindie-host-js/**` | `docs/install-and-update.{md,en.md}`, `docs/architecture/agent-integration.{md,en.md}`, `docs/verification.{md,en.md}` | Verify `mindie-plugins-ssot/2` 8-host transport modes, SemVer ranges, passthrough env counts, and dual-slot update layout. |
| `mindie_agent/core/net.py`, `scripts/install.py`, `install.sh`, `install.ps1` | `docs/install/enterprise-network.{md,en.md}`, `docs/install-and-update.{md,en.md}` | Ensure every `doc_ref` `#anchor` referenced in Python code has an explicit `<a id="..."></a>` anchor in `docs/install/enterprise-network.md` (`ENT005`). |
| `mindie_agent/core/{consent,redact,sqlite}.py`, `remote/command_policy.py`, `diagnostics/**`, `debugger/capsule.py` | `docs/privacy-and-security.{md,en.md}`, `docs/glossary.{md,en.md}` | Verify the 5 `ConsentTier` values, dual-layer redaction rules, pre-SSH command guard rules, and WSL2 DrvFS SQLite protection. |
| `mindie_agent/contracts/**`, `core/**`, `coord/**`, `offload/**`, `integrations/**`, `exp/**`, `workflows/**`, `profiler/**` | `docs/architecture.{md,en.md}`, `docs/cli-and-mcp.{md,en.md}`, `docs/glossary.{md,en.md}` | Verify acyclic package dependencies (`check_monorepo_isolation.py`), `AbiInvocationSpec` counts, and `T0–T3` offloading contracts. |
| `mindie_agent/sim/**` | `docs/architecture/mindie-sim.md`, `docs/architecture/mindie-sim.en.md` | Keep the `ag015:architecture-manifest` JSON block and the first Mermaid flowchart after it 100% identical in structure across `.md` and `.en.md` (`AG015`). |
| `corpora/**` | `corpora/README.{md,en.md}`, `docs/cli-and-mcp.{md,en.md}` | Verify active graded unit totals, tier distribution, and evidence file counts. |
| `pyproject.toml`, `scripts/release/**`, `scripts/ci/**` | `docs/release-process.{md,en.md}`, `CONTRIBUTING.{md,en.md}`, `docs/doc-governance.{md,en.md}` | Verify runtime dependency bounds, wheel size ceilings, and CI gate inventories. |
| `scripts/verify_host_surface.py`, `scripts/patrol/**`, `tests/live_patrol/**` | `docs/verification.{md,en.md}` | Verify the 4 platform verification profiles, host coverage, and safety isolation rules. |

---

## 3. Automated CI Anti-Drift Gates

MindIE-Agent enforces documentation integrity mechanically through fast, pure-stdlib CI scripts under `scripts/ci/`:

### Active Mandatory Gates (Enforced on Every Commit & PR)

| Gate Script | Typical Runtime | Enforced Invariants |
| --- | :---: | --- |
| `scripts/ci/check_docs_and_agents.py` | `< 0.2 s` | 1. Enforces root `AGENTS.md <= 40` lines / `<= 800` tokens and scoped `**/AGENTS.md <= 60` lines / `<= 900` tokens;<br>2. Verifies 100% of relative Markdown links (outside code spans/fences) across root `*.md`, `**/AGENTS.md`, and `docs/**/*.md` resolve to existing files;<br>3. Rejects leaked workstation user-home absolute paths across macOS, Linux, and Windows;<br>4. Verifies `docs/archive/` (when present) contains no empty files. |
| `scripts/ci/pre_gate_check.py` (`bilingual_h2_parity`) | `< 2.0 s` | Pairs every active `<name>.md` and `<name>.en.md` and verifies exact `## ` H2 section count parity (outside fenced code blocks), alongside syntax compilation, LF line endings, license headers, and monorepo isolation. |
| `scripts/ci/check_lf_eol.py` | `< 0.3 s` | Enforces Unix `LF` line endings across all Markdown, Python, Shell, and YAML files (exempting only Windows `.cmd`/`.bat` wrappers and binary files). |
| `scripts/ci/check_enterprise_net_invariants.py` | `< 0.3 s` | • **`ENT003`**: Rejects hardcoded legacy multi-repo GitHub URLs in source literals, locking canonical authority to `https://gitcode.com/Ascend/MindIE-Agent`;<br>• **`ENT004`**: Enforces resident `SKILL.md` `<= 20` lines / `<= 600` tokens with zero install/proxy prose;<br>• **`ENT005`**: AST-scans `core/net.py` and `scripts/install.py` to verify 100% of referenced `#anchors` exist in `docs/install/enterprise-network.md`. |
| `scripts/ci/sim/check_arch_governance.py` (`AG015`) | `< 3.0 s` | Enforces zero-allowlist bijection between every governed file under `mindie_agent/sim/` and the `ag015:architecture-manifest` JSON block + canonical Mermaid flowchart in both `docs/architecture/mindie-sim.md` and `docs/architecture/mindie-sim.en.md`. |
| `scripts/ci/check_oss_release_redteam.py` | `< 5.0 s` | Audits tracked files, Git history objects, and built release wheels/tarballs against RFC 1918 / CGNAT private IPs, internal domains/emails, employee IDs, fleet aliases, and credentials. |

### Recommended Next-Stage Drift Checks

When extending CI documentation governance, prioritize mechanical contract comparison over prose heuristics:
1. **CLI, MCP & `ssot.yaml` Surface Snapshot Checks**: Cross-check `mindie --schema`, `mindie_agent.mcp.schemas.build_tool_schemas()`, and `plugins/ssot.yaml` (`mindie-plugins-ssot/2`) against Markdown reference tables so subcommand, byte-budget, or SemVer range updates never lag behind code.
2. **Retired Jargon Scanner (Terminology Lint)**: Scan active user-facing docs (exempting the [retired shorthand mapping table in the Glossary](./glossary.en.md#retired-shorthand)) to prevent internal sprint tags or postmortem codes from re-entering prose.

---

## 4. Bilingual Parity Rules & Open-Source Style Standards

1. **Default Chinese (`.md`) + Idiomatic English Mirror (`.en.md`)**:
   - Every public document defaults to Simplified Chinese (`.md`) and ships a paired idiomatic English counterpart (`.en.md`) in the same directory.
   - Place a bidirectional language and navigation bar directly beneath the H1 title (`**简体中文** · [English](./<name>.en.md)` on `.md`; `[简体中文](./<name>.md) · **English**` on `.en.md`). Internal links inside `.md` point to `.md` targets; internal links inside `.en.md` point to `.en.md` targets.
   - **Natural Engineering Prose**: Write `.en.md` natively for global open-source systems engineers—never as a stiff, clause-by-clause literal translation.
2. **Strict 1:1 `##` H2 Section Parity**:
   - Paired `.md` and `.en.md` files must maintain identical `## ` H2 section counts and parallel section ordering (`pre_gate_check.py`).
3. **Vision-First Progressive Disclosure**:
   - Lead every front-door document with **why it matters, concrete user/agent scenarios, and copy-pasteable quickstarts**. Tuck low-level implementation guarantees (byte budgets, lockfiles, state-transition tables) into dedicated reference subsections.
4. **GitHub-Clean Mermaid Diagrams**:
   - Restrict diagrams to widely supported Mermaid types (`flowchart TD/LR`, `sequenceDiagram`, `stateDiagram-v2`).
   - Always wrap node labels containing parentheses `()`, brackets `[]`, slashes `/`, or colons `:` in double quotes (e.g., `CLI["cli (22 subcommands)"]`), use `<br/>` (never literal `\n`) for multi-line breaks inside node labels, and avoid complex HTML tags.
5. **Safe Placeholder & Address Hygiene**:
   - Use **only** RFC 5737 documentation IPv4 blocks (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) or loopback (`127.0.0.1`) in examples.
   - Use `.example` / `.example.com` domains (`proxy.corp.example`, `mirror.corp.example`), `<ascend-host>` target placeholders, and generic usernames (`dev`, `root`, `ubuntu`, `<ssh_user>`).

---

## 5. Document Lifecycle: Living Specs, Release Notes & Archival Policy

| Lifecycle Class | Path Scope | Maintenance Rule |
| --- | --- | --- |
| **Active Living Docs** | `README*`, `CONTRIBUTING*`, `AGENTS.md`, `**/AGENTS.md`, `corpora/README*`, `docs/**` (excluding release notes & archive) | **Always reflect current `HEAD` truth.** Apply subtraction-first hygiene: when commands, configs, or lab runbooks are superseded, update in place or `git rm` the obsolete doc rather than leaving `*_old.md` or conflicting parallel docs. |
| **Point-in-Time Release Notes** | `docs/releases/*.md`, `docs/zh/release_notes.md` | Preserve historical milestone scope, locked verification results, and upgrade instructions at release time; update relative links only when referenced living docs are consolidated so link checks stay 100% green. |
| **Historical Archive** | `docs/archive/**` | Reserved strictly for superseded architectural RFCs with lasting historical value. Move via `git mv` and prepend a 4-line provenance banner (`Status: Archived`, `Superseded-By`, `Archived-At`, `Context`). Pure internal sprint scratchpads or lab checklists should be deleted via `git rm` rather than archived. |

---

## 6. AI-Agent Documentation Maintenance Playbook

Whether running as a standalone coding assistant or as a scoped worker in a multi-agent workflow, follow this deterministic 5-step protocol whenever touching code or documentation:

1. **Read Code SSOT Before Writing Prose**:
   - Inspect the authoritative Python/YAML definitions (`mindie_agent/cli/`, `mindie_agent/mcp/`, `plugins/ssot.yaml`, `mindie_agent/core/consent.py`, `pyproject.toml`) before documenting any flag, tool name, consent tier, or version constraint.
2. **Align with the Official Glossary**:
   - Check [Glossary & Core Concepts Reference](./glossary.en.md) to ensure zero internal lab shorthand leaks into user-facing prose and all domain concepts use their canonical bilingual names.
3. **Update `.md` and `.en.md` Together & Preserve Anchors**:
   - Edit both language files in tandem, verify identical `## ` H2 counts, and preserve all explicit `<a id="..."></a>` anchors in `docs/install/enterprise-network.md`.
4. **Honor Scoped-Worker Handoff Boundaries**:
   - When running in a multi-agent session whose file ownership is restricted to `mindie_agent/` Python code, never silently drop documentation impacts—report exact out-of-scope doc deltas (`target doc + section`, `old claim -> new contract`, `source file:line & test`) in your handoff summary so the documentation pass closes them before merge.
5. **Run the Four Mechanical CI Gates Locally (`0` Violations Required)**:
   ```bash
   python3 scripts/ci/check_docs_and_agents.py
   python3 scripts/ci/check_lf_eol.py
   python3 scripts/ci/pre_gate_check.py
   python3 scripts/ci/sim/check_arch_governance.py
   ```
