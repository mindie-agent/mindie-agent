# `corpora` — Graded Ascend Engineering Knowledge Units (`mindie-corpus/3`)

Inherits [root `AGENTS.md`](../AGENTS.md). Owns curated Ascend NPU engineering knowledge units (`nodes/`), reproducible empirical evidence (`evidence/`), bilingual search vocabulary (`vocab/`), and [`corpus-manifest.json`](corpus-manifest.json).

## Knowledge Unit Taxonomy & Schema
- **Four Graded Tiers (`mindie-graded-unit/1`)**:
  - **`L1` (`axiom` / `measurement`)**: Hardware specifications, CANN/framework contracts, and reproducible microbenchmark measurements (`hardware_spec`, `software_contract`, `reproduced_empirical`).
  - **`L2` (`sop`)**: Symptom- and error-code-driven diagnostic standard operating procedures.
  - **`L3` (`workflow`)**: End-to-end 0-day model bring-up, precision alignment, and deployment playbooks.
  - **`L4` (`mutator`)**: Hardware-validated code/configuration optimizations, recording `rejected_history` and pairing empirical claims with `evidence/`.
- **Explicit Applicability & Path Hygiene**: Declare exact chip generations (`A2` / `A3` / `A5`) and CANN/framework version bounds in unique-key YAML frontmatter; keep POSIX-normalized relative paths `<= 180 B` using lowercase `[a-z0-9-]` segments safe on Windows and Linux.
- **Sanitization & Bilingual Docs**: Use RFC 5737 documentation IPs (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) and `.example` domains; synchronize unit/tier counts in [`README.md`](README.md), [`README.en.md`](README.en.md), and [cli-and-mcp.md](../docs/cli-and-mcp.md).
- **Copyright & License (Hard)**: Keep all units original or compatibly licensed under `MulanPSL-2.0` ([`LICENSE`](LICENSE)), and MUST NEVER copy restricted proprietary CANN SDK source, closed-source headers, or confidential vendor material.

## Verification
```bash
python3 corpora/scripts/publication_check.py --root corpora
python3 scripts/ci/check_l4_ownership.py && python3 scripts/ci/check_l4_accuracy.py
mindie kb lint --json && mindie kb redact --check --repo-root . --json
```
