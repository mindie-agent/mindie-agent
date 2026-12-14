# `mindie_agent/sim/export` — Pure Read-Only Multi-Format Projection

Inherits [`sim/AGENTS.md`](../AGENTS.md). Projects sealed simulation and reconciliation receipts into bilingual Excel workbooks, offline interactive HTML dashboards, 2-tier Perfetto/`msprof` traces, and compact agent briefs.

## Read-Only Projection Firewall (`AG018`)
- **Pure Projection Imports (`AG018`, `AG027`)**: Consume sealed single-SSA receipts (`EvaluatedOriginReceipt`) and typed view models without importing `prediction.spine`, `stacks`, `rewrite`, or `optimization`, and keep all physics/Roofline values sourced directly from upstream receipts (zero legacy dual-track operator shells or bare dtype `Slot.of(...)`).
- **Deliverable Contracts**:
  - **Bilingual Workbooks ([`xlsx_exporter.py`](xlsx_exporter.py))**: Zero-dependency ECMA-376 `*_en.xlsx` & `*_zh.xlsx` across 7 standard sheets with pre-populated cached formula values.
  - **Offline HTML Dashboard ([`html_report.py`](html_report.py))**: Single-file, zero-CDN interactive report covering all 7 analytical views for air-gapped environments.
  - **2-Tier Timeline ([`trace_exporter.py`](trace_exporter.py)) & Agent Brief ([`agent_brief.py`](agent_brief.py))**: Keep `trace_view.json` `< 25 MB` (Tier-A host/stream/MSTX + Tier-B intra-core `AICube`/`AIVec`/`MTE1..3`/`Fixpipe`/`Scalar`) and `agent_brief.json` `< 8 KB`.
- **Atomic Bundle vs `--stdout-only`**: Render and `fsync` into temporary staging before atomically advancing `.runs/<run_id>/` and `artifact_manifest.json` (`mindie-sim.artifact-set/1`), while keeping `--stdout-only` 100% disk-write-free (`<= 16,384 B` `mindie.result/1` envelope).

## Verification
```bash
python3 scripts/ci/sim/check_arch_governance.py --strict
python3 scripts/ci/verify_sim_export_visuals.py --docs-only
python3 -m pytest -q tests/sim/export/test_export_visual_and_parity_gate.py
```
