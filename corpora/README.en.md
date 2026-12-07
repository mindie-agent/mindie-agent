# MindIE-Agent Ascend Graded Knowledge Corpus

[简体中文](./README.md) · **English** · [Documentation Portal](../docs/README.en.md) · [Back to Project Home](../README.en.md)

`corpora/` houses the unified Ascend AI infrastructure engineering corpus bundled with **MindIE-Agent** (schema `mindie-corpus/3`, version `0.2.0`, licensed under `MulanPSL-2.0`). It distills hard-won Ascend production lessons, commit-pinned source insights, and benchmarked optimizations into **535 Four-Tier Graded Knowledge Units** backed by **117 structured empirical evidence records**—giving AI coding agents verifiable Ascend intuition instead of CUDA guesswork.

---

## 🎓 Four-Tier Graded Knowledge Architecture

Rather than mixing immutable silicon constraints with workload-specific tuning tricks, every unit (`mindie-graded-unit/1`) is organized into four explicit tiers by **stability, prerequisite inheritance, and applicability scope**:

| Knowledge Tier | Unit Category (`category`) | Count | Role & AI-Agent Consumption Rule |
| --- | :---: | :---: | --- |
| **1. Hardware & Software Axioms (`L1`)** | `axiom` / `measurement` | **66** | Silicon architecture specs (`Ascend 910B (A2)` / `910C (A3)` / `950DT (A5)`), Unified Buffer alignment invariants, CANN operator ABI contracts, and reproduced baseline measurements—inherited automatically by higher-tier units |
| **2. Troubleshooting SOPs (`L2`)** | `sop` | **322** | Condition-gated diagnostic checklists, build/deployment runbooks, and step-by-step error/accuracy fixes matched against specific CANN and framework versions |
| **3. Engineering Workflows (`L3`)** | `workflow` | **115** | End-to-end multi-stage playbooks covering 0-day model bring-up, multi-node collective validation, profiling campaigns, and stack calibration |
| **4. Verified Optimization Patterns (`L4`)** | `mutator` | **32** | Empirically benchmarked kernel fusions, graph rewrites, speculative decoding setups, and parallelism recipes—including `rejected_history` records so agents avoid repeating dead-end experiments |

Each unit declares machine-checked `conditions` (hardware SKUs, CANN version ranges, workloads), `inherits_from` prerequisite links, and `provenance` source digests in YAML frontmatter. See the **[Official Glossary & Concepts](../docs/glossary.en.md)** for full terminology definitions.

---

## 🗺️ Nine Ascend Engineering Domains (535 Units)

The corpus spans the full Huawei Ascend AI infrastructure stack across nine domain subtrees:

| Domain Subtree (`nodes/<domain>/`) | Units | Coverage & Representative Topics |
| --- | :---: | --- |
| **`operators/`** | **134** | **Ascend Kernel Engineering**: `AscendC`, `Triton-Ascend`, `TileLang`, `PyPTO`, `Catlass`, FlashAttention/MLA, Matmul/MoE fusion, and cross-generation memory alignment constraints |
| **`infer-core/`** | **105** | **Serving Engines & Model Acceleration**: Optimization recipes across 26 model families, multimodal DiT sparse attention & caching modules, quantization strategies, and accuracy diagnostics |
| **`vllm-ascend/`** | **101** | **`vLLM-Ascend` & Omni-Modality Serving**: 0-day model bring-up, Prefill-Decode (`PD`) disaggregation, MoE expert parallelism (`EP`/`MC2`), speculative decoding, and `ACLGraph` capture tuning |
| **`infer-observability/`** | **41** | **Profiling, Diagnostics & Quality Gates**: In-place `msprof` bottleneck attribution, CANN/`plog` fault triage, HBM accounting, Roofline validation, and paired A/B performance & accuracy gates |
| **`infer-distributed/`** | **40** | **Distributed Serving & Collectives**: `HCCL` timeout/deadlock triage, `HCCS`/`RoCE` fabric topology, `SHMEM`, Mooncake/Yuanrong KV transport, hybrid parallelism, and power-cap mitigation |
| **`infer-ops-compat/`** | **34** | **Graph Compilation & Ecosystem Migration**: `TorchAir`/`ACLGraph` capture, `torch_npu` custom op registration, Inductor fusion passes, and CUDA-to-Ascend migration playbooks |
| **`agent-engineering/`** | **32** | **Agentic Engineering & Corpus Governance**: Multi-agent NPU lease coordination, scientific optimization loops, automated Git bisect, corpus linting, and dual-layer privacy redaction |
| **`mindie-sd/`** | **24** | **`MindIE-SD` Diffusion Acceleration**: Block-sparse attention, cross-step feature caching, timestep-aware dynamic quantization, and Ulysses/Ring/CFG hybrid parallelism |
| **`xllm/`** | **24** | **`xLLM` Native Serving Stack**: Native C++ model registry, `xTensor` 2 MB virtual-memory page pools, piecewise `ACLGraph`, custom AscendC/TileLang ops, and disaggregated routing |

---

## 📂 Directory Layout & Schema

```text
corpora/
├── corpus-manifest.json                  # Top-level corpus manifest (schema: mindie-corpus/3)
├── LICENSE                               # Mulan Permissive Software License, Version 2 (MulanPSL-2.0)
├── nodes/<domain>/<topic>/unit-*.md      # 535 structured Four-Tier Graded Knowledge Units
├── evidence/<domain>/*.json              # 117 source-pinned and empirical verification records
├── vocab/                                # Bilingual CJK-English aliases & Ascend compound vocabulary
├── docs/migration-disambiguation-map.json # Cross-corpus unit ID disambiguation ledger
└── scripts/publication_check.py          # Streaming zero-trust schema, provenance & redaction gate
```

---

## 🔍 Querying & Using Knowledge (MCP & CLI)

### 1. Automatic On-Demand Retrieval in AI Coding Hosts (MCP)

All 8 integrated AI coding hosts expose two Zero-Binding MCP tools (`kb_query` and `kb_explain`):
- **Lightweight Navigation First (`kb_query`)**: Defaults to `navigation_only=true`, returning sub-millisecond candidate cards and prerequisite IDs while honoring session `known_refs` deduplication and `token_budget` caps.
- **Targeted Explanation (`kb_explain`)**: Loads full bodies and inherited Hardware & Software Axioms only for the selected `refs`, keeping unrelated domain prose out of your context window.

### 2. Direct Developer CLI Lookup

```bash
# Search candidate cards by technical query and domain subtree
mindie kb query "ACLGraph capture dynamic shape" --node-prefix vllm-ascend --json

# Read full unit content together with its inherited prerequisite closure
mindie kb explain unit-cann-recipes-module-blockwise-sparse-cache-and-ulysses-sp --json

# Run a zero-disk-write health check on the local knowledge index
mindie kb doctor --json
```

> For offline checkouts or unpacked release bundles, point `MINDIE_KB_FEEDS_ROOT=/path/to/corpora` for instant read-only lookup without running `kb sync`. See the **[CLI & MCP Reference](../docs/cli-and-mcp.en.md)** for full flag details.

---

## 🌱 Distilling & Contributing New Knowledge

MindIE-Agent isolates public corpus feeds (`feeds/`) from private user/team knowledge (`local/`)—running `mindie kb sync` never overwrites your locally distilled units:

1. **Distill Verified Fixes Locally (`local-only` by default, zero network upload)**:
   ```bash
   mindie kb distill \
     --title "vLLM-Ascend A3 dual-Die EP collective timeout fix" \
     --observation "Intermittent EI0006 collective wait timeout on 16-card serving" \
     --root-cause "Mismatched RoCE NIC interface binding across containers stalled HCCL rings" \
     --fix "Align HCCL_SOCKET_IFNAME and timeout thresholds across ranks and verify under load" \
     --domain infer-distributed/hccl \
     --error-code EI0006 \
     --json
   ```
2. **Run Schema, Graph & Redaction Gates Before Opening a PR**:
   ```bash
   # Validate frontmatter schema, acyclic inheritance graph, duplicates, and revision bumps
   mindie kb lint --json

   # Scan for secrets, private IPs, or workstation paths and run publication checks
   mindie kb redact --json
   mindie kb publication-check --json
   ```

To contribute verified Ascend engineering units back to the open-source corpus, see the **[Contributing Guide](../CONTRIBUTING.en.md)** and **[Privacy & Security Architecture](../docs/privacy-and-security.en.md)**.
