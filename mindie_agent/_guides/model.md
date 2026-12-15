# Modeling, Ceiling Reconciliation & Ascend Knowledge Guide

Use analytical silicon bounds, three-layer ceiling reconciliation, and the Ascend KB alongside code inspection to quantify headroom and decide which stack layer owns the real bottleneck.

## 1. Three-Layer Ceiling Reconciliation (Pure CPU, Zero NPU)
Never optimize blindly — decompose the gap from Stock measured performance to the hardware ceiling into three explicit layers:
1. **Layer 1 — Ideal Silicon Roofline**:
   - Compute per-step active weight bytes + KV-cache bytes read/written vs real SKU HBM bandwidth, active Cube FLOPs vs real SKU BF16/FP8/INT8 TFLOPS, and collective payload bytes vs real interconnect (UB / HCCS / RoCE) bandwidth under the user's SLOs (`TPOT`, `TTFT`, batch/concurrency).
   - Use `mindie-agent sim` when the model/SKU is supported (e.g., `mindie-agent sim report --model "$MODEL" --hardware "$SKU" --prompt-tokens "$IN_TOK" --output-tokens "$OUT_TOK"`), or compute operator-level floors directly:
     ```python
     # Check theoretical compute vs HBM bandwidth floor on Ascend SKU:
     from mindie_agent.sim import evaluate_formula_kernel
     # Specify exact FLOPs, bytes read/written to HBM (note which intermediates stay on-chip/UB vs spill to HBM), and SKU.
     ```
2. **Layer 2 — Measured Operator & Stack Ceiling**:
   - Compare Layer 1 against the Stock profiler breakdown (`work/BOTTLENECKS.md`): separate **prefill/sparse-attention/indexer**, **MoE/GEMM**, **linear/recurrent layers**, **collectives**, and **host/CPU/graph launch gaps**.
   - Note what dominates the current regime:
     - Low-batch decode is typically **HBM-bandwidth-bound** or **kernel-launch / CPU-dispatch-bound**.
     - Long-context workloads (even at 90–95%+ prefix hit) are often **uncached-prefill-chunk / sparse-attention / indexer-latency-bound** because prefill chunks stall decode `TPOT` tail percentiles!
     - Multi-die TP/EP/PD deployments can be **collective / KV-transfer-bound** (`HCCL`, `HIXL`, `SHMEM`, `Mooncake`).
3. **Layer 3 — Gap Attribution to Open-Source Stack Layers**:
   - Map every major gap (`>3%` of step time) to the exact layer that can actually close it:
     - **Topology & Serving Config**: DP/TP/EP/PD disaggregation, MTP draft depth vs acceptance rate, chunked prefill sizing, batching, prefix cache, overlap streams.
     - **Host / Graph / Framework**: CPU-NPU syncs (`.item()`, `.cpu()`, `.tolist()`, `nonzero()`), Python metadata rebuilds, dynamic allocations, ACLGraph capture breaks.
     - **Custom DSL / C++ Kernels**: Triton-Ascend, TileLang, PTO-ISA, `vllm-ascend/csrc`, `fla-npu` fusions eliminating HBM round-trips or tiny-kernel chains.
     - **Open-Source CANN Ops / Collectives / Compiler IR**: when a CANN op (`ops-transformer`, `ops-nn`, `ops-math`, `catlass`), collective (`hccl`, `hixl`, `shmem`), or compiler/IR (`AscendNPU-IR`, `triton-ascend`, `ge`, `torchair`) dominates or rejects a fast dtype/block shape, **escalate directly to open-source source inspection & custom overlay** via `mindie-agent guide show stack`!

## 2. Ascend Engineering Knowledge Base (MCP `kb_query` / `kb_explain`)
- Before writing custom Triton/AscendC kernels or touching vLLM-Ascend graph/MTP/quant/HCCL internals, query `kb_query(query="<api or symptom>", navigation_only=true, token_budget=2000)` and inspect relevant entries via `kb_explain(refs=["id@REV"])`.
- Never trust a KB note blindly — verify against the exact installed `vllm` / `vllm-ascend` / CANN version on the task host.
