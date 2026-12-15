# Full-Stack Open-Source Ascend & CANN Discovery Guide

Almost the entire Ascend inference stack — from `vllm` / `vllm-ascend` and DeepSeek's open-source Ascend NPU kernel libraries (`DeepGEMM-Ascend`, `DeepEP-Ascend`, `TileKernels`, `DeepSelect`, `FlashMLA`) down through `torch_npu` / `torchair` / `triton-ascend` / `AscendNPU-IR` into CANN operator libraries (`ops-transformer`, `ops-nn`, `ops-math`, `catlass`), collectives (`hccl`, `hixl`, `shmem`), and graph/runtime (`ge`, `runtime`, `metadef`) — is **open-source**.

**No-Black-Box-Surrender Rule**: Never stop at "CANN operator / HCCL / IR / framework rejected or too slow" without locating its open-source repo, reading the exact C++/AscendC/tiling/collective/IR implementation (`repo:file:line`), and either building an isolated overlay fix or producing an exact file:line root cause + minimal patchable spec when container ABI/toolchain blocks live rebuild.

## 1. Inspect What Is Installed Inside the Target Container First
Always verify exact versions, editable paths, installed packages, and local compilers before cloning anything:
```bash
# Installed Python packages, versions & upstream URLs:
pip list | grep -iE "vllm|torch|triton|fla|mooncake|ascend|tile|deep-|flash|hccl"
pip show <pkg_name>   # Check Home-page, Version (commit hash), and Location

# CANN toolkit version, custom OPP vendors, and native compilers:
cat /usr/local/Ascend/cann*/version.cfg 2>/dev/null || /usr/local/Ascend/cann/query_pkg_version.sh
ls -la /usr/local/Ascend/cann/opp/vendors/ /usr/local/Ascend/cann/opp/built-in/
which bisheng msopgen cmake ninja
```
- Prefer inspecting already-mounted editable trees first (e.g., `/vllm-workspace/vllm`, `/vllm-workspace/vllm-ascend`, site-packages `fla_npu`, `tile_kernels`, `deep_gemm`, `deep_ep`, `flash_mla`, `torch_npu`, `triton`).
- When cloning upstream repos, clone ONCE with `--depth 1` into a shared read-only cache (`work/repos/<name>`) owned by `env-stack`, matching the installed tag/commit; workers copy or `git worktree` into `work/<worker>/` so parallel workers never collide or duplicate downloads. If `github.com` is slow/unreachable directly from the NPU host, mirror/archive on the coordinator and copy into `work/repos/` (while `gitcode.com/cann/*` and `gitcode.com/Ascend/*` are directly fast on Ascend hosts).
- **Two levels of lower-layer intervention** — decide consciously based on source inspection:
  1. **Upstream backport / build**: the installed container binary predates an upstream fix/feature (e.g. a newer op mode already implemented in upstream `ops-transformer`) → build an isolated custom OPP/library overlay directly from upstream source.
  2. **Direct source optimization of existing operators**: the existing operator already runs, but its C++/AscendC/Triton/TileLang source has suboptimal tiling, hardcoded shape fast-paths that miss the target model's dimensions, redundant GM round-trips, or missing fusion → **patch the operator source itself** (or replace it with a fused Triton/TileLang/AscendC kernel) and verify numerically + end-to-end!

## 2. Official Open-Source Full-Stack Repository Map

| Stack Layer | Official Open-Source Repositories | What Lives Here |
| --- | --- | --- |
| **Serving & Engines** | `https://github.com/vllm-project/vllm.git`<br/>`https://github.com/vllm-project/vllm-ascend.git`<br/>`https://github.com/deepseek-ai/DeepInfer.git`<br/>`https://gitcode.com/Ascend/msmodelslim.git` | Core scheduler, KV cache manager, model runner, spec decode, Ascend model/attention backends, `vllm-ascend/csrc` custom C++/AscendC ops, large-scale inference reference, quantization |
| **DeepSeek NPU Kernels & MoE Infra** | `https://github.com/deepseek-ai/DeepGEMM-Ascend.git`<br/>`https://github.com/deepseek-ai/DeepEP-Ascend.git`<br/>`https://github.com/deepseek-ai/TileKernels.git`<br/>`https://github.com/deepseek-ai/DeepSelect.git`<br/>`https://github.com/deepseek-ai/FlashMLA.git`<br/>`https://github.com/deepseek-ai/DeepJIT.git`<br/>`https://github.com/deepseek-ai/EPLB.git`<br/>`https://github.com/deepseek-ai/LPLB.git` | Ascend NPU FP8/MXFP8/BF16 GEMM (`deep-gemm-ascend`), MoE EP dispatch/combine (`deep-ep-ascend`), TileLang NPU kernels (`tile_kernels`), sparse attention/sampler Top-K (`deep-select-ascend`), MLA kernels (`flash-mla-ascend`), xPU kernel JIT (`DeepJIT`), expert load balancing (`EPLB`/`LPLB`) |
| **PyTorch, Graph, IR & Kernel DSLs** | `https://gitcode.com/Ascend/pytorch.git`<br/>`https://gitcode.com/Ascend/torchair.git`<br/>`https://gitcode.com/Ascend/triton-ascend.git`<br/>`https://gitcode.com/Ascend/AscendNPU-IR.git`<br/>`https://github.com/tile-ai/tilelang-ascend.git`<br/>`https://gitcode.com/cann/pto-isa.git` | `torch_npu` ATen-to-`aclnn` bindings (`op_plugin`), ACLGraph capture, FX-to-GE graph fusions, Triton Ascend compiler, BiShengIR/AscendNPU-IR MLIR dialects & UB/tiling passes, TileLang & PTO-ISA tile programming |
| **Specialized Attention Kernels** | `https://github.com/flashserve/flash-linear-attention-npu.git`<br/>`https://github.com/MinghuasLab/flash-attention-npu.git`<br/>`https://github.com/fla-org/flash-linear-attention.git` | Linear attention (`GatedDeltaRule`, `CausalConv1d`), FlashAttention NPU kernels |
| **CANN Operator Libraries & GEMM Templates** | `https://gitcode.com/cann/ops-transformer.git`<br/>`https://gitcode.com/cann/ops-nn.git`<br/>`https://gitcode.com/cann/ops-math.git`<br/>`https://gitcode.com/cann/ops-cv.git`<br/>`https://gitcode.com/cann/catlass.git`<br/>`https://gitcode.com/cann/ascend-transformer-boost.git`<br/>`https://gitcode.com/cann/cann-recipes-infer.git`<br/>`https://gitcode.com/cann/amct.git` | AscendC source & tiling for Attention, Flash/Block-Sparse Attention, LightningIndexer, MLA, MoE, RoPE (`ops-transformer`), MatMul/GroupedMatmul/Quant/Norm/SwiGLU (`ops-nn`), elementwise/reduction (`ops-math`), Cube/Vector GEMM templates (`catlass`), ATB & official inference fused-op recipes |
| **Collectives, Interconnect & KV Transport** | `https://gitcode.com/cann/hccl.git`<br/>`https://gitcode.com/cann/hixl.git`<br/>`https://gitcode.com/cann/shmem.git`<br/>`https://github.com/kvcache-ai/Mooncake.git` | HCCL collectives (AllReduce/AllGather/ReduceScatter/AllToAll, UB/HCCS/RoCE rings & env knobs), HIXL high-speed KV transfer, Ascend SHMEM symmetric memory for MoE EP, Mooncake KV connector |
| **Graph Engine, Runtime & Driver** | `https://gitcode.com/cann/ge.git`<br/>`https://gitcode.com/cann/runtime.git`<br/>`https://gitcode.com/cann/metadef.git`<br/>`https://gitcode.com/cann/driver.git` | Graph compilation & memory planning (`ge`), RTS/ACL stream & task scheduling (`runtime`), IR op prototypes & tiling metadata (`metadef`), driver interfaces (`driver`) |

- If a kernel or package is not listed above, check `pip show <pkg>`, search `https://gitcode.com/cann`, `https://gitcode.com/Ascend`, and `https://github.com/deepseek-ai`, and check container-local `vllm-ascend/csrc` or `/usr/local/Ascend/cann/opp/vendors/`.

## 3. Fast Kernel / Symptom -> Source Repo Attribution
- **Attention / Sparse Attention / Indexer / Top-K / MLA / Linear Attention / RoPE** -> `cann/ops-transformer`, `deepseek-ai/FlashMLA`, `deepseek-ai/DeepSelect`, `deepseek-ai/TileKernels`, `vllm-ascend/csrc`, `flash-linear-attention-npu`, `flash-attention-npu`.
- **MatMul / GroupedMatmul / FP8-MXFP8 / Quant / RMSNorm / Activation** -> `cann/ops-nn`, `deepseek-ai/DeepGEMM-Ascend`, `deepseek-ai/TileKernels`, `cann/catlass`, `cann/cann-recipes-infer`, `vllm-ascend/csrc`.
- **MoE EP dispatch/combine & expert load balancing** -> `deepseek-ai/DeepEP-Ascend`, `deepseek-ai/EPLB`, `deepseek-ai/LPLB`, `cann/shmem`, `cann/hccl`, `cann/ops-transformer`.
- **Small elementwise / reduction / indexing chains** -> `cann/ops-math`, `Ascend/triton-ascend`, `tile-ai/tilelang-ascend`, `deepseek-ai/TileKernels`, `cann/pto-isa`.
- **Triton / TileLang / MLIR compile failures, UB spills, suboptimal block tiling** -> `Ascend/triton-ascend`, `Ascend/AscendNPU-IR`, `tile-ai/tilelang-ascend`, `deepseek-ai/DeepJIT`.
- **ACLGraph capture breaks, `torch_npu` op dispatch, allocator stalls** -> `Ascend/pytorch`, `Ascend/torchair`, `cann/ge`, `cann/runtime`.
- **TP/EP/DP collective hangs, UB/HCCS/RoCE slowdowns, PD KV transfer timeouts** -> `cann/hccl`, `cann/hixl`, `cann/shmem`, `deepseek-ai/DeepEP-Ascend`, `kvcache-ai/Mooncake`.
- **CANN / RTS error codes (`EZ9999`, `507015`, `aclnn*` parameter rejections)** -> run `mindie-agent dbg decode-code "$CODE"`, query `kb_query`, then grep the exact validation/tiling guard inside `cann/ops-transformer`, `cann/ops-nn`, `cann/hccl`, or `cann/runtime`!

## 4. Isolated Lower-Layer Patch, Build & Overlay Mechanics
Never mutate `/usr/local/Ascend` or shared stock checkouts in place. Always acquire a 0-NPU build slot via `mindie-agent lease compile "$host" --slots 1 --wait 120 --json -- bash "$build"` before heavy C++/AscendC compiles, isolate caches by `(patch_hash, config_hash)`, and load overlays inside `work/<worker>/`:
1. **Python & editable framework overlays (`vllm`, `vllm-ascend`, `fla_npu`, `tile_kernels`)**:
   - Copy or worktree into `work/<worker>/` (preserve compiled `.so` and `_build_info.py` when editing Python only) and shadow via `PYTHONPATH` or container bind mount.
2. **`vllm-ascend/csrc` and DeepSeek Ascend C++/TileLang ops (`DeepGEMM-Ascend`, `DeepEP-Ascend`, `TileKernels`, `DeepSelect`, `FlashMLA`)**:
   - Source `/usr/local/Ascend/cann/set_env.sh`, build inside `work/<worker>/` using container `cmake`/`ninja`/`bisheng`/`tilelang`, and import from the worker `PYTHONPATH` overlay.
3. **Custom CANN / AscendC operators (`ops-transformer`, `ops-nn`, `ops-math`, `catlass`, `msopgen`)**:
   - Build a custom OPP vendor package into `work/<worker>/custom_opp/vendors/<vendor>` using container `bisheng`/`cmake`/`ninja` (or `msopgen`).
   - Overlay cleanly at runtime via environment prepend:
     ```bash
     export ASCEND_CUSTOM_OPP_PATH="$WORK_DIR/custom_opp/vendors/<vendor>:${ASCEND_CUSTOM_OPP_PATH}"
     export LD_LIBRARY_PATH="$WORK_DIR/custom_opp/vendors/<vendor>/op_api/lib:${LD_LIBRARY_PATH}"
     ```
   - Verify the custom vendor library actually loaded via `mindie-agent check env --pid "$PID"` or `/proc/$PID/maps` and kernel profiling.
4. **Triton-Ascend / TileLang / PTO-ISA custom kernels**:
   - Prototype inside `work/<worker>/`, isolate `TRITON_CACHE_DIR`, and inspect generated IR/tiling when diagnosing UB spills or vector/cube under-utilization.
5. **HCCL / HIXL / GE / Runtime / `torch_npu` fixes**:
   - First check whether source inspection uncovers an existing runtime env knob, algorithm selector, or caller-side workaround (zero rebuild, fastest win).
   - If C++ patching is required, build the target `.so` inside `work/<worker>/build/` and test strictly inside an isolated worker container via `LD_LIBRARY_PATH` prepend (verify binding via `/proc/$PID/maps`).
6. **Clean handoff if container ABI blocks live rebuild**:
   - Never silently give up: report exact `repo@commit:path:line`, why the installed binary rejects or underperforms on the target shape/dtype, the minimal source patch diff, and the exact build/overlay command required.
