> **状态**：已归档（Archived）
> **替代文档**：[`docs/releases/v0.2.0.md`](../releases/v0.2.0.md)
> **归档日期**：`2026-12-02`
> **历史背景**：本文件记录 `v0.2.0-rc1` 预发布阶段的里程碑摘要，现已由锁定全量昇腾真机实测精度与发布契约的 `v0.2.0` 正式发布说明替代。

# MindIE-Agent `v0.2.0-rc1` 发布说明（历史归档）

**简体中文** | [English](./release-notes-v0.2.0-rc1.en.md) · [正式版 `v0.2.0` 说明](../releases/v0.2.0.md) · [文档中心](../README.md) · [系统架构](../architecture.md) · [CLI 与 MCP](../cli-and-mcp.md) · [安装与升级](../install-and-update.md) · [验证方法论](../verification.md)

`v0.2.0-rc1` 将 MindIE-Agent 全面收敛为**单包一体化、零后台守护进程、控制面零 `torch` 依赖**的华为昇腾 Agent 原生 AI 基础设施平台（`Python >= 3.11`，`MulanPSL-2.0`），原生支持 **Ascend 910B (A2)**、**Ascend 910C (A3 双 Die)** 与 **Ascend 950DT (A5)** 三代硬件，跨越 **4 类开发者操作系统**与 **8 大主流 AI 编程宿主**开箱即用。

- **核心指南**：[系统架构](../architecture.md) · [CLI 与 MCP 指南](../cli-and-mcp.md) · [术语表](../glossary.md)
- **部署与安全**：[安装与升级](../install-and-update.md) · [企业内网与离线部署](../install/enterprise-network.md) · [隐私与安全](../privacy-and-security.md)
- **质量与发布**：[验证方法论](../verification.md) · [发布流程与质量门禁](../release-process.md)

---

## 核心架构演进与能力亮点

- **单包极简交付与双依赖上限**：全平台功能整合为单个纯 Python Wheel（压缩态 `<= 12 MiB`，仅依赖 `PyYAML>=6.0,<7` 与 `packaging>=24.0`），内置八端宿主单一真源清单（`plugins/ssot.yaml`）、零依赖 `@mindie-agent/host-js` 桥接库与按需工程技能。
- **零前置绑定 11 工具聚合 MCP 网关与有界仿真通道**：无需唤醒口令或前置握手钩子，提供 5 族纯函数宿主方言适配器（`canonical`、`claude_wb`、`agy`、`codex`、`kimi`），严控常驻上下文开销（`tools/list <= 6,500 B`）；按需开启 `--surface workflow`（`mindie_workflow`，`445 B`）可直接调用有界因果仿真（`budget_s <= 610 s` 看门狗、`<= 8,192 B` 回复上限、SHA-256 校验 `4,096 B` Base64 `read_artifact` 分片读取及可选 `notifications/progress` 心跳流）；采用有界守护线程池与 `5 s` 更新检查预算，保障 `stdin` EOF 瞬时干净退出。
- **毫秒级 22 子命令懒加载 CLI（`mindie` / `mindie-agent`）**：顶层路由器仅导入标准库最小集，POSIX 冷启动 `< 25 ms`（Windows `< 50 ms`），统一支持 `mindie.result/1`（`<= 16,384 B` 溢出指针 / `--stdout-only` 只读零落盘）、标准退出码（`0/1/2/3/4/10/11/130`）与 `--schema` 自省。
- **一句话远端昇腾开发与无守护进程集群协同**：内置 SSH 文件读写、补丁沙盒（`realpath` 祖先 containment）、搜索、后台长作业（拆分辅助器 `stdout`/`stderr` 流）与流式大文件传输（双向阻断 Zip-Slip 反斜杠、Windows 盘符、符号链接与 **Windows 11 NTFS 联接点**），配备 `< 0.2 ms` 发送前破坏性命令拦截门禁；支持 A2 / A3 双 Die / A5 硬件拓扑探测、冒号分隔 `cann:<version>` 镜像识别、容器单轮往返复用，以及实行 **三级健康准入策略（`OK > Warning > Alarm` 排序准入、`Critical/Fault/Error/Offline` 拒收）**与非正 TTL 拦截的无守护设备租约队列（`HostQueue`）。
- **四级工程知识库引擎（`535` 知识单元 / `117` 实测证据）**：覆盖 `vllm-ascend`、`operators`、分布式推理等 9 大领域，支持毫秒级条件检索（`kb_query` / `kb_explain`）、`MINDIE_KB_FEEDS_ROOT` 免同步只读挂载、本地私有提炼（`kb distill`）及 `redact_local` + `gitleaks >= 8.30.1` 双重脱敏发布。
- **五层因果性能仿真、主机算力防护与原地流式剖析**：纯 CPU `mindie sim`（46 类模型目录 + 5 类工作负载画像，结构化前缀缓存会话替代已退役标量 `--prefix-hit-rate`）支持全量稳定子命令与 `--lang both|en|zh`（默认 `both`）双语原子导出（`*_en.xlsx` / `*_zh.xlsx`、零 CDN 离线交互式 `.html`、2-Tier `trace_view.json`、`< 8 KB` `agent_brief.json` 经 `.runs/<run_id>/` 发布）；内置 **Pre-Flight ETA 预检准入**（`local_compute_insufficient` / `offload_recommended`，退出码 `3`，`--allow-slow-local` / `--budget-s` / `MINDIE_SIM_BUDGET_S`）、**`BoundedMapPool` v2**（`<= 16 GiB`/Swap 限流与 macOS `kqueue` / Win32 Job / Linux `PR_SET_PDEATHSIG`+`pidfd` `<= 2 s` 零孤儿清理）与纯 `stderr` `mindie-sim-heartbeat/1` 进度帧（`0` stdout 污染）。`mindie profiler` 支持受控采集（`aclFinalize` 前有序停用 MSPTI）、远端原地流式分析（`sql` 强制单条只读守卫）、macOS `/var` 系统符号链接安全锚定、全链路 UTF-8 BOM/CRLF 容错、免头文件算子 ABI 查询与冷 L2 独立算子复现生成。
- **零上下文预检、精准排障与零反序列化调试胶囊**：提供 8 字节 `safetensors` 头极速预检（`mindie check`）、`O(1)` 错误码解码与远端流式 `plog` 分诊（`mindie dbg`）、零 `pickle` 安全调试胶囊（Safe Capsule v2）以及写入即脱敏的 `4 × 1 MiB` 本地故障环与 7 天待发过期发件箱（`mindie diag`）。
- **断点可恢复工作流、实验账本与双槽位原子生命周期**：`workflow model-ceiling` 支持 `--budget-s` / `--allow-slow-local` 与部分进度续跑回执，`model-advisor` 提供零 NPU 权重头分析与规范启动包发布，`exp` 账本映射结构化 `EXPERIMENT_NOT_FOUND`；安装与更新器具备 `.inuse` GC + CAS 双槽位切换、`--channel-url` 凭据与令牌清洗、`http`/`https` 协议白名单、损坏 `pointers.json` 容错只读体检及 Win32 NTFS 瞬态写读重试。

---

## 多平台与实机集群验证加固

围绕真实昇腾集群与跨代客户端场景开展了系统化的**多平台与实机端到端巡检验证**，所有实测发现的边界问题均已固化为离线回归测试：

- **集群路由与远端原语对齐**：统一宿主机、容器与绑定目标在 `machines.json` 中的寻址模型；打通 `check env`、`check checkpoint`、`dbg triage` 与 `dbg slim-moe` 的纯标准库远端原地执行链路；保持 `host list` 严格只读并提供 `host migrate --dry-run` 平滑迁移预览；为全部 `lease` 子命令补齐 `--host-state-dir` 隔离参数。
- **八端宿主注册与健康巡检完善**：完善 DSH Cordis 动态插件与版本兼容范围、Kimi CLI 静态 MCP JSON 与技能注册、macOS 桌面端 `.app` 应用包探测，并确保未安装 MindIE-Agent 的原生宿主目录在 `mindie doctor` 下如实报告 `not_installed`（退出码 `0`）。
- **知识检索与参数自修复增强**：支持设置 `MINDIE_KB_FEEDS_ROOT` 直接只读检索解压语料；明确 `token_budget >= 256` 下限与 `intent="reference"` 版本号钉住提示；对非法参数统一返回带单步修复建议 `input_repair` 的结构化错误信封。

---

## 跨平台与八大 AI 编程宿主支持矩阵

全部 8 大宿主集成（7 个零钩子宿主 + Codex 1 个原生 3 秒 `Interrupt` 钩子）均通过独立沙箱脚本 [verify_host_surface.py](../../scripts/verify_host_surface.py) 验证，完整流程详见[多平台与实机端到端巡检验证](../verification.md)：

- **macOS（Apple Silicon ARM64 / Intel）**：支持 `codex`、`dsh`、`cc`、`agy`（含 `/Applications/Antigravity.app`）、`wb`（含 `/Applications/WorkBuddy.app`）、`oc`、`kimi`，涵盖 `kqueue` `<= 2 s` 零孤儿清理与 `/var`/`/tmp`/`/etc` 系统符号链接安全锚定。
- **WSL2 Ubuntu Linux（x86_64）**：支持 `codex`、`cc`、`oc`、`kimi`、`omp`、`dsh`、`agy`，内置 WSL2 DrvFS `/mnt/c` 跨盘写入主动拦截保护（退出码 `10`）与 `PR_SET_PDEATHSIG` + `pidfd` 进程监管。
- **Windows 11 原生环境（x86_64 PowerShell）**：支持 `wb`（`>= 5.0.0`）、`codex`、`cc`、`omp`、`agy`，内置签名 Python 解析、`LockFileEx` 槽位锁、嵌套 Win32 Job Object、NTFS 联接点阻断与 NTFS 瞬态重试。
- **Ascend 910B (A2) / 910C (A3) / 950DT (A5) 远端集群**：支持并发 `npu-smi` 硬件探测、三级健康准入（`OK > Warning > Alarm`）、容器开通/绑定、隔离 `HostQueue` 租约、零 NPU 上线预检与离线四级知识库检索。

---

## 昇腾真机精度、物理下界与多拓扑排序汇总

> 最终锁定的昇腾 A2 / A3 / A5 真机精度、理论物理下界 `L*`、四层实测对账与多拓扑排序汇总表已定稿并发布于 **[`docs/releases/v0.2.0.md`](../releases/v0.2.0.md)** 与 **[`docs/verification.md`](../verification.md)**。

---

## 安装、升级与验证快速入口

### 全新安装或物理隔离网离线安装

```bash
# 1. 零磁盘写入预览安装计划
python3 scripts/install.py --host auto --dry-run --json

# 2. 在线一键隔离安装（或使用 --airgap --bundle-dir 离线安装）
sh install.sh --host auto
# sh install.sh --airgap --bundle-dir <bundle_dir> --host auto
```

### 双槽位原子升级、回滚与卸载

```bash
mindie update status --json
mindie update apply
mindie update rollback --json
mindie uninstall --dry-run
```

### 独立沙箱验收与发布门禁自检

```bash
# 在隔离临时目录内验证目标平台宿主集成（零真实宿主配置修改）
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl \
  --json

# 运行发布消费端门禁、沙箱 Wheel 冒烟门禁与静态合规门禁
python3 scripts/release/check_r3_consumer.py --release-dir <release_dir>
python3 scripts/release/check_r7_wheel_smoke.py \
  --wheel <release_dir>/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl
python3 scripts/ci/pre_gate_check.py
```
