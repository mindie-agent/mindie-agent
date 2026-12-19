# 多平台与实机验证体系

**简体中文** · [English](./verification.en.md) · [返回首页](../README.md) · [文档中心](./README.md) · [安装与更新](./install-and-update.md) · [发布流程](./release-process.md) · [术语表](./glossary.md)

MindIE-Agent 同时运行在开发者的个人终端（macOS、WSL2、Windows 11）、9 款 AI 编程宿主客户端以及远端 **Ascend 910B（A2）/ 910C（A3 双 Die）/ 950DT（A5）** 生产集群之上。任何一处路径解析偏差、锁竞争、终端编码差异或未确认远端副作用，都可能直接影响真实研发工作流。

本文档介绍 MindIE-Agent 的**四级质量验证金字塔**、**四类操作平台 × 九大宿主隔离验证流程**以及**实机端到端巡检规范**，确保每次变更在完全不污染本机与共享集群的前提下得到可复现验证。

```mermaid
flowchart TD
    T0["第一层：纯内存单元与黄金样本测试 (tier0, < 5 s)<br/>零磁盘 · 零子进程 · 契约/词法守卫/脱敏/仿真守恒"]
    T1["第二层：本地进程、SQLite 与文件系统集成测试 (tier1, < 15 s)<br/>全环境变量沙盒隔离 · 双槽位升级 · MCP 双帧并发"]
    T2["第三层：实机昇腾 NPU 集成验证 (live_npu, < 25 s)<br/>SSH npu-smi 探测 · 隔离 HostQueue 租约 · 原地 msprof 解析"]
    T3["第四层：多平台 Wheel 表面与九宿主端到端巡检 (live_host, < 90 s)<br/>macOS / WSL2 / Win11 / Ascend · 18 项原子能力 + 6 项自治场景"]

    T0 --> T1 --> T2 --> T3
```

---

## 1. 四级质量验证金字塔与零污染安全红线

### 四级 Pytest 测试分层（`pyproject.toml`）

| 测试层级（Marker） | 单例预算 | 默认执行策略 | 覆盖范围 |
| --- | :---: | --- | --- |
| `tier0` | `< 5 s` | 本地与 CI 默认必跑 | 纯内存单元测试、冻结契约校验、高危命令词法拦截、本地脱敏规则与仿真数学不变量。 |
| `tier1` | `< 15 s` | 本地与 CI 默认必跑 | 沙盒化子进程、SQLite WAL 并发、WSL2 DrvFS 拦截、MCP stdio 协议握手与双槽位原子切换。 |
| `live_npu` | `< 25 s` | 显式开启时运行 | 连接真实昇腾 A2 / A3 / A5 节点验证拓扑探测、容器绑定、隔离租约与远端只读剖析。 |
| `live_host` | `< 90 s` | 显式开启时运行 | 驱动真实 AI 编程宿主 CLI 对构建产物执行端到端 MCP 调用与多轮自治研发场景验证。 |

### 六条零污染安全隔离红线

所有自动化测试（`tests/conftest.py`）、宿主表面校验器（`scripts/verify_host_surface.py`）与实机巡检器（`scripts/patrol/run_live_patrol.py`）均强制执行以下隔离规则：

1. **全量宿主与用户目录隔离**：在独立临时目录内覆盖 `HOME`、`USERPROFILE`、`APPDATA`、`LOCALAPPDATA`、`XDG_*`、`MINDIE_*`、`REMOTE_DEV_AUTH_DIR`、`UV_CACHE_DIR`、`PIP_CACHE_DIR` 与 `TMPDIR`，**零修改**用户真实的 `~/.codex/config.toml`、`~/.dsh/profiles/*` 或 `~/.mindie/machines.json`。
2. **共享集群租约目录物理隔离**：验证 `HostQueue` 设备租约时必须显式传入独立的 `--host-state-dir`（如 `/tmp/mindie-verify-<run>/hq`），硬性禁止触碰生产共享目录 `/tmp/mindie-hostqueue` 与 `/var/tmp/mindie-coord/v2`。
3. **高危命令仅验证拦截、永不放行执行**：针对 NPU 复位（`npu-smi set -t reset`）、格式化（`mkfs`）、关机重启及根目录 `rm` 的测试仅校验安全守卫的拒绝行为，**严禁传入 `confirm=True`**。
4. **先脱敏后截断日志（Sanitize-Before-Slice）**：所有测试报告与巡检终端摘要在字符串切片前先经过脱敏器处理，防止私有 IPv4 片段、密钥块或凭据泄漏。
5. **本机内存熔断保护（RAM Circuit-Breaker）**：并发实机巡检按主机规格自动限流（`<= 16 GiB` 最多 6 并发，`<= 32 GiB` 最多 10 并发，`64 GiB+` 最多 16 并发），当可用内存低于 `1.5 GiB` 时自动暂停拉起新任务。
6. **无条件清理（`finally:`）**：无论测试成功或中断，均自动清理远端 `/tmp/mindie-qa-<run>-*` 沙盒、释放测试租约并回收本地临时目录（除非显式指定 `--keep-temp` 排障）。

### 执行放置与强制并行分片约束

- **严格执行放置**：所有与 NPU 硬件无关的静态门禁、编译构建与离线 `pytest` 回归均在分配的远端 CPU 计算节点/集群上执行（不在本地工作站回退重试）；昇腾 A5（`Ascend950DT`）实机 `live_npu` 用例仅路由至已租用的 A5 实机，昇腾 A3（`Ascend910C`）实机 `live_npu` 用例仅路由至已租用的 A3 实机。
- **强制并行分片能力**：所有新增与修改的测试均必须支持 `pytest-xdist`（`-n auto` / `-n 64`）无冲突分片，并将实机用例拆分为独立的 `< 90 s` 拓扑/工具批次；禁止引入单体长耗时串行套包，以及跨进程共享可变 `/tmp` 路径、SQLite 文件、固定端口或全局状态。

---

## 2. 跨四类操作系统与集群的宿主表面隔离验证

[`scripts/verify_host_surface.py`](../scripts/verify_host_surface.py) 是零第三方依赖的纯 Python 3.11+ 标准库验证工具，针对已构建的 `mindie-agent` Wheel 包在四大目标平台与九大 AI 编程宿主表面执行端到端隔离核验：

| 平台 Profile (`--profile`) | 目标运行环境 | 核验宿主集合 (`--host`) | 平台专属关键验证项 |
| --- | --- | --- | --- |
| `mac` | **macOS Apple Silicon (ARM64)** | `codex`, `dsh`, `cc`, `agy`, `oc`, `kimi` | `< 25 ms` 冷启动、11 工具 MCP 握手（`<= 6,500 B`）、macOS 桌面应用包探测（`Antigravity.app`、`WorkBuddy.app`）、DSH Cordis 插件 `apply()` 返回 `void` 校验。 |
| `wsl2` | **WSL2 Ubuntu Linux (x86_64)** | `codex`, `cc`, `oc`, `kimi`, `omp`, `dsh`, `agy` | `< 25 ms` 冷启动、OMP 跨平台宿主兼容门禁（零 Windows 阻塞调用、660s 超时与代理/CA 透传、零旧版双轨残留）、**WSL2 DrvFS `/mnt/c` SQLite 显式拒绝**（退出码 `10`）。 |
| `win11` | **Windows 11 原生环境 (PowerShell)** | `wb`, `codex`, `cc`, `omp`, `agy` | `< 50 ms` 冷启动、Windows 智能应用控制（SAC）兼容的 `< 50` 行纯标准库稳定垫片（已签名 `python.exe -B -X utf8` + `LockFileEx`）、嵌套 Win32 Job Object 与 `CREATE_NO_WINDOW` 零弹窗校验、WorkBuddy `>= 5.0.0` 清单校验。 |
| `ascend` | **Ascend 910B (A2) / 910C (A3) / 950DT (A5) 集群** | `codex`, `dsh`, `cc`, `oc` + 远端 NPU 链路 | SSH `npu-smi` 多代际拓扑探测（含 A3 双 Die 与 A5）、容器只读识别与复用、隔离 `HostQueue` 租约完整生命周期、纯标准库远端预检与调试载荷（`check env`/`checkpoint`、`dbg triage`/`slim-moe`）、离线 542 单元知识库检索。 |

> [!WARNING]
> **WSL2 文件系统注意事项**：在 WSL2 环境下运行或验证 MindIE-Agent 时，请始终将 `$MINDIE_DATA_HOME` 与 `$TMPDIR` 置于原生 Linux `ext4` 文件系统（如 `~/.local/share/mindie-agent` 与 `/tmp/...`）。由于 9p/DrvFS 挂载不支持可靠的 SQLite WAL 文件锁，指向 `/mnt/c/...` 会按设计立即返回 `DrvFSUnsupportedError`（退出码 `10`），绝不静默降级损坏数据。

---

## 3. 实机端到端业务巡检套件（原子能力与自治场景）

[`scripts/patrol/run_live_patrol.py`](../scripts/patrol/run_live_patrol.py) 与 [`tests/live_patrol/`](../tests/live_patrol/) 将干净构建的 Wheel 安装至隔离虚拟环境，驱动真实编程宿主客户端连接昇腾集群执行全链路验证，历史发现的跨组件边界缺陷均已固化在离线回归测试 [`test_patrol_regressions.py`](../tests/live_patrol/test_patrol_regressions.py) 中。

### 18 项最小原子能力矩阵（`M01..M18`）

| 用例范围 | 覆盖领域 | 核心验收标准 |
| --- | --- | --- |
| `M01` | **MCP 网关** | 按宿主方言返回精确 11 个工具、Schema 体积达标、首次零 `_meta` 冷调用即成功。 |
| `M02–M03` | **分级工程知识库** | 542 单元语料 `< 1.5 ms` 热检索、`known_refs` 去重、批量精读与 `@<revision>` 精确引用校验。 |
| `M04–M08` | **远端 NPU 开发底座** | 远端文件读写/补丁回读一致性与沙盒路径约束、快速命令与后台作业生命周期、高危命令拦截拒绝、Zip-Slip/反斜杠/符号链接/Win11 NTFS 联接点阻断与流式产物 SHA-256 校验。 |
| `M09–M11` | **集群协同与设备租约** | A2 / A3 双 Die / A5 `npu-smi` 只读探测（`<= 15 s`）、三级健康准入策略（`OK > Warning > Alarm` 排序准入与 `Critical/Fault/Error/Offline` 拒收）、隔离目录 `HostQueue` 租约生命周期与 `cann:<version>` 镜像识别。 |
| `M12–M14` | **诊断、预检与调试器** | `doctor` 与 `diag status` 零磁盘写入、`diag bundle` 通过双层脱敏校验、`check env`/`checkpoint` 8 字节头预检、CANN/RTS 错误码解码与流式 `dbg triage` / 纯标准库 `slim-moe`。 |
| `M15–M16` | **自适应卸载与实验账本** | 四级算力卸载（`T0–T3`）自动路由、181 条算子 ABI 注册表查询、`exp` 科学账本提案与 AB/BA 门禁裁决。 |
| `M17–M18` | **安装集成与双槽位生命周期** | `< 30 ms` 零写入安装预演、`plugins/ssot.yaml` 九宿主配置核验、`< 25 ms` 冷启动及 `n -> n+1 -> n+2` `.inuse` 租约保护切换。 |

### 6 项端到端自治研发场景（`S01..S06`）

| 场景编号 | 跨模块协同链路 | 真实业务验收闭环 |
| --- | --- | --- |
| `S01` | 集群探测 + 设备租约 | 智能体自主探测昇腾节点空闲卡，在隔离队列申请单卡租约、校验状态并完整释放，零残留进程。 |
| `S02` | 远端容器排障 + 产物回传 | 在远端昇腾容器隔离目录定位缺陷脚本、应用补丁修复、执行验证并通过 MCP 读取生成的图表产物。 |
| `S03` | 多轮分级知识检索闭环 | 围绕昇腾 A3 `ACLGraph`、`FusedInferAttentionScore` 与 `HCCL` 超时执行多轮渐进式检索与去重精读。 |
| `S04` | 环境预检 + 故障分诊 + 脱敏打包 | 串联远端共享内存/环境检查、CANN `plog` 根因分诊与离线诊断包导出，100% 通过脱敏门禁。 |
| `S05` | 仿真预筛 + 科学实验账本 | 通过自适应卸载完成候选配置因果仿真预筛（保留诚实待定状态），写入 `exp` 账本并完成 AB/BA 统计门禁判定。 |
| `S06` | 并发 MCP 服务 + 在线热升级 | 验证慢写操作不阻塞快读请求、请求取消级联中断，以及活跃会话下的双槽位无缝热切换。 |

---

## 4. 因果仿真物理守恒与算子 ABI 对账验证

针对纯 CPU 因果性能仿真引擎（`mindie_agent/sim/`）与统一算子 ABI 注册表（`mindie_agent/profiler/abi/`），平台提供专门的确定性校验门禁：

- **架构与文档双向双射门禁（[`scripts/ci/sim/check_arch_governance.py`](../scripts/ci/sim/check_arch_governance.py)）**：校验 `mindie_agent/sim/` 全部受管模块与 `docs/architecture/mindie-sim.{md,en.md}` 的所有权清单、允许依赖边及生产入口可达性保持零豁免一致。
- **硬件原语纯度与不可变资产锁（[`check_primitives_purity.py`](../scripts/ci/check_primitives_purity.py), [`check_data_sha256.py`](../scripts/ci/check_data_sha256.py)）**：锁定 `_data/` 下硬件原语表与 ABI 矩阵的 SHA-256 摘要，杜绝运行时篡改或混入非昇腾外源配置。
- **物理守恒模糊测试与硅上实测带宽对账（[`fuzz_sim_conservation.py`](../scripts/ci/fuzz_sim_conservation.py), [`verify_law5_silicon_bands.py`](../scripts/sim/verify_law5_silicon_bands.py)）**：验证任意合法并行拓扑下通信字节、显存驻留账本与阶段耗时的数学守恒性，以及与实机采集轨迹的一致性。
- **C11 加速内核内存安全消毒（[`test_c11_sanitizers.py`](../scripts/ci/test_c11_sanitizers.py)）**：在启用编译器 Sanitizer 条件下校验离散事件 C11 引擎与 Python 参考实现的双精度位级一致性。
- **主机算力安全与跨三端产物完整性实证**：在 macOS、Windows 11 原生与 WSL2 隔离 Wheel 环境中验证 Pre-Flight ETA 预检准入（`local_compute_insufficient` / `offload_recommended`，退出码 `3`）、`BoundedMapPool` v2 在 `SIGINT`/`SIGTERM` 后 `<= 2 s` 零孤儿进程清理（`kqueue` / Win32 Job / `PR_SET_PDEATHSIG` + `pidfd`）、`stderr` 心跳帧（`mindie-sim-heartbeat/1`）对 `stdout` JSON `0` 污染，以及双语 `*_en.xlsx` / `*_zh.xlsx`（零公式错误）、零 CDN 离线 `.html`、2-Tier `trace_view.json` 与只读 `profiler sql` / macOS `/var` 符号链接安全锚定。

### 昇腾真机全量实测对账与拓扑排序汇总（`v0.2.0` 锁定基线）

下表记录 `v0.2.0` 正式发版冻结基线在昇腾 **A2 / A3 / A5** 实测语料上的全量确定性验证结果（完整发布口径见 **[`v0.2.0` 发布说明](./releases/v0.2.0.md)**）：

| 实测验证类别 | 样本规模与覆盖 | 锁定指标与守恒结论 |
| --- | --- | --- |
| **独立算子微基准与 `L*` 物理下界** | `1,159 / 1,224` 有效用例（`1,020 / 1,064` 重叠集） | **`0 / 1,159`** `L* > Obs` 且 **`0 / 1,159`** `L* > dur`（`0.000 us` 漂移）；Band A（`<= 2%`）中位 **`10.01%`** / P90 **`33.14%`**（由 `184.2%` 收敛），Band B（`<= 6%`）中位 **`10.76%`**（全量 `10.64%`）/ P90 **`51.71%`**（全量 `41.95%`），Band C（`<= 12%`）中位 **`8.51%`** / P90 **`43.17%`**；综合严格通过率 **`43.8%`** 有效 / **`42.0%`** 全量（解耦 ID `43.1%` / `41.4%`）。 |
| **端到端真机覆盖与 Prefill 缩放** | 建模范围内 `880` 条实机轨迹 | 建模范围内 **`91.6%`（`806 / 880`）**；Prefill 缩放覆盖 **`98.7%`（`77 / 78`）**；Ascend 950DT (A5) 单并发 Prefill（`c=1`）：`qwen3-32b` **`12.86%`**、`qwen3-8b` **`14.60%`**、`qwen3.6-27b` **`16.73%`** MedAPE。 |
| **A5 8-Die 整网 Decode 与拓扑排序** | `n = 161` 全模型多拓扑组合 | 中位误差 **`20.97%` MedAPE**（`48.4% <= 20%`），多拓扑 Kendall 排序相关性 **`τ_b = 0.867`**（超过 `>= 0.80` 阈值）；代表对齐样例：`qwen3-32b` W8A8 `dp2_tp2` **`1.5%`**（`12.06` vs `12.24 ms`）、`kimi-k2.5` 16L **`2.0%`**（`3.84` vs `3.89 ms`）、`deepseek-v3.2` 16L FP8 **`9.8%`**（`4.29` vs `4.79 ms`）。 |
| **图模式三态单调排序** | `9 / 9` 组 A5 实测三元组 | **`9 / 9`（`100%`）** 严格满足 `EAGER > PIECEWISE > FULL_DECODE_ONLY`（例：`deepseek-v3.2 b=1` 预测 `8.70 > 4.30 > 4.27 ms` vs 实测 `52.54 > 21.05 > 4.33 ms`，`FULL_DECODE_ONLY` 误差 **`1.3%`**）。 |
| **四层对账与集合通信守恒** | 12 组整网保留用例 + A5 8-Rank + A3 全网包 | **`0 / 12`** 瀑布守恒违背（`wf_res = 0`）；真机 A5 8-Rank 集合通信 **`74 / 74`（`100%`）** 匹配（`allgather` 线缆字节比 `tp8 = 1.00042`、`dp2_tp4 = 1.00021`，`0` 处 `L*` 越界）；A3 整网对账包 **`0 / 9,067`** `L*` 不一致项；未校准/禁用负向边界测试 **`0`** 失败。 |

> [!NOTE]
> **范围边界与 `v0.2.1` 诚实声明**：`tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json` 在 `v0.2.0` 中保持未封存状态（显式声明 `non_release_fixture: true`，传入 `--require-sealed-r3` 时严格失效关闭）。`v0.2.1` 计划补齐 Ascend 910C (A3) `26.2.rc1` 配套 `communication.json`/`trace_view.json` 和 Ascend 950DT (A5) 8-Rank（`rank0..rank7`）成对均衡/2×偏斜 EPLB 轨迹后封存该清单，并细化 EAGER/PIECEWISE Python 主机下发开销建模。

---

## 5. 发布产物消费端契约与隔离冒烟门禁

每次正式打包发布前，构建产物除了通过静态门禁外，还必须通过两道独立消费端门禁（详见 [发布流程](./release-process.md)）：

1. **发布消费端契约门禁（[`scripts/release/check_r3_consumer.py`](../scripts/release/check_r3_consumer.py)）**：直接调用真实安装器的通道解析代码校验 `< 30` 行 `release-channel.json`、9 宿主 SemVer 兼容区间、全 HTTPS 链接与流式 `SHA256SUMS`，并主动注入篡改摘要、`http://` 降级链接与超限包体三类负向用例验证拦截有效性。
2. **隔离 Wheel 冒烟门禁（[`scripts/release/check_r7_wheel_smoke.py`](../scripts/release/check_r7_wheel_smoke.py)）**：在全新隔离虚拟环境中验证 Wheel 体积上限（压缩 `<= 50 MiB` / 解压 `<= 200 MiB`）、导入零标准输出噪声、零 `torch`/`torch_npu` 驻留、10 轮冷启动中位耗时、MCP 实时握手及三代槽位原子更新与垃圾回收。

---

## 6. 一键验证命令速查与发版签收准则

### 常用验证命令（安全可直接复制）

```bash
# 1. 日常离线回归：运行全套快速静态门禁与本地隔离单测（0 外部网络、0 真机依赖）
python3 scripts/ci/pre_gate_check.py --full
pytest -q -m "not live_npu and not live_host"

# 2. 零写入预演宿主表面验证计划（以 macOS 为例，可替换为 wsl2 | win11 | ascend）
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --dry-run --json

# 3. 执行本机隔离 Wheel 与多宿主表面验证（自动创建并清理临时沙盒）
TMPDIR=/tmp/mindie-verify-local python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --wheelhouse-dir <release_dir>/wheelhouse \
  --json

# 4. 连接昇腾集群执行隔离验证（使用独立 --host-state-dir，示例 IP 采用 RFC 5737 文档地址）
mindie-agent host add <ascend-host> --host 192.0.2.10 --port 22 --user <ssh_user> --machine-type A3 --json
TMPDIR=/tmp/mindie-verify-ascend python3 scripts/verify_host_surface.py \
  --profile ascend \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --corpora ./corpora \
  --remote-host <ascend-host> \
  --host-state-dir /tmp/mindie-verify-ascend/hq \
  --json

# 5. 按需运行实机端到端巡检套件（先 --dry-run 预览并发计划，再正式执行）
python3 scripts/patrol/run_live_patrol.py \
  --dry-run --target-tag HEAD --groups codex,dsh --suite all \
  --concurrency auto --remote-host <ascend-host>
```

### 版本发布验证签收清单

1. 四大目标平台（`mac`、`wsl2`、`win11`、`ascend`）的 `verify_host_surface.py --json` 均返回 `"ok": true`、`"failed": 0` 且 `"temp_cleaned": true`。
2. `mindie-agent doctor --json` 退出码为 `0`，未安装插件的原生态宿主配置正确识别为 `not_installed`（不误报故障），且零新建 SQLite 文件。
3. 远端昇腾集群节点确认 `0` 残留测试进程、`0` 残留 `/tmp/mindie-verify-*` 或 `/tmp/mindie-qa-*` 临时目录。
4. 全仓通过 `check_docs_and_agents.py`、`pre_gate_check.py --full`、`check_arch_governance.py` 与 `check_oss_release_redteam.py` 零违规核验。
