# 安装、九端宿主集成与原子升级指南

**简体中文** | [English](./install-and-update.en.md) · [文档中心](./README.md) · [系统架构](./architecture.md) · [CLI 与 MCP](./cli-and-mcp.md) · [企业内网与离线部署](./install/enterprise-network.md) · [术语表](./glossary.md)

> [!TIP]
> **零污染、免登录、装完即用**：MindIE-Agent 安装在独立的自管理数据目录中（不碰系统 Python，不污染业务项目 `.venv`，控制面零 `torch` / `torch_npu` 依赖，无需配置 `gh` 或登录代码托管账号）。一次安装即可为 **9 大 AI 编程宿主**挂载永久稳定的入口垫片，后续版本支持**双槽位原子升级与一键回滚**，无需重写任何宿主配置文件。

若你处于企业 HTTPS 代理、自签名根证书（Root CA）、私有 PyPI 镜像或完全物理隔离内网环境，请直接参阅配套的[企业网络与离线部署指南](./install/enterprise-network.md)。

---

## 快速安装：交给 AI Agent 或一行命令搞定

### 前置环境要求

- **操作系统**：macOS（Apple Silicon / Intel）、Linux（x86_64 / ARM64）、Windows 11（原生 PowerShell 5.1+ / 7+）或 WSL2（Ubuntu 等原生 Linux 文件系统）。
- **Python 版本**：`Python >= 3.11`（运行时仅含 `PyYAML` 与 `packaging` 两个轻量纯基础设施依赖）。
- **磁盘空间**：目标数据目录至少保留 `256 MiB` 可用空间。

### 方式一：直接交给你的 AI 编程宿主安装

打开你正在使用的 AI 编程客户端，发送下面这句话即可由 Agent 先执行零写入预检、再完成本机宿主自动注册与健康验证：

```text
请先用 python3 scripts/install.py --host auto --dry-run --json 预览安装计划，确认无误后帮我安装 MindIE-Agent 并运行 mindie doctor 检查状态。
```

### 方式二：终端一行命令安装（macOS / Linux / WSL2 / Windows 11）

仓库根目录的 `install.sh`（POSIX `sh`）与 `install.ps1`（Windows PowerShell）会自动强制 HTTPS/TLS 1.2 传输、校验文件名绑定的 `SHA256SUMS` 清单，并调用零第三方依赖的单文件安装器 `scripts/install.py`：

```bash
# 1. 零磁盘写入预览安装计划（不创建任何目录或文件）
python3 scripts/install.py --host auto --dry-run --json

# 2. 在线一键隔离安装（自动探测本机已安装的 AI 编程宿主）
sh install.sh --host auto
# 或在已检出源码目录直接运行：
python3 scripts/install.py --host auto

# 3. 物理隔离网 / 离线介质一键安装（严格 0 外网请求）
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto
```

Windows 11 PowerShell（自动配置无 BOM UTF-8 编码并跳过 `WindowsApps` 0 字节假桩）：

```powershell
# 在线自动识别宿主并安装
.\install.ps1 --host auto

# 离线介质包安装
.\install.ps1 --airgap --bundle-dir .\mindie-bundle --host auto
```

安装完成后，确保 `$MINDIE_DATA_HOME/bin` 已加入 `PATH`（安装回执会自动打印提示），即可随时通过 `mindie` 或 `mindie-agent` 管理宿主范围：

```bash
# 为全部 9 大宿主或指定宿主列表注册/更新配置，或按需裁剪 MCP 工具面
mindie install --host auto
mindie install --host codex,cc,agy --surface all,workflow
```

---

## 九大 AI 编程宿主自动识别与静默集成

MindIE-Agent 通过单一真源清单（`plugins/ssot.yaml`）为 **9 大主流 AI 编程宿主**编译确定性插件配置：

- **无代际稳定入口垫片（`current/mindie_shim.py`）**：所有宿主的 MCP 配置永远只指向固定路径 `$MINDIE_DATA_HOME/current/mindie_shim.py`，绝不绑定具体的版本目录。因此升级或回滚 MindIE-Agent 时，**宿主配置零改动、在途会话零中断**。
- **静默按需挂载（零唤醒口令）**：生成的宿主技能引导文件严格精简在 `<= 20` 行以内，默认静默就绪——遇到昇腾研发任务时自动激活，处理普通非昇腾项目时保持安静零打扰。
- **极简钩子开销**：8 个宿主保持 **0 钩子（Zero Hooks）** 零空转延迟；仅 `codex` 注册 1 个原生 3 秒 `Interrupt` 中断钩子，用于在用户按下中断键时级联清理远端在途命令。

| 宿主代号 | 宿主名称 | 兼容版本范围 | MCP 接入机制 | 原生钩子数 | 平台与集成特性 |
| --- | --- | --- | --- | --- | --- |
| `codex` | **OpenAI Codex CLI** | `>=0.100.0,<2.0.0` | `static_json` | **1**（`Interrupt`） | 透传 39 项通用企业代理/CA/Git 变量 + 14 项 Codex 扩展变量，支持 3 秒快速级联中断 |
| `cc` | **Claude Code** | `>=1.0.0,<4.0.0` | `static_json` | `0` | 生成标准 `.claude-plugin/{plugin,marketplace}.json`，静默后台挂载 |
| `agy` | **Google Antigravity** | `>=0.5.0,<5.0.0` | `static_json_abs_path` | `0` | 绑定绝对路径垫片，同时支持 `PATH` 探测与 macOS `/Applications/Antigravity.app` 自动识别 |
| `dsh` | **DeepSeek Shell (DSH)** | `>=0.2.0-rc.1,<5.0.0` | `cordis_dynamic_js` | `0` | 基于零依赖 `@mindie-agent/host-js`，自动剥离 `CLAUDE_` / `CODEX_` 环境变量前缀 |
| `kimi` | **Kimi CLI** | `>=0.5.0,<5.0.0` | `static_json_abs_path` | `0` | 通过 `kimi_mcp_json_and_skills` 写入静态 MCP JSON 与技能目录（系统提示严格 `<= 467 B`） |
| `wb` | **Tencent WorkBuddy** | `>=5.0.0,<9.0.0` | `static_multi_manifest` | `0` | 支持多账号一致性事务备份与回滚，自动识别 macOS `/Applications/WorkBuddy.app` |
| `oc` | **OpenCode** | `>=2.0.0,<5.0.0` | `programmatic_esm` | `0` | 共享 `@mindie-agent/host-js` 无弹窗进程派发与 `mtimeMs` 上下文缓存 |
| `omp` | **Oh-My-Pi (OMP)** | `>=0.1.0,<30.0.0` | `static_json_abs_path` | `0` | 静态绝对路径配置 + `./index.ts` 扩展，经无弹窗 `omp plugin link` 事务注册并读回校验 |
| `zcode` | **ZCode** | `>=0.1.0,<10.0.0` | `static_json_abs_path` | `0` | 写入 `~/.zcode/cli/config.json`（`mcp.servers` 严格静态绝对路径）与 `~/.zcode/skills/`，自动识别 `zcode` CLI 与 macOS `/Applications/ZCode.app` |

---

## 隔离运行时目录与双槽位原子升级

### 自包含目录结构

默认情况下，MindIE-Agent 将所有运行时文件收敛在 `$MINDIE_DATA_HOME`（POSIX 默认为 `~/.local/share/mindie-agent`，Windows 默认为 `%LOCALAPPDATA%\mindie-agent`），将用户级配置收敛在 `$MINDIE_CONFIG_HOME`（默认 `~/.mindie`）：

```text
$MINDIE_CONFIG_HOME/                    # 默认 ~/.mindie
├── privacy.json                        # 隐私与共享授权配置（首次安装默认初始化为 local-only）
├── machines.json                       # 已注册远端昇腾主机与默认容器清单
└── ssh/                                # 托管的免密公钥与凭据档案

$MINDIE_DATA_HOME/                      # POSIX: ~/.local/share/mindie-agent | Win: %LOCALAPPDATA%\mindie-agent
├── current/mindie_shim.py              # 永久稳定的跨平台启动垫片（宿主唯一绑定的入口）
├── bin/mindie-agent, bin/mindie        # 命令行可执行包装器（Windows 下附带 .cmd）
├── cache/update-state.json             # 24 小时后台异步更新检查节流缓存
└── runtime/
    ├── pointers.json                   # 双槽位原子指针（记录 current 与 previous 槽位）
    ├── runtimes/<slot>/.venv/          # 不可变的独立 Python 虚拟环境与 .inuse 进程租约锁
    └── .trash/                         # 已退役且无活跃进程占用的待清理旧槽位
```

> **隐私配置保护承诺**：安装与升级流程仅在 `privacy.json` 不存在时将其初始化为最严格的 `local-only`；若文件已存在（或因手改格式损坏），升级器**绝不静默覆盖用户的隐私授权设置**。

### 升级、修复、回滚与干净卸载

```bash
# 查看当前加载版本、活跃槽位、上一备份槽位及更新通道状态（只读零写入）
mindie update status --json

# 立即检查发布通道是否有新版本（--force 忽略 24 小时缓存节流）
mindie update check --force

# 执行双槽位原子升级（自动构建新槽位 -> 秒级健康探针 -> 原子切换 pointers.json）
mindie update apply
# 离线介质升级或强制修复宿主垫片：
mindie update apply --airgap --bundle-dir ./mindie-bundle
mindie update apply --repair

# 若升级后遇到兼容性问题，毫秒级切回上一健康槽位
mindie update rollback

# 预览卸载计划（零磁盘写入），或彻底卸载宿主注册与本地数据
mindie uninstall --dry-run
mindie uninstall --host all --purge-data
```

如果卸载时仍有正在使用的运行时槽位，请等待相关进程退出，并在重新安装前执行卸载输出中的清理命令。使用 `--json` 时，清理命令位于 `deferred_cleanup_command` 字段。

---

## 跨平台部署要点（macOS / Linux / WSL2 / Windows 11）

| 平台 | 关键适配行为与注意事项 |
| --- | --- |
| **macOS**<br/>*(Apple Silicon / Intel)* | 自动扫描 `PATH` 与 `/Applications/Antigravity.app`、`/Applications/WorkBuddy.app`、`/Applications/ZCode.app` 的 `Info.plist`；本机作为轻量控制面直连远端昇腾集群并支持本地运行 `mindie sim` 因果性能仿真。 |
| **Linux**<br/>*(x86_64 / ARM64)* | 既可装在开发机/跳板机，也可装在昇腾宿主机或容器内；不依赖 `systemd` 或任何后台常驻守护进程，普通非 root 用户即可完整安装。 |
| **WSL2**<br/>*(Ubuntu 等发行版)* | **必须将 `MINDIE_DATA_HOME` 保持在原生 Linux 文件系统**（如默认的 `~/.local/share/mindie-agent`）。由于 SQLite WAL 锁在 9p/DrvFS 跨系统挂载盘上存在损坏风险，安装器与运行时会主动拒绝 `/mnt/c/...` 等 DrvFS 路径（退出码 `10`），并自动过滤 `/mnt/*` 下的 Windows `.exe`/`.cmd` 伪二进制。 |
| **Windows 11**<br/>*(PowerShell 5.1+ / 7+)* | 自动跳过微软商店 `WindowsApps` 0 字节 Python 假桩，调用带数字签名的 `python.exe -B -X utf8` 并启用无控制台弹窗标志（`CREATE_NO_WINDOW`），原生兼容中文 GBK（CP936）终端与 PowerShell 5.1 UTF-8 BOM 配置，内置 NTFS 瞬态 `WinError 5/32/33` 与 `_wopen EACCES` 有界抖动重试。若系统未开启长路径支持（`LongPathsEnabled=0`）且用户目录路径过长，建议在安装前设置短路径 `$env:MINDIE_DATA_HOME = "C:\ma"`（详见[企业网络与离线部署指南](./install/enterprise-network.md#windows-long-paths)）。 |

---

## 健康巡检与常见问题排障

任何时候对安装、宿主注册、SSH 免密或内网代理状态存疑，先运行**严格零磁盘写入**的 `mindie doctor`：

```bash
# 1. 检查本机运行时槽位、9 端宿主垫片、知识库索引与诊断状态
mindie doctor

# 2. 并发检查已注册远端昇腾机的 BatchMode SSH 连通性（<= 15 秒预算）
mindie doctor --remote

# 3. 探测企业代理、自定义根证书（CA）与发布源连通性（<= 10 秒预算）
mindie doctor --network --json
```

若你在维护打包或跨平台验证，还可使用零宿主污染的独立沙箱验收工具 `scripts/verify_host_surface.py`，详见[多平台与实机端到端巡检验证](./verification.md)。

### 常见报错速查表

| 报错码 / 现象 | 原因说明 | 一键解决方式 |
| --- | --- | --- |
| `DRVFS_UNSUPPORTED`（退出码 `10`） | 在 WSL2 中将 `MINDIE_DATA_HOME` 或数据库指向了 `/mnt/c` 等 Windows 挂载盘 | 取消自定义挂载盘路径，改回原生 Linux 路径（如 `unset MINDIE_DATA_HOME`）后重试 |
| `PYTHON_UNAVAILABLE`（退出码 `10`） | 未找到可用的 `Python >= 3.11`，或 Windows 上仅命中了 `WindowsApps` 0 字节假桩 | 安装官方 Python 3.11+，或显式指定 `MINDIE_PYTHON=/path/to/python3.11` |
| `CORP_CA_UNTRUSTED` / `PROXY_AUTH_REQUIRED` | 企业网关执行了 HTTPS 证书替换或需要代理认证 | 传入 `--ca-bundle <corp-ca.pem>` 或配置本地代理转发，详见[企业网络与离线部署指南](./install/enterprise-network.md) |
| `UV_DOWNLOAD_BLOCKED` | 终端安全策略拦截了 `uv` 下载或执行 | 显式追加 `--no-uv` 参数，改用本机 Python 标准库 `venv` + `pip` 创建运行时槽位 |
| `LOCK_DEFERRED`（退出码 `11`） | 另一个终端或后台任务正在执行 `mindie update apply` 持有 `update.lock` | 等待前一个升级进程结束（通常数秒内）后重新执行即可 |
| 终端提示 `mindie: command not found` | `$MINDIE_DATA_HOME/bin` 尚未加入当前 Shell 的 `PATH` | 将 `export PATH="$HOME/.local/share/mindie-agent/bin:$PATH"` 加入 `~/.zshrc` 或 `~/.bashrc` |

---

## 底层升级状态机与跨平台宿主兼容保障

<details>
<summary><b>展开查看双槽位 CAS 切换、<code>.inuse</code> 在途会话保护与 <code>@mindie-agent/host-js</code> 技术细节</b></summary>

### 1. 双槽位原子升级与 `.inuse` 垃圾回收机制

1. **单飞非阻塞锁**：获取 `runtime/update.lock`；并发更新请求立即返回 `LOCK_DEFERRED`（退出码 `11`），绝不交叉破坏虚拟环境。
2. **隔离构建候选槽位**：在全新的 `runtime/runtimes/<new-slot>/.venv` 中安装经 `SHA256SUMS` 校验的 Wheelhouse，完全不触碰当前活跃槽位。
3. **两阶段秒级候选探针（`< 1 s`）**：
   - **探针 A**：校验目标版本号一致，且确认 `torch` 与 `torch_npu` 均未被意外导入控制面内存；
   - **探针 B**：实测 CLI/MCP 入口可正常拉起。任一探针失败即刻丢弃候选槽位，原 `pointers.json` 毫发无损。
4. **原子指针切换、凭据清洗与自动降级兜底**：在短临界区锁 `pointers.lock` 保护下通过 `os.replace()` 原子更新 `pointers.json`（`current` 指向新槽位，`previous` 保留旧槽位）；持久化与回读 `--channel-url` 时自动剥离 Basic Auth 用户信息并脱敏敏感查询令牌，且校验符号链接祖先（如 `/tmp -> /private/tmp` 或符号链接 `/home`）的规范路径身份，同时继续拒绝被篡改的垫片符号链接。若未来某次启动时 `current` 槽位意外损坏，`current/mindie_shim.py` 会自动无缝回退至 `previous` 槽位并向 `stderr` 输出单行 `mindie-startup-error/1` 诊断记录；即使 `pointers.json` 损坏，`mindie doctor` 也会在不写盘的前提下记录结构化失败项并完成其余全部体检。
5. **在途进程零误杀回收与目录标志保持**：每个运行中的 CLI/MCP 会话均在对应槽位的 `.inuse` 文件上持有操作系统级共享读锁（POSIX `flock` / Windows `LockFileEx`）。系统最多保留 `current` + `previous` 两个槽位；更早的历史槽位仅在确认无活跃 `.inuse` 锁后才移入 `runtime/.trash/` 异步清理。`mindie update` 与 `mindie sharing` 子命令前置传入的 `--data-home` / `--cache-home` / `--config-home` 标志均采用 `argparse.SUPPRESS` 保护，绝不会被子解析器覆盖或误改用户默认目录。

### 2. 零依赖 JS 宿主桥接库（`@mindie-agent/host-js`）

针对基于 Node.js / TypeScript 插件体系的宿主（DSH、OpenCode、OMP），Wheel 包内置了 `0` 第三方运行时依赖的跨平台 ESM 辅助库 `@mindie-agent/host-js`（`Node >= 18.0.0`，`MulanPSL-2.0`），统一封装：

- Windows 无弹窗子进程拉起（`spawnWindowless`，强制隐藏控制台窗口并剥离跨宿主干扰环境变量）；
- 跨平台稳定入口解析（`resolveStableEntry` / `resolveDataDirs`，杜绝硬编码槽位路径）；
- 伪二进制过滤（`filterFakeBinaries`，自动剔除 WindowsApps 0 字节桩与 WSL2 `/mnt` PE 可执行文件）；
- 24 小时节流后台更新检查触发器（`maybeTriggerAsyncUpdate`）。

</details>
