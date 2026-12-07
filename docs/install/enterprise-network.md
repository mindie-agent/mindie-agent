# 企业网络、自定义 CA 与离线隔离部署指南

**简体中文** | [English](./enterprise-network.en.md) · [文档中心](../README.md) · [安装与升级](../install-and-update.md) · [隐私与安全](../privacy-and-security.md) · [术语表](../glossary.md)

> [!TIP]
> **专为受限研发网络打造**：无论你的终端位于 TLS 解密审查代理、需要身份认证的企业网关、私有制品库（Artifactory / Nexus / devpi），还是完全断网的物理隔离实验室（Air-Gap），MindIE-Agent 都能在**零源码克隆、零全局 Git 污染、零凭据落盘泄露**的前提下一步完成部署。

### 核心传输安全准则

- **默认严格 TLS >= 1.2 与协议白名单校验**：默认开启完整证书链校验，仅放行 `http`/`https` 协议（在环回与出站打开器中彻底阻断 `file://`、`data:`、`ftp://`），拒绝明文 `http://` 下载与 HTTPS 降级重定向，绝不静默跳过证书校验或强行指定 `http.sslBackend=schannel`（仅在无证书纯内网显式传入 `--insecure` 或 `MINDIE_INSECURE_TLS=1` 时按用户授权放行并打印 `[WARN]` 告警）。
- **跨源重定向凭据剥离与通道 URL 清洗**：跨源跳转自动剥离 `Authorization` 与 `Proxy-Authorization` 请求头；`--channel-url` 在持久化至 `update-state.json` 及回读时自动剥离 Basic Auth 凭据并脱敏敏感查询令牌；网络诊断报告仅记录检测到的环境变量**名称**（绝不采集变量值或 Token），且全部网络环境诊断项默认标记 `reportable: false`。
- **单一可信发布源**：默认在线发布通道指向 `https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json`。

---

<a id="topology-decision-tree"></a>
## 网络拓扑快速决策树

在修改任何配置前，先运行**严格零磁盘写入**的网络与环境预检命令，3 秒定位当前网络阻断点：

```bash
# 安装前预检（零磁盘写入，< 10 秒）
python3 scripts/install.py --check-env --json

# 安装后随时复检企业代理、CA 证书链与通道连通性（零磁盘写入，<= 10 秒）
mindie doctor --network --json
```

根据返回的诊断码直接跳转到对应部署方案：

| 诊断错误码 / 报错现象 | 所处网络拓扑 | 推荐部署方案 |
| --- | --- | --- |
| `CORP_CA_UNTRUSTED` / `CA_BUNDLE_INVALID` | 企业安全网关开启了 HTTPS 流量解密并签发内部根证书（Root CA） | [方案 A：企业 HTTPS 审查代理与自定义 CA](#profile-a-proxy-mitm-ca) |
| `PROXY_AUTH_REQUIRED`（HTTP `407`） | 企业代理要求 NTLM / Kerberos / Basic 身份认证 | [方案 B：需要身份认证的企业代理](#profile-b-auth-proxy) |
| `PYPI_INDEX_BLOCKED` | 公网 PyPI 被防火墙拦截，但内网提供 Artifactory / Nexus / devpi 镜像 | [方案 C：企业内部制品与 PyPI 镜像](#profile-c-internal-mirror) |
| `INCOMPLETE_AIRGAP_BUNDLE` / `GITCODE_RELEASE_BLOCKED` / `DNS_OR_FIREWALL_BLOCKED` | 无法直连 GitCode/PyPI、被 SSO 门户页拦截，或处于纯离线隔离网 | [方案 D：五文件离线隔离包部署（Air-Gap）](#profile-d-airgap) |
| `UV_DOWNLOAD_BLOCKED` | 终端安全策略（AppLocker / WDAC / 防火墙）拦截了 `uv` 执行或下载 | [禁用 uv 改用标准库 venv + pip](#uv-blocked) |
| `LONG_PATH_EXCEEDED` | Windows 未启用长路径且数据目录超出 `MAX_PATH=260` 字符限制 | [Windows 长路径预算处理](#windows-long-paths) |
| `CHECKSUM_MISMATCH` | 下载被门户网页替换、代理缓存过期或传输损坏导致 SHA-256 校验失败 | [SHA-256 完整性校验与排障](#checksum-verification) |

> **代理环境变量匹配规则**：自动识别大小写 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 与 `NO_PROXY`，完整支持域名后缀（`.corp.example`）、通配符（`*`）及 CIDR 网段（如 `192.0.2.0/24`）；本机环回地址（`localhost`、`127.0.0.0/8`、`::1`）无条件直连。

---

<a id="profile-a-proxy-mitm-ca"></a>
## 方案 A：企业 HTTPS 审查代理与自定义 CA

当企业防火墙替换 TLS 证书链导致报错 `CORP_CA_UNTRUSTED`、`CERTIFICATE_VERIFY_FAILED` 或 `UnknownIssuer` 时，导出企业 IT 提供的 PEM 格式根证书并传入安装器即可。

### 6 级根证书（CA Bundle）解析优先级

系统按以下严格顺序解析 PEM 证书包（若显式指定的文件不存在或缺少 `-----BEGIN CERTIFICATE-----` 块，立即报 `CA_BUNDLE_INVALID` 退出码 `10`，绝不暗中跳过校验）：

1. `--ca-bundle <pem-path>`（命令行参数，最高优先级）
2. `MINDIE_CA_BUNDLE`
3. `SSL_CERT_FILE`
4. `REQUESTS_CA_BUNDLE`
5. `CURL_CA_BUNDLE`
6. `PIP_CERT`
7. 操作系统默认信任根证书库（未设置以上任一变量时采用）

### Linux / macOS / WSL2 安装示例

```bash
# 1. 先用 curl 验证企业根证书链是否完整有效
curl --proto '=https' --tlsv1.2 --cacert ~/.mindie/corp-ca.pem -I \
  https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json

# 2. 传入 --ca-bundle 一键安装（自动同步透传给 curl、Python urllib、pip、uv 与 git）
export HTTPS_PROXY="http://proxy.corp.example:8080"
export NO_PROXY="localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

### Windows 11 PowerShell 安装示例

```powershell
$env:HTTPS_PROXY = "http://proxy.corp.example:8080"
$env:NO_PROXY = "localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
$env:MINDIE_CA_BUNDLE = "C:\certs\corp-ca.pem"
.\install.ps1 --host auto --ca-bundle C:\certs\corp-ca.pem
```

---

<a id="profile-b-auth-proxy"></a>
## 方案 B：需要身份认证的企业代理

当企业代理返回 `HTTP 407 Proxy Authentication Required`（`PROXY_AUTH_REQUIRED`）时：

> [!IMPORTANT]
> **凭据零留痕原则**：切勿将域账号密码或 NTLM Token 直接拼接到对话提示词、Shell 历史或明文配置文件中。

### 推荐做法：使用本地免密代理转发器（Px / CNTLM）

在工作站本地运行企业安全合规的环回代理转发工具（例如 Windows/macOS 上复用系统 SSPI/Kerberos 登录态的 `Px`，或 Linux 上的 `CNTLM`），让 MindIE-Agent 仅连接本地免密环回端口：

```bash
export HTTP_PROXY="http://127.0.0.1:3128"
export HTTPS_PROXY="http://127.0.0.1:3128"
export NO_PROXY="localhost,127.0.0.1,::1"

sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

若企业网关强制要求浏览器交互式 SSO 登录且不允许命令行代理流量，请直接在已登录的浏览器中下载发布包并改用[方案 D：五文件离线隔离包部署](#profile-d-airgap)。

---

<a id="profile-c-internal-mirror"></a>
## 方案 C：企业内部制品与 PyPI 镜像

当公网 PyPI 被阻断或返回内网登录页（`PYPI_INDEX_BLOCKED`），但组织内部维护了私有 PyPI 镜像（Artifactory / Nexus / devpi）与内部发布镜像时采用本方案。

### 极简第三方依赖清单

MindIE-Agent 运行时仅依赖 **2 个纯基础设施 Python 包**（绝不拉取体积庞大的 `torch` 或 `torch_npu`），极易在企业内部源白名单中放行：

- `PyYAML>=6.0,<7`
- `packaging>=24.0`

### 指定内网镜像源安装

```bash
python3 scripts/install.py \
  --host auto \
  --channel-url https://mirror.corp.example/mindie-agent/release-channel.json \
  --index-url https://pypi.corp.example/simple \
  --ca-bundle ~/.mindie/corp-ca.pem
```

你也可以直接在环境变量中配置 `PIP_INDEX_URL`、`UV_DEFAULT_INDEX` 或 `UV_INDEX_URL`，安装器与 `mindie doctor --network` 会自动识别并复用。

---

<a id="profile-d-airgap"></a>
## 方案 D：五文件离线隔离包部署（Air-Gap）

适用于纯物理隔离实验室、严格出站防火墙（`DNS_OR_FIREWALL_BLOCKED`）或 GitCode 下载被企业门户页拦截（`GITCODE_RELEASE_BLOCKED`）的环境。

### 标准 5 文件离线交付包

在可联网工作站或已登录浏览器中从同一 Release Tag 下载以下 5 个文件，拷入内网机器的同一目录（如 `/opt/mindie-airgap/` 或 `C:\mindie-airgap\`）：

1. `install.py` — 零第三方依赖的单文件安装引导程序
2. `SHA256SUMS` — 绑定文件名的全量产物 SHA-256 校验清单
3. `release-channel.json` — 精简发布通道与 8 端宿主版本兼容元数据
4. `mindie-agent-<version>-wheelhouse.tar.gz` — 内含 `mindie-agent`、`PyYAML`、`packaging` 及依赖锁定的离线 Wheelhouse
5. `mindie-corpora-<version>.tar.gz` — 昇腾四级工程知识语料归档包（仅在显式传入 `--skip-corpora` 时可省略）

### 零外网请求离线安装

开启 `--airgap`（或设置环境变量 `MINDIE_OFFLINE=1`）后，安装器**严格禁止任何出站网络套接字请求**；若离线包缺件则立即快速失败并提示 `INCOMPLETE_AIRGAP_BUNDLE`（退出码 `10`），且离线升级不会覆盖已保存的在线 `channel_url`：

```bash
# Linux / macOS / WSL2 零网络离线安装
python3 /opt/mindie-airgap/install.py \
  --airgap \
  --bundle-dir /opt/mindie-airgap \
  --host auto \
  --privacy local-only \
  --no-uv
```

```powershell
# Windows 11 PowerShell 零网络离线安装
python C:\mindie-airgap\install.py --airgap --bundle-dir C:\mindie-airgap --host auto --privacy local-only --no-uv
```

---

<a id="uv-blocked"></a>
## 禁用 uv 改用标准库 venv + pip

当终端管控策略（AppLocker、WDAC、SELinux 或防火墙）阻止 `uv` 运行或拦截其独立 Python 下载（`UV_DOWNLOAD_BLOCKED`）时，MindIE-Agent 遵循**拒绝静默降级**原则不会暗中切换包管理器；请显式传入 `--no-uv`，直接使用本机已安装的 Python 3.11+ 标准库 `venv` 与 `pip` 构建运行时槽位：

```bash
# 内网镜像模式禁用 uv
python3 scripts/install.py --host auto --no-uv --index-url https://pypi.corp.example/simple

# 离线隔离包模式禁用 uv
python3 scripts/install.py --host auto --airgap --bundle-dir /opt/mindie-airgap --no-uv
```

如需指定特定解释器路径，可设置 `MINDIE_PYTHON=/usr/bin/python3.11`。

---

<a id="windows-long-paths"></a>
## Windows 长路径预算处理

当 Windows 11 未启用系统长路径支持（`LongPathsEnabled=0`）且默认 `%LOCALAPPDATA%` 路径过长时，预检会提前告警 `LONG_PATH_EXCEEDED` 以防后续虚拟环境展开触发 `MAX_PATH=260` 截断。

### 方式一：无需管理员权限，指定短数据目录（推荐）

```powershell
$env:MINDIE_DATA_HOME = "C:\ma"
$env:MINDIE_CONFIG_HOME = "C:\mc"
.\install.ps1 --host auto --airgap --bundle-dir C:\ma-drop
```

如需对新开终端永久生效，可执行 `setx MINDIE_DATA_HOME "C:\ma"` 与 `setx MINDIE_CONFIG_HOME "C:\mc"`。

### 方式二：管理员权限开启 Windows 全局长路径

```powershell
# 在管理员权限 PowerShell 中运行后重启终端
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

> **WSL2 特别提醒**：切勿在 WSL2 中将 `MINDIE_DATA_HOME` 指向 `/mnt/c/...` 等 Windows DrvFS 挂载盘，请始终保留在原生 Linux 文件系统下（默认 `~/.local/share/mindie-agent`）。

---

<a id="checksum-verification"></a>
## SHA-256 完整性校验与排障

无论是 `install.sh`、`install.ps1` 还是 `mindie update apply`，在执行任何脚本或解压任何归档前都会强制核对文件名绑定的 `SHA256SUMS`。

### 安装前手动核验命令

```bash
# Linux (GNU coreutils)
cd /opt/mindie-airgap && sha256sum -c SHA256SUMS --ignore-missing

# macOS (BSD shasum)
cd /opt/mindie-airgap && shasum -a 256 -c SHA256SUMS
```

```powershell
# Windows PowerShell
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\install.py
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\mindie-agent-*-wheelhouse.tar.gz
Get-Content C:\mindie-airgap\SHA256SUMS
```

### 遇到 `CHECKSUM_MISMATCH` 的三步排查法

1. **检查是否被网关替换成了认证网页**：运行 `head -n 5 install.py` 查看文件开头是否为 `<!DOCTYPE html>` 或 `<html>`；若是 SSO 门户拦截页，请改用浏览器下载并执行[方案 D：五文件离线隔离包部署](#profile-d-airgap)。
2. **排查企业代理陈旧缓存**：确保 `SHA256SUMS` 与离线归档包均从**同一个固定版本 Tag URL**（`.../releases/download/v<version>/...`）成套下载，避免混用 `latest` 缓存与历史版本文件。
3. **排查跨跳板传输截断**：核对文件字节大小是否与 `release-channel.json` 中声明的字节数完全一致，必要时通过二进制模式重新传输。
