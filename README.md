# Daphnis

Daphnis 是本地 Coding Agent，内置 Chat Completions 模型通信与流式响应处理。它通过模型 API 理解任务，在指定工作区内读取和搜索代码，按权限规则执行命令、编辑文件、使用联网搜索/网页读取或调用 MCP 工具，并将历史会话保存在本地。

CLI 发行版可独立安装与运行，无需克隆源码仓库、构建前端或启动常驻服务，既适合个人在终端直接使用，也适合其他程序或 Agent 通过子进程调用。

---

## 安装与配置（CLI 发行版）

### 环境要求

* **操作系统**：正式支持 macOS（ARM64 / Apple Silicon）与 Linux（x86_64）。文件工具和会话锁依赖 POSIX 接口，暂不支持 Windows；Intel Mac（x86_64）因上游依赖缺少预编译 Wheel，暂不作为首版正式支持平台。
* **工具**：[uv](https://docs.astral.sh/uv/)（会自动管理兼容的 Python 3.11–3.14 运行时，无需 Node.js）。

### 安装、升级与卸载

从 [GitHub Releases](https://github.com/GilbertXD/Daphnis-Code/releases) 获取对应版本的 Wheel 文件（例如 `daphnis-0.2.0-py3-none-any.whl`）后安装：

```sh
# 从 GitHub Release URL 直接安装
uv tool install --python 3.13 https://github.com/GilbertXD/Daphnis-Code/releases/download/v0.2.0/daphnis-0.2.0-py3-none-any.whl

# 或从已下载的本地 Wheel 文件安装
uv tool install --python 3.13 ./daphnis-0.2.0-py3-none-any.whl

# 验证安装
daphnis --version
daphnis --help
```

升级与卸载不会删除 `~/.daphnis/`（或 `$DAPHNIS_HOME`）下的用户配置与历史会话：

```sh
# 升级到新版本 Wheel
uv tool install --force --reinstall --python 3.13 ./daphnis-0.2.0-py3-none-any.whl

# 卸载 CLI（保留用户数据目录）
uv tool uninstall daphnis
```

### 配置模型连接

Daphnis 默认使用 `~/.daphnis/` 作为数据目录（保存 `.env`、`config.toml`、`sessions/`、`skills/`、`memory/`、`mcp.json`）。设置 `DAPHNIS_HOME` 可隔离不同进程的数据目录。

创建 `~/.daphnis/.env`：

```sh
mkdir -p ~/.daphnis
cat <<'EOF' > ~/.daphnis/.env
LLM_PROVIDER=mimo
LLM_MODEL=mimo-v2.6-flash

# MiMo
MIMO_BASE_URL=https://api.xiaomimimo.com/v1
MIMO_API_KEY=your-mimo-api-key

# DeepSeek（可选）
# DEEPSEEK_BASE_URL=https://api.deepseek.com
# DEEPSEEK_API_KEY=your-deepseek-api-key

# 联网搜索（可选，供无原生联网能力的模型使用 Tavily）
# TAVILY_API_KEY=your-tavily-api-key
EOF
chmod 600 ~/.daphnis/.env
```

配置加载优先级：
1. 当前进程已有环境变量（优先级最高）；
2. 数据目录下的 `.env`（`~/.daphnis/.env` 或 `$DAPHNIS_HOME/.env`）；
3. 仅当**未设置** `DAPHNIS_HOME` 时，继续从当前工作目录的 `.env` 补充缺失变量。

内置模型目录：`mimo` 支持 `mimo-v2.6-flash`、`mimo-v2.6-pro`；`deepseek` 支持 `deepseek-flash`、`deepseek-v4-pro`。

如需自定义上下文窗口、输出上限或自动压缩阈值，可选创建 `~/.daphnis/config.toml`（或通过 `DAPHNIS_CONFIG=/path/to/config.toml` 指定）：

```toml
[compaction]
auto_enabled = true
threshold_mode = "percent"
threshold_value = 0.8
recent_tokens = 2048

[models."mimo:mimo-v2.6-flash"]
output_limit = 8192
```

---

## 快速开始

在任意项目目录下直接运行：

```sh
# 在当前工作区执行一轮任务（纯文本输出），并将脱敏后的最终回复原子写入文件
daphnis run --workspace . --output text -o /tmp/daphnis-last.txt "检查当前项目的目录结构和主要模块"

# 查看、检查或删除已保存的会话（无需模型 API Key）
daphnis sessions --output text
daphnis sessions show SESSION_ID --output json
daphnis sessions delete SESSION_ID --output json

# 管理本地 Skills 与 MCP（无需模型 API Key，新添加默认设为 on_demand）
daphnis skills add ./my-skill --workspace . --output text
daphnis skills list --workspace . --output text
daphnis mcp add demo --url https://example.com/mcp --auth-env DEMO_TOKEN --output text
daphnis mcp list --workspace . --output text

# 从标准输入继续已有会话（未显式传联网参数时沿用该会话已保存设置）
printf '%s\n' '接着检查单元测试' | daphnis run --session SESSION_ID --output text

# 以 JSONL 协议流式输出（默认模式，供脚本、CSM 等 Agent 编排框架调用）
daphnis run --workspace . "总结 README"
```

---

## 功能介绍

* **模型通信与流式输出**：内置 MiMo 与 DeepSeek 适配，支持流式增量输出、思考模式（`--thinking`）与自定义系统提示词（`--system`）。
* **工作区代码工具与权限控制**：提供文件读写、文本替换、补丁应用、代码搜索和受限命令执行。支持 `--approval-mode {ask,auto,full}`；**CLI v0.2.0 起默认 `full`**（Web 客户端默认仍为 `auto`）。CLI 为非交互模式，需审批的操作会自动拒绝，高危命令有硬编码拦截。**注意：`full` 仅表示跳过工具审批确认，不等同于安全沙箱**；实际文件系统、网络与进程隔离由外部运行环境（如容器、VM 或受限 OS 用户）负责。
* **会话持久化与管理**：所有会话以原子写入 + POSIX 文件锁持久化在数据目录中，支持 `--session` 续接、失败重试（`--retry`）、中断轮次恢复（`--continue` / `--terminate`），以及离线 `daphnis sessions [list] | show | delete` 管理命令。
* **上下文压缩与历史回查**：支持超窗自动压缩与摘要检查点，同时保留历史检索能力。
* **联网搜索与网页读取**：内置厂商原生联网搜索、Tavily 搜索与网页正文抓取能力。CLI v0.2.0 起新会话默认开启联网（支持 `--web` / `--no-web`），但**付费联网搜索不会自动静默授权**，必须显式传入 `--allow-paid-web`；恢复已有 `--session` 且未显式指定联网参数时沿用会话原设置。
* **按需扩展能力**：CLI v0.2.0 起默认开启 MCP 发现通道（保留 `--mcp` 兼容参数，支持 `--no-mcp` 关闭；启动连接失败会发出 `mcp.error` 并降级继续主任务，而 `mcp.json` 损坏或 `DAPHNIS_MCP_CONFIG` 导入失败会明确报错），提供离线 `daphnis skills` 与 `daphnis mcp` 管理命令（新添加项默认 `on_demand`，绝不覆盖已有 `disabled` 偏好）；长期记忆继续默认关闭（仅传 `--memory` 启用）。
* **稳定子进程协议**：默认输出 CLI Protocol v1（JSONL），stdout 与日志严格隔离，支持 `-o / --output-last-message` 原子写出脱敏回复，自动脱敏环境变量和凭据，退出码与最终状态严格一致。详见 [CLI Protocol v1 参考](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/cli-protocol-v1.md)。

---

## 源码开发与 Web 客户端

Web 客户端（前端 + 本地服务端 `daphnis-web`）不包含在 CLI 发行包中，需在源码仓库运行，并安装 Node.js 20.19+（20.x）或 22.12+：

```sh
git clone https://github.com/GilbertXD/Daphnis-Code.git
cd Daphnis-Code
uv sync --locked --extra web
cp .env.example .env
```

构建前端并启动本地 Web 服务（仅监听 `127.0.0.1`）：

```sh
npm --prefix web ci
npm --prefix web run build
uv run --locked --extra web daphnis-web --workspace .
```

源码环境测试与构建 CLI 发行包：

```sh
# 仅运行 Core / CLI 测试（无需 web extra）
uv run --locked python scripts/run_tests.py --suite core -v

# 运行全量测试（包含 Web）与代码检查
uv run --locked --extra web python -m unittest discover -s tests -v
uv run --locked --extra web ruff check --no-cache .

# 构建并校验纯 CLI 发行产物
python3 scripts/build_cli_dist.py
python3 scripts/verify_cli_dist.py
python3 scripts/verify_cli_install.py
```

---

## 文档索引

* [CLI Protocol v1 集成参考](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/cli-protocol-v1.md)
* [运行架构与事件](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/architecture.md)
* [公共 Operations 接口](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/operations.md)
* [工具、审批与 MCP](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/tools.md)
* [本地 Skills](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/skills.md)
* [上下文压缩与历史回查](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/context_compaction.md)
* [联网搜索、网页阅读与厂商计费](https://github.com/GilbertXD/Daphnis-Code/blob/main/docs/web-access.md)
