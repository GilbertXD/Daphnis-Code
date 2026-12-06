# Daphnis CLI Protocol v1

本文档面向通过子进程调用 `daphnis` 的脚本、CSM 等 Agent 编排框架和其他 Agent，定义命令行接口、输出信封、事件流、恢复机制与退出码契约。

> **v0.2.0 默认行为变化（保持 Protocol v1 已有字段与退出码 100% 向后兼容）**：
> * `daphnis run` 的 `--approval-mode` 默认值由 `auto` 升级为 `full`（仍支持显式传入 `ask` / `auto` / `full`）。**`full` 不等同于安全沙箱**，详见第 5 节权限边界说明。
> * `daphnis run` 新会话默认开启联网（`--web` / `--no-web`），但付费联网需显式传入 `--allow-paid-web` 单独授权（绝不静默授予）；恢复 `--session` 且未传联网参数时沿用该会话已保存设置。
> * `daphnis run` 默认开启 MCP 发现通道（保留 `--mcp` 兼容参数，新增 `--no-mcp` 关闭）；`always` 服务启动连接失败时发出 `mcp.error` 并降级继续主任务，但 `mcp.json` 损坏或 `DAPHNIS_MCP_CONFIG` 导入失败仍明确报错。
> * 新增 `-o` / `--output-last-message <PATH>` 原子写出脱敏后的最终回复；`cli.started` 增量补充 `web_enabled`、`web_mode`、`web_paid` 字段。
> * 新增离线管理命令 `daphnis sessions [list] | show | delete`、`daphnis skills ...`、`daphnis mcp ...`（无需配置模型 API Key），新添加的 Skills / MCP 默认设为 `on_demand`，绝不覆盖已有 `disabled` 偏好。
> * 长期记忆继续默认关闭（仅传 `--memory` 启用）。

---

## 1. 命令概览

### 辅助命令（人类可读纯文本）

| 命令 | 说明 | 输出 | 退出码 |
| --- | --- | --- | --- |
| `daphnis --help` / `daphnis -h` | 显示顶层帮助 | 纯文本到 `stdout` | `0` |
| `daphnis <subcommand> --help` | 显示子命令帮助 | 纯文本到 `stdout` | `0` |
| `daphnis --version` / `daphnis -V` | 显示版本号（如 `daphnis 0.2.0`） | 纯文本到 `stdout` | `0` |

### 执行命令：`daphnis run`

执行一轮对话或恢复一个已保存的会话：

```sh
daphnis run [OPTIONS] [prompt]
```

* 提示词来源：位置参数 `prompt`；传入 `-` 或省略参数且 `stdin` 非 TTY 时，从 `stdin` 读取。
* 恢复动作（`--retry` / `--continue` / `--terminate`）不接受新提示词，且必须与 `--session` 搭配。

| 参数 | 说明 |
| --- | --- |
| `--workspace PATH` | 新会话使用的工作区目录（默认当前工作目录；与 `--session` 互斥） |
| `--session SESSION_ID` | 恢复已有会话，工作区沿用该会话保存的目录（与 `--workspace` 互斥） |
| `--retry` | 重试上次失败的用户消息 |
| `--continue` | 继续上次中断的工具轮次 |
| `--terminate` | 终止上次中断的工具轮次 |
| `--recovery-key KEY` | 校验恢复目标是否与预期 `recovery.key` 一致（须搭配恢复动作） |
| `--provider PROVIDER` | 覆盖本轮模型厂商（`mimo` 或 `deepseek`） |
| `--model MODEL_ID` | 覆盖本轮模型 ID |
| `--thinking MODE` | 设置思考档位（依所选模型支持范围而定） |
| `--system TEXT` | 覆盖会话系统提示词 |
| `--approval-mode {ask,auto,full}` | 工具权限模式，**v0.2.0 起默认 `full`**（非交互模式下需审批的操作直接拒绝；`full` 不是安全沙箱） |
| `--timeout SECONDS` | 本轮超时时间（正有限浮点数），超时返回退出码 `124` |
| `--web` / `--no-web` | 开启或关闭联网；新会话默认开启，恢复 `--session` 未指定时沿用会话原设置 |
| `--allow-paid-web` / `--no-allow-paid-web` | 显式授予或撤销当前厂商的付费原生联网授权；新会话默认关闭，不得与 `--no-web` 同时传入 |
| `--mcp` / `--no-mcp` | 开启或关闭 MCP 发现通道（默认开启；`--mcp` 为兼容无害参数，`--no-mcp` 完全关闭） |
| `--memory` | 启用长期记忆管理（默认关闭） |
| `-o PATH`, `--output-last-message PATH` | 仅当 `exit_code == 0` 时，将脱敏后的最终回复原子写入 `PATH`（必要时自动创建父目录） |
| `--no-deltas` | 省略 `model.delta` 事件（仅适用于 `--output jsonl`） |
| `--output {jsonl,json,text}` | 输出格式，默认 `jsonl` |

### 离线管理命令（无需配置模型 API Key）

以下管理命令直接复用 `History` / `SkillStore` / `MCPStore` 接口及原有 POSIX 文件锁保护，不直接读写持久化文件，且统一支持 `--output {jsonl,json,text}`（`jsonl` 与 `json` 均输出单条 `cli.result` 信封）。

#### `daphnis sessions`

```sh
daphnis sessions [list] [--output {jsonl,json,text}]
daphnis sessions show <SESSION_ID> [--output {jsonl,json,text}]
daphnis sessions delete <SESSION_ID> [--output {jsonl,json,text}]
```

* 裸跑 `daphnis sessions` 与 `daphnis sessions list` 等价，保持 v0.1.0 完全兼容。
* `sessions show <id>` 返回脱敏且过滤内部字段（`web_context`、附件工具详情）后的会话元数据与消息快照。
* `sessions delete <id>` 通过 `History.delete` 获取 `SessionLease` 排他锁并校验版本后删除会话及附件快照；若会话正在运行，返回退出码 `4`。

#### `daphnis skills`

```sh
daphnis skills list [--workspace PATH] [--output {jsonl,json,text}]
daphnis skills add <PATH> [--scope {global,project}] [--state {on_demand,always,disabled}] [--workspace PATH] [--output {jsonl,json,text}]
daphnis skills set <SKILL_ID> <on_demand|always|disabled> [--workspace PATH] [--output {jsonl,json,text}]
daphnis skills remove <SKILL_ID> [--workspace PATH] [--output {jsonl,json,text}]
```

* `skills add` 默认 `--scope global`、`--state on_demand`（启动不注入正文，对模型可见并由模型通过 `read_skill` 按需读取）。
* 不会修改其他已有 Skills（包括 Web 用户显式设为 `disabled` 的条目）的状态。

#### `daphnis mcp`

```sh
daphnis mcp list [--all] [--workspace PATH] [--output {jsonl,json,text}]
daphnis mcp add <NAME> [TRANSPORT_OPTIONS] [--scope {global,project}] [--state {on_demand,always,disabled}] [--description TEXT] [--workspace PATH] [--output {jsonl,json,text}]
daphnis mcp set <SERVER_ID> <on_demand|always|disabled> [--workspace PATH] [--output {jsonl,json,text}]
daphnis mcp remove <SERVER_ID> [--workspace PATH] [--output {jsonl,json,text}]
daphnis mcp import <PATH> [--scope {global,project}] [--state {on_demand,always,disabled}] [--workspace PATH] [--output {jsonl,json,text}]
```

* `mcp add` 支持两类传输配置（默认 `--scope global`、`--state on_demand`）：
  * `stdio`：`--command CMD [--arg ARG ...] [--cwd DIR] [--env CHILD=LOCAL ...]`，或通过 `-- CMD [ARG ...]` 传入命令与参数。
  * `streamable_http`：`--url URL [--auth-env LOCAL_ENV_VAR]`（禁止 URL 查询参数与明文凭据，凭据仅通过环境变量名引用）。
* `mcp import <PATH>` 从标准 `{"servers": {...}}` JSON 文件批量导入，默认 `--state on_demand`；若目标作用域已存在同名服务则原子拒绝，绝不覆盖已有配置或 `disabled` 状态。
* 所有写操作均持有 `mcp.lock`（`SessionLease`），并发冲突返回退出码 `4`。

---

## 2. 流隔离与输出模式

* **`stdout` 协议隔离**：`daphnis` 启动时将 Python `sys.stdout` 与标准 `logging` 重定向到 `stderr`，确保第三方库或诊断日志不会污染 `stdout`。
* **`--output jsonl`（默认）**：每行一条 ASCII 编码的 JSON 信封（`\n` 分隔），实时刷新。`run` 成功启动后会依次输出 `cli.started`、运行事件流（含启动期缓冲的 `mcp.tools_changed` / `mcp.error`），以及最后一条 `cli.result`。参数或启动前校验失败时，仅输出一条 `cli.result`。
* **`--output json`**：仅向 `stdout` 输出最后一条 `cli.result` JSON 对象（一行）。
* **`--output text`**：成功（`exit_code == 0`）时将 `output_text` 原样写入 `stdout`；失败时将错误信息写入 `stderr`，`stdout` 为空。

---

## 3. 事件信封格式（JSONL / JSON）

每一条输出记录均具备统一的 5 字段结构：

```json
{
  "type": "cli.result",
  "ts": "2026-12-06T06:00:00.000000+00:00",
  "session_id": "a1b2c3d4e5f6...",
  "turn_id": "t123...",
  "data": {}
}
```

* `type` (`string`)：事件类型。
* `ts` (`string`)：UTC ISO-8601 时间戳。
* `session_id` (`string | null`)：会话 ID；启动前失败或离线管理命令为 `null`。
* `turn_id` (`string | null`)：轮次 ID；无活跃轮次时为 `null`。
* `data` (`object`)：事件载荷。

### `cli.started`

`run` 完成环境加载、会话打开、设置应用与事件订阅后发送，保证出现在该轮所有运行事件之前：

```json
{
  "protocol_version": "1",
  "daphnis_version": "0.2.0",
  "workspace": "/abs/path/to/workspace",
  "data_dir": "/abs/path/to/.daphnis",
  "provider": "mimo",
  "model_id": "mimo-v2.6-flash",
  "resumed": false,
  "action": "run",
  "approval_mode": "full",
  "mcp_enabled": true,
  "memory_enabled": false,
  "web_enabled": true,
  "web_mode": "disabled",
  "web_paid": false
}
```

* v0.2.0 增量新增字段（所有 v0.1.0 原有字段名称与语义保持不变）：
  * `web_enabled` (`boolean`)：当前会话是否开启联网开关。
  * `web_mode` (`"disabled" | "native" | "tavily"`)：本轮实际生效的联网通道（当模型需要付费原生搜索但 `web_paid` 为 `false`，或未配置 `TAVILY_API_KEY` 时，即使 `web_enabled` 为 `true`，`web_mode` 仍为 `"disabled"`）。
  * `web_paid` (`boolean`)：当前模型厂商是否已获显式付费联网授权。

### `cli.result`

`run` 及各管理命令结束时始终作为最后一条记录输出（写入管道已断开的情况除外）：

```json
{
  "protocol_version": "1",
  "daphnis_version": "0.2.0",
  "status": "COMPLETED",
  "exit_code": 0,
  "output_text": "最终回复文本",
  "error": null,
  "notice": null,
  "usage": {
    "prompt_tokens": 120,
    "completion_tokens": 45,
    "total_tokens": 165
  },
  "recovery": null,
  "model_requests": 1,
  "primary_requests": 1,
  "maintenance_requests": 0,
  "tool_calls": 0,
  "external_side_effects_possible": false
}
```

* 各管理命令在 `cli.result.data` 中额外附加结构化字段：
  * `sessions [list]`：`sessions`、`issues`
  * `sessions show`：`session`
  * `sessions delete`：`deleted_session_id`
  * `skills list`：`workspace`、`skills`
  * `skills add` / `set`：`workspace`、`skill`
  * `skills remove`：`workspace`、`removed_skill_id`
  * `mcp list`：`workspace`、`servers`
  * `mcp add` / `set`：`workspace`、`server`
  * `mcp remove`：`workspace`、`removed_server_id`
  * `mcp import`：`workspace`、`imported`
* `usage` 非 `null` 时为 `UsageTotals` 对象，包含 `prompt_tokens`、`completion_tokens`、`total_tokens`、`requests`、`reported_requests`、`unrecorded`、缓存及联网统计字段。
* `recovery` 非 `null` 时包含 `kind`（`FAILED_USER` 或 `INTERRUPTED_TURN`）、`message_index` 与 `key`（可直接传给 `--recovery-key`）。
* `status` 常见取值：`COMPLETED`、`TERMINATED`、`PAUSED_LIMIT`、`CANCELLED`、`FAILED`。

### 运行事件类型（`--output jsonl`）

`turn.started`、`turn.finished`、`model.started`、`model.request`、`model.delta`、`model.usage`、`model.finished`、`model.response_error`、`tool.started`、`tool.approval_requested`、`tool.question_requested`、`tool.blocked`、`tool.executing`、`tool.finished`、`context.budget`、`context.overflow`、`compaction.candidate`、`compaction.started`、`compaction.finished`、`compaction.committed`、`compaction.discarded`、`mcp.error`、`mcp.tools_changed`、`web.activity`、`attachments.committed`、`prompt.committed`。

---

## 4. 退出码

进程退出码与 `cli.result.data.exit_code` 保持严格一致：

| 退出码 | 含义 |
| --- | --- |
| `0` | 轮次成功完成（`COMPLETED` / `TERMINATED`）或管理命令成功 |
| `1` | 运行期失败（模型错误、MCP 配置文件损坏或 `DAPHNIS_MCP_CONFIG` 导入失败、`-o` 写入失败、stdout 写入失败或未预期异常） |
| `2` | 参数错误、配置缺失/无效、目标资源不存在/冲突、恢复动作与当前会话状态不匹配 |
| `3` | 达到单轮请求上限（`PAUSED_LIMIT`），可通过 `--continue` 或 `--terminate` 恢复 |
| `4` | 会话或 MCP 配置被其他进程锁定（`SessionBusyError`）或发生并发写入冲突（`SessionConflictError`） |
| `124` | 触发 `--timeout` 超时并已取消清理 |
| `130` | 收到 `SIGINT` 并已取消清理 |
| `143` | 收到 `SIGTERM` 并已取消清理 |

---

## 5. 并发、信号与安全边界

* **`FULL` 权限边界（重要）**：
  * CLI v0.2.0 默认使用 `--approval-mode full`，以支持无人工值守的自主执行（如 CSM 等编排器调度）。
  * **`full` 模式不等同于安全沙箱**。它仅跳过逐次工具审批确认，并允许读取工作区内的 `.env` 等文件、执行受支持的本地开发命令及已启用的 MCP 工具；高危命令硬编码拦截与内置文件工具的工作区写入边界仍生效，但已启动的子进程或 MCP Server 仍以当前操作系统用户权限运行。
  * **实际文件系统、网络与进程隔离必须由外部运行环境负责**（例如 Docker/OCI 容器、独立虚拟机、只读挂载或受限 OS 账号）。如在非隔离宿主机上希望限制自动执行，请显式传入 `--approval-mode auto` 或 `--approval-mode ask`。
* **MCP 容错与配置校验分离**：
  * 启动时 `always` MCP 服务连接失败不会中断主任务，而是发出 `mcp.error` 事件并降级继续（模型仍可在需要时尝试 `activate_mcp` 或使用其他工具）。
  * `mcp.json` 损坏/格式无效或 `DAPHNIS_MCP_CONFIG` 导入失败属于配置错误，会立即失败并明确报告（退出码 `1`），绝不静默吞掉；传入 `--no-mcp` 可完全跳过 MCP 配置加载。
  * 已有 Skills 与 MCP 的显式 `disabled` 状态在运行与管理命令中均严格保留。
* **多进程隔离**：
  * 可为不同调用方设置独立的 `DAPHNIS_HOME` 目录；设置 `DAPHNIS_HOME` 后不会读取工作区 `.env`。
  * 同一会话文件与 `mcp.json` 使用 POSIX `flock` 排他锁保护；并发访问时后发进程立即返回退出码 `4`。
* **优雅取消**：收到 `SIGINT`/`SIGTERM` 或触发 `--timeout` 时，进程会取消当前模型流、落盘已统计的 token 用量和恢复状态、关闭 MCP 子进程与 HTTP 客户端，然后输出 `cli.result`（不会覆盖 `-o` 目标文件）。
* **凭据脱敏**：匹配敏感命名规则的环境变量（`API_KEY`、`TOKEN`、`SECRET`、`PASSWORD` 等）及已启用 MCP 服务的凭据变量会自动替换为 `[REDACTED]`，覆盖事件流、`cli.result`、`-o` 输出文件以及跨 SSE 分片和 JSON 字符串转义边界。

---

## 6. 子进程集成示例（Python）

```python
import json
import os
import subprocess
from pathlib import Path

env = {**os.environ, "DAPHNIS_HOME": "/tmp/agent-daphnis-home"}
last_message = Path("/tmp/agent-last-message.txt")
proc = subprocess.run(
    [
        "daphnis", "run",
        "--workspace", "/path/to/repo",
        "--no-deltas",
        "-o", str(last_message),
        "检查测试状态",
    ],
    env=env,
    text=True,
    capture_output=True,
    check=False,
)
events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
result = events[-1]["data"]
assert result["exit_code"] == proc.returncode
if proc.returncode == 0:
    print(result["status"], last_message.read_text(encoding="utf-8"))
```
