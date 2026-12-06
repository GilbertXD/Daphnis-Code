# Daphnis CLI Protocol v1

本文档面向通过子进程调用 `daphnis` 的脚本、编排器和其他 Agent，定义命令行接口、输出信封、事件流、恢复机制与退出码契约。

## 1. 命令概览

### 辅助命令（人类可读纯文本）

| 命令 | 说明 | 输出 | 退出码 |
| --- | --- | --- | --- |
| `daphnis --help` / `daphnis -h` | 显示顶层帮助 | 纯文本到 `stdout` | `0` |
| `daphnis <subcommand> --help` | 显示子命令帮助 | 纯文本到 `stdout` | `0` |
| `daphnis --version` / `daphnis -V` | 显示版本号（如 `daphnis 0.1.0`） | 纯文本到 `stdout` | `0` |

### 协议命令

#### `daphnis run`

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
| `--approval-mode {ask,auto,full}` | 工具权限模式，默认 `auto`；非交互模式下需审批的操作直接拒绝 |
| `--timeout SECONDS` | 本轮超时时间（正有限浮点数），超时返回退出码 `124` |
| `--mcp` | 启用数据目录中的 MCP 服务（默认关闭） |
| `--memory` | 启用长期记忆管理（默认关闭） |
| `--no-deltas` | 省略 `model.delta` 事件（仅适用于 `--output jsonl`） |
| `--output {jsonl,json,text}` | 输出格式，默认 `jsonl` |

#### `daphnis sessions`

列出当前数据目录中已保存的会话及损坏文件扫描结果：

```sh
daphnis sessions [--output {jsonl,json,text}]
```

---

## 2. 流隔离与输出模式

* **`stdout` 协议隔离**：`daphnis` 启动时将 Python `sys.stdout` 与标准 `logging` 重定向到 `stderr`，确保第三方库或诊断日志不会污染 `stdout`。
* **`--output jsonl`（默认）**：每行一条 ASCII 编码的 JSON 信封（`\n` 分隔），实时刷新。`run` 成功启动后会依次输出 `cli.started`、运行事件流，以及最后一条 `cli.result`。参数或启动前校验失败时，仅输出一条 `cli.result`。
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
* `session_id` (`string | null`)：会话 ID；启动前失败或 `sessions` 命令为 `null`。
* `turn_id` (`string | null`)：轮次 ID；无活跃轮次时为 `null`。
* `data` (`object`)：事件载荷。

### `cli.started`

`run` 完成环境加载、会话打开和事件订阅后发送，保证出现在该轮所有运行事件之前：

```json
{
  "protocol_version": "1",
  "daphnis_version": "0.1.0",
  "workspace": "/abs/path/to/workspace",
  "data_dir": "/abs/path/to/.daphnis",
  "provider": "mimo",
  "model_id": "mimo-v2.6-flash",
  "resumed": false,
  "action": "run",
  "approval_mode": "auto",
  "mcp_enabled": false,
  "memory_enabled": false
}
```

### `cli.result`

`run` 和 `sessions` 结束时始终作为最后一条记录输出（写入管道已断开的情况除外）：

```json
{
  "protocol_version": "1",
  "daphnis_version": "0.1.0",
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

* `sessions` 命令会在 `cli.result.data` 中额外附加 `sessions`（会话摘要列表）与 `issues`（读取失败的文件名与异常类型列表）。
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
| `0` | 轮次成功完成（`COMPLETED` / `TERMINATED`）或 `sessions` 成功 |
| `1` | 运行期失败（模型错误、MCP 启动失败、stdout 写入失败或未预期异常） |
| `2` | 参数错误、配置缺失/无效、恢复动作与当前会话状态不匹配 |
| `3` | 达到单轮请求上限（`PAUSED_LIMIT`），可通过 `--continue` 或 `--terminate` 恢复 |
| `4` | 会话被其他进程锁定（`SessionBusyError`）或发生并发写入冲突（`SessionConflictError`） |
| `124` | 触发 `--timeout` 超时并已取消清理 |
| `130` | 收到 `SIGINT` 并已取消清理 |
| `143` | 收到 `SIGTERM` 并已取消清理 |

---

## 5. 并发、信号与安全约定

* **多进程隔离**：
  * 可为不同调用方设置独立的 `DAPHNIS_HOME` 目录；设置 `DAPHNIS_HOME` 后不会读取工作区 `.env`。
  * 同一会话文件使用 POSIX `flock` 排他锁保护；并发访问同一 `session_id` 时后发进程立即返回退出码 `4`。
* **优雅取消**：收到 `SIGINT`/`SIGTERM` 或触发 `--timeout` 时，进程会取消当前模型流、落盘已统计的 token 用量和恢复状态、关闭 MCP 子进程与 HTTP 客户端，然后输出 `cli.result`。
* **凭据脱敏**：匹配敏感命名规则的环境变量（`API_KEY`、`TOKEN`、`SECRET`、`PASSWORD` 等）及已启用 MCP 服务的凭据变量会自动替换为 `[REDACTED]`，包括跨 SSE 分片和 JSON 字符串转义边界。

---

## 6. 子进程集成示例（Python）

```python
import json
import os
import subprocess

env = {**os.environ, "DAPHNIS_HOME": "/tmp/agent-daphnis-home"}
proc = subprocess.run(
    ["daphnis", "run", "--workspace", "/path/to/repo", "--no-deltas", "检查测试状态"],
    env=env,
    text=True,
    capture_output=True,
    check=False,
)
events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
result = events[-1]["data"]
assert result["exit_code"] == proc.returncode
print(result["status"], result["output_text"])
```
