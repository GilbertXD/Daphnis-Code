# 联网搜索与网页阅读

在 Web 的「Options → 联网」中打开「联网搜索」。新会话默认关闭。开关随会话保存，页面显示当前模型对应的联网方式及状态说明。

原生联网与 Tavily 两条通道相互独立、不做降级切换：

| 方式 | 适用范围与行为 |
| --- | --- |
| Native | 模型本身声明支持原生联网，由模型服务端在同一次模型请求内执行。支持原生网页阅读时同时启用，否则在模型支持工具调用时提供本地 `web_fetch`。若不满足厂商原生条件（例如连接地址、插件开关、思考档位或付费授权），直接显示不可用原因，不会改走 Tavily。 |
| Tavily | 模型没有原生联网能力，且支持工具调用并配置了 `TAVILY_API_KEY`。`web_search` 请求 Tavily Search API，`web_fetch` 读取公开网页。未配置 `TAVILY_API_KEY` 时显示不可用。 |
| Disabled | 开关关闭，或当前模型不满足对应通道的启用条件。模型请求省略原生联网声明和本地联网能力。 |

切换模型或厂商后，下一轮按新模型的通道和配置重新判断。付费授权按厂商分别保存，切厂商后不丢失。

## 模型与连接

本表针对 Daphnis 当前使用的 Chat Completions。原生联网使用各自官方 HTTPS 模型连接，模型特定的协议和约束由模型适配层管理。

| 模型 | 联网通道 | 原生阅读链接 | 备注 |
| --- | --- | --- | --- |
| `deepseek-flash` | Native | 支持 | 与本地工具共用时需将思考档位设为默认 / `on` / `high` / `max`（`off`、`low` 不可用） |
| `mimo-v2.6-flash`、`mimo-v2.6-pro` | Native | 本地 `web_fetch` | 需在 MiMo 控制台开通联网插件、配置 `MIMO_NATIVE_WEB_SEARCH=1` 并在会话勾选付费授权 |
| `deepseek-v4-pro` 及其他无原生联网的模型 | Tavily | 本地 `web_fetch` | 需在 `.env` 配置 `TAVILY_API_KEY` |

[DeepSeek 联网工具](https://api-docs.deepseek.com/zh-cn/guides/web_tools/) · [MiMo 联网搜索](https://mimo.mi.com/docs/zh-CN/quick-start/usage-guide/text-generation/tool-calling/web-search) · [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search)

| 可选环境变量 | 用途 |
| --- | --- |
| `TAVILY_API_KEY` | 为没有原生联网能力的模型启用 Tavily 搜索。 |
| `MIMO_NATIVE_WEB_SEARCH=1` | 在 MiMo 厂商控制台开通联网服务插件后，声明该连接已启用插件。 |

DeepSeek 原生联网目前没有额外搜索和抓取费，模型 Token 仍正常计费。MiMo 原生联网插件按服务用量计费。Daphnis 分别统计模型 Token、已报告的搜索和读取次数。MiMo 的页面数作为返回页面数展示。厂商响应未提供可核对的实际账单金额时，额外费用展示为未知。

## 搜索能力与网页阅读

- `web_search(query, limit=5, time_range=..., topic=...)` 作为联网搜索能力提供，返回标题、原始 URL、摘要及可用的发布时间，最多 10 条。打开联网开关后直接执行，不再弹出工具审批确认；仍会阻止包含受保护凭据/密钥的查询。Tavily 模式下会在系统提示词中附带当前本地日期，并支持通过 `time_range`（`day`/`week`/`month`/`year`）和 `topic`（`general`/`news`）检索最新动态。
- `web_fetch(url, offset=0)` 返回网页标题、原始和最终 URL、Markdown 或文本、总字符数及分页提示。每次最多返回 20,000 个字符，按 `next_offset` 可以继续读后面的内容。支持公开静态 HTML、Markdown、纯文本和 JSON，继续走现有本地工具审批。依赖登录或动态渲染的页面可能无法读取。

网页抓取仅访问公网上 HTTP 或 HTTPS 的默认端口。每次连接和重定向都先检查 DNS 结果，再把连接固定到验证过的地址，保留原始 Host 和 TLS 主机名。抓取不携带模型密钥、登录凭据和代理环境变量，支持 `gzip`/`deflate` 流式解压，压缩前与解压后均限制在 2 MiB 以内，最多跟随四次重定向。查询结果和网页正文都以不可信数据处理。

每轮最多执行八次本地联网操作。Native 模式下，主模型请求始终带原生联网声明，包括本地工具执行后的后续请求。单次原生请求内部的实际操作数由厂商控制。中断的已发出调用按现有恢复语义记录结果未知。

`workspace_search` 只查本地工作区。原生搜索调用记录与引用随历史保存（单条原始上下文超过 256 KiB 时跳过原始状态持久化，仅保留来源和活动摘要）。适配层回传同协议的原始字段，也把实际返回的引用 URL 附到对应历史消息的请求副本，供后续追问核对。压缩历史后，模型仍可通过历史回查查看已记录的 `web_search` 与 `web_fetch` 结果。

## 代码结构

- `models/models.py` 声明各模型的原生搜索、读取与付费能力；`models/deepseek.py`、`models/mimo.py` 和 `models/web_compatibility.py` 封装厂商协议映射、可用性条件、流式事件、引用与同协议历史回传，不向主框架泄漏模型特定逻辑。
- `tools/web_search.py` 和 `tools/web_fetch.py` 负责 Tavily 搜索与网页正文提取。
- `web_access.py` 计算原生或 Tavily 计划；`app.py` 组装计划与联网系统提示词；`operations.py` 持久化联网开关及多厂商付费授权。
- `llm/client.py`、`response.py`、`usage.py` 和 Web 使用统一的联网事件、消息扩展和用量字段。TokenBudget 按实际发送的清洗后消息和原生工具定义估算输入。
