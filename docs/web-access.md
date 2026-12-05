# 联网搜索与网页阅读

在 Web 的「Options → 联网」中打开「联网搜索」。新会话默认关闭。开关随会话保存，页面显示当前模型对应的搜索方式。

| 搜索方式 | 选择条件与行为 |
| --- | --- |
| Native | 当前模型和连接支持原生搜索，由模型服务端在同一次模型请求内执行。支持原生网页阅读时同时启用，否则在模型支持普通工具调用时提供 `web_fetch`。 |
| Provider | 原生搜索不可用，当前厂商的独立搜索服务已配置并获得额外费用授权。`web_search` 请求该厂商的搜索 API，`web_fetch` 读取公开网页。 |
| Generic | 前两种方式均不可用，且模型支持普通工具调用。`web_search` 使用 DDGS，`web_fetch` 读取公开网页。 |
| Disabled | 开关关闭，或当前模型无法使用可用的联网方式。模型请求省略原生联网声明和本地联网工具。 |

每轮开始时按 Native → Provider → Generic 选择一次，后续主模型请求沿用该方式。失败返回原路由的错误。打开开关即允许可用的原生联网，收费服务仍须额外勾选该厂商的费用授权。`web_search`、`web_fetch` 继续走现有的本地工具审批。切换模型或厂商后，下一轮按新模型和服务配置重新判断。

## 模型与连接

本表针对 Daphnis 当前使用的 Chat Completions。原生和厂商独立 API 使用各自官方 HTTPS 模型连接。

| 模型 | 原生搜索 | 原生阅读链接 | 独立 Provider 搜索 |
| --- | --- | --- | --- |
| `deepseek-flash` | 支持。与客户端函数工具混合时需要开启思考 | 支持 | 支持，需显式启用及付费授权 |
| `deepseek-v4-pro` | 当前协议未确认支持 | 当前协议未确认支持 | 支持，需显式启用及付费授权 |
| `mimo-v2.6-flash`、`mimo-v2.6-pro` | 支持，可与普通函数工具声明在同一请求，需开通联网插件及付费授权 | 公共接口未确认支持单独声明网页阅读工具 | 未查到可验证的独立搜索 API |
| 其他支持普通工具调用的模型 | 按模型能力声明 | 按模型能力声明 | 无配置时使用 Generic |

DeepSeek 官方文档提供独立 Search 与 Fetch API。本实现使用 Search 作为 DeepSeek Provider 搜索后端。需要本地网页阅读时统一调用 `web_fetch`。DeepSeek 的 Responses API 网页搜索能力不会参与 Chat Completions 路由。官方联网工具文档和实际测试分别用于确认声明与混合调用条件。 [DeepSeek 联网工具](https://api-docs.deepseek.com/zh-cn/guides/web_tools/) · [DeepSeek 搜索与抓取](https://api-docs.deepseek.com/zh-cn/guides/search/) · [DeepSeek Responses API](https://api-docs.deepseek.com/guides/responses_api/) · [MiMo 联网搜索](https://mimo.mi.com/docs/zh-CN/quick-start/usage-guide/text-generation/tool-calling/web-search) · [MiMo Chat Completions](https://mimo.mi.com/docs/en-US/api/chat/openai-api)

| 可选环境变量 | 用途 |
| --- | --- |
| `DEEPSEEK_PROVIDER_WEB_SEARCH=1` | 启用 DeepSeek 独立 Search API。复用 DeepSeek 官方模型连接的 Key，且只对 DeepSeek 模型可用。 |
| `MIMO_NATIVE_WEB_SEARCH=1` | 在 MiMo 厂商控制台开通联网服务插件后，声明该连接已启用插件。 |
| `DAPHNIS_SEARCH_PROXY` | 为 DDGS 指定代理。未设时优先采用 `DDGS_PROXY`，其次采用系统或进程的 HTTPS 代理设置。 |

DeepSeek 原生联网目前没有额外搜索和抓取费，模型 Token 仍正常计费。DeepSeek 独立搜索按成功且返回结果的请求计费。MiMo 原生联网插件按服务用量计费。Daphnis 分别统计模型 Token、已报告的搜索和读取次数。MiMo 的页面数作为返回页面数展示。厂商响应未提供可核对的实际账单金额时，额外费用展示为未知。 [DeepSeek 计费](https://api-docs.deepseek.com/zh-cn/guides/search/#计费) · [MiMo 计费](https://mimo.mi.com/docs/en-US/price/pay-as-you-go)

## 本地工具

- `web_search(query, limit=5)` 返回标题、原始 URL 和摘要，最多 10 条。同一回合只提供当前路由的搜索入口。DDGS 在工作线程查询公共搜索引擎，返回空集合时可以换关键词。代理故障、限流和超时会以工具错误返回。
- `web_fetch(url, offset=0)` 返回网页标题、原始和最终 URL、Markdown、总字符数及分页提示。每次最多返回 20,000 个字符，按 `next_offset` 可以继续读后面的内容。支持公开静态 HTML、Markdown 和纯文本。依赖登录或动态渲染的页面可能无法读取。

所有本地联网调用沿用工具审批。网页抓取仅访问公网上 HTTP 或 HTTPS 的默认端口。每次连接和重定向都先检查 DNS 结果，再把连接固定到验证过的地址，保留原始 Host 和 TLS 主机名。抓取不携带模型密钥、登录凭据和代理环境变量。最多读取 2 MiB，跟随四次重定向。查询结果和网页正文都以不可信数据处理。

每轮最多执行八次本地联网操作。Native 模式下，主模型请求始终带原生联网声明，包括本地工具执行后的后续请求。单次原生请求内部的实际操作数由厂商控制。DDGS 超时或用户停止时，其迟到结果不提交，正在执行的同步工作仍占用线程配额，直到实际结束。中断的已发出调用按现有恢复语义记录结果未知。

`workspace_search` 只查本地工作区。打开旧会话时，原来的「自动联网」和「通用搜索」设置都恢复为开关开启，由当前模型自动选路。既有工作区工具记录保留调用 ID、参数和结果，并显示为 `workspace_search`。原生搜索调用记录与引用随历史保存。适配层回传同协议的原始字段，也把实际返回的引用 URL 附到对应历史消息的请求副本，供后续追问核对。这样切换模型后仍可看到原始来源。

## 代码结构

- `models/models.py` 声明各模型的搜索、读取、收费能力。兼容层处理工具声明、流式事件、引用、厂商用量及同协议历史回传。
- `models/deepseek_search.py` 执行 DeepSeek 独立 Search API。`tools/web_search.py` 和 `tools/web_fetch.py` 负责 DDGS 与网页正文提取。
- `web_access.py` 计算搜索计划。Application 在回合开始时应用该计划，Tool Executor 提供对应的本地工具。Operations 持久化联网开关及付费授权。
- `llm/client.py`、`response.py`、`usage.py` 和 Web 使用统一的联网事件、消息扩展和用量字段。厂商的有状态字段仅在同一适配协议下回传。
- `session.py` 和 `history.py` 保存会话开关和授权。`tool_state.py` 保存未完成联网调用的执行范围，防止恢复时将待执行查询发给别的服务。
- `config.py` 读取服务开关。`web/server.py`、`web/bridge.py` 及现有前端设置、会话和调试组件提供操作、来源和状态。测试覆盖策略、协议、权限、历史恢复、安全读取和并发。


## 联网实测

2026-12-05 使用 DeepSeek 的真实 Chat Completions 接口和临时工作区复测。Native 请求声明 `deepseek_web_search`、`deepseek_read_url`、`read_file`、`workspace_search`，思考档位为 `high`。本地工具完成后的请求带同样的声明。多轮及重开 Application 后，已保存的 `server_tool_calls` 与后续请求对应字段的摘要一致，SSE 拼接的步骤推理已经拆开。切到 DeepSeek V4 Pro 后声明本地 `web_search`、`web_fetch`，恢复到 DeepSeek Flash 并关闭联网后只声明工作区工具。

| 场景 | 模型请求数 | 搜索 / 阅读 | 输入 / 输出 Token | 脱敏结果摘录 |
| --- | ---: | ---: | ---: | --- |
| 查 MiniMax | 1 | 6 / 0 | 36,750 / 606 | 返回 MiniMax M4 与官方博客。 [MiniMax M4](https://www.minimax.io/blog/m4) |
| 同会话查阶跃星辰 | 1 | 5 / 0 | 24,655 / 734 | 返回 Step 5 与开放平台文档。 [Step 5 文档](https://platform.stepfun.ai/docs/en/guides/models/step-5) |
| 追问前一轮结果 | 1 | 0 / 0 | 2,311 / 278 | 重放同一段真实搜索历史后沿用 Step 5 来源，标记发布日期待核对。 |
| 同轮联网与本地工具 | 2 | 1 / 0 | 10,140 / 569 | 引用 DeepSeek 官方文档，并返回 `read_file` 读到的临时文件标记。 |
| 重开后继续联网 | 1 | 0 / 1 | 10,607 / 517 | 服务端读取 MiniMax 官方页面并给出原标题。该样本未正确复述先前的 Step 5 结果。 |
| 切模型后调用 DDGS | 2 | 0 / 0 | 5,087 / 79 | V4 Pro 调用 `web_search`，得到 `search_timeout`。仍沿用 Generic，未调用其他搜索服务。 |
| 用 Generic 阅读 | 2 | 0 / 1 | 6,555 / 77 | V4 Pro 经 `web_fetch` 取得 DeepSeek 官网 Markdown，引用 “Your First API Call”。 |
| 关闭联网 | 1 | 0 / 0 | 3,678 / 2 | 请求中只保留工作区工具，回复“完成”。 |

表中数值是各场景的真实样本。重复试验里，即使工具声明、来源和原始历史均正确回传，DeepSeek Flash 仍有时调用本地工具查公开信息，或错误否认联网能力及先前搜索活动。这部分行为验收未通过。DeepSeek 文档说明，由深度搜索得到的页面与搜索结果通常不会自动进入后续轮的模型上下文，直接读链接才会用签名恢复页面。服务端是否发起搜索由模型决定。 [DeepSeek 多轮联网协议](https://api-docs.deepseek.com/guides/web_tools/#multi-turn-conversations) · [DeepSeek 工具声明](https://api-docs.deepseek.com/guides/web_tools/#declare-the-tools)

DDGS 采用现有 HTTPS 代理和临时直连分别测试，两者均超时。空结果、限流和取消有自动化回归。DeepSeek 独立 Search API 的成功及错误使用测试替身验证，实测未启用付费授权。MiMo 密钥过期，本轮沿用测试替身验证协议。
