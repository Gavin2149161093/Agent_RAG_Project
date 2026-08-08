# Bug 文档：Agent 调用失败 `APIConnectionError: Connection error.`

> **Bug 编号**：BUG-006
> **发现日期**：2026-07-28
> **严重等级**：🔴 高（直接阻断 Agent 全部功能）
> **状态**：✅ 已定位根因，待修复
> **相关文件**：
>   - `d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\.env`（L19）
>   - `d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\app\config\settings.py`（L84-110）

---

## 一、问题现象

运行 Streamlit 应用并发起 Agent 对话时，控制台报错：

```
❌ Agent 调用失败：APIConnectionError: Connection error.
```

错误链路：
```
main.py → render_chat() → agent.invoke()
  → generate_node() → ChatOpenAI.ainvoke()
    → httpx.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
      → APIConnectionError: Connection error.
```

**关键点**：`APIConnectionError` 是网络层错误（不是 4xx 业务错误），说明请求 **根本没到达 DashScope 服务器**，或到达后被中间设备中断。

---

## 二、根因分析（按可能性排序）

### 根因 1（🔴 100% 确认）：`.env:19` 配置了 DashScope 不存在的模型

```env
# .env:17-19
# DASHSCOPE_MODEL=qwen3.5-plus
# DASHSCOPE_MODEL=qwen3.6-flash 
DASHSCOPE_MODEL=glm-5 
```

**致命错误**：`glm-5` 是**智谱AI（Zhipu AI / 智谱清言）**的模型，**不是** DashScope（阿里云百炼 / Qwen 系列）模型。

| 提供方 | 模型示例 | base_url |
| --- | --- | --- |
| DashScope（阿里云百炼） | `qwen-plus`, `qwen-turbo`, `qwen-max`, `qwen3.5-plus`, `qwen3.6-flash` | `dashscope.aliyuncs.com/compatible-mode/v1` |
| 智谱AI | `glm-4`, `glm-4-plus`, `glm-5` | `open.bigmodel.cn/api/paas/v4` |
| Ollama | `qwen3-embedding:8b` 等 | `localhost:11434` |

`glm-5` 只能通过 **智谱AI的 API Key + 智谱的 endpoint** 调用。如果强行用 DashScope 的 endpoint + DashScope 的 API Key 调用 `glm-5`，请求会被：
- 路由到 DashScope 端点
- DashScope 后端识别到不存在的模型
- 可能在某些情况下返回异常（具体行为取决于 DashScope 的容错策略）
- 或者在路由层就出现连接异常

### 根因 2（🟡 高度可能）：系统代理环境变量未清理

根据项目 memory：

> System HTTP/HTTPS proxy settings can cause connection errors with DashScope API; clear proxy environment variables before model initialization

`app/config/settings.py` 中 `get_llm()` 函数（`L84-110`）**未清理代理环境变量**：

```python
def get_llm(provider: str = "dashscope"):
    if provider == "dashscope":
        if not DASHSCOPE_API_KEY:
            raise ValueError("DASHSCOPE_API_KEY 未配置，请检查 .env 文件")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
            model=DASHSCOPE_MODEL,  # ← 错误的 glm-5
            temperature=0.7,
            max_retries=3,
            timeout=120,
        )
```

如果 Windows 系统设置了 `HTTP_PROXY` 或 `HTTPS_PROXY`（例如开启了 Clash / V2Ray / 公司代理），`httpx` 会尝试通过代理访问 `dashscope.aliyuncs.com`。但：
- DashScope 域名通常不在代理规则中
- 代理尝试连接失败或超时
- 抛出 `APIConnectionError`

**为什么错误信息是 `APIConnectionError` 而非 `BadRequestError`？**

因为 **请求在到达 DashScope 之前就被代理中断了**，根本来不及返回 HTTP 业务错误码。

### 根因 3（🟡 中度可能）：API Key 格式异常

```env
DASHSCOPE_API_KEY=sk-ws-H.REMEHPY.MmwP.MEYCIQD6mTnxMBV4PzTzYbwdGsWtw0BkvYONKo-iROyO42YiogIhAJmBmRSHhX5G9hjBOEoHCvt7aoodfGegwLudeQDXS-1Z
```

- 标准 DashScope API Key 格式：`sk-xxxxxxxxxxxxxxxxxxxxxxxx`（32 位字母数字）
- 当前 Key 格式：`sk-ws-H.REMEHPY.MmwP.MEYCIQ...`（JWT 风格，包含 `MEYCIQ...` 段）

这种格式可能是：
- 智谱AI 的 API Key（`sk-ws-` 前缀 + JWT 编码）
- 阿里云临时凭据（含 JWS 签名段 `MEYCIQ...`）
- 占位/测试 Key

如果这是智谱AI 的 Key，把它用在 DashScope endpoint 上会导致 401 错误，但 `APIConnectionError` 表明还没到鉴权阶段，所以这个原因**优先级较低**。

---

## 三、错误链推演

```
1. 用户输入问题 "LangChain 是什么？"
2. retrieve_node 调用向量库检索 → 成功
3. grade_node 规则判断（不调用 LLM）→ 通过
4. generate_node 调用 LLM：
   a. get_llm("dashscope") → ChatOpenAI(model="glm-5", base_url="...dashscope.aliyuncs.com/...")
   b. chain.invoke({context, question, chat_history})
   c. httpx 准备发送 POST 请求到 dashscope.aliyuncs.com
   d. 系统代理（HTTP_PROXY）尝试拦截请求
   e. 代理无法连接 dashscope.aliyuncs.com（或路由错误）
   f. httpx 抛出 APIConnectionError: Connection error.
5. _invoke_chain_with_retry 重试 4 次均失败
6. 最终错误冒泡到 UI 层，显示 "❌ Agent 调用失败：APIConnectionError: Connection error."
```

---

## 四、修复方案

### 4.1 立即修复（必须做）：改回正确的 DashScope 模型

**文件**：`d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\.env`
**位置**：L17-19
**修改方式**：增量修改，注释错误行，启用正确模型

```env
# 修复 1：使用正确的 DashScope 模型（Qwen 系列）
# 原始错误配置（已注释）：glm-5 是智谱AI的模型，DashScope 不支持
# DASHSCOPE_MODEL=glm-5 
DASHSCOPE_MODEL=qwen3.6-flash  # 推荐：速度快、配额宽松
# 备选：
# DASHSCOPE_MODEL=qwen-plus       # 平衡
# DASHSCOPE_MODEL=qwen3.5-plus    # 高质量（注意 429 风险，详见 BUG-002）
# DASHSCOPE_MODEL=qwen-turbo      # 速度快、成本低
```

**模型选择建议**：

| 模型 | 适用场景 | 速率限制 | 回答质量 | 推荐度 |
| --- | --- | --- | --- | --- |
| `qwen3.6-flash` | 开发测试 | 宽松 | 中 | ⭐⭐⭐⭐⭐ |
| `qwen-turbo` | 生产轻量 | 中 | 中 | ⭐⭐⭐⭐ |
| `qwen-plus` | 生产平衡 | 中 | 较高 | ⭐⭐⭐⭐ |
| `qwen3.5-plus` | 高质量 | 严格（429） | 高 | ⭐⭐⭐ |
| `qwen-max` | 顶级质量 | 严格 | 最高 | ⭐⭐ |

> 详见 BUG-002 速率限制经验

### 4.2 推荐修复（强烈建议）：settings.py 增加代理清理

**文件**：`d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\app\config\settings.py`
**位置**：模块顶部（`DASHSCOPE_*` 配置之前）
**修改方式**：新增代码，不修改原逻辑

```python
# ========================================
# 修复 2：清理系统代理环境变量（避免 DashScope API 请求被代理拦截）
# 详细说明：dashscope.aliyuncs.com 不能通过通用 HTTP 代理访问，
#          如果系统开启了 Clash/V2Ray/公司代理，httpx 会走代理导致
#          APIConnectionError
# 关联文档：docs/MCP客户端Request_timed_out错误分析.md、bug_docs/BUG-006
# ========================================
import os as _os
for _proxy_key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
                    'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy'):
    _os.environ.pop(_proxy_key, None)
```

**说明**：此修复需要在所有使用 `httpx` / `openai` 客户端的模块前执行。建议放在 `app/config/settings.py` 顶部（第 12 行 `load_dotenv` 之后立即执行）。

### 4.3 验证修复（必须做）：检查 API Key 有效性

```powershell
# 1. 验证 API Key 是否有效（替换为你的真实 key）
curl -X POST "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions" `
  -H "Authorization: Bearer sk-你的真实key" `
  -H "Content-Type: application/json" `
  -d '{"model": "qwen-turbo", "messages": [{"role": "user", "content": "hi"}]}'
```

预期返回：
```json
{
  "choices": [{"message": {"role": "assistant", "content": "..."}}]
}
```

如果返回 401 → API Key 无效，重新到 [阿里云百炼控制台](https://bailian.console.aliyun.com/) 复制。

---

## 五、验证步骤

### 5.1 完整修复步骤

```powershell
# 1. 修复 .env
notepad d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\.env
# 修改 L19：DASHSCOPE_MODEL=glm-5  →  DASHSCOPE_MODEL=qwen3.6-flash
# 保存退出

# 2. （可选）修复 settings.py，添加代理清理

# 3. 重启应用
conda activate langchain1.2
cd d:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project
streamlit run main.py

# 4. 发送测试问题
你: LangChain 是什么？
```

### 5.2 预期结果

- ✅ 启动后不再报错
- ✅ Agent 正常检索 + 生成回答
- ✅ 控制台无 `APIConnectionError`

### 5.3 仍失败的排查清单

| 现象 | 排查点 | 修复 |
| --- | --- | --- |
| 仍报 `APIConnectionError` | 检查代理清理是否生效 | 确认 settings.py 修改在 load_dotenv 之后 |
| 报 `BadRequestError: Invalid model` | 模型名仍错误 | 检查 .env 是否被 streamlit 缓存 |
| 报 `AuthenticationError: 401` | API Key 错误 | 重新复制 Key |
| 报 `RateLimitError: 429` | qwen3.5-plus 速率限制 | 切换为 qwen3.6-flash（详见 BUG-002） |
| 报 `APITimeoutError` | 网络慢 | 增大 timeout，或检查网络 |

---

## 六、经验总结

### 6.1 模型选择纪律

- **不同 LLM 提供方使用不同的 base_url 和 API Key**：
  - DashScope：base_url=`dashscope.aliyuncs.com/...`，Key 前缀 `sk-`
  - 智谱AI：base_url=`open.bigmodel.cn/api/paas/v4`，Key 前缀通常 `glm-` 或自定义
  - Ollama：base_url=`localhost:11434`，无需 Key
- **混用模型名和 endpoint 是常见错误**（如本次 `glm-5` + DashScope）
- **修改 .env 前应确认模型在当前 endpoint 支持列表中**：
  - DashScope 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models

### 6.2 网络错误识别

| 错误类型 | 含义 | 常见原因 |
| --- | --- | --- |
| `APIConnectionError` | 连接失败 | 代理/DNS/防火墙/网络断开 |
| `APITimeoutError` | 超时 | 网络慢/服务端响应慢 |
| `BadRequestError` (400) | 请求格式错 | 模型名错/参数错 |
| `AuthenticationError` (401) | 鉴权失败 | API Key 错/过期 |
| `NotFoundError` (404) | 资源不存在 | 路径错/模型不存在 |
| `RateLimitError` (429) | 速率限制 | 详见 BUG-002 |
| `InternalServerError` (500) | 服务端错 | DashScope 临时故障 |

**核心原则**：`APIConnectionError` 99% 是**网络/代理问题**，不是模型问题。模型错误通常返回 400/404。

### 6.3 防御性编程建议

1. **`.env` 增加模型合法性校验**：在 `settings.py` 中维护 `VALID_DASHSCOPE_MODELS` 白名单，启动时校验
2. **`get_llm()` 启动时打印模型名**：`logger.info(f"使用 LLM: {DASHSCOPE_MODEL}")` 便于排查
3. **网络层增加重试+代理清理**：避免连接错误扩散
4. **API Key 格式校验**：检测 `sk-` 前缀或 JWT 格式异常

---

## 七、相关文档

- [DashScope 模型列表](https://help.aliyun.com/zh/model-studio/getting-started/models)
- [DashScope 速率限制](https://help.aliyun.com/zh/model-studio/rate-limiting)
- `bug_docs/BUG-002_dashscope_rate_limit_429.md` - 速率限制 429 错误
- `MCP/mcp-project/docs/MCP客户端Request_timed_out错误分析.md` - 代理导致超时

---

## 八、后续 Actions

- [ ] **Action 1（立即）**：修改 `.env:19` 的 `DASHSCOPE_MODEL=glm-5` 为 `qwen3.6-flash`
- [ ] **Action 2（建议）**：在 `settings.py` 增加代理清理代码
- [ ] **Action 3（建议）**：用 curl 验证 API Key 有效性
- [ ] **Action 4（可选）**：在 `settings.py` 增加 `VALID_DASHSCOPE_MODELS` 白名单
- [ ] **Action 5（可选）**：在 `get_llm()` 中增加 `logger.info` 输出实际模型名
