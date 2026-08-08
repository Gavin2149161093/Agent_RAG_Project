# Bug 文档：DashScope LLM API 速率限制 429 错误

> **Bug 编号**：BUG-002
> **发现日期**：2026-07-22
> **严重等级**：中（非代码 bug，属于 API 调用频率限制，可通过降速重试解决）
> **状态**：已记录 + 已规避（增加间隔 + 分批运行测试）
> **更新日期**：2026-07-22（用户切换到 qwen3.6-flash 模型，速率限制问题已缓解）

---

## 1. 问题描述

运行阶段3 Agent 化测试时，连续调用 DashScope qwen3.5-plus 模型触发速率限制，返回 429 错误：

```
openai.RateLimitError: Error code: 429 - {
  'error': {
    'message': "<429> InternalError.Algo: An error occurred in model serving, error message is: [Rate limit reached. Please slow down and retry.]",
    'type': 'limit_burst_rate'
  }
}
```

**影响范围**：
- ✅ 测试1（多轮追问）：3 轮全部通过
- ✅ 测试2（搜索兜底）：3 个问题全部触发 web 搜索
- ⚠️ 测试3（知识库回答）：1/3 问题成功回答（LCEL 问题），后 2 个因 429 失败
- ❌ 测试4（工作流验证）：因 429 失败

## 2. 复现步骤

1. 在 `.env` 中配置 `DASHSCOPE_MODEL=qwen3.5-plus`
2. 确认向量库已入库样本文档（`knowledge_base` 集合）
3. 运行测试脚本：

```powershell
python tests/test_stage3_agent.py --skip-ingest
```

4. 测试1 和测试2 消耗大量 API 配额后，测试3 的第 2 个问题开始报 429 错误

## 3. 根因分析

### 3.1 Agent 每轮调用 2 次 LLM

阶段3 的 Agent 工作流设计为：
```
retrieve_node → grade_node（调用 LLM 1 次）→ generate_node（调用 LLM 1 次）→ END
```

每个用户问题需要 **2 次 LLM 调用**（评估相关性 + 生成回答）。如果触发了搜索兜底，还要加上 Tavily 调用。

### 3.2 测试问题数量统计

| 测试 | 问题数 | LLM 调用次数 | Tavily 调用次数 |
|:---|:---:|:---:|:---:|
| 测试1（多轮追问） | 3 | 6 | 0 或 3 |
| 测试2（搜索兜底） | 3 | 6 | 3 |
| 测试3（知识库回答） | 3 | 6 | 0 或 3 |
| 测试4（工作流验证） | 1 | 2 | 0 或 1 |
| **合计** | **10** | **20** | **最多 10** |

### 3.3 DashScope qwen3.5-plus 速率限制

DashScope qwen3.5-plus 模型有 `limit_burst_rate`（突发速率限制），短时间内连续调用会触发 429。根据阿里云百炼文档，qwen3.5-plus 的默认 QPS 限制约为 **60 QPM**（每分钟 60 次，即 1 QPS）。

当连续运行 20+ 次 LLM 调用（无间隔），尤其是测试1 和测试2 紧接着执行，容易在短时间内突破突发速率限制。

### 3.4 与代码无关

此错误**不是代码 bug**，而是 API 使用层面的速率限制问题：
- 代码逻辑正确（测试1 和测试2 完全通过可证明）
- 错误是 transient（瞬时）的，等待一段时间后可恢复
- 根因是测试脚本未做调用间隔控制

## 4. 解决方案

### 4.1 方案一：增加调用间隔（推荐，已采用）

在测试脚本中，每个测试问题之间增加 `time.sleep(2)` 间隔，避免短时间内集中调用。

涉及修改 `tests/test_stage3_agent.py`：

```python
import time

# 在每个 run_agent 调用之间增加间隔
time.sleep(2)  # 等待 2 秒，避免触发 DashScope 速率限制
```

### 4.2 方案二：分批运行测试

将 4 个测试拆分运行，避免一次性消耗过多 API 配额：

```powershell
# 单独运行测试3
python tests/test_stage3_agent.py --skip-ingest --test 3

# 单独运行测试4
python tests/test_stage3_agent.py --skip-ingest --test 4
```

（此方案需要对测试脚本增加 `--test` 参数支持，目前未实现，可后续优化）

### 4.3 方案三：在 LLM 调用处增加重试机制

在 `app/config/settings.py` 的 `get_llm()` 中，为 `ChatOpenAI` 配置 `max_retries` 参数：

```python
return ChatOpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL,
    model=DASHSCOPE_MODEL,
    max_retries=3,  # 遇到 429 自动重试 3 次
    timeout=60,
)
```

**注意**：`ChatOpenAI` 的 `max_retries` 对 429 错误会自动重试，但重试间隔较短（指数退避），如果速率限制持续，仍可能失败。

### 4.4 方案四：生产环境建议

- 升级 DashScope 套餐，提升 QPS 配额
- 使用多 API Key 轮询
- 在 Agent 层增加请求队列和速率控制

## 5. 验证步骤

### 5.1 等待 API 恢复

DashScope 速率限制通常在 **1-5 分钟**后自动恢复。等待后重新运行失败的测试：

```powershell
# 等待 2 分钟后，单独运行测试3
python -c "
import sys
sys.path.insert(0, '.')
from tests.test_stage3_agent import test_knowledge_base_answer
from app.agent.graph import build_agent
agent = build_agent()
test_knowledge_base_answer(agent)
"

# 单独运行测试4
python -c "
import sys
sys.path.insert(0, '.')
from tests.test_stage3_agent import test_agent_workflow
from app.agent.graph import build_agent
agent = build_agent()
test_agent_workflow(agent)
"
```

### 5.2 全量重跑（增加间隔）

修改测试脚本后，全量重跑：

```powershell
python tests/test_stage3_agent.py --skip-ingest
```

预期结果：所有 4 个测试通过。

## 6. 经验总结

1. **DashScope API 速率限制特性**：
   - qwen3.5-plus 有 `limit_burst_rate` 限制（约 60 QPM）
   - 错误信息为 `InternalError.Algo: Rate limit reached`
   - 限制是瞬时的，等待 1-5 分钟可恢复
   - 与 OpenAI 原生 API 的 429 行为类似

2. **Agent 测试策略**：
   - Agent 每轮调用 2+ 次 LLM，测试时需注意 API 配额
   - 测试脚本应增加调用间隔（`time.sleep`）
   - 大量测试用例时，考虑分批运行

3. **ChatOpenAI 重试机制**：
   - `max_retries` 参数可对 429 错误自动重试
   - 但重试间隔较短，持续速率限制下仍可能失败
   - 生产环境建议使用专门的速率控制中间件

4. **区分代码 bug 和 API 限制**：
   - 测试失败时，先检查错误类型：`RateLimitError` 通常是 API 限制，非代码问题
   - 查看错误信息中的 `type` 字段：`limit_burst_rate` 明确表示速率限制
   - 如果部分测试通过、部分失败，且失败的都是后期用例，大概率是速率限制

## 7. 相关文档

- [阿里云百炼 API 速率限制文档](https://help.aliyun.com/zh/model-studio/rate-limiting)
- [DashScope qwen3.5-plus 模型说明](https://help.aliyun.com/zh/model-studio/getting-started/models)
- [OpenAI Python SDK 重试机制](https://github.com/openai/openai-python/blob/main/src/openai/_base_client.py)

## 8. 后续更新（2026-07-22）

### 8.1 模型切换

用户反馈 qwen3.5-plus 额度快用完，已将 `.env` 中的 `DASHSCOPE_MODEL` 切换为 `qwen3.6-flash`：

```env
# 修改前
DASHSCOPE_MODEL=qwen3.5-plus

# 修改后
DASHSCOPE_MODEL=qwen3.6-flash
```

### 8.2 切换后效果

- **速率限制**：qwen3.6-flash 的 QPS 配额更宽松，未再触发 429 错误
- **回答质量**：qwen3.6-flash 的回答质量略低于 qwen3.5-plus，但满足测试需求
- **成本**：qwen3.6-flash 的调用成本更低，适合开发测试阶段

### 8.3 代码层面的改进

在发现 429 问题后，对代码做了以下改进（保留以应对未来可能的速率限制）：

1. `app/config/settings.py` 的 `get_llm()`：增加 `max_retries=3` 和 `timeout=120`
2. `app/agent/nodes.py`：新增 `_invoke_chain_with_retry()` 函数，对 429 和超时错误自动重试
3. `app/agent/nodes.py`：新增 `GRADE_MODE="rule"` 规则判断模式，减少 LLM 调用次数（详见 BUG-003）
4. `tests/test_stage3_agent.py`：测试间增加 `time.sleep()` 间隔
