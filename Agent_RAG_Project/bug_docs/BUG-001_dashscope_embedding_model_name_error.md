# Bug 文档：DashScope Embedding 调用 400 InvalidParameter 错误（双重根因）

> **Bug 编号**：BUG-001
> **发现日期**：2026-07-22
> **严重等级**：高（阻断阶段1 RAG 闭环验证）
> **状态**：已修复

---

## 1. 问题描述

运行阶段1 Part 2 端到端测试时，调用 DashScope Embedding API 返回 400 错误：

```
openai.BadRequestError: Error code: 400 - {
  'error': {
    'message': '<400> InternalError.Algo.InvalidParameter: Value error, contents is neither str nor list of str.: input.contents',
    'type': 'InvalidParameter',
    'param': None,
    'code': 'InvalidParameter'
  }
}
```

## 2. 复现步骤

1. 在 `.env` 中配置 `DASHSCOPE_EMBED_MODEL=qwen3.7-text-embedding`
2. 运行 `python tests/test_stage1_smoke.py --part 2`
3. 在步骤 [2.2] 测试 Embedding 实例创建时，调用 `embedding.embed_query("测试")` 报错

## 3. 根因分析（双重根因）

### 3.1 根因一：模型名错误

DashScope OpenAI 兼容模式（`https://dashscope.aliyuncs.com/compatible-mode/v1`）**不支持** `qwen3.7-text-embedding` 这个模型名。

根据阿里云百炼官方文档（[OpenAI兼容-Embedding](https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai)），OpenAI 兼容模式支持的 Embedding 模型列表为：

| 模型名称 | 向量维度 | 最大行数 | 单行最大Token数 | 支持语种 |
|:---|:---|:---|:---|:---|
| `text-embedding-v4`（Qwen3-Embedding 系列） | 2048/1536/**1024（默认）**/768/512/256/128/64 | 10 | 8,192 | 100+ 语种 |
| `text-embedding-v3` | 1024（默认）/768/512/256/128/64 | 10 | 8,192 | 50+ 语种 |
| `text-embedding-v2` | 1,536 | 25 | 2,048 | 9 种 |
| `text-embedding-v1` | 1,536 | 25 | 2,048 | 6 种 |

**关键发现**：
- `qwen3.7-text-embedding` 不是 DashScope OpenAI 兼容模式的有效模型名
- 正确的模型名应为 `text-embedding-v4`（属于 Qwen3-Embedding 系列，默认输出 1024 维，与项目需求一致）
- DashScope 的 Embedding 模型命名规则与 LLM 不同，统一使用 `text-embedding-vN` 格式

### 3.2 根因二：OpenAIEmbeddings 默认 tiktoken 分词不兼容

修复模型名后，错误依旧。深入分析发现 `langchain_openai.OpenAIEmbeddings` 的 `_get_len_safe_embeddings` 方法默认会用 `tiktoken` 对文本分词，然后发送 **token 列表**（整数列表）而非原始字符串给 API。

但 DashScope 的 OpenAI 兼容模式只接受 **字符串或字符串列表** 作为 `input` 参数，不接受 token 列表。这导致即使模型名正确，仍然返回 `contents is neither str nor list of str` 错误。

**源码分析**：
```python
# langchain_openai/embeddings/base.py
def _get_len_safe_embeddings(self, texts, *, chunk_size=None):
    # 默认 check_embedding_ctx_length=True 时，会调用 tiktoken 对文本分词
    # 然后发送 token 列表给 API
    batch_tokens = []
    for text in texts:
        encoding = tiktoken.encoding_for_model(self.model)
        batch_tokens.append(encoding.encode(text))  # 转为 token 列表
    
    # 发送 token 列表给 API（DashScope 不支持）
    response = self.client.create(input=batch_tokens, **client_kwargs)
```

### 3.3 模型名混淆原因

用户在 `.env` 中配置的 `qwen3.7-text-embedding` 可能来源于：
- 对 Qwen 模型命名规则的推测（LLM 是 `qwen3.5-plus`，推测 Embedding 是 `qwen3.7-text-embedding`）
- 但 DashScope 的 Embedding 模型命名规则与 LLM 不同，统一使用 `text-embedding-vN` 格式

## 4. 解决方案

### 4.1 修复一：修改模型名

将 Embedding 模型名从 `qwen3.7-text-embedding` 改为 `text-embedding-v4`：

```env
# 修改前（错误）
DASHSCOPE_EMBED_MODEL=qwen3.7-text-embedding

# 修改后（正确）
DASHSCOPE_EMBED_MODEL=text-embedding-v4
```

涉及文件：
- `.env`：实际配置
- `.env.example`：示例配置模板
- `app/config/settings.py`：默认值
- `app/embeddings/embedding_factory.py`：文档说明

### 4.2 修复二：禁用 tiktoken 分词

在 `app/config/settings.py` 的 `get_embedding()` 函数中，为 `OpenAIEmbeddings` 添加 `check_embedding_ctx_length=False` 参数：

```python
return OpenAIEmbeddings(
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL,
    model=DASHSCOPE_EMBED_MODEL,
    # 禁用 tiktoken 分词：DashScope 兼容模式只接受字符串输入，
    # 而 OpenAIEmbeddings 默认会用 tiktoken 分词后发送 token 列表，导致 400 错误
    check_embedding_ctx_length=False,
)
```

### 4.3 维度确认

`text-embedding-v4` 默认输出 **1024 维**，与项目需求设计文档中确认的 1024 维一致，无需额外指定 `dimensions` 参数。

## 5. 验证步骤

修复后重新运行 Part 2 测试：

```powershell
python tests/test_stage1_smoke.py --part 2
```

实际输出：
```
[2.2] 测试 Embedding 实例创建...
  ✅ Embedding 实例创建成功: OpenAIEmbeddings
  ✅ embed_query 测试成功，向量维度: 1024

[2.3] 测试文档入库（加载 → 切分 → 向量化 → Chroma）...
  ✅ 入库成功，文件: langchain_tutorial.md，chunk 数量: 8

[2.4] 测试向量检索...
  ✅ 检索成功，query: 'LangChain 的核心组件有哪些？'
  📄 检索到 3 个 chunk

[2.5] 测试 LLM 生成答案...
  ✅ 生成成功

✅ Part 2 全部通过！阶段1 RAG 链路闭环验证成功！
```

## 6. 经验总结

1. **DashScope 模型命名规则**：
   - LLM 模型：`qwen3.5-plus`、`qwen-plus`、`qwen-turbo` 等
   - Embedding 模型：`text-embedding-v1/v2/v3/v4`（不以 qwen 开头）
   - Rerank 模型：`qwen3-rerank`（待验证）

2. **OpenAI 兼容模式限制**：
   - 并非所有 DashScope 模型都支持 OpenAI 兼容模式
   - 多模态 Embedding 模型（如 `qwen3-vl-embedding`）不支持 OpenAI 兼容接口
   - 使用前务必查阅官方文档确认模型名

3. **langchain_openai.OpenAIEmbeddings 与第三方 API 的兼容性**：
   - `check_embedding_ctx_length=True`（默认）会用 tiktoken 分词，发送 token 列表
   - OpenAI 原生 API 支持 token 列表输入，但第三方兼容 API（如 DashScope、vLLM）通常不支持
   - **解决方案**：使用第三方兼容 API 时，务必设置 `check_embedding_ctx_length=False`

4. **错误信息误导性**：
   - `contents is neither str nor list of str` 错误信息具有误导性
   - 实际原因可能是模型名无效或输入格式不匹配
   - 遇到此类错误时，应同时检查模型名和输入格式

## 7. 相关文档

- [阿里云百炼 OpenAI 兼容 Embedding 文档](https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai)
- [阿里云百炼模型列表](https://help.aliyun.com/zh/model-studio/getting-started/models)
- [langchain_openai OpenAIEmbeddings 源码](https://github.com/langchain-ai/langchain/blob/master/libs/partners/openai/langchain_openai/embeddings/base.py)
