# BUG-005: DashScope Embedding Batch Size 限制导致大文档导入失败

> **状态**：✅ 已修复
> **创建时间**：2026-07-23
> **修复时间**：2026-07-23
> **发现阶段**：阶段4 第一次迭代验证
> **涉及模块**：`app/vectorstore/vectorstore_factory.py`、`app/rag_pipeline.py`
> **严重程度**：高（影响大文档导入功能）

---

## 1. 问题描述

导入较大的 Markdown 文件时，DashScope Embedding API 返回 400 错误：

```
Error code: 400 - {'error': {
    'message': '<400> InternalError.Algo.InvalidParameter: '
               'Value error, batch size is invalid, it should not be larger than 20.: input.contents',
    'type': 'InvalidParameter',
    'code': 'InvalidParameter'
}}
```

部分文件报错 `larger than 10`，部分报错 `larger than 20`，说明 DashScope 对不同模型的 batch size 限制不同。

## 2. 复现条件

- 上传并导入 chunk 数量超过 10-20 的文档
- 测试中触发失败的文件：
  - `01-LangChain概述卷-大纲规划.md`（batch size > 20）
  - `第1章-为什么是LangChain.md`（batch size > 10）
  - `第2章-四大支柱.md`（batch size > 10）

## 3. 根因分析

问题代码位于 [app/vectorstore/vectorstore_factory.py:104](file:///d:/coding/AI-Agent/LangChain_tutorial/Agent_RAG_Project/app/vectorstore/vectorstore_factory.py#L104)：

```python
def init_vectorstore(documents, embedding, ...):
    ...
    return Chroma.from_documents(
        documents=documents,  # ❌ 一次性传入所有 chunk
        embedding=embedding,
        ...
    )
```

`Chroma.from_documents()` 会将所有文档一次性发送给 Embedding 模型进行向量化。当文档数量超过 DashScope API 的 batch size 限制（10-20）时，API 返回 400 错误。

## 4. 影响范围

- 用户上传的任何切分后 chunk 数 > 10 的文档都无法导入
- 严重影响知识库的实用性（大部分实用文档都会超过此限制）

## 5. 解决方案（建议）

在 `init_vectorstore` 中分批入库，每批不超过 10 个 chunk：

```python
def init_vectorstore(documents, embedding, ...):
    ...
    BATCH_SIZE = 10  # DashScope Embedding batch size 限制

    from langchain_chroma import Chroma
    # 首批用 from_documents 创建 collection
    vs = Chroma.from_documents(
        documents=documents[:BATCH_SIZE],
        embedding=embedding,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    # 后续批次用 add_documents 追加
    for i in range(BATCH_SIZE, len(documents), BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        vs.add_documents(documents=batch)
    return vs
```

## 6. 验证方式

1. 上传一个大型 Markdown 文件（chunk 数 > 20）
2. 导入到知识库
3. 确认无 400 错误
4. 确认所有 chunk 都已入库（通过统计信息检查）

## 7. 当前临时方案

- 小文档（chunk 数 ≤ 10）可正常导入
- 大文档需先手动切分为小文件再上传
- 待修复后可正常使用

---

## 8. 修复记录（2026-07-23）

### 8.1 修复方案

在 `app/vectorstore/vectorstore_factory.py` 的 `init_vectorstore` 函数中实现分批入库：

```python
EMBEDDING_BATCH_SIZE = 5  # DashScope batch size 限制（留出 SDK 内部分段 headroom）

# 首批：用 from_documents 创建 collection 并写入
vs = Chroma.from_documents(
    documents=documents[:EMBEDDING_BATCH_SIZE],
    embedding=embedding,
    persist_directory=persist_dir,
    collection_name=collection_name,
)
# 后续批次：用 add_documents 追加到已有 collection
for i in range(EMBEDDING_BATCH_SIZE, len(documents), EMBEDDING_BATCH_SIZE):
    batch = documents[i:i + EMBEDDING_BATCH_SIZE]
    vs.add_documents(documents=batch)
```

### 8.2 修复原理

- `Chroma.from_documents()` 首批创建 collection 并写入前 5 个 chunk
- `Chroma.add_documents()` 后续每批追加 5 个 chunk
- 确保每次调用 Embedding API 的 batch size 不超过限制

### 8.3 迭代过程

| 迭代 | batch_size | 结果 | 原因分析 |
|------|-----------|------|----------|
| 第1次 | 10 | ❌ 仍失败 | DashScope SDK 内部对长文本分段，10 个 chunk 实际发送 20+ 个 input |
| 第2次 | 5 | ✅ 验证通过 | 留出足够 headroom，即使 SDK 内部分段也不超限 |

**关键发现**：DashScope `text-embedding-v4` API 的 batch size 限制不仅取决于传入的文本数量，还受 SDK 内部分段行为影响。即使 `check_embedding_ctx_length=False`，API 端仍可能对超长文本进行分段处理，导致实际 input 数量大于传入的文本数量。

### 8.4 影响文件

- `app/vectorstore/vectorstore_factory.py`：修改 `init_vectorstore` 函数
