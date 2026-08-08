# LangChain 教程：从入门到精通

## 第一章：LangChain 简介

LangChain 是一个用于构建大语言模型（LLM）应用的开源框架。它由 Harrison Chase 于 2022 年 10 月发布，迅速成为 LLM 应用开发的主流框架之一。

LangChain 的核心设计理念是"链式组合"，将 LLM、提示词、工具、记忆等组件像乐高积木一样组合起来，构建复杂的应用。

### 1.1 核心组件

LangChain 包含以下核心组件：

1. Models：模型接口，支持 OpenAI、Anthropic、DashScope 等多种 LLM
2. Prompts：提示词管理，支持模板化和动态构造
3. Chains：链式调用，将多个组件串联
4. Retrievers：检索器，从向量库等数据源检索相关文档
5. Agents：智能体，根据用户意图自主选择工具
6. Memory：记忆管理，支持多轮对话上下文

### 1.2 LCEL 表达式

LangChain Expression Language (LCEL) 是 LangChain 1.x 的核心特性，用管道符 | 组合组件：

```python
chain = prompt | llm | output_parser
result = chain.invoke({"question": "什么是 RAG？"})
```

## 第二章：RAG 检索增强生成

RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术。它通过以下步骤增强 LLM 的回答：

1. 文档加载：将 PDF、Markdown 等文档加载为文本
2. 文本切分：将长文档切分为语义完整的 chunk
3. 向量化：用 Embedding 模型将 chunk 转为向量
4. 入库：将向量存入向量库（如 Chroma、Milvus）
5. 检索：用户提问时，从向量库检索相关 chunk
6. 生成：将检索到的 chunk 作为上下文，交给 LLM 生成答案

### 2.1 向量库选型

常见的向量库有：

- Chroma：轻量级，适合开发期
- Milvus：生产级，支持大规模数据
- Pinecone：云服务，无需运维
- FAISS：Facebook 开源，适合本地使用

### 2.2 混合检索

单一检索方式有局限性。向量检索擅长语义匹配，BM25 检索擅长关键词匹配。将两者融合的混合检索可以提升召回率。

## 第三章：Agent 智能体

Agent 是 LangChain 的高级特性。它可以根据用户意图自主选择工具、执行操作。

LangGraph 是 LangChain 官方推荐的 Agent 编排框架，用状态图（StateGraph）组织 Agent 流程。

### 3.1 LangGraph 核心概念

- State：状态对象，在节点间传递
- Node：节点，处理输入并更新状态
- Edge：边，连接节点，支持条件分支
- Checkpoint：检查点，支持多轮对话记忆
