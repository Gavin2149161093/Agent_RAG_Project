"""
知识库检索工具模块

职责：将阶段2 的混合检索能力封装为 LangChain @tool，供 Agent 调用。
      默认使用 hybrid 策略（向量 + BM25 融合），兼顾语义匹配和关键词匹配。

使用方式：
    from app.tools.kb_tool import search_knowledge_base
    # 作为 LangChain Tool 调用
    result = search_knowledge_base.invoke("LangChain 是什么？")
    # 或在 Agent 中作为工具使用
"""

from langchain_core.tools import tool

from app.rag_pipeline import retrieve_with_strategy, STRATEGY_HYBRID
from app.config.settings import DEFAULT_TOP_K


@tool
def search_knowledge_base(query: str) -> str:
    """
    检索个人知识库，返回与查询相关的文档内容。
    当用户的问题可能涉及已导入知识库的内容时，调用此工具。
    如果知识库中没有相关内容，会返回空字符串，此时应调用 web_search 工具兜底。

    Args:
        query: 检索查询语句（用户的自然语言问题）

    Returns:
        str: 检索到的文档内容（拼接后的文本，含来源标注）；
             若未检索到相关内容，返回 "(知识库无相关内容)"
    """
    # 调用阶段2 的混合检索策略（向量 + BM25 融合）
    documents = retrieve_with_strategy(
        question=query,
        strategy=STRATEGY_HYBRID,
        top_k=DEFAULT_TOP_K,
        collection_name="knowledge_base",
    )

    if not documents:
        return "(知识库无相关内容)"

    # 将 Document 列表拼接为文本，附上来源和可选的 rerank 分数
    formatted = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "未知来源")
        rerank_score = doc.metadata.get("rerank_score")
        # 拼接来源标签
        tag = f"[来源{i}: {source}"
        if rerank_score is not None:
            tag += f", rerank={rerank_score:.4f}"
        tag += "]"
        formatted.append(f"{tag}\n{doc.page_content}")

    return "\n\n".join(formatted)


@tool
def search_knowledge_base_with_strategy(query: str, strategy: str = "hybrid") -> str:
    """
    检索个人知识库，支持指定检索策略。

    Args:
        query: 检索查询语句
        strategy: 检索策略，可选值：
            - "vector": 纯向量检索（语义匹配）
            - "hybrid": 混合检索（向量 + BM25，默认）
            - "rerank": 向量检索 + 重排序
            - "full": 混合检索 + 重排序

    Returns:
        str: 检索到的文档内容（拼接后的文本）；若未检索到，返回 "(知识库无相关内容)"
    """
    documents = retrieve_with_strategy(
        question=query,
        strategy=strategy,
        top_k=DEFAULT_TOP_K,
        collection_name="knowledge_base",
    )

    if not documents:
        return "(知识库无相关内容)"

    formatted = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "未知来源")
        rerank_score = doc.metadata.get("rerank_score")
        tag = f"[来源{i}: {source}"
        if rerank_score is not None:
            tag += f", rerank={rerank_score:.4f}"
        tag += "]"
        formatted.append(f"{tag}\n{doc.page_content}")

    return "\n\n".join(formatted)
