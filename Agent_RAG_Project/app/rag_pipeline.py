"""
RAG 链路集成模块（阶段2：检索优化版）

职责：将 loaders + splitters + embeddings + vectorstore + retrievers + LLM 串联，
      实现"加载 → 切分 → 向量化 → 检索 → 生成"完整闭环，并支持多种检索策略。

阶段2 新增：
    - 混合检索（向量 + BM25 加权融合，基于 RRF 算法）
    - 重排序（DashScope qwen3-rerank 云端 API 精排）
    - 来源引用（每段答案标注检索来源）

对外暴露：
    - ingest_document: 文档入库（加载 + 切分 + 向量化 + 写入向量库）
    - answer_question: 阶段1 基础问答（纯向量检索，向后兼容）
    - answer_question_advanced: 阶段2 多策略问答（支持 vector/hybrid/rerank/full）
    - retrieve_with_strategy: 仅检索不生成（用于对比测试）
    - get_all_documents_from_vectorstore: 从向量库加载所有文档（构建 BM25 索引用）
"""

import os
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config.settings import get_llm, get_embedding
from app.loaders import load_document
from app.splitters import split_text, split_markdown
from app.vectorstore import init_vectorstore, get_vectorstore
from app.retrievers import VectorRetriever, BM25Retriever, HybridRetriever, Reranker


# ========================================
# 支持的检索策略枚举
# ========================================
STRATEGY_VECTOR = "vector"   # 纯向量检索（阶段1 方式）
STRATEGY_HYBRID = "hybrid"   # 混合检索（向量 + BM25 融合）
STRATEGY_RERANK = "rerank"   # 向量检索 + 重排序
STRATEGY_FULL = "full"       # 混合检索 + 重排序（完整流程）

VALID_STRATEGIES = [STRATEGY_VECTOR, STRATEGY_HYBRID, STRATEGY_RERANK, STRATEGY_FULL]


# ========================================
# 问答 Prompt 模板
# ========================================
# 系统提示：约束 LLM 只基于检索到的上下文回答，避免幻觉
_SYSTEM_TEMPLATE = """你是一个知识库问答助手。请仅基于以下检索到的上下文回答用户问题。
如果上下文中没有相关信息，请坦诚回答"根据知识库内容，无法回答该问题"，不要编造。

上下文：
{context}
"""

_USER_TEMPLATE = """问题：{question}"""


def _format_context(documents: List[Document]) -> str:
    """
    将检索到的 Document 列表格式化为上下文文本

    Args:
        documents: 检索到的文档片段列表

    Returns:
        str: 格式化后的上下文文本，每段标注来源
    """
    if not documents:
        return "(无相关上下文)"

    formatted = []
    for i, doc in enumerate(documents, start=1):
        # 提取来源信息（文件名 + 页码/章节）
        source = doc.metadata.get("source", "未知来源")
        page = doc.metadata.get("page", "")
        header = doc.metadata.get("Header 2", doc.metadata.get("Header 1", ""))

        # 拼接来源标签
        source_tag = f"[来源{i}: {source}"
        if page:
            source_tag += f" 第{page}页"
        if header:
            source_tag += f" {header}"
        source_tag += "]"

        formatted.append(f"{source_tag}\n{doc.page_content}")

    return "\n\n".join(formatted)


def _format_sources(documents: List[Document]) -> str:
    """
    生成来源引用卡片文本（附加在答案末尾）

    Args:
        documents: 检索到的文档片段列表

    Returns:
        str: 来源卡片文本
    """
    if not documents:
        return ""

    lines = ["\n\n---\n**📎 引用来源：**"]
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "未知来源")
        page = doc.metadata.get("page", "")
        # 如果有 rerank_score，附加显示
        rerank_score = doc.metadata.get("rerank_score")
        ref = f"{i}. {source}"
        if page:
            ref += f"（第{page}页）"
        if rerank_score is not None:
            ref += f" [rerank={rerank_score:.4f}]"
        lines.append(ref)

    return "\n".join(lines)


def get_all_documents_from_vectorstore(vectorstore) -> List[Document]:
    """
    从向量库中加载所有文档（用于构建 BM25 索引）

    Args:
        vectorstore: 向量库实例（Chroma）

    Returns:
        List[Document]: 向量库中的所有文档列表

    Note:
        Chroma 的 get() 方法返回包含 documents 和 metadatas 的字典。
        用于在阶段2 混合检索场景下，构建 BM25Retriever 所需的文档列表。
    """
    # include 指定要返回的字段：文档正文 + 元数据
    data = vectorstore.get(include=["documents", "metadatas"])
    docs = []
    documents_list = data.get("documents", [])
    metadatas_list = data.get("metadatas", [])
    for content, metadata in zip(documents_list, metadatas_list):
        docs.append(Document(page_content=content, metadata=metadata or {}))
    return docs


# ========================================
# 对外接口：文档入库
# ========================================


def ingest_document(
    file_path: str,
    embedding_provider: str = "dashscope",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    collection_name: str = "knowledge_base",
) -> Tuple[int, str]:
    """
    文档入库：加载 → 切分 → 向量化 → 写入向量库

    Args:
        file_path: 文件路径或 URL
        embedding_provider: Embedding 提供方，默认 "dashscope"
        chunk_size: 切分 chunk 大小
        chunk_overlap: 切分重叠字符数
        collection_name: Chroma 集合名

    Returns:
        Tuple[int, str]: (chunk 数量, 文件名)

    Raises:
        FileNotFoundError: 文件不存在时抛出
        ValueError: 当配置缺失或文件格式不支持时抛出
    """
    # 1. 加载文档
    documents = load_document(file_path)
    if not documents:
        raise ValueError(f"文档加载结果为空: {file_path}")

    file_name = os.path.basename(file_path) if os.path.exists(file_path) else file_path

    # 2. 切分文档（Markdown 文件用标题切分，其他用递归切分）
    _, ext = os.path.splitext(file_path)
    if ext.lower() in (".md", ".markdown"):
        chunks = split_markdown(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        chunks = split_text(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not chunks:
        raise ValueError(f"文档切分结果为空: {file_path}")

    # 3. 获取 Embedding 实例
    embedding = get_embedding(embedding_provider)

    # 4. 写入向量库（init_vectorstore 会自动计算 embedding 并持久化）
    init_vectorstore(
        documents=chunks,
        embedding=embedding,
        collection_name=collection_name,
    )

    return len(chunks), file_name


# ========================================
# 对外接口：检索（支持多种策略，不生成答案）
# ========================================


def retrieve_with_strategy(
    question: str,
    strategy: str = STRATEGY_VECTOR,
    top_k: int = 5,
    rerank_top_n: int = 3,
    embedding_provider: str = "dashscope",
    collection_name: str = "knowledge_base",
    weights: Optional[List[float]] = None,
) -> List[Document]:
    """
    根据指定策略检索文档（不调用 LLM 生成答案，便于对比测试）

    Args:
        question: 用户提问
        strategy: 检索策略
            - "vector": 纯向量检索（阶段1 方式）
            - "hybrid": 混合检索（向量 + BM25 融合）
            - "rerank": 向量检索 + 重排序
            - "full": 混合检索 + 重排序
        top_k: 初始检索返回的 chunk 数量
        rerank_top_n: 重排序后保留的 chunk 数量（仅 rerank/full 策略生效）
        embedding_provider: Embedding 提供方
        collection_name: Chroma 集合名
        weights: 混合检索权重 [向量权重, BM25权重]，默认 [0.5, 0.5]

    Returns:
        List[Document]: 检索结果列表

    Raises:
        ValueError: 当 strategy 不支持或向量库为空时抛出
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"不支持的检索策略: {strategy}，支持的策略: {VALID_STRATEGIES}"
        )

    # 1. 获取 Embedding 和向量库实例
    embedding = get_embedding(embedding_provider)
    vectorstore = get_vectorstore(
        embedding=embedding,
        collection_name=collection_name,
    )

    # 2. 按策略检索
    if strategy == STRATEGY_VECTOR:
        # 纯向量检索
        retriever = VectorRetriever(vectorstore=vectorstore, top_k=top_k)
        return retriever.retrieve(question)

    elif strategy == STRATEGY_HYBRID:
        # 混合检索：向量 + BM25 融合
        all_docs = get_all_documents_from_vectorstore(vectorstore)
        if not all_docs:
            raise ValueError("向量库中没有文档，请先调用 ingest_document 入库")
        hybrid = HybridRetriever.from_vectorstore_and_documents(
            vectorstore=vectorstore,
            documents=all_docs,
            vector_top_k=top_k,
            bm25_top_k=top_k,
            weights=weights,
        )
        return hybrid.retrieve(question, top_k=top_k)

    elif strategy == STRATEGY_RERANK:
        # 向量检索 + 重排序
        retriever = VectorRetriever(vectorstore=vectorstore, top_k=top_k)
        candidates = retriever.retrieve(question)
        if not candidates:
            return []
        reranker = Reranker(top_n=rerank_top_n)
        return reranker.rerank(question, candidates, top_n=rerank_top_n)

    elif strategy == STRATEGY_FULL:
        # 混合检索 + 重排序（最完整流程）
        all_docs = get_all_documents_from_vectorstore(vectorstore)
        if not all_docs:
            raise ValueError("向量库中没有文档，请先调用 ingest_document 入库")
        hybrid = HybridRetriever.from_vectorstore_and_documents(
            vectorstore=vectorstore,
            documents=all_docs,
            vector_top_k=top_k,
            bm25_top_k=top_k,
            weights=weights,
        )
        candidates = hybrid.retrieve(question, top_k=top_k)
        if not candidates:
            return []
        reranker = Reranker(top_n=rerank_top_n)
        return reranker.rerank(question, candidates, top_n=rerank_top_n)

    return []


# ========================================
# 对外接口：问答生成
# ========================================


def answer_question(
    question: str,
    top_k: int = 5,
    embedding_provider: str = "dashscope",
    llm_provider: str = "dashscope",
    collection_name: str = "knowledge_base",
    include_sources: bool = True,
) -> str:
    """
    阶段1 基础问答：纯向量检索 + LLM 生成答案（向后兼容）

    Args:
        question: 用户提问
        top_k: 检索返回的 chunk 数量
        embedding_provider: Embedding 提供方
        llm_provider: LLM 提供方
        collection_name: Chroma 集合名
        include_sources: 是否在答案末尾附加来源引用

    Returns:
        str: LLM 生成的答案（可能附带来源引用）

    Raises:
        ValueError: 当配置缺失时抛出
    """
    # 1. 获取 Embedding 和向量库实例（连接已有数据）
    embedding = get_embedding(embedding_provider)
    vectorstore = get_vectorstore(
        embedding=embedding,
        collection_name=collection_name,
    )

    # 2. 向量检索
    retriever = VectorRetriever(vectorstore=vectorstore, top_k=top_k)
    documents = retriever.retrieve(question)

    if not documents:
        return "知识库中未检索到任何相关内容，请先导入文档。"

    # 3. 构造 Prompt
    context_text = _format_context(documents)
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_TEMPLATE),
        ("human", _USER_TEMPLATE),
    ])

    # 4. LCEL 链：prompt | llm | 输出解析
    llm = get_llm(llm_provider)
    chain = prompt | llm | StrOutputParser()

    # 5. 调用 LLM 生成答案
    answer = chain.invoke({
        "context": context_text,
        "question": question,
    })

    # 6. 附加来源引用
    if include_sources:
        answer += _format_sources(documents)

    return answer


def answer_question_advanced(
    question: str,
    strategy: str = STRATEGY_VECTOR,
    top_k: int = 5,
    rerank_top_n: int = 3,
    embedding_provider: str = "dashscope",
    llm_provider: str = "dashscope",
    collection_name: str = "knowledge_base",
    include_sources: bool = True,
    weights: Optional[List[float]] = None,
) -> str:
    """
    阶段2 多策略问答：支持 vector/hybrid/rerank/full 检索策略 + LLM 生成答案

    Args:
        question: 用户提问
        strategy: 检索策略
            - "vector": 纯向量检索（与阶段1 相同）
            - "hybrid": 混合检索（向量 + BM25 融合）
            - "rerank": 向量检索 + 重排序
            - "full": 混合检索 + 重排序
        top_k: 初始检索返回的 chunk 数量
        rerank_top_n: 重排序后保留的 chunk 数量（仅 rerank/full 生效）
        embedding_provider: Embedding 提供方
        llm_provider: LLM 提供方
        collection_name: Chroma 集合名
        include_sources: 是否在答案末尾附加来源引用
        weights: 混合检索权重，默认 [0.5, 0.5]

    Returns:
        str: LLM 生成的答案（可能附带来源引用和 rerank 分数）

    Raises:
        ValueError: 当 strategy 不支持或配置缺失时抛出
    """
    # 1. 按策略检索
    documents = retrieve_with_strategy(
        question=question,
        strategy=strategy,
        top_k=top_k,
        rerank_top_n=rerank_top_n,
        embedding_provider=embedding_provider,
        collection_name=collection_name,
        weights=weights,
    )

    if not documents:
        return "知识库中未检索到任何相关内容，请先导入文档。"

    # 2. 构造 Prompt
    context_text = _format_context(documents)
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_TEMPLATE),
        ("human", _USER_TEMPLATE),
    ])

    # 3. LCEL 链：prompt | llm | 输出解析
    llm = get_llm(llm_provider)
    chain = prompt | llm | StrOutputParser()

    # 4. 调用 LLM 生成答案
    answer = chain.invoke({
        "context": context_text,
        "question": question,
    })

    # 5. 附加来源引用（含 rerank 分数，若有）
    if include_sources:
        answer += _format_sources(documents)

    return answer
