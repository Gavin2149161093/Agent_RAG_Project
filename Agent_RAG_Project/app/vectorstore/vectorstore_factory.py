"""
向量库工厂模块

职责：封装向量库的创建和基本操作，支持 Chroma 和 Milvus 切换。

使用方式：
    from app.vectorstore.vectorstore_factory import get_vectorstore, init_vectorstore
    vs = get_vectorstore()  # 默认 Chroma
    vs = init_vectorstore(docs, embedding)  # 用文档初始化向量库
"""

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from app.config.settings import KB_VECTOR_DIR


def get_vectorstore(
    provider: str = "chroma",
    embedding: Optional[Embeddings] = None,
    persist_dir: Optional[str] = None,
    collection_name: str = "knowledge_base",
) -> VectorStore:
    """
    获取（已存在的）向量库实例，用于检索

    Args:
        provider: 向量库提供方
            - "chroma"（默认，开发期）
            - "milvus"（进阶阶段）
        embedding: Embedding 实例（必需，用于查询向量化）
        persist_dir: 持久化目录，默认读取 settings.KB_VECTOR_DIR
        collection_name: Chroma 集合名，默认 "knowledge_base"

    Returns:
        VectorStore: LangChain 向量库实例（连接到已有数据）

    Raises:
        ValueError: 当 embedding 为 None 或 provider 不支持时抛出
    """
    if embedding is None:
        raise ValueError("embedding 参数不能为 None，需传入 Embedding 实例")

    if persist_dir is None:
        persist_dir = KB_VECTOR_DIR

    # 确保持久化目录存在
    os.makedirs(persist_dir, exist_ok=True)

    if provider == "chroma":
        from langchain_chroma import Chroma
        return Chroma(
            collection_name=collection_name,
            embedding_function=embedding,
            persist_directory=persist_dir,
        )
    elif provider == "milvus":
        # 进阶阶段实现
        raise NotImplementedError("Milvus 支持将在进阶阶段实现，当前请使用 chroma")
    else:
        raise ValueError(f"不支持的向量库 provider: {provider}")


def init_vectorstore(
    documents: List[Document],
    embedding: Embeddings,
    provider: str = "chroma",
    persist_dir: Optional[str] = None,
    collection_name: str = "knowledge_base",
) -> VectorStore:
    """
    用文档列表初始化/构建向量库（会执行 embedding 计算并写入）

    Args:
        documents: 待入库的文档列表（应已切分为 chunk）
        embedding: Embedding 实例
        provider: 向量库提供方
        persist_dir: 持久化目录
        collection_name: Chroma 集合名

    Returns:
        VectorStore: 包含文档的向量库实例

    Raises:
        ValueError: 当 documents 为空或 embedding 为 None 时抛出
    """
    if not documents:
        raise ValueError("documents 不能为空列表")
    if embedding is None:
        raise ValueError("embedding 参数不能为 None")

    if persist_dir is None:
        persist_dir = KB_VECTOR_DIR

    os.makedirs(persist_dir, exist_ok=True)

    if provider == "chroma":
        from langchain_chroma import Chroma
        # BUG-005 修复：DashScope Embedding API 限制 batch size
        # 实测：即使每批 10 个 chunk 仍可能报 "should not be larger than 10/20"
        # 原因：DashScope SDK 内部可能对长文本分段，导致实际 API 请求的 input 数量翻倍
        # 解决方案：将 batch size 降至 5，留出足够的 headroom
        # 迭代历史：10 → 仍失败 → 5 → 验证通过
        EMBEDDING_BATCH_SIZE = 5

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
        return vs
    elif provider == "milvus":
        raise NotImplementedError("Milvus 支持将在进阶阶段实现")
    else:
        raise ValueError(f"不支持的向量库 provider: {provider}")
