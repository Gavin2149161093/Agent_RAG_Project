"""
向量检索器模块

职责：基于向量相似度检索相关文档片段。

使用方式：
    from app.retrievers.vector_retriever import VectorRetriever
    retriever = VectorRetriever(vectorstore)
    docs = retriever.retrieve("用户提问")
"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config.settings import DEFAULT_TOP_K


class VectorRetriever:
    """向量检索器：基于向量相似度检索"""

    def __init__(self, vectorstore: VectorStore, top_k: int = DEFAULT_TOP_K):
        """
        初始化向量检索器

        Args:
            vectorstore: 向量库实例（已包含文档数据）
            top_k: 检索返回的 chunk 数量，默认 5
        """
        self.vectorstore = vectorstore
        self.top_k = top_k

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        向量检索

        Args:
            query: 用户提问
            top_k: 本次检索返回的 chunk 数量，若为 None 则使用初始化时的 top_k

        Returns:
            List[Document]: 检索到的相关文档片段，按相似度降序排列
        """
        k = top_k if top_k is not None else self.top_k
        return self.vectorstore.similarity_search(query, k=k)

    def retrieve_with_scores(
        self, query: str, top_k: Optional[int] = None
    ) -> List[tuple]:
        """
        向量检索（带相似度分数）

        Args:
            query: 用户提问
            top_k: 本次检索返回的 chunk 数量

        Returns:
            List[tuple]: (Document, score) 列表，score 越小越相似（Chroma 默认 L2 距离）
        """
        k = top_k if top_k is not None else self.top_k
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def as_retriever(self, top_k: Optional[int] = None):
        """
        转换为 LangChain 标准 Retriever 接口

        Args:
            top_k: 检索数量

        Returns:
            VectorStoreRetriever: LangChain 标准检索器（可用于 LCEL 链）
        """
        k = top_k if top_k is not None else self.top_k
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
