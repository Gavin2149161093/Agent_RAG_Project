"""
混合检索器模块

职责：融合向量检索和 BM25 关键词检索，提升召回率。
使用 LangChain 的 EnsembleRetriever 实现加权融合（RRF 倒数排名融合）。

使用方式：
    from app.retrievers.hybrid_retriever import HybridRetriever
    retriever = HybridRetriever(vector_retriever, bm25_retriever)
    docs = retriever.retrieve("用户提问")

设计说明：
    EnsembleRetriever 接收 LangChain 标准 BaseRetriever 列表，
    VectorRetriever.as_retriever() 返回标准 VectorStoreRetriever，
    BM25Retriever 已继承 BaseRetriever，可直接传入。
    EnsembleRetriever 通过 weights 加权融合（基于 RRF 算法）。
"""

from typing import List, Optional

from langchain_core.documents import Document

# langchain 1.3.14 中 EnsembleRetriever 已从 langchain.retrievers 迁移至 langchain_classic.retrievers
# 此处做多级回退以保证不同版本兼容
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    try:
        from langchain_community.retrievers import EnsembleRetriever  # type: ignore
    except ImportError:
        from langchain.retrievers import EnsembleRetriever  # type: ignore

from app.retrievers.vector_retriever import VectorRetriever
from app.retrievers.bm25_retriever import BM25Retriever
from app.config.settings import DEFAULT_TOP_K


class HybridRetriever:
    """混合检索器：向量检索 + BM25 关键词检索加权融合"""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        weights: Optional[List[float]] = None,
    ):
        """
        初始化混合检索器

        Args:
            vector_retriever: 向量检索器实例
            bm25_retriever: BM25 检索器实例（已是 BaseRetriever 子类）
            weights: 融合权重，默认 [0.5, 0.5]
                     - weights[0]: 向量检索权重
                     - weights[1]: BM25 检索权重

        Note:
            EnsembleRetriever 使用 RRF（Reciprocal Rank Fusion）算法融合结果，
            权重决定了每种检索方式对最终排名的贡献度。
        """
        if weights is None:
            weights = [0.5, 0.5]

        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.weights = weights

        # 将 VectorRetriever 转换为 LangChain 标准 BaseRetriever
        vector_lc_retriever = vector_retriever.as_retriever()
        # BM25Retriever 已继承 BaseRetriever，可直接使用

        # 使用 EnsembleRetriever 融合
        self._ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_lc_retriever, bm25_retriever],
            weights=weights,
        )

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        混合检索（向量 + BM25 融合）

        Args:
            query: 用户提问
            top_k: 返回的 chunk 数量，若为 None 则使用向量检索器的 top_k

        Returns:
            List[Document]: 融合后的检索结果（已去重）
        """
        k = top_k if top_k is not None else self.vector_retriever.top_k
        # EnsembleRetriever.invoke 返回融合后的结果（基于 RRF 算法去重排序）
        results = self._ensemble_retriever.invoke(query)
        # 截取 top_k 个结果
        return results[:k]

    @classmethod
    def from_vectorstore_and_documents(
        cls,
        vectorstore,
        documents: List[Document],
        vector_top_k: int = DEFAULT_TOP_K,
        bm25_top_k: int = DEFAULT_TOP_K,
        weights: Optional[List[float]] = None,
    ) -> "HybridRetriever":
        """
        便捷工厂方法：从向量库和文档列表创建混合检索器

        Args:
            vectorstore: 已包含文档数据的向量库实例
            documents: 文档列表（用于构建 BM25 索引，应与向量库中的文档一致）
            vector_top_k: 向量检索返回数量
            bm25_top_k: BM25 检索返回数量
            weights: 融合权重

        Returns:
            HybridRetriever: 混合检索器实例
        """
        vector_retriever = VectorRetriever(vectorstore=vectorstore, top_k=vector_top_k)
        bm25_retriever = BM25Retriever(documents=documents, top_k=bm25_top_k)
        return cls(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            weights=weights,
        )
