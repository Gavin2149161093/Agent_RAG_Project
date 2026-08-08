"""
重排序模块

职责：对检索结果用 DashScope qwen3-rerank 云端排序模型精排，提升精确度。
依赖：dashscope（阿里云百炼平台 Python SDK）

调用方式：
    通过 DashScope 的 TextReRank API 对 query 与 documents 的相关性打分，
    按分数降序排列，取 top_n 返回。

使用方式：
    from app.retrievers.reranker import Reranker
    reranker = Reranker()
    reranked_docs = reranker.rerank(query, documents, top_n=3)

API 文档：https://help.aliyun.com/zh/model-studio/developer-reference/text-rerank-api
"""

from typing import List, Optional
from http import HTTPStatus

from langchain_core.documents import Document

from app.config.settings import DASHSCOPE_API_KEY, DASHSCOPE_RERANK_MODEL


class Reranker:
    """重排序器：基于 DashScope qwen3-rerank 云端 API"""

    def __init__(
        self,
        model_name: str = None,
        api_key: Optional[str] = None,
        top_n: int = 3,
        instruct: str = "Given a web search query, retrieve relevant passages that answer the query.",
    ):
        """
        初始化重排序器

        Args:
            model_name: DashScope 排序模型名，默认从 settings 读取（qwen3-rerank）
            api_key: DashScope API Key，若为 None 则从 settings 读取
            top_n: 重排序后返回的 chunk 数量，默认 3
            instruct: 排序任务指令，默认为问答检索任务
                      - 问答检索（默认）: "Given a web search query, retrieve relevant passages that answer the query."
                      - 语义相似度: "Retrieve semantically similar text."

        Raises:
            ValueError: 当 API Key 未配置时抛出
        """
        self.model_name = model_name or DASHSCOPE_RERANK_MODEL
        self.api_key = api_key or DASHSCOPE_API_KEY
        self.top_n = top_n
        self.instruct = instruct

        if not self.api_key:
            raise ValueError(
                "DASHSCOPE_API_KEY 未配置，无法调用 Rerank API。请检查 .env 文件。"
            )

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_n: Optional[int] = None,
    ) -> List[Document]:
        """
        对检索结果重排序

        Args:
            query: 用户提问
            documents: 待重排序的文档列表（通常是向量检索或混合检索的结果）
            top_n: 重排序后返回的 chunk 数量，若为 None 则使用初始化时的值

        Returns:
            List[Document]: 按相关性分数降序排列的文档列表

        Raises:
            ValueError: 当 documents 为空时抛出
            RuntimeError: 当 API 调用失败时抛出

        Note:
            DashScope qwen3-rerank 单次请求最大文档数为 500，
            单条文档最大 4000 Token。本项目场景下文档数量通常 < 20，无需分批。
        """
        import dashscope
        from dashscope import TextReRank

        if not documents:
            return []

        if top_n is None:
            top_n = self.top_n

        # 将 Document 列表转为纯文本列表（API 要求）
        doc_texts = [doc.page_content for doc in documents]

        # 调用 DashScope TextReRank API
        # 注意：qwen3-rerank 模型使用扁平参数（不嵌套 input/parameters）
        response = TextReRank.call(
            model=self.model_name,
            query=query,
            documents=doc_texts,
            top_n=top_n,
            return_documents=False,
            instruct=self.instruct,
            api_key=self.api_key,
        )

        # 检查响应状态
        if response.status_code != HTTPStatus.OK:
            error_msg = getattr(response, "message", "未知错误")
            raise RuntimeError(
                f"DashScope Rerank API 调用失败: "
                f"status_code={response.status_code}, message={error_msg}"
            )

        # 根据 API 返回的 index 重排原始 Document 列表
        # response.output.results 是按 relevance_score 降序排列的结果列表
        reranked_docs = []
        results = response.output.results
        for item in results:
            idx = item.index
            # 将相关性分数写入 metadata，便于调试和展示
            doc = documents[idx]
            doc.metadata["rerank_score"] = item.relevance_score
            reranked_docs.append(doc)

        return reranked_docs

    def rerank_with_scores(
        self,
        query: str,
        documents: List[Document],
        top_n: Optional[int] = None,
    ) -> List[tuple]:
        """
        重排序（带分数）

        Args:
            query: 用户提问
            documents: 待重排序的文档列表
            top_n: 重排序后返回的 chunk 数量

        Returns:
            List[tuple]: (Document, relevance_score) 列表，按分数降序排列
        """
        import dashscope
        from dashscope import TextReRank

        if not documents:
            return []

        if top_n is None:
            top_n = self.top_n

        doc_texts = [doc.page_content for doc in documents]

        response = TextReRank.call(
            model=self.model_name,
            query=query,
            documents=doc_texts,
            top_n=top_n,
            return_documents=False,
            instruct=self.instruct,
            api_key=self.api_key,
        )

        if response.status_code != HTTPStatus.OK:
            error_msg = getattr(response, "message", "未知错误")
            raise RuntimeError(
                f"DashScope Rerank API 调用失败: "
                f"status_code={response.status_code}, message={error_msg}"
            )

        result = []
        for item in response.output.results:
            idx = item.index
            doc = documents[idx]
            doc.metadata["rerank_score"] = item.relevance_score
            result.append((doc, item.relevance_score))

        return result
