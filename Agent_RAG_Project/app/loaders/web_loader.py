"""
网页文档加载器

职责：从 URL 加载网页内容，提取正文文本。
依赖：beautifulsoup4
"""

from typing import List
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader

from app.loaders.base_loader import BaseLoader


class WebLoader(BaseLoader):
    """网页文档加载器"""

    def load(self, url: str) -> List[Document]:
        """
        加载网页内容

        Args:
            url: 网页 URL

        Returns:
            List[Document]: 加载后的文档列表，metadata 中包含 source URL 和域名

        Raises:
            ValueError: 当 URL 格式不合法时抛出
        """
        # 校验 URL 合法性
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"URL 格式不合法: {url}")

        # 使用 LangChain WebBaseLoader 加载（基于 BeautifulSoup 解析 HTML）
        loader = WebBaseLoader(url)
        documents = loader.load()

        # 补充 metadata：添加域名（便于来源标注）
        domain = parsed.netloc
        for doc in documents:
            doc.metadata["source"] = url
            doc.metadata["domain"] = domain

        return documents
