"""
文档加载器抽象基类

职责：定义统一的文档加载接口，所有具体加载器继承此类。
"""

from abc import ABC, abstractmethod
from typing import List

from langchain_core.documents import Document


class BaseLoader(ABC):
    """文档加载器抽象基类"""

    @abstractmethod
    def load(self, file_path: str) -> List[Document]:
        """
        加载文档，返回 Document 列表

        Args:
            file_path: 文件路径或 URL

        Returns:
            List[Document]: 加载后的文档列表，每个 Document 包含 page_content 和 metadata
        """
        pass
