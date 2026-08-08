"""
纯文本文档加载器

职责：加载 .txt 等纯文本文件，支持指定编码，自动回退到 GBK。
依赖：无（使用 Python 标准库）
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

from app.loaders.base_loader import BaseLoader


class TextLoaderWrapper(BaseLoader):
    """纯文本文档加载器"""

    def load(self, file_path: str, encoding: str = "utf-8") -> List[Document]:
        """
        加载纯文本文件

        Args:
            file_path: 文本文件路径
            encoding: 文件编码，默认 utf-8，若解码失败自动回退到 gbk

        Returns:
            List[Document]: 加载后的文档列表，metadata 中包含 source 文件名

        Raises:
            FileNotFoundError: 文件不存在时抛出
            UnicodeDecodeError: utf-8 和 gbk 均解码失败时抛出
        """
        # 校验文件存在性
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文本文件不存在: {file_path}")

        # 先用指定编码（默认 utf-8）尝试加载，失败则回退到 gbk
        try:
            loader = TextLoader(file_path, encoding=encoding)
            documents = loader.load()
        except UnicodeDecodeError:
            # Windows 中文环境常见 gbk 编码文件，自动回退
            loader = TextLoader(file_path, encoding="gbk")
            documents = loader.load()

        # 补充 metadata
        file_name = os.path.basename(file_path)
        for doc in documents:
            doc.metadata["source"] = file_name
            doc.metadata["file_path"] = file_path

        return documents
