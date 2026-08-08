"""
PDF 文档加载器

职责：使用 PyPDFLoader 加载 PDF 文件，保留页码信息。
依赖：pypdf
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

from app.loaders.base_loader import BaseLoader


class PDFLoader(BaseLoader):
    """PDF 文档加载器"""

    def load(self, file_path: str) -> List[Document]:
        """
        加载 PDF 文档

        Args:
            file_path: PDF 文件路径

        Returns:
            List[Document]: 每页作为一个 Document，metadata 中包含 page 页码和 source 文件名

        Raises:
            FileNotFoundError: 文件不存在时抛出
        """
        # 校验文件存在性
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF 文件不存在: {file_path}")

        # 使用 LangChain PyPDFLoader 加载
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # 补充 metadata：添加文件名（便于后续来源标注）
        file_name = os.path.basename(file_path)
        for doc in documents:
            doc.metadata["source"] = file_name
            doc.metadata["file_path"] = file_path

        return documents
