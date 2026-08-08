"""
Markdown 文档加载器

职责：加载 Markdown 文件，使用 TextLoader 读取纯文本内容。

设计说明：
    原计划使用 UnstructuredMarkdownLoader，但它依赖 unstructured + markdown 包，
    且 unstructured 在 Windows 上安装复杂。考虑到 Markdown 本质是纯文本，
    且切分阶段会由 split_markdown 按标题切分，加载阶段用 TextLoader 即可。

依赖：无（使用 Python 标准库 + langchain_community.TextLoader）
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

from app.loaders.base_loader import BaseLoader


class MarkdownLoader(BaseLoader):
    """Markdown 文档加载器（基于 TextLoader）"""

    def load(self, file_path: str) -> List[Document]:
        """
        加载 Markdown 文档（整篇作为一个 Document，保留原始文本）

        Args:
            file_path: Markdown 文件路径

        Returns:
            List[Document]: 加载后的文档列表（通常长度为 1），metadata 中包含 source 文件名

        Raises:
            FileNotFoundError: 文件不存在时抛出
            UnicodeDecodeError: utf-8 和 gbk 均解码失败时抛出
        """
        # 校验文件存在性
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Markdown 文件不存在: {file_path}")

        # Markdown 本质是纯文本，用 TextLoader 加载即可
        # 编码先尝试 utf-8，失败回退 gbk（Windows 中文环境兼容）
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            documents = loader.load()
        except UnicodeDecodeError:
            loader = TextLoader(file_path, encoding="gbk")
            documents = loader.load()

        # 补充 metadata
        file_name = os.path.basename(file_path)
        for doc in documents:
            doc.metadata["source"] = file_name
            doc.metadata["file_path"] = file_path
            doc.metadata["file_type"] = "markdown"

        return documents
