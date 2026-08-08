"""
文档加载器统一调度入口

职责：根据文件扩展名自动选择合适的加载器。
"""

import os
from typing import List

from langchain_core.documents import Document

from app.loaders.base_loader import BaseLoader
from app.loaders.pdf_loader import PDFLoader
from app.loaders.markdown_loader import MarkdownLoader
from app.loaders.text_loader import TextLoaderWrapper
from app.loaders.web_loader import WebLoader


# 文件扩展名到加载器的映射表
_EXTENSION_MAP = {
    ".pdf": PDFLoader,
    ".md": MarkdownLoader,
    ".markdown": MarkdownLoader,
    ".txt": TextLoaderWrapper,
    ".text": TextLoaderWrapper,
}


def get_loader(file_path: str) -> BaseLoader:
    """
    根据文件扩展名返回对应的加载器实例

    Args:
        file_path: 文件路径或 URL

    Returns:
        BaseLoader: 对应的加载器实例

    Raises:
        ValueError: 当文件格式不支持时抛出
    """
    # URL 直接走 WebLoader
    if file_path.startswith(("http://", "https://")):
        return WebLoader()

    # 根据扩展名选择
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    loader_cls = _EXTENSION_MAP.get(ext)
    if loader_cls is None:
        raise ValueError(
            f"不支持的文件格式: {ext}，"
            f"当前支持: {', '.join(_EXTENSION_MAP.keys())}"
        )
    return loader_cls()


def load_document(file_path: str) -> List[Document]:
    """
    加载文档的统一入口函数

    Args:
        file_path: 文件路径或 URL

    Returns:
        List[Document]: 加载后的文档列表
    """
    loader = get_loader(file_path)
    return loader.load(file_path)
