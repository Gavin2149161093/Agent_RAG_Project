"""
文档加载器模块：支持 PDF、Markdown、网页、纯文本等格式加载

对外暴露：
    - load_document: 统一加载入口函数
    - get_loader: 根据扩展名获取加载器
    - 各具体加载器类
"""

from app.loaders.base_loader import BaseLoader
from app.loaders.pdf_loader import PDFLoader
from app.loaders.markdown_loader import MarkdownLoader
from app.loaders.text_loader import TextLoaderWrapper
from app.loaders.web_loader import WebLoader
from app.loaders.loader_factory import get_loader, load_document

__all__ = [
    "BaseLoader",
    "PDFLoader",
    "MarkdownLoader",
    "TextLoaderWrapper",
    "WebLoader",
    "get_loader",
    "load_document",
]
