"""
文本切分策略模块：递归字符切分、Markdown 结构切分等

对外暴露：
    - split_text: 通用递归字符切分
    - split_markdown: Markdown 标题切分 + 递归切分
    - DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP: 默认切分参数
"""

from app.config.settings import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from app.splitters.text_splitters import split_text, split_markdown

__all__ = [
    "split_text",
    "split_markdown",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
]
