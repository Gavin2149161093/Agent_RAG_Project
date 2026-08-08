"""
文本切分策略模块

职责：将长文档切分为语义完整的 chunk。

核心策略：
    1. RecursiveCharacterTextSplitter：通用递归字符切分（默认）
    2. MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter：按 Markdown 标题切分后再递归切分

默认参数：
    - chunk_size=500：每个 chunk 最大 500 字符
    - chunk_overlap=50：chunk 之间重叠 50 字符，保留上下文
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

from app.config.settings import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


def split_text(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    通用递归字符切分

    Args:
        documents: 待切分的文档列表
        chunk_size: 每个 chunk 的最大字符数
        chunk_overlap: chunk 之间的重叠字符数

    Returns:
        List[Document]: 切分后的 chunk 列表
    """
    # 使用递归字符切分器，按 ["\n\n", "\n", " ", ""] 优先级切分，保留语义
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def split_markdown(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    按 Markdown 标题层级切分，再对每个章节递归切分

    Args:
        documents: 待切分的 Markdown 文档列表
        chunk_size: 每个 chunk 的最大字符数
        chunk_overlap: chunk 之间的重叠字符数

    Returns:
        List[Document]: 切分后的 chunk 列表，metadata 中包含 Header 1/2/3 层级信息

    Note:
        MarkdownHeaderTextSplitter 的输入是纯文本（md 文件内容），
        因此对每个 Document 提取 page_content 进行切分，
        再将 metadata 合并回切分后的子 chunk。
    """
    # 定义要识别的标题层级
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    # 用于对每个章节进行二次切分的递归切分器
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    all_chunks: List[Document] = []

    # 逐个 Document 处理（每个 Document 可能是一整篇 md 文件）
    for doc in documents:
        # MarkdownHeaderTextSplitter.split_text 接收纯文本，返回按标题切分的 Document 列表
        md_chunks = md_splitter.split_text(doc.page_content)

        # 对每个标题章节做二次字符切分，并合并原始 metadata
        for md_chunk in md_chunks:
            # 二次切分
            sub_chunks = char_splitter.split_documents([md_chunk])
            for sub_chunk in sub_chunks:
                # 合并原始文档的 metadata（如 source、file_path）
                sub_chunk.metadata.update(
                    {
                        k: v
                        for k, v in doc.metadata.items()
                        if k not in sub_chunk.metadata
                    }
                )
            all_chunks.extend(sub_chunks)

    return all_chunks
