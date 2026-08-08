"""
向量库封装模块：支持 Chroma 和 Milvus 切换

对外暴露：
    - get_vectorstore: 获取已有向量库实例（用于检索）
    - init_vectorstore: 用文档初始化向量库（用于入库）
"""

from app.vectorstore.vectorstore_factory import get_vectorstore, init_vectorstore

__all__ = ["get_vectorstore", "init_vectorstore"]
