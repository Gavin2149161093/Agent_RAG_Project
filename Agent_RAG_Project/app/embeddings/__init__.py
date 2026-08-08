"""
Embedding 封装模块：支持 DashScope 和 Ollama 切换

对外暴露：
    - get_embedding: 获取 Embedding 实例
    - get_embedding_dimension: 获取 Embedding 输出维度
"""

from app.embeddings.embedding_factory import get_embedding, get_embedding_dimension

__all__ = ["get_embedding", "get_embedding_dimension"]
