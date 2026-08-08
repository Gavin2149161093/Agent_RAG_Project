"""
Embedding 工厂模块

职责：封装 Embedding 模型的创建，支持 DashScope 和 Ollama 切换。

使用方式：
    from app.embeddings.embedding_factory import get_embedding
    embedding = get_embedding()  # 默认 DashScope
"""

from langchain_core.embeddings import Embeddings

from app.config.settings import get_embedding as _get_embedding_from_config


def get_embedding(provider: str = "dashscope") -> Embeddings:
    """
    根据配置返回 Embedding 实例

    Args:
        provider: Embedding 提供方
            - "dashscope"（默认，云端，DashScope text-embedding-v4，1024 维）
            - "ollama"（本地，Ollama qwen3-embedding:8b，32~4096 维可调）

    Returns:
        Embeddings: LangChain Embedding 实例

    Raises:
        ValueError: 当 provider 不支持或缺少 API Key 时抛出

    Note:
        实际工厂逻辑位于 app.config.settings.get_embedding，
        本模块保留为独立入口，便于后续扩展（如多 provider 缓存、维度校验等）。
    """
    return _get_embedding_from_config(provider)


def get_embedding_dimension(provider: str = "dashscope") -> int:
    """
    获取指定 provider 的 Embedding 输出维度

    Args:
        provider: "dashscope" 或 "ollama"

    Returns:
        int: Embedding 向量维度

    Note:
        - DashScope text-embedding-v4: 1024 维（默认，可通过 dimensions 参数调整）
        - Ollama qwen3-embedding:8b: 4096 维（默认序列长度），可通过 Ollama 启动参数调整
    """
    if provider == "dashscope":
        return 1024
    elif provider == "ollama":
        return 4096
    else:
        raise ValueError(f"不支持的 Embedding provider: {provider}")
