"""
配置管理模块

职责：集中管理所有配置项，通过环境变量加载，提供全局访问。
设计原则：所有模块不直接读环境变量，统一通过 settings 获取配置。

核心内容：
    - 加载 .env 文件
    - 暴露 DashScope、Ollama、Tavily、LangSmith、路径等配置
    - 提供 get_llm()、get_embedding()、get_reranker() 等工厂函数
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# ========================================
# 加载 .env 文件
# ========================================
# 项目根目录（settings.py 位于 app/config/，向上回溯两级到项目根）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"

if _ENV_FILE.exists():
    load_dotenv(dotenv_path=_ENV_FILE)


# ========================================
# DashScope 配置（主用：LLM + Embedding + Rerank）
# ========================================
DASHSCOPE_API_KEY: Optional[str] = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL: str = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
DASHSCOPE_MODEL: str = os.getenv("DASHSCOPE_MODEL", "qwen3.5-plus")
DASHSCOPE_EMBED_MODEL: str = os.getenv("DASHSCOPE_EMBED_MODEL", "text-embedding-v4")
DASHSCOPE_RERANK_MODEL: str = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")
# Embedding 输出维度（text-embedding-v4 默认 1024 维）
DASHSCOPE_EMBED_DIMENSION: int = 1024


# ========================================
# Ollama 配置（备选：本地免费）
# ========================================
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:8b")


# ========================================
# Tavily 搜索配置（兜底工具）
# ========================================
TAVILY_API_KEY: Optional[str] = os.getenv("TAVILY_API_KEY")


# ========================================
# LangSmith 追踪配置
# ========================================
# LangChain 框架自动读取以下环境变量：
#   LANGCHAIN_TRACING_V2、LANGCHAIN_API_KEY、LANGCHAIN_ENDPOINT、LANGCHAIN_PROJECT
# 无需在此手动设置，只需确保 .env 中已配置
LANGSMITH_PROJECT: str = os.getenv("LANGCHAIN_PROJECT", "agent_rag_project")


# ========================================
# 项目路径配置
# ========================================
KB_DATA_DIR: str = os.getenv("KB_DATA_DIR", "./data")
KB_UPLOAD_DIR: str = os.getenv("KB_UPLOAD_DIR", "./data/uploads")
KB_VECTOR_DIR: str = os.getenv("KB_VECTOR_DIR", "./data/vector_db")


# ========================================
# 默认检索参数
# ========================================
DEFAULT_TOP_K: int = 5           # 向量检索返回的 chunk 数量
DEFAULT_CHUNK_SIZE: int = 500    # 文本切分 chunk 大小
DEFAULT_CHUNK_OVERLAP: int = 50  # 文本切分重叠字符数


def get_llm(provider: str = "dashscope"):
    """
    获取 LLM 实例的工厂函数

    Args:
        provider: "dashscope"（主用，走 OpenAI 兼容 endpoint）或 "ollama"（备选）

    Returns:
        BaseChatModel: LangChain 对话模型实例

    Raises:
        ValueError: 当 provider 不支持或缺少 API Key 时抛出
    """
    if provider == "dashscope":
        if not DASHSCOPE_API_KEY:
            raise ValueError("DASHSCOPE_API_KEY 未配置，请检查 .env 文件")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
            model=DASHSCOPE_MODEL,
            temperature=0.7,
            # 自动重试 429 错误：DashScope qwen3.5-plus 有 limit_burst_rate 限制
            # 详见 bug_docs/BUG-002_dashscope_rate_limit_429.md
            max_retries=3,
            timeout=120,
        )
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=0.7
        )
    else:
        raise ValueError(f"不支持的 LLM provider: {provider}")


def get_embedding(provider: str = "dashscope"):
    """
    获取 Embedding 实例的工厂函数

    Args:
        provider: "dashscope"（云端，1024 维）或 "ollama"（本地，可变维度）

    Returns:
        Embeddings: LangChain Embedding 实例

    Raises:
        ValueError: 当 provider 不支持或缺少 API Key 时抛出
    """
    if provider == "dashscope":
        if not DASHSCOPE_API_KEY:
            raise ValueError("DASHSCOPE_API_KEY 未配置，请检查 .env 文件")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
            model=DASHSCOPE_EMBED_MODEL,
            # 禁用 tiktoken 分词：DashScope 兼容模式只接受字符串输入，
            # 而 OpenAIEmbeddings 默认会用 tiktoken 分词后发送 token 列表，导致 400 错误
            check_embedding_ctx_length=False,
        )
    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_EMBEDDING_MODEL
        )
    else:
        raise ValueError(f"不支持的 Embedding provider: {provider}")
