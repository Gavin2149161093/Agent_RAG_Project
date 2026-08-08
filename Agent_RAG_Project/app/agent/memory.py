"""
多轮对话记忆管理模块

职责：使用 LangGraph 的 MemorySaver + thread_id 实现多轮对话记忆。
"""

from langgraph.checkpoint.memory import MemorySaver


def get_memory_saver() -> MemorySaver:
    """
    返回内存级别的记忆存储器

    Returns:
        MemorySaver: LangGraph 记忆存储器，用于保存对话状态
    """
    # TODO: 返回 MemorySaver 实例
    return MemorySaver()
