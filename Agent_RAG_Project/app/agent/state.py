"""
Agent 状态定义模块

职责：定义 LangGraph 状态图中各节点共享的状态结构。

设计说明：
    AgentState 使用 TypedDict + Annotated 定义，LangGraph 会在节点间传递并合并状态。
    多轮对话记忆通过两种机制实现：
    1. chat_history: 用 add_messages reducer 显式累积对话历史（跨轮保留）
    2. MemorySaver + thread_id: LangGraph 内置的检查点机制，自动持久化整个状态

    关键：chat_history 字段使用 Annotated[List[BaseMessage], add_messages]，
    这样 LangGraph 在合并状态时会调用 add_messages reducer 追加消息，
    而不是覆盖。否则每轮返回的 chat_history 会覆盖上一轮的累积结果。

状态流转：
    用户提问 → retrieve_node(填充 documents)
              → grade_node(填充 need_search)
              → [条件分支]
                ├─ need_search=True → search_node(填充 search_results) → generate_node
                └─ need_search=False → generate_node
              → generate_node(填充 answer, sources, chat_history)
              → END
"""

from typing import List, Optional, Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Agent 状态定义

    在 LangGraph 状态图的各节点之间传递的数据结构。

    Attributes:
        question: 用户当前提问
        documents: 检索到的相关文档片段（来自知识库）
        answer: LLM 生成的回答
        sources: 引用来源列表（文件名、URL、页码等元数据）
        need_search: 是否需要调用搜索工具兜底（由 grade_node 判断）
        chat_history: 对话历史（用 add_messages reducer 累积，跨轮保留）
        search_results: 搜索工具返回的结果（兜底时使用，标注"来自网络"）
        source_type: 当前回答的来源类型（"knowledge_base" 或 "web"）
        retrieved_context: 最终用于生成回答的上下文文本（知识库或网络内容）
        iteration: 当前迭代次数（防止搜索节点循环）
    """
    question: str
    documents: List[Document]
    answer: str
    sources: List[dict]
    need_search: bool
    # 使用 add_messages reducer：LangGraph 合并状态时会追加而非覆盖
    # 这是实现多轮记忆的关键 —— 每轮返回的 chat_history 会被追加到已有历史
    chat_history: Annotated[List[BaseMessage], add_messages]
    search_results: Optional[str]
    source_type: str  # "knowledge_base" 或 "web"
    retrieved_context: str  # 最终送入 LLM 的上下文
    iteration: int  # 迭代计数（防循环）
