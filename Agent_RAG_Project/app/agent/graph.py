"""
Agent 状态图构建模块

职责：用 LangGraph 的 StateGraph 组装节点和边，编译为可执行的 Agent。

Agent 流程图：
    用户提问
       │
       ▼
    [retrieve_node] ──检索知识库（hybrid 混合检索）──→ documents
       │
       ▼
    [grade_node] ──LLM 判断检索结果相关性──→ need_search
       │
       │ need_search=False         │ need_search=True
       ▼                           ▼
    [generate_node]             [search_node]（Tavily 网络搜索）
       │                           │
       │                           ▼
       │                       [generate_node]
       │                           │
       └───────────────────────────┤
                                   ▼
                                  END
                             （返回答案 + 来源标注）

多轮记忆机制：
    通过 MemorySaver + thread_id 实现检查点持久化。
    每次调用 agent 时传入 configurable={"thread_id": xxx}，
    LangGraph 会自动保存和恢复状态（包括 chat_history）。

使用方式：
    from app.agent.graph import build_agent, run_agent
    # 构建一次，多次调用
    agent = build_agent()
    # 单轮调用
    result = run_agent(agent, "LangChain 是什么？", thread_id="user_001")
    # 多轮追问（同 thread_id 自动继承上下文）
    result2 = run_agent(agent, "它的作者是谁？", thread_id="user_001")
"""

from typing import Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.agent.state import AgentState
from app.agent.nodes import (
    retrieve_node,
    grade_node,
    generate_node,
    search_node,
)
from app.config.logger import get_logger

logger = get_logger("agent.graph")


# 全局 MemorySaver 实例（内存级，进程退出后丢失）
# 生产环境可替换为 SqliteSaver 或 PostgresSaver 实现持久化
_GLOBAL_MEMORY_SAVER: Optional[MemorySaver] = None


def get_memory_saver() -> MemorySaver:
    """
    返回全局 MemorySaver 实例（单例模式）

    Returns:
        MemorySaver: LangGraph 内存级记忆存储器
    """
    global _GLOBAL_MEMORY_SAVER
    if _GLOBAL_MEMORY_SAVER is None:
        _GLOBAL_MEMORY_SAVER = MemorySaver()
    return _GLOBAL_MEMORY_SAVER


def decide_to_search(state: AgentState) -> str:
    """
    条件判断函数：根据 need_search 决定下一步走搜索节点还是生成节点

    Args:
        state: 当前 Agent 状态

    Returns:
        str: "search"（调用网络搜索兜底）或 "generate"（直接生成回答）
    """
    if state.get("need_search", False):
        return "search"
    return "generate"


def build_agent(checkpointer=None):
    """
    构建 Agent 状态图并编译

    Args:
        checkpointer: LangGraph 检查点存储器，用于多轮记忆。
                      若为 None，则使用全局 MemorySaver。

    Returns:
        CompiledGraph: 编译后的可执行 Agent 图
    """
    # 创建状态图
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("search", search_node)
    workflow.add_node("generate", generate_node)

    # 设置入口：从 retrieve 节点开始
    workflow.set_entry_point("retrieve")

    # 添加普通边：retrieve → grade
    workflow.add_edge("retrieve", "grade")

    # 添加条件边：grade → search 或 grade → generate
    workflow.add_conditional_edges(
        "grade",
        decide_to_search,
        {
            "search": "search",
            "generate": "generate",
        },
    )

    # 添加普通边：search → generate（搜索后进入生成节点）
    workflow.add_edge("search", "generate")

    # 添加结束边：generate → END
    workflow.add_edge("generate", END)

    # 选择 checkpointer（用于多轮记忆）
    if checkpointer is None:
        checkpointer = get_memory_saver()

    # 编译状态图（传入 checkpointer 启用多轮记忆）
    app_graph = workflow.compile(checkpointer=checkpointer)

    logger.info("Agent 状态图构建并编译完成（4 节点: retrieve/grade/search/generate）")
    return app_graph


def run_agent(
    agent,
    question: str,
    thread_id: str = "default",
    chat_history: Optional[list] = None,
) -> dict:
    """
    运行 Agent 处理用户提问

    Args:
        agent: 编译后的 Agent 图（由 build_agent 返回）
        question: 用户提问
        thread_id: 会话线程 ID（相同 thread_id 共享对话上下文，实现多轮追问）
        chat_history: 初始对话历史（可选，用于预热上下文）

    Returns:
        dict: Agent 最终状态，包含 answer、sources、source_type、chat_history 等字段

    使用示例：
        agent = build_agent()
        # 第一轮
        result1 = run_agent(agent, "LangChain 是什么？", thread_id="user_001")
        # 第二轮追问（自动继承第一轮上下文）
        result2 = run_agent(agent, "它的作者是谁？", thread_id="user_001")
    """
    # 构造初始状态
    initial_state = {
        "question": question,
        "documents": [],
        "answer": "",
        "sources": [],
        "need_search": False,
        "chat_history": chat_history or [],
        "search_results": None,
        "source_type": "",
        "retrieved_context": "",
        "iteration": 0,
    }

    # 调用 Agent，传入 thread_id 用于多轮记忆
    config = {"configurable": {"thread_id": thread_id}}
    final_state = agent.invoke(initial_state, config=config)

    return final_state


def reset_memory(thread_id: str = "default"):
    """
    重置指定会话的记忆（清空对话历史）

    Args:
        thread_id: 会话线程 ID

    Note:
        由于 MemorySaver 的 API 限制，此函数目前仅作为占位符。
        实际重置可通过更换 thread_id 实现（开启新会话）。
    """
    # MemorySaver 没有直接的清空 API，通过更换 thread_id 开启新会话即可
    # 如需真正清空，可使用 agent.checkpointer.reset(thread_id) 或类似方法
    pass
