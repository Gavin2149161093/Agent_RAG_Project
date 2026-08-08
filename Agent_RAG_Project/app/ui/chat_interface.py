"""
聊天对话界面模块

职责：渲染 Streamlit 聊天界面，处理用户输入和 Agent 响应。

核心组件：
    - st.chat_message：渲染消息气泡
    - st.session_state：管理对话历史（messages 列表，存 [{role, content, sources, source_type}]）
    - st.chat_input：用户输入框
    - @st.cache_resource：缓存 Agent 实例，避免每次 rerun 重建

多轮记忆机制：
    - LangGraph MemorySaver + thread_id：跨轮次自动累积对话历史
    - st.session_state.messages：用于在 UI 上回显历史消息
    - 新建会话：通过更换 thread_id + 清空 messages 实现
"""

import time
import streamlit as st

from app.config.logger import get_logger
from app.ui.components import render_source_card, render_config_panel

logger = get_logger("ui.chat")


def _init_session_state():
    """初始化 session_state 中的会话相关字段"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        # 默认会话 ID（首次启动时生成）
        st.session_state.thread_id = f"session_{int(time.time())}"


@st.cache_resource(show_spinner="🔄 正在初始化 Agent...")
def _get_agent():
    """
    获取缓存的 Agent 实例（全局单例）

    使用 @st.cache_resource 装饰器，确保 Agent 只构建一次，
    避免每次 Streamlit rerun 都重新编译 LangGraph 状态图。

    Returns:
        CompiledGraph: 编译后的 Agent 图
    """
    from app.agent.graph import build_agent
    return build_agent()


def render_chat():
    """
    渲染聊天对话界面

    包含：
        - 页面标题与说明
        - 对话历史展示（含来源卡片）
        - 用户输入框
        - Agent 响应处理（带 spinner）
        - 来源类型标识（知识库/网络）
    """
    # 初始化 session_state
    _init_session_state()

    # 页面标题
    st.title("📚 个人知识库问答 Agent")
    st.caption(
        f"🆔 当前会话：`{st.session_state.thread_id}` | "
        "支持多轮追问，知识库答不了时自动搜索网络"
    )

    # 渲染配置面板（侧边栏底部）
    render_config_panel()

    # 展示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # 如果有来源信息，渲染来源卡片
            if message.get("sources"):
                source_type = message.get("source_type", "knowledge_base")
                render_source_card(message["sources"], source_type)
            # 来源类型徽章
            if message["role"] == "assistant":
                source_type = message.get("source_type", "")
                if source_type == "web":
                    st.caption("🌐 本回答来自网络搜索")
                elif source_type == "knowledge_base":
                    st.caption("📄 本回答来自知识库")

    # 用户输入
    if prompt := st.chat_input("请输入你的问题..."):
        # 1. 渲染用户消息
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. 保存用户消息到历史
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })

        # 记录用户提问（截断长问题，避免日志过长）
        logger.info(f"用户提问 (thread={st.session_state.thread_id}): {prompt[:100]}")

        # 3. 调用 Agent 生成回答
        with st.chat_message("assistant"):
            with st.spinner("🤔 思考中..."):
                start_time = time.time()
                try:
                    agent = _get_agent()
                    from app.agent.graph import run_agent
                    result = run_agent(
                        agent,
                        question=prompt,
                        thread_id=st.session_state.thread_id,
                    )

                    answer = result.get("answer", "(Agent 未返回答案)")
                    sources = result.get("sources", [])
                    source_type = result.get("source_type", "knowledge_base")

                    # 记录 Agent 响应（含来源类型和耗时）
                    elapsed = time.time() - start_time
                    logger.info(
                        f"Agent 响应完成 (来源: {source_type}, "
                        f"耗时: {elapsed:.2f}s, 来源数: {len(sources)})"
                    )

                    # 渲染回答
                    st.markdown(answer)

                    # 渲染来源卡片
                    if sources:
                        render_source_card(sources, source_type)

                    # 来源类型徽章
                    if source_type == "web":
                        st.caption("🌐 本回答来自网络搜索")
                    elif source_type == "knowledge_base":
                        st.caption("📄 本回答来自知识库")

                    # 保存助手消息到历史
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "source_type": source_type,
                    })

                except Exception as e:
                    elapsed = time.time() - start_time
                    error_msg = f"❌ Agent 调用失败：{type(e).__name__}: {e}"
                    logger.error(
                        f"Agent 调用失败 (耗时: {elapsed:.2f}s): "
                        f"{type(e).__name__}: {e}"
                    )
                    st.error(error_msg)
                    # 同时将错误信息保存到历史，便于后续排查
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": [],
                        "source_type": "error",
                    })
