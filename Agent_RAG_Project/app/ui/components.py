"""
公共 UI 组件模块

职责：提供可复用的 Streamlit UI 组件。

组件：
    - render_source_card：渲染来源引用卡片（支持知识库/网络两种来源）
    - render_config_panel：渲染配置面板（会话管理、模型信息、退出系统）
    - render_agent_status：渲染 Agent 工作流状态提示
"""

import os
import time

import streamlit as st

from app.config.logger import get_logger

logger = get_logger("ui.components")


def render_source_card(sources: list, source_type: str = "knowledge_base"):
    """
    渲染来源引用卡片

    Args:
        sources: 来源列表，每个元素是 dict，包含 source、index、type 等字段
        source_type: 来源类型，"knowledge_base" 或 "web"
    """
    if not sources:
        return

    # 根据来源类型选择图标和标题
    if source_type == "web":
        icon = "🌐"
        title = "网络来源"
    else:
        icon = "📄"
        title = "知识库来源"

    with st.expander(f"{icon} 引用来源（{title}）", expanded=False):
        for src in sources:
            idx = src.get("index", "?")
            if src.get("type") == "web" or source_type == "web":
                # 网络来源：展示 URL
                url = src.get("url", "")
                if url:
                    st.markdown(f"{idx}. 🔗 [{url}]({url})")
                else:
                    st.markdown(f"{idx}. 🌐 网络搜索结果")
            else:
                # 知识库来源：展示文件名
                source_name = src.get("source", "未知文档")
                line = f"{idx}. 📄 `{source_name}`"
                # 如有 rerank 分数则附加显示
                if "rerank_score" in src:
                    line += f"  （rerank: {src['rerank_score']:.4f}）"
                st.markdown(line)


def render_config_panel():
    """
    渲染配置面板（侧边栏底部）

    展示当前模型配置与会话管理操作：
        - 当前 LLM 模型
        - Embedding 模型
        - 评估模式
        - 新建会话按钮（清空对话历史）
        - 退出系统按钮（强制结束整个进程，BUG-004-5）
    """
    with st.sidebar:
        st.divider()
        st.subheader("⚙️ 当前配置")

        # 读取配置（延迟导入避免循环依赖）
        try:
            from app.config.settings import (
                DASHSCOPE_MODEL,
                DASHSCOPE_EMBED_MODEL,
                DASHSCOPE_RERANK_MODEL,
            )
            from app.agent.nodes import GRADE_MODE

            st.markdown(f"**LLM 模型：** `{DASHSCOPE_MODEL}`")
            st.markdown(f"**Embedding：** `{DASHSCOPE_EMBED_MODEL}`")
            st.markdown(f"**Rerank：** `{DASHSCOPE_RERANK_MODEL}`")
            st.markdown(f"**评估模式：** `{GRADE_MODE}`")
        except Exception as e:
            st.warning(f"配置读取失败: {e}")
            logger.error(f"配置读取失败: {e}")

        # 会话管理
        st.markdown("---")
        if st.button("🔄 新建会话", use_container_width=True, help="清空当前对话历史，开始新会话"):
            # 通过更换 thread_id 实现新会话
            new_thread_id = f"session_{int(time.time())}"
            st.session_state.thread_id = new_thread_id
            st.session_state.messages = []
            logger.info(f"用户开启新会话: {new_thread_id}")
            st.success(f"已开启新会话：{new_thread_id}")
            st.rerun()

        # BUG-004-5 修复：退出系统按钮
        # 用户建议：点击后结束所有进程，退出系统
        # 使用 os._exit(0) 强制退出整个进程（包括 Streamlit 子进程）
        if st.button("🚪 退出系统", use_container_width=True, help="结束应用进程并释放端口"):
            st.session_state["_confirm_exit"] = True

        if st.session_state.get("_confirm_exit", False):
            st.warning("⚠️ 确认退出系统？所有对话历史将丢失！")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("确认退出", type="primary", use_container_width=True):
                    logger.info("用户点击退出系统，正在结束进程...")
                    st.success("正在退出系统，请稍候...")
                    # 强制退出整个进程（包括 Streamlit 子进程）
                    # os._exit 会立即终止，不触发 atexit 钩子，但能确保端口释放
                    os._exit(0)
            with col2:
                if st.button("取消", use_container_width=True):
                    st.session_state["_confirm_exit"] = False
                    st.rerun()


def render_agent_status(status: str = ""):
    """
    渲染 Agent 工作流状态提示（在 chat 界面顶部展示当前节点）

    Args:
        status: 状态文本，如 "正在检索知识库..."、"触发网络搜索兜底..."
    """
    if status:
        st.info(f"🔄 {status}")
