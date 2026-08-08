"""
Streamlit 应用入口

职责：组装界面，启动个人知识库问答 Agent 应用。

运行方式：
    streamlit run main.py

Bug 修复历史：
    - BUG-004-5: 添加 atexit + signal 钩子，改善 Ctrl+C 退出体验
                 （Streamlit 在 Windows 上对 KeyboardInterrupt 信号处理不完善）
"""

import atexit
import signal
import sys

import streamlit as st

from app.config.logger import get_logger
from app.ui.chat_interface import render_chat
from app.ui.kb_manager import render_kb_manager

logger = get_logger("main")


def _cleanup(*args):
    """
    应用退出时的清理函数

    由 atexit 和 signal 触发，负责：
        1. 记录退出日志
        2. 尝试清理 LangGraph MemorySaver 资源
        3. 调用 sys.exit 确保进程退出
    """
    print("\n[main] 正在清理资源...")
    try:
        # 清理 LangGraph MemorySaver（如有 close 方法）
        try:
            from app.agent.memory import get_memory_saver
            saver = get_memory_saver()
            if hasattr(saver, "close"):
                saver.close()
        except Exception as e:
            # 清理失败不影响退出
            print(f"[main] MemorySaver 清理跳过: {e}")

        logger.info("应用退出，资源清理完成")
    except Exception as e:
        print(f"[main] 清理过程异常: {e}")

    print("[main] 清理完成，退出应用")
    sys.exit(0)


def main():
    """
    应用主函数

    页面布局：
        - 侧边栏：知识库管理（上传/列表/删除/选择性导入/重建索引）
        - 主区域：聊天对话（消息流 + 来源卡片）
    """
    # BUG-004-5 修复：注册退出清理钩子和信号处理
    atexit.register(_cleanup)
    # Windows 上 SIGTERM 可能不可用，用 try/except 包裹
    try:
        signal.signal(signal.SIGINT, _cleanup)
    except (ValueError, OSError):
        # 非主线程或信号不支持时跳过
        pass
    try:
        signal.signal(signal.SIGTERM, _cleanup)
    except (ValueError, OSError, AttributeError):
        # Windows 无 SIGTERM
        pass

    logger.info("应用启动")

    # 页面配置
    st.set_page_config(
        page_title="个人知识库问答 Agent",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 侧边栏：知识库管理
    render_kb_manager()

    # 主区域：聊天对话
    render_chat()


if __name__ == "__main__":
    main()
