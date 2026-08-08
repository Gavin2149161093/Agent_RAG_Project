"""
Agent 工具模块：知识库检索工具、网络搜索工具

对外暴露：
    - search_knowledge_base: 知识库检索工具（@tool，混合检索策略）
    - search_knowledge_base_with_strategy: 知识库检索工具（支持指定策略）
    - web_search: 网络搜索工具（@tool，Tavily 兜底）
    - format_search_results: 网络搜索格式化函数（供节点直接调用）
"""

from app.tools.kb_tool import search_knowledge_base, search_knowledge_base_with_strategy
from app.tools.search_tool import web_search, format_search_results

__all__ = [
    "search_knowledge_base",
    "search_knowledge_base_with_strategy",
    "web_search",
    "format_search_results",
]
