"""
网络搜索工具模块

职责：基于 Tavily Search API 提供网络搜索能力，作为知识库无法回答时的兜底方案。
依赖：tavily-python（Tavily Search API）、langchain-community（TavilySearchResults）

使用方式：
    from app.tools.search_tool import web_search
    # 作为 LangChain Tool 调用
    result = web_search.invoke("2024 年最新 AI 新闻")
    # 或在 Agent 中作为工具使用

设计说明：
    - 搜索结果会明确标注"[来自网络]"前缀
    - 默认返回 top 3 条搜索结果
    - 需要 TAVILY_API_KEY 环境变量
"""

from typing import List

from langchain_core.tools import tool

from app.config.settings import TAVILY_API_KEY


def _tavily_search(query: str, max_results: int = 3) -> List[dict]:
    """
    底层 Tavily 搜索函数（非 @tool，供节点直接调用）

    Args:
        query: 搜索查询语句
        max_results: 返回的最大结果数，默认 3

    Returns:
        List[dict]: 搜索结果列表，每个 dict 包含 'title'、'url'、'content' 字段

    Raises:
        RuntimeError: 当 TAVILY_API_KEY 未配置或搜索失败时抛出
    """
    if not TAVILY_API_KEY:
        raise RuntimeError(
            "TAVILY_API_KEY 未配置，无法调用网络搜索。请检查 .env 文件。"
        )

    # 使用 langchain_community 的 TavilySearchResults 封装
    # 注意：langchain-community 处于弃用阶段，但 TavilySearchResults 仍可正常使用
    from langchain_community.tools.tavily_search import TavilySearchResults

    search = TavilySearchResults(max_results=max_results, api_key=TAVILY_API_KEY)
    results = search.invoke(query)
    return results


def format_search_results(query: str, max_results: int = 3) -> str:
    """
    执行网络搜索并格式化结果（标注"来自网络"）

    Args:
        query: 搜索查询语句
        max_results: 返回的最大结果数

    Returns:
        str: 格式化后的搜索结果文本，每条结果标注 [来自网络] + 来源 URL
    """
    results = _tavily_search(query, max_results=max_results)

    if not results:
        return "(网络搜索未返回结果)"

    formatted = []
    for i, item in enumerate(results, start=1):
        # Tavily 返回的每条结果包含 url、content 字段（title 可能为空）
        url = item.get("url", "")
        content = item.get("content", "").strip()
        title = item.get("title", "")

        # 拼接来源标签：[来自网络 i: URL]
        tag = f"[来自网络 {i}"
        if title:
            tag += f" | {title}"
        if url:
            tag += f" | {url}"
        tag += "]"

        formatted.append(f"{tag}\n{content}")

    return "\n\n".join(formatted)


@tool
def web_search(query: str) -> str:
    """
    在网络搜索信息，作为知识库的兜底方案。
    当知识库中没有相关内容，或用户询问最新信息、时事新闻时，调用此工具。
    返回结果会标注"[来自网络]"，便于区分知识库内容和网络内容。

    Args:
        query: 搜索查询语句

    Returns:
        str: 搜索到的网络内容（每条结果标注 [来自网络] + 来源 URL）
    """
    return format_search_results(query, max_results=3)
