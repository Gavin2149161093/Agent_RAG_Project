"""
Agent 节点定义模块

职责：定义 LangGraph 状态图中的各个节点处理函数。

节点说明：
    - retrieve_node: 检索知识库（使用阶段2 的 hybrid 混合检索）
    - grade_node: 评估检索结果相关性，判断是否需要兜底搜索
    - search_node: 调用 Tavily 网络搜索兜底（标注"来自网络"）
    - generate_node: 基于检索结果（知识库或网络）生成回答，支持多轮对话上下文

状态流转：
    retrieve_node → grade_node → [need_search?]
                                  ├─ True  → search_node → generate_node → END
                                  └─ False → generate_node → END
"""

from typing import Dict, List
import time

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.agent.state import AgentState
from app.rag_pipeline import retrieve_with_strategy, STRATEGY_HYBRID
from app.config.settings import get_llm
from app.config.logger import get_logger
from app.tools.search_tool import format_search_results

logger = get_logger("agent.nodes")


# ========================================
# 默认参数
# ========================================
DEFAULT_COLLECTION = "knowledge_base"
DEFAULT_RETRIEVE_TOP_K = 5

# LLM 调用重试参数（应对 DashScope 速率限制 429）
# 详见 bug_docs/BUG-002_dashscope_rate_limit_429.md
LLM_MAX_RETRIES = 4       # 最大重试次数
LLM_RETRY_INTERVAL = 8    # 每次重试间隔（秒）

# grade_node 评估模式：
# - "rule": 规则判断（不调用 LLM，根据文档数量判断，默认）
# - "llm":  LLM 判断（调用 LLM 评估相关性，精度高但消耗 API 配额）
# 规则判断可避免 DashScope 速率限制问题（详见 BUG-002）
GRADE_MODE = "rule"


def _invoke_chain_with_retry(chain, inputs: dict, node_name: str = "") -> str:
    """
    带重试的 LLM 调用包装函数

    当遇到 RateLimitError（429）或 APITimeoutError（超时）时，
    等待 LLM_RETRY_INTERVAL 秒后重试。最多重试 LLM_MAX_RETRIES 次。

    Args:
        chain: LangChain 链（prompt | llm | parser）
        inputs: 链的输入参数
        node_name: 调用节点名（用于日志标识）

    Returns:
        str: LLM 生成的文本

    Raises:
        Exception: 重试次数用尽后仍失败则抛出最后一次异常
    """
    last_exception = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            return chain.invoke(inputs)
        except Exception as e:
            last_exception = e
            # 检查是否为可重试错误（速率限制或超时）
            error_type = type(e).__name__
            error_str = str(e)
            is_rate_limit = "RateLimit" in error_type or "429" in error_str
            is_timeout = "Timeout" in error_type or "timed out" in error_str

            if is_rate_limit or is_timeout:
                reason = "速率限制 429" if is_rate_limit else "请求超时"
                logger.warning(
                    f"[{node_name}] 遇到{reason}，"
                    f"第 {attempt}/{LLM_MAX_RETRIES} 次重试，"
                    f"等待 {LLM_RETRY_INTERVAL} 秒..."
                )
                time.sleep(LLM_RETRY_INTERVAL)
            else:
                # 非可重试错误，直接抛出
                raise
    # 重试用尽，抛出最后一次异常
    raise last_exception


# ========================================
# 评估节点的 Prompt（判断检索结果相关性）
# ========================================
_GRADE_SYSTEM_TEMPLATE = """你是一个相关性评估助手。请判断以下检索到的文档片段是否足以回答用户的问题。

判断标准：
- 如果文档片段中包含与问题直接相关的信息，回答 "yes"
- 如果文档片段与问题无关，或信息不足以回答问题，回答 "no"
- 只回答 "yes" 或 "no"，不要输出其他内容

用户问题：{question}

检索到的文档片段：
{documents}
"""

_GRADE_USER_TEMPLATE = """请判断上述文档片段是否足以回答用户问题。只回答 "yes" 或 "no"。"""


# ========================================
# 生成节点的 Prompt（基于上下文生成回答）
# ========================================
_GENERATE_SYSTEM_TEMPLATE = """你是一个智能知识库问答助手。请基于以下上下文回答用户问题。

要求：
1. 如果上下文中包含相关信息，请基于上下文回答，并在回答末尾标注来源
2. 如果上下文来自网络（标注了 [来自网络]），请在回答中明确说明"以下信息来自网络搜索"
3. 如果上下文中没有相关信息，请坦诚回答"无法回答该问题"，不要编造
4. 如果有对话历史，请结合上下文理解用户可能存在的追问意图

对话历史：
{chat_history}

上下文：
{context}
"""

_GENERATE_USER_TEMPLATE = """问题：{question}"""


def _format_documents_for_grade(documents: List[Document]) -> str:
    """
    将 Document 列表格式化为评估节点所需的文本

    Args:
        documents: 检索到的文档片段列表

    Returns:
        str: 格式化后的文档文本
    """
    if not documents:
        return "(未检索到任何文档)"
    formatted = []
    for i, doc in enumerate(documents, start=1):
        formatted.append(f"[文档{i}]\n{doc.page_content}")
    return "\n\n".join(formatted)


# 规则判断模式的关键词匹配阈值
# 当问题关键词在文档中的匹配率低于此阈值时，判定为不相关，触发搜索兜底
KEYWORD_MATCH_THRESHOLD = 0.3

# 常见停用词（中文 + 英文），用于关键词提取时过滤
_STOP_WORDS = {
    "的", "是", "在", "哪", "什么", "怎么", "如何", "有", "和", "与", "及",
    "或", "了", "吗", "呢", "吧", "啊", "我", "你", "他", "她", "它", "们",
    "这", "那", "一", "个", "些", "多", "少", "大", "小", "新", "旧", "最",
    "更", "很", "太", "不", "没", "无", "可以", "能", "会", "要", "想",
    "需要", "请问", "请", "告诉", "知道", "了解", "年", "月", "日", "天",
    "the", "is", "are", "was", "were", "what", "how", "who", "when",
    "where", "why", "a", "an", "of", "in", "on", "at", "to", "for",
}


def _keyword_match_score(question: str, documents: List[Document]) -> float:
    """
    计算问题关键词在检索文档中的匹配率（用于规则判断模式）

    通过简单分词 + 停用词过滤提取问题关键词，
    然后检查关键词是否出现在文档内容中。

    Args:
        question: 用户问题
        documents: 检索到的文档片段列表

    Returns:
        float: 匹配率（0.0 ~ 1.0），1.0 表示所有关键词都在文档中找到
    """
    import re

    # 简单分词：提取中文词组、英文单词、数字
    words = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z]+|[0-9]+', question)

    # 过滤停用词和长度为 1 的中文词
    keywords = [w for w in words if w not in _STOP_WORDS and len(w) > 1]

    if not keywords:
        # 没有关键词时，默认相关（可能是简单问候等）
        return 1.0

    # 拼接所有文档内容（转小写便于匹配）
    doc_text = " ".join([doc.page_content for doc in documents]).lower()

    # 计算匹配的关键词数
    matched = 0
    for kw in keywords:
        if kw.lower() in doc_text:
            matched += 1

    return matched / len(keywords)


def _format_documents_for_context(documents: List[Document]) -> str:
    """
    将 Document 列表格式化为生成节点的上下文文本（含来源标注）

    Args:
        documents: 检索到的文档片段列表

    Returns:
        str: 格式化后的上下文文本
    """
    if not documents:
        return "(无相关上下文)"
    formatted = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "未知来源")
        rerank_score = doc.metadata.get("rerank_score")
        tag = f"[来源{i}: {source}"
        if rerank_score is not None:
            tag += f", rerank={rerank_score:.4f}"
        tag += "]"
        formatted.append(f"{tag}\n{doc.page_content}")
    return "\n\n".join(formatted)


def _format_chat_history(chat_history) -> str:
    """
    格式化对话历史为文本（用于生成节点的 Prompt）

    Args:
        chat_history: 对话历史（BaseMessage 列表）

    Returns:
        str: 格式化后的对话历史文本
    """
    if not chat_history:
        return "(无对话历史)"
    formatted = []
    for msg in chat_history[-6:]:  # 只保留最近 3 轮（6 条消息），避免上下文过长
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        formatted.append(f"{role}: {msg.content}")
    return "\n".join(formatted)


def _build_sources_from_documents(documents: List[Document]) -> List[dict]:
    """
    从 Document 列表构建来源信息列表

    Args:
        documents: 检索到的文档片段列表

    Returns:
        List[dict]: 来源信息列表，每个 dict 包含 source、rerank_score 等
    """
    sources = []
    for i, doc in enumerate(documents, start=1):
        source_info = {
            "index": i,
            "source": doc.metadata.get("source", "未知来源"),
            "type": "knowledge_base",
        }
        if "rerank_score" in doc.metadata:
            source_info["rerank_score"] = doc.metadata["rerank_score"]
        sources.append(source_info)
    return sources


def _build_sources_from_web(search_results: str) -> List[dict]:
    """
    从网络搜索结果文本解析来源信息

    Args:
        search_results: 网络搜索结果文本（含 [来自网络] 标注）

    Returns:
        List[dict]: 来源信息列表，每个 dict 包含 type="web" 和原始文本片段
    """
    # 简单解析：按 [来自网络 分割
    sources = []
    parts = search_results.split("[来自网络")
    for i, part in enumerate(parts[1:], start=1):  # 跳过第一段（空或不相关）
        # 提取 URL（如果在标签中）
        url_start = part.find("| http")
        url_end = part.find("]", url_start) if url_start != -1 else -1
        url = part[url_start + 2:url_end].strip() if url_start != -1 and url_end != -1 else ""
        sources.append({
            "index": i,
            "type": "web",
            "url": url,
        })
    return sources


# ========================================
# 节点函数
# ========================================


def retrieve_node(state: AgentState) -> Dict:
    """
    检索节点：从知识库检索相关文档

    使用阶段2 的混合检索策略（向量 + BM25 融合），兼顾语义匹配和关键词匹配。
    如果知识库为空或检索失败，返回空文档列表（由 grade_node 触发搜索兜底）。

    Args:
        state: 当前 Agent 状态

    Returns:
        Dict: 状态更新（documents 和 iteration 字段）
    """
    question = state["question"]
    iteration = state.get("iteration", 0)

    # 调用阶段2 的混合检索
    # 捕获异常：如果知识库为空或检索失败，返回空列表，让 grade_node 触发搜索兜底
    try:
        documents = retrieve_with_strategy(
            question=question,
            strategy=STRATEGY_HYBRID,
            top_k=DEFAULT_RETRIEVE_TOP_K,
            collection_name=DEFAULT_COLLECTION,
        )
    except (ValueError, Exception) as e:
        # 知识库为空或检索异常，返回空列表触发兜底
        logger.warning(f"知识库检索失败，将触发搜索兜底: {type(e).__name__}: {e}")
        documents = []

    return {
        "documents": documents,
        "iteration": iteration + 1,
    }


def grade_node(state: AgentState) -> Dict:
    """
    评估节点：判断检索结果是否足以回答问题

    支持两种评估模式（通过 GRADE_MODE 配置）：
    - "rule"（默认）: 规则判断，不调用 LLM
      - 文档数量 = 0 → need_search=True（触发搜索兜底）
      - 文档数量 > 0 → need_search=False（用知识库回答）
      优点：不消耗 API 配额，避免速率限制
      缺点：精度不如 LLM 判断
    - "llm": LLM 判断，调用 LLM 评估相关性
      - "yes" → need_search=False（知识库足够回答）
      - "no"  → need_search=True（需要网络搜索兜底）
      优点：精度高
      缺点：消耗 API 配额，可能触发速率限制

    Args:
        state: 当前 Agent 状态

    Returns:
        Dict: 状态更新（need_search 字段）
    """
    question = state["question"]
    documents = state.get("documents", [])

    # 如果没有检索到任何文档，直接触发兜底搜索（两种模式通用）
    if not documents:
        return {"need_search": True}

    # 规则判断模式：基于关键词匹配率判断相关性
    if GRADE_MODE == "rule":
        score = _keyword_match_score(question, documents)
        if score < KEYWORD_MATCH_THRESHOLD:
            logger.info(
                f"grade_node 规则判断：关键词匹配率 {score:.2f} < {KEYWORD_MATCH_THRESHOLD}，"
                f"判定为不相关，触发搜索兜底"
            )
            return {"need_search": True}
        else:
            logger.debug(
                f"grade_node 规则判断：关键词匹配率 {score:.2f} >= {KEYWORD_MATCH_THRESHOLD}，"
                f"判定为相关，不触发搜索兜底"
            )
            return {"need_search": False}

    # LLM 判断模式：调用 LLM 评估相关性
    # 构造评估 Prompt
    docs_text = _format_documents_for_grade(documents)
    prompt = ChatPromptTemplate.from_messages([
        ("system", _GRADE_SYSTEM_TEMPLATE),
        ("human", _GRADE_USER_TEMPLATE),
    ])

    # 调用 LLM 评估
    llm = get_llm("dashscope")
    chain = prompt | llm | StrOutputParser()
    grade_result = _invoke_chain_with_retry(
        chain,
        {"question": question, "documents": docs_text},
        node_name="grade_node",
    )

    # 解析评估结果（LLM 可能返回 "yes"/"no" 或包含其他文字）
    grade_lower = grade_result.strip().lower()
    need_search = not grade_lower.startswith("yes")

    return {"need_search": need_search}


def search_node(state: AgentState) -> Dict:
    """
    搜索节点：调用 Tavily 网络搜索兜底

    当 grade_node 判断知识库不足以回答时，调用此节点。
    搜索结果会标注"[来自网络]"前缀，便于后续生成节点区分来源。

    Args:
        state: 当前 Agent 状态

    Returns:
        Dict: 状态更新（search_results 和 source_type 字段）
    """
    question = state["question"]

    # 调用 Tavily 搜索（format_search_results 会自动标注"来自网络"）
    search_results = format_search_results(question, max_results=3)

    return {
        "search_results": search_results,
        "source_type": "web",
    }


def generate_node(state: AgentState) -> Dict:
    """
    生成节点：基于检索结果（知识库或网络）生成回答

    根据状态中的 need_search 和 search_results 决定使用哪种上下文：
    - 如果有 search_results（走了搜索节点），用网络搜索结果作为上下文
    - 否则用知识库检索结果（documents）作为上下文

    生成回答时：
    - 包含对话历史（支持多轮追问）
    - 标注来源（知识库来源或网络来源）
    - 如果来自网络，在回答中明确说明

    Args:
        state: 当前 Agent 状态

    Returns:
        Dict: 状态更新（answer, sources, source_type, retrieved_context, chat_history 字段）
    """
    question = state["question"]
    documents = state.get("documents", [])
    search_results = state.get("search_results")
    chat_history = state.get("chat_history", [])

    # 决定使用哪种上下文
    if search_results:
        # 来自网络搜索
        context_text = search_results
        source_type = "web"
        sources = _build_sources_from_web(search_results)
    else:
        # 来自知识库
        context_text = _format_documents_for_context(documents)
        source_type = "knowledge_base"
        sources = _build_sources_from_documents(documents)

    # 构造生成 Prompt（包含对话历史）
    history_text = _format_chat_history(chat_history)
    prompt = ChatPromptTemplate.from_messages([
        ("system", _GENERATE_SYSTEM_TEMPLATE),
        ("human", _GENERATE_USER_TEMPLATE),
    ])

    # 调用 LLM 生成回答
    llm = get_llm("dashscope")
    chain = prompt | llm | StrOutputParser()
    answer = _invoke_chain_with_retry(
        chain,
        {"context": context_text, "question": question, "chat_history": history_text},
        node_name="generate_node",
    )

    # 附加来源标注
    if source_type == "web":
        answer += "\n\n---\n**📎 本回答来自网络搜索，请注意核实信息准确性。**"
    else:
        # 知识库来源：列出引用的文档
        if sources:
            source_lines = ["\n\n---\n**📎 引用来源（知识库）：**"]
            for src in sources:
                line = f"{src['index']}. {src['source']}"
                if "rerank_score" in src:
                    line += f" [rerank={src['rerank_score']:.4f}]"
                source_lines.append(line)
            answer += "\n".join(source_lines)

    # 更新对话历史：只返回本轮新增的消息（HumanMessage + AIMessage）
    # 由于 chat_history 字段使用了 add_messages reducer，
    # LangGraph 会自动将这些消息追加到已有的 chat_history 中，实现跨轮累积
    new_messages = [HumanMessage(content=question), AIMessage(content=answer)]

    return {
        "answer": answer,
        "sources": sources,
        "source_type": source_type,
        "retrieved_context": context_text,
        "chat_history": new_messages,
    }
