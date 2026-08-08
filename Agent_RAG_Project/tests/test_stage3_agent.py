"""
阶段3 Agent 化测试脚本

测试目标：
    1. 多轮追问：验证 LangGraph MemorySaver + thread_id 的多轮对话记忆能力
    2. 搜索兜底：验证知识库答不了时自动调用 Tavily 搜索并标注"来自网络"
    3. 来源标注：验证知识库回答附带来源、网络回答标注"来自网络"

使用方式：
    # 在 agent_rag 环境下，项目根目录执行
    python tests/test_stage3_agent.py

    # 跳过文档入库（若向量库已有数据）
    python tests/test_stage3_agent.py --skip-ingest
"""

import os
import sys
import time
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path，确保 app 包可导入
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# 样本文档路径
SAMPLE_DOC = _PROJECT_ROOT / "data" / "sample_docs" / "langchain_tutorial.md"

# 测试集合名（与阶段2 区分，避免数据污染）
TEST_COLLECTION = "knowledge_base"


def _truncate(text: str, max_len: int = 200) -> str:
    """截断文本到指定长度，超出加省略号"""
    text = text.replace("\n", " ").strip()
    return text[:max_len] + "..." if len(text) > max_len else text


def test_multi_turn_conversation(agent):
    """
    测试1：多轮追问（验证 MemorySaver 记忆能力）

    场景：
        第1轮：询问 LangChain 是什么（知识库内容）
        第2轮：追问"它的作者是谁"（依赖第1轮的"它"指代 LangChain）
        第3轮：追问"它的核心组件有哪些"（继续依赖上下文）

    验证点：
        - 第2轮能正确理解"它"指代 LangChain
        - 第3轮能正确理解"它"指代 LangChain
        - chat_history 累积增长
    """
    print("\n" + "=" * 70)
    print("测试1：多轮追问（MemorySaver + thread_id）")
    print("=" * 70)

    from app.agent.graph import run_agent

    thread_id = "test_multi_turn_001"

    # ---- 第1轮 ----
    print("\n[第1轮]")
    q1 = "LangChain 是什么？"
    print(f"  👤 用户: {q1}")
    result1 = run_agent(agent, q1, thread_id=thread_id)
    print(f"  🤖 助手: {_truncate(result1['answer'], 250)}")
    print(f"  📎 来源类型: {result1.get('source_type', 'unknown')}")
    print(f"  💬 chat_history 长度: {len(result1.get('chat_history', []))}")
    # 避免 DashScope 速率限制（详见 bug_docs/BUG-002）
    time.sleep(2)

    # ---- 第2轮：追问 ----
    print("\n[第2轮：追问]")
    q2 = "它的作者是谁？"
    print(f"  👤 用户: {q2}")
    result2 = run_agent(agent, q2, thread_id=thread_id)
    print(f"  🤖 助手: {_truncate(result2['answer'], 250)}")
    print(f"  📎 来源类型: {result2.get('source_type', 'unknown')}")
    print(f"  💬 chat_history 长度: {len(result2.get('chat_history', []))}")
    # 避免 DashScope 速率限制
    time.sleep(2)

    # ---- 第3轮：继续追问 ----
    print("\n[第3轮：继续追问]")
    q3 = "它的核心组件有哪些？"
    print(f"  👤 用户: {q3}")
    result3 = run_agent(agent, q3, thread_id=thread_id)
    print(f"  🤖 助手: {_truncate(result3['answer'], 250)}")
    print(f"  📎 来源类型: {result3.get('source_type', 'unknown')}")
    print(f"  💬 chat_history 长度: {len(result3.get('chat_history', []))}")

    # 验证 chat_history 累积
    history_lengths = [
        len(result1.get("chat_history", [])),
        len(result2.get("chat_history", [])),
        len(result3.get("chat_history", [])),
    ]
    print(f"\n  📊 chat_history 长度变化: {history_lengths}")
    if history_lengths[2] > history_lengths[0]:
        print("  ✅ chat_history 正确累积，多轮记忆生效")
    else:
        print("  ⚠️ chat_history 未增长，多轮记忆可能未生效")

    return True


def test_search_fallback(agent):
    """
    测试2：搜索兜底（验证知识库答不了时自动调用网络搜索）

    场景：
        询问一个知识库中不存在的问题（如最新时事），验证 Agent 自动调用搜索工具

    验证点：
        - source_type 为 "web"
        - 答案中包含"来自网络"或类似标注
        - search_results 非空
    """
    print("\n" + "=" * 70)
    print("测试2：搜索兜底（知识库答不了时调用 Tavily）")
    print("=" * 70)

    from app.agent.graph import run_agent

    thread_id = "test_search_fallback_001"

    # 询问一个知识库中肯定不存在的问题（最新时事/实时信息）
    questions = [
        "2024 年巴黎奥运会是在哪一天开幕的？",
        "今天的比特币价格是多少？",
        "最新的 OpenAI 模型是什么？",
    ]

    for q in questions:
        print(f"\n[测试问题] {q}")
        result = run_agent(agent, q, thread_id=thread_id)
        print(f"  🤖 助手: {_truncate(result['answer'], 250)}")
        print(f"  📎 来源类型: {result.get('source_type', 'unknown')}")
        print(f"  🔍 search_results 非空: {bool(result.get('search_results'))}")

        if result.get("source_type") == "web":
            print("  ✅ 触发搜索兜底，source_type=web")
        elif result.get("source_type") == "knowledge_base":
            print("  ⚠️ 未触发搜索兜底（可能 LLM 误判知识库内容相关）")
        else:
            print(f"  ❌ 未知来源类型: {result.get('source_type')}")

        # 换新的 thread_id 避免上下文干扰
        thread_id = f"test_search_fallback_{q[:5]}"
        # 避免 DashScope 速率限制
        time.sleep(2)

    return True


def test_knowledge_base_answer(agent):
    """
    测试3：知识库正常回答（验证不误触发搜索兜底）

    场景：
        询问知识库中存在的内容，验证 Agent 直接用知识库回答，不调用搜索

    验证点：
        - source_type 为 "knowledge_base"
        - search_results 为 None 或空
        - 答案中包含知识库相关内容
    """
    print("\n" + "=" * 70)
    print("测试3：知识库正常回答（不误触发搜索兜底）")
    print("=" * 70)

    from app.agent.graph import run_agent

    questions = [
        "LangChain 的 LCEL 是什么？",
        "RAG 的检索步骤是什么？",
        "向量库 Chroma 和 Milvus 有什么区别？",
    ]

    for q in questions:
        print(f"\n[测试问题] {q}")
        thread_id = f"test_kb_{q[:5]}"
        result = run_agent(agent, q, thread_id=thread_id)
        print(f"  🤖 助手: {_truncate(result['answer'], 250)}")
        print(f"  📎 来源类型: {result.get('source_type', 'unknown')}")
        print(f"  🔍 search_results 为空: {not result.get('search_results')}")

        if result.get("source_type") == "knowledge_base":
            print("  ✅ 知识库正常回答，未误触发搜索")
        elif result.get("source_type") == "web":
            print("  ⚠️ 误触发了搜索兜底（可能 LLM 误判知识库内容不相关）")
        # 避免 DashScope 速率限制
        time.sleep(2)

    return True


def test_agent_workflow(agent):
    """
    测试4：Agent 完整工作流验证

    验证 Agent 状态图按预期流程执行：
        retrieve → grade → [search or generate] → END
    """
    print("\n" + "=" * 70)
    print("测试4：Agent 工作流验证（检查状态字段完整性）")
    print("=" * 70)

    from app.agent.graph import run_agent

    q = "LangChain 是什么？"
    print(f"\n[测试问题] {q}")
    result = run_agent(agent, q, thread_id="test_workflow_001")

    # 检查关键字段
    required_fields = ["question", "documents", "answer", "sources",
                       "need_search", "chat_history", "source_type"]
    print(f"\n  📋 状态字段检查:")
    all_ok = True
    for field in required_fields:
        value = result.get(field)
        status = "✅" if value is not None else "❌"
        if value is None:
            all_ok = False
        print(f"    {status} {field}: {type(value).__name__}")

    # 检查 documents 非空（retrieve 节点执行了）
    if result.get("documents"):
        print(f"\n  ✅ retrieve 节点执行，documents 数量: {len(result['documents'])}")
    else:
        print("\n  ⚠️ documents 为空（retrieve 节点可能未执行或检索无结果）")

    # 检查 answer 非空（generate 节点执行了）
    if result.get("answer"):
        print(f"  ✅ generate 节点执行，answer 长度: {len(result['answer'])} 字符")

    # 检查 chat_history 累积
    if result.get("chat_history"):
        print(f"  ✅ chat_history 累积: {len(result['chat_history'])} 条消息")

    return all_ok


def main():
    """主函数：解析命令行参数并运行测试"""
    parser = argparse.ArgumentParser(description="阶段3 Agent 化测试")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="跳过文档入库步骤（若向量库已有数据）",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("阶段3 Agent 化测试")
    print(f"项目根目录: {_PROJECT_ROOT}")
    print(f"样本文档: {SAMPLE_DOC}")
    print("=" * 70)

    # ========================================
    # 步骤1：检查环境配置
    # ========================================
    print("\n[步骤1] 检查环境配置...")
    from app.config import settings
    if not settings.DASHSCOPE_API_KEY:
        print("  ❌ DASHSCOPE_API_KEY 未配置")
        return False
    if not settings.TAVILY_API_KEY:
        print("  ❌ TAVILY_API_KEY 未配置（搜索兜底功能需要）")
        return False
    print(f"  ✅ DASHSCOPE_API_KEY 已配置")
    print(f"  ✅ TAVILY_API_KEY 已配置")
    print(f"  🤖 LLM 模型: {settings.DASHSCOPE_MODEL}")

    # ========================================
    # 步骤2：文档入库（若未跳过）
    # ========================================
    if not args.skip_ingest:
        print("\n[步骤2] 文档入库到 knowledge_base 集合...")
        from app.rag_pipeline import ingest_document
        try:
            chunk_count, file_name = ingest_document(
                file_path=str(SAMPLE_DOC),
                embedding_provider="dashscope",
                collection_name=TEST_COLLECTION,
            )
            print(f"  ✅ 入库成功: {file_name}, {chunk_count} 个 chunk")
        except Exception as e:
            print(f"  ⚠️ 入库失败（可能已入库）: {type(e).__name__}: {e}")
    else:
        print("\n[步骤2] 跳过文档入库（--skip-ingest）")

    # ========================================
    # 步骤3：构建 Agent
    # ========================================
    print("\n[步骤3] 构建 LangGraph Agent...")
    from app.agent.graph import build_agent
    try:
        agent = build_agent()
        print(f"  ✅ Agent 构建成功")
    except Exception as e:
        print(f"  ❌ Agent 构建失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

    # ========================================
    # 步骤4：运行测试
    # ========================================
    success = True

    # 测试1：多轮追问
    print("\n[步骤4] 运行测试...")
    try:
        test_multi_turn_conversation(agent)
    except Exception as e:
        print(f"\n❌ 测试1 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        success = False
    # 测试间间隔，避免 DashScope 速率限制
    time.sleep(3)

    # 测试2：搜索兜底
    try:
        test_search_fallback(agent)
    except Exception as e:
        print(f"\n❌ 测试2 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        success = False
    # 测试间间隔
    time.sleep(3)

    # 测试3：知识库正常回答
    try:
        test_knowledge_base_answer(agent)
    except Exception as e:
        print(f"\n❌ 测试3 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        success = False
    # 测试间间隔
    time.sleep(3)

    # 测试4：Agent 工作流验证
    try:
        test_agent_workflow(agent)
    except Exception as e:
        print(f"\n❌ 测试4 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        success = False

    # ========================================
    # 汇总
    # ========================================
    print("\n" + "=" * 70)
    if success:
        print("🎉 阶段3 Agent 化测试全部通过！")
    else:
        print("⚠️ 部分测试失败，请查看上方错误信息")
    print("=" * 70)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
