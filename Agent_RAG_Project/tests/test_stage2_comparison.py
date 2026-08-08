"""
阶段2 检索优化对比测试脚本

测试目标：
    对比纯向量检索 vs 混合检索 vs 重排序 vs 完整流程（混合+重排序）的检索质量提升

评估指标：
    1. 关键词命中率：检索到的 chunk 中包含预期关键词的数量
    2. 检索耗时：每种策略的检索时间
    3. Rerank 分数：rerank/full 策略的相关性分数
    4. LLM 生成答案质量（可选）：用相同问题生成答案，对比答案完整度

使用方式：
    # 在 agent_rag 环境下，项目根目录执行
    python tests/test_stage2_comparison.py

    # 跳过文档入库（若向量库已有数据）
    python tests/test_stage2_comparison.py --skip-ingest

    # 跳过 LLM 答案对比（仅对比检索结果）
    python tests/test_stage2_comparison.py --no-llm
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

# 测试集合名（与阶段1 区分，避免数据污染）
TEST_COLLECTION = "test_stage2_comparison"


# ========================================
# 测试用例：问题 + 预期关键词
# ========================================
# 每个测试用例包含：
#   - question: 测试问题
#   - expected_keywords: 预期在检索结果中出现的关键词（用于命中率评估）
#   - category: 问题类型（semantic=语义型, keyword=关键词型, mixed=混合型）
TEST_CASES = [
    {
        "question": "LangChain 是什么？",
        "expected_keywords": ["Harrison Chase", "开源框架", "链式组合", "LLM", "2022"],
        "category": "semantic",
    },
    {
        "question": "LangGraph 的 StateGraph 和 Checkpoint 是什么？",
        "expected_keywords": ["StateGraph", "Checkpoint", "状态图", "Node", "Edge", "状态"],
        "category": "keyword",
    },
    {
        "question": "RAG 的检索步骤是什么？",
        "expected_keywords": ["文档加载", "文本切分", "向量化", "入库", "检索", "生成"],
        "category": "mixed",
    },
    {
        "question": "向量库 Chroma 和 Milvus 有什么区别？",
        "expected_keywords": ["Chroma", "Milvus", "轻量级", "生产级"],
        "category": "mixed",
    },
    {
        "question": "LCEL 表达式语言怎么使用？",
        "expected_keywords": ["LCEL", "管道符", "prompt", "llm", "output_parser"],
        "category": "mixed",
    },
]

# 四种检索策略
STRATEGIES = ["vector", "hybrid", "rerank", "full"]
STRATEGY_LABELS = {
    "vector": "纯向量检索",
    "hybrid": "混合检索(向量+BM25)",
    "rerank": "向量+重排序",
    "full": "混合+重排序",
}


def _truncate(text: str, max_len: int = 80) -> str:
    """截断文本到指定长度，超出加省略号"""
    text = text.replace("\n", " ").strip()
    return text[:max_len] + "..." if len(text) > max_len else text


def _count_keyword_hits(documents, keywords):
    """
    统计检索结果中命中预期关键词的数量

    Args:
        documents: 检索到的 Document 列表
        keywords: 预期关键词列表

    Returns:
        tuple: (命中关键词数量, 命中的关键词列表)
    """
    # 将所有 chunk 内容拼成一个长文本（便于统计）
    full_text = " ".join(doc.page_content for doc in documents)
    hit_keywords = [kw for kw in keywords if kw in full_text]
    return len(hit_keywords), hit_keywords


def _run_single_strategy(question, strategy, top_k=5, rerank_top_n=3):
    """
    运行单个检索策略并返回结果

    Args:
        question: 用户提问
        strategy: 检索策略
        top_k: 初始检索数量
        rerank_top_n: 重排序后保留数量

    Returns:
        dict: 包含 documents, elapsed_time, error
    """
    from app.rag_pipeline import retrieve_with_strategy

    start_time = time.time()
    try:
        documents = retrieve_with_strategy(
            question=question,
            strategy=strategy,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            collection_name=TEST_COLLECTION,
        )
        elapsed = time.time() - start_time
        return {
            "documents": documents,
            "elapsed_time": elapsed,
            "error": None,
        }
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            "documents": [],
            "elapsed_time": elapsed,
            "error": f"{type(e).__name__}: {e}",
        }


def _print_strategy_result(strategy, result, expected_keywords):
    """
    打印单个策略的检索结果

    Args:
        strategy: 检索策略名
        result: _run_single_strategy 返回的结果字典
        expected_keywords: 预期关键词列表
    """
    label = STRATEGY_LABELS[strategy]
    print(f"\n  [{label}]")
    print(f"  ⏱️  耗时: {result['elapsed_time']:.3f}s")

    if result["error"]:
        print(f"  ❌ 错误: {result['error']}")
        return

    documents = result["documents"]
    print(f"  📄 检索到 {len(documents)} 个 chunk")

    # 关键词命中率
    hit_count, hit_kws = _count_keyword_hits(documents, expected_keywords)
    total_kws = len(expected_keywords)
    hit_rate = hit_count / total_kws if total_kws > 0 else 0
    print(f"  🎯 关键词命中: {hit_count}/{total_kws} ({hit_rate:.1%})")
    print(f"     命中: {hit_kws}")

    # 展示每个 chunk 的简要内容
    for i, doc in enumerate(documents, start=1):
        rerank_score = doc.metadata.get("rerank_score")
        score_str = f" [rerank={rerank_score:.4f}]" if rerank_score is not None else ""
        print(f"  [{i}]{score_str} {_truncate(doc.page_content, 80)}")


def test_retrieval_comparison(skip_ingest=False, no_llm=False):
    """
    主测试函数：对比四种检索策略

    Args:
        skip_ingest: 是否跳过文档入库步骤
        no_llm: 是否跳过 LLM 答案对比
    """
    print("=" * 70)
    print("阶段2 检索优化对比测试")
    print(f"项目根目录: {_PROJECT_ROOT}")
    print(f"样本文档: {SAMPLE_DOC}")
    print("=" * 70)

    # ========================================
    # 步骤1：检查环境配置
    # ========================================
    print("\n[步骤1] 检查环境配置...")
    from app.config import settings
    if not settings.DASHSCOPE_API_KEY:
        print("  ❌ DASHSCOPE_API_KEY 未配置，请先在 .env 中填写")
        return False
    print(f"  ✅ DASHSCOPE_API_KEY 已配置")
    print(f"  🤖 LLM 模型: {settings.DASHSCOPE_MODEL}")
    print(f"  🔢 Embedding 模型: {settings.DASHSCOPE_EMBED_MODEL}")
    print(f"  🔄 Rerank 模型: {settings.DASHSCOPE_RERANK_MODEL}")

    # ========================================
    # 步骤2：文档入库（若未跳过）
    # ========================================
    if not skip_ingest:
        print("\n[步骤2] 文档入库...")
        from app.rag_pipeline import ingest_document
        try:
            chunk_count, file_name = ingest_document(
                file_path=str(SAMPLE_DOC),
                embedding_provider="dashscope",
                collection_name=TEST_COLLECTION,
            )
            print(f"  ✅ 入库成功: {file_name}, {chunk_count} 个 chunk")
        except Exception as e:
            print(f"  ❌ 入库失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("\n[步骤2] 跳过文档入库（--skip-ingest）")

    # ========================================
    # 步骤3：对比检索
    # ========================================
    print("\n[步骤3] 对比四种检索策略...")
    print(f"  测试问题数量: {len(TEST_CASES)}")
    print(f"  检索策略: {list(STRATEGY_LABELS.values())}")

    # 收集所有结果用于最终统计
    all_results = []

    for case_idx, case in enumerate(TEST_CASES, start=1):
        question = case["question"]
        expected_keywords = case["expected_keywords"]
        category = case["category"]

        print("\n" + "-" * 70)
        print(f"测试用例 {case_idx}/{len(TEST_CASES)} [{category}]")
        print(f"问题: {question}")
        print(f"预期关键词: {expected_keywords}")
        print("-" * 70)

        case_results = {}
        for strategy in STRATEGIES:
            result = _run_single_strategy(
                question=question,
                strategy=strategy,
                top_k=5,
                rerank_top_n=3,
            )
            _print_strategy_result(strategy, result, expected_keywords)
            case_results[strategy] = result

        all_results.append({
            "question": question,
            "category": category,
            "expected_keywords": expected_keywords,
            "results": case_results,
        })

    # ========================================
    # 步骤4：汇总对比表格
    # ========================================
    print("\n" + "=" * 70)
    print("[步骤4] 检索质量汇总对比")
    print("=" * 70)

    # 表头
    print(f"\n{'问题':<30} {'类别':<10} ", end="")
    for strategy in STRATEGIES:
        print(f"{STRATEGY_LABELS[strategy]:<22}", end="")
    print()
    print("-" * 130)

    # 每个测试用例的命中率
    for item in all_results:
        q_short = _truncate(item["question"], 28)
        print(f"{q_short:<30} {item['category']:<10} ", end="")
        for strategy in STRATEGIES:
            result = item["results"][strategy]
            if result["error"]:
                print(f"{'ERROR':<22}", end="")
            else:
                hit_count, _ = _count_keyword_hits(
                    result["documents"], item["expected_keywords"]
                )
                total = len(item["expected_keywords"])
                elapsed = result["elapsed_time"]
                print(f"{hit_count}/{total} ({elapsed:.2f}s){'':<8}", end="")
        print()

    # 平均耗时统计
    print("\n[平均耗时统计]")
    for strategy in STRATEGIES:
        times = [
            item["results"][strategy]["elapsed_time"]
            for item in all_results
            if not item["results"][strategy]["error"]
        ]
        if times:
            avg_time = sum(times) / len(times)
            print(f"  {STRATEGY_LABELS[strategy]}: 平均 {avg_time:.3f}s")

    # 平均命中率统计
    print("\n[平均关键词命中率统计]")
    for strategy in STRATEGIES:
        hit_rates = []
        for item in all_results:
            result = item["results"][strategy]
            if not result["error"]:
                hit_count, _ = _count_keyword_hits(
                    result["documents"], item["expected_keywords"]
                )
                total = len(item["expected_keywords"])
                hit_rates.append(hit_count / total if total > 0 else 0)
        if hit_rates:
            avg_rate = sum(hit_rates) / len(hit_rates)
            print(f"  {STRATEGY_LABELS[strategy]}: 平均命中率 {avg_rate:.1%}")

    # ========================================
    # 步骤5（可选）：LLM 答案对比
    # ========================================
    if not no_llm:
        print("\n" + "=" * 70)
        print("[步骤5] LLM 答案对比（仅对第一个测试问题）")
        print("=" * 70)
        try:
            from app.rag_pipeline import answer_question_advanced
            sample_question = TEST_CASES[0]["question"]
            print(f"\n问题: {sample_question}\n")

            for strategy in STRATEGIES:
                print(f"\n--- {STRATEGY_LABELS[strategy]} ---")
                answer = answer_question_advanced(
                    question=sample_question,
                    strategy=strategy,
                    top_k=5,
                    rerank_top_n=3,
                    collection_name=TEST_COLLECTION,
                )
                # 只打印前 300 字符避免输出过长
                print(_truncate(answer, 300))
        except Exception as e:
            print(f"  ⚠️ LLM 答案对比失败: {type(e).__name__}: {e}")

    print("\n" + "=" * 70)
    print("✅ 阶段2 对比测试完成！")
    print("=" * 70)
    return True


def main():
    """主函数：解析命令行参数"""
    parser = argparse.ArgumentParser(description="阶段2 检索优化对比测试")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="跳过文档入库步骤（若向量库已有数据）",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="跳过 LLM 答案对比（仅对比检索结果）",
    )
    args = parser.parse_args()

    success = True
    try:
        success = test_retrieval_comparison(
            skip_ingest=args.skip_ingest,
            no_llm=args.no_llm,
        )
    except Exception as e:
        print(f"\n❌ 测试失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        success = False

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
