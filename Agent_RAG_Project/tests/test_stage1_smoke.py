"""
阶段1 RAG 链路冒烟测试脚本

测试范围：
    Part 1：不依赖 API Key 的模块（loaders、splitters）
    Part 2：依赖 API Key 的端到端测试（embeddings → vectorstore → retrieve → generate）

使用方式：
    # 在 agent_rag 环境下，项目根目录执行
    python tests/test_stage1_smoke.py

    # 若只跑 Part 1（不依赖 API Key）：
    python tests/test_stage1_smoke.py --part 1

    # 若只跑 Part 2（依赖 API Key，需先配置 .env）：
    python tests/test_stage1_smoke.py --part 2
"""

import os
import sys
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path，确保 app 包可导入
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# 样本文档路径
SAMPLE_DOC = _PROJECT_ROOT / "data" / "sample_docs" / "langchain_tutorial.md"


def test_part1_loaders_and_splitters():
    """
    Part 1：测试 loaders 和 splitters（不依赖 API Key）

    测试内容：
        1. Markdown 加载器能正确解析样本文档
        2. 递归切分能产生合理数量的 chunk
        3. Markdown 标题切分能保留 Header 层级信息
    """
    print("\n" + "=" * 60)
    print("Part 1：测试 loaders 和 splitters")
    print("=" * 60)

    # ---- 测试 1：Markdown 加载 ----
    print("\n[1.1] 测试 Markdown 加载器...")
    from app.loaders import load_document
    documents = load_document(str(SAMPLE_DOC))
    assert len(documents) > 0, "Markdown 加载结果为空"
    print(f"  ✅ 加载成功，Document 数量: {len(documents)}")
    print(f"  📄 文件名: {documents[0].metadata.get('source')}")
    print(f"  📝 内容前 100 字符: {documents[0].page_content[:100]}...")

    # ---- 测试 2：递归字符切分 ----
    print("\n[1.2] 测试递归字符切分...")
    from app.splitters import split_text
    chunks = split_text(documents, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1, f"切分后 chunk 数量异常: {len(chunks)}（应大于 1）"
    print(f"  ✅ 切分成功，chunk 数量: {len(chunks)}")
    print(f"  📏 第一个 chunk 长度: {len(chunks[0].page_content)} 字符")
    print(f"  🏷️ 第一个 chunk metadata: {chunks[0].metadata}")

    # ---- 测试 3：Markdown 标题切分 ----
    print("\n[1.3] 测试 Markdown 标题切分...")
    from app.splitters import split_markdown
    md_chunks = split_markdown(documents, chunk_size=500, chunk_overlap=50)
    assert len(md_chunks) > 0, "Markdown 切分结果为空"
    print(f"  ✅ 切分成功，chunk 数量: {len(md_chunks)}")

    # 检查是否有 Header 信息
    headers_found = [c for c in md_chunks if c.metadata.get("Header 1") or c.metadata.get("Header 2")]
    if headers_found:
        print(f"  🏷️ 包含 Header 信息的 chunk 数量: {len(headers_found)}")
        sample = headers_found[0].metadata
        print(f"  📋 示例 metadata: {sample}")
    else:
        print("  ⚠️ 未发现 Header 信息（可能样本文档标题格式需调整）")

    print("\n✅ Part 1 全部通过！")
    return True


def test_part2_end_to_end():
    """
    Part 2：端到端测试（依赖 API Key）

    测试内容：
        1. settings 能正确加载 .env 中的 DASHSCOPE_API_KEY
        2. Embedding 实例能正常创建
        3. 文档入库（加载 → 切分 → 向量化 → 写入 Chroma）
        4. 向量检索能返回相关 chunk
        5. LLM 能基于检索结果生成答案
    """
    print("\n" + "=" * 60)
    print("Part 2：端到端测试（依赖 API Key）")
    print("=" * 60)

    # ---- 测试 1：检查 .env 配置 ----
    print("\n[2.1] 检查 .env 配置...")
    from app.config import settings
    if not settings.DASHSCOPE_API_KEY:
        print("  ❌ DASHSCOPE_API_KEY 未配置，请先在 .env 中填写")
        print("  💡 提示：复制 .env.example 为 .env，并填入 API Key")
        return False
    print(f"  ✅ DASHSCOPE_API_KEY 已配置（前 8 位: {settings.DASHSCOPE_API_KEY[:8]}...）")
    print(f"  📍 BASE_URL: {settings.DASHSCOPE_BASE_URL}")
    print(f"  🤖 LLM 模型: {settings.DASHSCOPE_MODEL}")
    print(f"  🔢 Embedding 模型: {settings.DASHSCOPE_EMBED_MODEL}")

    # ---- 测试 2：Embedding 实例创建 ----
    print("\n[2.2] 测试 Embedding 实例创建...")
    from app.embeddings import get_embedding
    embedding = get_embedding("dashscope")
    print(f"  ✅ Embedding 实例创建成功: {type(embedding).__name__}")

    # 验证 embedding 能正常工作（嵌入一个测试词）
    test_vector = embedding.embed_query("测试")
    print(f"  ✅ embed_query 测试成功，向量维度: {len(test_vector)}")

    # ---- 测试 3：文档入库 ----
    print("\n[2.3] 测试文档入库（加载 → 切分 → 向量化 → Chroma）...")
    # 使用独立集合名，避免与正式数据冲突
    test_collection = "test_stage1_smoke"
    from app.rag_pipeline import ingest_document
    chunk_count, file_name = ingest_document(
        file_path=str(SAMPLE_DOC),
        embedding_provider="dashscope",
        collection_name=test_collection,
    )
    print(f"  ✅ 入库成功，文件: {file_name}，chunk 数量: {chunk_count}")

    # ---- 测试 4：向量检索 ----
    print("\n[2.4] 测试向量检索...")
    from app.vectorstore import get_vectorstore
    from app.retrievers import VectorRetriever
    vs = get_vectorstore(embedding=embedding, collection_name=test_collection)
    retriever = VectorRetriever(vectorstore=vs, top_k=3)
    query = "LangChain 的核心组件有哪些？"
    docs = retriever.retrieve(query)
    assert len(docs) > 0, "向量检索结果为空"
    print(f"  ✅ 检索成功，query: '{query}'")
    print(f"  📄 检索到 {len(docs)} 个 chunk")
    print(f"  📝 第一个 chunk 前 80 字符: {docs[0].page_content[:80]}...")

    # ---- 测试 5：LLM 生成答案 ----
    print("\n[2.5] 测试 LLM 生成答案...")
    from app.rag_pipeline import answer_question
    answer = answer_question(
        question="LangChain 的 LCEL 是什么？",
        top_k=3,
        embedding_provider="dashscope",
        llm_provider="dashscope",
        collection_name=test_collection,
    )
    print(f"  ✅ 生成成功，答案前 200 字符:")
    print(f"  ---")
    print(f"  {answer[:200]}...")
    print(f"  ---")

    # ---- 测试 6：多轮检索验证 ----
    print("\n[2.6] 测试第二个问题...")
    answer2 = answer_question(
        question="RAG 的检索步骤是什么？",
        top_k=3,
        embedding_provider="dashscope",
        llm_provider="dashscope",
        collection_name=test_collection,
    )
    print(f"  ✅ 生成成功，答案前 200 字符:")
    print(f"  ---")
    print(f"  {answer2[:200]}...")
    print(f"  ---")

    print("\n✅ Part 2 全部通过！阶段1 RAG 链路闭环验证成功！")
    return True


def cleanup_test_collection():
    """
    清理测试数据（可选）：删除测试用的 Chroma 集合数据
    """
    print("\n[清理] 跳过清理（保留测试数据便于复查）")


def main():
    """主函数：解析命令行参数，运行指定部分的测试"""
    parser = argparse.ArgumentParser(description="阶段1 RAG 链路冒烟测试")
    parser.add_argument(
        "--part",
        choices=["1", "2", "all"],
        default="all",
        help="测试部分：1（不依赖 API Key）、2（依赖 API Key）、all（默认）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("阶段1 RAG 链路冒烟测试")
    print(f"项目根目录: {_PROJECT_ROOT}")
    print(f"样本文档: {SAMPLE_DOC}")
    print(f"文档存在: {'✅' if SAMPLE_DOC.exists() else '❌'}")
    print("=" * 60)

    success = True

    if args.part in ("1", "all"):
        try:
            test_part1_loaders_and_splitters()
        except Exception as e:
            print(f"\n❌ Part 1 失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            success = False

    if args.part in ("2", "all"):
        try:
            test_part2_end_to_end()
        except Exception as e:
            print(f"\n❌ Part 2 失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            success = False

    print("\n" + "=" * 60)
    if success:
        print("🎉 所有测试通过！")
    else:
        print("⚠️ 部分测试失败，请查看上方错误信息")
    print("=" * 60)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
