"""
知识库管理界面模块

职责：渲染 Streamlit 侧边栏，提供知识库管理功能。

功能：
    - 文件上传（仅保存到 uploads 目录，不自动入库）
    - 已导入文档列表（从向量库元数据读取，按文件名聚合统计 chunk 数）
    - 待入库文件选择（默认全选未入库文件，重名跳过）
    - 删除指定文档（按 source 元数据查询 IDs 后删除）
    - 重建索引（清空 collection 后重新入库所有上传文件）
    - 知识库统计信息展示

Bug 修复历史：
    - BUG-004-1: 删除失败（Collection.delete 不支持 filter 参数，改为先查 ids 再删）
    - BUG-004-2: 导入后界面不刷新（动态 key 重置 file_uploader）
    - BUG-004-3: 新增选择性导入功能（默认全选未入库，重名跳过）
    - BUG-004-4: 接入统一 logger
"""

import os
import shutil
from collections import Counter
from typing import Dict, List, Tuple

import streamlit as st

from app.config.settings import (
    KB_UPLOAD_DIR,
    KB_VECTOR_DIR,
    get_embedding,
)
from app.config.logger import get_logger
from app.vectorstore import get_vectorstore
from app.rag_pipeline import ingest_document


# 模块级 logger
logger = get_logger("kb_manager")

# 支持上传的文件类型
SUPPORTED_EXTENSIONS = ["pdf", "md", "markdown", "txt", "html", "htm"]


def _ensure_upload_dir():
    """确保上传目录存在"""
    os.makedirs(KB_UPLOAD_DIR, exist_ok=True)


def _save_uploaded_file(uploaded_file) -> str:
    """
    将 Streamlit UploadedFile 保存到本地 uploads 目录

    Args:
        uploaded_file: streamlit.runtime.uploaded_file_manager.UploadedFile 对象

    Returns:
        str: 保存后的本地文件路径
    """
    _ensure_upload_dir()
    file_path = os.path.join(KB_UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def _get_kb_stats() -> Tuple[int, List[Tuple[str, int]]]:
    """
    从向量库读取统计信息：总 chunk 数 + 按文件名分组的 chunk 数列表

    Returns:
        Tuple[int, List[Tuple[str, int]]]:
            - 总 chunk 数
            - [(文件名, chunk 数), ...] 按文件名排序
    """
    try:
        embedding = get_embedding("dashscope")
        vs = get_vectorstore(embedding=embedding)
        # Chroma 的 get() 返回所有记录的元数据
        data = vs.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        # 按 source 字段聚合
        source_counter = Counter()
        for meta in metadatas:
            if meta:
                source = meta.get("source", "未知来源")
                source_counter[source] += 1
        # 按文件名排序
        sorted_sources = sorted(source_counter.items(), key=lambda x: x[0])
        return len(metadatas), sorted_sources
    except Exception as e:
        # 知识库不存在或为空时返回空
        logger.error(f"读取知识库统计失败: {e}")
        return 0, []


def _get_kb_source_names() -> set:
    """
    获取向量库中所有已入库文档的 source 名称集合

    用于判断 uploads 目录中的文件是否已入库（重名跳过逻辑）

    Returns:
        set: source 名称集合
    """
    try:
        embedding = get_embedding("dashscope")
        vs = get_vectorstore(embedding=embedding)
        data = vs.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        names = set()
        for meta in metadatas:
            if meta:
                names.add(meta.get("source", ""))
        return names
    except Exception as e:
        logger.error(f"获取已入库 source 列表失败: {e}")
        return set()


def _delete_document_by_source(source_name: str) -> int:
    """
    按 source 元数据删除指定文档的所有 chunk

    修复 BUG-004-1：
        原代码 vs.delete(filter={"source": source_name}) 报错
        "Collection.delete() got an unexpected keyword argument 'filter'"
        原因：langchain_chroma.Chroma.delete() 只支持 ids 参数，不支持 filter
        方案：先用 where 查询匹配的 IDs，再用 ids 参数删除

    Args:
        source_name: 文件名（source 字段值）

    Returns:
        int: 删除的 chunk 数量
    """
    embedding = get_embedding("dashscope")
    vs = get_vectorstore(embedding=embedding)

    # 1. 先用 where 条件查询匹配的文档 IDs
    #    include=[] 表示仅返回 ids，不返回内容/metadatas，提升性能
    matched = vs.get(where={"source": source_name}, include=[])
    matched_ids = matched.get("ids", [])

    if not matched_ids:
        logger.warning(f"删除文档时未找到匹配记录: {source_name}")
        return 0

    # 2. 用 ids 参数删除（langchain_chroma.Chroma.delete 只支持 ids）
    vs.delete(ids=matched_ids)
    logger.info(f"文档删除成功: {source_name} ({len(matched_ids)} chunks)")
    return len(matched_ids)


def _rebuild_index():
    """
    重建索引：删除当前 collection 中的所有文档，然后从 uploads 目录重新入库

    Note:
        重建策略：
        1. 删除 vector_db 目录下的 Chroma 数据文件
        2. 重新从 uploads 目录加载所有文件入库
        若 uploads 目录为空，仅清空知识库
    """
    logger.info("开始重建索引...")

    # 1. 清空向量库（通过删除持久化文件实现）
    if os.path.exists(KB_VECTOR_DIR):
        # 删除目录下所有内容
        for item in os.listdir(KB_VECTOR_DIR):
            item_path = os.path.join(KB_VECTOR_DIR, item)
            if os.path.isdir(item_path):
                shutil.rmtree(item_path)
            else:
                os.remove(item_path)
        logger.info("已清空向量库持久化目录")

    # 2. 从 uploads 目录重新入库
    if not os.path.exists(KB_UPLOAD_DIR):
        logger.warning("uploads 目录不存在，重建后知识库为空")
        return 0, 0

    uploaded_files = []
    for fname in os.listdir(KB_UPLOAD_DIR):
        ext = os.path.splitext(fname)[1].lower().lstrip(".")
        if ext in SUPPORTED_EXTENSIONS:
            uploaded_files.append(os.path.join(KB_UPLOAD_DIR, fname))

    total_chunks = 0
    success_count = 0
    for file_path in uploaded_files:
        try:
            chunks, _ = ingest_document(file_path)
            total_chunks += chunks
            success_count += 1
            logger.info(f"重建入库成功: {os.path.basename(file_path)} ({chunks} chunks)")
        except Exception as e:
            logger.error(f"重建入库失败 {file_path}: {e}")

    logger.info(f"重建索引完成: 成功 {success_count} 个文件, 共 {total_chunks} chunks")
    return success_count, total_chunks


def _delete_uploaded_file(source_name: str):
    """删除 uploads 目录中对应的源文件（如果存在）"""
    file_path = os.path.join(KB_UPLOAD_DIR, source_name)
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info(f"已删除 uploads 源文件: {source_name}")


def _list_upload_files() -> List[Dict]:
    """
    扫描 uploads 目录，返回文件列表及入库状态

    用于「待入库文件选择」UI 渲染（BUG-004-3）

    Returns:
        List[Dict]: [{"name": "doc.md", "path": "...", "in_kb": True/False}, ...]
                    按文件名排序
    """
    if not os.path.exists(KB_UPLOAD_DIR):
        return []

    # 获取向量库中已有的 source 列表（用于判断是否重名）
    kb_source_names = _get_kb_source_names()

    files = []
    for fname in sorted(os.listdir(KB_UPLOAD_DIR)):
        ext = os.path.splitext(fname)[1].lower().lstrip(".")
        if ext in SUPPORTED_EXTENSIONS:
            files.append({
                "name": fname,
                "path": os.path.join(KB_UPLOAD_DIR, fname),
                "in_kb": fname in kb_source_names,
            })
    return files


def _import_selected_files(selected_names: List[str], files: List[Dict]) -> Dict:
    """
    导入选中的文件到知识库（重名跳过）

    实现 BUG-004-3：
        - 对已存在于向量库中的文件（in_kb=True），直接跳过不更新
        - 对未入库的文件，执行加载 → 切分 → 向量化 → 写入

    Args:
        selected_names: 用户选中的文件名列表
        files: _list_upload_files() 返回的文件信息列表

    Returns:
        Dict: {
            "imported": [(name, chunks), ...],  # 成功导入
            "skipped": [name, ...],              # 重名跳过
            "failed": [(name, err), ...]         # 导入失败
        }
    """
    name_to_path = {f["name"]: f["path"] for f in files}
    name_to_in_kb = {f["name"]: f["in_kb"] for f in files}

    result = {"imported": [], "skipped": [], "failed": []}

    for name in selected_names:
        # 重名文件跳过（不更新）
        if name_to_in_kb.get(name, False):
            result["skipped"].append(name)
            logger.warning(f"跳过重名文件（已入库）: {name}")
            continue

        try:
            chunks, file_name = ingest_document(name_to_path[name])
            result["imported"].append((file_name, chunks))
            # 入库后更新 in_kb 状态（避免同批次重复入库）
            name_to_in_kb[name] = True
            logger.info(f"文档导入成功: {file_name} ({chunks} chunks)")
        except Exception as e:
            result["failed"].append((name, str(e)))
            logger.error(f"文档导入失败 {name}: {e}")

    return result


def render_kb_manager():
    """
    渲染知识库管理界面（侧边栏）

    布局顺序（按用户确认 BUG-004-3）：
        1. 📤 上传文档（仅保存到 uploads，不自动入库）
        2. 📚 已导入文档（含删除按钮）
        3. 📋 待入库文件选择（新增，默认全选未入库文件，重名跳过）
        4. 🔧 重建索引
    """
    with st.sidebar:
        st.header("📁 知识库管理")

        # ---------- 知识库统计 ----------
        total_chunks, source_list = _get_kb_stats()
        doc_count = len(source_list)
        st.caption(f"📊 当前知识库：{doc_count} 个文档，共 {total_chunks} 个 chunk")

        # ---------- 1. 文件上传（仅保存，不自动入库） ----------
        st.subheader("📤 上传文档")

        # BUG-004-2 修复：动态 key 重置 file_uploader
        # 导入成功后递增计数器，使下次 rerun 时 file_uploader 使用新 key（清空已选文件）
        if "_uploader_counter" not in st.session_state:
            st.session_state["_uploader_counter"] = 0
        uploader_key = f"file_uploader_{st.session_state['_uploader_counter']}"

        uploaded_files = st.file_uploader(
            "拖拽或点击上传文件",
            type=SUPPORTED_EXTENSIONS,
            accept_multiple_files=True,
            help=f"支持格式：{', '.join(SUPPORTED_EXTENSIONS)}。上传后请到下方「待入库文件选择」导入知识库",
            key=uploader_key,
        )

        if uploaded_files:
            # "保存"按钮：仅保存到 uploads 目录，不入库
            if st.button("💾 保存到 uploads 目录", use_container_width=True, type="primary"):
                progress = st.progress(0, text="开始保存...")
                success_files = []
                fail_files = []
                for i, uploaded_file in enumerate(uploaded_files):
                    try:
                        file_path = _save_uploaded_file(uploaded_file)
                        success_files.append(uploaded_file.name)
                        logger.info(f"文件保存成功: {uploaded_file.name}")
                    except Exception as e:
                        fail_files.append((uploaded_file.name, str(e)))
                        logger.error(f"文件保存失败 {uploaded_file.name}: {e}")
                    progress.progress(
                        (i + 1) / len(uploaded_files),
                        text=f"已保存 {i + 1}/{len(uploaded_files)} 个文件",
                    )

                if success_files:
                    st.success(f"成功保存 {len(success_files)} 个文件到 uploads 目录")
                if fail_files:
                    st.error(f"保存失败 {len(fail_files)} 个文件")
                    for n, err in fail_files:
                        st.caption(f"  - {n}: {err}")

                # BUG-004-2 修复：递增计数器，使 file_uploader 使用新 key（清空已选文件）
                st.session_state["_uploader_counter"] += 1
                st.rerun()

        # ---------- 2. 已导入文档列表 ----------
        st.subheader("📚 已导入文档")
        if not source_list:
            st.caption("（知识库为空，请先上传并导入文档）")
        else:
            for source_name, chunk_count in source_list:
                col1, col2 = st.columns([0.75, 0.25])
                with col1:
                    st.markdown(f"📄 `{source_name}`")
                    st.caption(f"{chunk_count} chunks")
                with col2:
                    # 删除按钮（每个文档一个）
                    if st.button("🗑️", key=f"del_{source_name}", help=f"删除 {source_name}"):
                        try:
                            deleted = _delete_document_by_source(source_name)
                            _delete_uploaded_file(source_name)
                            st.success(f"已删除 {source_name}（{deleted} chunks）")
                            st.rerun()
                        except Exception as e:
                            st.error(f"删除失败: {e}")
                            logger.error(f"删除文档失败 {source_name}: {e}")

        # ---------- 3. 待入库文件选择（BUG-004-3 新增） ----------
        st.markdown("---")
        st.subheader("📋 待入库文件选择")

        upload_files = _list_upload_files()

        if not upload_files:
            st.caption("（uploads 目录为空，请先上传文件）")
        else:
            # 默认全选未入库的文件（重名文件不默认选）
            default_names = [f["name"] for f in upload_files if not f["in_kb"]]
            all_file_names = [f["name"] for f in upload_files]

            # 用 st.multiselect 实现多选，format_func 标注入库状态
            def _format_file_option(name: str) -> str:
                """格式化选项展示文本，标注入库状态"""
                for f in upload_files:
                    if f["name"] == name:
                        if f["in_kb"]:
                            return f"{name}  (⚠️ 已入库，选择会跳过)"
                        else:
                            return f"{name}  (未入库)"
                return name

            # 使用"信号变量"模式实现全选/全不选
            # Streamlit 限制：widget 实例化后不能直接修改 session_state[key]
            # 解决方案：用独立的 override_key 作为信号，在 multiselect 渲染前更新 ms_key
            ms_key = "_multiselect_import_files"
            override_key = "_ms_override_signal"

            # 初始化 multiselect 的 session_state
            if ms_key not in st.session_state:
                st.session_state[ms_key] = default_names

            # 在 multiselect 渲染前处理全选/全不选信号
            # 此时 ms_key 对应的 widget 还未实例化，可以安全修改
            if override_key in st.session_state:
                st.session_state[ms_key] = st.session_state[override_key]
                del st.session_state[override_key]

            # 全选/全不选按钮：设置信号变量（不直接修改 ms_key）
            col1, col2 = st.columns(2)
            with col1:
                if st.button("☑️ 全选", use_container_width=True):
                    st.session_state[override_key] = all_file_names
                    st.rerun()
            with col2:
                if st.button("☐ 全不选", use_container_width=True):
                    st.session_state[override_key] = []
                    st.rerun()

            # multiselect 控件（此时 session_state[ms_key] 已被信号更新）
            selected_names = st.multiselect(
                "选择要导入的文件",
                options=all_file_names,
                default=st.session_state[ms_key],
                format_func=_format_file_option,
                help="默认全选未入库文件；已入库文件选择后会被跳过（不更新）",
                key=ms_key,
            )

            # 导入按钮
            if selected_names:
                if st.button("🚀 导入选中文件到知识库", use_container_width=True, type="primary"):
                    progress = st.progress(0, text="开始导入...")
                    result = _import_selected_files(selected_names, upload_files)

                    # 更新进度条到 100%
                    progress.progress(1.0, text="导入完成")

                    # 展示导入结果
                    if result["imported"]:
                        st.success(
                            f"✅ 成功导入 {len(result['imported'])} 个文件：" +
                            "、".join([f"{n}({c} chunks)" for n, c in result["imported"]])
                        )
                    if result["skipped"]:
                        st.warning(
                            f"⚠️ 跳过 {len(result['skipped'])} 个重名文件：" +
                            "、".join(result["skipped"])
                        )
                    if result["failed"]:
                        st.error(
                            f"❌ 导入失败 {len(result['failed'])} 个文件"
                        )
                        for n, err in result["failed"]:
                            st.caption(f"  - {n}: {err}")

                    # 触发页面刷新，更新文档列表
                    st.rerun()
            else:
                st.caption("（请至少选择一个文件）")

        # ---------- 4. 重建索引 ----------
        st.markdown("---")
        st.subheader("🔧 重建索引")
        st.caption("清空当前知识库，从 uploads 目录重新入库所有文件")
        if st.button("⚠️ 重建索引", use_container_width=True, help="危险操作：会清空当前知识库"):
            # 二次确认
            st.session_state["_confirm_rebuild"] = True

        if st.session_state.get("_confirm_rebuild", False):
            st.warning("确认要重建索引吗？此操作不可恢复！")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("确认重建", type="primary", use_container_width=True):
                    with st.spinner("正在重建索引..."):
                        try:
                            success_count, total_chunks_new = _rebuild_index()
                            st.success(
                                f"重建完成：成功入库 {success_count} 个文件，"
                                f"共 {total_chunks_new} chunks"
                            )
                        except Exception as e:
                            st.error(f"重建失败: {e}")
                            logger.error(f"重建索引失败: {e}")
                    st.session_state["_confirm_rebuild"] = False
                    st.rerun()
            with col2:
                if st.button("取消", use_container_width=True):
                    st.session_state["_confirm_rebuild"] = False
                    st.rerun()
