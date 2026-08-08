# BUG-004: 阶段4 界面化调试问题集合

> **状态**：✅ 全部修复完成并验证通过（第一次迭代）
> **创建时间**：2026-07-22
> **确认时间**：2026-07-23
> **涉及模块**：`app/ui/kb_manager.py`、`app/ui/chat_interface.py`、`main.py`、`app/config/settings.py`
> **严重程度**：中-高（影响核心功能可用性）

## 用户确认的设计决策

| 待确认事项 | 用户选择 | 实施细节 |
|------------|----------|----------|
| BUG-004-3 的 UI 布局 | 放在「已导入文档」下方 | 侧边栏顺序：上传 → 已导入文档 → 待入库文件选择 → 重建索引 → 当前配置 |
| BUG-004-5 的文件监视器 | 保留默认 auto-reload | 不禁用 `fileWatcherType`，改用「退出系统」按钮结束进程 |
| 日志文件保留策略 | 自动清理过期日志 | 只保留最近 7 天日志，超过自动删除 |

---

## 问题清单

| 编号 | 问题描述 | 类型 | 严重程度 |
|------|----------|------|----------|
| BUG-004-1 | 删除文档失败：`Collection.delete() got an unexpected keyword argument 'filter'` | Bug | 高 |
| BUG-004-2 | 导入文档后界面不能实时刷新已导入文档列表 | Bug | 中 |
| BUG-004-3 | 需要添加功能：自定义选择 uploads 目录中的文件导入到知识库 | 功能增强 | 中 |
| BUG-004-4 | 后端（服务端）缺少重要日志信息 | 功能增强 | 中 |
| BUG-004-5 | Ctrl+C 后不能关闭后端服务 | Bug | 高 |

---

## BUG-004-1: 删除文档失败

### 1.1 问题描述

点击已导入文档右侧的 🗑️ 删除按钮时，报错：

```
Collection.delete() got an unexpected keyword argument 'filter'
```

### 1.2 根因分析

问题代码位于 [app/ui/kb_manager.py:103](file:///d:/coding/AI-Agent/LangChain_tutorial/Agent_RAG_Project/app/ui/kb_manager.py#L103)：

```python
def _delete_document_by_source(source_name: str) -> int:
    ...
    vs.delete(filter={"source": source_name})  # ❌ 错误
    return count
```

**原因**：`langchain_chroma.Chroma.delete()` 方法的签名是：

```python
def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> None:
```

它**只支持 `ids` 参数**，不支持 `filter` 参数。而底层 chromadb 的 `Collection.delete()` 才支持 `where` 参数。

### 1.3 解决方案

**两步走**：先用 `where` 条件查询匹配的文档 IDs，再用 `ids` 参数删除。

```python
def _delete_document_by_source(source_name: str) -> int:
    """
    按 source 元数据删除指定文档的所有 chunk

    Args:
        source_name: 文件名（source 字段值）

    Returns:
        int: 删除的 chunk 数量
    """
    embedding = get_embedding("dashscope")
    vs = get_vectorstore(embedding=embedding)

    # 1. 先用 where 条件查询匹配的文档 IDs（include=[] 仅返回 ids，不返回内容，提升性能）
    matched = vs.get(where={"source": source_name}, include=[])
    matched_ids = matched.get("ids", [])

    if not matched_ids:
        return 0

    # 2. 用 ids 参数删除（langchain_chroma.Chroma.delete 只支持 ids）
    vs.delete(ids=matched_ids)
    return len(matched_ids)
```

### 1.4 验证方式

1. 启动应用，上传一个测试文档
2. 点击该文档的 🗑️ 删除按钮
3. 确认无报错，且文档从列表中消失
4. 检查 `data/vector_db/` 确认数据已删除

---

## BUG-004-2: 导入文档后界面不能实时刷新

### 2.1 问题描述

上传文件并点击「✅ 导入到知识库」后，虽然调用了 `st.rerun()`，但「已导入文档」列表未实时更新，且 `st.file_uploader` 仍显示已选文件。

### 2.2 根因分析

两个原因：

1. **file_uploader 状态未清除**：Streamlit 的 `st.file_uploader` 会缓存用户选择的文件，即使 `st.rerun()` 后仍会显示。需要通过动态 key 机制强制重置。

2. **向量库实例可能被缓存**：虽然 `_get_kb_stats()` 每次都重新调用 `get_vectorstore()`，但 Chroma 内部可能有连接缓存，导致读取到旧数据。

### 2.3 解决方案

**方案 A：动态 key 重置 file_uploader**

```python
# 在 session_state 中维护一个 uploader_key 计数器
if "_uploader_counter" not in st.session_state:
    st.session_state["_uploader_counter"] = 0

uploader_key = f"file_uploader_{st.session_state['_uploader_counter']}"

uploaded_files = st.file_uploader(
    "拖拽或点击上传文件",
    type=SUPPORTED_EXTENSIONS,
    accept_multiple_files=True,
    key=uploader_key,  # 动态 key
)

# 导入成功后，递增计数器，使下次 rerun 时 file_uploader 使用新 key（清空已选文件）
if st.button("✅ 导入到知识库", ...):
    # ... 导入逻辑 ...
    st.session_state["_uploader_counter"] += 1
    st.rerun()
```

**方案 B：删除按钮后也触发刷新**（已实现 `st.rerun()`，但需确保异常分支也刷新）

### 2.4 验证方式

1. 上传 2 个文件，点击导入
2. 确认导入成功后，file_uploader 区域清空（不再显示已选文件）
3. 确认「已导入文档」列表立即显示新导入的 2 个文件
4. 删除一个文件后，确认列表立即更新

---

## BUG-004-3: 自定义选择导入文档到知识库

### 3.1 需求描述

当前流程：上传文件 → 点击导入 → 全部入库。

**期望流程**：
1. 列出 `data/uploads/` 目录中的所有文件
2. 用户用复选框选择要导入的文件（**默认全选**）
3. 点击「导入选中文件到知识库」
4. **重名文件（已存在于向量库中）直接跳过，不更新**
5. 显示跳过和导入的统计

### 3.2 设计方案（已确认）

在侧边栏「📚 已导入文档」**下方**，新增「📋 待入库文件选择」区域（按用户确认）：

```
┌─────────────────────────────────┐
│ 📤 上传文档                     │
│ [拖拽上传区]                    │
│ [✅ 保存到 uploads 目录]         │
├─────────────────────────────────┤
│ 📚 已导入文档                   │
│ • doc1.md (8 chunks) [🗑️]      │
├─────────────────────────────────┤
│ 📋 待入库文件选择                │  ← 新增区域
│ ☑️ doc2.md     (未入库)         │
│ ☑️ doc3.pdf    (未入库)         │
│ ☐ doc1.md     (⚠️ 已入库，跳过) │
│ [全选] [全不选]                  │
│ [🚀 导入选中文件到知识库]        │
├─────────────────────────────────┤
│ 🔧 重建索引                     │
└─────────────────────────────────┘
```

### 3.3 实现方案

**步骤 1：拆分上传和入库为两个独立操作**

- 上传按钮：仅保存文件到 `data/uploads/`，不入库
- 导入按钮：从已保存的文件中选择性入库

**步骤 2：实现文件选择 UI**

```python
def _list_upload_files() -> List[dict]:
    """
    扫描 uploads 目录，返回文件列表及入库状态

    Returns:
        List[dict]: [{"name": "doc.md", "path": "...", "in_kb": True/False}, ...]
    """
    if not os.path.exists(KB_UPLOAD_DIR):
        return []

    # 获取向量库中已有的 source 列表
    _, kb_sources = _get_kb_stats()
    kb_source_names = {s[0] for s in kb_sources}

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


def _render_file_selector(files: List[dict]):
    """渲染待入库文件选择区域"""
    st.subheader("📋 待入库文件选择")

    if not files:
        st.caption("（uploads 目录为空，请先上传文件）")
        return None

    # 默认全选未入库的文件
    default_indices = [i for i, f in enumerate(files) if not f["in_kb"]]

    # 用 st.multiselect 实现多选
    selected_names = st.multiselect(
        "选择要导入的文件",
        options=[f["name"] for f in files],
        default=[files[i]["name"] for i in default_indices],
        format_func=lambda name: (
            f"{name} (⚠️ 已入库)" if any(f["name"] == name and f["in_kb"] for f in files)
            else f"{name} (未入库)"
        ),
    )

    # 全选/全不选按钮
    col1, col2 = st.columns(2)
    with col1:
        if st.button("全选", use_container_width=True):
            st.session_state["_select_all"] = True
            st.rerun()
    with col2:
        if st.button("全不选", use_container_width=True):
            st.session_state["_select_all"] = False
            st.rerun()

    return selected_names
```

**步骤 3：实现选择性导入逻辑（含重名跳过）**

```python
def _import_selected_files(selected_names: List[str], files: List[dict]) -> dict:
    """
    导入选中的文件到知识库（重名跳过）

    Returns:
        dict: {"imported": [(name, chunks)], "skipped": [name], "failed": [(name, err)]}
    """
    name_to_path = {f["name"]: f["path"] for f in files}
    name_to_in_kb = {f["name"]: f["in_kb"] for f in files}

    result = {"imported": [], "skipped": [], "failed": []}

    for name in selected_names:
        # 重名文件跳过
        if name_to_in_kb.get(name, False):
            result["skipped"].append(name)
            continue

        try:
            chunks, file_name = ingest_document(name_to_path[name])
            result["imported"].append((file_name, chunks))
            # 入库后更新 in_kb 状态
            name_to_in_kb[name] = True
        except Exception as e:
            result["failed"].append((name, str(e)))

    return result
```

### 3.4 验证方式

1. 上传 3 个文件到 uploads 目录
2. 导入其中 2 个到知识库
3. 再次打开选择区域，确认已导入的 2 个文件标记为「⚠️ 已入库」
4. 点击「全选」+「导入选中文件到知识库」
5. 确认已入库的 2 个文件被跳过（显示在「跳过」列表中），仅第 3 个文件被导入

---

## BUG-004-4: 后端缺少重要日志信息

### 4.1 问题描述

当前代码使用 `print()` 输出日志，不利于排查问题。需要引入 Python 标准 `logging` 模块，记录关键操作。

### 4.2 设计方案

**新建 `app/config/logger.py` 模块**，统一管理日志配置：

```python
"""
日志配置模块

职责：提供统一的日志记录器，输出到控制台和文件。

日志级别：
    - DEBUG:   调试信息（详细流程）
    - INFO:    关键操作（上传/删除/导入/Agent调用）
    - WARNING: 警告（跳过重名文件、速率限制重试）
    - ERROR:   错误（导入失败、Agent调用失败）
"""

import logging
import os
from datetime import datetime

from app.config.settings import KB_DATA_DIR


def setup_logger(name: str = "agent_rag") -> logging.Logger:
    """
    创建/获取日志记录器

    Args:
        name: 日志器名称

    Returns:
        logging.Logger: 配置好的日志器实例
    """
    logger = logging.getLogger(name)

    # 避免重复添加 handler（多次调用时）
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # 日志格式
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. 控制台 handler（INFO 级别）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2. 文件 handler（DEBUG 级别，记录所有日志）
    log_dir = os.path.join(KB_DATA_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"app_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
```

### 4.3 关键日志点设计

在各模块中替换 `print()` 为 `logger.xxx()`：

| 模块 | 日志点 | 级别 |
|------|--------|------|
| `kb_manager.py` | 文件上传成功/失败 | INFO/ERROR |
| `kb_manager.py` | 文档导入成功（含文件名、chunk数） | INFO |
| `kb_manager.py` | 文档删除（含文件名、删除chunk数） | INFO |
| `kb_manager.py` | 重建索引开始/完成 | INFO |
| `kb_manager.py` | 重名文件跳过 | WARNING |
| `chat_interface.py` | 用户提问（含问题摘要） | INFO |
| `chat_interface.py` | Agent 响应（含来源类型、耗时） | INFO |
| `chat_interface.py` | Agent 调用失败 | ERROR |
| `nodes.py` | 检索结果数量、grade 判断结果 | DEBUG |
| `nodes.py` | 触发网络搜索兜底 | INFO |
| `nodes.py` | 速率限制重试 | WARNING |
| `graph.py` | Agent 图构建 | INFO |

### 4.4 日志示例

```
2026-07-22 23:10:15 | INFO     | agent_rag | 文档导入成功: langchain_tutorial.md (8 chunks)
2026-07-22 23:10:20 | INFO     | agent_rag | 用户提问: LangChain 是什么?
2026-07-22 23:10:20 | DEBUG    | agent_rag | 检索到 5 个文档
2026-07-22 23:10:21 | DEBUG    | agent_rag | grade_node 规则判断: 关键词匹配率 0.75 >= 0.3, 不触发搜索
2026-07-22 23:10:25 | INFO     | agent_rag | Agent 响应完成 (来源: knowledge_base, 耗时: 4.2s)
```

### 4.5 日志文件位置

```
data/logs/app_20260722.log
```

### 4.6 日志自动清理策略（已确认）

按用户确认：只保留最近 7 天日志，超过自动删除。

在 `setup_logger()` 中添加清理逻辑：

```python
def _clean_old_logs(log_dir: str, keep_days: int = 7):
    """
    清理超过指定天数的日志文件

    Args:
        log_dir: 日志目录
        keep_days: 保留天数（默认 7 天）
    """
    if not os.path.exists(log_dir):
        return

    import time
    current_time = time.time()
    cutoff_time = current_time - (keep_days * 24 * 60 * 60)

    for fname in os.listdir(log_dir):
        if not fname.startswith("app_") or not fname.endswith(".log"):
            continue
        file_path = os.path.join(log_dir, fname)
        # 用文件修改时间判断
        file_mtime = os.path.getmtime(file_path)
        if file_mtime < cutoff_time:
            try:
                os.remove(file_path)
                print(f"[logger] 已清理过期日志: {fname}")
            except Exception as e:
                print(f"[logger] 清理日志失败 {fname}: {e}")
```

在 `setup_logger()` 末尾调用 `_clean_old_logs(log_dir, keep_days=7)`。

---

## BUG-004-5: Ctrl+C 后不能关闭后端服务

### 5.1 问题描述

在终端按 Ctrl+C 后，Streamlit 进程不能正常退出，需要手动关闭终端或使用任务管理器结束进程。

### 5.2 根因分析

这是 Streamlit 在 Windows 上的已知问题，主要原因：

1. **Streamlit 内部使用 Uvicorn + asyncio**：asyncio 事件循环在 Windows 上对 KeyboardInterrupt 信号处理不完善
2. **后台线程未清理**：Streamlit 的文件监视器、WebSocket 连接等后台线程可能阻塞退出
3. **MemorySaver 持有资源**：LangGraph 的 MemorySaver 虽然是内存级的，但可能有线程引用

### 5.3 解决方案

**方案 A：添加信号处理和清理钩子（推荐）**

在 `main.py` 中添加 `atexit` 和 `signal` 处理：

```python
"""
Streamlit 应用入口

职责：组装界面，启动个人知识库问答 Agent 应用。

运行方式：
    streamlit run main.py
"""

import atexit
import signal
import sys

import streamlit as st

from app.ui.chat_interface import render_chat
from app.ui.kb_manager import render_kb_manager


def _cleanup(*args):
    """应用退出时的清理函数"""
    print("\n[main] 正在清理资源...")
    try:
        # 清理 LangGraph MemorySaver（如有）
        from app.agent.memory import get_checkpointer
        try:
            saver = get_checkprocessor()
            if hasattr(saver, "close"):
                saver.close()
        except Exception:
            pass
    except Exception:
        pass
    print("[main] 清理完成，退出应用")
    sys.exit(0)


def main():
    """应用主函数"""
    # 注册退出清理钩子
    atexit.register(_cleanup)
    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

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
```

**方案 B：禁用文件监视器（减少后台线程）**

启动时添加参数：

```bash
streamlit run main.py --server.fileWatcherType none --server.runOnSave false
```

**方案 C：在 Windows 上推荐使用 Ctrl+Break（而非 Ctrl+C）**

Windows 上 `Ctrl+Break` 比 `Ctrl+C` 更可靠地中断 Python 进程。但不是所有键盘都有 Break 键。

**方案 D：提供便捷的停止脚本**

新建 `scripts/stop_app.bat`（Windows 批处理）：

```batch
@echo off
echo 正在停止 Streamlit 应用...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8501 ^| findstr LISTENING') do (
    echo 终止进程 PID: %%a
    taskkill /F /PID %%a
)
echo 完成
pause
```

### 5.4 综合推荐方案（已确认）

按用户确认：保留默认 auto-reload（不禁用 `fileWatcherType`），改用「退出系统」按钮。

采用 **方案 A（信号处理）+ 方案 E（界面退出按钮，用户建议）+ 方案 D（兜底脚本）** 组合：

1. 在 `main.py` 添加 `atexit` + `signal` 钩子（方案 A）
2. 在侧边栏底部添加「🚪 退出系统」按钮（方案 E）：
   - 点击后调用 `os._exit(0)` 强制退出整个进程（包括 Streamlit 子进程）
   - 按钮二次确认，避免误触
3. 提供 `scripts/stop_app.bat` 作为终极兜底（方案 D）

**界面退出按钮实现**：

```python
# 在 components.py 的 render_config_panel() 中添加
if st.button("🚪 退出系统", use_container_width=True, type="primary"):
    st.session_state["_confirm_exit"] = True

if st.session_state.get("_confirm_exit", False):
    st.warning("确认退出系统？所有对话历史将丢失！")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("确认退出", type="primary", use_container_width=True):
            import os
            st.success("正在退出系统...")
            # 强制退出整个进程（包括 Streamlit 子进程）
            os._exit(0)
    with col2:
        if st.button("取消", use_container_width=True):
            st.session_state["_confirm_exit"] = False
            st.rerun()
```

### 5.5 验证方式

1. 启动应用
2. 在终端按 Ctrl+C
3. 确认显示「正在清理资源...清理完成，退出应用」并返回命令行提示符
4. 确认端口 8501 已释放（`netstat -ano | findstr :8501` 无输出）
5. 如果 Ctrl+C 仍无效，运行 `scripts/stop_app.bat` 确认可强制停止

---

## 修改文件清单

| 文件 | 修改类型 | 涉及 Bug |
|------|----------|----------|
| `app/ui/kb_manager.py` | 修改 | BUG-004-1, 2, 3 |
| `app/config/logger.py` | 新建 | BUG-004-4 |
| `app/config/__init__.py` | 修改 | BUG-004-4（导出 logger） |
| `app/ui/chat_interface.py` | 修改 | BUG-004-2, 4 |
| `app/agent/nodes.py` | 修改 | BUG-004-4（替换 print） |
| `app/agent/graph.py` | 修改 | BUG-004-4（添加日志） |
| `main.py` | 修改 | BUG-004-5 |
| `scripts/stop_app.bat` | 新建 | BUG-004-5 |

---

## 实施顺序建议

1. **BUG-004-4（日志模块）**：先建好日志基础设施，后续修改都可受益
2. **BUG-004-1（删除失败）**：最简单的修复，优先解决
3. **BUG-004-2（界面刷新）**：影响用户体验，紧随其后
4. **BUG-004-3（选择性导入）**：功能增强，最后实现
5. **BUG-004-5（Ctrl+C 退出）**：独立修改，可并行

---

## 风险评估

| 风险点 | 影响 | 缓解措施 |
|--------|------|----------|
| Chroma `get(where=...)` 在不同版本行为不一致 | 删除功能可能失效 | 代码中加入异常捕获和日志记录 |
| `st.multiselect` 的 default 参数在 rerun 后行为异常 | 选择状态可能丢失 | 使用 session_state 持久化选择 |
| 信号处理可能与 Streamlit 内部冲突 | 应用无法启动 | 用 try/except 包裹信号注册 |
| 日志文件无限增长 | 磁盘空间占用 | 按日期分文件，后续可加日志轮转 |

---

## 待确认事项（已全部确认）

1. **BUG-004-3 的 UI 布局**：✅ 放在「已导入文档」下方
2. **BUG-004-5 的文件监视器**：✅ 保留默认 auto-reload，改用「退出系统」按钮结束进程
3. **日志文件保留策略**：✅ 自动清理过期日志，只保留最近 7 天
