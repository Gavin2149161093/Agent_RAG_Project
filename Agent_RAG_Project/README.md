# 📚 基于 RAG 的个人知识库问答 Agent

上传你的文档，让 AI 基于你的私有资料回答，并标注每条答案的来源。知识库答不了时，自动搜索网络兜底。

## ✨ 核心特色

- **私有知识问答**：上传 PDF/Markdown/TXT/HTML，AI 基于你的文档回答
- **答案可溯源**：每条答案标注来源文件名/URL，可核实，不编造
- **多轮追问**：支持对话上下文，无需重复描述
- **自动兜底**：知识库答不了时自动搜索网络，明确标注"来自网络"
- **本地部署**：数据存储在本地，仅调用模型 API，隐私可控

## 🚀 快速开始

### 环境要求

- Python 3.10+
- Conda（推荐）或 venv
- API 密钥：[DashScope](https://bailian.console.aliyun.com/)（阿里云百炼）+ [Tavily](https://tavily.com/)

### 安装

```powershell
# 1. 创建环境
conda create -n agent_rag python=3.10 -y
conda activate agent_rag

# 2. 安装依赖
cd Agent_RAG_Project
pip install -r requirements.txt

# 3. 配置 API 密钥
Copy-Item .env.example .env
# 编辑 .env，填写 DASHSCOPE_API_KEY 和 TAVILY_API_KEY

# 4. 启动应用
streamlit run main.py
```

浏览器访问 `http://localhost:8501` → 上传文档 → 导入 → 提问。

## 🏗️ 项目结构

```
Agent_RAG_Project/
├── app/                    # 应用主包
│   ├── agent/              # LangGraph 状态图编排
│   ├── config/             # 配置管理（环境变量 + 日志）
│   ├── loaders/            # 文档加载器（PDF/MD/TXT/HTML）
│   ├── embeddings/         # Embedding 模型工厂
│   ├── splitters/          # 文本切分策略
│   ├── vectorstore/        # Chroma 向量库管理
│   ├── retrievers/         # 检索器（向量/BM25/混合/重排序）
│   ├── tools/              # Agent 工具（知识库检索 + 网络搜索）
│   ├── ui/                 # Streamlit 界面
│   └── rag_pipeline.py     # RAG 流程编排
├── data/                   # 数据目录（上传文件/向量库/日志）
├── docs/                   # 文档
├── bug_docs/               # Bug 记录
├── tests/                  # 测试
├── main.py                 # 应用入口
└── requirements.txt        # 依赖清单
```

## 🧠 技术栈

| 层次 | 选型 |
|:---|:---|
| LLM | DashScope qwen3.5-plus（OpenAI 兼容模式） |
| Embedding | DashScope text-embedding-v4（1024 维） |
| Rerank | DashScope qwen3-rerank |
| 向量库 | Chroma（本地持久化） |
| 检索 | 向量检索 + BM25 关键词检索 + RRF 混合融合 |
| Agent | LangGraph（4 节点状态图：检索→评估→搜索→生成） |
| 界面 | Streamlit |
| 搜索兜底 | Tavily Search API |
| 监控 | LangSmith（可选链路追踪） |

## 📖 文档

| 文档 | 说明 |
|:---|:---|
| [项目使用手册](docs/V1.0项目使用手册.md) | 安装、配置、操作指南、FAQ |
| [技术架构说明](docs/V1.0技术架构说明.md) | 技术栈、模块详解、数据流、算法 |
| [业务流程与应用场景](docs/V1.0业务流程与应用场景.md) | 8 个应用场景、能力边界 |
| [路线图与体验优化](docs/V1.0路线图与体验优化.md) | 版本计划、优化清单 |
| [v2.0 版本规划](docs/v2.0版本规划文档.md) | SqliteSaver 持久化方案 |

## ⚙️ 配置

所有配置通过 `.env` 文件管理（详见 [.env.example](.env.example)）：

```dotenv
DASHSCOPE_API_KEY=sk-xxx          # 必填
TAVILY_API_KEY=tvly-xxx           # 必填
DASHSCOPE_MODEL=qwen3.5-plus      # 对话模型
DASHSCOPE_EMBED_MODEL=text-embedding-v4  # Embedding 模型
```

## 🔒 数据与隐私

| 数据类型 | 存储位置 | 退出后 |
|:---|:---|:---:|
| 上传的源文件 | `data/uploads/` | ✅ 保留 |
| 向量库文档 | `data/vector_db/chroma.sqlite3` | ✅ 保留 |
| 日志文件 | `data/logs/`（7 天自动清理） | ✅ 保留 |
| 对话历史 | 内存（v1.0） | ❌ 丢失（v2.0 修复） |

## ✅ 当前状态

- **版本**：v1.0.0（已完成 4 阶段开发）
- **功能**：RAG 全流程 + Agent 编排 + Streamlit UI + 知识库管理 + 日志系统
- **已知问题**：详见 [BUG-002](bug_docs/BUG-002_dashscope_rate_limit_429.md)（限流）、[BUG-003](bug_docs/BUG-003_rule_grade_mode_pronoun_coreference.md)（代词共指）

## 🗺️ 路线图

```
v1.0（当前）→ v1.x（体验优化）→ v2.0（SqliteSaver 持久化）→ v3.0（生产化部署）
```

详见 [路线图文档](docs/V1.0路线图与体验优化.md)。

## 📄 许可证

MIT License