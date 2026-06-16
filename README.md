# 企业级 RAG 知识库问答系统 (Tiny-RAG Enterprise)

完全离线运行的 RAG（检索增强生成）知识库问答系统。**前后端分离架构**：FastAPI 后端 + Streamlit 前端 + SQLite 数据库。上传 PDF/TXT → 向量化 → 智能问答 → 对话持久化 → 一键导出。

## 架构一览

```
用户浏览器 (Streamlit:8501) ──HTTP──→ FastAPI 后端 (:8000)
                                        ├── SQLite 数据库 (对话记录 + 文档管理)
                                        ├── FAISS 向量库 (语义检索)
                                        └── Ollama LLM (本地大模型)
```

## 项目结构

```
tiny_rag/
├── backend/                     # 后端服务
│   ├── main.py                  # FastAPI 入口 + CORS + 生命周期
│   ├── config.py                # 全局配置（模型、路径、Prompt）
│   ├── database.py              # SQLAlchemy 引擎 + Session 管理
│   ├── models.py                # ORM 模型（Document, ChatRecord）
│   ├── schemas.py               # Pydantic 请求/响应模型
│   ├── dependencies.py          # FastAPI 依赖注入（单例管理）
│   ├── routers/
│   │   ├── documents.py         # 文档上传/列表/删除 API
│   │   └── chat.py              # 问答/历史/导出/统计 API
│   └── services/
│       ├── document_service.py  # 文档管理服务层
│       └── rag_service.py       # RAG 问答服务层
├── core/                        # RAG 核心引擎（独立可复用）
│   ├── document_loader.py       # PDF/TXT 加载 + 智能切分
│   ├── vector_store.py          # FAISS 向量存储 + 检索
│   └── llm_chain.py             # Ollama 调用 + Prompt 组装
├── data/                        # 数据目录
│   └── test_doc_ai_basics.txt   # 评测用测试文档
├── frontend.py                  # Streamlit 前端（通过 HTTP 调 API）
├── evaluate.py                  # 量化评测脚本
├── requirements.txt
└── README.md
```

## 功能

| 功能 | 说明 | 对应 API |
|------|------|----------|
| 📄 多文档上传 | PDF/TXT 上传 → 自动解析 → 智能切分 → 向量化 | `POST /api/v1/documents/upload` |
| 📋 文档管理 | 查看/删除已上传文档，联动清理向量索引 | `GET/DELETE /api/v1/documents` |
| 💬 RAG 问答 | 检索相关段落 → 组装 Prompt → LLM 生成 → 溯源引用 | `POST /api/v1/chat/query` |
| 📜 对话历史 | 所有问答自动持久化到 SQLite，刷新不丢失 | `GET /api/v1/chat/history` |
| 📥 导出对话 | 一键导出全部对话为 JSON 文件下载 | `GET /api/v1/chat/history/export` |
| 📊 量化统计 | 对话次数、响应时间、来源数、活跃度 | `GET /api/v1/chat/stats` |
| 🔬 自动评测 | 10 道测试题，检索+回答+性能量化对比 | `python evaluate.py` |

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 后端框架 | FastAPI | 异步 Web 框架，自动生成 API 文档 |
| 数据库 | SQLite + SQLAlchemy 2.0 | 本地零配置，ORM 操作 |
| 数据校验 | Pydantic 2.x | 请求/响应自动校验 |
| 文档处理 | PyMuPDF + LangChain | PDF 文本提取、语义切分 |
| 向量嵌入 | HuggingFace BGE-Small-Zh | 中文语义向量化（100MB） |
| 向量检索 | FAISS | Facebook 开源向量搜索库 |
| 语言模型 | Ollama + Qwen2.5:0.5B | 本地推理（~400MB） |
| 前端 | Streamlit | Python Web UI |

## 快速开始

### 第一步：安装 Ollama（可选，但强烈推荐）

1. 访问 [ollama.com](https://ollama.com) 下载并安装
2. 下载模型：
```bash
ollama pull qwen2.5:0.5b
```

### 第二步：安装 Python 依赖

```bash
cd tiny_rag
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第三步：启动后端

```bash
# 终端1：启动 FastAPI 后端
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

启动后访问：
- API 文档（Swagger）: http://localhost:8000/docs
- 健康检查: http://localhost:8000/api/v1/health

### 第四步：启动前端

```bash
# 终端2：启动 Streamlit 前端
streamlit run frontend.py
```

浏览器打开 http://localhost:8501

### 第五步：开始使用

1. 在左侧上传 PDF/TXT 文档 → 点击"构建知识库"
2. 在底部输入框提问 → 回车发送
3. 查看 AI 回答 + 可折叠的引用来源
4. 点击"导出对话"下载完整对话历史

## 量化评测

```bash
# 确保后端已启动，然后运行评测
python evaluate.py
```

评测输出示例：
```
📊 汇总报告
📁 检索质量:
  平均检索分: 85.00%
  平均来源相关度: 0.723
💬 回答质量:
  平均回答分: 78.33%
  拒答率: 1/10 (10.0%)
⏱️ 性能指标:
  平均响应时间: 3200ms
📈 RAG 提升效果:
  RAG 回答分: 78.33%
  纯LLM回答分: 42.00%
  绝对提升: 36.33% (36.3 个百分点)
```

## API 概览

所有接口前缀 `/api/v1`

### 文档管理
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/documents/upload` | 上传 PDF/TXT（multipart/form-data） |
| GET | `/documents` | 获取文档列表 |
| GET | `/documents/{id}` | 获取文档详情 |
| DELETE | `/documents/{id}` | 删除文档及向量索引 |

### 对话问答
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/chat/query` | RAG 问答 |
| GET | `/chat/history` | 对话历史（分页） |
| DELETE | `/chat/history` | 清空对话历史 |
| GET | `/chat/history/export` | 导出对话为 JSON 下载 |
| GET | `/chat/stats` | 量化统计指标 |

### 系统
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |

## 配置说明

编辑 `backend/config.py`：

```python
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh"  # 嵌入模型
LLM_MODEL_NAME = "qwen2.5:0.5b"              # LLM模型
CHUNK_SIZE = 512                              # 文档块大小(字符)
TOP_K = 3                                     # 检索数量
OLLAMA_BASE_URL = "http://localhost:11434"    # Ollama地址
```
