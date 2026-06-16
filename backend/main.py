"""
企业级RAG知识库系统 — FastAPI 主入口
=====================================
启动方式：
  uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

API 文档：
  http://localhost:8000/docs      — Swagger UI
  http://localhost:8000/redoc     — ReDoc
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import API_TITLE, API_VERSION, API_PREFIX
from backend.database import init_db
from backend.dependencies import init_managers
from backend.routers import documents, chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理。
    startup: 初始化数据库和向量库
    shutdown: 清理资源
    """
    # === 启动时 ===
    print("=" * 60)
    print(f"  {API_TITLE} v{API_VERSION}")
    print("=" * 60)
    print("[启动] 初始化数据库...")
    init_db()
    print("[启动] 数据库表创建完成")
    print("[启动] 初始化向量库和RAG链...")
    init_managers()
    print(f"[启动] API 文档: http://localhost:8000/docs")
    print(f"[启动] API 地址: http://localhost:8000{API_PREFIX}")
    print("=" * 60)

    yield  # 分隔线，下面为 shutdown 逻辑

    # === 关闭时 ===
    print("[关闭] 系统正在退出...")


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="""
## 企业级本地 RAG 知识库问答系统

完全离线运行，数据不出本地，无需付费 API。

### 核心功能
- **文档管理**：上传 PDF/TXT，自动解析、切分、向量化
- **智能问答**：基于检索增强生成 (RAG) 的精准回答
- **溯源引用**：每条回答可追溯到原始文档的具体位置
- **对话管理**：历史记录持久化、导出、统计

### 技术栈
- **后端**：FastAPI + SQLAlchemy + SQLite
- **向量检索**：FAISS + HuggingFace BGE-Small-Zh
- **大模型**：Ollama + Qwen2.5（本地运行）
- **前端**：Streamlit（独立启动）
    """,
    lifespan=lifespan,
)

# CORS 配置：允许 Streamlit 前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "*",  # 开发阶段宽松配置
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(documents.router, prefix=API_PREFIX)
app.include_router(chat.router, prefix=API_PREFIX)


@app.get("/")
def root():
    """根路径重定向到 API 文档"""
    return {
        "message": f"{API_TITLE} v{API_VERSION}",
        "docs": "/docs",
        "api_prefix": API_PREFIX,
    }


@app.get("/api/v1/health")
def health_check():
    """健康检查端点"""
    from core.llm_chain import OllamaManager

    return {
        "status": "ok",
        "service": API_TITLE,
        "version": API_VERSION,
        "ollama_installed": OllamaManager.check_ollama_installed(),
        "ollama_running": OllamaManager.check_ollama_running(),
    }
