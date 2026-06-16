"""
企业级RAG知识库系统 — 全局配置
==============================
所有参数集中管理，方便修改实验和部署。
"""

import os
import sys

# ========== HuggingFace 网络环境适配 ==========
# 国内用户通过镜像站加速模型下载，如需直连注释下面这行即可
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ========== 路径配置 ==========
# 注意：Windows 中文路径下 FAISS C++ 层可能无法写入
# 将 FAISS 索引和数据库放在用户目录（无中文），上传目录仍用项目路径
_base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = _base if os.path.isdir(_base) else os.getcwd()
USER_DATA_DIR = os.path.join(os.path.expanduser("~"), ".tiny_rag")
FAISS_INDEX_DIR = os.path.join(USER_DATA_DIR, "faiss_index")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploaded_docs")
DATA_DIR = os.path.join(USER_DATA_DIR, "data")

# ========== 数据库配置 ==========
DATABASE_URL = f"sqlite:///{os.path.join(DATA_DIR, 'tiny_rag.db')}"

# ========== 模型配置 ==========
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh"
LLM_MODEL_NAME = "qwen2.5:0.5b"
OLLAMA_BASE_URL = "http://localhost:11434"

# ========== 文档处理配置 ==========
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
SUPPORTED_EXTS = [".pdf", ".txt"]

# ========== 检索配置 ==========
TOP_K = 3
SIMILARITY_THRESHOLD = 0.3

# ========== Prompt 模板 ==========
RAG_PROMPT_TEMPLATE = """你是一个基于文档的知识助手。请严格根据以下提供的资料回答问题。

要求：
1. 如果资料中有明确答案，直接引用并总结。
2. 如果资料中部分涉及，说明"根据资料"并给出已有信息。
3. 如果资料中完全没有相关信息，请回答"根据现有资料无法回答此问题"。
4. 回答简洁、准确，不要编造资料中没有的内容。

【参考资料】
{context}

【用户问题】
{question}

【回答】"""

# ========== 服务配置 ==========
API_TITLE = "企业级RAG知识库系统"
API_VERSION = "1.0.0"
API_PREFIX = "/api/v1"

# 确保必要目录存在
for _dir in [FAISS_INDEX_DIR, UPLOAD_DIR, DATA_DIR]:
    os.makedirs(_dir, exist_ok=True)
