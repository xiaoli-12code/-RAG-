"""
本地RAG知识库问答系统 — 全局配置文件
=====================================
所有参数集中管理，方便修改实验。

用户可以自由修改：
  - 嵌入模型（EMBEDDING_MODEL_NAME）
  - LLM模型（LLM_MODEL_NAME）
  - 文档切分大小（CHUNK_SIZE）
  - 检索返回数量（TOP_K）
  - Prompt模板
"""

import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")    # 向量库持久化目录
UPLOAD_DIR = os.path.join(BASE_DIR, "uploaded_docs")       # 用户上传文档暂存

# ========== 模型配置 ==========
# 嵌入模型：将文本转为向量
# 推荐选择：
#   bge-small-zh —— BAAI中文嵌入（轻量，适合CPU，约100MB）
#   bge-small-en —— BAAI英文嵌入（轻量）
#   m3e-base —— M3E中文嵌入（效果好，约400MB）
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh"

# 语言模型：通过Ollama本地调用
# 推荐选择：
#   qwen2.5:0.5b —— 通义千问0.5B（最小，~400MB，CPU可用）
#   qwen2.5:1.5b —— 通义千问1.5B（~1GB，效果更好）
#   qwen2.5:7b   —— 通义千问7B（~4GB，效果最好但需要更多内存）
LLM_MODEL_NAME = "qwen2.5:0.5b"

# Ollama服务地址（默认本地）
OLLAMA_BASE_URL = "http://localhost:11434"

# ========== 文档处理配置 ==========
CHUNK_SIZE = 512          # 每个文档块的字符数
CHUNK_OVERLAP = 50        # 相邻块的重叠字符数（避免一句话被切断）
SUPPORTED_EXTS = [".pdf", ".txt"]  # 支持的文件格式

# ========== 检索配置 ==========
TOP_K = 3                 # 检索返回的文档块数量
SIMILARITY_THRESHOLD = 0.3  # 相似度最低阈值（低于此值的结果丢弃）

# ========== Prompt 模板 ==========
# 系统通过此模板将检索到的上下文和用户问题组装成最终提示词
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

# ========== Streamlit 界面配置 ==========
PAGE_TITLE = "本地RAG知识库问答系统"
PAGE_ICON = "📚"
SIDEBAR_TITLE = "知识库管理"

# 确保必要目录存在
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
