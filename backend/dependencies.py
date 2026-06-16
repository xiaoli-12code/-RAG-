"""
FastAPI 依赖注入
================
管理全局单例（向量库、RAG链）的生命周期。
"""

from core.vector_store import VectorStoreManager
from core.llm_chain import RAGChain

# ---- 全局单例（模块级变量，在启动时初始化）----
_vector_store: VectorStoreManager = None
_rag_chain: RAGChain = None


def init_managers():
    """在 FastAPI 启动时初始化向量库和 RAG 链"""
    global _vector_store, _rag_chain
    if _vector_store is None:
        print("[启动] 正在初始化向量库管理器...")
        _vector_store = VectorStoreManager()
        print(f"[启动] 向量库就绪，当前文档块数: {_vector_store.get_document_count()}")

    if _rag_chain is None:
        print("[启动] 正在初始化 RAG 链...")
        _rag_chain = RAGChain()
        print("[启动] RAG 链就绪")


def get_vector_store() -> VectorStoreManager:
    """依赖注入：获取向量库实例"""
    global _vector_store
    if _vector_store is None:
        init_managers()
    return _vector_store


def get_rag_chain() -> RAGChain:
    """依赖注入：获取 RAG 链实例"""
    global _rag_chain
    if _rag_chain is None:
        init_managers()
    return _rag_chain
