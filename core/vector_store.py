"""
向量存储与检索模块
==================
功能：
  1. 使用 HuggingFace 嵌入模型将文档块转为向量
  2. 构建 FAISS 向量索引（支持持久化保存到本地）
  3. 实现相似度检索，返回与问题最相关的 Top-K 文档块

核心概念：
  - 向量嵌入（Embedding）：将一段文字转为一个高维向量
  - FAISS：Facebook开源的向量相似度搜索库
  - 持久化：将向量索引保存到本地，下次打开无需重新处理所有文档
"""

import os
import sys
from typing import List, Tuple

# ---- HuggingFace 网络环境适配（国内用户）----
# 如果设置了 HF_ENDPOINT 环境变量则使用镜像站
# 用法: set HF_ENDPOINT=https://hf-mirror.com
# 或在 config.py 中设置 HF_ENDPOINT 变量

from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from backend.config import EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR, TOP_K, SIMILARITY_THRESHOLD


class VectorStoreManager:
    """
    向量库管理器

    封装了嵌入模型加载、FAISS索引构建、保存、加载、检索的完整流程。
    """

    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self._ensure_embeddings()
        self._load_existing_index()

    def _ensure_embeddings(self):
        """确保嵌入模型已加载（首次调用时自动下载）"""
        if self.embeddings is None:
            print(f"[嵌入模型] 加载 {EMBEDDING_MODEL_NAME}...")
            print(f"  （首次运行会自动下载，约100MB，请稍候）")

            self.embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL_NAME,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            print(f"  [OK] 嵌入模型加载成功")

    def _load_existing_index(self):
        """尝试从本地加载之前保存的 FAISS 索引"""
        index_file = os.path.join(FAISS_INDEX_DIR, "index.faiss")
        if os.path.exists(index_file):
            try:
                print("[向量库] 检测到已有索引，正在加载...")
                self.vector_store = FAISS.load_local(
                    folder_path=FAISS_INDEX_DIR,
                    embeddings=self.embeddings,
                    index_name="index",
                    allow_dangerous_deserialization=True,
                )
                doc_count = self.vector_store.index.ntotal
                print(f"  [OK] 已加载向量库（{doc_count} 个向量）")
            except Exception as e:
                print(f"  [警告] 加载已有索引失败: {e}")
                print(f"  将重新构建索引")
                self.vector_store = None
        else:
            print("[向量库] 未发现已有索引，请先上传文档构建知识库")

    def build_index(self, chunks: List[Document]) -> None:
        """为文档块构建 FAISS 向量索引"""
        if not chunks:
            raise ValueError("文档块列表为空，请先加载文档")

        print(f"[向量库] 正在为 {len(chunks)} 个文档块生成向量...")
        print(f"  嵌入模型: {EMBEDDING_MODEL_NAME}")
        print(f"  预计耗时: ~{len(chunks) * 0.3:.0f} 秒（CPU）")

        self.vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
        )

        print(f"  [OK] 向量索引构建完成（{self.vector_store.index.ntotal} 个向量）")

    def search(self, query: str) -> List[Tuple[Document, float]]:
        """在向量库中检索与查询最相关的文档块"""
        if self.vector_store is None:
            return []

        results_with_scores = self.vector_store.similarity_search_with_score(
            query=query,
            k=TOP_K,
        )

        # FAISS 返回 L2 距离，转换为相似度
        filtered = []
        for doc, score in results_with_scores:
            similarity = 1.0 / (1.0 + score)
            if similarity >= SIMILARITY_THRESHOLD:
                filtered.append((doc, similarity))

        return filtered

    def save_index(self) -> None:
        """将向量索引持久化保存到本地"""
        if self.vector_store is None:
            print("[向量库] 无索引需要保存")
            return

        self.vector_store.save_local(
            folder_path=FAISS_INDEX_DIR,
            index_name="index",
        )
        print(f"[向量库] 索引已保存至: {FAISS_INDEX_DIR}")

    def add_documents(self, chunks: List[Document]) -> None:
        """向已有索引中添加新文档块（增量更新）"""
        if self.vector_store is None:
            self.build_index(chunks)
        else:
            print(f"[向量库] 正在追加 {len(chunks)} 个新文档块...")
            self.vector_store.add_documents(chunks)
            doc_count = self.vector_store.index.ntotal
            print(f"  [OK] 追加完成（总计 {doc_count} 个向量）")

    def get_document_count(self) -> int:
        """返回向量库中的文档块总数"""
        if self.vector_store is None:
            return 0
        return self.vector_store.index.ntotal

    def clear_index(self) -> None:
        """清空向量索引"""
        self.vector_store = None
        index_faiss = os.path.join(FAISS_INDEX_DIR, "index.faiss")
        index_pkl = os.path.join(FAISS_INDEX_DIR, "index.pkl")
        for f in [index_faiss, index_pkl]:
            if os.path.exists(f):
                os.remove(f)
        print("[向量库] 索引已清空")

    def delete_document_chunks(self, filename: str) -> int:
        """
        删除指定文档的所有向量块（需要重建索引）。
        返回剩余的向量数量。

        FAISS 不支持直接删除单个向量，所以采用：
        获取所有文档 → 过滤掉要删除的 → 重建索引
        """
        if self.vector_store is None:
            return 0

        # 获取索引中所有文档的 ID 和元数据
        doc_dict = self.vector_store.docstore._dict

        # 找到要删除的文档 ID
        ids_to_delete = []
        for doc_id, doc in doc_dict.items():
            if doc.metadata.get("source") == filename:
                ids_to_delete.append(doc_id)

        if not ids_to_delete:
            return self.vector_store.index.ntotal

        # FAISS 的 remove_ids 方法
        self.vector_store.delete(ids_to_delete)

        remaining = self.vector_store.index.ntotal
        print(f"[向量库] 已删除 '{filename}' 的 {len(ids_to_delete)} 个块，剩余 {remaining} 个向量")
        self.save_index()
        return remaining
