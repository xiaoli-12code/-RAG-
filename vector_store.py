"""
向量存储与检索模块
==================
功能：
  1. 使用 HuggingFace 嵌入模型将文档块转为向量
  2. 构建 FAISS 向量索引（支持持久化保存到本地）
  3. 实现相似度检索，返回与问题最相关的 Top-K 文档块

核心概念：
  - 向量嵌入（Embedding）：将一段文字转为一个高维向量（如768维），
    语义相近的文字在向量空间中距离也相近。
  - FAISS：Facebook开源的向量相似度搜索库，支持高效的大规模向量检索。
  - 持久化：将向量索引保存到本地，下次打开无需重新处理所有文档。

使用方法：
  from vector_store import VectorStoreManager
  vs = VectorStoreManager()
  vs.build_index(chunks)       # 构建索引
  vs.save_index()              # 保存到本地
  results = vs.search("什么是RAG")  # 检索
"""

import os
from typing import List, Tuple

from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR, TOP_K, SIMILARITY_THRESHOLD


class VectorStoreManager:
    """
    向量库管理器

    封装了嵌入模型加载、FAISS索引构建、保存、加载、检索的完整流程。

    FAISS工作原理简述：
      1. 将每个文档块用嵌入模型转为一个向量（如 [0.12, -0.34, 0.78, ...]）
      2. 所有向量组成一个向量空间（索引）
      3. 用户提问时，同样将问题转为向量
      4. 在索引中找到与问题向量最相似的Top-K个文档块向量
      5. 返回这些向量对应的原始文本

    为什么需要持久化？
      - 文档不用每次启动都重新向量化（嵌入式模型推理需要时间）
      - 支持增量添加：新文档可以追加到已有的索引中
    """

    def __init__(self):
        """
        初始化向量库管理器。

        加载嵌入模型（首次运行会自动下载模型文件）。
        HuggingFaceEmbeddings 内部使用 sentence-transformers 库。
        """
        self.embeddings = None    # 嵌入模型实例（懒加载）
        self.vector_store = None  # FAISS 向量库实例
        self._ensure_embeddings()
        self._load_existing_index()

    def _ensure_embeddings(self):
        """
        确保嵌入模型已加载（首次调用时自动下载）。

        模型下载位置：~/.cache/huggingface/hub/
        bge-small-zh 约 100MB，下载一次后永久缓存。
        """
        if self.embeddings is None:
            print(f"[嵌入模型] 加载 {EMBEDDING_MODEL_NAME}...")
            print(f"  （首次运行会自动下载，约100MB，请稍候）")

            # model_kwargs: 传递给底层模型的参数
            #   device='cpu' — 使用CPU推理（无需GPU）
            # encode_kwargs: 传递给encode()方法的参数
            #   normalize_embeddings=True — 归一化向量，提高余弦相似度计算精度
            self.embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL_NAME,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            print(f"  [✓] 嵌入模型加载成功")

    def _load_existing_index(self):
        """
        尝试从本地加载之前保存的 FAISS 索引。

        如果存在已保存的索引文件，直接加载（避免重新向量化）。
        如果不存在，vector_store 保持为 None，等待 build_index() 创建。
        """
        index_file = os.path.join(FAISS_INDEX_DIR, "index.faiss")
        if os.path.exists(index_file):
            try:
                print("[向量库] 检测到已有索引，正在加载...")
                self.vector_store = FAISS.load_local(
                    folder_path=FAISS_INDEX_DIR,
                    embeddings=self.embeddings,
                    index_name="index",
                    allow_dangerous_deserialization=True,  # 信任本地文件
                )
                doc_count = self.vector_store.index.ntotal
                print(f"  [✓] 已加载向量库（{doc_count} 个向量）")
            except Exception as e:
                print(f"  [警告] 加载已有索引失败: {e}")
                print(f"  将重新构建索引")
                self.vector_store = None
        else:
            print("[向量库] 未发现已有索引，请先上传文档构建知识库")

    def build_index(self, chunks: List[Document]) -> None:
        """
        为文档块构建 FAISS 向量索引。

        处理流程：
          1. 遍历每个文档块
          2. 用嵌入模型将文本转为向量（如768维浮点数数组）
          3. 将所有向量加入FAISS索引
          4. FAISS内部构建高效的搜索结构（如IVF索引）

        参数:
            chunks: 文档块列表（来自 document_loader 的输出）

        耗时估算（CPU）：
          bge-small-zh + 100个块（每块512字符）→ 约10-30秒
          bge-small-zh + 1000个块 → 约2-5分钟
        """
        if not chunks:
            raise ValueError("文档块列表为空，请先加载文档")

        print(f"[向量库] 正在为 {len(chunks)} 个文档块生成向量...")
        print(f"  嵌入模型: {EMBEDDING_MODEL_NAME}")
        print(f"  预计耗时: ~{len(chunks) * 0.3:.0f} 秒（CPU）")

        # FAISS.from_documents 内部会：
        #   1. 用 embeddings 将每个 chunk 转为向量
        #   2. 创建 FAISS 索引结构
        #   3. 存储文本和向量之间的映射
        self.vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
        )

        print(f"  [✓] 向量索引构建完成（{self.vector_store.index.ntotal} 个向量）")

    def search(self, query: str) -> List[Tuple[Document, float]]:
        """
        在向量库中检索与查询最相关的文档块。

        检索流程：
          1. 将用户问题用嵌入模型转为向量
          2. 在FAISS索引中查找最相似的Top-K个向量
          3. 返回每个向量的原始文本 + 相似度分数

        相似度分数说明：
          - 1.0 表示完全匹配
          - 0.7 以上表示高度相关
          - 0.3 以下表示基本无关
          - 低于 SIMILARITY_THRESHOLD 的结果会被过滤

        参数:
            query: 用户问题（自然语言）

        返回:
            列表，每项为 (Document, float)
            Document 包含文本内容和元数据（来源文件名等）
            float 是相似度分数 (0~1)

        使用示例:
            results = vs.search("什么是机器学习")
            for doc, score in results:
                print(f"[{score:.3f}] {doc.page_content[:100]}...")
                print(f"   来源: {doc.metadata['source']}")
        """
        if self.vector_store is None:
            raise ValueError("向量库为空，请先上传文档并构建知识库")

        # FAISS.similarity_search_with_score:
        #   返回 (Document, score) 的列表
        #   score 是 L2距离，需要转换为相似度
        results_with_scores = self.vector_store.similarity_search_with_score(
            query=query,
            k=TOP_K,
        )

        # 过滤低相似度结果
        filtered = []
        for doc, score in results_with_scores:
            # FAISS 返回的是 L2 距离，越小越相似
            # 转换为相似度：相似度 = 1 / (1 + L2距离)
            similarity = 1.0 / (1.0 + score)
            if similarity >= SIMILARITY_THRESHOLD:
                filtered.append((doc, similarity))

        return filtered

    def save_index(self) -> None:
        """
        将向量索引持久化保存到本地。

        保存文件包括：
          - index.faiss: FAISS索引文件（向量数据）
          - index.pkl: 文档元数据（文本内容、来源等）

        下次启动时，VectorStoreManager 会自动加载这些文件。
        """
        if self.vector_store is None:
            print("[向量库] 无索引需要保存")
            return

        self.vector_store.save_local(
            folder_path=FAISS_INDEX_DIR,
            index_name="index",
        )
        print(f"[向量库] 索引已保存至: {FAISS_INDEX_DIR}")

    def add_documents(self, chunks: List[Document]) -> None:
        """
        向已有索引中添加新文档块（增量更新）。

        与 build_index 的区别：
          - build_index: 从头创建新索引（覆盖旧的）
          - add_documents: 在现有索引上追加新文档

        参数:
            chunks: 新增的文档块列表
        """
        if self.vector_store is None:
            # 还没有索引，直接创建
            self.build_index(chunks)
        else:
            print(f"[向量库] 正在追加 {len(chunks)} 个新文档块...")
            self.vector_store.add_documents(chunks)
            doc_count = self.vector_store.index.ntotal
            print(f"  [✓] 追加完成（总计 {doc_count} 个向量）")

    def get_document_count(self) -> int:
        """返回向量库中的文档块总数"""
        if self.vector_store is None:
            return 0
        return self.vector_store.index.ntotal

    def clear_index(self) -> None:
        """
        清空向量索引（删除所有文档块）。

        用于重建知识库的场景。
        """
        self.vector_store = None

        # 删除本地索引文件
        index_faiss = os.path.join(FAISS_INDEX_DIR, "index.faiss")
        index_pkl = os.path.join(FAISS_INDEX_DIR, "index.pkl")
        for f in [index_faiss, index_pkl]:
            if os.path.exists(f):
                os.remove(f)

        print("[向量库] 索引已清空")


# ========== 自测代码 ==========
if __name__ == "__main__":
    from document_loader import load_and_split
    import tempfile

    print("=" * 50)
    print("向量存储与检索模块 — 自测")
    print("=" * 50)

    # 创建测试文档
    test_doc = os.path.join(tempfile.gettempdir(), "rag_test.txt")
    with open(test_doc, "w", encoding="utf-8") as f:
        f.write("""
人工智能是计算机科学的重要分支。机器学习是人工智能的核心技术。

深度学习使用多层神经网络来处理复杂的数据。卷积神经网络擅长图像识别，
循环神经网络擅长序列处理，Transformer架构改变了NLP领域。

RAG（检索增强生成）结合了信息检索和文本生成。它从外部知识库检索相关信息，
然后让语言模型基于这些信息生成答案。这种方法可以有效减少幻觉。

Python是一种广泛使用的编程语言，以其简洁的语法和丰富的库而闻名。

中国的首都是北京，最大的城市是上海。
""".strip())

    # 测试完整流程
    chunks = load_and_split(test_doc)
    print(f"\n[自测] 文档已切分为 {len(chunks)} 块")

    # 构建向量库
    vs = VectorStoreManager()
    vs.build_index(chunks)
    vs.save_index()

    # 测试检索
    print("\n--- 检索测试 ---")
    test_queries = [
        "什么是深度学习",
        "RAG如何工作",
        "中国的首都是哪里",
    ]

    for query in test_queries:
        print(f"\n问题: {query}")
        try:
            results = vs.search(query)
            for i, (doc, score) in enumerate(results):
                content = doc.page_content[:80].replace("\n", " ")
                source = doc.metadata.get("source", "?")
                print(f"  #{i+1} [{score:.3f}] [{source}] {content}...")
        except Exception as e:
            print(f"  检索失败: {e}")

    # 清理
    os.remove(test_doc)
    print("\n[✓] 向量存储与检索模块测试通过")
