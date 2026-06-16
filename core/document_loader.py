"""
文档加载与切分模块
==================
功能：
  1. 加载 PDF / TXT 文件并提取文本内容
  2. 使用 RecursiveCharacterTextSplitter 按语义边界智能分段
  3. 保留来源文件名，便于追溯引用来源

核心概念：
  - 文档切分不是简单按字符数切割，而是按段落/换行/句号等自然边界
  - 相邻块之间有重叠，避免一个完整句子被切断在两个块里
  - 每个块带有 metadata（来源文件名、页码等），回答时可以引用
"""

import os
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTS


def load_single_file(file_path: str) -> List[Document]:
    """
    根据文件类型选择合适的加载器，将文件内容提取为 Document 对象列表。

    参数:
        file_path: 文件路径

    返回:
        documents: LangChain Document 对象列表
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
        documents = loader.load()
        print(f"  [PDF] 加载 '{os.path.basename(file_path)}' → {len(documents)} 页")

    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        print(f"  [TXT] 加载 '{os.path.basename(file_path)}' → {len(documents)} 个文档")

    else:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 {SUPPORTED_EXTS}")

    # 给每个Document的metadata添加来源文件名
    filename = os.path.basename(file_path)
    for doc in documents:
        doc.metadata["source"] = filename

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    将长文档切分成适合检索的小块（chunk）。

    切分策略（RecursiveCharacterTextSplitter）：
      优先级从高到低尝试分割符：
      1. 两个换行 "\\n\\n"（段落边界）
      2. 单个换行 "\\n"（行边界）
      3. 句号 "。"（句子边界）
      4. 逗号 "，"（短句边界）
      5. 空格 " "（单词边界）
      6. 单个字符 ""（最后手段）
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ".", "，", ",", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"  切分完成 → {len(chunks)} 个文档块（chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）")

    return chunks


def load_and_split(file_path: str) -> List[Document]:
    """
    加载文件 + 切分文档 的一键处理函数。

    参数:
        file_path: 文件路径（支持 PDF / TXT）

    返回:
        chunks: 切分好的 Document 列表
    """
    print(f"[文档处理] '{os.path.basename(file_path)}'")

    # 第一步：加载文件
    documents = load_single_file(file_path)

    # 第二步：切分为小块
    chunks = split_documents(documents)

    return chunks


def load_and_split_multiple(file_paths: List[str]) -> List[Document]:
    """
    批量加载和切分多个文件。
    """
    all_chunks = []
    for path in file_paths:
        try:
            chunks = load_and_split(path)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"  [警告] 处理 '{path}' 时出错: {e}")
            continue

    print(f"\n[总计] {len(file_paths)} 个文件 → {len(all_chunks)} 个文档块")
    return all_chunks
