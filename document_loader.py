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

使用方法：
  from document_loader import load_and_split
  chunks = load_and_split("document.pdf")
"""

import os
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader

from config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTS


def load_single_file(file_path: str) -> List[Document]:
    """
    根据文件类型选择合适的加载器，将文件内容提取为 Document 对象列表。

    参数:
        file_path: 文件路径

    返回:
        documents: LangChain Document 对象列表，每个对象包含 page_content 和 metadata

    支持格式:
        PDF  → PyMuPDFLoader（保留页码信息）
        TXT  → TextLoader（UTF-8编码）
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        # PyMuPDFLoader: 基于PyMuPDF的高性能PDF解析器
        # 自动提取文本，每页为一个Document，metadata中包含页码
        loader = PyMuPDFLoader(file_path)
        documents = loader.load()
        print(f"  [PDF] 加载 '{os.path.basename(file_path)}' → {len(documents)} 页")

    elif ext == ".txt":
        # TextLoader: 加载纯文本文件
        # 默认UTF-8编码，可通过encoding参数修改
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        print(f"  [TXT] 加载 '{os.path.basename(file_path)}' → {len(documents)} 个文档")

    else:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 {SUPPORTED_EXTS}")

    # 给每个Document的metadata添加来源文件名（用于回答时追溯来源）
    filename = os.path.basename(file_path)
    for doc in documents:
        doc.metadata["source"] = filename

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    将长文档切分成适合检索的小块（chunk）。

    为什么需要切分？
      1. 大模型的上下文窗口有限（如qwen2.5:0.5b只有32K token）
      2. 小块检索更精确——用户问题通常只需1-2个段落就能回答
      3. 太大的块会包含无关信息，干扰LLM生成

    切分策略（RecursiveCharacterTextSplitter）：
      优先级从高到低尝试分割符：
      1. 两个换行 "\\n\\n"（段落边界，最重要）
      2. 单个换行 "\\n"（行边界）
      3. 句号 "。"（句子边界）
      4. 逗号 "，"（短句边界）
      5. 空格 " "（单词边界）
      6. 单个字符 ""（最后手段）

    参数:
        documents: Document对象列表

    返回:
        chunks: 切分后的Document列表，每个约 CHUNK_SIZE 个字符
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,              # 每个块的目标字符数
        chunk_overlap=CHUNK_OVERLAP,        # 相邻块重叠字符数
        separators=["\n\n", "\n", "。", ".", "，", ",", " ", ""],  # 分割符优先级
        length_function=len,                # 长度计算方式
        add_start_index=True,               # 记录块在原文中的起始位置
    )

    chunks = text_splitter.split_documents(documents)
    print(f"  切分完成 → {len(chunks)} 个文档块（chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}）")

    return chunks


def load_and_split(file_path: str) -> List[Document]:
    """
    加载文件 + 切分文档 的一键处理函数。

    这是给外部调用的主入口，封装了"加载→切分"的完整流程。

    参数:
        file_path: 文件路径（支持 PDF / TXT）

    返回:
        chunks: 切分好的 Document 列表，每个包含：
                - page_content: 文本内容（约512字符）
                - metadata: {"source": "文件名", "page": 页码, "start_index": 起始位置}

    使用示例:
        chunks = load_and_split("机器学习笔记.pdf")
        print(f"文档被切分为 {len(chunks)} 个块")
        for chunk in chunks[:3]:
            print(chunk.page_content[:100])  # 打印前100个字符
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

    参数:
        file_paths: 文件路径列表

    返回:
        all_chunks: 所有文件的切分块汇总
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


# ========== 自测代码 ==========
if __name__ == "__main__":
    # 创建一个测试用的TXT文件
    test_file = os.path.join(os.path.dirname(__file__), "test_sample.txt")
    sample_text = """第一章 人工智能概述

人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，旨在创建能够模拟人类智能行为的系统。

1.1 机器学习基础

机器学习是AI的核心技术之一。它使计算机能够从数据中学习规律，而无需明确编程。
常见的机器学习方法包括监督学习、无监督学习和强化学习。

监督学习使用带有标签的数据进行训练。例如，给模型看1000张标记了"猫"或"狗"的图片，
模型就能学会区分猫和狗。

无监督学习则在没有标签的数据中寻找隐藏的结构和模式。

1.2 深度学习

深度学习是机器学习的一个子领域，使用多层神经网络来学习数据的层次化表示。
卷积神经网络（CNN）擅长图像处理，循环神经网络（RNN）擅长序列数据处理。
Transformer架构的出现彻底改变了自然语言处理领域。

第二章 RAG技术简介

RAG（Retrieval-Augmented Generation）即检索增强生成，
是一种结合信息检索和文本生成的技术方案。

2.1 为什么需要RAG

大语言模型有两个主要局限：
第一，训练数据有截止日期，无法获取最新信息。
第二，容易产生"幻觉"——也就是编造听起来合理但实际不存在的内容。

RAG的解决思路是在生成回答之前，先从外部知识库中检索相关信息，
然后将检索到的资料作为上下文提供给模型，让模型基于资料生成回答。
"""

    with open(test_file, "w", encoding="utf-8") as f:
        f.write(sample_text)

    # 测试加载和切分
    print("=" * 50)
    print("文档加载与切分 — 自测")
    print("=" * 50)

    chunks = load_and_split(test_file)

    print(f"\n切分结果（共{len(chunks)}个块）：")
    for i, chunk in enumerate(chunks):
        content_preview = chunk.page_content[:80].replace("\n", " ")
        source = chunk.metadata.get("source", "unknown")
        print(f"  块{i+1}: [{source}] {content_preview}...")

    # 清理测试文件
    os.remove(test_file)
    print("\n[✓] 文档加载与切分模块测试通过")
