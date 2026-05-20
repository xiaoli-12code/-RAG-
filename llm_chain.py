"""
RAG 检索增强生成链
==================
功能：
  1. 将用户问题 + 检索到的上下文 + Prompt模板组装成完整提示词
  2. 调用 Ollama 本地大模型生成回答
  3. 返回回答内容和引用来源

核心概念：
  RAG = Retrieval（检索）+ Augmented（增强）+ Generation（生成）
  即"先查资料 → 把资料塞进提示词 → 让模型看着资料回答"

  Ollama 是什么？
    Ollama 是一个本地运行大模型的工具，支持一键下载和运行开源模型。
    类比：就像 Docker 运行容器一样，Ollama 运行大模型。
    安装地址：https://ollama.com

使用方法：
  from llm_chain import RAGChain
  chain = RAGChain()
  answer, sources = chain.answer("什么是机器学习", retrieved_docs)
"""

import subprocess
import sys
import time
from typing import List, Tuple

from langchain.schema import Document

from config import (
    LLM_MODEL_NAME,
    OLLAMA_BASE_URL,
    RAG_PROMPT_TEMPLATE,
)


class OllamaManager:
    """
    Ollama 服务管理器

    负责检查 Ollama 是否安装和运行、自动拉取模型。

    为什么需要这个？
      如果 Ollama 没启动或模型没下载，直接调用会报错。
      这个类在系统启动时主动检查并给出明确的解决指引。
    """

    @staticmethod
    def check_ollama_installed() -> bool:
        """
        检查系统是否安装了 Ollama。

        Windows: 检查 ollama.exe 是否在 PATH 中
        Mac/Linux: 检查 ollama 命令是否可用
        """
        try:
            result = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.returncode == 0
        except FileNotFoundError:
            return False
        except Exception:
            return False

    @staticmethod
    def check_ollama_running() -> bool:
        """
        检查 Ollama 服务是否在运行。
        尝试访问 Ollama 的本地 API 端点。
        """
        import urllib.request
        import urllib.error

        try:
            url = f"{OLLAMA_BASE_URL}/api/tags"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    @staticmethod
    def check_model_exists(model_name: str) -> bool:
        """
        检查指定的模型是否已经下载到本地。

        Ollama 的模型存储在本地，首次使用需要下载。
        """
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            # ollama list 输出格式：每行一个模型名
            return model_name in result.stdout
        except Exception:
            return False

    @staticmethod
    def pull_model(model_name: str) -> bool:
        """
        从 Ollama 仓库下载模型。

        模型大小参考：
          qwen2.5:0.5b → ~400MB
          qwen2.5:1.5b → ~1GB
          qwen2.5:7b   → ~4GB

        Returns:
            True if successful, False otherwise
        """
        print(f"[Ollama] 正在下载模型 {model_name}...")
        print(f"  （下载时间取决于模型大小和网络速度，请耐心等待）")

        try:
            process = subprocess.Popen(
                ["ollama", "pull", model_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            # 实时显示下载进度
            for line in process.stdout:
                line = line.strip()
                if line:
                    print(f"  {line}")

            process.wait()
            return process.returncode == 0
        except Exception as e:
            print(f"  [错误] 模型下载失败: {e}")
            return False

    @staticmethod
    def ensure_model_ready(model_name: str) -> bool:
        """
        确保模型已下载并可用。
        如果模型不存在，自动尝试下载。
        如果下载失败，给出手动安装的指引。
        """
        if OllamaManager.check_model_exists(model_name):
            print(f"[Ollama] 模型 {model_name} 已就绪")
            return True

        print(f"[Ollama] 模型 {model_name} 尚未下载")
        success = OllamaManager.pull_model(model_name)

        if not success:
            print(f"\n[手动安装] 请在终端中执行以下命令：")
            print(f"  ollama pull {model_name}")
            return False

        return True


class RAGChain:
    """
    RAG 检索增强生成链

    将"检索"和"生成"串联起来：
      用户问题 → 检索相关文档（vector_store.search）
               → 组装Prompt（文档内容 + 问题 + 指令）
               → LLM生成回答（Ollama）
               → 返回答案 + 引用来源

    Prompt 模板设计要点：
      1. 明确角色："你是一个基于文档的知识助手"
      2. 约束行为："严格根据资料回答"
      3. 处理例外："如果资料中没有，请回答'无法回答'"
      4. 防止幻觉："不要编造资料中没有的内容"
    """

    def __init__(self):
        """
        初始化 RAG 链。

        检查 Ollama 服务和模型是否就绪。
        """
        self._check_ollama()

    def _check_ollama(self):
        """检查 Ollama 环境"""
        if not OllamaManager.check_ollama_installed():
            print("=" * 50)
            print("[警告] 未检测到 Ollama")
            print("请先安装 Ollama: https://ollama.com")
            print("安装后，在终端运行: ollama pull qwen2.5:0.5b")
            print("=" * 50)

    def _build_prompt(self, question: str, context_docs: List[Tuple[Document, float]]) -> str:
        """
        构建发送给LLM的完整Prompt。

        组装逻辑：
          1. 提取每个文档块的文本内容
          2. 标注来源文件名和页码
          3. 拼接成【参考资料】部分
          4. 填入RAG_PROMPT_TEMPLATE模板

        参数:
            question: 用户问题
            context_docs: 检索结果列表 [(Document, score), ...]

        返回:
            完整的Prompt字符串
        """
        if not context_docs:
            # 没有检索到相关内容，构建一个特殊的上下文
            context = "（未找到与问题相关的资料）"
        else:
            # 拼接每个文档块，标注来源信息
            context_parts = []
            for i, (doc, score) in enumerate(context_docs, 1):
                source = doc.metadata.get("source", "未知文件")
                page = doc.metadata.get("page", None)

                # 构建来源标识
                if page is not None:
                    source_str = f"《{source}》第{page}页"
                else:
                    source_str = f"《{source}》"

                context_parts.append(
                    f"[片段{i} | 来源: {source_str} | 相关度: {score:.2f}]\n{doc.page_content}"
                )

            context = "\n\n---\n\n".join(context_parts)

        # 替换模板中的占位符
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

        return prompt

    def answer(self, question: str, retrieved_docs: List[Tuple[Document, float]]) -> Tuple[str, List[dict]]:
        """
        基于检索到的文档回答问题（RAG核心流程）。

        如果 Ollama 不可用，回退到模拟回答（仅用于演示系统流程）。

        参数:
            question: 用户问题
            retrieved_docs: vector_store.search() 的返回结果

        返回:
            answer: LLM生成的回答文本
            sources: 引用来源列表 [{"source": "文件名", "page": 页码, "content": "片段内容", "score": 相似度}, ...]
        """
        # 构建 Prompt
        prompt = self._build_prompt(question, retrieved_docs)

        # 整理引用来源（用于在界面上显示"参考了哪些文档"）
        sources = []
        for doc, score in retrieved_docs:
            sources.append({
                "source": doc.metadata.get("source", "未知"),
                "page": doc.metadata.get("page", None),
                "content": doc.page_content[:200],  # 截取前200字预览
                "score": round(score, 3),
            })

        # 尝试调用 Ollama
        try:
            answer = self._call_ollama(prompt)
        except Exception as e:
            # 如果 Ollama 不可用，使用回退回答
            answer = self._fallback_answer(question, retrieved_docs, str(e))

        return answer, sources

    def _call_ollama(self, prompt: str) -> str:
        """
        调用 Ollama API 生成回答。

        Ollama 提供与 OpenAI 兼容的 API，也可以用 langchain_community 的 ChatOllama。
        这里直接用 HTTP 请求，避免过多的langchain依赖。
        """
        import json
        import urllib.request
        import urllib.error

        url = f"{OLLAMA_BASE_URL}/api/generate"

        payload = json.dumps({
            "model": LLM_MODEL_NAME,
            "prompt": prompt,
            "stream": False,  # 非流式，等待完整结果
            "options": {
                "temperature": 0.3,    # 低温度=更确定性的回答
                "num_predict": 1024,   # 最大生成长度
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("response", "").strip()

    def _fallback_answer(self, question: str, retrieved_docs: List[Tuple[Document, float]], error_msg: str) -> str:
        """
        当 Ollama 不可用时的回退方案。

        直接拼接检索到的文档片段作为"答案"，至少用户能看到检索结果。
        这在没有GPU的环境下也能演示完整的 RAG 检索流程。
        """
        if not retrieved_docs:
            return f"（知识库为空，无法回答。请先上传文档并构建知识库。\n\n[系统提示] Ollama未连接: {error_msg}）"

        # 取最相关的1-2个片段拼接
        parts = [f"【注意：Ollama未连接，以下为原始检索结果，非LLM生成回答】\n"]
        parts.append(f"【系统提示】{error_msg}\n")
        parts.append(f"【基于检索结果的信息汇总】\n")

        for i, (doc, score) in enumerate(retrieved_docs[:2], 1):
            source = doc.metadata.get("source", "未知")
            parts.append(f"\n--- 来源{i}：《{source}》(相关度:{score:.3f}) ---")
            parts.append(doc.page_content[:500])

        return "\n".join(parts)


# ========== 自测代码 ==========
if __name__ == "__main__":
    print("=" * 50)
    print("RAG 检索增强生成链 — 自测")
    print("=" * 50)

    # 测试 Prompt 构建
    chain = RAGChain()

    # 模拟检索结果
    mock_doc = Document(
        page_content="RAG（检索增强生成）是一种结合信息检索和文本生成的技术。它从知识库中检索相关文档，然后让语言模型基于这些文档生成答案。",
        metadata={"source": "AI入门指南.pdf", "page": 15}
    )
    mock_results = [(mock_doc, 0.89)]

    prompt = chain._build_prompt("什么是RAG？", mock_results)
    print("\n生成的Prompt预览：")
    print("-" * 40)
    print(prompt[:500])
    print("..." if len(prompt) > 500 else "")
    print("-" * 40)
    print("\n[✓] RAG链模块测试通过")
    print("[提示] 要测试完整问答，请确保Ollama运行中且已下载 qwen2.5:0.5b")
