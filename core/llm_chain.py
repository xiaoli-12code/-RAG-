"""
RAG 检索增强生成链
==================
功能：
  1. 将用户问题 + 检索到的上下文 + Prompt模板组装成完整提示词
  2. 调用 Ollama 本地大模型生成回答
  3. 返回回答内容和引用来源

核心概念：
  RAG = Retrieval（检索）+ Augmented（增强）+ Generation（生成）
"""

import subprocess
import time
from typing import List, Tuple, Optional

from langchain.schema import Document

from backend.config import (
    LLM_MODEL_NAME,
    OLLAMA_BASE_URL,
    RAG_PROMPT_TEMPLATE,
)


class OllamaManager:
    """Ollama 服务管理器"""

    @staticmethod
    def check_ollama_installed() -> bool:
        """检查系统是否安装了 Ollama"""
        try:
            result = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.returncode == 0
        except (FileNotFoundError, Exception):
            return False

    @staticmethod
    def check_ollama_running() -> bool:
        """检查 Ollama 服务是否在运行"""
        import urllib.request

        try:
            url = f"{OLLAMA_BASE_URL}/api/tags"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    @staticmethod
    def check_model_exists(model_name: str) -> bool:
        """检查指定的模型是否已经下载到本地"""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return model_name in result.stdout
        except Exception:
            return False

    @staticmethod
    def pull_model(model_name: str) -> bool:
        """从 Ollama 仓库下载模型"""
        print(f"[Ollama] 正在下载模型 {model_name}...")
        try:
            process = subprocess.Popen(
                ["ollama", "pull", model_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in process.stdout:
                line = line.strip()
                if line:
                    print(f"  {line}")
            process.wait()
            return process.returncode == 0
        except Exception as e:
            print(f"  [错误] 模型下载失败: {e}")
            return False


class RAGChain:
    """RAG 检索增强生成链"""

    def __init__(self):
        self._check_ollama()

    def _check_ollama(self):
        """检查 Ollama 环境"""
        if not OllamaManager.check_ollama_installed():
            print("=" * 50)
            print("[警告] 未检测到 Ollama")
            print("请先安装 Ollama: https://ollama.com")
            print("=" * 50)

    def _build_prompt(self, question: str, context_docs: List[Tuple[Document, float]]) -> str:
        """构建发送给 LLM 的完整 Prompt"""
        if not context_docs:
            context = "（未找到与问题相关的资料）"
        else:
            context_parts = []
            for i, (doc, score) in enumerate(context_docs, 1):
                source = doc.metadata.get("source", "未知文件")
                page = doc.metadata.get("page", None)

                if page is not None:
                    source_str = f"《{source}》第{page}页"
                else:
                    source_str = f"《{source}》"

                context_parts.append(
                    f"[片段{i} | 来源: {source_str} | 相关度: {score:.2f}]\n{doc.page_content}"
                )

            context = "\n\n---\n\n".join(context_parts)

        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
        return prompt

    def answer(
        self, question: str, retrieved_docs: List[Tuple[Document, float]]
    ) -> Tuple[str, List[dict], Optional[int]]:
        """
        基于检索到的文档回答问题（RAG 核心流程）。

        返回:
            answer: 回答文本
            sources: 引用来源列表
            response_time_ms: 生成耗时（毫秒）
        """
        prompt = self._build_prompt(question, retrieved_docs)

        # 整理引用来源
        sources = []
        for doc, score in retrieved_docs:
            sources.append({
                "source": doc.metadata.get("source", "未知"),
                "page": doc.metadata.get("page", None),
                "content": doc.page_content[:200],
                "score": round(score, 3),
            })

        start_time = time.time()
        try:
            answer = self._call_ollama(prompt)
        except Exception as e:
            answer = self._fallback_answer(question, retrieved_docs, str(e))

        elapsed_ms = int((time.time() - start_time) * 1000)
        return answer, sources, elapsed_ms

    def _call_ollama(self, prompt: str) -> str:
        """调用 Ollama API 生成回答"""
        import json
        import urllib.request

        url = f"{OLLAMA_BASE_URL}/api/generate"

        payload = json.dumps({
            "model": LLM_MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 1024,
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

    def _fallback_answer(
        self, question: str, retrieved_docs: List[Tuple[Document, float]], error_msg: str
    ) -> str:
        """Ollama 不可用时的回退方案"""
        if not retrieved_docs:
            return f"（知识库为空，无法回答。\n\n[系统提示] Ollama未连接: {error_msg}）"

        parts = [f"【注意：Ollama未连接，以下为原始检索结果，非LLM生成回答】\n"]
        parts.append(f"【系统提示】{error_msg}\n")
        parts.append(f"【基于检索结果的信息汇总】\n")

        for i, (doc, score) in enumerate(retrieved_docs[:2], 1):
            source = doc.metadata.get("source", "未知")
            parts.append(f"\n--- 来源{i}：《{source}》(相关度:{score:.3f}) ---")
            parts.append(doc.page_content[:500])

        return "\n".join(parts)
