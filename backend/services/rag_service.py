"""
RAG 问答服务层
==============
封装完整的 RAG 问答流程。
"""

import json
from typing import Tuple, List, Optional
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.models import ChatRecordModel
from core.vector_store import VectorStoreManager
from core.llm_chain import RAGChain
from backend.schemas import SourceItem


class RAGService:
    """RAG 问答服务"""

    def __init__(self, db: Session, vs: VectorStoreManager, rag_chain: RAGChain):
        self.db = db
        self.vs = vs
        self.rag_chain = rag_chain

    def query(self, question: str) -> Tuple[str, List[dict], int, bool]:
        """
        执行一次完整的 RAG 问答。

        流程：
        1. 向量检索
        2. Prompt 组装 + LLM 生成
        3. 保存对话记录到数据库
        4. 返回答案、来源、耗时

        返回:
            answer, sources, response_time_ms, knowledge_base_empty
        """
        knowledge_base_empty = self.vs.get_document_count() == 0

        # 第一步：检索
        retrieved = []
        if not knowledge_base_empty:
            retrieved = self.vs.search(question)

        # 第二步：RAG 生成
        answer, sources, response_time_ms = self.rag_chain.answer(question, retrieved)

        # 第三步：保存对话记录
        record = ChatRecordModel(
            question=question,
            answer=answer,
            sources_json=json.dumps(sources, ensure_ascii=False) if sources else None,
            response_time_ms=response_time_ms,
        )
        self.db.add(record)
        self.db.commit()

        return answer, sources, response_time_ms, knowledge_base_empty

    def get_history(self, limit: int = 50, offset: int = 0) -> Tuple[List[ChatRecordModel], int]:
        """
        获取对话历史（分页）。

        返回:
            (records, total_count)
        """
        total = self.db.query(ChatRecordModel).count()
        records = (
            self.db.query(ChatRecordModel)
            .order_by(ChatRecordModel.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return records, total

    def get_all_history(self) -> List[ChatRecordModel]:
        """获取全部对话历史（用于导出）"""
        return (
            self.db.query(ChatRecordModel)
            .order_by(ChatRecordModel.created_at.asc())
            .all()
        )

    def clear_history(self) -> int:
        """清空对话历史，返回删除的记录数"""
        count = self.db.query(ChatRecordModel).count()
        self.db.query(ChatRecordModel).delete()
        self.db.commit()
        return count

    def export_history(self) -> dict:
        """
        导出全部对话历史为结构化数据。

        格式用于下载 JSON 文件，包含：
          - 导出时间
          - 知识库统计
          - 完整对话列表
        """
        records = self.get_all_history()

        export_data = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "system": "企业级RAG知识库问答系统",
            "total_conversations": len(records),
            "conversations": [
                {
                    "id": r.id,
                    "question": r.question,
                    "answer": r.answer,
                    "sources": json.loads(r.sources_json) if r.sources_json else [],
                    "response_time_ms": r.response_time_ms,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in records
            ],
        }

        return export_data

    def get_response_stats(self) -> dict:
        """
        获取量化统计指标（用于评测面板展示）。

        返回：
          - 总对话数
          - 平均响应时间
          - 最快/最慢响应时间
          - 平均引用来源数
          - 近24小时对话数
        """
        records = self.get_all_history()
        total = len(records)

        if total == 0:
            return {
                "total_conversations": 0,
                "avg_response_time_ms": None,
                "min_response_time_ms": None,
                "max_response_time_ms": None,
                "avg_sources_count": None,
                "last_24h_count": 0,
            }

        # 响应时间统计
        times = [r.response_time_ms for r in records if r.response_time_ms is not None]
        avg_time = round(sum(times) / len(times)) if times else None
        min_time = min(times) if times else None
        max_time = max(times) if times else None

        # 引用来源数统计
        source_counts = []
        for r in records:
            if r.sources_json:
                try:
                    sources = json.loads(r.sources_json)
                    source_counts.append(len(sources))
                except json.JSONDecodeError:
                    pass
        avg_sources = round(sum(source_counts) / len(source_counts), 1) if source_counts else None

        # 近24小时对话数
        now = datetime.now(timezone.utc)
        last_24h = 0
        for r in records:
            if r.created_at:
                delta = now - r.created_at.replace(tzinfo=timezone.utc)
                if delta.total_seconds() < 86400:
                    last_24h += 1

        return {
            "total_conversations": total,
            "avg_response_time_ms": avg_time,
            "min_response_time_ms": min_time,
            "max_response_time_ms": max_time,
            "avg_sources_count": avg_sources,
            "last_24h_count": last_24h,
        }
