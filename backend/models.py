"""
ORM 数据模型
============
使用 SQLAlchemy 2.0 mapped_column 风格定义数据库表。
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Integer, String, Text, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


class DocumentModel(Base):
    """
    文档表：记录每个上传文档的元信息。

    为什么存元信息而不是存原文？
      - 原文由 FAISS 向量库管理（切分后的文本块 + 向量）
      - 数据库只记录"有哪些文档"，方便管理界面展示
      - 删除文档时可以联动清理向量索引
    """
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False, comment="原始文件名")
    file_path: Mapped[str] = mapped_column(String(500), nullable=False, comment="本地存储路径")
    file_size: Mapped[int] = mapped_column(Integer, default=0, comment="文件大小(字节)")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, comment="切分后的文档块数")
    status: Mapped[str] = mapped_column(
        String(20), default="pending",
        comment="状态: pending/processing/ready/error"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc),
        comment="上传时间"
    )

    def to_dict(self):
        return {
            "id": self.id,
            "filename": self.filename,
            "file_size": self.file_size,
            "chunk_count": self.chunk_count,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ChatRecordModel(Base):
    """
    对话记录表：持久化所有用户问答。

    每条记录包含：
      - 用户问题
      - 系统回答
      - 引用来源（JSON 字符串存储，方便还原）
      - 时间戳
    """
    __tablename__ = "chat_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(Text, nullable=False, comment="用户问题")
    answer: Mapped[str] = mapped_column(Text, nullable=False, comment="系统回答")
    sources_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="引用来源JSON: [{source, page, content, score}, ...]"
    )
    response_time_ms: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True,
        comment="回答耗时(毫秒)"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc),
        comment="对话时间"
    )

    def to_dict(self, include_sources: bool = True):
        import json
        result = {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "response_time_ms": self.response_time_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if include_sources and self.sources_json:
            try:
                result["sources"] = json.loads(self.sources_json)
            except json.JSONDecodeError:
                result["sources"] = []
        return result
