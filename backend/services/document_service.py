"""
文档管理服务层
==============
负责文档的上传、存储、列表查询、删除。
协调数据库操作和向量索引操作。
"""

import os
import shutil
from typing import List, Optional
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.models import DocumentModel
from core.document_loader import load_and_split
from core.vector_store import VectorStoreManager
from backend.config import UPLOAD_DIR


class DocumentService:
    """文档管理服务"""

    def __init__(self, db: Session, vs: VectorStoreManager):
        self.db = db
        self.vs = vs

    def upload_file(self, filename: str, file_content: bytes) -> DocumentModel:
        """
        处理上传文件：
        1. 保存到本地
        2. 写入数据库记录（状态: processing）
        3. 加载并切分
        4. 向量化并存入向量库
        5. 更新数据库（状态: ready）
        """
        # 保存文件
        save_path = os.path.join(UPLOAD_DIR, filename)
        with open(save_path, "wb") as f:
            f.write(file_content)

        file_size = os.path.getsize(save_path)

        # 创建数据库记录
        doc_record = DocumentModel(
            filename=filename,
            file_path=save_path,
            file_size=file_size,
            status="processing",
        )
        self.db.add(doc_record)
        self.db.commit()
        self.db.refresh(doc_record)

        try:
            # 加载并切分文档
            chunks = load_and_split(save_path)

            # 向量化并存入向量库
            self.vs.add_documents(chunks)
            self.vs.save_index()

            # 更新状态
            doc_record.chunk_count = len(chunks)
            doc_record.status = "ready"
            self.db.commit()
            self.db.refresh(doc_record)

        except Exception as e:
            doc_record.status = "error"
            self.db.commit()
            raise e

        return doc_record

    def list_documents(self) -> List[DocumentModel]:
        """获取所有文档列表，按上传时间倒序"""
        return (
            self.db.query(DocumentModel)
            .order_by(DocumentModel.created_at.desc())
            .all()
        )

    def get_document(self, doc_id: int) -> Optional[DocumentModel]:
        """获取单个文档详情"""
        return self.db.query(DocumentModel).filter(DocumentModel.id == doc_id).first()

    def delete_document(self, doc_id: int) -> bool:
        """
        删除文档：
        1. 从向量库中移除该文档的向量块
        2. 删除本地文件
        3. 删除数据库记录
        """
        doc = self.db.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
        if not doc:
            return False

        # 删除向量库中的相关块
        self.vs.delete_document_chunks(doc.filename)

        # 删除本地文件
        if os.path.exists(doc.file_path):
            os.remove(doc.file_path)

        # 删除数据库记录
        self.db.delete(doc)
        self.db.commit()
        return True

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        from core.llm_chain import OllamaManager

        doc_count = self.db.query(DocumentModel).filter(
            DocumentModel.status == "ready"
        ).count()
        total_chunks = self.vs.get_document_count()

        ollama_installed = OllamaManager.check_ollama_installed()
        ollama_running = OllamaManager.check_ollama_running() if ollama_installed else False
        model_ready = OllamaManager.check_model_exists("qwen2.5:0.5b") if ollama_running else False

        return {
            "total_documents": doc_count,
            "total_chunks": total_chunks,
            "ollama_available": ollama_installed,
            "ollama_running": ollama_running,
            "model_ready": model_ready,
        }
