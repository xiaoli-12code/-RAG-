"""
Pydantic Schema 定义
====================
定义 API 的请求体和响应体结构，FastAPI 自动校验和生成文档。
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


# ========== 文档相关 ==========

class DocumentOut(BaseModel):
    """文档信息响应"""
    id: int
    filename: str
    file_size: int
    chunk_count: int
    status: str
    created_at: Optional[str] = None

    class Config:
        from_attributes = True


class DocumentListOut(BaseModel):
    """文档列表响应"""
    total: int
    documents: List[DocumentOut]


class DocumentUploadOut(BaseModel):
    """文档上传成功响应"""
    id: int
    filename: str
    chunk_count: int
    message: str


# ========== 对话相关 ==========

class SourceItem(BaseModel):
    """单条引用来源"""
    source: str = ""          # 来源文件名
    page: Optional[int] = None  # 页码
    content: str = ""          # 片段内容预览
    score: float = 0.0         # 相似度分数


class ChatQuery(BaseModel):
    """问答请求"""
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")


class ChatResponse(BaseModel):
    """问答响应"""
    answer: str
    sources: List[SourceItem] = []
    response_time_ms: Optional[int] = None
    knowledge_base_empty: bool = False


class ChatRecordOut(BaseModel):
    """对话记录响应"""
    id: int
    question: str
    answer: str
    sources: List[SourceItem] = []
    response_time_ms: Optional[int] = None
    created_at: Optional[str] = None

    class Config:
        from_attributes = True


class ChatHistoryOut(BaseModel):
    """对话历史列表响应"""
    total: int
    limit: int
    offset: int
    records: List[ChatRecordOut]


# ========== 知识库统计 ==========

class KnowledgeStatsOut(BaseModel):
    """知识库统计信息"""
    total_documents: int
    total_chunks: int
    embedding_model: str
    llm_model: str
    ollama_available: bool
    ollama_running: bool
    model_ready: bool


# ========== 通用响应 ==========

class MessageResponse(BaseModel):
    """通用消息响应"""
    success: bool = True
    message: str


class ErrorResponse(BaseModel):
    """错误响应"""
    success: bool = False
    error: str
    detail: Optional[str] = None
