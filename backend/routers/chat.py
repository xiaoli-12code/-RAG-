"""
对话与问答 API 路由
===================
POST   /api/v1/chat/query           — RAG 问答
GET    /api/v1/chat/history         — 对话历史
DELETE /api/v1/chat/history         — 清空历史
GET    /api/v1/chat/history/export  — 导出对话
GET    /api/v1/chat/stats           — 量化统计
"""

import json
from fastapi import APIRouter, Depends, Query, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from io import BytesIO

from backend.database import get_db
from backend.schemas import (
    ChatQuery, ChatResponse, ChatRecordOut, ChatHistoryOut,
    MessageResponse, SourceItem,
)
from backend.services.rag_service import RAGService
from backend.dependencies import get_vector_store, get_rag_chain

router = APIRouter(prefix="/chat", tags=["对话问答"])


@router.post("/query", response_model=ChatResponse, summary="RAG 问答")
def chat_query(
    query: ChatQuery,
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
    rag_chain=Depends(get_rag_chain),
):
    """
    基于知识库的 RAG 智能问答。

    **工作流程**：
    1. 在向量库中检索与问题最相关的文档块
    2. 将检索结果组装成 Prompt
    3. 调用 Ollama 本地大模型生成回答
    4. 回答包含引用来源（可追溯到具体文件和页码）
    5. 对话自动保存到数据库

    **无文档时**：返回空回答并提示先上传文档。
    **Ollama 不可用时**：回退到展示原始检索片段。
    """
    service = RAGService(db, vs, rag_chain)
    answer, sources, response_time_ms, kb_empty = service.query(query.question)

    return ChatResponse(
        answer=answer,
        sources=[SourceItem(**s) for s in sources],
        response_time_ms=response_time_ms,
        knowledge_base_empty=kb_empty,
    )


@router.get("/history", response_model=ChatHistoryOut, summary="获取对话历史")
def get_chat_history(
    limit: int = Query(50, ge=1, le=200, description="每页记录数"),
    offset: int = Query(0, ge=0, description="偏移量"),
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
    rag_chain=Depends(get_rag_chain),
):
    """获取对话历史记录（分页），按时间倒序"""
    service = RAGService(db, vs, rag_chain)
    records, total = service.get_history(limit=limit, offset=offset)

    return ChatHistoryOut(
        total=total,
        limit=limit,
        offset=offset,
        records=[ChatRecordOut(**r.to_dict()) for r in records],
    )


@router.delete("/history", response_model=MessageResponse, summary="清空对话历史")
def clear_chat_history(
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
    rag_chain=Depends(get_rag_chain),
):
    """清空所有对话历史记录"""
    service = RAGService(db, vs, rag_chain)
    count = service.clear_history()
    return MessageResponse(message=f"已清空 {count} 条对话记录")


@router.get("/history/export", summary="导出对话历史为 JSON 文件")
def export_chat_history(
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
    rag_chain=Depends(get_rag_chain),
):
    """
    导出全部对话历史为 JSON 文件下载。

    文件内容包含：
    - 导出时间戳
    - 知识库统计信息
    - 完整对话列表（含问题、回答、引用来源、耗时）

    适合用于：
    - 存档备份
    - 生成测试报告
    - 团队知识沉淀
    """
    service = RAGService(db, vs, rag_chain)
    export_data = service.export_history()

    # 生成格式化的 JSON
    json_str = json.dumps(export_data, ensure_ascii=False, indent=2)

    # 流式返回文件下载
    return StreamingResponse(
        BytesIO(json_str.encode("utf-8")),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=rag_chat_history_{export_data['exported_at'][:19].replace(':', '-')}.json"
        },
    )


@router.get("/stats", summary="获取量化统计指标")
def get_chat_stats(
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
    rag_chain=Depends(get_rag_chain),
):
    """
    获取对话系统的量化统计指标。

    包含：
    - 总对话次数
    - 平均/最快/最慢响应时间（ms）
    - 平均每次引用来源数
    - 近 24 小时对话活跃度
    - 知识库文档数和块数
    """
    from backend.services.document_service import DocumentService

    rag_svc = RAGService(db, vs, rag_chain)
    doc_svc = DocumentService(db, vs)

    chat_stats = rag_svc.get_response_stats()
    kb_stats = doc_svc.get_stats()

    return {
        **chat_stats,
        "total_documents": kb_stats["total_documents"],
        "total_chunks": kb_stats["total_chunks"],
        "ollama_available": kb_stats["ollama_available"],
        "ollama_running": kb_stats["ollama_running"],
        "model_ready": kb_stats["model_ready"],
    }
