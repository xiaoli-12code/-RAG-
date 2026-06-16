"""
文档管理 API 路由
=================
POST   /api/v1/documents/upload  — 上传文档
GET    /api/v1/documents          — 文档列表
GET    /api/v1/documents/{id}     — 文档详情
DELETE /api/v1/documents/{id}     — 删除文档
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import DocumentOut, DocumentListOut, DocumentUploadOut, MessageResponse
from backend.services.document_service import DocumentService
from backend.dependencies import get_vector_store

router = APIRouter(prefix="/documents", tags=["文档管理"])


@router.post("/upload", response_model=DocumentUploadOut, summary="上传文档")
async def upload_document(
    file: UploadFile = File(..., description="PDF或TXT文件"),
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
):
    """
    上传一个 PDF 或 TXT 文档。

    **处理流程**：
    1. 保存文件到本地
    2. 加载文档、智能切分
    3. 向量化并存入 FAISS 知识库
    4. 记录到数据库

    **支持格式**：.pdf, .txt
    """
    # 校验文件格式
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ["pdf", "txt"]:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: .{ext}，仅支持 PDF 和 TXT 文件",
        )

    # 校验文件大小（限制 50MB）
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件大小不能超过 50MB")

    service = DocumentService(db, vs)
    doc = service.upload_file(file.filename, content)

    return DocumentUploadOut(
        id=doc.id,
        filename=doc.filename,
        chunk_count=doc.chunk_count,
        message=f"文档 '{doc.filename}' 上传成功，切分为 {doc.chunk_count} 个文档块",
    )


@router.get("", response_model=DocumentListOut, summary="获取文档列表")
def list_documents(
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
):
    """获取所有已上传的文档列表，按上传时间倒序排列"""
    service = DocumentService(db, vs)
    documents = service.list_documents()
    return DocumentListOut(
        total=len(documents),
        documents=[DocumentOut(**doc.to_dict()) for doc in documents],
    )


@router.get("/{doc_id}", response_model=DocumentOut, summary="获取文档详情")
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
):
    """获取单个文档的详细信息"""
    service = DocumentService(db, vs)
    doc = service.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"文档 #{doc_id} 不存在")
    return DocumentOut(**doc.to_dict())


@router.delete("/{doc_id}", response_model=MessageResponse, summary="删除文档")
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    vs=Depends(get_vector_store),
):
    """
    删除文档。

    该操作会：
    1. 从向量库中移除该文档的所有向量块
    2. 删除本地文件
    3. 删除数据库记录
    """
    service = DocumentService(db, vs)
    success = service.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"文档 #{doc_id} 不存在")
    return MessageResponse(message=f"文档 #{doc_id} 已删除，向量索引已更新")
