"""
Knowledge Routes

API endpoints for knowledge base management.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, status, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List
import structlog
from services.knowledge_service import KnowledgeService
from database.connection import get_db_session
from api.models.responses import BaseResponse

router = APIRouter()
logger = structlog.get_logger(__name__)
knowledge_service = KnowledgeService()


@router.post("/knowledge/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db_session)
):
    """
    Upload a document to the knowledge base
    
    Currently supports Markdown files only.
    """
    # Validate file type
    if not file.filename.endswith('.md'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only Markdown (.md) files are supported"
        )
    
    try:
        # Read file content
        content = await file.read()
        content_str = content.decode('utf-8')
        
        # Ingest document
        result = await knowledge_service.ingest_document(
            db=db,
            filename=file.filename,
            content=content_str,
            file_type="markdown"
        )
        
        # Commit transaction
        await db.commit()
        
        logger.info("Document uploaded successfully", document_id=result["document_id"])
        
        return {
            "success": True,
            "document_id": result["document_id"],
            "filename": result["filename"],
            "chunks": result["chunks"],
            "version": result["version"]
        }
    
    except Exception as e:
        await db.rollback()
        logger.error("Failed to upload document", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload document: {str(e)}"
        )


@router.get("/knowledge/documents")
async def list_documents(
    limit: int = 100,
    db: AsyncSession = Depends(get_db_session)
):
    """List all documents in the knowledge base"""
    try:
        documents = await knowledge_service.list_documents(db, limit=limit)
        return {
            "success": True,
            "documents": documents,
            "count": len(documents)
        }
    except Exception as e:
        logger.error("Failed to list documents", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list documents: {str(e)}"
        )


@router.get("/knowledge/documents/{document_id}")
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db_session)
):
    """Get document details"""
    try:
        document = await knowledge_service.get_document(db, document_id)
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
        return {
            "success": True,
            "document": document
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get document", document_id=document_id, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get document: {str(e)}"
        )


@router.delete("/knowledge/documents/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db_session)
):
    """Delete a document from the knowledge base"""
    try:
        success = await knowledge_service.delete_document(db, document_id)
        
        if success:
            await db.commit()
            return {
                "success": True,
                "message": "Document deleted successfully",
                "document_id": document_id
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
    
    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        logger.error("Failed to delete document", document_id=document_id, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete document: {str(e)}"
        )

