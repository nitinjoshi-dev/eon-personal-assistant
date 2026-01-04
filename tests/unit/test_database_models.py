"""
Unit Tests for Database Models

Tests SQLAlchemy models and relationships using async sessions.
"""

import pytest
import uuid as uuid_lib
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import ChatHistory, Document, DocumentVersion, UserSetting


@pytest.mark.asyncio
async def test_chat_history_creation(db_session: AsyncSession):
    """Test creating a chat history entry"""
    chat = ChatHistory(
        trace_id="test-trace-123",
        role="user",
        content="Hello, how are you?"
    )
    db_session.add(chat)
    await db_session.commit()
    await db_session.refresh(chat)
    
    assert chat.id is not None
    assert isinstance(chat.id, uuid_lib.UUID)
    assert chat.trace_id == "test-trace-123"
    assert chat.role == "user"
    assert chat.content == "Hello, how are you?"
    assert chat.created_at is not None
    assert chat.updated_at is not None


@pytest.mark.asyncio
async def test_chat_history_with_model(db_session: AsyncSession):
    """Test chat history with model information"""
    chat = ChatHistory(
        trace_id="test-trace-456",
        role="assistant",
        content="I'm doing great, thanks!",
        model="gpt-4",
        meta={"tokens": 100, "latency_ms": 250}
    )
    db_session.add(chat)
    await db_session.commit()
    await db_session.refresh(chat)
    
    assert chat.model == "gpt-4"
    assert chat.meta["tokens"] == 100
    assert chat.meta["latency_ms"] == 250


@pytest.mark.asyncio
async def test_document_creation(db_session: AsyncSession):
    """Test creating a document"""
    doc = Document(
        filename="test_document.md",
        file_type="markdown",
        file_size=1024,
        content_hash="abc123def456"
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)
    
    assert doc.id is not None
    assert doc.filename == "test_document.md"
    assert doc.file_type == "markdown"
    assert doc.file_size == 1024
    assert doc.current_version == 1


@pytest.mark.asyncio
async def test_document_with_version(db_session: AsyncSession):
    """Test document with version relationship"""
    doc = Document(
        filename="versioned_doc.md",
        file_type="markdown",
        file_size=2048,
        content_hash="xyz789"
    )
    
    version = DocumentVersion(
        document=doc,
        version_number=1,
        content_hash="xyz789",
        file_size=2048,
        chunk_count=5,
        qdrant_collection="documents",
        created_by="test_user"
    )
    
    db_session.add(doc)
    db_session.add(version)
    await db_session.commit()
    await db_session.refresh(doc)
    
    assert doc.id is not None
    assert doc.current_version == 1
    
    # Query the version separately (async doesn't auto-load relationships)
    result = await db_session.execute(
        select(DocumentVersion).where(DocumentVersion.document_id == doc.id)
    )
    versions = result.scalars().all()
    
    assert len(versions) == 1
    assert versions[0].version_number == 1
    assert versions[0].chunk_count == 5
    assert versions[0].created_by == "test_user"


@pytest.mark.asyncio
async def test_document_version_cascade_delete(db_session: AsyncSession):
    """Test that deleting a document cascades to versions"""
    doc = Document(
        filename="cascade_test.md",
        file_type="markdown",
        file_size=512,
        content_hash="cascade123"
    )
    
    version = DocumentVersion(
        document=doc,
        version_number=1,
        content_hash="cascade123",
        file_size=512
    )
    
    db_session.add(doc)
    db_session.add(version)
    await db_session.commit()
    
    doc_id = doc.id
    
    # Delete the document
    await db_session.delete(doc)
    await db_session.commit()
    
    # Verify version was also deleted
    result = await db_session.execute(
        select(DocumentVersion).where(DocumentVersion.document_id == doc_id)
    )
    versions = result.scalars().all()
    
    assert len(versions) == 0


@pytest.mark.asyncio
async def test_user_setting_creation(db_session: AsyncSession):
    """Test creating a user setting"""
    setting = UserSetting(
        setting_key="theme",
        setting_value={"mode": "dark", "accent": "blue"}
    )
    db_session.add(setting)
    await db_session.commit()
    await db_session.refresh(setting)
    
    assert setting.id is not None
    assert setting.setting_key == "theme"
    assert setting.setting_value["mode"] == "dark"
    assert setting.setting_value["accent"] == "blue"


@pytest.mark.asyncio
async def test_user_setting_unique_key(db_session: AsyncSession):
    """Test that setting keys must be unique"""
    setting1 = UserSetting(
        setting_key="language",
        setting_value={"code": "en"}
    )
    db_session.add(setting1)
    await db_session.commit()
    
    # Try to add another with same key
    setting2 = UserSetting(
        setting_key="language",
        setting_value={"code": "es"}
    )
    db_session.add(setting2)
    
    with pytest.raises(Exception):  # Will raise IntegrityError
        await db_session.commit()


@pytest.mark.asyncio
async def test_chat_history_role_constraint(db_session: AsyncSession):
    """Test that chat history role must be valid"""
    chat = ChatHistory(
        trace_id="test-invalid-role",
        role="invalid_role",  # Not in ['user', 'assistant', 'system']
        content="Test"
    )
    db_session.add(chat)
    
    with pytest.raises(Exception):  # Will raise IntegrityError
        await db_session.commit()

