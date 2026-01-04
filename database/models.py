"""
SQLAlchemy Database Models

Defines all database tables for the EON AI Agent:
- ChatHistory: Conversation messages with trace IDs
- Document: Document metadata
- DocumentVersion: Version history for documents (manual versioning)
- UserSetting: User preferences and settings
"""

from sqlalchemy import Column, String, Integer, Text, ForeignKey, CheckConstraint, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID, JSONB, TIMESTAMP
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.sql import func
import uuid

# Base class for all models
Base = declarative_base()


class ChatHistory(Base):
    """
    Stores all chat messages with full conversation context
    
    Supports trace ID for request tracking across the system.
    Retains all messages unless manually deleted.
    """
    __tablename__ = 'chat_history'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    trace_id = Column(String(255), nullable=False, index=True, comment="Request trace ID for debugging")
    role = Column(String(50), nullable=False, index=True, comment="Message role: user, assistant, or system")
    content = Column(Text, nullable=False, comment="Message content")
    model = Column(String(100), comment="Model used for assistant responses")
    meta = Column(JSONB, comment="Additional metadata (e.g., token count, latency)")
    created_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        nullable=False,
        index=True,
        comment="Message timestamp"
    )
    updated_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        onupdate=func.now(),
        nullable=False,
        comment="Last updated timestamp"
    )
    
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name='check_role'),
    )
    
    def __repr__(self):
        return f"<ChatHistory(id={self.id}, role={self.role}, trace_id={self.trace_id})>"


class Document(Base):
    """
    Stores document metadata and tracks current version
    
    Supports manual versioning - user explicitly creates new versions.
    """
    __tablename__ = 'documents'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(500), nullable=False, index=True, comment="Original filename")
    file_type = Column(String(50), nullable=False, comment="File type (e.g., markdown, pdf)")
    file_size = Column(Integer, nullable=False, comment="File size in bytes")
    content_hash = Column(String(64), nullable=False, index=True, comment="SHA-256 hash of content")
    current_version = Column(Integer, default=1, nullable=False, comment="Current version number")
    meta = Column(JSONB, comment="Additional metadata")
    created_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        nullable=False,
        index=True,
        comment="Creation timestamp"
    )
    updated_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        onupdate=func.now(),
        nullable=False,
        comment="Last updated timestamp"
    )
    
    # Relationship to versions
    versions = relationship(
        "DocumentVersion", 
        back_populates="document", 
        cascade="all, delete-orphan",
        lazy="selectin"  # Eager load for async
    )
    
    def __repr__(self):
        return f"<Document(id={self.id}, filename={self.filename}, version={self.current_version})>"


class DocumentVersion(Base):
    """
    Stores version history for documents
    
    Each version tracks:
    - Content hash for deduplication
    - Chunk count for RAG
    - Qdrant collection name
    - Creation metadata
    """
    __tablename__ = 'document_versions'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(
        UUID(as_uuid=True), 
        ForeignKey('documents.id', ondelete='CASCADE'), 
        nullable=False, 
        index=True,
        comment="Parent document ID"
    )
    version_number = Column(Integer, nullable=False, index=True, comment="Version number")
    content_hash = Column(String(64), nullable=False, comment="SHA-256 hash of content")
    file_size = Column(Integer, nullable=False, comment="File size in bytes")
    chunk_count = Column(Integer, default=0, comment="Number of chunks in Qdrant")
    qdrant_collection = Column(String(255), comment="Qdrant collection name")
    meta = Column(JSONB, comment="Additional metadata")
    created_by = Column(String(255), comment="User who created this version")
    created_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        nullable=False,
        index=True,
        comment="Version creation timestamp"
    )
    
    # Relationship to document
    document = relationship("Document", back_populates="versions")
    
    __table_args__ = (
        UniqueConstraint('document_id', 'version_number', name='uq_document_version'),
    )
    
    def __repr__(self):
        return f"<DocumentVersion(id={self.id}, document_id={self.document_id}, version={self.version_number})>"


class UserSetting(Base):
    """
    Stores user preferences and settings as key-value pairs
    
    Uses JSONB for flexible value storage.
    """
    __tablename__ = 'user_settings'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    setting_key = Column(
        String(255), 
        nullable=False, 
        unique=True, 
        index=True,
        comment="Setting key (unique)"
    )
    setting_value = Column(JSONB, nullable=False, comment="Setting value (any JSON type)")
    created_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        nullable=False,
        comment="Creation timestamp"
    )
    updated_at = Column(
        TIMESTAMP(timezone=True), 
        server_default=func.now(), 
        onupdate=func.now(),
        nullable=False,
        comment="Last updated timestamp"
    )
    
    def __repr__(self):
        return f"<UserSetting(key={self.setting_key})>"

