"""
Unit tests for document processor
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock langchain before importing
sys.modules['langchain'] = Mock()
sys.modules['langchain.text_splitter'] = Mock()

from rag.document_processor import DocumentProcessor


@pytest.fixture
def mock_text_splitter():
    """Mock RecursiveCharacterTextSplitter"""
    with patch('rag.document_processor.RecursiveCharacterTextSplitter') as mock:
        splitter_instance = MagicMock()
        splitter_instance.split_text.return_value = [
            "Chunk 1 content",
            "Chunk 2 content",
            "Chunk 3 content"
        ]
        mock.return_value = splitter_instance
        yield splitter_instance


def test_document_processor_init(mock_text_splitter):
    """Test document processor initialization"""
    processor = DocumentProcessor()
    assert processor.splitter is not None


def test_process_markdown(mock_text_splitter):
    """Test markdown document processing"""
    processor = DocumentProcessor()
    
    content = """# Title
    
This is paragraph 1.

This is paragraph 2."""
    
    chunks = processor.process_markdown(content, "test.md")
    
    assert isinstance(chunks, list)
    assert len(chunks) == 3  # Based on mock return
    
    # Check chunk structure
    for idx, chunk in enumerate(chunks):
        assert "content" in chunk
        assert "chunk_index" in chunk
        assert chunk["chunk_index"] == idx
        assert "filename" in chunk
        assert chunk["filename"] == "test.md"
        assert "chunk_hash" in chunk
        assert "chunk_length" in chunk


def test_process_text(mock_text_splitter):
    """Test plain text document processing"""
    processor = DocumentProcessor()
    
    content = "Some text content here"
    chunks = processor.process_text(content, "test.txt")
    
    assert isinstance(chunks, list)
    assert len(chunks) > 0


def test_chunk_metadata(mock_text_splitter):
    """Test that chunks have proper metadata"""
    processor = DocumentProcessor()
    
    chunks = processor.process_markdown("Test content", "test.md")
    
    for chunk in chunks:
        assert "content" in chunk
        assert "chunk_index" in chunk
        assert "filename" in chunk
        assert "chunk_hash" in chunk
        assert isinstance(chunk["chunk_hash"], str)
        assert len(chunk["chunk_hash"]) == 64  # SHA256 hex length

