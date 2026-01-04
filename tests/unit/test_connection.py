"""
Unit tests for database connection
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from database.connection import check_db_connection, close_db, init_db


@pytest.mark.asyncio
async def test_check_db_connection_success():
    """Test successful database connection check"""
    with patch('database.connection.engine') as mock_engine:
        mock_conn = MagicMock()
        mock_conn.execute = AsyncMock()
        mock_engine.connect.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_engine.connect.return_value.__aexit__ = AsyncMock(return_value=None)
        
        result = await check_db_connection()
        
        assert result is True


@pytest.mark.asyncio
async def test_check_db_connection_failure():
    """Test database connection check failure"""
    with patch('database.connection.engine') as mock_engine:
        mock_engine.connect.side_effect = Exception("Connection failed")
        
        result = await check_db_connection()
        
        assert result is False


@pytest.mark.asyncio
async def test_close_db():
    """Test closing database connections"""
    with patch('database.connection.engine') as mock_engine:
        mock_engine.dispose = AsyncMock()
        
        await close_db()
        
        mock_engine.dispose.assert_called_once()


@pytest.mark.asyncio
async def test_init_db():
    """Test database initialization"""
    with patch('database.connection.engine') as mock_engine:
        mock_conn = MagicMock()
        mock_engine.begin.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_engine.begin.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_conn.run_sync = MagicMock()
        
        # Mock Base.metadata.create_all
        with patch('database.connection.Base') as mock_base:
            mock_base.metadata.create_all = MagicMock()
            
            await init_db()
            
            mock_conn.run_sync.assert_called_once()

