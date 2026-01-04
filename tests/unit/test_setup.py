"""
Sample Unit Test

This is a placeholder test to verify pytest is working correctly.
"""

import pytest


def test_sample():
    """Sample test to verify pytest setup"""
    assert True


def test_python_version():
    """Verify Python version is 3.11+"""
    import sys
    assert sys.version_info >= (3, 11), "Python 3.11+ required"


def test_imports():
    """Verify core dependencies can be imported"""
    try:
        import fastapi
        import pydantic
        import pytest
        assert True
    except ImportError as e:
        pytest.fail(f"Failed to import core dependency: {e}")


@pytest.mark.asyncio
async def test_async_support():
    """Verify async/await support in tests"""
    async def async_function():
        return "async_result"
    
    result = await async_function()
    assert result == "async_result"

