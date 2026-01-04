FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    postgresql-client \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv for faster package installation
RUN pip install --no-cache-dir uv

# Copy pyproject.toml first for better Docker layer caching
COPY pyproject.toml ./

# Install Python dependencies using uv
# This leverages Docker layer caching - only reinstalls if pyproject.toml changes
RUN uv pip install --system --no-cache -e .

# Copy application code
# (In development, this is overridden by volume mounts for hot reload)
COPY api ./api
COPY agent ./agent
COPY rag ./rag
COPY models ./models
COPY database ./database
COPY config ./config
COPY core ./core
COPY services ./services
COPY tests ./tests

# Create directory for downloaded embedding models
RUN mkdir -p models/embeddings

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Default command (can be overridden by docker-compose)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

