# EON AI Agent - Backend

Personal AI Agent with RAG and MCP Integration

## Overview

This is the backend API for the EON AI Agent, providing:
- Multi-model LLM support (Ollama, OpenAI, Anthropic, Gemini)
- RAG (Retrieval-Augmented Generation) with Qdrant vector database
- LangGraph agent orchestration
- Streaming chat responses
- Knowledge base management
- Structured logging with trace IDs
- Prometheus metrics

## Prerequisites

- Python 3.11+
- Docker and Docker Compose
- Ollama (running on host machine at localhost:11434)
- PostgreSQL 16
- Qdrant

## Quick Start

### 1. Clone and Setup

```bash
cd construction/code/backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

### 2. Configure Environment

Copy `.env.example` to `.env` and update values:

```bash
cp .env.example .env
# Edit .env with your settings
```

### 3. Start Services

```bash
docker-compose up -d
```

This starts:
- PostgreSQL on port 5432
- Qdrant on port 6333
- FastAPI API on port 8000

### 4. Run Migrations

```bash
alembic upgrade head
```

### 5. Start API Server

```bash
python api/main.py
```

Or with uvicorn:

```bash
uvicorn api.main:app --reload
```

## API Endpoints

### Health & Monitoring

- `GET /api/v1/health` - Basic health check
- `GET /api/v1/health/detailed` - Detailed health with component status
- `GET /api/v1/ready` - Readiness check
- `GET /api/v1/metrics` - Prometheus metrics

### Chat

- `POST /api/v1/chat/sync` - Synchronous chat (non-streaming)
- `POST /api/v1/chat` - Streaming chat with SSE

### Knowledge Base

- `POST /api/v1/knowledge/upload` - Upload Markdown document
- `GET /api/v1/knowledge/documents` - List all documents
- `GET /api/v1/knowledge/documents/{id}` - Get document details
- `DELETE /api/v1/knowledge/documents/{id}` - Delete document

## API Documentation

Interactive API documentation available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Development

### Running Tests

```bash
pytest
pytest --cov  # With coverage
```

### Code Quality

```bash
black .
mypy .
```

### Hot Reload

The API server runs with hot reload enabled in development mode. Changes to code in `api/`, `agent/`, `rag/`, `models/`, `services/`, `core/` directories will automatically reload the server.

## Architecture

### Components

- **API Layer**: FastAPI routes and middleware
- **Agent Layer**: LangGraph orchestration with intent classification
- **RAG Layer**: Document processing, embeddings, vector storage, retrieval
- **Model Layer**: LiteLLM wrapper for unified model interface
- **Database Layer**: PostgreSQL with async SQLAlchemy
- **Vector Store**: Qdrant for embeddings

### Data Flow

1. User sends message → FastAPI endpoint
2. Trace ID generated → Middleware
3. Intent classified → LangGraph agent
4. If knowledge query → RAG retrieval → Context assembly
5. LLM generates response → Streaming or sync
6. Response saved to database → Chat history

## Configuration

Key environment variables:

- `DEFAULT_MODEL`: Default LLM model (e.g., `ollama/llama2`)
- `OLLAMA_BASE_URL`: Ollama server URL
- `OPENAI_API_KEY`: OpenAI API key (optional)
- `POSTGRES_*`: PostgreSQL connection settings
- `QDRANT_*`: Qdrant connection settings
- `EMBEDDING_MODEL`: Embedding model name
- `CHUNK_SIZE`, `CHUNK_OVERLAP`: Document chunking settings

## Monitoring

### Prometheus Metrics

Metrics available at `/api/v1/metrics`:

- `http_request_duration_seconds`: Request latency
- `http_requests_total`: Request count
- `llm_call_duration_seconds`: LLM call duration
- `llm_tokens_total`: Token usage
- `rag_retrieval_duration_seconds`: RAG retrieval time
- `db_query_duration_seconds`: Database query time

### Logging

Structured JSON logging with trace IDs. Logs include:
- Timestamp
- Log level
- Trace ID
- Message
- Context

Filter logs by trace ID:
```bash
docker-compose logs api | grep "trace_id"
```

## Troubleshooting

### Database Connection Issues

```bash
# Check PostgreSQL is running
docker-compose ps postgres

# Test connection
docker exec -it eon-postgres psql -U eon_user -d eon_db -c "SELECT 1;"
```

### Qdrant Issues

```bash
# Check Qdrant is running
curl http://localhost:6333/health

# Access Qdrant dashboard
open http://localhost:6333/dashboard
```

### Ollama Connection

```bash
# Check Ollama is running
curl http://localhost:11434/api/version

# From Docker container
docker exec -it eon-api curl http://host.docker.internal:11434/api/version
```

## License

MIT
