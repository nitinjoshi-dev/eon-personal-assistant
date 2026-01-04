"""
Prometheus Metrics

Custom metrics for monitoring.
"""

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from typing import Optional
import time

# Request metrics
request_duration = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'endpoint', 'status']
)

request_count = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)

# LLM metrics
llm_call_duration = Histogram(
    'llm_call_duration_seconds',
    'LLM call duration in seconds',
    ['model', 'status']
)

llm_tokens_total = Counter(
    'llm_tokens_total',
    'Total tokens used',
    ['model', 'type']  # type: 'input' or 'output'
)

# RAG metrics
rag_retrieval_duration = Histogram(
    'rag_retrieval_duration_seconds',
    'RAG retrieval duration in seconds'
)

rag_chunks_retrieved = Counter(
    'rag_chunks_retrieved_total',
    'Total chunks retrieved from RAG'
)

# Database metrics
db_query_duration = Histogram(
    'db_query_duration_seconds',
    'Database query duration in seconds',
    ['operation']
)

# System metrics
active_connections = Gauge(
    'active_connections',
    'Number of active connections'
)

def get_metrics():
    """Get Prometheus metrics"""
    return generate_latest(), CONTENT_TYPE_LATEST

