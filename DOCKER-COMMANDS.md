# Docker Commands Reference

## Quick Start

### Start all services
```bash
docker-compose up -d
```

### View logs (all services)
```bash
docker-compose logs -f
```

### View logs (specific service)
```bash
docker-compose logs -f api
docker-compose logs -f postgres
docker-compose logs -f qdrant
```

### Check service status
```bash
docker-compose ps
```

### Stop all services
```bash
docker-compose down
```

### Stop and remove volumes (clean slate)
```bash
docker-compose down -v
```

---

## Development Workflow

### Rebuild API service after dependency changes
```bash
docker-compose build api
docker-compose up -d api
```

### Restart specific service
```bash
docker-compose restart api
docker-compose restart postgres
```

### Access service shells
```bash
# API container
docker exec -it eon-api bash

# PostgreSQL
docker exec -it eon-postgres psql -U eon_user -d eon_db

# View Qdrant container
docker exec -it eon-qdrant sh
```

---

## Testing Services

### Test PostgreSQL
```bash
# From host
docker exec -it eon-postgres psql -U eon_user -d eon_db -c "SELECT version();"

# Test connection
docker exec -it eon-postgres psql -U eon_user -d eon_db -c "SELECT 1;"
```

### Test Qdrant
```bash
# Health check
curl http://localhost:6333/health

# View dashboard
open http://localhost:6333/dashboard

# List collections
curl http://localhost:6333/collections
```

### Test FastAPI
```bash
# Health check
curl http://localhost:8000/api/v1/health

# API documentation
open http://localhost:8000/docs
```

### Test Ollama (running on host)
```bash
# Version check
curl http://localhost:11434/api/version

# Test from inside API container
docker exec -it eon-api curl http://host.docker.internal:11434/api/version
```

---

## Troubleshooting

### View detailed logs
```bash
docker-compose logs -f --tail=100 api
```

### Check container health
```bash
docker-compose ps
# Look for "healthy" status
```

### Restart unhealthy service
```bash
docker-compose restart api
```

### Clean restart (removes volumes)
```bash
docker-compose down -v
docker-compose up -d
```

### Check network connectivity
```bash
# From API container to Postgres
docker exec -it eon-api curl postgres:5432

# From API container to Qdrant
docker exec -it eon-api curl http://qdrant:6333/health

# From API container to Ollama on host
docker exec -it eon-api curl http://host.docker.internal:11434/api/version
```

### Rebuild from scratch
```bash
docker-compose down -v
docker-compose build --no-cache
docker-compose up -d
```

---

## Data Management

### Backup PostgreSQL
```bash
docker exec -it eon-postgres pg_dump -U eon_user eon_db > backup.sql
```

### Restore PostgreSQL
```bash
cat backup.sql | docker exec -i eon-postgres psql -U eon_user -d eon_db
```

### View volume location
```bash
docker volume inspect eon_postgres_data
docker volume inspect eon_qdrant_data
```

---

## Performance Monitoring

### Check container resources
```bash
docker stats
```

### Check logs size
```bash
docker-compose logs --tail=1000 api | wc -l
```

---

## Development Tips

### Hot reload is enabled
- Changes to Python files automatically reload the FastAPI server
- Monitored directories: api/, agent/, rag/, models/, services/, core/

### Environment variables
- Defined in `.env` file (create from `.env.example`)
- Overridden by docker-compose.yml environment section

### Port mappings
- PostgreSQL: 5432 → 5432
- Qdrant: 6333 → 6333, 6334 → 6334
- FastAPI: 8000 → 8000
- Ollama: 11434 (host machine, not in Docker)

---

## Common Issues

### "Port already in use"
```bash
# Find what's using the port
lsof -i :8000
lsof -i :5432

# Stop the service or change ports in docker-compose.yml
```

### "Cannot connect to Docker daemon"
```bash
# Make sure Docker Desktop is running
open -a Docker
```

### "Ollama connection refused from container"
```bash
# Verify Ollama is running on host
curl http://localhost:11434/api/version

# Check if host.docker.internal works
docker exec -it eon-api getent hosts host.docker.internal
```

### "Build fails with dependency errors"
```bash
# Clear Docker build cache
docker-compose build --no-cache api
```

