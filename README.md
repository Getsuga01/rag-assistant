# RAG Document Assistant with LLM Security Controls

A production-ready RAG (Retrieval-Augmented Generation) assistant built with Python/FastAPI that demonstrates AI-agent engineering best practices including:

- **RAG Pipeline**: Document ingestion → chunking → embedding → vector storage (PostgreSQL + pgvector)
- **Query Pipeline**: Semantic search → reranking → LLM generation with citations
- **LLM Guardrails**: Prompt injection detection, PII redaction, output validation
- **Cost Tracking**: Per-user token usage, daily quotas, cost estimation
- **Human-in-the-Loop**: Approval workflow for state-changing actions
- **Golden-Set Evaluation**: Automated regression testing with quality thresholds
- **Observability**: OpenTelemetry tracing (Tempo/Jaeger), Prometheus metrics, structured logging

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Client    │────▶│   FastAPI   │────▶│ PostgreSQL  │
│             │     │   (API)     │     │  + pgvector │
└─────────────┘     └──────┬──────┘     └─────────────┘
                           │
               ┌───────────┼───────────┐
               ▼           ▼           ▼
          ┌─────────┐  ┌─────────┐  ┌─────────┐
          │  Redis  │  │ Ollama  │  │  Mock   │
          │(Cache/  │  │ (Local  │  │  LLM    │
          │ Quotas) │  │   LLM)  │  │ (Test)  │
          └─────────┘  └─────────┘  └─────────┘
               ▲           ▲
               │           │
          ┌────┴────┐ ┌────┴────┐
          │ Tempo   │ │Prometheus│
          │(Traces) │ │(Metrics) │
          └─────────┘ └─────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- (Optional) NVIDIA GPU for local LLM inference

### Using Docker Compose (Recommended)

```bash
# Start all services (API, PostgreSQL+pgvector, Ollama, Redis, Tempo, Prometheus, Grafana)
docker compose up -d

# Or use mock LLM (no GPU required)
docker compose --profile mock up -d

# Check health
curl http://localhost:8000/health

# View logs
docker compose logs -f api

# Access observability
# Tempo:     http://localhost:3200
# Prometheus: http://localhost:9090
# Grafana:   http://localhost:3000 (admin/admin)
```

### Local Development

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
cd rag-assistant
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env
# Edit .env as needed

# Start dependencies only
docker compose up -d postgres redis ollama tempo prometheus grafana

# Run API
uvicorn rag_assistant.main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health
- `GET /health` - Basic health check
- `GET /health/detailed` - Detailed health with connection info

### Query (RAG)
- `POST /api/v1/query` - Process RAG query with guardrails
- `POST /api/v1/query/guardrails/scan-input` - Scan input for injection/PII
- `POST /api/v1/query/guardrails/scan-output` - Scan output for PII/citations

### Document Ingestion
- `POST /api/v1/documents` - Upload and ingest document
- `GET /api/v1/documents/{id}/status` - Check ingestion status
- `GET /api/v1/documents` - List user documents
- `DELETE /api/v1/documents/{id}` - Delete document (requires approval)

### Billing & Cost Tracking
- `GET /api/v1/billing/{user_id}` - Get user billing info
- `POST /api/v1/billing/estimate` - Estimate cost for token usage
- `GET /api/v1/billing/{user_id}/quota` - Check daily quota

### Approvals (Human-in-the-Loop)
- `POST /api/v1/approvals` - Create approval request
- `GET /api/v1/approvals` - List approvals
- `GET /api/v1/approvals/pending` - List pending approvals
- `POST /api/v1/approvals/{id}/decide` - Approve/reject request
- `POST /api/v1/approvals/{id}/execute` - Execute approved action

### Evaluation
- `POST /api/v1/eval/run` - Run golden-set evaluation
- `GET /api/v1/eval/golden-set` - Get current golden set
- `GET /api/v1/eval/history` - Get evaluation history

### Observability
- `GET /metrics` - Prometheus metrics endpoint
- Traces exported to Tempo (configured via `OTEL_EXPORTER_OTLP_ENDPOINT`)

## Configuration

All configuration is done via environment variables. See `.env.example` for all options.

Key settings:
- `LLM_PROVIDER`: `ollama` (local), `mock` (testing), `openai`, `anthropic`
- `MOCK_LLM_ENABLED`: Set to `true` for testing without GPU
- `GUARDRAILS_ENABLED`: Enable/disable security guardrails
- `DAILY_TOKEN_LIMIT_PER_USER`: Daily token quota per user
- `OTEL_EXPORTER_OTLP_ENDPOINT`: OTLP endpoint for traces (e.g., `http://tempo:4317`)
- `OTEL_EXPORTER_OTLP_INSECURE`: Set to `true` for insecure gRPC (default: true)

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/rag_assistant --cov-report=html

# Run specific test modules
pytest tests/ingestion/test_chunker.py -v
pytest tests/eval/test_evaluator.py -v
pytest tests/billing/test_quota.py -v

# Run evaluation (requires services)
pytest tests/eval/ -v -m "not integration"
```

## Evaluation (Golden Set)

The golden-set evaluation system runs automated regression tests against a curated set of questions with expected answers and sources.

```bash
# Run evaluation via API
curl -X POST http://localhost:8000/api/v1/eval/run \
  -H "Content-Type: application/json" \
  -d '{"user_id": "eval-user"}'

# Run with custom golden set
curl -X POST http://localhost:8000/api/v1/eval/run \
  -H "Content-Type: application/json" \
  -d '{"golden_set_path": "tests/fixtures/golden_set.json", "user_id": "eval-user"}'
```

Evaluation thresholds (configurable via env):
- `EVAL_SOURCE_RECALL_THRESHOLD`: Minimum source recall (default 0.80)
- `EVAL_ANSWER_CORRECTNESS_THRESHOLD`: Minimum answer correctness (default 0.75)

CI fails if either threshold is not met.

## Cost Tracking & Quotas

```bash
# Check user billing
curl http://localhost:8000/api/v1/billing/test-user

# Check quota status
curl http://localhost:8000/api/v1/billing/test-user/quota

# Estimate cost
curl -X POST http://localhost:8000/api/v1/billing/estimate \
  -H "Content-Type: application/json" \
  -d '{"input_tokens": 1000, "output_tokens": 500}'
```

Quota enforcement returns `429 Too Many Requests` with headers:
- `X-RateLimit-Limit`
- `X-RateLimit-Remaining`
- `X-RateLimit-Reset`
- `Retry-After`

## Observability

### Distributed Tracing (OpenTelemetry)

The application uses OpenTelemetry for distributed tracing with automatic instrumentation for:
- **FastAPI**: Request/response tracing with path normalization
- **HTTPX**: Outbound HTTP calls (Ollama, external APIs)
- **PostgreSQL (psycopg2)**: Database queries with SQL commenter
- **Redis**: Cache operations
- **SQLAlchemy**: ORM operations with query parameters

#### Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP gRPC endpoint (Tempo/Jaeger) | Not set (console exporter) |
| `OTEL_EXPORTER_OTLP_INSECURE` | Use insecure gRPC (no TLS) | `true` |
| `OTEL_SERVICE_NAME` | Service name for traces | `rag-assistant` |

#### Tempo + Grafana Stack (Docker Compose)

The `docker-compose.yml` includes a complete observability stack:

```yaml
# Tempo (trace storage)
tempo:
  image: grafana/tempo:2.5.0
  ports:
    - "3200:3200"   # Tempo HTTP
    - "4317:4317"   # OTLP gRPC
    - "4318:4318"   # OTLP HTTP

# Prometheus (metrics)
prometheus:
  image: prom/prometheus:v2.52.0
  ports:
    - "9090:9090"

# Grafana (visualization)
grafana:
  image: grafana/grafana:10.3.0
  ports:
    - "3000:3000"
```

**Access URLs:**
- **Tempo**: http://localhost:3200 (trace search UI)
- **Prometheus**: http://localhost:9090 (metrics query UI)
- **Grafana**: http://localhost:3000 (dashboards, default: admin/admin)

#### Custom Tracing

```python
from rag_assistant.observability import get_tracer, trace_function

tracer = get_tracer(__name__)

# Manual span
with tracer.start_as_current_span("my_operation") as span:
    span.set_attribute("key", "value")
    result = do_work()

# Decorator
@trace_function("custom_operation_name")
async def my_function():
    ...
```

### Prometheus Metrics

Metrics are exposed at `GET /metrics` with the following key metrics:

#### Query Pipeline
| Metric | Type | Description |
|--------|------|-------------|
| `rag_query_requests_total` | Counter | Total queries by status (success/error/blocked) |
| `rag_query_latency_seconds` | Histogram | End-to-end query latency |
| `rag_query_guardrail_blocks_total` | Counter | Guardrail blocks by type (injection/pii/citation) |
| `rag_query_retrieval_latency_seconds` | Histogram | Vector search latency |
| `rag_query_llm_latency_seconds` | Histogram | LLM generation latency |
| `rag_query_retrieved_chunks` | Histogram | Chunks retrieved per query |
| `rag_query_citations_count` | Histogram | Citations in response |

#### Document Ingestion
| Metric | Type | Description |
|--------|------|-------------|
| `rag_ingestion_requests_total` | Counter | Ingestion requests by status |
| `rag_ingestion_latency_seconds` | Histogram | End-to-end ingestion latency |
| `rag_ingestion_documents_total` | Counter | Documents ingested by file type |
| `rag_ingestion_chunks_created` | Histogram | Chunks per document |
| `rag_ingestion_embedding_latency_seconds` | Histogram | Embedding generation latency |

#### Evaluation
| Metric | Type | Description |
|--------|------|-------------|
| `rag_eval_runs_total` | Counter | Evaluation runs by status |
| `rag_eval_source_recall` | Gauge | Last run source recall |
| `rag_eval_answer_correctness` | Gauge | Last run answer correctness |
| `rag_eval_source_recall_threshold` | Gauge | Configured recall threshold |
| `rag_eval_answer_correctness_threshold` | Gauge | Configured correctness threshold |

#### Cost & Quota
| Metric | Type | Description |
|--------|------|-------------|
| `rag_billing_tokens_total` | Counter | Tokens by user and type (input/output) |
| `rag_billing_cost_estimated_total` | Counter | Estimated cost in USD by user |
| `rag_billing_daily_usage` | Gauge | Current daily token usage by user |
| `rag_billing_quota_exceeded_total` | Counter | Quota exceeded events by user |

#### System Health
| Metric | Type | Description |
|--------|------|-------------|
| `rag_db_connection_pool_usage` | Gauge | DB pool (active/idle/overflow) |
| `rag_redis_connection_status` | Gauge | Redis connectivity (1/0) |
| `rag_llm_connection_status` | Gauge | LLM connectivity by provider |
| `rag_vector_store_size` | Gauge | Total vectors in pgvector |

### Structured Logging

Logs are emitted as JSON with trace correlation:

```json
{
  "timestamp": "2026-12-13T10:30:00.123Z",
  "level": "INFO",
  "event": "query_processed",
  "trace_id": "0123456789abcdef0123456789abcdef",
  "span_id": "0123456789abcdef",
  "user_id": "user-123",
  "latency_ms": 1250,
  "chunks_retrieved": 5,
  "citations": 3
}
```

Configure via:
- `LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING`, `ERROR`
- `LOG_FORMAT`: `json` (default) or `console`

## Linting & Type Checking

```bash
# Check code style
ruff check .

# Format code
ruff format .

# Type check
mypy .
```

## Security

- **No secrets in git** - use `.env` file (see `.env.example`)
- **PII detection and redaction** on input/output (email, CPF, credit cards)
- **Prompt injection detection** before LLM calls (OWASP LLM Top 10 2025)
- **Citation validation** on LLM outputs (hallucination mitigation)
- **Rate limiting and quota enforcement** per user
- **Human-in-the-loop approval** for state-changing actions (document deletion)
- **Structured audit logging** with trace IDs for forensic analysis

### Threat Model (STRIDE)

| Threat | Mitigation |
|--------|------------|
| Spoofing | API key authentication (future), request tracing |
| Tampering | Input validation, output guardrails, immutable audit log |
| Repudiation | Structured logging with trace IDs, approval audit trail |
| Information Disclosure | PII redaction, no PII in logs, TLS in production |
| Denial of Service | Rate limiting, daily quotas, request timeouts |
| Elevation of Privilege | Approval workflow for destructive actions |

## Project Structure

```
rag-assistant/
├── docker/
│   └── init-db.sql          # Database initialization
├── docker-compose.yml       # Service orchestration (API, DB, Redis, Ollama, Tempo, Prometheus, Grafana)
├── Dockerfile               # API container
├── pyproject.toml           # Python project config
├── .env.example             # Environment template
├── README.md
├── src/
│   └── rag_assistant/
│       ├── main.py          # FastAPI app entry point
│       ├── core/
│       │   └── config.py    # Pydantic settings
│       ├── db/
│       │   ├── session.py   # PostgreSQL async session
│       │   └── redis.py     # Redis client
│       ├── observability/
│       │   ├── __init__.py  # Public exports
│       │   ├── trace.py     # OpenTelemetry tracing
│       │   └── metrics.py   # Prometheus metrics
│       ├── ingestion/       # Document ingestion pipeline
│       ├── query/           # RAG query pipeline
│       ├── eval/            # Golden-set evaluation
│       ├── billing/         # Cost tracking & quotas
│       ├── approval/        # Human-in-the-loop
│       └── api/             # FastAPI route handlers
├── tests/
│   ├── conftest.py          # Pytest fixtures
│   ├── fixtures/            # Test data
│   └── ...                  # Test modules
└── .github/workflows/
    └── ci.yml               # CI/CD pipeline
```

## ADRs

- [ADR-003: Frontier Model vs Local/Open-Weight Model](docs/adr/ADR-003-frontier-vs-local-model.md)

## Limitations & Known Issues

1. **Local LLM Only**: Default configuration uses Ollama for local inference. Frontier models (OpenAI, Anthropic) require API keys and are not configured by default.
2. **No Authentication**: Current implementation lacks user authentication. All endpoints are open. Add auth middleware for production.
3. **Single-Tenant**: No multi-tenancy isolation. Documents are scoped by `user_id` but no enforcement.
4. **Synchronous Embeddings**: Embedding generation blocks the event loop. Consider offloading to a worker queue for high throughput.
5. **No Cross-Encoder Reranking**: Currently uses cosine similarity only. Cross-encoder reranking would improve precision.
6. **Limited File Types**: Supports txt, md, pdf. No support for docx, xlsx, HTML, etc.
7. **No Streaming Responses**: Query endpoint returns full response. Add Server-Sent Events for streaming.
8. **In-Memory Mock LLM**: Mock LLM returns static response. Not suitable for realistic testing.
9. **No Backup/Restore**: No automated backup for PostgreSQL or vector data.
10. **Tempo Retention**: Default Tempo configuration has no retention policy. Configure compaction for production.

## Roadmap

### Short Term (v0.2)
- [ ] Add JWT/OIDC authentication
- [ ] Implement multi-tenancy with row-level security
- [ ] Add cross-encoder reranking (e.g., `sentence-transformers/all-MiniLM-L6-v2`)
- [ ] Streaming responses via Server-Sent Events
- [ ] Background job queue for ingestion (Redis Streams / Celery)
- [ ] Prometheus alerting rules and Grafana dashboards

### Medium Term (v0.3)
- [ ] Hybrid search (BM25 + vector)
- [ ] Document versioning and updates
- [ ] Advanced PII detection (NER-based)
- [ ] LLM-as-judge evaluation with configurable rubrics
- [ ] Cost optimization (caching, model routing)
- [ ] Kubernetes deployment manifests (Helm)

### Long Term (v1.0)
- [ ] Multi-modal RAG (images, tables, charts)
- [ ] Agentic workflows (LangGraph) for complex queries
- [ ] Fine-tuning pipeline for domain adaptation
- [ ] A/B testing framework for prompt/model variants
- [ ] Compliance reporting (SOC2, GDPR)
- [ ] Multi-region deployment with vector sync

## License

MIT License - see LICENSE file for details.
