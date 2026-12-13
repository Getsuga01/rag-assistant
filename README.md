# RAG Document Assistant with LLM Security Controls

A production-ready RAG (Retrieval-Augmented Generation) assistant built with Python/FastAPI that demonstrates AI-agent engineering best practices including:

- **RAG Pipeline**: Document ingestion → chunking → embedding → vector storage (PostgreSQL + pgvector)
- **Query Pipeline**: Semantic search → reranking → LLM generation with citations
- **LLM Guardrails**: Prompt injection detection, PII redaction, output validation
- **Cost Tracking**: Per-user token usage, daily quotas, cost estimation
- **Human-in-the-Loop**: Approval workflow for state-changing actions
- **Golden-Set Evaluation**: Automated regression testing with quality thresholds

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Client    │────▶│   FastAPI   │────▶│ PostgreSQL  │
│             │     │   (API)     │     │  + pgvector │
└─────────────┘     └──────┬──────┘     └─────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         ┌─────────┐  ┌─────────┐  ┌─────────┐
         │  Redis  │  │ Ollama  │  │  Mock   │
         │(Cache/  │  │ (Local  │  │  LLM    │
         │ Quotas) │  │   LLM)  │  │ (Test)  │
         └─────────┘  └─────────┘  └─────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- (Optional) NVIDIA GPU for local LLM inference

### Using Docker Compose (Recommended)

```bash
# Start all services (API, PostgreSQL+pgvector, Ollama, Redis)
docker compose up -d

# Or use mock LLM (no GPU required)
docker compose --profile mock up -d

# Check health
curl http://localhost:8000/health

# View logs
docker compose logs -f api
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
docker compose up -d postgres redis ollama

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

## Configuration

All configuration is done via environment variables. See `.env.example` for all options.

Key settings:
- `LLM_PROVIDER`: `ollama` (local), `mock` (testing), `openai`, `anthropic`
- `MOCK_LLM_ENABLED`: Set to `true` for testing without GPU
- `GUARDRAILS_ENABLED`: Enable/disable security guardrails
- `DAILY_TOKEN_LIMIT_PER_USER`: Daily token quota per user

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

- No secrets in git - use `.env` file (see `.env.example`)
- PII detection and redaction on input/output
- Prompt injection detection before LLM calls
- Citation validation on LLM outputs
- Rate limiting and quota enforcement per user

## Project Structure

```
rag-assistant/
├── docker/
│   └── init-db.sql          # Database initialization
├── docker-compose.yml       # Service orchestration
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
│       └── api/
│           ├── health.py    # Health endpoints
│           ├── query.py     # RAG query endpoints
│           ├── ingestion.py # Document ingestion
│           ├── billing.py   # Cost tracking
│           ├── approval.py  # Human-in-the-loop
│           └── eval.py      # Evaluation endpoints
├── tests/
│   ├── conftest.py          # Pytest fixtures
│   ├── fixtures/            # Test data
│   └── ...                  # Test modules
└── .github/workflows/
    └── ci.yml               # CI/CD pipeline
```

## ADRs

- [ADR-003: Frontier Model vs Local/Open-Weight Model](docs/adr/ADR-003-frontier-vs-local-model.md)

## License

MIT License - see LICENSE file for details.