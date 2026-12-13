# ADR-003: Frontier Model vs Local/Open-Weight Model

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** RAG Assistant Team

## Context

The RAG Document Assistant requires an LLM for generating answers from retrieved context. We need to decide between:

1. **Frontier Models** (OpenAI GPT-4, Anthropic Claude, Google Gemini) - proprietary, cloud-hosted, paid APIs
2. **Local/Open-Weight Models** (Llama, Mistral, Phi, etc. via Ollama) - self-hosted, free/cheaper, privacy-preserving

Key considerations:
- **Privacy**: Documents may contain sensitive/private information
- **Cost**: Production usage costs must be predictable and controlled
- **Latency**: Local inference can be faster for small models
- **Availability**: No dependency on external API availability
- **Customization**: Ability to fine-tune or customize models
- **Performance**: Frontier models generally have better reasoning capabilities

## Decision

**We choose local/open-weight models (via Ollama) as the default, with optional frontier model support via environment configuration.**

### Rationale

1. **Privacy by Default**: Local models ensure documents never leave the user's infrastructure. This is critical for enterprise and regulated environments.

2. **Cost Predictability**: No per-token API costs. Hardware costs are fixed and known upfront.

3. **No Vendor Lock-in**: Can switch between different open models (Llama, Mistral, Phi) without code changes.

4. **Offline Capability**: Works in air-gapped environments without internet access.

5. **Sufficient for RAG**: For retrieval-augmented generation with good context, smaller models (3B-8B parameters) perform well on focused QA tasks.

6. **Optional Frontier Fallback**: Environment variable `LLM_PROVIDER` allows switching to `openai`, `anthropic`, or `gemini` for users who need maximum reasoning capability and accept the trade-offs.

### Implementation

- Default `LLM_PROVIDER=ollama` with `OLLAMA_MODEL=llama3.2:3b`
- Mock provider (`LLM_PROVIDER=mock`) for testing without GPU
- Frontier providers configured via API keys in environment:
  - `OPENAI_API_KEY` for OpenAI
  - `ANTHROPIC_API_KEY` for Anthropic
  - `GOOGLE_API_KEY` for Gemini
- All LLM calls go through a unified interface in `rag_assistant.query.generator.Generator`
- Cost tracking works for both local (estimated) and frontier (actual) models

## Consequences

### Positive
- Zero marginal cost per request
- Full data sovereignty
- No rate limits from external providers
- Can run on modest hardware (CPU inference for small models)
- Easy to test and develop locally

### Negative
- Lower reasoning capability on complex tasks compared to GPT-4/Claude
- Requires GPU for reasonable latency on larger models
- Model maintenance/updates are self-managed
- Smaller context windows on some local models
- Need to handle model downloading and storage

### Mitigation
- Use reranking and good retrieval to reduce context needed
- Provide clear documentation for hardware requirements
- Support quantized models (GGUF) for CPU inference
- Optional frontier model integration for critical use cases

## Alternatives Considered

1. **Frontier-only**: Rejected due to privacy, cost, and vendor lock-in concerns.
2. **Hybrid (local for simple, frontier for complex)**: Too complex for MVP; can be added later via routing logic.
3. **Fine-tuned local model**: Requires training data and expertise; not needed for MVP.

## Related

- ADR-001: Architecture Overview (pending)
- ADR-002: Vector Database Selection (pending)

## References

- [Ollama Documentation](https://ollama.ai/)
- [Llama 3.2 Model Card](https://ai.meta.com/llama/)
- [Local LLM Benchmarks](https://huggingface.co/spaces/lmsys/chatbot-arena-leaderboard)
