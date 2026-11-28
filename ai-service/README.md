# Blistro AI service: agentic RAG over your PDFs

A Python service that replaces Blistro's original single-call RAG (Pinecone top-4
and one prompt) with a LangGraph agent. It decides how to answer, checks that what
it retrieved is relevant, uses tools for whole-document work, verifies its answer
against the sources and cites pages. The Next.js app calls it when
`AI_SERVICE_URL` is set and keeps the old pipeline otherwise.

## Models

| job | model | why |
|---|---|---|
| answers, tool loop | Claude Sonnet 5.5, effort `low` | quality where the user reads it |
| routing, relevance grading, query rewrite, grounding check, summary map step | Claude Haiku 5.5, effort `low` | many small structured calls; 20x cheaper per token |
| eval judge | Claude Sonnet 5.5, effort `low` | steadier scores than a small judge |
| embeddings | `BAAI/bge-base-en-v1.5` (768 dims), local | Anthropic has no embeddings API; local means no key, no per-token cost, and document text isn't sent anywhere to be embedded |
| reranker (optional) | `BAAI/bge-reranker-v2-m3` local, or Cohere `rerank-v5.0-fast` | |

All are set by env vars (`CHAT_MODEL`, `FAST_MODEL`, `JUDGE_MODEL`, `ANSWER_EFFORT`,
`EMBEDDING_MODEL` + `EMBEDDING_DIMS`). Structured outputs use the API's JSON
schema output rather than forced tool calls, which Sonnet 5.5 doesn't support.
Changing the embedding model means re-embedding; the service refuses to start if
the stored vector size doesn't match.

## Architecture

```mermaid
flowchart LR
  subgraph Next["Blistro (Next.js on Vercel)"]
    UT[uploadthing onUploadComplete] -->|POST /documents| API
    MSG[/api/message/] -->|POST /chat, SSE| API
    TRPC[getFileUploadStatus] -->|GET /documents/:id| API
  end
  subgraph Svc["ai-service (FastAPI)"]
    API[API] -->|rag_jobs row| PG[(Postgres + pgvector)]
    W[worker] -->|claim: FOR UPDATE SKIP LOCKED| PG
    W -->|fetch PDF, parse, chunk, embed| PG
    API --> G[LangGraph agent]
    G <-->|hybrid search| PG
    G -->|checkpoints per thread| PG
  end
  G -.traces, prompts, experiments.-> LF[Langfuse]
```

### The agent graph

```mermaid
flowchart TD
  START --> route
  route -->|direct| direct --> finalize
  route -->|retrieve| retrieve --> grade
  route -->|tools| tool_agent
  grade -->|relevant passages| generate --> check_grounding
  grade -->|none, first time| rewrite --> retrieve
  grade -->|none again| not_found --> finalize
  tool_agent <-->|step-limited loop| tools
  tool_agent --> check_grounding
  check_grounding -->|grounded| finalize
  check_grounding -->|unsupported claims, once| strict[regenerate in strict mode]
  strict --> generate
  finalize --> END
```

- **route**: structured output picks `retrieve`, `tools` or `direct`, and rewrites
  follow-up questions as standalone questions using the conversation.
- **grade**: an LLM marks which retrieved passages actually answer the question.
  If none do, the query is rewritten once; then the agent says it couldn't find it
  rather than guess.
- **tools**: `search_documents`, `get_page`, `summarize_document` (map-reduce),
  `compare_documents`, `calculator` (AST-based, no `eval`). User and document scope
  are injected from the run config and hidden from the model, so it can't search
  someone else's documents by naming them.
- **check_grounding**: a judge lists claims the context doesn't support. One
  strict regeneration is allowed, then a safe fallback answer.
- **finalize**: maps `[S2]` labels to `[p. 14]` (or `[Report.pdf, p. 14]` across
  documents) and returns the sources.
- **Memory**: conversation state is checkpointed in Postgres (`AsyncPostgresSaver`)
  per user and file; per-turn working state is reset each turn.
- **Guardrails**: recursion limit, tool-step limit, LLM and tool timeouts,
  per-user rate limit. A model call that fails twice (one retry in the client)
  returns a clear "try again" answer instead of an error. Checkpoints load with
  `LANGGRAPH_STRICT_MSGPACK=true`.

### Retrieval

- **Chunking**, three strategies compared in the evals:
  - `fixed`: token windows with overlap.
  - `recursive`: splits on headings detected from font size, then on paragraphs,
    then on sentences. It keeps the heading with every chunk.
  - `semantic`: breaks where the embedding distance between sentences jumps.

  Every chunk keeps its page range.
- **Hybrid search** in Postgres:
  - pgvector HNSW cosine search, with iterative scans so filtered queries still
    return k rows.
  - Postgres full-text search (`ts_rank_cd`). It is not BM25, but it catches the
    exact codes, names and numbers that embeddings blur.
  - The two lists are fused with reciprocal rank fusion (k=60).
- **Reranking** (optional): Cohere `rerank-v5.0-fast` or a local
  `BAAI/bge-reranker-v2-m3` cross-encoder.

### Ingestion

- `POST /documents` returns `202` right away and writes a `rag_jobs` row.
- A separate worker process claims jobs with `FOR UPDATE SKIP LOCKED`.
- Retries are bounded, and permanent errors (not a PDF, too large) are not retried.
- A job is reclaimed if its worker dies.
- Ingestion doesn't run in FastAPI `BackgroundTasks`, so a deploy or restart
  can't lose an upload.

### Security

- **Auth:**
  - The Next.js server, which has already authenticated the user with Kinde,
    calls with a shared `SERVICE_TOKEN` (compared in constant time) and `X-User-Id`.
  - Clients can instead send a Kinde access token, verified against Kinde's JWKS.
  - `AUTH_MODE=dev` refuses to start with `ENV=production`.
- **Isolation:**
  - Every SQL query filters on the user id from auth, never from the request body
    or the model.
  - Thread ids are namespaced by user.
  - Registering a document id that another user owns returns 403. It can't
    hijack that document.
- **SSRF:** the worker fetches PDFs only over https from an allowlist
  (uploadthing's CDNs), with no redirects, a size cap and a `%PDF` check.

## Run it locally

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY
docker compose up -d db
uv sync                       # first ingest downloads the embedding model (~440 MB)
make test
make api                      # http://localhost:8000/docs
make worker                   # in another terminal
```

Or run everything in containers: `docker compose up --build`.

Try it with dev auth:

```bash
curl -N localhost:8000/chat -H 'X-Dev-User: me' -H 'Content-Type: application/json' \
  -d '{"document_ids":["eval-p15"],"message":"When are Form 941 deposits due?"}'
```

### Connect Blistro

Set these in the Next.js app (Vercel env):

```
AI_SERVICE_URL=https://<your-service-host>
AI_SERVICE_TOKEN=<same value as SERVICE_TOKEN in the service>
```

The service needs `ENV=production`, `AUTH_MODE=kinde`, `KINDE_ISSUER_URL`,
`SERVICE_TOKEN`, `DATABASE_URL` (Neon works; set `DB_POOLED=true` with its pooler),
`ANTHROPIC_API_KEY`, and optionally the Langfuse and Cohere keys. The image bakes in
the embedding model and uses CPU-only torch. Deploy the image
twice: once as the API and once as the worker (`python -m app.worker`).

## Evals

```bash
./evals/corpus/fetch.sh   # 7 public-domain NIST and IRS PDFs, ~360 pages
make corpus               # ingest with all three chunking strategies
make dataset              # LLM-written questions, each checked against its page
make eval                 # retrieval matrix + end-to-end agent, report in evals/results/
```

- **Dataset:** for each question, the supporting quote must appear verbatim on its
  gold page, or the question is dropped. A quarter of the questions are held out
  (`--split test`) and not used for tuning.
- **Retrieval metrics:** recall@5, MRR@5 and doc recall@5 for every
  strategy × mode (vector, full-text, hybrid) × reranker combination, plus search
  latency.
- **End-to-end metrics:**
  - judge correctness against the reference answer;
  - faithfulness, response relevancy, context precision and context recall, as
    defined by RAGAS. They are implemented as LLM judges in
    [evals/metrics.py](evals/metrics.py), so every prompt and formula is visible;
  - citation accuracy (a cited page is the gold page; computed, not judged);
  - the "not found" rate;
  - time to first token, p50 and p95.
- **Langfuse:** with keys set, `--langfuse` mirrors the questions into a Langfuse
  dataset (`blistro-rag-dev` or `blistro-rag-test`) and logs the run with
  `dataset.run_experiment`, so runs can be compared in the UI.
- **CI:** runs lint and tests (with a pgvector service) on every change. On pull
  requests it also runs a 15-question smoke eval when the `ANTHROPIC_API_KEY` secret
  is set.

### Results (2026-11-28)

84 questions over 7 PDFs (63 dev, 21 held-out test). Embeddings
`bge-base-en-v1.5`, local; answers Sonnet 5.5, small steps Haiku 5.5, judge
Sonnet 5.5; no reranker. Full reports:
[dev](evals/results/dev-20261128-1530.md), [test](evals/results/test-20261128-1532.md).

**Retrieval, recall@5 (dev / test):**

| strategy | vector | full-text | hybrid (RRF) |
|---|---|---|---|
| fixed | 0.937 / 0.762 | 0.730 / 0.857 | 0.857 / 0.857 |
| recursive | 0.937 / 0.810 | 0.730 / 0.905 | **0.921 / 0.952** |
| semantic | 0.905 / 0.857 | 0.698 / 0.762 | 0.794 / 0.857 |

- Vector search alone edges hybrid on dev by one question, but drops to 0.810 on
  the held-out set, where exact terms mattered more. Recursive + hybrid is the
  only configuration near the top of both, so it is the service default.
- Semantic chunking was the weakest with hybrid search. Its chunks vary a lot in
  length, which skews full-text ranking.
- The test split is 21 questions: one question moves recall by 0.048, so read
  these as directions, not precise values.

**End-to-end agent (recursive/hybrid, dev / test):**

| metric | dev | test |
|---|---|---|
| correct (judge score >= 4 of 5) | 90.5% | 90.5% |
| faithfulness | 98.0% | 100% |
| context recall@5 | 0.942 | 0.905 |
| context precision@5 | 0.713 | 0.789 |
| citation points at the gold page | 87.3% | 90.5% |
| answered "not found" | 3.2% | 0% |
| time to first token p50 / p95 | 3.6 / 4.8 s | 3.7 / 5.1 s |
| total time p50 / p95 | 6.0 / 10.0 s | 6.4 / 9.2 s |

## Performance

`scripts/explain_queries.py` runs `EXPLAIN ANALYZE` on the two retrieval queries
against a synthetic 60,000-chunk table: 200 users with skewed sizes and
768-dim vectors. Full output: [evals/results/explain.md](evals/results/explain.md).

**Vector search filtered by user (top 5).** This found a correctness bug, not
only a speed problem:

| case | user (chunks) | ms | rows |
|---|---|---|---|
| no vector index (btree on user, then sort) | 10,155 | 55.8 | 5 |
| HNSW, plain scan | 10,155 | 1.1 | 5 |
| HNSW, plain scan | 39 | 1.0 | **0** |
| HNSW + iterative scan, forced | 39 | 89.3 | 5 |
| HNSW + iterative scan + btree on user (what the service uses) | 39 / 10,155 | 0.2 / 3.4 | 5 / 5 |

- **Why rows go missing:** a plain HNSW scan takes `ef_search` nearest
  candidates first, then drops the ones that belong to other users. A small
  user's chunks are rarely among them, so their search came back empty.
- **The fix:** `hnsw.iterative_scan = relaxed_order` (pgvector 0.8) keeps
  scanning until k rows pass the filter.
- **Why the btree stays:** forcing the iterative HNSW scan for a 39-chunk user
  costs 89 ms, because it walks much of the graph to find 5 matches. With the
  user btree in place as well, the planner reads that user's 39 rows directly
  (0.2 ms), and large users still get HNSW (3.4 ms).

**Full-text search for a rare exact term:**

- Without an index: 15.7 ms, a sequential scan.
- With a GIN index on the generated `tsvector` column: 0.2 ms.

Time to first token is 3.6 s p50 (see Results). Most of it is the two Haiku
calls before generation (route, then grade), about 1.5 s each. The first request
after a start also loads the embedding model, about 15 s; the Docker image bakes
the model in, so that is a load from disk, not a download.

## Prompts and tracing

- **Prompts:** they live in `app/agent/prompts.py`.
  - `python -m scripts.push_prompts` uploads them to Langfuse with the `staging`
    label.
  - The service reads the `production` label, so a prompt change goes live only
    when you promote it.
  - It falls back to the local copy if Langfuse is unreachable.
- **Tracing:** with Langfuse keys set, every chat run is traced: each node, LLM
  call and tool call, with the user and thread as session.

## Layout

```
app/
  api.py            FastAPI: /documents, /jobs, /chat (SSE), /health
  worker.py         ingestion worker
  auth.py           service token / Kinde JWT / dev auth, rate limit
  retrieval.py      vector + full-text + RRF + rerank, all scoped by user
  ingest/           PDF parsing (PyMuPDF), chunkers, job queue
  agent/            graph, tools, prompts
  observability.py  Langfuse callbacks and prompt fetching
evals/              dataset builder, eval runner, corpus sources, results
scripts/            local ingest, prompt upload
tests/              unit, Postgres integration, and full-graph tests with a scripted model
```
