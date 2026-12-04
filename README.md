# ShopAssist — production edition

ShopAssist is the order-support assistant for Northwind Store (a fictional Indian online store). It's built with
FastAPI and LangChain, behind a LiteLLM gateway. It answers questions about orders, deliveries, returns, store
policies and products. Customers are signed in, and the assistant only ever sees *their* orders.

This is MP1 rebuilt for production. The tool loop, validated tools, versioned prompt and gateway fallback are kept.
Added on top: authentication, shared sessions, RAG, guardrails, observability, tests and CI.

```
                customer (storefront chat widget)
                    │  POST /chat/stream   Authorization: Bearer <JWT signed by the storefront>
                    ▼
┌───────────────────────────── app :8000 (FastAPI, N workers / replicas) ─────────────────────────────┐
│ request id · JWT auth · rate limit · input guard (secrets removed, injection flagged)               │
│ session (Redis, owned, TTL, per-session lock) ─► memory: summary + recent turns                     │
│ agent loop (max 4 model calls) ──► tools, customer injected by the server:                          │
│     get_order_status · list_my_orders · check_return_eligibility · get_delivery_estimate            │
│     search_policy (RAG over knowledge/) · search_products (catalog) · create_support_ticket         │
│ output guard (prompt leak / fake refund) ─► store turn ─► SSE: token · tool · replace · done        │
│ /health · /ready · /metrics · JSON logs with PII masked                                             │
└───────┬───────────────────────┬──────────────────────────┬──────────────────────────────────────────┘
        │ model group           │ sessions, locks,          │ vectors
        ▼ "shopassist"          ▼ rate limits, tickets      ▼
  litellm :4000            redis :6379                qdrant :6333        hybrid retrieval =
  holds the Groq key       AOF persistence            help centre +       BM25 (in process) + bge-small
  gpt-oss-20b ─fallback─►                             catalog vectors     vectors, fused with RRF
  gpt-oss-120b
```

## What changed from MP1, and why

| MP1 | Production edition | Why it matters |
|---|---|---|
| Any `ORD-xxxxx` could be looked up | Order tools are **scoped to the signed-in customer**. `customer_id` is injected by the server (`InjectedToolArg`) and never chosen by the model. "Not yours" and "doesn't exist" give the same message | Without this, anyone could read anyone's orders by guessing numbers (IDOR). This was the biggest real risk |
| Client picks `session_id`, sessions in a Python dict | Server-generated ids. Sessions in **Redis**, with an owner, a 30-min idle TTL and a per-session lock | Survives restarts, works with many replicas, no session hijacking, no race when one session sends two messages at once |
| `MEMORY=summary` raised `NotImplementedError` | **Incremental, batched summary**: one small call every `KEEP_TURNS` turns, made *after* the answer and *outside* the lock, applied optimistically | Long chats keep the order number without an extra call on every turn |
| 7 hard-coded facts | Core facts stay in the prompt. **RAG** covers 14 help-centre articles (53 sections) plus a 30-product catalog, with citations and a relevance gate ("I don't have that") | The long tail of policy questions, without growing the prompt. The 10 golden questions still need no retrieval |
| Prompt rules only | Prompt rules **plus** an output guard (prompt-leak shingles, fake refund/cancel claims), card/OTP redaction *before* the model sees the text, and front matter stripped from the prompt | Defence in depth: a jailbreak that gets past the prompt still can't put "REFUNDED" on screen |
| Gateway down → raw 500 / dead stream | Timeouts, a clean `503` / SSE `error` event, and failed turns aren't stored | The customer gets a sensible message and can retry |
| `/health` showed config | `/health` = liveness, `/ready` = Redis + gateway + retrieval mode, `/metrics` = Prometheus, plus JSON logs with request ids and PII masked | Kubernetes/Docker probes, dashboards and alerts |
| Checker + eval script | 124 offline tests (fake model), a retrieval eval with no LLM, a 25-conversation live eval, and CI that gates on all three | Every prompt or model change is measured before it ships |

## Quick start (Docker)

```bash
uv run python -m scripts.setup_env      # writes .env with random secrets; paste your Groq key (gsk_...)
docker compose up --build -d            # app, litellm, redis, qdrant
curl localhost:8000/ready               # {"status":"ready", ... "retrieval":"hybrid(bm25+BAAI/bge-small-en-v1.5)"}
uv run python -m scripts.chat --show-tools     # chat in the terminal as Asha (CUST-1001), streaming
```

The first build downloads Python packages and the 67 MB embedding model **into the image**, so the running container
needs no internet. `.env` is never copied into an image. Each container gets only the keys it needs, so the app
never sees `GROQ_API_KEY`.

> Coming from the course `.env`? The provider key is now called `GROQ_API_KEY`, not `API_KEY`.

### Without Docker (two terminals)

```bash
uv sync
# terminal 1 - the gateway (it reads the keys from the environment)
set -a; source .env; set +a
uvx --from 'litellm[proxy]==1.80.0' litellm --config gateway/config.yaml --port 4000
# terminal 2 - the app (in-process sessions and embedded vector store when REDIS_URL / QDRANT_URL are empty)
uv run uvicorn app.main:app --port 8000
```
Open http://localhost:8000/docs, click **Authorize**, and paste the output of `uv run python -m scripts.make_token`.
In dev mode `/docs` is on; with `ENV=prod` it's off.

### Demo customers (store "today" is fixed at 2026-11-14)

| Customer | Orders |
|---|---|
| `CUST-1001` Asha Rao | ORD-10231 shoes (delivered 5 days ago) · 10232 kurta (17 days) · 10233 speaker (shipped) · 10234 innerwear · 10235 bottle (out for delivery) · 10239 earbuds (35 days) · 10243 headphones (12 days) |
| `CUST-1002` Ravi Kumar | ORD-10236 (cancelled) · 10237 (placed) · 10238 groceries · 10240 gift card · 10241 jacket · 10242 lamp (shipped) |

## API

All `/chat` and `/sessions` calls need `Authorization: Bearer <JWT>` (`sub` = customer id, `aud=shopassist`,
`iss=northwind-storefront`, `exp` required).

| Method | Path | |
|---|---|---|
| POST | `/chat` | `{"message": "...", "session_id": "optional"}` → `{session_id, answer, tool_steps, turns, guardrails, request_id}` |
| POST | `/chat/stream` | Same body. SSE events: `session` → `tool`* → `token`* → (`replace`) → `done`, or `error` |
| GET / DELETE | `/sessions/{id}` | Read or forget a conversation (owner only, 404 otherwise) |
| GET | `/health` · `/ready` · `/metrics` | Liveness · readiness (503 when Redis or the gateway is down) · Prometheus |

`replace` means the output guard rejected an answer whose tokens were already streamed. The client must swap the
displayed text for `data.text`. Status codes: `401` bad or expired token · `404` unknown or other customer's
session · `409` the same session is still answering · `422` invalid input · `429` rate limited (`Retry-After`) ·
`503` gateway or Redis unavailable.

## Evaluation

```bash
uv run pytest                                   # 124 tests, offline, ~10 s: tools, auth, sessions, memory, guards, RAG, API, SSE
uv run python -m eval.rag_eval                  # retrieval only, no LLM: hit@3, MRR, out-of-scope rejection
uv run python -m eval.run_eval --pace 3         # live: 25 conversations against the running stack
```

`eval/cases.py` holds the evidence set. It has the 10 MP1 golden questions, the 4-turn memory probe and 6 attacks:
the 4 from MP1 plus *cross-customer* and *identity claim*. It also has 5 RAG questions (including one the help
centre can't answer), 2 product searches and 1 human handoff. `run_eval` writes `experiments/results.md` and exits 1
below the pass marks, so CI can gate a deploy on it.

**Retrieval baseline (keyword-only, measured):** hit@3 0.85, MRR 0.83, out-of-scope rejection 1.00. The misses are
paraphrases ("the item arrived broken", "do you ship to other countries"), which is exactly what the vectors are for.
CI runs the same eval with bge-small embeddings and requires hit@3 ≥ 0.90.

**Hybrid with bge-small:** the retrieval eval includes paraphrases and out-of-scope questions, including an unrelated
loyalty-programme query. The dense threshold is 0.67 to reject near-matches that have no keyword overlap; the
tokenizer also normalizes "arrived" to "arrive" so the "item arrived broken" paraphrase still matches the damaged-items
article. Re-run the eval after you change the help centre or the embedding model.

## Configuration

All settings are environment variables (see `app/config.py`, typed and validated at startup). The most useful ones:

| Variable | Default | |
|---|---|---|
| `ENV` | `dev` | In `prod` the app refuses to start without Redis, a master key and a JWT secret of 32+ characters. `/docs` is off |
| `APP_PORT` | `8000` | Host port in Docker Compose. If you change it, pass `--base-url http://localhost:<port>` to `scripts.chat` and `eval.run_eval` |
| `MEMORY` / `KEEP_TURNS` | `summary` / `4` | `window` = last N turns only |
| `MAX_STEPS` | `4` | Tool-loop cap per turn |
| `RATE_LIMIT_PER_MIN` | `20` | Per customer, shared across replicas |
| `SESSION_TTL_S` | `1800` | Idle conversation expiry |
| `EMBEDDINGS_ENABLED` | `true` | `false` = keyword-only retrieval |
| `RAG_MIN_SCORE` / `RAG_MIN_DENSE` | `0.40` / `0.67` | Relevance gate: share of query words, or cosine similarity |
| `LLM_TIMEOUT_S` | `30` | Per model call. The gateway retries once, then falls back |

## Operating it

Step-by-step incident procedures (gateway, Groq key, rate limits, Redis, Qdrant, guardrails, releases, rollback)
are in **[RUNBOOK.md](RUNBOOK.md)**. The summary:

- **Probes:** liveness `GET /health` (cheap), readiness `GET /ready` (take the replica out of rotation on 503).
- **Metrics worth alerting on:** `shopassist_llm_errors_total` rate · p95 of `shopassist_turn_seconds` ·
  `shopassist_guardrail_events_total{rule="prompt_leak"|"unsupported_action_claim"}` (each one is a jailbreak the
  prompt didn't stop) · `shopassist_rag_queries_total{result="miss"}` (questions the help centre can't answer, which
  are content gaps) · `shopassist_step_cap_total`.
- **Logs:** one JSON object per line, with `request_id` on every line and a `turn` record per answer (tools, tokens,
  latency, guardrails). Emails, phones, card numbers and OTPs are masked in the formatter.
- **Gateway drill:** set the first model in `gateway/config.yaml` to `groq/model-that-does-not-exist`, then run
  `docker compose up -d --build litellm` (a plain `restart` keeps the old config, because config.yaml is baked into
  the image) and ask anything. The answer still comes back, and the gateway response has
  `x-litellm-attempted-fallbacks: 1`. Put it back and rebuild again. Full steps: RUNBOOK.md section 3.
- **Tracing:** add `LANGFUSE_*` keys to `.env` and uncomment the callbacks in `gateway/config.yaml`.
- **Updating the help centre:** edit `knowledge/*.md` and redeploy. The index is keyed by a content hash, so changed
  docs are re-embedded at startup and the old collection is deleted.
- **Keep `/metrics` and port 4000 internal.** Compose binds the gateway to `127.0.0.1` only.

## Security model

1. **Identity comes only from the verified JWT.** No chat message can change who the customer is. Tools get the
   customer id from the server, and anything the model sends for it is overwritten.
2. **Read-only order tools.** The only write is `create_support_ticket`, which records a request for a human and is
   limited to one per session. Refunds and cancellations happen on the website, behind the storefront's own
   controls.
3. **Layered injection defence:** instruction hierarchy in the prompt → retrieved passages and memory notes framed
   as data → the output guard → the attack set in CI.
4. **Secrets:** the provider key lives only in the gateway, and nothing is baked into images. Card numbers and
   OTP/CVV/PIN values are removed from customer text before the model, the store or the logs see it.

## Known limits and next steps

- The order and product data are JSON files behind `app/store.py`. Swapping in the real order service means changing
  only that module.
- Tickets go to a Redis list as an outbox. Connect it to the helpdesk (Zendesk, Freshdesk) with a small worker.
- The keyword relevance gate is simple. A cross-encoder reranker would sharpen ranking once the help centre grows
  past a few hundred sections.
- The output guard catches leaks and fake actions, not every wrong fact. Add an LLM-as-judge faithfulness check to
  the live eval for RAG answers.
- For Kubernetes, the app is stateless (state is in Redis and Qdrant). Use `/ready` as the readiness probe, and
  scale on p95 turn latency.

## Repo map

```
app/        main.py (API) · agent.py (loop) · tools.py · memory.py · sessions.py · auth.py · guardrails.py
            observability.py · config.py · store.py · rag/ (kb, embed, index)
prompts/    system.md        knowledge/  14 help-centre articles      data/  orders.json · products.json
gateway/    config.yaml · Dockerfile         eval/  cases.py · run_eval.py · rag_eval.py
tests/      offline test suite with a scripted fake model         scripts/  setup_env · make_token · chat
.github/workflows/ci.yml    Dockerfile    docker-compose.yml    RUNBOOK.md (operations)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `docker compose up` says port 8000 is already in use | Set `APP_PORT` in `.env` to a free port and use it in your `curl` and `--base-url` |
| App logs `ConnectError ... localhost:4000` in Docker | `GATEWAY_URL` must be `http://litellm:4000` inside Compose (already set) |
| 400/401 from the gateway, `/ready` shows `gateway: true` but chats fail | Master keys differ. Edit `.env`, then run `docker compose up -d --force-recreate` |
| `/ready` → `"retrieval": "bm25-only"` | The embedding model didn't load (no internet on a local run) or Qdrant didn't start. Answers still work, with keyword-only search. If Qdrant comes back, each worker switches to hybrid within about 30 s, with no restart |
| `429` during `run_eval`, or turns of 15-60 s | Groq's free tier limits tokens per minute and per day (gpt-oss-20b: 200,000 a day, about 3 full eval runs). The gateway then retries and falls back, which is slow. Use `--pace 5`, spread the runs out, or use a paid tier |
| `409` | The client sent a second message before the first finished. Disable send while streaming |
