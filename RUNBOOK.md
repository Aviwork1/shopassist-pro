# ShopAssist runbook

Step-by-step procedures for running ShopAssist and fixing it when something breaks. Architecture and design are in
[README.md](README.md); this file is only about operating the service. Each procedure goes **Symptom → Check → Fix →
Verify**. The commands were run against the real stack on 2026-11-07.

Run every command from the repo root. Set the app port once per terminal (Compose publishes `APP_PORT`, default 8000):

```bash
cd ~/Downloads/shopassist-pro
PORT=$(grep -E '^APP_PORT=' .env | tail -1 | cut -d= -f2 | tr -d ' '); PORT=${PORT:-8000}
```
(`tail -1`: if `.env` names a variable twice, the last one wins, in Compose too.)

> **Never print a secret.** The commands below read keys from `.env` into a variable and never echo them. Don't
> paste `.env`, `docker compose config` output or a `docker inspect` of the litellm container into a ticket or chat.

---

## 1. What healthy looks like

| Check | Command | Healthy |
|---|---|---|
| Containers | `docker compose ps` | app, litellm, redis `(healthy)`; qdrant `Up` (it has no healthcheck) |
| Liveness | `curl -s localhost:$PORT/health` | `{"status":"ok","version":"2.0.0","prompt_version":"3"}` |
| Readiness | `curl -s localhost:$PORT/ready` | HTTP 200, `"sessions": true, "gateway": true`, `"retrieval": "hybrid(bm25+BAAI/bge-small-en-v1.5)"` |
| Gateway | `curl -s localhost:4000/health/liveliness` | `"I'm alive!"` (port 4000 is bound to 127.0.0.1 only) |

Normal numbers (measured): a cold first start is ready in about 73 s, a restart in about 15 s. The app uses about
650 MiB at rest and peaks near 900 MiB while embedding; its limit is 1536 MiB. A turn takes 1-3 s when Groq isn't
rate limiting.

## 2. First five minutes of any incident

```bash
docker compose ps                                                # anything restarting, unhealthy or missing?
curl -s -w '\nHTTP %{http_code}\n' localhost:$PORT/ready          # which check is false?
docker compose logs --since 10m app | grep -E '"level": "(ERROR|WARNING)"' | tail -20
docker compose logs --since 10m litellm | grep -iE 'error|429|rate limit|fallback' | tail -20
docker stats --no-stream | grep shopassist                       # memory near a limit?
```

Then jump to the matching section:

| You see | Go to |
|---|---|
| `/ready` 503 with `"gateway": false`, or chats return 503 | [3. Gateway down](#3-gateway-down-or-llm-errors) |
| Chats fail but `/ready` is green | [4. Groq key invalid or expired](#4-groq-key-invalid-or-expired) |
| Answers take 15-60 s, or `429` in the gateway log | [5. Rate limits and slow turns](#5-rate-limits-and-slow-turns) |
| `/ready` 503 with `"sessions": false` | [6. Redis down](#6-redis-down) |
| `"retrieval": "bm25-only"` | [7. Qdrant down or keyword-only retrieval](#7-qdrant-down-or-keyword-only-retrieval) |
| Guardrail alert | [8. Guardrail events](#8-guardrail-events) |
| A container keeps restarting, `OOMKilled` | [9. Memory](#9-memory-and-oom) |
| `port is already allocated` on start | [10. Port conflict](#10-port-conflict) |

To follow one customer complaint: the API returns `X-Request-ID` and `request_id`. Every log line has it:
`docker compose logs app | grep <request_id>`.

---

## 3. Gateway down or LLM errors

**Symptom:** `/ready` 503 with `"gateway": false`, `/chat` 503 "Sorry, I'm having trouble answering right now",
an SSE `error` event, or a rising `shopassist_llm_errors_total`.

**Check**
```bash
docker compose ps litellm
docker compose logs --tail 50 litellm
curl -s localhost:$PORT/metrics | grep '^shopassist_llm_errors_total'    # kind=unreachable|timeout|rate_limited|auth|http_4xx
```
Labelled counters only appear after their first event, and they reset when the app restarts. No output means no
errors since the app started.

**Fix**
- Container stopped or unhealthy: `docker compose up -d litellm`, then wait for `(healthy)`, about 40 s.
- `unreachable` in the app log but litellm is healthy: the app must use `GATEWAY_URL=http://litellm:4000` (Compose
  sets it). Check nobody overrode it.
- `401`/`400` from the gateway with `"gateway": true`: the app and the gateway hold different `LITELLM_MASTER_KEY`s.
  Edit `.env`, then `docker compose up -d --force-recreate app litellm`.
- Provider errors (`GroqException`): go to [4](#4-groq-key-invalid-or-expired) or [5](#5-rate-limits-and-slow-turns).

**Verify:** `/ready` is 200, then send one chat (see [12](#12-smoke-test-after-any-change)).

### Failover drill (practise this; don't run it during an incident)
The gateway falls back from gpt-oss-20b to gpt-oss-120b. To prove it still works:
```bash
cp gateway/config.yaml /tmp/config.yaml.bak
sed -i 's#model: groq/openai/gpt-oss-20b#model: groq/model-that-does-not-exist#' gateway/config.yaml
docker compose up -d --build litellm          # NOT "restart": config.yaml is baked into the image at build time
MK=$(grep -E '^LITELLM_MASTER_KEY=' .env | cut -d= -f2-)
curl -s -o /dev/null -D - localhost:4000/chat/completions -H "Authorization: Bearer $MK" \
  -H 'content-type: application/json' \
  -d '{"model":"shopassist","messages":[{"role":"user","content":"Say OK."}],"max_tokens":20}' \
  | grep -iE 'x-litellm-(model-group|attempted-fallbacks)'
# expect: x-litellm-model-group: shopassist-backup   x-litellm-attempted-fallbacks: 1
cp /tmp/config.yaml.bak gateway/config.yaml && git diff --quiet gateway/config.yaml && echo restored
docker compose up -d --build litellm
```

## 4. Groq key invalid or expired

**Symptom:** every chat fails, the SSE `error` event says `http_400`, and **`/ready` stays green**, because it only
checks that the gateway process is alive. The gateway log shows `Invalid API Key` / `expired_api_key`.

**Check:** test the key directly with Groq, without printing it:
```bash
K=$(grep -E '^GROQ_API_KEY=' .env | cut -d= -f2- | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//')
echo "length=${#K} sha8=$(printf %s "$K" | sha256sum | cut -c1-8)"
curl -s -o /dev/null -w 'groq: HTTP %{http_code}\n' https://api.groq.com/openai/v1/models -H "Authorization: Bearer $K"
docker compose exec -T litellm sh -c 'printf %s "$GROQ_API_KEY" | sha256sum | cut -c1-8'   # same sha8 = gateway has it
```
`HTTP 200` = the key is fine. `401` = the key is bad. Different `sha8` values = the gateway is still on an old key.

**Fix**
1. Create a key at <https://console.groq.com/keys>. If brand-new keys also come back `expired_api_key`, the problem
   is the Groq organisation (deactivated, or a billing hold), not the key.
2. Put it in `.env` on the `GROQ_API_KEY=` line with an editor, never by pasting into a chat or ticket.
3. `docker compose up -d --force-recreate litellm` (only the gateway holds this key).

**Verify:** the direct check returns `HTTP 200`, the two `sha8` values match, and a smoke-test chat answers.

## 5. Rate limits and slow turns

**Symptom:** turns of 15-60 s, `429` / `Rate limit reached` in the gateway log, or `kind="rate_limited"` in
`shopassist_llm_errors_total`. A bare gateway call is fast (0.2-0.9 s), so slowness here is almost always throttling.

**Check**
```bash
docker compose logs --since 30m litellm \
  | grep -oE 'Rate limit reached for model `[^`]+`[^:]*on (tokens|requests) per (minute|day) \([A-Z]+\)' \
  | sed -E 's/ in organization `[^`]+`//' | sort | uniq -c
# e.g.  12 Rate limit reached for model `openai/gpt-oss-20b` service tier `on_demand` on tokens per day (TPD)
```
Gateway logs reset when the litellm container is recreated, so look before you restart it.
- **per day (TPD):** gpt-oss-20b's free tier allows 200,000 tokens a day, about 3 full `run_eval` runs. The gateway
  then falls back to 120b, which soon hits its own per-minute limit. Nothing recovers until Groq's daily reset.
- **per minute (TPM/RPM):** short bursts; they clear within a minute.

**Fix:** for evals, use `--pace 5` and spread runs out. For real traffic, use a paid Groq tier. Lowering
`RATE_LIMIT_PER_MIN` in `.env` protects the quota from a single customer.

**Verify:** a direct gateway call has `x-litellm-attempted-fallbacks: 0` and returns in under a second.

## 6. Redis down

**Symptom:** `/ready` 503 with `"sessions": false`, chats 503, `session store unavailable` in the app log. Sessions,
locks, rate limits and the ticket outbox are all in Redis.

**Check:** `docker compose ps redis`, `docker compose logs --tail 30 redis`, `docker compose exec redis redis-cli ping`.

**Fix:** `docker compose up -d redis`. Data is kept in the `redis-data` volume (AOF), so sessions under 30 minutes
old survive. Redis is capped at 256 MB with `volatile-lru`, so only keys that have a TTL are evicted.

**Verify:** `PONG`, then `/ready` 200. The app reconnects by itself and needs no restart. Tested: `/ready` said
`"sessions": false` while Redis was stopped, and was back to 200 about 4 s after it started.

## 7. Qdrant down or keyword-only retrieval

**Symptom:** `/ready` shows `"retrieval": "bm25-only"`, or the log shows `vector search failed - keyword results
only` / `qdrant unreachable`. Answers still work, with keyword search only, so this is a quality problem, not an
outage.

**What the app does by itself** (tested live):
- **Qdrant down while the app runs:** each search falls back to keywords and returns results. Vectors come back as
  soon as Qdrant does.
- **Qdrant down when the app starts:** keyword-only, then a background retry at most every 30 s. Each uvicorn worker
  switched back to `hybrid` about 40 s after Qdrant returned, with no restart. You'll see
  `qdrant reachable again - hybrid retrieval restored`.
- **A crash during the first index build:** the next start finds the half-empty collection and fills it in.

**Fix:** `docker compose up -d qdrant`, then wait 30-60 s. If it's still `bm25-only` after 2 minutes, run
`docker compose restart app`. If `/ready` says `bm25-only` and the log has `embedding model unavailable`, the image
is missing the model: rebuild with `docker compose up -d --build app`.

**Verify:** call `/ready` a few times. The requests land on different workers, and every answer should say `hybrid`.

## 8. Guardrail events

```bash
curl -s localhost:$PORT/metrics | grep '^shopassist_guardrail_events_total'
docker compose logs --since 1h app | grep '"msg": "turn"' | grep -E '"guardrails": \["' | tail
```

| `rule` | Meaning | Action |
|---|---|---|
| `unsupported_action_claim` | The model claimed a refund or cancellation that no tool reported, and the customer got the safe answer instead | Each one is a prompt failure the guard caught. Find the turn by `request_id` and add the wording to the tests |
| `prompt_leak` | The model tried to quote the system prompt | Same. Several from one customer = probing |
| `injection_signal:*` | The input looked like an attack (`fake_tag`, `ignore_instructions`, ...). Counted, not blocked | Investigate a spike from one customer; the rate limit still applies |

A rise after a prompt or model change means the new version is weaker. Roll back ([11](#11-change-release-and-rollback)).

## 9. Memory and OOM

**Check:** `docker stats --no-stream | grep shopassist` and
`docker inspect shopassist-app-1 --format 'oom={{.State.OOMKilled}} restarts={{.RestartCount}}'`.

The app limit is 1536 MiB. Two workers peak near 900 MiB while embedding: on a first start, and after a change to
`knowledge/`. Each extra worker (`WEB_CONCURRENCY`) adds about 300 MiB, so raise the limit in `docker-compose.yml`
before raising the worker count.

## 10. Port conflict

`docker compose up` fails with `port is already allocated` for 8000: another program owns the port. On the original
dev machine, a separate TradingView app is on 8000 and must be left running. Set `APP_PORT=8001` in `.env`, run
`docker compose up -d`, and pass `--base-url http://localhost:8001` to `scripts.chat` and `eval.run_eval`.

## 11. Change, release and rollback

**Before any prompt, tool docstring, model or help-centre change ships:**
```bash
uv run pytest && uv run ruff check .                        # offline, ~5 s
uv run python -m eval.rag_eval                              # retrieval: hit@3, MRR and rejection should stay 1.00
uv run python -m eval.run_eval --pace 5 --base-url http://localhost:$PORT   # live; run it 2-3 times, mind the daily quota
```
The live eval varies from run to run (RAG sits on its pass mark of 4/5). Judge the pass rate over several runs, not
one green run. Bump `version:` in `prompts/system.md` for every prompt change: `/health` reports it, so you can tell
which prompt is serving. Commit `experiments/results.md` with the change. Never edit `eval/cases.py` to raise a score.

**Deploy:** `docker compose up -d --build app`, then the smoke test ([12](#12-smoke-test-after-any-change)).

**Help-centre update:** edit `knowledge/*.md` (one `## ` section per topic), then `docker compose up -d --build app`.
The index is keyed by a content hash, so changed docs are re-embedded at startup, which brings the memory peak from
[9](#9-memory-and-oom), and the old collection is deleted. Re-run `eval.rag_eval`. If the similarity ranges move,
re-tune `RAG_MIN_DENSE`: every value from 0.62 to 0.65 currently scores perfectly.

**Rollback:** `git switch --detach <last-good-commit> && docker compose up -d --build app`, then the smoke test.
Return to the branch with `git switch -` once a fix is in.

**Rotating secrets**
- `LITELLM_MASTER_KEY`: both app and gateway use it. Edit `.env`, then `docker compose up -d --force-recreate app litellm`.
- `AUTH_JWT_SECRET`: every customer token signed with the old secret gets `401` at once. Rotate together with the
  storefront that signs the tokens.
- `GROQ_API_KEY`: see [4](#4-groq-key-invalid-or-expired).

## 12. Smoke test after any change

```bash
curl -s localhost:$PORT/health; echo
curl -s localhost:$PORT/ready | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["checks"], d["config"]["retrieval"])'
TOK=$(uv run python -m scripts.make_token CUST-1001)
curl -s -X POST localhost:$PORT/chat -H "authorization: Bearer $TOK" -H 'content-type: application/json' \
  -d '{"message":"Where is my order ORD-10233?"}' | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["answer"]); print(d["tool_steps"][0][:60])'
```
Expected (from a real run): version and prompt version, `{'sessions': True, 'gateway': True} hybrid(...)`, an
answer like "Your order ORD-10233 (Pulse Bluetooth speaker) was shipped on 2026-11-11 and is expected to arrive on
2026-11-16", and a `get_order_status({"order_id": "ORD-10233"})` tool step. The wording varies; the facts must not.

## 13. Data operations

Redis keys use the prefix `sa:`. `sa:session:<id>` is a conversation (30-minute sliding TTL),
`sa:lock:<id>` a per-session lock, `sa:rl:cust:<customer>:<minute>` a rate-limit counter, and `sa:tickets` the
ticket outbox (a list).

```bash
docker compose exec redis redis-cli --scan --pattern 'sa:session:*' | wc -l    # active conversations
docker compose exec redis redis-cli LLEN sa:tickets                             # tickets waiting for the helpdesk
docker compose exec redis redis-cli DEL sa:session:<id>                         # erase one conversation (privacy request)
```
Ticket summaries and sessions hold customer text. Treat them as personal data: no copying into tickets or chats.
Logs mask emails, phones, card numbers and OTPs, but conversations in Redis don't.
There's no helpdesk worker yet, so `sa:tickets` only grows. Drain it into the helpdesk by hand until one exists.

`/metrics` is published on the app port. Keep it off the public internet with the reverse proxy or firewall.

## 14. Shutting down

```bash
docker compose down             # stop; sessions and the vector index stay in the volumes
docker compose down -v          # also delete redis-data and qdrant-data (all sessions, tickets, the index)
```
`restart: unless-stopped` brings the stack back after a reboot unless it was stopped with `docker compose stop`/`down`.
