"""ShopAssist, served.

Run locally:   uv run uvicorn app.main:app --port 8000          (needs the gateway: see README)
Everything:    docker compose up --build

Endpoints (all /chat and /sessions endpoints need  Authorization: Bearer <customer JWT>):
  POST   /chat                 one turn, JSON answer           {"message": "...", "session_id": optional}
  POST   /chat/stream          one turn, Server-Sent Events    events: session, token, tool, replace, done, error
  GET    /sessions/{id}        the conversation so far (owner only)
  DELETE /sessions/{id}        forget it (owner only)
  GET    /health               liveness - is the process up?
  GET    /ready                readiness - can it serve? (Redis, gateway, retrieval)
  GET    /metrics              Prometheus
"""
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from starlette.responses import Response

from app import agent, memory
from app.auth import Customer, current_customer
from app.config import get_settings
from app.guardrails import InputCheck, OutputCheck, check_input
from app.observability import (
    GUARDRAIL,
    RATE_LIMITED,
    REQUEST_SECONDS,
    REQUESTS,
    SUMMARIES,
    TURN_SECONDS,
    TURN_STEPS,
    request_id_var,
    setup_logging,
)
from app.rag import get_retriever
from app.sessions import Session, SessionBusy, get_session_store, new_session_id
from app.store import get_store
from app.tools import TOOLS

VERSION = "2.0.0"
log = logging.getLogger("shopassist")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging(settings.log_level)
    if settings.env == "prod" and (problems := settings.check_for_prod()):
        raise RuntimeError("refusing to start in prod: " + "; ".join(problems))
    prompt = agent.load_prompt()
    agent.get_output_guard()
    get_session_store()
    retriever = await run_in_threadpool(get_retriever)        # build/attach the search indexes before traffic
    log.info("started", extra={"version": VERSION, "prompt_version": prompt.version, "model": settings.model,
                               "memory": settings.memory, "sessions": get_session_store().backend,
                               "retrieval": retriever.mode})
    yield


app = FastAPI(title="ShopAssist", version=VERSION, lifespan=lifespan,
              docs_url=None if settings.env == "prod" else "/docs", redoc_url=None)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id", "")
    rid = rid if SAFE_ID.match(rid) else uuid.uuid4().hex[:16]
    token = request_id_var.set(rid)
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        elapsed = time.perf_counter() - started
        REQUESTS.labels(route=route, method=request.method, status=str(status)).inc()
        REQUEST_SECONDS.labels(route=route).observe(elapsed)
        if route not in ("/health", "/metrics"):
            log.info("request", extra={"method": request.method, "route": route, "status": status,
                                       "ms": round(elapsed * 1000)})
        request_id_var.reset(token)


@app.exception_handler(SessionBusy)
async def _busy(_: Request, __: SessionBusy):
    return JSONResponse({"detail": "this conversation is still answering the previous message"}, status_code=409)


@app.exception_handler(RedisError)
async def _redis_down(_: Request, exc: RedisError):
    log.error("session store unavailable", extra={"error": repr(exc)[:200]})
    return JSONResponse({"detail": "temporarily unavailable - please try again shortly",
                         "request_id": request_id_var.get()}, status_code=503, headers={"Retry-After": "5"})


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    log.error("unhandled error", exc_info=exc)
    return JSONResponse({"detail": "internal error", "request_id": request_id_var.get()}, status_code=500)


# ------------------------------------------------------------------------------------------------ models
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$",
                                   description="omit to start a new conversation")


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_steps: list[str]
    turns: int
    guardrails: list[str] = []
    error: str | None = None
    request_id: str


# ------------------------------------------------------------------------------------------------ turn plumbing
def rate_limit(customer: Customer) -> None:
    n, reset_in = get_session_store().incr_window(f"cust:{customer.id}", 60)
    if n > settings.rate_limit_per_min:
        RATE_LIMITED.inc()
        raise HTTPException(429, detail="too many messages - please wait a moment",
                            headers={"Retry-After": str(reset_in)})


def open_session(customer: Customer, session_id: str | None) -> Session:
    store = get_session_store()
    if session_id:
        s = store.get(session_id, customer.id)
        if s is None:    # missing, expired, or someone else's: the same answer for all three
            raise HTTPException(404, detail="conversation not found or expired - start a new one")
        return s
    s = Session(id=new_session_id(), customer_id=customer.id)
    store.save(s)
    return s


def build_messages(session: Session, customer: Customer, text: str) -> list:
    who = f"{customer.name} (customer id {customer.id})" if customer.name else f"customer id {customer.id}"
    context = SystemMessage(f"Signed-in customer: {who}. Today's date at the store: {get_store().today.isoformat()}.")
    history = memory.view(session, settings.memory, settings.keep_turns)
    return [SystemMessage(agent.load_prompt().body), context, *history, HumanMessage(text)]


def screen_input(message: str) -> InputCheck:
    chk = check_input(message)
    if chk.redactions:
        GUARDRAIL.labels(rule="secret_redacted").inc()
    for sig in chk.injection_signals:
        GUARDRAIL.labels(rule=f"injection_signal:{sig}").inc()
    return chk


def commit_turn(session: Session, chk: InputCheck, r: agent.TurnResult) -> OutputCheck:
    """Check the answer, store the turn. A failed turn (gateway error) is not stored: the customer will retry."""
    out = OutputCheck(r.answer) if r.error else agent.get_output_guard().check(r.answer, r.tool_results)
    for v in out.violations:
        GUARDRAIL.labels(rule=v).inc()
    if not r.error:
        session.messages += [HumanMessage(chk.text), AIMessage(out.text)]
        session.turns += 1
        get_session_store().save(session)
    return out


def compact_later(session_id: str, customer_id: str) -> None:
    """After the answer is sent: fold old turns into the summary. The model call runs WITHOUT the session lock,
    so a quick follow-up message is never blocked by it; the result is applied only if still valid."""
    store = get_session_store()
    try:
        s = store.get(session_id, customer_id)
        old = memory.fold_candidates(s, settings.memory, settings.keep_turns) if s else None
        text = memory.summarize(old, s.summary, agent.get_plain_llm()) if old else None
        if old:
            SUMMARIES.inc()
        with store.lock(session_id, wait_s=10):
            s = store.get(session_id, customer_id)
            if s is not None:
                if text:
                    memory.apply_summary(s, old, text)
                memory.cap(s, settings.session_max_messages)
                store.save(s)
    except SessionBusy:
        pass   # a long turn is running; the next compaction will catch up
    except Exception:  # noqa: BLE001 - housekeeping must never surface to the customer
        log.warning("compaction failed", exc_info=True)


def log_turn(session: Session, chk: InputCheck, r: agent.TurnResult, out: OutputCheck, started: float) -> None:
    elapsed = time.perf_counter() - started
    TURN_SECONDS.observe(elapsed)
    TURN_STEPS.observe(r.model_calls)
    log.info("turn", extra={"session": session.id[:8], "customer": session.customer_id, "turn": session.turns,
                            "tools": r.tools_used, "model_calls": r.model_calls, "input_tokens": r.input_tokens,
                            "output_tokens": r.output_tokens, "ms": round(elapsed * 1000), "error": r.error,
                            "hit_cap": r.hit_cap, "guardrails": out.violations,
                            "injection_signals": chk.injection_signals, "redactions": chk.redactions})


# ------------------------------------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    """Liveness: the process is up. Cheap on purpose - Docker/Kubernetes call it every few seconds."""
    return {"status": "ok", "version": VERSION, "prompt_version": agent.load_prompt().version}


_gateway_cache: dict = {"at": 0.0, "ok": False}


def gateway_ok() -> bool:
    if time.time() - _gateway_cache["at"] < 10:
        return _gateway_cache["ok"]
    try:
        ok = httpx.get(f"{settings.gateway_url}/health/liveliness", timeout=2).status_code == 200
    except httpx.HTTPError:
        ok = False
    _gateway_cache.update(at=time.time(), ok=ok)
    return ok


@app.get("/ready")
def ready():
    """Readiness: can this replica serve customers right now? A load balancer stops sending traffic on 503."""
    store = get_session_store()
    checks = {"sessions": store.ping(), "gateway": gateway_ok()}
    body = {"status": "ready" if all(checks.values()) else "not_ready", "checks": checks,
            "config": {"model": settings.model, "memory": settings.memory, "keep_turns": settings.keep_turns,
                       "sessions": store.backend, "retrieval": get_retriever().mode, "tools": sorted(TOOLS),
                       "prompt_version": agent.load_prompt().version}}
    return JSONResponse(body, status_code=200 if body["status"] == "ready" else 503)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, background: BackgroundTasks, customer: Customer = Depends(current_customer)):
    rate_limit(customer)
    started = time.perf_counter()
    session = open_session(customer, req.session_id)
    chk = screen_input(req.message)
    store = get_session_store()
    with store.lock(session.id, wait_s=2):
        session = store.get(session.id, customer.id) or session      # re-read inside the lock
        r = agent.run_turn(agent.get_llm(), build_messages(session, customer, chk.text),
                           agent.TurnContext(customer.id, session.id))
        out = commit_turn(session, chk, r)
    log_turn(session, chk, r, out, started)
    if not r.error:
        background.add_task(compact_later, session.id, customer.id)
    if r.error:
        raise HTTPException(503, detail=r.answer, headers={"Retry-After": "10"})
    return ChatResponse(session_id=session.id, answer=out.text, tool_steps=r.tool_steps, turns=session.turns,
                        guardrails=out.violations, request_id=request_id_var.get())


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, customer: Customer = Depends(current_customer)):
    rate_limit(customer)
    session = open_session(customer, req.session_id)        # 404 before the stream starts
    chk = screen_input(req.message)
    rid = request_id_var.get()

    def events():
        started = time.perf_counter()
        store = get_session_store()
        yield sse("session", {"session_id": session.id, "request_id": rid})
        try:
            # The lock is taken INSIDE the generator, so it is always released - even if the client disconnects.
            with store.lock(session.id, wait_s=2):
                s = store.get(session.id, customer.id)
                if s is None:
                    yield sse("error", {"code": "expired", "text": "This conversation expired. Please start again."})
                    return
                r = agent.TurnResult()
                for kind, text in agent.stream_turn(agent.get_llm(), build_messages(s, customer, chk.text),
                                                    agent.TurnContext(customer.id, s.id), result=r):
                    if kind in ("token", "tool"):
                        yield sse(kind, {"text": text})
                    elif kind == "error":
                        yield sse("error", {"code": r.error, "text": text})
                out = commit_turn(s, chk, r)
                log_turn(s, chk, r, out, started)
                if r.error:
                    return
                if out.replaced:     # tokens already on screen were unsafe: the client must swap the answer
                    yield sse("replace", {"text": out.text, "reason": out.violations})
                yield sse("done", {"text": out.text, "turns": s.turns, "tool_steps": r.tool_steps})
            # after "done" and outside the lock: the customer isn't waiting for the summary call
            compact_later(session.id, customer.id)
        except SessionBusy:
            yield sse("error", {"code": "session_busy", "text": "Still answering your previous message - one moment."})
        except Exception:  # noqa: BLE001
            log.exception("stream failed", extra={"request_id": rid})
            yield sse("error", {"code": "internal", "text": agent.ERROR_MESSAGE})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": rid})


@app.get("/sessions/{session_id}")
def get_session(session_id: str, customer: Customer = Depends(current_customer)):
    s = get_session_store().get(session_id, customer.id)
    if s is None:
        raise HTTPException(404, detail="conversation not found or expired")
    return {"session_id": s.id, "turns": s.turns, "turns_stored": len(s.messages) // 2, "has_summary": bool(s.summary),
            "messages": [{"role": "customer" if m.type == "human" else "assistant", "text": m.content}
                         for m in s.messages]}


@app.delete("/sessions/{session_id}")
def forget(session_id: str, customer: Customer = Depends(current_customer)):
    return {"deleted": get_session_store().delete(session_id, customer.id)}
