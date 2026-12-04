"""Conversation state: sessions, per-session locks, support tickets and rate-limit counters.

Two backends with the same interface:
- RedisStore: production. Survives restarts, shared by every replica, idle sessions expire (TTL).
- MemoryStore: dev and tests only. One process, lost on restart. The app refuses to start with it when ENV=prod.

Sessions are OWNED: a session id is created by the server, and only the customer who created it can read, continue
or delete it. Someone who learns another customer's session id gets "not found".
"""
import json
import secrets
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from app.config import get_settings

PREFIX = "sa:"


class SessionBusy(Exception):
    """Another request for the same session is still running."""


@dataclass
class Session:
    id: str
    customer_id: str
    messages: list[BaseMessage] = field(default_factory=list)
    summary: str = ""                 # running summary of turns that fell out of the window (memory=summary)
    created_at: float = field(default_factory=time.time)
    turns: int = 0                    # turns answered in this conversation (stored history may hold fewer)

    def to_json(self) -> str:
        return json.dumps({"id": self.id, "customer_id": self.customer_id, "summary": self.summary,
                           "created_at": self.created_at, "turns": self.turns,
                           "messages": messages_to_dict(self.messages)})

    @classmethod
    def from_json(cls, raw: str | bytes) -> "Session":
        d = json.loads(raw)
        return cls(id=d["id"], customer_id=d["customer_id"], summary=d.get("summary", ""),
                   created_at=d.get("created_at", 0.0), turns=d.get("turns", len(d["messages"]) // 2),
                   messages=messages_from_dict(d["messages"]))


def new_session_id() -> str:
    return secrets.token_urlsafe(24)


def new_ticket_id() -> str:
    return "TKT-" + uuid.uuid4().hex[:8].upper()


class MemoryStore:
    backend = "memory"

    def __init__(self, ttl_s: int):
        self.ttl_s = ttl_s
        self._data: dict[str, tuple[float, str]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._counters: dict[str, tuple[float, int]] = {}
        self.tickets: list[dict] = []
        self._mu = threading.Lock()

    def ping(self) -> bool:
        return True

    def save(self, s: Session) -> None:
        with self._mu:
            self._data[s.id] = (time.time() + self.ttl_s, s.to_json())

    def get(self, session_id: str, customer_id: str) -> Session | None:
        with self._mu:
            item = self._data.get(session_id)
            if item is None or item[0] < time.time():
                self._data.pop(session_id, None)
                return None
        s = Session.from_json(item[1])
        return s if s.customer_id == customer_id else None

    def delete(self, session_id: str, customer_id: str) -> bool:
        if self.get(session_id, customer_id) is None:
            return False
        with self._mu:
            self._data.pop(session_id, None)
        return True

    @contextmanager
    def lock(self, session_id: str, wait_s: float = 10.0):
        with self._mu:
            lk = self._locks.setdefault(session_id, threading.Lock())
        if not lk.acquire(timeout=wait_s):
            raise SessionBusy(session_id)
        try:
            yield
        finally:
            lk.release()

    def incr_window(self, key: str, window_s: int) -> tuple[int, int]:
        """Fixed-window counter. Returns (count in this window, seconds until it resets)."""
        now = time.time()
        bucket = int(now // window_s)
        k = f"{key}:{bucket}"
        with self._mu:
            _, n = self._counters.get(k, (0.0, 0))
            self._counters[k] = (now, n + 1)
            for old in [x for x, (t, _) in self._counters.items() if t < now - 2 * window_s]:
                self._counters.pop(old, None)
        return n + 1, int((bucket + 1) * window_s - now) + 1

    def create_ticket(self, session_id: str, customer_id: str, summary: str, order_id: str | None,
                      limit: int) -> str | None:
        with self._mu:
            if sum(t["session_id"] == session_id for t in self.tickets) >= limit:
                return None
            tid = new_ticket_id()
            self.tickets.append({"ticket_id": tid, "session_id": session_id, "customer_id": customer_id,
                                 "summary": summary, "order_id": order_id, "created_at": time.time()})
        return tid


class RedisStore:
    backend = "redis"

    def __init__(self, client, ttl_s: int):
        self.r = client
        self.ttl_s = ttl_s

    def ping(self) -> bool:
        try:
            return bool(self.r.ping())
        except Exception:  # noqa: BLE001
            return False

    def save(self, s: Session) -> None:
        self.r.set(f"{PREFIX}session:{s.id}", s.to_json(), ex=self.ttl_s)   # every save slides the TTL

    def get(self, session_id: str, customer_id: str) -> Session | None:
        raw = self.r.get(f"{PREFIX}session:{session_id}")
        if raw is None:
            return None
        s = Session.from_json(raw)
        return s if s.customer_id == customer_id else None

    def delete(self, session_id: str, customer_id: str) -> bool:
        if self.get(session_id, customer_id) is None:
            return False
        return bool(self.r.delete(f"{PREFIX}session:{session_id}"))

    @contextmanager
    def lock(self, session_id: str, wait_s: float = 10.0):
        # thread_local=False: a streaming response may release the lock from a different worker thread.
        lk = self.r.lock(f"{PREFIX}lock:{session_id}", timeout=120, blocking_timeout=wait_s, thread_local=False)
        if not lk.acquire():
            raise SessionBusy(session_id)
        try:
            yield
        finally:
            try:
                lk.release()
            except Exception:  # noqa: BLE001, S110 - expired already; nothing to release
                pass

    def incr_window(self, key: str, window_s: int) -> tuple[int, int]:
        now = time.time()
        bucket = int(now // window_s)
        k = f"{PREFIX}rl:{key}:{bucket}"
        pipe = self.r.pipeline()
        pipe.incr(k)
        pipe.expire(k, window_s * 2)
        n, _ = pipe.execute()
        return int(n), int((bucket + 1) * window_s - now) + 1

    def create_ticket(self, session_id: str, customer_id: str, summary: str, order_id: str | None,
                      limit: int) -> str | None:
        counter = f"{PREFIX}tickets:session:{session_id}"
        if self.r.incr(counter) > limit:
            self.r.decr(counter)
            return None
        self.r.expire(counter, self.ttl_s * 4)
        tid = new_ticket_id()
        # In a real deployment this is a call to the helpdesk (Zendesk, Freshdesk...). Redis is the outbox.
        self.r.rpush(f"{PREFIX}tickets", json.dumps({"ticket_id": tid, "session_id": session_id,
                                                     "customer_id": customer_id, "summary": summary,
                                                     "order_id": order_id, "created_at": time.time()}))
        return tid


_store: MemoryStore | RedisStore | None = None
_mu = threading.Lock()


def make_store():
    s = get_settings()
    if s.redis_url:
        import redis
        client = redis.Redis.from_url(s.redis_url, socket_timeout=3, socket_connect_timeout=3,
                                      health_check_interval=30, retry_on_timeout=True)
        return RedisStore(client, s.session_ttl_s)
    return MemoryStore(s.session_ttl_s)


def get_session_store():
    global _store
    if _store is None:
        with _mu:
            if _store is None:
                _store = make_store()
    return _store


def set_session_store(store) -> None:
    global _store
    _store = store
