"""Retrieval facade used by the tools: policy search over the knowledge base, and product search over the catalog.

Built once per process (lazily, on first use or at startup). If the embedding model can't load - no internet on a
laptop, a broken cache - retrieval degrades to keyword-only instead of failing, and /ready reports the mode.
"""
import logging
import threading
import time
from dataclasses import dataclass

from app.config import get_settings
from app.rag.embed import Embedder, FastEmbedder
from app.rag.index import HybridIndex
from app.rag.kb import Chunk, load_chunks
from app.store import get_store

log = logging.getLogger(__name__)


@dataclass
class Retriever:
    chunks: list[Chunk]
    kb: HybridIndex
    products: list[dict]
    catalog: HybridIndex
    degraded: bool = False                  # vectors wanted, but Qdrant was unreachable: get_retriever retries
    embedder: Embedder | None = None        # kept for the retry, so the model isn't loaded twice

    def search_policy(self, query: str, k: int) -> list[dict]:
        out = []
        for h in self.kb.search(query, k=k):
            c = self.chunks[h.idx]
            out.append({"source": c.source, "doc_id": c.doc_id, "text": c.text,
                        "match": {"keywords": h.keyword_coverage, "vector": h.dense}})
        return out

    def search_products(self, query: str, k: int, category: str | None = None, max_price: int | None = None,
                        size: str | None = None, in_stock_only: bool = True) -> list[dict]:
        def ok(p: dict) -> bool:
            return ((category is None or p["category"] == category)
                    and (max_price is None or p["price"] <= max_price)
                    and (size is None or size.lower() in (s.lower() for s in p["sizes"]))
                    and (not in_stock_only or p["in_stock"]))

        allowed = {i for i, p in enumerate(self.products) if ok(p)}
        if not allowed:
            return []
        if query.strip():
            idxs = [h.idx for h in self.catalog.search(query, k=k, allowed=allowed)]
        else:   # filters only ("anything under Rs 1000 in bags") -> best rated first
            idxs = sorted(allowed, key=lambda i: -self.products[i]["rating"])[:k]
        keys = ("sku", "name", "category", "price", "sizes", "colors", "in_stock", "rating")
        return [{key: self.products[i][key] for key in keys} for i in idxs]

    @property
    def mode(self) -> str:
        return self.kb.mode


def product_text(p: dict) -> str:
    return f"{p['name']}. {p['category'].replace('_', ' ')}. {p['description']} Colours: {', '.join(p['colors'])}."


def connect_qdrant(url: str, attempts: int = 10, wait_s: float = 2.0):
    """Embedded Qdrant when no URL is set. With a server, wait for it at startup (containers start in any order);
    if it never answers, return None and the app runs keyword-only rather than not at all."""
    from qdrant_client import QdrantClient

    if not url:
        return QdrantClient(location=":memory:")
    client = QdrantClient(url=url, timeout=10)
    for i in range(attempts):
        try:
            client.get_collections()
            return client
        except Exception as e:  # noqa: BLE001
            log.warning("qdrant not reachable yet", extra={"attempt": i + 1, "error": repr(e)[:200]})
            time.sleep(wait_s)
    log.error("qdrant unreachable - keyword-only retrieval")
    return None


def build_retriever(embedder: Embedder | None = None, qdrant=None, connect_attempts: int = 10) -> Retriever:
    s = get_settings()
    if embedder is None and s.embeddings_enabled:
        try:
            embedder = FastEmbedder(s.embedding_model)
        except Exception as e:  # noqa: BLE001 - degrade, don't die
            log.warning("embedding model unavailable - keyword-only retrieval", extra={"error": repr(e)[:300]})
    degraded = False
    if embedder is not None and qdrant is None:
        qdrant = connect_qdrant(s.qdrant_url, attempts=connect_attempts)
        degraded = qdrant is None

    chunks = load_chunks(s.knowledge_dir)
    products = get_store().products
    vec = None if degraded else embedder
    kb = HybridIndex("kb", [c.search_text for c in chunks], [c.id for c in chunks], vec, qdrant,
                     min_coverage=s.rag_min_score, min_dense=s.rag_min_dense)
    catalog = HybridIndex("catalog", [product_text(p) for p in products], [p["sku"] for p in products],
                          vec, qdrant, min_coverage=0.25, min_dense=s.rag_min_dense)
    log.info("retriever ready", extra={"mode": kb.mode, "chunks": len(chunks), "products": len(products)})
    return Retriever(chunks=chunks, kb=kb, products=products, catalog=catalog, degraded=degraded,
                     embedder=embedder)


_retriever: Retriever | None = None
_lock = threading.Lock()
RETRY_S = 30.0                    # while degraded, retry Qdrant at most this often (in the background)
_last_try = 0.0
_rebuilding = False


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        with _lock:
            if _retriever is None:
                _retriever = build_retriever()
    elif _retriever.degraded:
        _maybe_recover()
    return _retriever


def _maybe_recover() -> None:
    """Called on every retrieval and /ready while degraded; starts at most one retry per RETRY_S, off-request."""
    global _last_try, _rebuilding
    with _lock:
        now = time.monotonic()
        if _rebuilding or now - _last_try < RETRY_S:
            return
        _rebuilding, _last_try = True, now
    threading.Thread(target=_recover, name="qdrant-recover", daemon=True).start()


def _recover() -> None:
    global _retriever, _rebuilding
    try:
        old = _retriever
        if old is None or not old.degraded:
            return
        new = build_retriever(embedder=old.embedder, connect_attempts=1)
        if not new.degraded:
            _retriever = new
            log.info("qdrant reachable again - hybrid retrieval restored", extra={"mode": new.mode})
    except Exception as e:  # noqa: BLE001 - keep serving keyword-only, try again later
        log.warning("qdrant recovery failed", extra={"error": repr(e)[:200]})
    finally:
        _rebuilding = False


def set_retriever(r: Retriever | None) -> None:
    """Tests swap in a retriever built with a fake embedder."""
    global _retriever
    _retriever = r
