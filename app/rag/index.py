"""Hybrid retrieval: keyword (BM25) + vector (Qdrant), fused with Reciprocal Rank Fusion.

Why both?
- BM25 nails exact terms customers type: "COD", "EMI", "UPI", "gift card", a pincode, a product name.
- Vectors catch paraphrases: "my parcel came broken" -> "Damaged, defective or wrong items".
RRF combines the two RANKINGS (not their scores, which live on different scales): score = sum(1 / (60 + rank)).

Relevance gate - when should the KB say "I don't know"? A result is kept only if it is clearly related: enough of
the query's content words appear in it, OR its vector similarity is above a threshold. Everything else is dropped,
so the model gets NO passage rather than a wrong one. Calibrate the thresholds with eval/rag_eval.py.
"""
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from app.rag.embed import Embedder

log = logging.getLogger(__name__)

STOPWORDS = set("""a an the and or but if of to in on at for from by with about as is are was were be been being do does
did can could will would should may might must i me my we our you your it its this that these those there here what which
who whom when where why how much many any some all no not just so than too very have has had get got please tell know want
need like am im ive id thanks thank hi hello hey okay ok""".split())

RRF_K = 60


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 6 and w.endswith("ally"):        # internationally -> international, usually -> usual
            w = w[:-2]
        elif len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 5 and w.endswith("ed"):
            # Preserve the silent e in regular past tenses such as "arrived" -> "arrive".
            # This lets BM25 match common phrasing against article text like "item arrives damaged".
            w = w[:-1] if w[:-2].endswith("v") else w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@dataclass
class Hit:
    idx: int                   # position in the indexed list
    score: float               # fused RRF score (for ranking)
    keyword_coverage: float    # share of the query's content words found in the doc (0..1)
    dense: float | None        # cosine similarity, if vectors are on
    extras: dict = field(default_factory=dict)


class HybridIndex:
    def __init__(self, name: str, texts: list[str], ids: list[str], embedder: Embedder | None = None,
                 qdrant=None, min_coverage: float = 0.4, min_dense: float = 0.6):
        if len(texts) != len(ids) or not texts:
            raise ValueError("HybridIndex needs a non-empty list of texts with one id each")
        self.name = name
        self.ids = ids
        self.min_coverage = min_coverage
        self.min_dense = min_dense
        self._tokens = [set(tokenize(t)) for t in texts]
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.embedder = embedder
        self.qdrant = qdrant
        self.collection = None
        if embedder is not None and qdrant is not None:
            self.collection = self._ensure_collection(texts)

    @property
    def mode(self) -> str:
        return f"hybrid(bm25+{self.embedder.name})" if self.collection else "bm25-only"

    # --- vector side -------------------------------------------------------------------------------------------
    def _ensure_collection(self, texts: list[str]) -> str:
        """One collection per (content, model) version. Changed docs -> new hash -> re-indexed automatically;
        an unchanged KB on a restart (or a second replica) reuses the existing collection. A collection with missing
        points (a process died while indexing) is filled in; point ids are deterministic, so this is safe to repeat."""
        from qdrant_client import models

        digest = hashlib.sha256(("\x1e".join(self.ids + texts) + self.embedder.name).encode()).hexdigest()[:12]
        coll = f"{self.name}-{digest}"
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if coll not in existing:
            try:
                self.qdrant.create_collection(coll, vectors_config=models.VectorParams(
                    size=self.embedder.dim, distance=models.Distance.COSINE))
            except Exception:  # noqa: BLE001 - another replica may have created it a moment ago
                if not self.qdrant.collection_exists(coll):
                    raise
        if self.qdrant.count(coll, exact=True).count < len(texts):
            vectors = self.embedder.embed_documents(texts)
            self.qdrant.upsert(coll, points=[
                models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{coll}/{i}")), vector=v,
                                   payload={"idx": n, "id": i})
                for n, (i, v) in enumerate(zip(self.ids, vectors, strict=True))])
            log.info("indexed collection", extra={"collection": coll, "points": len(texts)})
        for old in existing:   # tidy up older versions of this index
            if old.startswith(f"{self.name}-") and old != coll:
                try:
                    self.qdrant.delete_collection(old)
                except Exception:  # noqa: BLE001
                    log.warning("could not delete old collection", extra={"collection": old})
        return coll

    def _dense_scores(self, query: str) -> dict[int, float]:
        if not self.collection:
            return {}
        try:
            res = self.qdrant.query_points(self.collection, query=self.embedder.embed_query(query),
                                           limit=len(self.ids), with_payload=True)
        except Exception as e:  # noqa: BLE001 - Qdrant down mid-run: answer from keywords, don't fail the tool
            log.warning("vector search failed - keyword results only", extra={"index": self.name, "error": repr(e)[:200]})
            return {}
        return {p.payload["idx"]: float(p.score) for p in res.points}

    # --- search ------------------------------------------------------------------------------------------------
    def search(self, query: str, k: int = 3, allowed: set[int] | None = None) -> list[Hit]:
        """Top-k relevant results, best first. `allowed` restricts to a pre-filtered subset (e.g. price <= X)."""
        q_tokens = set(tokenize(query))
        candidates = range(len(self.ids)) if allowed is None else sorted(allowed)
        bm25 = self._bm25.get_scores(list(q_tokens)) if q_tokens else [0.0] * len(self.ids)
        dense = self._dense_scores(query)

        def ranks(score_of) -> dict[int, int]:
            ordered = sorted((i for i in candidates if score_of(i) > 0), key=score_of, reverse=True)
            return {i: r for r, i in enumerate(ordered, start=1)}

        bm25_rank = ranks(lambda i: bm25[i])
        dense_rank = ranks(lambda i: dense.get(i, 0.0)) if dense else {}

        hits = []
        for i in candidates:
            coverage = len(q_tokens & self._tokens[i]) / len(q_tokens) if q_tokens else 0.0
            d = dense.get(i) if dense else None
            relevant = coverage >= self.min_coverage or (d is not None and d >= self.min_dense)
            if not relevant:
                continue
            rrf = sum(1 / (RRF_K + r[i]) for r in (bm25_rank, dense_rank) if i in r)
            hits.append(Hit(idx=i, score=rrf, keyword_coverage=round(coverage, 2),
                            dense=round(d, 3) if d is not None else None))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
