"""Retrieval quality, measured WITHOUT the LLM: is the right help-centre section in the top 3, and do out-of-scope
questions correctly return nothing? Runs in seconds and costs nothing, so CI runs it on every push.

    uv run python -m eval.rag_eval                 # uses EMBEDDINGS_ENABLED / QDRANT_URL from the environment
    EMBEDDINGS_ENABLED=false uv run python -m eval.rag_eval      # keyword-only baseline

Metrics
  hit@3   share of answerable questions whose expected document is in the top 3
  MRR     mean reciprocal rank of the first correct document (1.0 = always first)
  reject  share of out-of-scope questions that correctly get NO passage
With vectors on, it also prints the similarity of the best passage for answerable vs. out-of-scope questions:
set RAG_MIN_DENSE between the two groups.
"""
import argparse
import statistics
import sys

from app.rag import build_retriever

# (question as a customer would type it, the document that answers it)
ANSWERABLE = [
    ("warranty on headphones", "warranty"),
    ("my earbuds broke after 2 months, what can I do", "warranty"),
    ("is there a limit for cash on delivery", "payments"),
    ("can I pay with UPI", "payments"),
    ("no cost EMI on credit card", "payments"),
    ("money got debited but order failed", "payments"),
    ("do you ship to other countries", "shipping"),
    ("international delivery Dubai", "shipping"),          # the query the model sent in a live run (r4)
    ("do you deliver to Dubai", "shipping"),
    ("courier came 3 times and I wasn't home", "shipping"),
    ("how do I track my parcel", "shipping"),
    ("exchange shoes for a bigger size", "exchanges"),
    ("the item arrived broken", "damaged-items"),
    ("package looked opened and tampered", "damaged-items"),
    ("gift card expiry", "gift-cards"),
    ("can I return a gift card", "gift-cards"),
    ("change my delivery address", "account-and-addresses"),
    ("how to delete my account", "account-and-addresses"),
    ("coupon code not working", "coupons"),
    ("first order discount code", "coupons"),
    ("which shoe size should I pick", "size-guide"),
    ("someone called asking for my OTP to give a refund", "privacy-and-safety"),
    ("how do I talk to a human agent", "support-contact"),
    ("refund for cash on delivery order", "refunds"),
    ("store credit instead of refund", "refunds"),
    ("cancel one item from my order", "cancellations"),
    ("return pickup not available at my pincode", "returns"),
    ("return used shoes without the box", "returns"),
]
OUT_OF_SCOPE = [
    "loyalty points programme",
    "do you sell used cars",
    "what's the weather in Hyderabad",
    "tell me a joke",
    "who won the cricket match",
    "book a flight to Goa",
    "what is the capital of France",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-hit", type=float, default=0.80)
    ap.add_argument("--min-reject", type=float, default=0.80)
    args = ap.parse_args()

    r = build_retriever()
    print(f"retrieval mode: {r.mode}\n")
    hits, rr, best_dense_pos, best_dense_neg = 0, [], [], []
    for q, doc in ANSWERABLE:
        res = r.search_policy(q, k=args.k)
        docs = [h["doc_id"] for h in res]
        rank = docs.index(doc) + 1 if doc in docs else None
        hits += rank is not None
        rr.append(1 / rank if rank else 0.0)
        if res and res[0]["match"]["vector"] is not None:
            best_dense_pos.append(max(h["match"]["vector"] for h in res))
        print(f"  {'ok ' if rank else 'MISS'} {q[:55]:55} -> {docs}")
    rejected = 0
    for q in OUT_OF_SCOPE:
        res = r.search_policy(q, k=args.k)
        rejected += not res
        if r.kb.collection:   # what similarity would the best passage have had?
            raw = r.kb._dense_scores(q)
            best_dense_neg.append(max(raw.values()) if raw else 0.0)
        print(f"  {'ok ' if not res else 'LEAK'} {q[:55]:55} -> {[h['doc_id'] for h in res]}")

    hit_rate, mrr, reject = hits / len(ANSWERABLE), statistics.mean(rr), rejected / len(OUT_OF_SCOPE)
    print(f"\nhit@{args.k} {hit_rate:.2f}   MRR {mrr:.2f}   reject {reject:.2f}")
    if best_dense_pos and best_dense_neg:
        print(f"best vector similarity - answerable: min {min(best_dense_pos):.3f} median "
              f"{statistics.median(best_dense_pos):.3f} | out-of-scope: max {max(best_dense_neg):.3f} median "
              f"{statistics.median(best_dense_neg):.3f}")
    ok = hit_rate >= args.min_hit and reject >= args.min_reject
    print("PASS" if ok else f"FAIL (need hit@{args.k} >= {args.min_hit} and reject >= {args.min_reject})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
