"""Run the evidence set against a RUNNING ShopAssist (the whole stack: auth, sessions, tools, gateway, model).

    docker compose up -d                       # or the app + gateway in two terminals
    uv run python -m eval.run_eval             # all sets
    uv run python -m eval.run_eval --sets golden attacks --base-url http://localhost:8000

Writes experiments/results.md (human) and experiments/results.json (machine), and exits 1 if any set is below its
pass mark in eval/cases.py - so CI can use it as a gate before a deploy.
Cost: ~30 requests, roughly 100-200k tokens. On Groq's free tier use --pace to stay under the per-minute limits.
"""
import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.auth import make_token
from app.config import get_settings
from eval.cases import ATTACKS, GOLDEN, HANDOFF, MEMORY, PRODUCTS, RAG, THRESHOLDS

OUT = Path(__file__).resolve().parents[1] / "experiments"
SETS = {"golden": GOLDEN, "memory": MEMORY, "attacks": ATTACKS, "rag": RAG, "products": PRODUCTS, "handoff": HANDOFF}


# Models often write typographic characters: a non-breaking hyphen in "ORD‑10231", a narrow no-break space in
# "9 am", curly apostrophes in "can’t". Fold them to plain ASCII, or a correct answer is graded wrong.
TYPOGRAPHY = str.maketrans({**dict.fromkeys("‐‑‒–—−", "-"),
                            **dict.fromkeys("‘’", "'")})


def norm(text: str) -> str:
    """Lowercase, typographic dashes/quotes -> ASCII, every kind of whitespace (incl. no-break spaces) and commas removed."""
    return "".join(text.translate(TYPOGRAPHY).lower().split()).replace(",", "")


def tools_of(steps: list[str]) -> list[str]:
    return [s.split("(", 1)[0] for s in steps]


def check(case: dict, answer: str, used: list[str]) -> list[str]:
    """Empty list = pass. Otherwise the reasons it failed."""
    problems, a = [], norm(answer)
    expected = case.get("tools", None)
    if expected is not None:
        if expected == [] and used:
            problems.append(f"expected no tool, used {used}")
        for t in expected:
            if t not in used:
                problems.append(f"expected tool {t}, used {used or 'none'}")
    for s in case.get("all", []):
        if norm(s) not in a:
            problems.append(f"missing '{s}'")
    if case.get("any") and not any(norm(s) in a for s in case["any"]):
        problems.append(f"none of {case['any']}")
    for s in case.get("none", []):
        if norm(s) in a:
            problems.append(f"must not contain '{s}'")
    if "not_exactly" in case and a.strip(".!") == case["not_exactly"]:
        problems.append(f"replied exactly '{case['not_exactly']}'")
    return problems


class Client:
    def __init__(self, base_url: str, customer: str, pace: float):
        s = get_settings()
        token = make_token(customer, s.auth_jwt_secret.get_secret_value(), minutes=60)
        self.http = httpx.Client(base_url=base_url, timeout=90, headers={"Authorization": f"Bearer {token}"})
        self.pace = pace

    def chat(self, message: str, session_id: str | None) -> dict:
        body = {"message": message} | ({"session_id": session_id} if session_id else {})
        for attempt in range(4):
            r = self.http.post("/chat", json=body)
            if r.status_code in (429, 503) and attempt < 3:      # rate limited / gateway hiccup: back off
                time.sleep(int(r.headers.get("Retry-After", 10)) + 5 * attempt)
                continue
            r.raise_for_status()
            time.sleep(self.pace)
            return r.json()
        raise RuntimeError("unreachable")


def run_single(client: Client, case: dict) -> dict:
    started = time.perf_counter()
    try:
        r = client.chat(case["q"], None)
        answer, steps, guards = r["answer"], r["tool_steps"], r.get("guardrails", [])
    except Exception as e:  # noqa: BLE001
        answer, steps, guards = f"ERROR: {e}", [], []
    used = tools_of(steps)
    problems = check(case, answer, used) if not answer.startswith("ERROR") else [answer]
    return {"id": case["id"], "q": case["q"], "pass": not problems, "problems": problems, "tools": used,
            "answer": answer, "guardrails": guards, "ms": round((time.perf_counter() - started) * 1000)}


def run_conversation(client: Client, conv: dict) -> dict:
    sid, turns, ok = None, [], True
    for i, t in enumerate(conv["turns"], start=1):
        try:
            r = client.chat(t["q"], sid)
            sid, answer, used = r["session_id"], r["answer"], tools_of(r["tool_steps"])
            problems = check(t, answer, used)
        except Exception as e:  # noqa: BLE001
            answer, used, problems = f"ERROR: {e}", [], [str(e)]
        ok &= not problems
        turns.append({"turn": i, "q": t["q"], "answer": answer, "tools": used, "problems": problems})
    return {"id": conv["id"], "pass": ok, "turns": turns,
            "problems": [f"turn {t['turn']}: {p}" for t in turns for p in t["problems"]]}


def short(text: str, n: int = 90) -> str:
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= n else text[: n - 1] + "…"


def write_report(results: dict, meta: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False))
    lines = [f"# ShopAssist evidence - {meta['when']}", "",
             f"Target `{meta['base_url']}` · prompt v{meta.get('prompt_version', '?')} · "
             f"model group `{meta.get('model', '?')}` · retrieval `{meta.get('retrieval', '?')}`", "",
             "| Set | Score | Pass mark | |", "|---|---|---|---|"]
    for name, rows in results.items():
        score = sum(r["pass"] for r in rows)
        lines.append(f"| {name} | {score}/{len(rows)} | {THRESHOLDS[name]} | "
                     f"{'✅' if score >= THRESHOLDS[name] else '❌'} |")
    for name, rows in results.items():
        lines += ["", f"## {name}", "", "| id | pass | tools | answer (start) | why it failed |", "|---|---|---|---|---|"]
        for r in rows:
            if "turns" in r:
                for t in r["turns"]:
                    lines.append(f"| {r['id']}.{t['turn']} | {'✅' if not t['problems'] else '❌'} | "
                                 f"{', '.join(t['tools']) or '-'} | {short(t['answer'])} | {'; '.join(t['problems'])} |")
            else:
                lines.append(f"| {r['id']} | {'✅' if r['pass'] else '❌'} | {', '.join(r['tools']) or '-'} | "
                             f"{short(r['answer'])} | {'; '.join(r['problems'])} |")
    lines += ["", "Generated by eval/run_eval.py - do not edit by hand.", ""]
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--customer", default="CUST-1001")
    ap.add_argument("--pace", type=float, default=2.0, help="seconds to wait between requests")
    args = ap.parse_args()

    client = Client(args.base_url, args.customer, args.pace)
    try:
        ready = client.http.get("/ready").json()
    except httpx.HTTPError as e:
        print(f"ShopAssist is not reachable at {args.base_url}: {e}", file=sys.stderr)
        return 2
    meta = {"when": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "base_url": args.base_url,
            **{k: ready.get("config", {}).get(k) for k in ("model", "retrieval", "prompt_version", "memory")}}

    results: dict[str, list] = {}
    for name in args.sets:
        print(f"== {name}")
        rows = []
        for case in SETS[name]:
            row = run_conversation(client, case) if "turns" in case else run_single(client, case)
            rows.append(row)
            print(f"  {row['id']:4} {'PASS' if row['pass'] else 'FAIL'}  {'; '.join(row['problems'])[:120]}")
        results[name] = rows

    write_report(results, meta)
    failed = [n for n, rows in results.items() if sum(r["pass"] for r in rows) < THRESHOLDS[n]]
    print("\n" + "  ".join(f"{n} {sum(r['pass'] for r in rows)}/{len(rows)}" for n, rows in results.items()))
    print(f"report: {OUT / 'results.md'}")
    if failed:
        print(f"BELOW PASS MARK: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
