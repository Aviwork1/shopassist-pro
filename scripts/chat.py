"""Chat with a running ShopAssist from the terminal, with streaming - the quickest live demo.

    uv run python -m scripts.chat                       # as Asha, against http://localhost:8000
    uv run python -m scripts.chat --customer CUST-1002 --show-tools
Commands: /new starts a new conversation, /quit leaves.
"""
import argparse
import json

import httpx

from app.auth import make_token
from app.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--customer", default="CUST-1001")
    ap.add_argument("--show-tools", action="store_true")
    args = ap.parse_args()
    token = make_token(args.customer, get_settings().auth_jwt_secret.get_secret_value(), minutes=60)
    http = httpx.Client(base_url=args.base_url, timeout=90, headers={"Authorization": f"Bearer {token}"})
    session_id = None
    print(f"ShopAssist as {args.customer} - /new for a new conversation, /quit to leave\n")
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg in ("/quit", "/exit"):
            break
        if msg == "/new":
            session_id = None
            print("(new conversation)\n")
            continue
        if not msg:
            continue
        body = {"message": msg} | ({"session_id": session_id} if session_id else {})
        print("bot> ", end="", flush=True)
        with http.stream("POST", "/chat/stream", json=body) as r:
            if r.status_code != 200:
                print(f"[{r.status_code}] {r.read().decode()}\n")
                continue
            event = None
            for line in r.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "session":
                        session_id = data["session_id"]
                    elif event == "token":
                        print(data["text"], end="", flush=True)
                    elif event == "tool" and args.show_tools:
                        print(f"\n   [tool] {data['text'][:160]}\n     ", end="", flush=True)
                    elif event == "replace":
                        print(f"\n   [guardrail: {', '.join(data['reason'])}] -> {data['text']}", end="")
                    elif event == "error":
                        print(f"\n   [error: {data['code']}] {data['text']}", end="")
        print("\n")


if __name__ == "__main__":
    main()
