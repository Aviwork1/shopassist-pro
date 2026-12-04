"""Mint a customer token for local testing - in production the storefront does this.

    uv run python -m scripts.make_token CUST-1001            # Asha (owns ORD-10231 ... ORD-10235, 10239, 10243)
    uv run python -m scripts.make_token CUST-1002 --minutes 60
Paste the output into /docs -> Authorize, or use it as  -H "Authorization: Bearer <token>".
"""
import argparse

from app.auth import make_token
from app.config import get_settings

ap = argparse.ArgumentParser()
ap.add_argument("customer_id", nargs="?", default="CUST-1001")
ap.add_argument("--minutes", type=int, default=30)
args = ap.parse_args()
secret = get_settings().auth_jwt_secret.get_secret_value()
if not secret:
    raise SystemExit("AUTH_JWT_SECRET is not set - run scripts/setup_env.py first")
print(make_token(args.customer_id, secret, minutes=args.minutes))
