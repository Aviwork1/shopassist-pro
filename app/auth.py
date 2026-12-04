"""Who is asking. The storefront (which already has a logged-in customer) signs a short-lived JWT for the chat widget:
    {"sub": "CUST-1001", "aud": "shopassist", "iss": "northwind-storefront", "exp": <now + 15 min>}
ShopAssist only VERIFIES tokens; it never issues them (scripts/make_token.py does, for local testing).

The customer id from the token is the only identity the app trusts. It decides which orders the tools can see and
which sessions the caller may use - nothing in the chat message can change it.
"""
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings
from app.store import get_store

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Customer:
    id: str
    name: str | None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def verify_token(token: str, s: Settings) -> Customer:
    secret = s.auth_jwt_secret.get_secret_value()
    if not secret:
        raise _unauthorized("authentication is not configured")
    try:
        claims = jwt.decode(token, secret, algorithms=[s.auth_jwt_algorithm], audience=s.auth_jwt_audience,
                            issuer=s.auth_jwt_issuer, options={"require": ["exp", "sub", "aud", "iss"]})
    except jwt.ExpiredSignatureError as e:
        raise _unauthorized("token expired") from e
    except jwt.InvalidTokenError as e:
        raise _unauthorized("invalid token") from e
    sub = str(claims["sub"])
    if not 1 <= len(sub) <= 64:
        raise _unauthorized("invalid token subject")
    return Customer(id=sub, name=get_store().customer_name(sub))


def current_customer(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Customer:
    if creds is None or creds.scheme.lower() != "bearer":
        raise _unauthorized("missing bearer token")
    return verify_token(creds.credentials, get_settings())


def make_token(customer_id: str, secret: str, minutes: int = 15, s: Settings | None = None) -> str:
    """For local testing and the eval runner. In production the storefront does this."""
    import time
    s = s or get_settings()
    now = int(time.time())
    return jwt.encode({"sub": customer_id, "aud": s.auth_jwt_audience, "iss": s.auth_jwt_issuer, "iat": now,
                       "exp": now + minutes * 60}, secret, algorithm=s.auth_jwt_algorithm)
