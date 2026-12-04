"""Create .env from .env.example with fresh random secrets. Asks for the Groq key (input is hidden).

    uv run python -m scripts.setup_env
"""
import getpass
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = ROOT / ".env"
    if env.exists():
        print(".env already exists - not touching it. Delete it first if you want a fresh one.")
        return 1
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    key = getpass.getpass("Groq API key (gsk_..., input hidden; Enter to fill in later): ").strip()
    if key and not key.startswith("gsk_"):
        print("warning: that doesn't look like a Groq key (gsk_...)", file=sys.stderr)
    text = re.sub(r"^GROQ_API_KEY=.*$", f"GROQ_API_KEY={key or 'gsk_your_key_here'}", text, flags=re.M)
    text = re.sub(r"^LITELLM_MASTER_KEY=.*$", f"LITELLM_MASTER_KEY=sk-{secrets.token_urlsafe(24)}", text, flags=re.M)
    text = re.sub(r"^AUTH_JWT_SECRET=.*$", f"AUTH_JWT_SECRET={secrets.token_urlsafe(48)}", text, flags=re.M)
    env.write_text(text, encoding="utf-8")
    try:
        env.chmod(0o600)
    except OSError:
        pass
    print(f"wrote {env} with new LITELLM_MASTER_KEY and AUTH_JWT_SECRET. Never commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
