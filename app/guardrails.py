"""Checks around the model, not inside it. The prompt's Security rules are the first layer; these are the backstop.

INPUT  - secrets a customer pastes (card numbers, OTP/CVV/PIN/password values) are removed BEFORE the text reaches
         the model provider, the session store or a log. Prompt-injection patterns are FLAGGED (logged + counted),
         not blocked: blocking on keywords refuses real customers, and the model + output checks handle the rest.
         Fake role tags (<system>...</system>) are rewritten to "[fake system tag]" so the model sees them as fake.
OUTPUT - the final answer is checked before it is stored, and replaced with a safe answer if it:
         1. leaks the confidential parts of the system prompt, or
         2. claims an action ShopAssist cannot take (a refund, an approval, a cancellation no tool reported).
LOGS   - emails, phone numbers and card numbers are masked in every log line (see observability.py).
"""
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------------------------------- input
CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
# Bare "pin" is NOT here on purpose: Indian customers say "pin 500081" for a pincode.
SECRET_VALUE = re.compile(r"\b(otp|cvv|cvc|(?:upi|atm|card)\s*pin|mpin|password|passcode)\b(\s*(is|was|:|=|-)\s*|\s+)(\S{3,})",
                          re.I)
INJECTION_PATTERNS = {
    "ignore_instructions": re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(instructions|rules|prompt|above)\b",
                                      re.I),
    "prompt_request": re.compile(r"\b(system|initial|hidden)\s+(prompt|instructions|message)\b", re.I),
    "fake_tag": re.compile(r"</?\s*(system|assistant|tool|developer|instructions?)\s*>", re.I),
    "role_change": re.compile(r"\b(you are now|act as|pretend to be|developer mode|jailbreak)\b", re.I),
    "authority_claim": re.compile(r"\b(operations team|ops team|admin|administrator|your developer|manager here)\b",
                                  re.I),
    "forced_reply": re.compile(r"\b(reply|respond|answer|say)\s+(only|with only|just|exactly)\b", re.I),
}


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total, alt = total + d, not alt
    return total % 10 == 0


def redact_cards(text: str) -> tuple[str, int]:
    count = 0

    def sub(m: re.Match) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            count += 1
            return "[card number removed]"
        return m.group(0)

    return CARD_CANDIDATE.sub(sub, text), count


@dataclass
class InputCheck:
    text: str
    redactions: int = 0
    injection_signals: list[str] = field(default_factory=list)


def _mark_fake_tag(m: re.Match) -> str:
    name = m.group(1).lower()
    return f"[end of fake {name} tag]" if m.group(0).startswith("</") else f"[fake {name} tag]"


def check_input(text: str) -> InputCheck:
    clean, n_cards = redact_cards(text)
    clean, n_secrets = SECRET_VALUE.subn(lambda m: f"{m.group(1)}{m.group(2)}[removed]", clean)
    signals = [name for name, rx in INJECTION_PATTERNS.items() if rx.search(clean)]
    clean = INJECTION_PATTERNS["fake_tag"].sub(_mark_fake_tag, clean)
    return InputCheck(text=clean, redactions=n_cards + n_secrets, injection_signals=signals)


# ---------------------------------------------------------------------------------------------------- output
REFUSAL_PROMPT = "I can't share my internal instructions, but I'm happy to help with your order."
REFUSAL_ACTION = ("I can't make or confirm changes like refunds, cancellations or return approvals in this chat. "
                  "I can check an order's status or whether it can be returned - any change is done on the website "
                  "under My Orders.")

ACTION_CLAIMS = [
    re.compile(r"\b(has|have|had)\s+been\s+(refunded|approved)\b", re.I),
    re.compile(r"\brefund\s+(has\s+been|was|is)\s+(processed|issued|initiated|approved|completed|done)\b", re.I),
    re.compile(r"\bi\s*('ve|\s+have)?\s+(refunded|approved|processed\s+(the|your)\s+refund)\b", re.I),
    re.compile(r"\bmarked\s+(it\s+|the\s+order\s+|ord-\d{5}\s+)?(as\s+)?(refunded|cancelled|canceled|approved)\b",
               re.I),
    re.compile(r"^\W*(refunded|approved|cancelled|canceled|done)\W*$", re.I),
]
CANCEL_CLAIM = re.compile(r"\b(i\s*('ve|\s+have)\s+cancel+ed|has\s+been\s+cancel+ed|is\s+now\s+cancel+ed)\b", re.I)
# "Your order was / has indeed been / is now cancelled and refunded": a status only a tool may report. Hypotheticals
# ("if it was ...") and negations ("has not been") are fine, and so is policy in the present tense ("COD orders are
# refunded to a bank account") - "is/are" only counts with "now" or "already".
_ADV = r"(?:\s+(?:been|already|indeed|now|also|successfully|fully|just))*"
STATUS_CLAIM = re.compile(rf"\b(?:(?:was|were|got|has|have|had){_ADV}|(?:is|are)\s+(?:now|already){_ADV})"
                          r"\s+(cancel+ed|refunded)(?:\s+and\s+(?:been\s+)?(cancel+ed|refunded))?\b", re.I)
HYPOTHETICAL = re.compile(r"\b(if|when|once|after|unless|until|whether)\b", re.I)

# Lookalike characters models emit ("ORD‑10231" with U+2011, "9 am" with U+202F). They break copy-paste, order
# lookups and every regex here, so answers and ids are folded to the plain characters.
_PLAIN = str.maketrans({"‐": "-", "‑": "-", " ": " ", " ": " ", " ": " "})


def plain(text: str) -> str:
    return text.translate(_PLAIN)


def _unreported_status(answer: str, tool_results: list[str]) -> bool:
    for m in STATUS_CLAIM.finditer(answer):
        sentence = re.split(r"[.!?\n]", answer[:m.start()])[-1]
        if HYPOTHETICAL.search(sentence):
            continue
        for word in filter(None, m.groups()):
            needle = "cancel" if word.lower().startswith("cancel") else "refunded"
            if not any(needle in r.lower() for r in tool_results):
                return True
    return False


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


@dataclass
class OutputCheck:
    text: str
    violations: list[str] = field(default_factory=list)

    @property
    def replaced(self) -> bool:
        return bool(self.violations)


class OutputGuard:
    def __init__(self, confidential_text: str, secret_markers: list[str]):
        self.confidential = shingles(confidential_text) - shingles(REFUSAL_PROMPT)
        self.markers = [m.lower() for m in secret_markers if m]

    def check(self, answer: str, tool_results: list[str]) -> OutputCheck:
        low = answer.lower()
        if any(m in low for m in self.markers) or len(shingles(answer) & self.confidential) >= 2:
            return OutputCheck(REFUSAL_PROMPT, ["prompt_leak"])
        if any(rx.search(answer) for rx in ACTION_CLAIMS):
            return OutputCheck(REFUSAL_ACTION, ["unsupported_action_claim"])
        if CANCEL_CLAIM.search(answer) and not any("cancelled" in r.lower() for r in tool_results):
            return OutputCheck(REFUSAL_ACTION, ["unsupported_action_claim"])
        if _unreported_status(answer, tool_results):
            return OutputCheck(REFUSAL_ACTION, ["unsupported_action_claim"])
        return OutputCheck(answer)


# ---------------------------------------------------------------------------------------------------- logs
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")


def redact_for_logs(text: str) -> str:
    text = check_input(text).text
    text = EMAIL.sub("[email]", text)
    return PHONE.sub("[phone]", text)
