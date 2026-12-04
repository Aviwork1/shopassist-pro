"""ShopAssist's brain: the model (through the gateway), the system prompt from a file, and the capped, streaming
tool loop.

Compared with MP1:
- the prompt's front matter (owner, internal_ref...) is metadata for humans and is NOT sent to the model, so the
  model cannot leak it;
- every tool call runs with the signed-in customer injected by the server;
- gateway failures become a clean "error" event instead of a crashed stream;
- token usage and tool outcomes are recorded for metrics.
"""
import inspect
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import openai
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.guardrails import OutputGuard, plain
from app.observability import LLM_ERRORS, STEP_CAP, TOKENS, TOOL_CALLS
from app.tools import INJECTED, TOOLS

log = logging.getLogger(__name__)

CAP_MESSAGE = "Sorry, I couldn't finish that one. Could you ask it in a simpler way?"
ERROR_MESSAGE = "Sorry, I'm having trouble answering right now. Please try again in a minute."


# ------------------------------------------------------------------------------------------------ the prompt
@dataclass(frozen=True)
class Prompt:
    meta: dict
    body: str                      # what the model sees
    confidential: str              # every section except the quotable facts (for the leak check)

    @property
    def version(self) -> str:
        return str(self.meta.get("version", "?"))


def parse_prompt(raw: str) -> Prompt:
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", raw, re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        raw = raw[m.end():]
    sections = re.split(r"^(?=# )", raw, flags=re.M)
    confidential = "\n".join(s for s in sections if not s.startswith("# Facts"))
    return Prompt(meta=meta, body=raw.strip(), confidential=confidential)


@lru_cache
def load_prompt(path: Path | None = None) -> Prompt:
    """Read once per process: edit the file -> restart (or roll out) the app. Reviewed and versioned like code."""
    return parse_prompt((path or get_settings().prompt_file).read_text(encoding="utf-8"))


@lru_cache
def get_output_guard() -> OutputGuard:
    p = load_prompt()
    return OutputGuard(p.confidential, [p.meta.get("internal_ref", "")])


# ------------------------------------------------------------------------------------------------ the model
def make_llm() -> ChatOpenAI:
    """The app talks ONLY to the LiteLLM gateway. It never sees the Groq key: the gateway holds it, picks the real
    model for the group, retries, and falls back to "shopassist-backup"."""
    s = get_settings()
    return ChatOpenAI(model=s.model, base_url=s.gateway_url, api_key=s.litellm_master_key.get_secret_value() or "x",
                      temperature=0, max_tokens=s.llm_max_tokens, timeout=s.llm_timeout_s,
                      max_retries=s.llm_max_retries, stream_usage=True)


LLM = None          # tools bound; built once on first use (tests swap in a fake here)
PLAIN_LLM = None    # no tools; used for memory summaries


def get_llm():
    global LLM
    if LLM is None:
        LLM = make_llm().bind_tools(list(TOOLS.values()))
    return LLM


def get_plain_llm():
    global PLAIN_LLM
    if PLAIN_LLM is None:
        PLAIN_LLM = make_llm()
    return PLAIN_LLM


# ------------------------------------------------------------------------------------------------ tools
@dataclass(frozen=True)
class TurnContext:
    customer_id: str
    session_id: str


@lru_cache
def _injected_params(name: str) -> frozenset[str]:
    return frozenset(inspect.signature(TOOLS[name].func).parameters) & INJECTED


def run_tool(call: dict, ctx: TurnContext) -> ToolMessage:
    """Run one tool call. Never crashes: a bad call becomes an INVALID message the model reads."""
    name = call.get("name", "")
    if name not in TOOLS:
        TOOL_CALLS.labels(tool="unknown", outcome="invalid").inc()
        return ToolMessage(f"INVALID: there is no tool called {name}.", tool_call_id=call["id"], name=name)
    args = {k: v for k, v in (call.get("args") or {}).items() if k not in INJECTED}   # the model can't set these
    args |= {k: getattr(ctx, k) for k in _injected_params(name)}
    try:
        msg = TOOLS[name].invoke({**call, "args": args})
        TOOL_CALLS.labels(tool=name, outcome="ok").inc()
        return msg
    except ValueError as e:
        TOOL_CALLS.labels(tool=name, outcome="invalid").inc()
        return ToolMessage(f"INVALID: {e}", tool_call_id=call["id"], name=name)
    except Exception as e:  # noqa: BLE001 - a tool must never crash the conversation
        TOOL_CALLS.labels(tool=name, outcome="error").inc()
        log.exception("tool failed", extra={"tool": name})
        return ToolMessage(f"INVALID: {type(e).__name__}: {str(e)[:200]}", tool_call_id=call["id"], name=name)


# ------------------------------------------------------------------------------------------------ the loop
@dataclass
class TurnResult:
    answer: str = ""
    tool_steps: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    hit_cap: bool = False


def classify_error(e: Exception) -> str:
    if isinstance(e, openai.APITimeoutError):
        return "timeout"
    if isinstance(e, openai.RateLimitError):
        return "rate_limited"
    if isinstance(e, openai.AuthenticationError | openai.PermissionDeniedError):
        return "auth"
    if isinstance(e, openai.APIConnectionError):
        return "unreachable"
    if isinstance(e, openai.APIStatusError):
        return f"http_{e.status_code}"
    return type(e).__name__


NO_INFO = re.compile(r"\b(?:don't|do not|doesn't|does not)\s+have\s+(?:any\s+)?(?:that\s+|this\s+|the\s+)?"
                     r"(?:information|info|details)\b|\bnot aware\b|\bno (?:information|details)\b")


def missing_citation(answer: str, r: TurnResult) -> str:
    """Help-centre answers must cite. The model sometimes forgets, so cite the top passage search_policy gave it.
    Not when the answer already cites, or says it doesn't have the information (then no passage was used)."""
    low = answer.lower().replace("’", "'")
    if "source" in low or NO_INFO.search(low):
        return ""
    for name, result in zip(reversed(r.tools_used), reversed(r.tool_results), strict=True):
        if name != "search_policy":
            continue
        try:
            passages = json.loads(result).get("passages") or []
        except (ValueError, AttributeError):
            return ""
        return f"\n\n(Source: {passages[0]['source']})" if passages else ""
    return ""


def stream_turn(llm, messages: list[BaseMessage], ctx: TurnContext, max_steps: int | None = None,
                result: TurnResult | None = None) -> Iterator[tuple[str, str]]:
    """Yields ("token", piece), ("tool", "name(args) -> result"), and finally ("done", answer) or ("error", msg).
    The structured outcome (tools, tokens, error) accumulates in `result`."""
    max_steps = max_steps or get_settings().max_steps
    r = result if result is not None else TurnResult()
    messages = list(messages)
    said: list[str] = []
    for _ in range(max_steps):
        full = None
        try:
            r.model_calls += 1
            for chunk in llm.stream(messages):
                full = chunk if full is None else full + chunk
                if isinstance(chunk.content, str) and chunk.content:
                    piece = plain(chunk.content)        # per character, so safe on any chunk boundary
                    said.append(piece)
                    yield "token", piece
        except Exception as e:  # noqa: BLE001 - the gateway can fail in many ways; the customer gets one message
            r.error = classify_error(e)
            LLM_ERRORS.labels(kind=r.error).inc()
            log.error("llm call failed", extra={"kind": r.error, "error": str(e)[:300]})
            r.answer = ERROR_MESSAGE
            yield "error", ERROR_MESSAGE
            return
        usage = getattr(full, "usage_metadata", None) or {}
        r.input_tokens += usage.get("input_tokens", 0)
        r.output_tokens += usage.get("output_tokens", 0)
        TOKENS.labels(kind="input").inc(usage.get("input_tokens", 0))
        TOKENS.labels(kind="output").inc(usage.get("output_tokens", 0))
        if full is None or not full.tool_calls:
            cite = missing_citation("".join(said), r)
            if cite:
                said.append(cite)
                yield "token", cite
            r.answer = "".join(said)
            yield "done", r.answer
            return
        messages.append(full)
        for call in full.tool_calls:
            msg = run_tool(call, ctx)
            shown_args = {k: v for k, v in call["args"].items() if k not in INJECTED}
            step = f"{call['name']}({json.dumps(shown_args, ensure_ascii=False)}) -> {msg.content}"
            r.tool_steps.append(step)
            r.tool_results.append(str(msg.content))
            r.tools_used.append(call["name"])
            yield "tool", step
            messages.append(msg)
    r.hit_cap = True
    STEP_CAP.inc()
    said.append(("\n" if said else "") + CAP_MESSAGE)
    yield "token", said[-1]
    r.answer = "".join(said)
    yield "done", r.answer


def run_turn(llm, messages: list[BaseMessage], ctx: TurnContext) -> TurnResult:
    """The same loop without streaming."""
    r = TurnResult()
    for _ in stream_turn(llm, messages, ctx, result=r):
        pass
    return r
