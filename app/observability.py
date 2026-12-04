"""Logs and metrics.

Logs   - one JSON object per line (what log shippers - Loki, CloudWatch, ELK - expect), with a request id on every
         line of a request. PII (emails, phones, card numbers, OTPs) is masked HERE, so no caller can forget to.
Metrics - Prometheus counters/histograms at /metrics: request rate and latency, tool calls by outcome, tokens,
         guardrail hits, retrieval hit/miss, LLM errors. Enough for an SLO dashboard and alerts.
"""
import contextvars
import json
import logging
import sys
import time

from prometheus_client import Counter, Histogram

from app.guardrails import redact_for_logs

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_STD = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
               "level": record.levelname, "logger": record.name, "msg": redact_for_logs(record.getMessage())}
        rid = getattr(record, "request_id", None) or request_id_var.get()
        if rid and rid != "-":
            out["request_id"] = rid
        for k, v in record.__dict__.items():
            if k not in _STD and k != "request_id":
                out[k] = redact_for_logs(v) if isinstance(v, str) else v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


REQUESTS = Counter("shopassist_http_requests_total", "HTTP requests", ["route", "method", "status"])
REQUEST_SECONDS = Histogram("shopassist_http_request_seconds", "HTTP request latency (until headers)", ["route"])
TURN_SECONDS = Histogram("shopassist_turn_seconds", "Full chat turn latency, incl. tools and streaming",
                         buckets=(0.5, 1, 2, 3, 5, 8, 13, 21, 34, 60))
TURN_STEPS = Histogram("shopassist_turn_model_calls", "Model calls per turn", buckets=(1, 2, 3, 4, 5, 6, 8))
TOOL_CALLS = Counter("shopassist_tool_calls_total", "Tool calls", ["tool", "outcome"])
TOKENS = Counter("shopassist_llm_tokens_total", "LLM tokens", ["kind"])
LLM_ERRORS = Counter("shopassist_llm_errors_total", "LLM/gateway errors", ["kind"])
GUARDRAIL = Counter("shopassist_guardrail_events_total", "Guardrail events", ["rule"])
RAG_QUERIES = Counter("shopassist_rag_queries_total", "Retrieval queries", ["index", "result"])
SUMMARIES = Counter("shopassist_memory_summaries_total", "Summary (memory compaction) calls")
RATE_LIMITED = Counter("shopassist_rate_limited_total", "Requests refused by the rate limiter")
STEP_CAP = Counter("shopassist_step_cap_total", "Turns that hit the tool-loop cap")
