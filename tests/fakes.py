"""A scripted stand-in for the model, so the whole app can be tested offline, fast and deterministically."""
import json

from langchain_core.messages import AIMessage, AIMessageChunk


def calls(*pairs) -> list[tuple[str, dict]]:
    """calls(("get_order_status", {"order_id": "ORD-10233"}), ...) -> one model step that requests these tools."""
    return list(pairs)


class FakeLLM:
    """Each .stream() call consumes the next scripted step:
        str                      -> the model answers with this text (streamed in two pieces)
        list[(tool, args)]       -> the model requests these tool calls
        Exception instance       -> the call fails (gateway down, timeout...)
        callable(messages)       -> returns one of the above, computed from what the model was sent
    Every list of messages the model received is kept in .seen for assertions."""

    def __init__(self, steps: list | None = None, summary: str | Exception = "- customer: Asha\n- order ORD-10231"):
        self.steps = list(steps or [])
        self.summary = summary
        self.seen: list[list] = []
        self.summary_calls = 0

    def push(self, *steps) -> "FakeLLM":
        self.steps.extend(steps)
        return self

    def stream(self, messages):
        self.seen.append(list(messages))
        if not self.steps:
            raise AssertionError("FakeLLM: no scripted step left")
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        if isinstance(step, str):
            half = max(1, len(step) // 2)
            yield AIMessageChunk(content=step[:half])
            yield AIMessageChunk(content=step[half:], usage_metadata=usage)
            return
        yield AIMessageChunk(content="", usage_metadata=usage, tool_call_chunks=[
            {"name": name, "args": json.dumps(args), "id": f"call_{i}", "index": i}
            for i, (name, args) in enumerate(step)])

    def invoke(self, messages):
        self.summary_calls += 1
        if isinstance(self.summary, Exception):
            raise self.summary
        return AIMessage(self.summary)
