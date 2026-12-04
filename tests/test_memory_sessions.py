import time

import fakeredis
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app import memory
from app.sessions import MemoryStore, RedisStore, Session, SessionBusy
from tests.fakes import FakeLLM


def session_with(turns: int) -> Session:
    s = Session(id="s1", customer_id="CUST-1001")
    for i in range(turns):
        s.messages += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    return s


def test_window_keeps_last_turns():
    s = session_with(5)
    view = memory.view(s, "window", keep_turns=2)
    assert [m.content for m in view] == ["q3", "a3", "q4", "a4"]


def test_summary_folds_in_batches():
    llm = FakeLLM(summary="- order ORD-10231")
    s = session_with(3)
    assert memory.compact(s, "summary", keep_turns=2, max_messages=60, llm=llm) is False   # 3 < 4 turns
    s.messages += [HumanMessage("q3"), AIMessage("a3")]
    assert memory.compact(s, "summary", keep_turns=2, max_messages=60, llm=llm) is True
    assert s.summary == "- order ORD-10231" and [m.content for m in s.messages] == ["q2", "a2", "q3", "a3"]
    assert memory.view(s, "summary", 2)[0].content.endswith("- order ORD-10231")


def test_summary_failure_keeps_history():
    s = session_with(4)
    memory.compact(s, "summary", keep_turns=2, max_messages=60, llm=FakeLLM(summary=RuntimeError("down")))
    assert s.summary == "" and len(s.messages) == 8


def test_hard_cap_keeps_whole_turns():
    s = session_with(10)
    memory.compact(s, "window", keep_turns=2, max_messages=7, llm=None)
    assert len(s.messages) == 6 and s.messages[0].type == "human"


@pytest.fixture(params=["memory", "redis"])
def any_store(request):
    if request.param == "memory":
        return MemoryStore(ttl_s=60)
    return RedisStore(fakeredis.FakeRedis(), ttl_s=60)


def test_store_roundtrip_and_ownership(any_store):
    s = session_with(2)
    s.summary = "notes"
    any_store.save(s)
    back = any_store.get("s1", "CUST-1001")
    assert back.summary == "notes" and [m.content for m in back.messages] == ["q0", "a0", "q1", "a1"]
    assert any_store.get("s1", "CUST-1002") is None
    assert any_store.delete("s1", "CUST-1002") is False
    assert any_store.delete("s1", "CUST-1001") is True and any_store.get("s1", "CUST-1001") is None


def test_store_lock_is_exclusive(any_store):
    with any_store.lock("s1"):
        with pytest.raises(SessionBusy):
            with any_store.lock("s1", wait_s=0.1):
                pass
    with any_store.lock("s1", wait_s=0.1):     # released afterwards
        pass


def test_store_tickets_and_counters(any_store):
    assert any_store.create_ticket("s1", "CUST-1001", "summary text", None, limit=1).startswith("TKT-")
    assert any_store.create_ticket("s1", "CUST-1001", "summary text", None, limit=1) is None
    assert any_store.create_ticket("s2", "CUST-1001", "summary text", None, limit=1) is not None
    counts = [any_store.incr_window("k", 60)[0] for _ in range(3)]
    assert counts == [1, 2, 3]


def test_memory_store_ttl():
    st = MemoryStore(ttl_s=0)
    st.save(session_with(1))
    time.sleep(0.01)
    assert st.get("s1", "CUST-1001") is None


def test_redis_store_sets_ttl():
    r = fakeredis.FakeRedis()
    RedisStore(r, ttl_s=1800).save(session_with(1))
    assert 0 < r.ttl("sa:session:s1") <= 1800


def test_summary_applies_even_if_a_turn_was_added_meanwhile():
    s = session_with(4)
    old = memory.fold_candidates(s, "summary", keep_turns=2)
    s.messages += [HumanMessage("q4"), AIMessage("a4")]          # the next turn landed during the summary call
    assert memory.apply_summary(s, old, "- notes") is True
    assert [m.content for m in s.messages] == ["q2", "a2", "q3", "a3", "q4", "a4"]


def test_summary_is_dropped_if_history_changed_underneath():
    s = session_with(4)
    old = memory.fold_candidates(s, "summary", keep_turns=2)
    s.messages = s.messages[2:]                                   # e.g. another compaction already folded them
    assert memory.apply_summary(s, old, "- notes") is False and s.summary == ""
