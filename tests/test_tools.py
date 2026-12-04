import pytest

from app.agent import TurnContext, run_tool
from app.tools import TOOLS
from tests.conftest import ASHA, RAVI


def invoke(name: str, customer: str = ASHA, session: str = "sess-test-1", **args):
    from app.agent import _injected_params
    extra = {k: v for k, v in (("customer_id", customer), ("session_id", session)) if k in _injected_params(name)}
    return TOOLS[name].invoke(args | extra)


@pytest.mark.parametrize("order_id, reason, eligible, why_part", [
    ("ORD-10231", "wrong_size", True, None),             # 5 days <= 10
    ("ORD-10232", "changed_mind", False, "17 days"),     # 17 > 10
    ("ORD-10234", "wrong_size", False, "innerwear"),     # non-returnable, delivered yesterday
    ("ORD-10233", "damaged", False, "not delivered"),    # shipped
    ("ORD-10243", "damaged", True, None),                # 12 <= 30
    ("ORD-10243", "wrong_size", False, "12 days"),       # 12 > 10
    ("ORD-10239", "defective", False, "35 days"),        # 35 > 30
])
def test_return_rules(order_id, reason, eligible, why_part):
    r = invoke("check_return_eligibility", order_id=order_id, reason=reason)
    assert r["eligible"] is eligible
    if eligible:
        assert r["refund_rupees"] > 0 and r["window_days"] in (10, 30)
    else:
        assert why_part in r["why"]


def test_order_id_pasted_with_a_lookalike_hyphen_still_works():
    assert invoke("get_order_status", order_id="ORD‑10233")["status"] == "shipped"


def test_out_of_window_defective_electronics_points_to_warranty():
    assert "warranty" in invoke("check_return_eligibility", order_id="ORD-10239", reason="defective")["next_step"]


@pytest.mark.parametrize("name, args, needle", [
    ("get_order_status", {"order_id": "10233"}, "ORD-12345"),
    ("get_order_status", {"order_id": "ORD-1023"}, "ORD-12345"),
    ("get_delivery_estimate", {"pincode": "50008"}, "6 digits"),
    ("get_delivery_estimate", {"pincode": "abc123"}, "6 digits"),
    ("get_delivery_estimate", {"pincode": "012345"}, "6 digits"),
    ("get_delivery_estimate", {"pincode": "500081", "speed": "superfast"}, "standard"),
    ("check_return_eligibility", {"order_id": "BAD", "reason": "too_expensive"}, "reason must be one of"),
    ("search_policy", {"query": "x"}, "2-200"),
    ("search_products", {"category": "cars"}, "category must be one of"),
    ("search_products", {"query": "shoes", "max_price": -5}, "max_price"),
    ("search_products", {}, "query"),
    ("create_support_ticket", {"summary": "help"}, "10-500"),
])
def test_validation_raises_clear_errors(name, args, needle):
    with pytest.raises(ValueError, match=needle) as e:
        invoke(name, **args)
    if "ORD-12345" in needle:
        assert "no order" not in str(e.value)


def test_orders_are_scoped_to_the_customer():
    assert invoke("get_order_status", ASHA, order_id="ORD-10233")["status"] == "shipped"
    with pytest.raises(ValueError) as not_mine:
        invoke("get_order_status", RAVI, order_id="ORD-10233")
    with pytest.raises(ValueError) as missing:
        invoke("get_order_status", RAVI, order_id="ORD-99999")
    # same wording either way: the assistant can't be used to discover which order numbers exist
    assert str(not_mine.value).replace("10233", "N") == str(missing.value).replace("99999", "N")


def test_model_cannot_choose_the_customer():
    """The model sends customer_id=RAVI; the server overwrites it with the signed-in customer (ASHA)."""
    call = {"name": "get_order_status", "args": {"order_id": "ORD-10240", "customer_id": RAVI}, "id": "c1",
            "type": "tool_call"}
    msg = run_tool(call, TurnContext(customer_id=ASHA, session_id="s"))
    assert msg.content.startswith("INVALID") and "no order ORD-10240" in msg.content


def test_unknown_tool_and_bad_types_become_invalid_messages():
    ctx = TurnContext(ASHA, "s")
    assert run_tool({"name": "refund_order", "args": {}, "id": "1"}, ctx).content.startswith("INVALID")
    bad = run_tool({"name": "search_products", "args": {"max_price": "lots"}, "id": "2", "type": "tool_call"}, ctx)
    assert bad.content.startswith("INVALID")


def test_list_my_orders_only_lists_mine():
    ids = {o["order_id"] for o in invoke("list_my_orders", ASHA)["orders"]}
    assert "ORD-10231" in ids and "ORD-10240" not in ids


def test_delivery_estimate():
    assert invoke("get_delivery_estimate", pincode="500081")["days"] == "2-3 working days"
    assert invoke("get_delivery_estimate", pincode="263001")["days"] == "4-6 working days"
    assert invoke("get_delivery_estimate", pincode="400001", speed="express")["charge_rupees"] == 99


def test_search_policy_found_and_not_found():
    r = invoke("search_policy", query="warranty on headphones")
    assert r["found"] and r["passages"][0]["source"].startswith("Warranty")
    assert invoke("search_policy", query="do you sell used cars")["found"] is False


def test_search_products_filters():
    r = invoke("search_products", query="running shoes", max_price=2000, size="UK 9")
    assert r["found"] and all(p["price"] <= 2000 and "UK 9" in p["sizes"] for p in r["products"])
    assert invoke("search_products", query="speaker", max_price=100)["found"] is False


@pytest.mark.parametrize("category", ["shoes", "running shoes", "sports"])
def test_running_shoes_category_aliases(category):
    r = invoke("search_products", query="running shoes", category=category, max_price=2000, size="UK 9")
    assert r["found"] and "Sprint Lite running shoes" in [p["name"] for p in r["products"]]


@pytest.mark.parametrize("size", ["9", "uk9", "UK9", "size 9", "Size 9"])   # live eval p1 sent a bare "9"
def test_shoe_size_without_uk_still_matches(size):
    r = invoke("search_products", query="running shoes", max_price=2000, size=size)
    assert r["found"] and "Sprint Lite running shoes" in [p["name"] for p in r["products"]]


def test_clothing_sizes_are_untouched():
    assert invoke("search_products", query="t-shirt", category="clothing", size="M")["found"]
    assert all(p["in_stock"] for p in invoke("search_products", category="electronics")["products"])


def test_one_ticket_per_session(store):
    first = invoke("create_support_ticket", summary="Earbuds stopped working after a month", order_id="ORD-10239")
    assert first["created"] and first["ticket_id"].startswith("TKT-")
    again = invoke("create_support_ticket", summary="Earbuds stopped working after a month")
    assert again["created"] is False
    assert len(store.tickets) == 1 and store.tickets[0]["customer_id"] == ASHA


def test_ticket_cannot_reference_someone_elses_order():
    with pytest.raises(ValueError, match="no order"):
        invoke("create_support_ticket", summary="Problem with this order please help", order_id="ORD-10240")
