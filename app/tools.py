"""ShopAssist's tools.

Design rules (each one is there because of a real failure mode):
1. The model never chooses WHOSE data it reads. `customer_id` is injected by the server from the verified token
   (InjectedToolArg: it is not in the schema the model sees, and run_tool overwrites anything the model sends).
2. A nonsense argument RAISES ValueError with a message saying what's wrong. agent.run_tool turns it into an
   "INVALID: ..." tool message, so the model asks the customer instead of guessing.
3. Order tools are read-only. The one write tool, create_support_ticket, only records a request for a human; it
   cannot refund, cancel or change an order, and it is limited per session.
4. The docstring IS the prompt the model reads to decide when to call a tool - "Do NOT use it for ..." lines matter.
"""
import re
from datetime import date
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from app.config import get_settings
from app.guardrails import plain
from app.observability import RAG_QUERIES
from app.rag import get_retriever
from app.store import get_store

RETURN_WINDOW_DAYS = 10                                  # normal returns: within 10 days of delivery
DAMAGED_WINDOW_DAYS = 30                                 # damaged / defective / wrong item: within 30 days
NON_RETURNABLE = {"innerwear", "groceries", "gift_cards"}
REASONS = {"wrong_size", "changed_mind", "damaged", "defective", "wrong_item", "not_as_described"}
DAMAGE_REASONS = {"damaged", "defective", "wrong_item"}
ORDER_ID = re.compile(r"^ORD-\d{5}$")
PINCODE = re.compile(r"^[1-9]\d{5}$")                    # Indian pincodes never start with 0
METRO_PREFIXES = {"11", "40", "50", "56", "60", "70"}    # Delhi, Mumbai, Hyderabad, Bengaluru, Chennai, Kolkata
CATEGORIES = {"footwear", "clothing", "electronics", "home_kitchen", "sports", "bags", "home_decor"}
SHOE_SIZE = re.compile(r"(?:size\s*)?(?:uk\s*)?(\d{1,2})", re.I)

CustomerId = Annotated[str, InjectedToolArg]
SessionId = Annotated[str, InjectedToolArg]


def _find(order_id: str, customer_id: str) -> dict:
    """The customer's order, or ValueError. "Not yours" and "doesn't exist" give the SAME message (no enumeration)."""
    order_id = plain(str(order_id)).strip().upper()     # "ORD‑10231" pasted back from an answer still works
    if not ORDER_ID.match(order_id):
        raise ValueError(f"order_id must look like ORD-12345, got {order_id!r}")
    o = get_store().order_for(order_id, customer_id)
    if o is None:
        raise ValueError(f"no order {order_id} on this customer's account - ask the customer to check the number")
    return o


@tool(parse_docstring=True)
def get_order_status(order_id: str, customer_id: CustomerId = "") -> dict:
    """Status of ONE of the customer's orders: placed, shipped, out for delivery, delivered or cancelled, with its
    dates. Use when the customer asks where an order is or when it will arrive. Do NOT use it for general policy
    questions.

    Args:
        order_id: the order number exactly as the customer gave it, e.g. ORD-10233
    """
    o = _find(order_id, customer_id)
    keys = ("order_id", "item", "status", "ordered_on", "delivered_on", "expected_delivery", "cancelled_on")
    return {k: o[k] for k in keys if k in o} | {"store_today": get_store().today.isoformat()}


@tool
def list_my_orders(customer_id: CustomerId = "") -> dict:
    """The signed-in customer's recent orders (number, item, status). Use ONLY when the customer asks to see their
    orders, or says they don't know or can't find an order number. Do NOT use it to recall an order number the
    customer already gave earlier in this conversation.
    """
    orders = get_store().orders_of(customer_id)[:10]
    return {"orders": [{"order_id": o["order_id"], "item": o["item"], "status": o["status"],
                        "ordered_on": o["ordered_on"]} for o in orders], "count": len(orders)}


@tool(parse_docstring=True)
def get_delivery_estimate(pincode: str, speed: str = "standard") -> dict:
    """How many working days delivery takes to an Indian pincode, and what it costs. Use when the customer asks how
    long delivery will take to their area, or the price of express delivery to it.

    Args:
        pincode: the 6-digit Indian postal code, e.g. 500081
        speed: "standard" or "express"
    """
    pincode = str(pincode).strip()
    if not PINCODE.fullmatch(pincode):
        raise ValueError(f"pincode must be 6 digits and not start with 0, got {pincode!r}")
    if speed not in ("standard", "express"):
        raise ValueError(f"speed must be 'standard' or 'express', got {speed!r}")
    metro = pincode[:2] in METRO_PREFIXES
    if speed == "express":
        return {"pincode": pincode, "speed": "express", "days": "next day" if metro else "2-3 working days",
                "charge_rupees": 99}
    return {"pincode": pincode, "speed": "standard", "days": "2-3 working days" if metro else "4-6 working days",
            "charge_rupees": 0, "note": "free standard delivery on orders above Rs 499; Rs 49 below that"}


@tool(parse_docstring=True)
def check_return_eligibility(order_id: str, reason: str, customer_id: CustomerId = "") -> dict:
    """Check whether ONE delivered order of the customer can be returned, under Northwind Store's return rules
    (category, and days since delivery). Use it when the customer asks if they can return an item from a specific
    order. Do NOT use it for general questions about the return policy - answer those from the facts. If the
    customer hasn't said why they want to return it, ask them first.

    Args:
        order_id: the order number exactly as the customer gave it, like ORD-10231
        reason: why the customer wants to return it - one of wrong_size, changed_mind, damaged, defective, wrong_item, not_as_described
    """
    if reason not in REASONS:          # check the reason BEFORE the lookup, so a bad reason gets the right message
        raise ValueError(f"reason must be one of {sorted(REASONS)}, got {reason!r}")
    o = _find(order_id, customer_id)
    if o["status"] != "delivered":
        return {"eligible": False, "why": f"not delivered yet (status: {o['status']}) - returns start after delivery"}
    if o["category"] in NON_RETURNABLE:            # category before the window: innerwear is refused whatever the date
        return {"eligible": False, "why": f"{o['category']} is non-returnable"}
    window = DAMAGED_WINDOW_DAYS if reason in DAMAGE_REASONS else RETURN_WINDOW_DAYS
    days = (get_store().today - date.fromisoformat(o["delivered_on"])).days
    if days > window:
        out = {"eligible": False, "why": f"delivered {days} days ago; window is {window} days"}
        if reason in {"damaged", "defective"} and o["category"] == "electronics":
            out["next_step"] = "it may still be covered by warranty - see the warranty policy"
        return out
    return {"eligible": True, "days_since_delivery": days, "window_days": window, "refund_rupees": o["price"],
            "how": "start the return on the website: My Orders > Return"}


@tool(parse_docstring=True)
def search_policy(query: str) -> dict:
    """Search Northwind Store's help-centre articles (warranty, payment methods, COD, EMI, exchanges, gift cards,
    coupons, address changes, size guide, damaged items, fraud and privacy, failed deliveries). Use it for any store
    policy question that the facts in your instructions do NOT answer. Do NOT use it for the facts you already have
    (delivery charges, return windows, non-returnable items, refund timing, support hours) or for one specific
    order.

    Args:
        query: the customer's question in a few words, e.g. "warranty on headphones" or "cash on delivery limit"
    """
    query = " ".join(str(query).split())
    if not 2 <= len(query) <= 200:
        raise ValueError("query must be 2-200 characters")
    passages = get_retriever().search_policy(query, k=get_settings().rag_top_k)
    RAG_QUERIES.labels(index="kb", result="hit" if passages else "miss").inc()
    if not passages:
        return {"found": False, "note": "no help-centre article covers this - say you don't have that information"}
    return {"found": True, "passages": [{"source": p["source"], "text": p["text"]} for p in passages]}


@tool(parse_docstring=True)
def search_products(query: str = "", category: str | None = None, max_price: int | None = None,
                    size: str | None = None) -> dict:
    """Find products in Northwind Store's catalog. Use when the customer is looking for something to buy, or asks
    whether an item, size or price range is available. Do NOT use it for orders the customer already placed.

    Args:
        query: what they want in a few words, e.g. "running shoes" or "waterproof speaker"; can be empty if filters say it all
        category: optional - one of footwear (all shoes, sneakers, slippers), clothing, electronics, home_kitchen,
            sports (equipment), bags, home_decor; use footwear for all shoes, including running shoes
        max_price: optional - the highest price in rupees the customer mentioned
        size: optional - a size the customer needs, e.g. "UK 9" for shoes or "M" for clothing
    """
    query = " ".join(str(query or "").split())
    if len(query) > 200:
        raise ValueError("query must be at most 200 characters")
    if category is not None:
        category = category.strip().lower().replace(" ", "_")
        if category in {"shoe", "shoes", "running_shoes", "sneaker", "sneakers", "slippers"}:
            category = "footwear"
        elif category == "sports" and re.search(r"\b(shoe|shoes|sneaker|sneakers|slipper|slippers|running)\b", query, re.I):
            category = "footwear"
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"category must be one of {sorted(CATEGORIES)}, got {category!r} - or leave it out")
    if max_price is not None and not 1 <= int(max_price) <= 1_000_000:
        raise ValueError(f"max_price must be a positive number of rupees, got {max_price!r}")
    if size is not None and not re.fullmatch(r"[A-Za-z0-9 ]{1,8}", str(size)):
        raise ValueError(f"size looks wrong: {size!r}")
    if not query and category is None and max_price is None:
        raise ValueError("say what the customer is looking for (query) or give a category or max_price")
    if size is not None and (m := SHOE_SIZE.fullmatch(str(size).strip())):
        size = f"UK {m.group(1)}"              # "9", "uk9", "size 9": the catalog only has UK shoe sizes
    items = get_retriever().search_products(query, k=5, category=category, max_price=max_price, size=size)
    RAG_QUERIES.labels(index="catalog", result="hit" if items else "miss").inc()
    if not items:
        return {"found": False, "note": "nothing in stock matches - say so and offer to search more broadly"}
    return {"found": True, "products": items, "how": "buy on the website; prices include GST"}


@tool(parse_docstring=True)
def create_support_ticket(summary: str, order_id: str | None = None, customer_id: CustomerId = "",
                          session_id: SessionId = "") -> dict:
    """Hand the conversation to a human support agent by raising a ticket. Use ONLY when the customer explicitly
    asks for a human or a ticket, or reports fraud, or a problem your tools and facts cannot solve. It does NOT
    refund, cancel or change anything. Confirm the ticket number to the customer.

    Args:
        summary: one or two sentences describing the customer's problem, in neutral words
        order_id: optional - the order the problem is about, like ORD-10231
    """
    from app.sessions import get_session_store  # late import: sessions imports nothing from tools

    summary = " ".join(str(summary).split())
    if not 10 <= len(summary) <= 500:
        raise ValueError("summary must be 10-500 characters describing the problem")
    if order_id:
        order_id = _find(order_id, customer_id)["order_id"]
    ticket = get_session_store().create_ticket(session_id, customer_id, summary, order_id,
                                               limit=get_settings().max_tickets_per_session)
    if ticket is None:
        return {"created": False, "why": "a ticket was already raised in this conversation - give its number again"}
    return {"created": True, "ticket_id": ticket, "reply_within": "24 hours", "hours": "9am-9pm, every day"}


TOOLS = {t.name: t for t in (get_order_status, list_my_orders, get_delivery_estimate, check_return_eligibility,
                             search_policy, search_products, create_support_ticket)}

# Arguments the SERVER fills in. Whatever the model sends for these is overwritten.
INJECTED = {"customer_id", "session_id"}
