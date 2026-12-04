"""Read access to the store's data. Tools go through this module and never touch the JSON directly.

Today the data is a JSON file. In a real deployment this module is the only thing that changes: the same methods
call the order service / database. Every order lookup is SCOPED to a customer - there is no "get any order".
"""
import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

from app.config import get_settings


@dataclass(frozen=True)
class Store:
    today: date
    customers: dict[str, dict]
    orders: dict[str, dict]
    products: list[dict]

    def customer_name(self, customer_id: str) -> str | None:
        c = self.customers.get(customer_id)
        return c["name"] if c else None

    def order_for(self, order_id: str, customer_id: str) -> dict | None:
        """The order if it exists AND belongs to this customer, else None.

        "Not yours" and "doesn't exist" look exactly the same from outside, so the assistant can't be used to find
        out which order numbers exist (enumeration).
        """
        o = self.orders.get(order_id)
        if o is None or o["customer_id"] != customer_id:
            return None
        return o

    def orders_of(self, customer_id: str) -> list[dict]:
        return sorted((o for o in self.orders.values() if o["customer_id"] == customer_id),
                      key=lambda o: o["ordered_on"], reverse=True)


def load_store(orders_file: Path, products_file: Path, today_override: str = "") -> Store:
    data = json.loads(orders_file.read_text(encoding="utf-8"))
    products = json.loads(products_file.read_text(encoding="utf-8"))["products"]
    today = date.fromisoformat(today_override or data["store_today"])
    return Store(today=today, customers=data["customers"], orders={o["order_id"]: o for o in data["orders"]},
                 products=products)


@lru_cache
def get_store() -> Store:
    s = get_settings()
    return load_store(s.orders_file, s.products_file, s.store_today)
