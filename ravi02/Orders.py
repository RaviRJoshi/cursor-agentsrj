"""
Orders.py

Simulated in-memory order database for tests.

Contains two Pydantic models:

- Order: an order header (billing amounts, customer, currency)
- OrderItem: a line item belonging to an order

and the `Orders` repository, which simulates a small database with
orders and order items. Import it in tests or agent example scripts:

    from Orders import Orders

    db = Orders()
    order = db.get_order("12345")
    items = db.get_order_items("12345")
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field

__all__ = ["Order", "OrderItem", "Orders"]


# --------------------------------------------------
# 1. Domain models
# --------------------------------------------------

class OrderItem(BaseModel):
    item_id: str
    order_id: str

    sku: str
    product_name: str

    quantity: int = Field(gt=0)
    unit_price: Decimal = Field(ge=Decimal("0.00"))

    @property
    def line_total(self) -> Decimal:
        return self.unit_price * self.quantity


class Order(BaseModel):
    order_id: str
    customer_id: str

    billed_amount: Decimal = Field(ge=Decimal("0.00"))
    expected_amount: Decimal = Field(ge=Decimal("0.00"))
    currency: str = "USD"

    @property
    def difference(self) -> Decimal:
        return self.billed_amount - self.expected_amount

    @property
    def is_overcharged(self) -> bool:
        return self.difference > Decimal("0.00")


# --------------------------------------------------
# 2. Simulated orders database
# --------------------------------------------------

class Orders:
    """In-memory repository simulating a database of orders and order items.

    The repository loads a small set of seed records on construction.
    Tests can read from it directly, add/remove records, or call
    `reset()` to restore the seed data between test cases.
    """

    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        self._order_items: dict[str, OrderItem] = {}
        self.reset()

    # --------------------------------------------------
    # Seed data
    # --------------------------------------------------

    def reset(self) -> None:
        """Restore the simulated database to its original seed records."""

        self._orders = {
            order.order_id: order for order in self._seed_orders()
        }
        self._order_items = {
            item.item_id: item for item in self._seed_order_items()
        }

    @staticmethod
    def _seed_orders() -> list[Order]:
        return [
            Order(
                order_id="12345",
                customer_id="CUST-001",
                billed_amount=Decimal("100.00"),
                expected_amount=Decimal("80.00"),
            ),
            Order(
                order_id="12346",
                customer_id="CUST-002",
                billed_amount=Decimal("80.00"),
                expected_amount=Decimal("80.00"),
            ),
        ]

    @staticmethod
    def _seed_order_items() -> list[OrderItem]:
        return [
            # Order 12345: 2 x 40.00 = 80.00 plus 1 x 20.00 fee = 100.00 billed
            OrderItem(
                item_id="ITEM-1001",
                order_id="12345",
                sku="WIDGET-A",
                product_name="Widget A",
                quantity=2,
                unit_price=Decimal("40.00"),
            ),
            OrderItem(
                item_id="ITEM-1002",
                order_id="12345",
                sku="SETUP-FEE",
                product_name="Setup fee",
                quantity=1,
                unit_price=Decimal("20.00"),
            ),
            # Order 12346: 2 x 40.00 = 80.00 billed
            OrderItem(
                item_id="ITEM-2001",
                order_id="12346",
                sku="WIDGET-A",
                product_name="Widget A",
                quantity=2,
                unit_price=Decimal("40.00"),
            ),
        ]

    # --------------------------------------------------
    # Order queries
    # --------------------------------------------------

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def list_orders(self) -> list[Order]:
        return list(self._orders.values())

    def find_orders_by_customer(self, customer_id: str) -> list[Order]:
        return [
            order
            for order in self._orders.values()
            if order.customer_id == customer_id
        ]

    def order_exists(self, order_id: str) -> bool:
        return order_id in self._orders

    # --------------------------------------------------
    # Order item queries
    # --------------------------------------------------

    def get_order_item(self, item_id: str) -> OrderItem | None:
        return self._order_items.get(item_id)

    def get_order_items(self, order_id: str) -> list[OrderItem]:
        return [
            item
            for item in self._order_items.values()
            if item.order_id == order_id
        ]

    def list_order_items(self) -> list[OrderItem]:
        return list(self._order_items.values())

    def calculate_items_total(self, order_id: str) -> Decimal:
        """Sum the line totals of all items belonging to an order."""

        return sum(
            (item.line_total for item in self.get_order_items(order_id)),
            start=Decimal("0.00"),
        )

    # --------------------------------------------------
    # Mutations (useful for setting up test scenarios)
    # --------------------------------------------------

    def add_order(self, order: Order) -> Order:
        """Insert or replace an order (upsert)."""

        self._orders[order.order_id] = order
        return order

    def add_order_item(self, item: OrderItem) -> OrderItem:
        """Insert or replace an order item (upsert)."""

        self._order_items[item.item_id] = item
        return item

    def delete_order(self, order_id: str) -> bool:
        """Delete an order and its items. Returns True if it existed."""

        if order_id not in self._orders:
            return False

        del self._orders[order_id]

        item_ids = [
            item_id
            for item_id, item in self._order_items.items()
            if item.order_id == order_id
        ]
        for item_id in item_ids:
            del self._order_items[item_id]

        return True

    def delete_order_item(self, item_id: str) -> bool:
        """Delete a single order item. Returns True if it existed."""

        return self._order_items.pop(item_id, None) is not None
