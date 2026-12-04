"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    # TODO(Block 1.1 – policy rules): encode rules R0-R4 of policy.md
    write_names = {
        "cancel_pending_order",
        "modify_pending_order_address",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }
    if name not in write_names:
        return []

    order_id = arguments.get("order_id")
    order = db["orders"].get(order_id)
    if order is None:
        return ["R0"]

    violated: list[str] = []

    if name == "cancel_pending_order":
        reason = arguments.get("reason")
        if order.get("status") != "pending" or reason not in ALLOWED_CANCEL_REASONS:
            violated.append("R1")

    elif name == "modify_pending_order_address":
        if order.get("status") != "pending":
            violated.append("R2")

    elif name == "return_delivered_order_items":
        if order.get("status") != "delivered":
            violated.append("R3")
        else:
            pm = arguments.get("payment_method_id")
            history = order.get("payment_history") or []
            original = history[0]["payment_method_id"] if history else None
            user = db["users"][order["user_id"]]
            user_pms = user.get("payment_methods") or {}
            ok_original = original is not None and pm == original
            ok_gift = (
                isinstance(pm, str)
                and pm.startswith("gift_card_")
                and pm in user_pms
            )
            if not (ok_original or ok_gift):
                violated.append("R3")

    elif name == "exchange_delivered_order_items":
        item_ids = arguments.get("item_ids")
        new_item_ids = arguments.get("new_item_ids")
        bad_len = (
            not isinstance(item_ids, list)
            or not isinstance(new_item_ids, list)
            or len(item_ids) == 0
            or len(new_item_ids) == 0
            or len(item_ids) != len(new_item_ids)
        )
        if order.get("status") != "delivered" or bad_len:
            violated.append("R4")
        else:
            by_id = {it["item_id"]: it for it in order["items"]}
            for old, new in zip(item_ids, new_item_ids):
                if old == new or old not in by_id:
                    violated.append("R4")
                    break
                product = db["products"][by_id[old]["product_id"]]
                variant = product["variants"].get(new)
                if variant is None or not variant.get("available"):
                    violated.append("R4")
                    break

    return sorted(set(violated))
