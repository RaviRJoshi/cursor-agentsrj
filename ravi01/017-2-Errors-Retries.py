"""
017-2-Errors-Retries.py

Minimal customer-support example (based on @capstone/01-customer-support.py)
focused on the errors that can happen in an agent run and how to retry them.

Shows:
  1. Business errors - a tool returns an error status (order_not_found /
     customer_mismatch) instead of raising. These are permanent, so no retry.
  2. Transient exceptions - a tool raises (simulated outage); the caller
     retries the run until the dependency recovers.
  3. Guardrail trips - an input guardrail blocks the request before the agent runs.
  4. Turn limits - max_turns exceeded is surfaced as an error.
"""

import time

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    ItemHelpers,
    MaxTurnsExceeded,
    MessageOutputItem,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
    function_tool,
    input_guardrail,
)

MODEL = "gpt-6-luna"

# ----------------------------------------------------------------
# Simulated order store
# ----------------------------------------------------------------

ORDERS = {
    "12345": {"customer_id": "CUST-001", "status": "shipped", "amount": "80.00"},
    "12346": {"customer_id": "CUST-002", "status": "processing", "amount": "45.50"},
}

# Fail the first TRANSIENT_FAILURES calls to mimic a transient outage,
# then recover. Retries make the difference here.
TRANSIENT_FAILURES = 2
_lookup_calls = 0


# ----------------------------------------------------------------
# Tools
# ----------------------------------------------------------------

@function_tool
def lookup_order(order_id: str, customer_id: str) -> dict:
    """Look up an order's status.

    Raises ConnectionError while the billing service is "down" (the first
    TRANSIENT_FAILURES calls). Afterwards returns either an ok result or a
    business-error status the agent must interpret - no retry helps those.
    """
    global _lookup_calls
    _lookup_calls += 1
    if _lookup_calls <= TRANSIENT_FAILURES:
        raise ConnectionError("billing service temporarily unavailable")

    order = ORDERS.get(order_id)
    if order is None:
        return {"status": "order_not_found", "order_id": order_id}
    if order["customer_id"] != customer_id:
        return {
            "status": "customer_mismatch",
            "order_id": order_id,
            "message": "The order does not belong to the supplied customer ID.",
        }
    return {
        "status": "ok",
        "order_id": order_id,
        "order_status": order["status"],
        "amount": order["amount"],
    }


# ----------------------------------------------------------------
# Guardrail
# ----------------------------------------------------------------

@input_guardrail
async def block_non_support(ctx, agent, user_input) -> GuardrailFunctionOutput:
    """Reject anything that is not an order/billing request."""
    looks_like_support = any(
        word in str(user_input).lower()
        for word in ("order", "billing", "bill", "invoice", "charge")
    )
    return GuardrailFunctionOutput(
        output_info={"supported": looks_like_support},
        tripwire_triggered=not looks_like_support,
    )


# ----------------------------------------------------------------
# Agent
# ----------------------------------------------------------------

support_agent = Agent(
    name="Support",
    model=MODEL,
    instructions=(
        "You are a customer-support agent. Use lookup_order to answer order/"
        "billing questions. Report the tool's status exactly - do not invent "
        "order information. If the status is order_not_found or "
        "customer_mismatch, tell the customer to verify the IDs."
    ),
    tools=[lookup_order],
    input_guardrails=[block_non_support],
)


# ----------------------------------------------------------------
# Retry helper
# ----------------------------------------------------------------

def run_with_retry(agent, user_input, max_retries: int = 3, delay: float = 0.0):
    """Run the agent, retrying on transient exceptions only.

    Returns (result, error). One of them is None.
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            result = Runner.run_sync(agent, user_input, max_turns=10)
            return result, None
        except ConnectionError as exc:
            # Transient: worth retrying.
            last_error = exc
            print(f"    [retry {attempt}/{max_retries}] "
                  f"{type(exc).__name__}: {exc}")
            if attempt < max_retries:
                time.sleep(delay)
        except MaxTurnsExceeded as exc:
            # Permanent for this input: retrying will not help.
            last_error = exc
            print(f"    [error] {type(exc).__name__}: {exc}")
            break
        except InputGuardrailTripwireTriggered as exc:
            # Guardrail trips are not retried; surface them as-is.
            return None, exc
    return None, last_error


# ----------------------------------------------------------------
# Output rendering
# ----------------------------------------------------------------

def render_result(result) -> None:
    for item in result.new_items:
        match item:
            case MessageOutputItem():
                print("    >", ItemHelpers.text_message_output(item))
            case ToolCallItem():
                print("    [tool call]", getattr(item.raw_item, "name", item.type))
            case ToolCallOutputItem():
                print("    [tool output]", item.output)
            case _:
                print("    [item]", item.type)
    print("    final:", result.final_output)


# ----------------------------------------------------------------
# Use cases
# ----------------------------------------------------------------

CASES = [
    (
        "valid order - transient outage, retry succeeds",
        "My customer ID is CUST-001 and order ID is 12345.",
    ),
    (
        "unknown order - business error status, no retry",
        "Look up order 99999 for customer CUST-001.",
    ),
    (
        "customer mismatch - business error status, no retry",
        "Show order 12345. My customer ID is CUST-002.",
    ),
    (
        "guardrail blocked - non-support input, no agent run",
        "Give me a chocolate cake recipe.",
    ),
]


def main() -> None:
    for index, (title, customer_message) in enumerate(CASES, start=1):
        print("=" * 70)
        print(f"CASE {index}: {title}")
        print(f"CUSTOMER: {customer_message}")

        result, error = run_with_retry(support_agent, customer_message,
                                       max_retries=3, delay=0.0)

        if error is not None:
            if isinstance(error, InputGuardrailTripwireTriggered):
                info = error.guardrail_result.output.output_info
                print("    BLOCKED BY INPUT GUARDRAIL:", info)
            else:
                print("    RUN FAILED:", type(error).__name__, "-", error)
            continue

        render_result(result)


if __name__ == "__main__":
    main()
