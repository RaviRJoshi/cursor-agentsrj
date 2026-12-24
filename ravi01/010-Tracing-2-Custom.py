
import logging

from agents import Agent, Runner, custom_span, trace
from dotenv import load_dotenv

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)

def validate_customer(customer_id: str) -> bool:
    """Simulated customer validation."""
    with custom_span(
        "Validate Customer",
        data={"customer_id": customer_id}
    ):
        logger.info("Validating customer: %s", customer_id)

        # Simulated validation
        return customer_id == "CUST-1001"


def check_subscription(customer_id: str) -> str:
    """Simulated subscription lookup."""
    with custom_span(
        "Check Subscription",
        data={"customer_id": customer_id}
    ):
        logger.info("Checking subscription: %s", customer_id)

        # Simulated database result
        return "Premium"


def main() -> None:
    agent = Agent(
        name="Support Agent",
        model = "gpt-6-luna",
        instructions="""
        You are a customer support assistant.
        Answer briefly and professionally.
        """
    )

    customer_id = "CUST-1001"

    try:
        # Create one trace for the entire business workflow.
        with trace("Customer Support Workflow"):

            # Application-level operation 1
            if not validate_customer(customer_id):
                print("Invalid customer.")
                return

            # Application-level operation 2
            subscription = check_subscription(customer_id)

            # SDK automatically traces this agent execution.
            result = Runner.run_sync(
                agent,
                f"""
                Customer ID: {customer_id}
                Subscription: {subscription}

                Explain the benefits of this subscription.
                """
            )

            print("\nFinal Output:")
            print(result.final_output)

    except Exception:
        logger.exception("Customer support workflow failed.")
        raise


if __name__ == "__main__":
    main()
