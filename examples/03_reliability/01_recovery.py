"""
Recovery: Demonstrates retry, backoff, and fallback behavior when an operation fails.
"""

import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)


class TransientOperationError(RuntimeError):
    """Raised when an operation fails for a temporary, recoverable reason."""


def unreliable_operation(attempt: int, succeed_on_attempt: int) -> str:
    """Simulate an operation that temporarily fails before succeeding."""

    if attempt < succeed_on_attempt:
        raise TransientOperationError("Temporary service failure.")

    return "Operation succeeded."


def recover_operation(
    succeed_on_attempt: int,
    max_attempts: int = 3,
    initial_delay: float = 1.0,
) -> str:
    """Retry transient failures with backoff, then return a fallback."""
    delay = initial_delay

    for attempt in range(1, max_attempts + 1):
        try:
            return unreliable_operation(attempt, succeed_on_attempt)

        except TransientOperationError as error:
            logger.warning("Attempt %d failed: %s", attempt, error)

            if attempt == max_attempts:
                logger.error("Recovery exhausted. Using fallback.")
                return "Service temporarily unavailable. Please try again later."

            logger.info("Retrying in %.1f seconds...", delay)
            time.sleep(delay)
            delay *= 2


def run_recovery_success() -> None:
    """Run a case where retry recovery eventually succeeds."""
    result = recover_operation(succeed_on_attempt=3)

    print("Recovery Output:")
    print(result)


def run_recovery_fallback() -> None:
    """Run a case where recovery is exhausted and fallback is used."""
    result = recover_operation(succeed_on_attempt=4)

    print("\nFallback Output:")
    print(result)


def run_normal_success() -> None:
    """Run a case where the operation succeeds on the first attempt."""
    result = recover_operation(succeed_on_attempt=1)

    print("\nNormal Output:")
    print(result)


if __name__ == "__main__":
    run_recovery_success()
    run_recovery_fallback()
    run_normal_success()