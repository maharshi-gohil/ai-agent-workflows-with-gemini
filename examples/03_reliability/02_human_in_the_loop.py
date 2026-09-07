"""
Human-in-the-loop: Requires human approval before a consequential action executes.
"""

import os

from dotenv import load_dotenv
from google import genai

MODEL_NAME = "gemini-3.1-flash-lite"

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Add it to the project's .env file."
    )

client = genai.Client(api_key=api_key)


def generate_email_draft(prompt: str) -> str:
    """Generate a customer-facing email draft."""

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            "Write a professional customer-facing email draft. "
            "Return only the email draft."
        ),
        input=prompt,
    )

    return interaction.output_text


def get_human_approval(draft: str) -> bool:
    """Pause the workflow and ask a human to approve the email draft."""

    print("\nProposed action: Send customer-facing email")
    print(f"\nGenerated draft:\n{draft}\n")

    response = input("Approve this action? (approve/reject): ")

    return response.strip().lower() == "approve"


def simulate_send_email(draft: str) -> None:
    """Simulate sending the approved email."""

    print("\nSIMULATED ACTION: Email sent.")
    print(f"\nEmail content:\n{draft}")


def human_in_the_loop(prompt: str) -> None:
    """Generate a draft and require human approval before the action."""

    draft = generate_email_draft(prompt)

    if get_human_approval(draft):
        simulate_send_email(draft)
    else:
        print("\nAction rejected. Simulated email send was not executed.")


if __name__ == "__main__":
    human_in_the_loop("Write an email apologizing to a customer for a delayed order.")