import os

from dotenv import load_dotenv
from google import genai


MODEL_NAME = "gemini-3.1-flash-lite"


def main() -> None:
    """Make a basic text-generation request to the Gemini API."""

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. "
            "Add it to the project's .env file."
        )

    client = genai.Client(api_key=api_key)

    interaction = client.interactions.create(
        model=MODEL_NAME,
        input="Write a short limerick about the Python programming language.",
    )

    print("Gemini response:\n")
    print(interaction.output_text)


if __name__ == "__main__":
    main()