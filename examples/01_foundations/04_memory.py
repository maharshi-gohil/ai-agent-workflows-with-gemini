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

first_interaction = client.interactions.create(
    model=MODEL_NAME,
    input="My favorite programming language is Python.",
)

print("\nFirst response:\n")
print(first_interaction.output_text)

second_interaction = client.interactions.create(
    model=MODEL_NAME,
    input="What is my favorite programming language?",
    previous_interaction_id=first_interaction.id,
)

print("\nSecond response:\n")
print(second_interaction.output_text)

third_interaction = client.interactions.create(
    model=MODEL_NAME,
    input="Recommend a web framework that works well with it.",
    previous_interaction_id=second_interaction.id,
)

print("\nThird response:\n")
print(third_interaction.output_text)

new_interaction = client.interactions.create(
    model=MODEL_NAME,
    input="Recommend a web framework that works well with it.",
)

print("\nResponse without memory:\n")
print(new_interaction.output_text)