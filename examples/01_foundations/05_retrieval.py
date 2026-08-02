import json
import os
from pathlib import Path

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


def search_knowledge_base(query: str) -> str:
    """Load and return the knowledge base content."""

    kb_path = Path(__file__).parent / "kb.json"

    with kb_path.open("r", encoding="utf-8") as file:
        knowledge_base = json.load(file)

    return json.dumps(knowledge_base, indent=2)


search_kb_tool = {
    "type": "function",
    "name": "search_knowledge_base",
    "description": ("Retrieve information from the company's internal knowledge base."),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The user's question to search for.",
            }
        },
        "required": ["query"],
    },
}

interaction = client.interactions.create(
    model=MODEL_NAME,
    input="What is the return policy?",
    tools=[search_kb_tool],
)
print(interaction)

# from pprint import pprint

# pprint(interaction.model_dump())

for step in interaction.steps:
    if step.type != "function_call":
        continue

    print(f"Function to call: {step.name}")
    print(f"Arguments: {step.arguments}")

    if step.name != "search_knowledge_base":
        raise RuntimeError(f"Unknown function requested: {step.name}")

    knowledge_base = search_knowledge_base(**step.arguments)

    print("\nKnowledge base result:\n")
    print(knowledge_base)

    final_interaction = client.interactions.create(
        model=MODEL_NAME,
        input=[
            {
                "type": "function_result",
                "name": step.name,
                "call_id": step.id,
                "result": [
                    {
                        "type": "text",
                        "text": knowledge_base,
                    }
                ],
            }
        ],
        tools=[search_kb_tool],
        previous_interaction_id=interaction.id,
    )

    print("\nFinal response:\n")
    print(final_interaction.output_text)
