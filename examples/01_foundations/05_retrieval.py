import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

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


class KnowledgeBaseResponse(BaseModel):
    answer: str = Field(description="The answer based only on the knowledge base.")
    source: int | None = Field(
        description=(
            "The ID of the knowledge-base record used for the answer, "
            "or null if the answer is not found."
        )
    )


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


def ask_knowledge_base(question: str) -> None:
    print(f"\nQuestion: {question}")
    interaction = client.interactions.create(
        model=MODEL_NAME,
        input=question,
        tools=[search_kb_tool],
    )
    # Uncomment to inspect the complete interaction returned by Gemini.
    # print(interaction)

    for step in interaction.steps:
        if step.type != "function_call":
            continue

        print(f"Function to call: {step.name}")
        print(f"Arguments: {step.arguments}")

        if step.name != "search_knowledge_base":
            raise RuntimeError(f"Unknown function requested: {step.name}")

        knowledge_base = search_knowledge_base(**step.arguments)

        # Uncomment to inspect the knowledge base before sending it back to Gemini.
        # print("\nKnowledge base result:\n")
        # print(knowledge_base)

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
            previous_interaction_id=interaction.id,
            generation_config={"tool_choice": "none"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": KnowledgeBaseResponse.model_json_schema(),
            },
        )

        structured_response = KnowledgeBaseResponse.model_validate_json(
            final_interaction.output_text
        )

        print(f"Answer: {structured_response.answer}")
        print(f"Source: {structured_response.source}")


ask_knowledge_base("What is the return policy?")
ask_knowledge_base("What is the warranty policy?")
