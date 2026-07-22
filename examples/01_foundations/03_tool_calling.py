import json
import os

import requests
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


def get_current_weather(
    latitude: float,
    longitude: float,
) -> dict[str, object]:
    """Retrieve the current weather for the given coordinates."""
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m",
        },
        timeout=10,
    )
    response.raise_for_status()

    data = response.json()
    return data["current"]


get_current_weather_declaration = {
    "type": "function",
    "name": "get_current_weather",
    "description": (
        "Retrieve the current temperature and wind speed "
        "for the given geographic coordinates."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "latitude": {
                "type": "number",
                "description": "Latitude in decimal degrees, from -90 to 90.",
            },
            "longitude": {
                "type": "number",
                "description": "Longitude in decimal degrees, from -180 to 180.",
            },
        },
        "required": ["latitude", "longitude"],
    },
}

user_prompt = "What is the weather like in Ahmedabad today?"

interaction = client.interactions.create(
    model=MODEL_NAME,
    input=user_prompt,
    tools=[get_current_weather_declaration],
)

for step in interaction.steps:
    if step.type == "function_call":
        print(f"Function to call: {step.name}")
        print(f"Arguments: {step.arguments}")

        if step.name != "get_current_weather":
            raise RuntimeError(f"Unknown function requested: {step.name}")

        weather_data = get_current_weather(**step.arguments)
        print(f"Function result: {weather_data}")

        final_interaction = client.interactions.create(
            model=MODEL_NAME,
            input=[
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": [{"type": "text", "text": json.dumps(weather_data)}],
                }
            ],
            tools=[get_current_weather_declaration],
            previous_interaction_id=interaction.id,
        )

        print(final_interaction.output_text)
