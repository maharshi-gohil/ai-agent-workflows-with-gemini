import os

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

MODEL_NAME = "gemini-3.1-flash-lite"

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found."
        "ADD it to project's .env file." 
    )
    
client = genai.Client(api_key=api_key)

class CalendarEvent(BaseModel):
    name : str = Field(
        description="The name or title of the event."
    )
    
    date : str = Field(
        description="The date or time when the event takes place."
    )
    
    participants : list[str] = Field(
        description="A list of people attending the event."
    )
    
prompt = """
Alice and Bob are going to science fair tomorrow at 10AM.
"""

interaction = client.interactions.create(
    model=MODEL_NAME,
    input=prompt,
    response_format={
        "type" : "text",
        "mime_type" : "application/json",
        "schema" : CalendarEvent.model_json_schema(),
    },
    
)

event = CalendarEvent.model_validate_json(
    interaction.output_text
)

print("\nStructured event:\n")
print(f"Name: {event.name}")
print(f"Date: {event.date}")
print(f"Participants: {event.participants}")