import logging
import os
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-3.1-flash-lite"

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Add it to the project's .env file."
    )

client = genai.Client(api_key=api_key)

# --------------------------------------------------------------
# Define the data models for routing and responses
# --------------------------------------------------------------


class CalendarRequestType(BaseModel):
    """Routing decision for a calendar request."""

    request_type: Literal["new_event", "modify_event", "other"] = Field(
        description="Type of calendar request being made."
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the routing decision.",
    )


class NewEventDetails(BaseModel):
    """Stores the scheduling details for a new calendar event."""

    name: str = Field(description="A clear name for the calendar event.")
    date: str = Field(
        description=(
            "The resolved event date and time in ISO 8601 format. "
            "Preserve the user's wording when it cannot be fully resolved."
        ),
    )
    duration_minutes: int = Field(
        gt=0,
        description="The expected duration of the event in minutes.",
    )
    participants: list[str] = Field(
        description="The names of people participating in the event."
    )


class Change(BaseModel):
    """Represents one field change requested for an existing event."""

    field: str = Field(description="The event field that should be changed.")
    new_value: str = Field(description="The new value for that field.")


class ModifyEventDetails(BaseModel):
    """Stores the requested changes for an existing calendar event."""

    event_identifier: str = Field(
        description="Description used to identify the existing calendar event."
    )
    changes: list[Change] = Field(description="List of event field changes to make.")
    participants_to_add: list[str] = Field(
        description="Names of participants to add to the event."
    )
    participants_to_remove: list[str] = Field(
        description="Names of participants to remove from the event."
    )


class CalendarResponse(BaseModel):
    """Represents the result of processing a supported calendar request."""

    success: bool = Field(
        description="Whether the calendar request was processed successfully."
    )
    message: str = Field(description="User-friendly summary of the processed request.")


# --------------------------------------------------------------
# Define the routing and processing functions
# --------------------------------------------------------------


def route_calendar_request(user_input: str) -> CalendarRequestType:
    """Classify a user request and return the routing decision."""
    logger.info("Routing calendar request")

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            "Determine whether the user's request is to create a new calendar event, "
            "modify an existing calendar event, or something else."
        ),
        input=user_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CalendarRequestType.model_json_schema(),
        },
    )
    route_result = CalendarRequestType.model_validate_json(interaction.output_text)

    logger.info(
        "Request routed as %s with confidence %.2f",
        route_result.request_type,
        route_result.confidence_score,
    )

    return route_result


def handle_new_event(user_input: str) -> CalendarResponse:
    """Extract details for a new event and return a calendar response."""
    logger.info("Processing new event request")

    today = datetime.now().astimezone()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            f"{date_context} Extract the details needed to create a new calendar event."
        ),
        input=user_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": NewEventDetails.model_json_schema(),
        },
    )

    details = NewEventDetails.model_validate_json(interaction.output_text)

    logger.info("New event details: %s", details.model_dump_json())

    return CalendarResponse(
        success=True,
        message=(
            f"Processed new event request '{details.name}' for {details.date} "
            f"with {', '.join(details.participants)}."
        ),
    )


def handle_modify_event(user_input: str) -> CalendarResponse:
    """Extract requested changes for an existing calendar event."""
    logger.info("Processing event modification request")

    today = datetime.now().astimezone()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            f"{date_context} "
            "Extract the details needed to modify an existing calendar event."
        ),
        input=user_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": ModifyEventDetails.model_json_schema(),
        },
    )

    details = ModifyEventDetails.model_validate_json(interaction.output_text)

    logger.info("Event modification details: %s", details.model_dump_json())

    return CalendarResponse(
        success=True,
        message=(f"Processed modification request for '{details.event_identifier}'."),
    )


def process_calendar_request(user_input: str) -> CalendarResponse | None:
    """Route a calendar request to the appropriate handler."""
    logger.info("Processing calendar request")

    route_result = route_calendar_request(user_input)

    if route_result.confidence_score < 0.7:
        logger.warning(
            "Low routing confidence: %.2f",
            route_result.confidence_score,
        )
        return None

    if route_result.request_type == "new_event":
        return handle_new_event(user_input)

    if route_result.request_type == "modify_event":
        return handle_modify_event(user_input)

    logger.warning("Unsupported request type: %s", route_result.request_type)
    return None


# --------------------------------------------------------------
# Test the routing workflow
# --------------------------------------------------------------

new_event_input = (
    "Schedule a team meeting next Tuesday at 2 PM with Alice and Bob for 60 minutes."
)

result = process_calendar_request(new_event_input)

if result:
    print(result.model_dump_json(indent=2))


modify_event_input = (
    "Move the team meeting with Alice and Bob to Wednesday at 3 PM, "
    "add Charlie, and remove Bob."
)

result = process_calendar_request(modify_event_input)

if result:
    print(result.model_dump_json(indent=2))


invalid_input = "What's the weather like today?"

result = process_calendar_request(invalid_input)

if result is None:
    print("Request not recognized as a supported calendar operation.")