import logging
import os
from datetime import datetime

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
# Define the data models for each stage
# --------------------------------------------------------------


class EventExtraction(BaseModel):
    """Stores the initial assessment of a possible calendar event."""

    description: str = Field(
        description=(
            "The user's event request, preserving all relevant scheduling details."
        )
    )
    is_calendar_event: bool = Field(
        description="Whether the user's request describes a calendar event."
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence that the request describes a calendar event.",
    )


class EventDetails(BaseModel):
    """Stores the scheduling details extracted from a calendar request."""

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


class EventConfirmation(BaseModel):
    """Stores the confirmation generated for a calendar event."""

    confirmation_message: str = Field(
        description="A natural-language confirmation of the event details."
    )


# --------------------------------------------------------------
# Define the functions
# --------------------------------------------------------------


def extract_event_info(user_input: str) -> EventExtraction:
    """Determines whether the user's request describes a calendar event."""

    logger.info("Starting event extraction analysis")
    logger.debug("Input text: %s", user_input)

    today = datetime.now().astimezone()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            f"{date_context} "
            "Analyze whether the user's request describes a calendar event. "
            "Preserve all relevant scheduling details in the description."
        ),
        input=user_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EventExtraction.model_json_schema(),
        },
    )
    result = EventExtraction.model_validate_json(interaction.output_text)

    logger.info(
        "Extraction complete - Is calendar event: %s, Confidence: %.2f",
        result.is_calendar_event,
        result.confidence_score,
    )

    return result


def parse_event_details(description: str) -> EventDetails:
    """Extracts scheduling details from a calendar event description."""

    logger.info("Starting event details parsing")

    today = datetime.now().astimezone()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            f"{date_context} "
            "Extract the scheduling details from the calendar event description. "
            "Resolve relative dates such as 'tomorrow' or 'next Tuesday' when possible."
        ),
        input=description,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EventDetails.model_json_schema(),
        },
    )
    result = EventDetails.model_validate_json(interaction.output_text)

    logger.info(
        "Parsed event details - Name: %s, Date: %s, Duration: %d min",
        result.name,
        result.date,
        result.duration_minutes,
    )
    logger.debug("Participants: %s", ", ".join(result.participants))

    return result


def generate_confirmation(event_details: EventDetails) -> EventConfirmation:
    """Generates a natural-language confirmation for a calendar event."""

    logger.info("Generating confirmation message")

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=(
            "Generate a natural-language confirmation message for the calendar event. "
            "Do not add details that are not present in the event information."
        ),
        input=event_details.model_dump_json(),
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EventConfirmation.model_json_schema(),
        },
    )
    result = EventConfirmation.model_validate_json(interaction.output_text)

    logger.info("Confirmation message generated successfully")

    return result


# --------------------------------------------------------------
# Chain the functions together
# --------------------------------------------------------------


def process_calendar_request(user_input: str) -> EventConfirmation | None:
    """Processes a calendar request through the complete prompt chain."""

    logger.info("Processing calendar request")

    initial_extraction = extract_event_info(user_input)

    if (
        not initial_extraction.is_calendar_event
        or initial_extraction.confidence_score < 0.7
    ):
        logger.warning(
            "Gate check failed - Is calendar event: %s, Confidence: %.2f",
            initial_extraction.is_calendar_event,
            initial_extraction.confidence_score,
        )
        return None

    logger.info("Gate check passed, proceeding with event processing")

    event_details = parse_event_details(initial_extraction.description)

    confirmation = generate_confirmation(event_details)

    logger.info("Calendar request processing completed successfully")

    return confirmation


# --------------------------------------------------------------
# Test the chain with a valid input
# --------------------------------------------------------------

user_input = (
    "Let's schedule a 1h team meeting next Tuesday at 2pm "
    "with Alice and Bob to discuss the project roadmap."
)

result = process_calendar_request(user_input)

if result:
    print(f"Confirmation: {result.confirmation_message}")
else:
    print("This doesn't appear to be a calendar event request.")

# --------------------------------------------------------------
# Test the chain with an invalid input
# --------------------------------------------------------------

user_input = "Can you send an email to Alice and Bob about the project roadmap?"

result = process_calendar_request(user_input)

if result:
    print(f"Confirmation: {result.confirmation_message}")
else:
    print("This doesn't appear to be a calendar event request.")