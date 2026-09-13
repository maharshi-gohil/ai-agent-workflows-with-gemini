"""
Coding agent: Demonstrates a Gemini-driven agent loop with filesystem tools,
workspace boundaries, protected paths, and human-approved edits.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

MODEL_NAME = "gemini-3.1-flash-lite"
MAX_AGENT_STEPS = 10

PROTECTED_NAMES = {
    ".git",
    "credentials.json",
    "secrets",
}

PROTECTED_SUFFIXES = {
    ".pem",
    ".key",
}

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Add it to the project's .env file."
    )

client = genai.Client(api_key=api_key)

SYSTEM_INSTRUCTION = """
You are a coding agent working inside a user-selected project workspace.

Use the available filesystem tools when you need to inspect or modify the project.
Use paths relative to the workspace root.

Inspect relevant files before proposing changes when their current contents matter.
Do not assume a file was read, listed, or edited unless a tool result confirms it.

Some paths may be unavailable because Python enforces workspace and protected-file
policies. If a tool request is denied, respect the result and do not claim access.

File edits require human approval. If an edit is rejected, respect the decision
and do not claim that the modification occurred.

When the user's request can be answered without using a tool, respond directly.
"""


def is_protected_path(path: Path) -> bool:
    """Return True if any part of the path matches the protected-file policy."""

    for part in path.parts:
        normalized_part = part.lower()

        if normalized_part in PROTECTED_NAMES:
            return True
        if normalized_part == ".env" or normalized_part.startswith(".env."):
            return True
        if Path(normalized_part).suffix in PROTECTED_SUFFIXES:
            return True

    return False


def resolve_workspace_path(workspace_root: Path, requested_path: str) -> Path:
    """Resolve a requested path and enforce workspace and protected-path rules."""

    workspace_root = workspace_root.resolve()
    candidate = (workspace_root / requested_path).resolve()

    try:
        relative_path = candidate.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"Path is outside the workspace: {requested_path}") from exc

    if is_protected_path(relative_path):
        raise PermissionError(f"Access denied to protected path: {requested_path}")
    return candidate


def list_files(workspace_root: Path, path: str = ".") -> str:
    """List allowed files and directories at a path inside the workspace."""

    directory = resolve_workspace_path(workspace_root, path)

    if not directory.exists():
        return f"Path not found: {path}"

    if not directory.is_dir():
        return f"Not a directory: {path}"

    items = []

    for item in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
        if is_protected_path(Path(item.name)):
            continue

        label = "[DIR]" if item.is_dir() else "[FILE]"
        items.append(f"{label} {item.name}")

    if not items:
        return f"Empty directory: {path}"

    return f"Contents of {path}:\n" + "\n".join(items)


def read_file(workspace_root: Path, path: str) -> str:
    """Read and return the contents of an allowed file inside the workspace."""

    file_path = resolve_workspace_path(workspace_root, path)

    if not file_path.exists():
        return f"File not found: {path}"

    if not file_path.is_file():
        return f"Not a file: {path}"

    content = file_path.read_text(encoding="utf-8")

    if not content:
        return f"File is empty: {path}"

    return content


def request_edit_approval(path: str, old_text: str, new_text: str) -> bool:
    """Ask the user whether a proposed file edit should be applied."""

    print(f"\nProposed edit: {path}")
    print("\n--- Old text ---")
    print(old_text)
    print("\n--- New text ---")
    print(new_text)

    response = input("\nApprove edit? [y/N]: ").strip().lower()

    return response == "y"


def edit_file(
    workspace_root: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace exact text in an allowed file after human approval."""

    file_path = resolve_workspace_path(workspace_root, path)

    if not file_path.exists():
        return f"File not found: {path}"

    if not file_path.is_file():
        return f"Not a file: {path}"

    content = file_path.read_text(encoding="utf-8")

    if old_text not in content:
        return f"Text not found in file: {path}"

    if not request_edit_approval(path, old_text, new_text):
        return f"Edit rejected by user: {path}"

    updated_content = content.replace(old_text, new_text, 1)

    file_path.write_text(updated_content, encoding="utf-8")

    return f"Successfully edited: {path}"


TOOLS = [
    {
        "type": "function",
        "name": "list_files",
        "description": "List allowed files and directories inside the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Directory path relative to the workspace root. "
                        "Use '.' for the workspace root."
                    ),
                },
            },
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read the contents of an allowed file inside the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace root.",
                },
            },
            "required": ["path"],
        },
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": (
            "Replace an exact piece of text in an existing allowed file. "
            "The edit requires human approval before the file is modified."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace root.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text to replace.",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
]


def execute_tool(
    workspace_root: Path,
    tool_name: str,
    arguments: dict[str, str],
) -> str:
    """Execute a requested tool using the trusted workspace root."""

    try:
        if tool_name == "list_files":
            return list_files(
                workspace_root,
                arguments.get("path", "."),
            )

        if tool_name == "read_file":
            return read_file(
                workspace_root,
                arguments["path"],
            )

        if tool_name == "edit_file":
            return edit_file(
                workspace_root,
                arguments["path"],
                arguments["old_text"],
                arguments["new_text"],
            )

        return f"Unknown tool: {tool_name}"

    except KeyError as exc:
        return f"Missing tool argument: {exc.args[0]}"

    except (ValueError, PermissionError) as exc:
        return f"Tool error: {exc}"


def run_agent_turn(
    workspace_root: Path,
    user_input: str,
    previous_interaction_id: str | None = None,
) -> tuple[str, str]:
    """Run one user turn through the coding agent."""

    rejected_edits: set[tuple[str, str, str]] = set()

    interaction = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION,
        input=user_input,
        tools=TOOLS,
        previous_interaction_id=previous_interaction_id,
    )

    for _ in range(MAX_AGENT_STEPS):
        function_calls = [
            step for step in interaction.steps if step.type == "function_call"
        ]

        if not function_calls:
            return interaction.output_text, interaction.id

        function_results = []

        for function_call in function_calls:
            arguments = function_call.arguments

            if function_call.name == "edit_file" and all(
                key in arguments for key in ("path", "old_text", "new_text")
            ):
                edit_signature = (
                    arguments["path"],
                    arguments["old_text"],
                    arguments["new_text"],
                )

                if edit_signature in rejected_edits:
                    result = (
                        "This exact edit was already rejected by the user "
                        "during this turn."
                    )
                else:
                    result = execute_tool(
                        workspace_root,
                        function_call.name,
                        arguments,
                    )

                    if result.startswith("Edit rejected by user:"):
                        rejected_edits.add(edit_signature)

            else:
                result = execute_tool(
                    workspace_root,
                    function_call.name,
                    arguments,
                )

            function_results.append(
                {
                    "type": "function_result",
                    "name": function_call.name,
                    "call_id": function_call.id,
                    "result": [
                        {
                            "type": "text",
                            "text": result,
                        }
                    ],
                }
            )

        interaction = client.interactions.create(
            model=MODEL_NAME,
            system_instruction=SYSTEM_INSTRUCTION,
            input=function_results,
            tools=TOOLS,
            previous_interaction_id=interaction.id,
        )

    final_function_calls = [
        step for step in interaction.steps if step.type == "function_call"
    ]

    if not final_function_calls:
        return interaction.output_text, interaction.id
    return (
        f"Agent stopped after reaching the {MAX_AGENT_STEPS}-step limit.",
        interaction.id,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the coding agent."""

    parser = argparse.ArgumentParser(
        description="Run the coding agent against a selected workspace."
    )

    parser.add_argument(
        "workspace",
        help="Path to the workspace the coding agent may access.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the coding agent CLI."""

    args = parse_args()
    workspace_root = Path(args.workspace).resolve()

    if not workspace_root.is_dir():
        raise ValueError(f"Workspace must be an existing directory: {workspace_root}")

    print(f"Workspace: {workspace_root}")

    previous_interaction_id: str | None = None

    while True:
        user_input = input("\nUser: ").strip()

        if user_input.lower() in {"quit", "exit"}:
            break

        if not user_input:
            continue

        response, previous_interaction_id = run_agent_turn(
            workspace_root=workspace_root,
            user_input=user_input,
            previous_interaction_id=previous_interaction_id,
        )

        print(f"\nAgent: {response}")


if __name__ == "__main__":
    main()