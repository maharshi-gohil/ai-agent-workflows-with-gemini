import json
from pathlib import Path

from mcp.server import MCPServer

KNOWLEDGE_PATH = Path(__file__).resolve().parent / "data" / "kb.json"

server = MCPServer("Company Knowledge Base")


@server.tool()
def get_knowledge_base() -> dict:
    """Read company policies on vacation, software licenses, remote work, expenses, and security incident reporting."""
    with KNOWLEDGE_PATH.open(encoding="utf-8") as file:
        entries = json.load(file)

    return {"entries": entries}


if __name__ == "__main__":
    server.run(transport="stdio")