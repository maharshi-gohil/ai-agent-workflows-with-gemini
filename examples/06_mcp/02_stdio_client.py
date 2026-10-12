import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER_PATH = Path(__file__).resolve().parent / "01_tool_server.py"

server_parameters = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_PATH)],
)


async def main() -> None:
    async with Client(server_parameters) as client:
        result = await client.list_tools()

        for tool in result.tools:
            print(f"Tool: {tool.name}")
            print(f"Description: {tool.description}")
            print(f"Input schema: {tool.input_schema}")

            call_result = await client.call_tool(
                "add",
                {"a": 2, "b": 3},
            )

            print(f"Tool error: {call_result.is_error}")
            print(f"Result: {call_result.structured_content}")


if __name__ == "__main__":
    asyncio.run(main())