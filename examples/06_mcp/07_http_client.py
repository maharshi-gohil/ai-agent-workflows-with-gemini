import asyncio

from mcp import Client

SERVER_URL = "http://127.0.0.1:8000/mcp"


async def main() -> None:
    async with Client(SERVER_URL) as mcp_client:
        result = await mcp_client.list_tools()

        for tool in result.tools:
            print(f"Tool: {tool.name}")
            print(f"Description: {tool.description}")
            print(f"Input schema: {tool.input_schema}")

        tool_result = await mcp_client.call_tool(
            "add",
            {"a": 27, "b": 15},
        )

        if tool_result.is_error:
            raise RuntimeError(f"MCP tool failed: {tool_result.content}")

        print(f"Structured result: {tool_result.structured_content}")
        print(f"Content: {tool_result.content}")


if __name__ == "__main__":
    asyncio.run(main())