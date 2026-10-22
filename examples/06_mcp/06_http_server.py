import os

from mcp.server import MCPServer

server = MCPServer("HTTP Calculator")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


if __name__ == "__main__":
    try:
        server.run(
            transport="streamable-http",
            host=os.getenv("MCP_HOST", "127.0.0.1"),
            port=8000,
        )
    except KeyboardInterrupt:
        print("Server stopped.")