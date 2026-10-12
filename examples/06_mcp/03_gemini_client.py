import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import Client, StdioServerParameters

SERVER_PATH = Path(__file__).resolve().parent / "01_tool_server.py"
MODEL_NAME = "gemini-3.1-flash-lite"

server_parameters = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_PATH)],
)

load_dotenv()


async def main() -> None:
    async with Client(server_parameters) as mcp_client:
        result = await mcp_client.list_tools()

        declarations = []

        for tool in result.tools:
            declaration = types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.input_schema,
            )
            declarations.append(declaration)

        gemini_tools = types.Tool(function_declarations=declarations)

        with genai.Client() as gemini_client:
            response = await gemini_client.aio.models.generate_content(
                model=MODEL_NAME,
                contents="What is 27 plus 15? Use the available tool.",
                config=types.GenerateContentConfig(tools=[gemini_tools]),
            )

            if response.function_calls:
                available_tools = {tool.name for tool in result.tools}

                function_responses = []

                for function_call in response.function_calls:
                    if function_call.name not in available_tools:
                        raise ValueError(f"Unknown tool: {function_call.name}")

                    print(f"Requested tool: {function_call.name}")
                    print(f"Arguments: {function_call.args}")

                    tool_result = await mcp_client.call_tool(
                        function_call.name,
                        function_call.args or {},
                    )

                    print(f"Tool error: {tool_result.is_error}")
                    print(f"Tool result: {tool_result.structured_content}")

                    if tool_result.is_error:
                        raise RuntimeError(f"MCP tool failed: {tool_result.content}")

                    function_response = types.Part.from_function_response(
                        name=function_call.name,
                        response=tool_result.structured_content,
                    )

                    function_responses.append(function_response)

                final_response = await gemini_client.aio.models.generate_content(
                    model=MODEL_NAME,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text="What is 27 plus 15? Use the available tool."
                                )
                            ],
                        ),
                        response.candidates[0].content,
                        types.Content(role="tool", parts=function_responses),
                    ],
                    config=types.GenerateContentConfig(tools=[gemini_tools]),
                )

                print(f"Final answer: {final_response.text}")
            else:
                print(f"Gemini answered without requesting a tool: {response.text}")


if __name__ == "__main__":
    asyncio.run(main())