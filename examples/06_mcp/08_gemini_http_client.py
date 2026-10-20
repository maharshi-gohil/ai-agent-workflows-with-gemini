import asyncio

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import Client

SERVER_URL = "http://127.0.0.1:8000/mcp"
MODEL_NAME = "gemini-3.1-flash-lite"

QUESTION = "What is 27 plus 15? Use the available tool."

SYSTEM_INSTRUCTION = (
    "Use the available tools to answer the question. "
    "Base your final answer on the returned tool results."
)


async def main() -> None:
    load_dotenv()

    async with Client(SERVER_URL) as mcp_client:
        tools_result = await mcp_client.list_tools()
        tools_by_name = {tool.name: tool for tool in tools_result.tools}

        if not tools_by_name:
            raise RuntimeError("The MCP server exposed no tools.")

        declarations = []

        for tool in tools_result.tools:
            input_schema = dict(tool.input_schema)
            input_schema.pop("title", None)
            input_schema["additionalProperties"] = False

            declarations.append(
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=input_schema,
                )
            )

        gemini_tools = types.Tool(function_declarations=declarations)

        user_content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=QUESTION)],
        )

        async with genai.Client().aio as gemini_client:
            response = await gemini_client.models.generate_content(
                model=MODEL_NAME,
                contents=[user_content],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[gemini_tools],
                    automatic_function_calling=(
                        types.AutomaticFunctionCallingConfig(disable=True)
                    ),
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="ANY")
                    ),
                ),
            )

            if not response.function_calls:
                raise RuntimeError("Gemini did not return a function call.")

            if not response.candidates or response.candidates[0].content is None:
                raise RuntimeError("Gemini returned no model content.")

            model_content = response.candidates[0].content
            function_responses = []

            for function_call in response.function_calls:
                tool_name = function_call.name

                if tool_name not in tools_by_name:
                    raise ValueError(f"Unknown tool: {tool_name}")

                arguments = function_call.args or {}
                tool_definition = tools_by_name[tool_name]

                allowed_arguments = set(
                    tool_definition.input_schema.get("properties", {})
                )
                unexpected_arguments = set(arguments) - allowed_arguments

                if unexpected_arguments:
                    raise ValueError(
                        f"Unexpected arguments for {tool_name}: "
                        f"{sorted(unexpected_arguments)}"
                    )

                print(f"Requested tool: {tool_name}")
                print(f"Arguments: {arguments}")

                tool_result = await mcp_client.call_tool(
                    tool_name,
                    arguments,
                )

                if tool_result.is_error:
                    raise RuntimeError(f"MCP tool failed: {tool_result.content}")

                response_data = tool_result.structured_content

                if response_data is None:
                    raise RuntimeError(
                        f"Expected a structured result from {tool_name}."
                    )

                print(f"Tool result: {response_data}")

                function_responses.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=function_call.id,
                            name=tool_name,
                            response=response_data,
                        )
                    )
                )

            final_response = await gemini_client.models.generate_content(
                model=MODEL_NAME,
                contents=[
                    user_content,
                    model_content,
                    types.Content(
                        role="tool",
                        parts=function_responses,
                    ),
                ],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[gemini_tools],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="NONE")
                    ),
                ),
            )

            if final_response.function_calls:
                raise RuntimeError(
                    "Gemini requested another tool instead of a final answer."
                )

            answer = final_response.text

            if not answer or not answer.strip():
                raise RuntimeError("Gemini returned no final answer.")

            print(f"Final answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())