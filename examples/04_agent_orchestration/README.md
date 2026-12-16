# Agent Orchestration

I used Dave Ebbelaar’s [Single-File AI Agent Tutorial](https://github.com/daveebbelaar/single-file-ai-agent-tutorial/tree/master) as a reference for the agent loop and filesystem tools. This version uses Gemini.

### Listing files

`list_files(".")` returns the immediate children of the selected workspace, excluding protected paths. To inspect a nested folder, ask the agent to call `list_files` with its relative path, such as `examples/06_mcp` when running from the repository root. The agent can process up to ten rounds of tool calls per turn.

This section demonstrates how an LLM can repeatedly interact with tools until a user task is complete.

This example introduces an **agent loop**:

```text
user request
↓
Gemini
↓
direct answer OR tool call
                 ↓
          Python executes tool
                 ↓
             tool result
                 ↓
              Gemini
                 ↓
       more tools required?
          /             \
        yes             no
         ↓               ↓
      repeat         final answer
```

## Example

### `01_coding_agent.py`

A small Gemini-powered coding agent that can inspect and modify files inside a user-selected project workspace.

The example is intentionally kept in a single file so the complete agent control flow can be studied from top to bottom.

It demonstrates:

* repeated model/tool orchestration
* multiple tool calls within an agent turn
* filesystem tools
* workspace isolation
* protected-file policies
* human approval before edits
* bounded agent execution
* rejected-edit tracking
* multi-turn conversation state
* a simple command-line interface

## Responsibility Boundaries

The example deliberately separates model reasoning from deterministic application control.

### Gemini

Gemini decides:

* whether a tool is needed
* which available tool may help
* which allowed path or operation to request
* whether additional tool calls are required
* how to synthesize tool results into a final response

### Python

Python controls:

* workspace resolution
* filesystem access
* protected-path enforcement
* tool execution
* edit application
* iteration limits
* conversation-state plumbing
* CLI behavior

### Human

The human controls consequential file changes.

Every proposed edit must be explicitly approved before Python writes it to disk.

## Available Tools

The agent currently exposes three filesystem capabilities:

```text
list_files
→ inspect files and directories

read_file
→ read an allowed text file

edit_file
→ replace exact text after human approval
```

The model does not directly access the filesystem. It can only request these capabilities.

## Workspace Safety

The workspace is selected when the program starts.

All requested paths are resolved relative to that workspace and checked before access.

Requests that escape the workspace are rejected.

Sensitive paths are also protected, including examples such as:

```text
.env
.env.*
.git/
secrets/
credentials.json
*.pem
*.key
```

Protection happens before file contents are read.

## Running the Agent

From the repository root:

```bash
python examples/04_agent_orchestration/01_coding_agent.py .
```

This uses the current repository as the workspace.

The same agent can also operate on another project:

```bash
python examples/04_agent_orchestration/01_coding_agent.py D:/Projects/project-a
```

For paths containing spaces:

```bash
python examples/04_agent_orchestration/01_coding_agent.py "D:/Projects/My Project"
```

The selected workspace is displayed when the agent starts.

Example interaction:

```text
Workspace: D:\Projects\project-a

User: list the files in the workspace root

Agent: ...

User: which of those are Python files?

Agent: ...

User: exit
```

The interaction ID from each Gemini turn is carried into the next turn so conversational context can continue across CLI messages.

## Why This Is Different From Basic Tool Calling

Basic function calling teaches:

```text
model
→ tool request
→ Python execution
→ result
→ model response
```

This example adds orchestration:

```text
model
→ tool
→ observation
→ model
→ another tool
→ observation
→ ...
→ final response
```

The important new capability is therefore not the filesystem tools themselves.

It is the **bounded agent loop that repeatedly coordinates model decisions with deterministic tool execution**.

## Educational Scope

This is intentionally an educational agent rather than a production coding system.

A production implementation would likely separate concerns such as:

```text
configuration
model provider
agent orchestration
tool registry
filesystem tools
security policy
approval workflow
persistence
logging and observability
tests
```

Keeping these pieces together here makes the complete control flow easier to understand before introducing a larger architecture.
