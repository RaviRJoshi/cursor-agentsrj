# OpenAI Agents SDK next steps

## User

I am learning OpenAI Agents SDK. Look at the files in  @ravi01/ directory. Those depict what I have learned so far. Please suggest next set of things in order for me to learn the SDK.

## Assistant

You’ve covered a lot of ground: agents, tools, handoffs, agent-as-tool, context, hooks, sessions, input/output guardrails, tracing, streaming, and structured tool returns. The main gaps now are the **run lifecycle and configuration**, **error/approval handling**, **tool-level guardrails**, **advanced sessions**, **MCP/hosted tools**, and **testing**.

Two quick fixes first:
- `013-Tool-Returns-and-Logging.py`: `on_tool_start` and `on_tool_end` are indented inside `on_agent_end`, so they never run.
- `010-Tracing-2-Custom.py`: uses `trace(...)` but never imports `trace` from `agents`.
- `0072-Parallel-Input_Agents.py` is empty — good spot for multiple parallel guardrails, or remove it.

## Next topics, in order

### 1. Run lifecycle and results — `014-Inspect-RunResult.py`
Learn what `Runner.run()` actually returns:
- `result.new_items` and the item types (`MessageOutputItem`, `ToolCallItem`, `ToolCallOutputItem`, `HandoffCallItem`, etc.)
- `result.final_output_as(YourModel)`
- `result.to_input_list()`
- `result.last_agent` and `result.last_response_id`
- `result.context_wrapper.usage` (requests, input/output/total tokens)
- `result.input_guardrail_results` / `output_guardrail_results`

This makes everything later easier to debug.

### 2. Configuration — `015-ModelSettings-RunConfig.py`
Learn the difference between agent-level and run-level configuration:
- `ModelSettings`: temperature, max tokens, `tool_choice`, `parallel_tool_calls`, reasoning settings
- `RunConfig`: override model per run, `workflow_name`, `trace_metadata`, guardrails, session behavior
- `max_turns` and handling `MaxTurnsExceeded`

### 3. Structured outputs — `016-Structured-Output.py`
You’ve used `output_type` for classifiers, but not for a main agent. Practice:
- `Agent(output_type=MyPydanticModel)`
- `result.final_output_as(MyPydanticModel)`
- Validation failures and refusals
- When to use `output_type` vs a function tool returning a Pydantic model

### 4. Errors, timeouts, and retries — `017-Errors-Retries.py`
This is important for production:
- SDK exception hierarchy (`AgentsException`, `ModelBehaviorError`, `ModelTimeoutError`, etc.)
- `failure_error_function` and `tool_error_formatter`
- Tool `timeout` / `timeout_behavior`
- `RunErrorHandlers` passed to `Runner.run(...)`
- Retry policies / retry settings
- `tool_use_behavior` and `StopAtTools`

### 5. Advanced handoffs and dynamic agents — `018-Handoffs-Advanced.py` (implemented)
Move beyond simple `handoffs=[...]`:
- Callable `instructions(ctx, agent)` — e.g. personalize based on user context
- Dynamic tool availability with `is_enabled`
- Handoff `on_handoff`, `input_filter`, `input_type`, `handoff_description`
- `agent.clone()` for variants
- Clear rules for choosing handoff vs `agent.as_tool()`
- `nest_handoff_history`

See `ravi01/018-Handoffs-Advanced.py` for a runnable reference covering all six.

### 6. Tool guardrails — `019-Tool-Guardrails.py`
You marked these as advanced, and they’re the natural next guardrail step:
- `@tool_input_guardrail` and `@tool_output_guardrail`
- Attach with `function_tool(..., tool_input_guardrails=[...], tool_output_guardrails=[...])`
- Allow / reject content / raise exception behavior
- Results in `result.tool_input_guardrail_results`
- Guardrails on handoffs and multiple guardrails in one run

Also fill in `0072` by testing several guardrails with different `run_in_parallel` settings.

### 7. Human-in-the-loop and resumable runs — `020-Approvals-RunState.py`
A major real-world topic:
- `function_tool(needs_approval=True)` or a callable approval function
- Inspect `result.interruptions` and `ToolApprovalItem`
- `RunState.approve(...)` / `RunState.reject(...)`
- `RunState.to_string()` / `from_string(...)`
- Resume with `Runner.run(agent, state)`
- Serializing custom context safely

### 8. Sessions in depth — `021-Sessions-Advanced.py`
You’ve used an in-memory `SQLiteSession`. Go deeper:
- Persistent SQLite path and multiple independent sessions
- Implement a custom `Session`
- `session_input_callback`, `session_settings`, history limits
- `OpenAIConversationsSession` and conversation IDs
- `OpenAIResponsesCompactionSession` / compaction
- `previous_response_id` and `call_model_input_filter` for trimming/summarizing history

### 9. MCP — `022-MCP-Tools.py`
Connect external tool servers:
- Local MCP servers via `MCPServerStdio` / SSE / streamable HTTP
- `Agent(mcp_servers=[...])`
- `mcp_config` filtering and tool naming
- Approval flow for MCP tools
- `HostedMCPTool` if using OpenAI hosted Responses

### 10. Hosted tools and multimodal input — `023-Hosted-Tools.py`
These mostly require OpenAI Responses models, so don’t test them with DeepSeek:
- `WebSearchTool`, `FileSearchTool`, `CodeInterpreterTool`, `ComputerTool`, `ImageGenerationTool`
- Shell / apply-patch tools and sandboxing (advanced)
- Image/file inputs and prompts (`Prompt` / dynamic prompts)

### 11. Streaming and tracing depth — `024-Streaming-UI.py`, `025-Tracing-Processor.py`
- Print only text deltas using `RawResponsesStreamEvent` + `ResponseTextDeltaEvent`
- Handle `RunItemStreamEvent` for “tool called / tool output / handoff” UI updates
- Track agent switches with `AgentUpdatedStreamEvent`
- Streaming combined with sessions, guardrails, and approvals
- Custom `TracingProcessor` with `add_trace_processor` / `set_trace_processors`
- Trace metadata, `group_id`, sensitive-data toggle, `flush_traces`, exporting traces externally

### 12. Deterministic testing — `026-Testing-ScriptedModel.py`
Very high value once you have complex workflows:
- `agents.testing.ScriptedModel`
- Scripted `function_call(...)` and `assistant_message(...)` steps
- Test tools, guardrails, handoffs, and approvals without API calls
- Hooks cleanup: compare `RunHooks` vs `AgentHooks`, and fix `013`

### 13. Realtime and voice — `027-Realtime-Voice.py` (optional, last)
- `RealtimeAgent` / `RealtimeRunner`, websocket events, audio input/output
- `VoicePipeline` for STT → agent → TTS
- This is a separate architecture from standard text agents, so leave it until the above feels solid.

## Suggested capstone
After item 12, rebuild your customer-support example as one polished app:
- typed structured output
- tool output guardrail on billing calculations
- approval required for a refund tool
- persistent session memory
- resumable `RunState` when approval interrupts
- streaming CLI with tool/handoff events
- tracing with trace metadata
- `ScriptedModel` tests for the happy path and each failure path

That single project will exercise nearly everything in the SDK.
