"""
OpenInferenceSessionMapper - Maps OpenInference traces to Session format.

Handles traces from any producer in the OpenInference family:
- openinference.instrumentation.langchain (LangChain / LangGraph)
- openinference.instrumentation.smolagents (HuggingFace smolagents)
- openinference.instrumentation.claude_agent_sdk (Claude Agent SDK)
- openinference.instrumentation.openai_agents (OpenAI Agents SDK)

Each producer emits spans following the OpenInference semantic conventions but
with producer-specific encoding differences (e.g. attribute paths for message
content, tool argument wrapping).  A per-producer normalization step inside
map_to_session() canonicalizes these differences before the shared conversion
logic runs.
"""

import ast
import json
import logging
from collections import defaultdict
from typing import Any

from ..types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    InferenceSpan,
    Session,
    SpanInfo,
    TextContent,
    ToolCall,
    ToolCallContent,
    ToolConfig,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    Trace,
    UserMessage,
)
from .constants import (
    SCOPE_OPENINFERENCE,
    SCOPE_OPENINFERENCE_CLAUDE_AGENT_SDK,
    SCOPE_OPENINFERENCE_OPENAI_AGENTS,
    SCOPE_OPENINFERENCE_SMOLAGENTS,
    SCOPE_STRANDS,
    SCOPES_OPENINFERENCE_FAMILY,
)
from .session_mapper import SessionMapper
from .utils import bridge_parent_gaps, safe_json_parse

logger = logging.getLogger(__name__)

_LLM_METADATA_KEYS = (
    "llm.model_name",
    "llm.token_count.prompt",
    "llm.token_count.completion",
    "llm.token_count.total",
)

# Tool statuses that indicate a successful execution.
# - "success": smolagents / LangChain default
# - "completed": Claude Agent SDK synchronous tool completion
# - "async_launched": Claude Agent SDK async sub-agent delegation
_TOOL_SUCCESS_STATUSES = frozenset(("success", "completed", "async_launched"))


class OpenInferenceSessionMapper(SessionMapper):
    """Maps OpenInference traces to Session format.

    This mapper handles traces produced by any library in the OpenInference family:
    - openinference-instrumentation-langchain (LangChain / LangGraph)
    - openinference-instrumentation-smolagents (HuggingFace smolagents)
    - openinference-instrumentation-claude-agent-sdk (Claude Agent SDK)
    - openinference-instrumentation-openai-agents (OpenAI Agents SDK)

    Span type identification uses the openinference.span.kind attribute:
    - Inference spans: "LLM"
    - Tool execution spans: "TOOL"
    - Agent invocation spans: "AGENT" (smolagents CodeAgent.run, Claude Agent SDK query,
      OpenAI Agents SDK agent) or "CHAIN" with name="LangGraph" (LangGraph root graph)

    Producer-specific encoding differences (e.g. message attribute paths,
    tool argument wrapping) are normalized before shared conversion logic runs.

    Note: Claude Agent SDK instrumentation never emits kind="LLM" spans, so
    Claude sessions produce only AgentInvocationSpan + ToolExecutionSpan (no
    InferenceSpans). Claude's attribute layout (`message.content.0`) also
    differs from what `_extract_assistant_from_live_attrs` reads, so adding
    LLM extraction for Claude would require a dedicated normalization step.
    """

    def __init__(self):
        super().__init__()
        # Track tools per trace (tools appear in LLM spans, not agent spans)
        self._trace_tools_map: dict[str, dict[str, ToolConfig]] = defaultdict(dict)
        # Track system prompts per trace
        self._trace_system_prompt_map: dict[str, str] = defaultdict(str)
        # Track span_id -> parent_span_id for ALL raw spans (including non-OpenInference scopes)
        self._raw_parent_map: dict[str, str | None] = {}
        # Cache: span_id -> (input_messages, output_messages) from _get_messages_from_span_events
        # Avoids re-parsing span_events body during detection and again during conversion.
        self._span_messages_cache: dict[str, tuple[list[dict], list[dict]]] = {}
        # Cache: span_id -> parsed output body from _parse_adot_output
        self._adot_output_cache: dict[str, Any] = {}

    def map_to_session(self, data: Any, session_id: str) -> Session:
        """Map OpenInference spans to Session format.

        Args:
            data: Trace data in various formats:
                - Flat list of spans: [{"trace_id": "x", "span_id": "y", ...}, ...]
                - Grouped by trace_id: {"trace_1": [spans], "trace_2": [spans]}
                - List of trace objects: [{"trace_id": "x", "spans": [...]}, ...]
            session_id: Session identifier

        Returns:
            Session object ready for evaluation
        """
        # Reset state for new mapping
        self._trace_tools_map = defaultdict(dict)
        self._trace_system_prompt_map = defaultdict(str)
        self._span_messages_cache = {}
        self._adot_output_cache = {}

        # Normalize input to flat spans
        spans = self._normalize_to_flat_spans(data)

        # Build parent map from ALL spans
        self._raw_parent_map = {s.get("span_id", ""): s.get("parent_span_id") for s in spans}

        # Keep spans from known OpenInference scopes, plus any span carrying an
        # `openinference.span.kind` attribute. The attribute check covers spans
        # whose scope is not an OpenInference one, e.g. Strands spans rewritten
        # by `StrandsAgentsToOpenInferenceProcessor`, which keep the original
        # `strands.telemetry.tracer` scope.
        openinference_spans = [s for s in spans if self._is_openinference_span(s)]

        # Per-producer normalization: canonicalize encoding differences so the
        # shared conversion logic receives a uniform representation.
        for span in openinference_spans:
            scope = self._get_scope_name(span)
            try:
                if scope == SCOPE_OPENINFERENCE_SMOLAGENTS:
                    self._normalize_smolagents_span(span)
                elif scope == SCOPE_OPENINFERENCE_OPENAI_AGENTS:
                    self._normalize_openai_agents_span(span)
            except Exception as e:
                span_id = span.get("span_id", "unknown")
                logger.warning("scope=<%s>, span_id=<%s> | failed to normalize span: %s", scope, span_id, e)

        # Group spans by trace_id
        grouped = defaultdict(list)
        for span in openinference_spans:
            trace_id = span.get("trace_id", "")
            grouped[trace_id].append(span)

        # OpenAI Agents SDK normalization requires the full trace group, so it runs after grouping.
        for trace_spans in grouped.values():
            if any(self._get_scope_name(s) == SCOPE_OPENINFERENCE_OPENAI_AGENTS for s in trace_spans):
                try:
                    self._normalize_openai_agents_trace(trace_spans)
                except Exception as e:
                    logger.warning("failed to normalize openai agents trace: %s", e)

        # Build traces
        result_traces: list[Trace] = []
        for trace_id, trace_spans in grouped.items():
            trace = self._build_trace(trace_id, trace_spans, session_id)
            if trace.spans:
                result_traces.append(trace)

        return Session(traces=result_traces, session_id=session_id)

    # =========================================================================
    # Per-producer normalization
    # =========================================================================

    def _normalize_smolagents_span(self, span: dict) -> None:
        """Normalize a smolagents span in-place to the canonical representation.

        Smolagents OpenInference instrumentation differs from the LangChain variant:
        1. LLM message content uses plural path:
           llm.input_messages.N.message.contents.0.message_content.text
           instead of singular: llm.input_messages.N.message.content
        2. Tool input.value wraps arguments in:
           {"args": [...], "kwargs": {...}, "sanitize_inputs_outputs": ...}
           instead of clean logical arguments.
        3. AGENT spans carry user_task (input.value) and final response (output.value)
           as plain strings rather than structured messages.
        """
        attrs = span.get("attributes", {})
        span_kind = attrs.get("openinference.span.kind", "")

        if span_kind == "LLM":
            self._normalize_smolagents_llm_attrs(attrs)
        elif span_kind == "TOOL":
            self._normalize_smolagents_tool_attrs(attrs)

    def _normalize_smolagents_llm_attrs(self, attrs: dict) -> None:
        """Normalize smolagents LLM span attributes to canonical form.

        Converts plural contents path to singular content path:
          llm.input_messages.N.message.contents.0.message_content.text
          → llm.input_messages.N.message.content

          llm.output_messages.N.message.contents.0.message_content.text
          → llm.output_messages.N.message.content
        """
        # Normalize input messages
        idx = 0
        while True:
            prefix = f"llm.input_messages.{idx}.message"
            role = attrs.get(f"{prefix}.role")
            if role is None:
                break
            # If singular .content is missing, try plural .contents path
            if not attrs.get(f"{prefix}.content"):
                content_text = attrs.get(f"{prefix}.contents.0.message_content.text")
                if content_text:
                    attrs[f"{prefix}.content"] = content_text
            idx += 1

        # Normalize output messages
        idx = 0
        while True:
            prefix = f"llm.output_messages.{idx}.message"
            role = attrs.get(f"{prefix}.role")
            if role is None:
                break
            if not attrs.get(f"{prefix}.content"):
                content_text = attrs.get(f"{prefix}.contents.0.message_content.text")
                if content_text:
                    attrs[f"{prefix}.content"] = content_text
            idx += 1

    def _normalize_smolagents_tool_attrs(self, attrs: dict) -> None:
        """Normalize smolagents TOOL span input.value to logical arguments.

        Smolagents instrumentation wraps tool calls as:
          {"args": [positional_args...], "kwargs": {named_args...},
           "sanitize_inputs_outputs": bool}

        This normalizes to the logical arguments by:
        1. Using kwargs directly when present (most common case)
        2. Mapping positional args to named parameters using tool.parameters
        3. Merging both when a tool uses positional + keyword args
        """
        input_value = attrs.get("input.value")
        if not input_value or not isinstance(input_value, str):
            return

        try:
            parsed = json.loads(input_value)
        except json.JSONDecodeError:
            return

        if not isinstance(parsed, dict):
            return

        # Only normalize if it looks like the smolagents wrapper format
        if "kwargs" not in parsed and "args" not in parsed:
            return

        kwargs = parsed.get("kwargs", {})
        args = parsed.get("args", [])

        # Map positional args to named parameters using tool.parameters
        named_from_args: dict = {}
        if args and isinstance(args, list):
            tool_params_raw = attrs.get("tool.parameters")
            if tool_params_raw:
                try:
                    tool_params = json.loads(tool_params_raw) if isinstance(tool_params_raw, str) else tool_params_raw
                    if isinstance(tool_params, dict):
                        param_names = list(tool_params.keys())
                        for i, arg_val in enumerate(args):
                            if i < len(param_names):
                                named_from_args[param_names[i]] = arg_val
                except (json.JSONDecodeError, TypeError):
                    pass

        # Build the logical arguments: named positional args + kwargs merged
        if named_from_args or (kwargs and isinstance(kwargs, dict)):
            logical_args = {**named_from_args, **(kwargs if isinstance(kwargs, dict) else {})}
            attrs["input.value"] = json.dumps(logical_args)
        elif args and isinstance(args, list):
            # Fallback: no tool.parameters available to map positional args
            attrs["input.value"] = json.dumps({"args": args})

    def _normalize_openai_agents_span(self, span: dict) -> None:
        """Normalize OpenAI Agents spans in-place.

        This normalizes by:
        1. Unwrapping tool schemas in the format {"type": "function", "function": {...}}.
        2. Aliasing "parameters" to "input_schema" on tool schemas.
        """
        attrs = span.get("attributes") or {}
        for idx in self._extract_message_indices(attrs, "llm.tools"):
            key = f"llm.tools.{idx}.tool.json_schema"
            raw = attrs.get(key)
            if isinstance(raw, str):
                try:
                    schema = json.loads(raw)
                except json.JSONDecodeError:
                    continue
            else:
                schema = raw
            if not isinstance(schema, dict):
                continue
            if "name" not in schema and isinstance(schema.get("function"), dict):
                schema = schema["function"]
            if "input_schema" not in schema and "parameters" in schema:
                schema["input_schema"] = schema["parameters"]
            attrs[key] = json.dumps(schema)

    def _normalize_openai_agents_trace(self, spans: list[dict]) -> None:
        """Normalize OpenAI Agents SDK trace in-place.

        This normalizes by:
        1. Copying the user prompt, assistant response, and tool schemas from
           LLM spans to parent AGENT spans
        2. Falling back the assistant response to the last tool calls in the message
        """
        # Collect all spans keyed by parent id for span traversal
        spans_by_parent_id: dict[str, list[dict]] = defaultdict(list)
        for s in spans:
            parent = s.get("parent_span_id")
            if parent:
                spans_by_parent_id[parent].append(s)

        for span in spans:
            attrs = span.get("attributes") or {}
            span_id = span.get("span_id", "")
            if (
                attrs.get("openinference.span.kind") != "AGENT"
                or attrs.get("input.value")
                or not span_id
                or self._get_scope_name(span) != SCOPE_OPENINFERENCE_OPENAI_AGENTS
            ):
                continue

            llm_spans = self._collect_descendant_llm_spans(span_id, spans_by_parent_id)
            if not llm_spans:
                continue

            first_attrs = llm_spans[0].get("attributes", {})
            user_prompt = self._extract_last_message_text(first_attrs, "llm.input_messages", role="user")
            if user_prompt:
                attrs["input.value"] = user_prompt

            # Copy LLM tool schemas onto the AGENT span for available_tools back-filling
            for tool_idx in self._extract_message_indices(first_attrs, "llm.tools"):
                key = f"llm.tools.{tool_idx}.tool.json_schema"
                schema = first_attrs.get(key)
                if schema is not None:
                    attrs[key] = schema

            last_attrs = llm_spans[-1].get("attributes", {})
            agent_response = self._extract_last_message_text(last_attrs, "llm.output_messages")

            # Fallback the response to the last message's tool calls if no LLM output was found
            if not agent_response:
                tool_calls = self._extract_last_tool_calls(last_attrs)
                if tool_calls:
                    agent_response = f"[delegated] {tool_calls}"
            if agent_response:
                attrs["output.value"] = agent_response

    def _collect_descendant_llm_spans(self, span_id: str, spans_by_parent_id: dict[str, list[dict]]) -> list[dict]:
        """Return the LLM spans descending from `span_id`, earliest first."""
        llm_spans: list[dict] = []
        stack = [span_id]
        # Traverse the spans in top-down order
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            for child in spans_by_parent_id.get(current, []):
                kind = (child.get("attributes") or {}).get("openinference.span.kind", "")
                if kind == "LLM" and self._get_scope_name(child) == SCOPE_OPENINFERENCE_OPENAI_AGENTS:
                    llm_spans.append(child)
                elif kind == "CHAIN":
                    cid = child.get("span_id", "")
                    if cid:
                        stack.append(cid)
        llm_spans.sort(key=lambda s: self.parse_timestamp(s.get("start_time")))
        return llm_spans

    def _build_trace(self, trace_id: str, spans: list[dict], session_id: str) -> Trace:
        """Build a Trace from spans with the same trace_id."""
        converted_spans: list[InferenceSpan | ToolExecutionSpan | AgentInvocationSpan] = []

        for span in spans:
            try:
                if self._is_inference_span(span):
                    inference_span = self._convert_inference_span(span, session_id)
                    if inference_span and inference_span.messages:
                        converted_spans.append(inference_span)
                elif self._is_tool_execution_span(span):
                    tool_span = self._convert_tool_execution_span(span, session_id)
                    if tool_span:
                        converted_spans.append(tool_span)
                elif self._is_agent_invocation_span(span):
                    agent_span = self._convert_agent_invocation_span(span, session_id)
                    if agent_span:
                        converted_spans.append(agent_span)
            except Exception as e:
                logger.warning(f"Failed to convert span {span.get('span_id', 'unknown')}: {e}")

        # In multi-agent LangGraph systems, each nested sub-graph produces its own
        # LangGraph CHAIN span. Keep only the last one (root graph finishes last).
        agent_spans = [s for s in converted_spans if isinstance(s, AgentInvocationSpan)]
        is_langchain = any(self._get_scope_name(s) == SCOPE_OPENINFERENCE for s in spans)
        if len(agent_spans) > 1 and is_langchain:
            root = agent_spans[-1]
            converted_spans = [s for s in converted_spans if not isinstance(s, AgentInvocationSpan) or s is root]

        # If no tools found from attributes (common in ADOT), collect from converted tool spans
        trace_tools = self._trace_tools_map.get(trace_id, {})
        if not trace_tools:
            trace_tools = self._collect_tools_from_spans(converted_spans)

        # Back-fill available_tools into agent spans that don't have them yet
        if trace_tools:
            tools_list = sorted(trace_tools.values(), key=lambda t: t.name)
            for converted in converted_spans:
                if isinstance(converted, AgentInvocationSpan) and not converted.available_tools:
                    converted.available_tools = tools_list

        system_prompt = self._trace_system_prompt_map.get(trace_id)
        if system_prompt:
            for converted in converted_spans:
                if isinstance(converted, AgentInvocationSpan) and not converted.system_prompt:
                    converted.system_prompt = system_prompt

        # Fix parent_span_id on converted spans that point to skipped intermediaries.
        converted_spans = bridge_parent_gaps(converted_spans, self._raw_parent_map)

        return Trace(spans=converted_spans, trace_id=trace_id, session_id=session_id)

    # =========================================================================
    # Span Type Detection
    # =========================================================================

    def _is_inference_span(self, span: dict) -> bool:
        """Check if span is an LLM inference span.

        Detection:
        1. Live instrumentation: openinference.span.kind == "LLM"
        2. ADOT body: output contains "generations" key (LLMResult format)
        """
        attrs = span.get("attributes", {})
        if attrs.get("openinference.span.kind") == "LLM":
            return True

        # ADOT fallback: LLM calls produce LLMResult with "generations" key
        out_parsed = self._parse_adot_output(span)
        if isinstance(out_parsed, dict) and "generations" in out_parsed:
            return True

        return False

    def _is_tool_execution_span(self, span: dict) -> bool:
        """Check if span is a tool execution span.

        Detection:
        1. Live instrumentation: openinference.span.kind == "TOOL"
        2. ADOT body: output has "type": "tool" (tool result message),
           excluding tool_call_with_context wrappers
        """
        attrs = span.get("attributes", {})
        if attrs.get("openinference.span.kind") == "TOOL":
            return True

        # ADOT fallback: tool results have "type": "tool" in output
        out_parsed = self._parse_adot_output(span)
        if isinstance(out_parsed, dict) and out_parsed.get("type") == "tool":
            # Skip tool_call_with_context wrappers (graph-level duplicates)
            input_messages, _ = self._get_messages_from_span_events(span)
            if input_messages:
                in_content = input_messages[0].get("content", "")
                in_parsed = safe_json_parse(in_content) if isinstance(in_content, str) else in_content
                if isinstance(in_parsed, dict) and in_parsed.get("__type") == "tool_call_with_context":
                    return False
            return True

        return False

    def _is_agent_invocation_span(self, span: dict) -> bool:
        """Check if span is an agent invocation span.

        Detection:
        1. Live instrumentation (LangGraph): CHAIN + name=LangGraph
        2. Live instrumentation (smolagents/Claude Agent SDK/OpenAI Agents/Strands):
           AGENT span kind from a known scope, with input.value present and either
           output.value present or status.code == ERROR.
        3. ADOT body: root LangGraph graph node — input has "messages" without
           "remaining_steps" (intermediate nodes always have "remaining_steps"),
           and output has "messages".
        """
        attrs = span.get("attributes", {})
        span_kind = attrs.get("openinference.span.kind", "")
        span_name = span.get("name", "")

        # LangGraph: CHAIN span named "LangGraph"
        if span_kind == "CHAIN" and span_name == "LangGraph":
            return True

        # Only accept AGENT spans from scopes known to produce real agent
        # invocations. Other scopes (e.g. LangChain) emit kind=AGENT for
        # routing nodes that aren't true agent invocations — reject those by default.
        if span_kind == "AGENT":
            scope_name = self._get_scope_name(span)
            if scope_name in (
                SCOPE_OPENINFERENCE_SMOLAGENTS,
                SCOPE_OPENINFERENCE_CLAUDE_AGENT_SDK,
                SCOPE_OPENINFERENCE_OPENAI_AGENTS,
                SCOPE_STRANDS,
            ):
                input_val = attrs.get("input.value")
                if input_val:
                    output_val = attrs.get("output.value")
                    if output_val:
                        return True
                    span_status = span.get("status") or {}
                    if isinstance(span_status, dict) and span_status.get("code") == "ERROR":
                        return True
            return False

        # ADOT fallback: root LangGraph node has messages in/out but no remaining_steps.
        # Intermediate agent nodes (from create_react_agent) always include
        # "remaining_steps" in input — the root graph invocation does not.
        input_messages, _ = self._get_messages_from_span_events(span)
        if input_messages:
            in_content = input_messages[0].get("content", "")
            in_parsed = safe_json_parse(in_content) if isinstance(in_content, str) else in_content
            if isinstance(in_parsed, dict) and "messages" in in_parsed and "remaining_steps" not in in_parsed:
                out_parsed = self._parse_adot_output(span)
                if isinstance(out_parsed, dict) and "messages" in out_parsed:
                    return True

        return False

    # =========================================================================
    # Span Conversion
    # =========================================================================

    def _convert_inference_span(self, span: dict, session_id: str) -> InferenceSpan | None:
        """Convert OTEL span to InferenceSpan."""
        span_info = self._create_span_info(span, session_id)
        attrs = span.get("attributes", {})
        trace_id = span.get("trace_id", "")

        input_messages, output_messages = self._get_messages_from_span_events(span)

        # Extract user message
        user_contents, system_prompt = self._extract_user_contents(input_messages, span)
        if not user_contents:
            logger.warning(f"No user contents for span {span.get('span_id')}")
            return None

        user_message = UserMessage(content=user_contents)

        # Track system prompt
        if system_prompt:
            self._trace_system_prompt_map[trace_id] = system_prompt

        # Extract assistant message
        assistant_contents = self._extract_assistant_contents(output_messages, span)
        if not assistant_contents:
            logger.warning(f"No assistant contents for span {span.get('span_id')}")
            return None

        # Skip spans where assistant only has empty text (no tool calls) —
        # these are LangGraph internal re-invocations with no useful content.
        if all(isinstance(c, TextContent) and not c.text for c in assistant_contents):
            return None

        assistant_message = AssistantMessage(content=assistant_contents)

        # Extract tool schemas
        tools = self._extract_tools_from_attributes(attrs)
        self._trace_tools_map[trace_id].update({t.name: t for t in tools})

        return InferenceSpan(span_info=span_info, messages=[user_message, assistant_message], metadata={})

    def _convert_tool_execution_span(self, span: dict, session_id: str) -> ToolExecutionSpan | None:
        """Convert OTEL span to ToolExecutionSpan."""
        span_info = self._create_span_info(span, session_id)
        attrs = span.get("attributes", {})

        tool_name: str | None = None
        tool_parameters: dict | None = None
        tool_output_content: str | None = None
        tool_call_id: str | None = None
        tool_status: str | None = None

        # Try live format first (attributes)
        tool_name = attrs.get("tool.name")
        if not tool_name:
            span_name = span.get("name", "")
            # ADOT synthetic spans use the scope name as span name — skip it
            if span_name and span_name not in SCOPES_OPENINFERENCE_FAMILY:
                tool_name = span_name

        tool_call_id = attrs.get("tool.id")

        # Get input from attributes
        input_value = attrs.get("input.value")
        if input_value:
            if isinstance(input_value, dict):
                tool_parameters = input_value
            elif isinstance(input_value, str):
                try:
                    tool_parameters = json.loads(input_value)
                except json.JSONDecodeError:
                    try:
                        parsed = ast.literal_eval(input_value)
                        tool_parameters = parsed if isinstance(parsed, dict) else {}
                    except (ValueError, SyntaxError):
                        tool_parameters = {}

        # Get output from attributes
        output_value = attrs.get("output.value")
        if output_value:
            if isinstance(output_value, str):
                try:
                    parsed = json.loads(output_value)
                except json.JSONDecodeError:
                    parsed = None
                if (
                    self._get_scope_name(span) == SCOPE_OPENINFERENCE
                    and isinstance(parsed, dict)
                    and parsed.get("type") == "tool"
                ):
                    parsed = self._langchain_message_fields(parsed)
                if isinstance(parsed, dict):
                    raw_content = parsed.get("content")
                    if isinstance(raw_content, list):
                        tool_output_content = self._flatten_content_blocks(raw_content)
                    elif isinstance(raw_content, str):
                        tool_output_content = raw_content
                    else:
                        tool_output_content = json.dumps(parsed, ensure_ascii=False)
                    tool_call_id = parsed.get("tool_call_id") or tool_call_id
                    tool_status = parsed.get("status", "success")
                elif isinstance(parsed, str):
                    tool_output_content = parsed
                elif isinstance(parsed, list):
                    tool_output_content = self._flatten_content_blocks(parsed)
                else:
                    tool_output_content = output_value
            elif isinstance(output_value, dict):
                tool_output_content = output_value.get("content", str(output_value))

        # Fallback to span_events format (CloudWatch/ADOT)
        if not tool_name or tool_parameters is None or tool_output_content is None:
            input_messages, output_messages = self._get_messages_from_span_events(span)

            # Extract tool parameters from input
            if input_messages and tool_parameters is None:
                input_msg = input_messages[-1]
                if input_msg.get("role") == "user":
                    content_str = input_msg.get("content", "")
                    if isinstance(content_str, str):
                        try:
                            tool_parameters = json.loads(content_str)
                        except json.JSONDecodeError:
                            try:
                                parsed = ast.literal_eval(content_str)
                                tool_parameters = parsed if isinstance(parsed, dict) else None
                            except (ValueError, SyntaxError):
                                pass

            # Extract tool result from output
            if output_messages and tool_output_content is None:
                output_msg = output_messages[-1]
                if output_msg.get("role") == "assistant":
                    content_str = output_msg.get("content", "")
                    if isinstance(content_str, str):
                        try:
                            tool_data = json.loads(content_str)
                            tool_output_content = tool_data.get("content")
                            tool_call_id = tool_call_id or tool_data.get("tool_call_id")
                            tool_status = tool_data.get("status")
                            # Always prefer tool name from output data (ADOT spans
                            # lack tool.name attribute)
                            tool_name = tool_data.get("name") or tool_name
                        except json.JSONDecodeError:
                            pass

        # For failed tool calls (e.g. Claude Agent SDK sets status=ERROR with no output.value),
        # preserve the span with an error message so judges see the failure.
        if tool_output_content is None:
            span_status = span.get("status") or {}
            if isinstance(span_status, dict) and span_status.get("code") == "ERROR":
                raw_error = span_status.get("description") or self._exception_message(span) or "error"
                # Try to flatten content blocks if the error is a JSON-encoded block list
                try:
                    parsed_error = json.loads(raw_error)
                except (ValueError, TypeError, RecursionError):
                    parsed_error = None
                flattened = self._flatten_content_blocks(parsed_error)
                tool_output_content = flattened or raw_error
                tool_status = "error"

        # Validate required fields
        if not tool_name or tool_parameters is None or tool_output_content is None:
            logger.warning(f"Missing required fields for tool span {span.get('span_id')}")
            return None

        tool_call = ToolCall(name=tool_name, arguments=tool_parameters or {}, tool_call_id=tool_call_id)
        tool_result = ToolResult(
            content=tool_output_content or "",
            error=None if tool_status in _TOOL_SUCCESS_STATUSES else tool_status,
            tool_call_id=tool_call_id,
        )

        return ToolExecutionSpan(span_info=span_info, tool_call=tool_call, tool_result=tool_result, metadata={})

    def _convert_agent_invocation_span(self, span: dict, session_id: str) -> AgentInvocationSpan | None:
        """Convert OTEL span to AgentInvocationSpan.

        Handles three producer formats via two code paths:
        - LangGraph: structured messages in span_events body (span_events path)
        - smolagents: input.value as JSON with "task" key, output.value as final answer (attrs path)
        - Claude Agent SDK: input.value as plain text prompt, output.value as plain text response (attrs path)
        """
        span_info = self._create_span_info(span, session_id)
        trace_id = span.get("trace_id", "")
        attrs = span.get("attributes", {})

        user_prompt: str | None = None
        agent_response: str | None = None

        span_kind = attrs.get("openinference.span.kind", "")
        if span_kind == "AGENT":
            input_value = attrs.get("input.value", "")
            output_value = attrs.get("output.value", "")

            if isinstance(input_value, str) and input_value:
                user_prompt = input_value
                # smolagents wraps user task in: {"task": "...", "stream": ..., ...}
                if self._get_scope_name(span) == SCOPE_OPENINFERENCE_SMOLAGENTS:
                    try:
                        parsed_input = json.loads(input_value)
                        if isinstance(parsed_input, dict) and "task" in parsed_input:
                            user_prompt = parsed_input["task"]
                    except (json.JSONDecodeError, TypeError):
                        pass
            if isinstance(output_value, str) and output_value:
                agent_response = output_value

        # LangGraph / ADOT: extract from structured messages. Parsed unconditionally
        # (the result is cached) because the system prompt lives here even when the
        # prompt and response were already recovered from smolagents attributes.
        input_messages, output_messages = self._get_messages_from_span_events(span)
        if not user_prompt:
            user_prompt = self._extract_user_prompt(input_messages, span)
        if not agent_response:
            agent_response = self._extract_agent_response(output_messages, span)

        _, span_system_prompt = self._extract_user_contents(input_messages, span)
        if span_system_prompt:
            self._trace_system_prompt_map[trace_id] = span_system_prompt

        if not user_prompt:
            logger.warning(f"No user_prompt for agent span {span.get('span_id')}")
            return None

        # Surface exception message on errored agent spans so judges see the failure.
        if not agent_response:
            span_status = span.get("status") or {}
            if isinstance(span_status, dict) and span_status.get("code") == "ERROR":
                agent_response = span_status.get("description") or self._exception_message(span) or "error"

        if not agent_response:
            logger.warning(f"No agent_response for agent span {span.get('span_id')}")
            return None

        available_tools = self._extract_tools_from_attributes(attrs) or sorted(
            self._trace_tools_map.get(trace_id, {}).values(),
            key=lambda t: t.name,
        )

        # Extract token counts, cost, and model name from attributes
        metadata = self._extract_llm_metadata(attrs)

        return AgentInvocationSpan(
            span_info=span_info,
            user_prompt=user_prompt,
            agent_response=agent_response,
            available_tools=available_tools,
            system_prompt=self._trace_system_prompt_map.get(trace_id) or None,
            metadata=metadata,
        )

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _extract_message_indices(self, attrs: dict, prefix: str) -> list[int]:
        """Return the numeric indices N found in keys starting with `{prefix}.N.`, highest first."""
        prefix_dot = f"{prefix}."
        indices: set[int] = set()
        for key in attrs:
            if key.startswith(prefix_dot):
                seg = key.removeprefix(prefix_dot).split(".", 1)[0]
                if seg.isascii() and seg.isdigit():
                    indices.add(int(seg))
        return sorted(indices, reverse=True)

    def _extract_last_message_text(self, attrs: dict, prefix: str, role: str | None = None) -> str | None:
        """Return the text of the last matching message, or None."""
        for idx in self._extract_message_indices(attrs, prefix):
            base = f"{prefix}.{idx}.message"
            role_match = role is None or attrs.get(f"{base}.role") == role
            is_reasoning = attrs.get(f"{base}.contents.0.message_content.type") == "reasoning"
            text = attrs.get(f"{base}.content") or self._extract_text_from_content_parts(attrs, base)
            if role_match and not is_reasoning and text:
                return text
        return None

    def _extract_text_from_content_parts(self, attrs: dict, base: str) -> str | None:
        """Concatenate all `text` parts under `{base}.contents.N`, or None.

        Multimodal messages emit ordered parts (e.g. [image, text]), so scan every
        part rather than only index 0.
        """
        parts: list[str] = []
        i = 0
        while True:
            part_type = attrs.get(f"{base}.contents.{i}.message_content.type")
            if part_type is None:
                break
            if part_type == "text":
                text = attrs.get(f"{base}.contents.{i}.message_content.text")
                if text:
                    parts.append(text)
            i += 1
        return "".join(parts) or None

    def _extract_last_tool_calls(self, attrs: dict) -> str | None:
        """Return a text rendering of the last assistant message's tool calls, or None."""
        prefix = "llm.output_messages"
        for idx in self._extract_message_indices(attrs, prefix):
            base = f"{prefix}.{idx}.message"
            calls: list[str] = []
            i = 0
            while True:
                name = attrs.get(f"{base}.tool_calls.{i}.tool_call.function.name")
                if not name:
                    break
                args = attrs.get(f"{base}.tool_calls.{i}.tool_call.function.arguments", "")
                calls.append(f"{name}({args})" if args else f"{name}()")
                i += 1
            if calls:
                return "; ".join(calls)
        return None

    @staticmethod
    def _extract_llm_metadata(attrs: dict) -> dict:
        """Extract token counts and model name from span attributes into metadata."""
        metadata: dict = {}
        for key in _LLM_METADATA_KEYS:
            value = attrs.get(key)
            if value is not None:
                metadata[key] = value
        return metadata

    @staticmethod
    def _collect_tools_from_spans(
        converted_spans: list[InferenceSpan | ToolExecutionSpan | AgentInvocationSpan],
    ) -> dict[str, ToolConfig]:
        """Collect tool configs from ToolExecutionSpans by name."""
        tools: dict[str, ToolConfig] = {}
        for span in converted_spans:
            if isinstance(span, ToolExecutionSpan):
                name = span.tool_call.name
                if name and name not in tools:
                    tools[name] = ToolConfig(name=name, description=None, parameters=None)
        return tools

    def _is_openinference_span(self, span: dict) -> bool:
        """Whether a span is OpenInference, by scope or by `openinference.span.kind`."""
        if self._get_scope_name(span) in SCOPES_OPENINFERENCE_FAMILY:
            return True
        attrs = span.get("attributes")
        return isinstance(attrs, dict) and bool(attrs.get("openinference.span.kind"))

    def _get_scope_name(self, span: dict) -> str:
        """Extract scope name from span."""
        scope = span.get("scope", {})
        return scope.get("name", "") if isinstance(scope, dict) else ""

    @staticmethod
    def _flatten_content_blocks(raw: object) -> str | None:
        """Join text from a list of content blocks; None if not a block list."""
        if not isinstance(raw, list):
            return None
        texts = [b["text"] for b in raw if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"]]
        if texts:
            return "\n".join(texts)
        if all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in raw) and raw:
            return ""
        return json.dumps(raw, ensure_ascii=False)

    @staticmethod
    def _exception_message(span: dict) -> str | None:
        """Extract the first exception.message from span events, if any."""
        for event in span.get("span_events") or []:
            if not isinstance(event, dict):
                continue
            if event.get("event_name") == "exception":
                attributes = event.get("attributes")
                if not isinstance(attributes, dict):
                    continue
                msg = attributes.get("exception.message")
                if msg:
                    return str(msg)
        return None

    def _create_span_info(self, span: dict, session_id: str) -> SpanInfo:
        """Create SpanInfo from span dict."""
        start_time = self.parse_timestamp(span.get("start_time"))
        end_time = self.parse_timestamp(span.get("end_time"))

        return SpanInfo(
            trace_id=span.get("trace_id"),
            span_id=span.get("span_id"),
            session_id=session_id,
            parent_span_id=span.get("parent_span_id"),
            start_time=start_time,
            end_time=end_time,
        )

    def _parse_adot_output(self, span: dict) -> Any:
        """Parse the output content from the first ADOT body message.

        Returns the parsed JSON object or raw string, or None if no body found.
        Result is cached per span_id to avoid re-parsing across detection methods.
        """
        span_id = span.get("span_id", "")
        if span_id in self._adot_output_cache:
            return self._adot_output_cache[span_id]

        _, output_messages = self._get_messages_from_span_events(span)
        if not output_messages:
            result = None
        else:
            out_content = output_messages[0].get("content", "")
            result = safe_json_parse(out_content) if isinstance(out_content, str) else out_content

        if span_id:
            self._adot_output_cache[span_id] = result
        return result

    def _get_messages_from_span_events(self, span: dict) -> tuple[list[dict], list[dict]]:
        """Extract input and output messages from span events or attributes.

        Handles two formats:
        1. CloudWatch/ADOT: span_events[].body.input/output.messages
        2. Live instrumentation: attributes.input.value / output.value
        """
        span_id = span.get("span_id", "")
        if span_id in self._span_messages_cache:
            return self._span_messages_cache[span_id]

        result = self._extract_messages_from_span(span)
        if span_id:
            self._span_messages_cache[span_id] = result
        return result

    def _extract_messages_from_span(self, span: dict) -> tuple[list[dict], list[dict]]:
        """Extract messages without caching — called by _get_messages_from_span_events."""
        # Try span_events first (CloudWatch/ADOT format)
        span_events = span.get("span_events", [])
        for event in span_events:
            event_name = event.get("event_name", "")
            if event_name in SCOPES_OPENINFERENCE_FAMILY:
                body = event.get("body", {})
                if not isinstance(body, dict):
                    # This path is now walked for every span, to reach the system prompt, so a
                    # malformed body here would raise and cost the caller the whole span rather
                    # than just its messages. Matches `cloudwatch_parser`'s own guard.
                    continue
                input_group = body.get("input", {})
                output_group = body.get("output", {})
                input_msgs = input_group.get("messages", [])
                output_msgs = output_group.get("messages", [])
                if input_msgs or output_msgs:
                    return input_msgs, output_msgs

        # Fallback: try attributes (live instrumentation format)
        attrs = span.get("attributes", {})
        input_messages = []
        output_messages = []

        # Parse input.value
        input_value = attrs.get("input.value")
        if input_value:
            try:
                parsed = json.loads(input_value) if isinstance(input_value, str) else input_value
                if isinstance(parsed, dict):
                    # Format: {"messages": [...]}
                    if "messages" in parsed:
                        input_messages = [{"content": json.dumps(parsed), "role": "user"}]
                    else:
                        input_messages = [{"content": json.dumps(parsed), "role": "user"}]
            except (json.JSONDecodeError, TypeError):
                pass

        # Parse output.value
        output_value = attrs.get("output.value")
        if output_value:
            try:
                parsed = json.loads(output_value) if isinstance(output_value, str) else output_value
                output_messages = [
                    {
                        "content": json.dumps(parsed) if isinstance(parsed, (dict, list)) else str(parsed),
                        "role": "assistant",
                    }
                ]
            except (json.JSONDecodeError, TypeError):
                pass

        return input_messages, output_messages

    def _extract_tools_from_attributes(self, attrs: dict) -> list[ToolConfig]:
        """Extract tool definitions from llm.tools.*.tool.json_schema attributes."""
        tools: list[ToolConfig] = []

        for key, value in attrs.items():
            if key.startswith("llm.tools.") and key.endswith(".tool.json_schema"):
                try:
                    tool_info = json.loads(value) if isinstance(value, str) else value
                    tools.append(
                        ToolConfig(
                            name=tool_info.get("name"),
                            description=tool_info.get("description"),
                            parameters=tool_info.get("input_schema"),
                        )
                    )
                except (json.JSONDecodeError, AttributeError, ValueError):
                    pass

        return sorted(tools, key=lambda t: t.name or "")

    def _extract_user_contents(
        self, input_messages: list[dict], span: dict
    ) -> tuple[list[TextContent | ToolResultContent], str | None]:
        """Extract user contents from input messages or attributes.

        Tries three strategies in order:
        1. Live attributes (llm.input_messages.*)
        2. ADOT structured messages (body with LangChain serialized messages)
        3. Raw content fallback
        """
        attrs = span.get("attributes", {})

        # Strategy 1: live attributes
        results, system_prompt = self._extract_user_from_live_attrs(attrs)
        if results:
            return results, system_prompt

        # Strategy 2: ADOT structured messages
        results, system_prompt = self._extract_user_from_structured_messages(input_messages)
        if results:
            return results, system_prompt

        # Strategy 3: raw content fallback
        results = self._extract_user_from_raw_content(input_messages)
        return results, None

    def _extract_user_from_live_attrs(self, attrs: dict) -> tuple[list[TextContent | ToolResultContent], str | None]:
        """Extract user content from llm.input_messages.* attributes (live instrumentation)."""
        results: list[TextContent | ToolResultContent] = []
        system_prompt: str | None = None
        idx = 0
        while True:
            role = attrs.get(f"llm.input_messages.{idx}.message.role")
            if role is None:
                break
            content = attrs.get(f"llm.input_messages.{idx}.message.content")
            if role == "system" and content:
                system_prompt = content
            elif role == "user" and content:
                results.append(TextContent(text=content))
                return results, system_prompt
            idx += 1
        return results, system_prompt

    def _extract_user_from_structured_messages(
        self, input_messages: list[dict]
    ) -> tuple[list[TextContent | ToolResultContent], str | None]:
        """Extract user content from ADOT structured messages (LangChain serialized format)."""
        results: list[TextContent | ToolResultContent] = []
        system_prompt: str | None = None

        structured_messages = None
        for msg in input_messages:
            if msg.get("role") != "user":
                continue
            try:
                content_json = json.loads(msg.get("content", ""))
                if "messages" in content_json:
                    structured_messages = content_json["messages"]
                    break
            except (json.JSONDecodeError, TypeError):
                pass

        if not structured_messages:
            return results, system_prompt

        # Handle nested list (e.g. [[msg1, msg2]])
        if isinstance(structured_messages, list) and structured_messages and isinstance(structured_messages[0], list):
            structured_messages = structured_messages[0]

        for item in structured_messages:
            if not isinstance(item, dict):
                continue
            kwargs = item.get("kwargs", {})
            data_type = kwargs.get("type")

            if data_type == "human":
                results.append(TextContent(text=kwargs.get("content", "")))
            elif data_type == "tool":
                status = kwargs.get("status")
                results.append(
                    ToolResultContent(
                        content=kwargs.get("content", ""),
                        tool_call_id=kwargs.get("tool_call_id"),
                        error=None if status == "success" else status,
                    )
                )
            elif data_type == "system":
                system_prompt = kwargs.get("content")

        return results, system_prompt

    def _extract_user_from_raw_content(self, input_messages: list[dict]) -> list[TextContent | ToolResultContent]:
        """Extract user content from raw message content (fallback)."""
        results: list[TextContent | ToolResultContent] = []
        for msg in input_messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "messages" in parsed:
                    for m in parsed.get("messages", []):
                        if isinstance(m, dict):
                            c = m.get("content", "")
                            if c:
                                results.append(TextContent(text=c))
                                break
                else:
                    results.append(TextContent(text=content))
            except (json.JSONDecodeError, TypeError):
                results.append(TextContent(text=content))
            break
        return results

    def _extract_assistant_contents(
        self, output_messages: list[dict], span: dict
    ) -> list[TextContent | ToolCallContent]:
        """Extract assistant contents from output messages or attributes.

        Tries three strategies in order:
        1. Live attributes (llm.output_messages.*)
        2. ADOT generations format (LLMResult with generations key)
        3. Raw content fallback
        """
        attrs = span.get("attributes", {})

        # Strategy 1: live attributes
        results = self._extract_assistant_from_live_attrs(attrs)
        if results:
            return results

        # Strategy 2: ADOT generations format
        results = self._extract_assistant_from_generations(output_messages)
        if results:
            return results

        # Strategy 3: raw content fallback
        return self._extract_assistant_from_raw_content(output_messages)

    def _extract_assistant_from_live_attrs(self, attrs: dict) -> list[TextContent | ToolCallContent]:
        """Extract assistant content from llm.output_messages.* attributes (live instrumentation)."""
        results: list[TextContent | ToolCallContent] = []

        assistant_content = attrs.get("llm.output_messages.0.message.content")
        if not assistant_content:
            return results

        results.append(TextContent(text=assistant_content))

        # Extract tool calls from attributes
        tool_idx = 0
        while True:
            tool_name = attrs.get(f"llm.output_messages.0.message.tool_calls.{tool_idx}.tool_call.function.name")
            if not tool_name:
                break
            tool_args_str = attrs.get(
                f"llm.output_messages.0.message.tool_calls.{tool_idx}.tool_call.function.arguments", "{}"
            )
            tool_id = attrs.get(f"llm.output_messages.0.message.tool_calls.{tool_idx}.tool_call.id")
            try:
                tool_args = json.loads(tool_args_str) if isinstance(tool_args_str, str) else tool_args_str
            except json.JSONDecodeError:
                tool_args = {}
            results.append(ToolCallContent(name=tool_name, arguments=tool_args, tool_call_id=tool_id))
            tool_idx += 1

        return results

    @staticmethod
    def _extract_assistant_from_generations(output_messages: list[dict]) -> list[TextContent | ToolCallContent]:
        """Extract assistant content from ADOT generations format (LLMResult)."""
        results: list[TextContent | ToolCallContent] = []
        for msg in output_messages:
            if msg.get("role") != "assistant":
                continue

            content_str = msg.get("content", "")
            if not isinstance(content_str, str):
                content_str = json.dumps(content_str)

            try:
                gen = json.loads(content_str)
                if "generations" not in gen:
                    continue
                gen_item = gen["generations"][0][0]
                results.append(TextContent(text=gen_item.get("text", "")))

                kwargs = gen_item.get("message", {}).get("kwargs", {})
                for call in kwargs.get("tool_calls", []):
                    results.append(
                        ToolCallContent(
                            name=call.get("name", ""),
                            arguments=call.get("args", {}),
                            tool_call_id=call.get("id"),
                        )
                    )
                return results
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass

        return results

    @staticmethod
    def _extract_assistant_from_raw_content(output_messages: list[dict]) -> list[TextContent | ToolCallContent]:
        """Extract assistant content from raw message content (fallback)."""
        results: list[TextContent | ToolCallContent] = []
        for msg in output_messages:
            if msg.get("role") == "assistant":
                content_str = msg.get("content", "")
                if isinstance(content_str, str):
                    results.append(TextContent(text=content_str))
        return results

    @staticmethod
    def _langchain_message_fields(message: dict) -> dict:
        """Return the fields of a serialized LangChain message, nested under `kwargs`, `data`, or not at all."""
        for key in ("kwargs", "data"):
            fields = message.get(key)
            if isinstance(fields, dict):
                return fields
        return message

    def _extract_user_prompt(self, input_messages: list[dict], span: dict) -> str | None:
        """Extract user prompt from agent invocation input."""
        for msg in input_messages:
            if msg.get("role") != "user":
                continue

            content_str = msg.get("content", "")
            if not isinstance(content_str, str):
                continue

            try:
                j = json.loads(content_str)
                if "messages" in j:
                    messages = j["messages"]
                    for item in messages:
                        if isinstance(item, dict):
                            kwargs = self._langchain_message_fields(item)
                            if kwargs.get("type") == "human":
                                return kwargs.get("content", "")
                            if item.get("type") == "human":
                                return item.get("content", "")
                            if item.get("role") == "user":
                                return item.get("content", "")
            except json.JSONDecodeError:
                return content_str

        return None

    def _extract_agent_response(self, output_messages: list[dict], span: dict) -> str | None:
        """Extract agent response from agent invocation output."""
        for msg in output_messages:
            if msg.get("role") != "assistant":
                continue

            content_str = msg.get("content", "")
            if not isinstance(content_str, str):
                content_str = json.dumps(content_str)

            try:
                j = json.loads(content_str)

                # ADOT: supervisor finish decision has "final_answer" key
                if isinstance(j, dict) and "final_answer" in j:
                    answer = j["final_answer"]
                    if answer:
                        return answer

                # Check for messages structure
                if "messages" in j:
                    messages = j["messages"]
                    if isinstance(messages, list):
                        # Iterate backwards to find last AI message with non-empty content
                        for item in reversed(messages):
                            if isinstance(item, dict):
                                kwargs = self._langchain_message_fields(item)
                                if item.get("type") == "ai" or kwargs.get("type") == "ai":
                                    content = kwargs.get("content", "")
                                    if content:
                                        return content

                # Check for generations structure
                if "generations" in j:
                    return j["generations"][0][0].get("text", "")

            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass

        return None
