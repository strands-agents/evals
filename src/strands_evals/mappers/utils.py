"""
Utility functions for mapper selection and detection.
"""

import json
import logging
from collections.abc import Iterator
from typing import Any

from ..types.trace import SpanUnion
from .constants import SCOPE_ADK, SCOPE_LANGCHAIN_OTEL, SCOPE_OPENAI_AGENTS, SCOPE_STRANDS, SCOPES_OPENINFERENCE_FAMILY
from .session_mapper import SessionMapper

logger = logging.getLogger(__name__)


def iter_assistant_content_blocks(content: object) -> Iterator[dict[str, Any]]:
    """Yield dictionary content blocks from a decoded assistant message, excluding reasoning."""
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, dict) and block.get("type") != "reasoning":
            yield block


def safe_json_parse(content: Any) -> Any:
    """Safely parse JSON content, returning the original value on failure.

    If content is already a dict, returns it as-is. If it's a string, attempts
    JSON parsing and falls back to returning the raw string on decode error.
    For all other types, returns the value unchanged.

    Args:
        content: Value to parse — typically a str or dict from span attributes.

    Returns:
        Parsed dict/list on success, or the original value if parsing fails or is unnecessary.
    """
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def join_tool_result_content(content: Any) -> str:
    """Join all blocks in a Bedrock-style toolResult content list into one string.

    Bedrock toolResult.content is a list of typed blocks that are joined with a
    newline separator so multi-paragraph tool outputs stay readable for downstream
    LLM judges. text blocks pass through as-is, json blocks are serialized via
    json.dumps, and image/document/video blocks become placeholder markers.

    Args:
        content: A Bedrock-style toolResult content value. May be a list of typed
            block dicts, a non-list value (coerced to str), or None/empty.

    Returns:
        A single string with all block values newline-joined, or empty string for
        empty/None input. Note: empty-string text block values are excluded from
        the join (they contribute no visible content), so a list containing only
        empty-text blocks returns an empty string.
    """
    if content is None:
        return ""
    if isinstance(content, list) and len(content) == 0:
        return ""
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        if "text" in block:
            parts.append(str(block["text"]) if block["text"] is not None else "")
        elif "json" in block:
            try:
                parts.append(json.dumps(block["json"], sort_keys=True))
            except (TypeError, ValueError) as exc:
                logger.debug("json_error=<%s> | join_tool_result_content: could not serialize json block", exc)
        elif "image" in block:
            parts.append("[image]")
        elif "document" in block:
            parts.append("[document]")
        elif "video" in block:
            parts.append("[video]")
        else:
            logger.debug("block_keys=<%s> | join_tool_result_content: unknown block type, skipping", list(block.keys()))
    return "\n".join(p for p in parts if p)


def detect_otel_mapper(spans: list[Any]) -> SessionMapper:
    """Detect the appropriate mapper based on span scope and data format.

    Examines spans to determine:
    1. Which framework produced the traces (via scope.name)
    2. What data format is used (CloudWatch body vs gen_ai.* attributes)

    For Strands telemetry, auto-detects format:
    - CloudWatch format: span_events[].body.input/output OR body directly
    - InMemory format: gen_ai.* attributes

    Args:
        spans: List of span dictionaries (normalized or raw)

    Returns:
        Appropriate SessionMapper instance

    Example:
        >>> # After CloudWatchLogsParser normalization
        >>> normalized = CloudWatchLogsParser(raw_logs).parse()
        >>> mapper = detect_otel_mapper(normalized)
        >>> session = mapper.map_to_session(normalized, "session-123")

        >>> # After readable_spans_to_dicts
        >>> spans = readable_spans_to_dicts(exporter.get_finished_spans())
        >>> mapper = detect_otel_mapper(spans)
        >>> session = mapper.map_to_session(spans, "session-123")
    """
    # Import here to avoid circular imports
    from .adk_otel_session_mapper import ADKOtelSessionMapper
    from .cloudwatch_session_mapper import CloudWatchSessionMapper
    from .generic_gen_ai_session_mapper import GenericGenAISessionMapper
    from .langchain_otel_session_mapper import LangChainOtelSessionMapper
    from .openai_agents_gen_ai_session_mapper import _OpenAIAgentsGenAISessionMapper
    from .openinference_session_mapper import OpenInferenceSessionMapper
    from .strands_in_memory_session_mapper import StrandsInMemorySessionMapper

    if not spans:
        return StrandsInMemorySessionMapper()

    # Detect scope and format from first relevant span
    for span in spans:
        scope_name = get_scope_name(span)

        if scope_name == SCOPE_LANGCHAIN_OTEL:
            return LangChainOtelSessionMapper()

        if scope_name in SCOPES_OPENINFERENCE_FAMILY:
            return OpenInferenceSessionMapper()

        if scope_name == SCOPE_ADK:
            return ADKOtelSessionMapper()

        if scope_name == SCOPE_OPENAI_AGENTS:
            return _OpenAIAgentsGenAISessionMapper()

        if scope_name == SCOPE_STRANDS:
            # CloudWatch split format puts body on a separate entry from
            # the scoped metadata entry. Break here and let the fallback
            # body-scan below determine CloudWatch vs InMemory.
            break

    # Fallback: check if spans use the CloudWatch body format (no scope.name
    # but have body.input/output structure). This handles raw CloudWatch
    # log records that haven't been normalized by CloudWatchLogsParser.
    for span in spans:
        if get_body(span) is not None:
            return CloudWatchSessionMapper()

    # Fallback for dict spans with gen_ai.* attributes but unrecognized scope.
    # Only route to GenericGenAISessionMapper if the span has an unrecognized
    # (or missing) scope — Strands-scoped spans already fell through above.
    known_scopes = {SCOPE_STRANDS, SCOPE_LANGCHAIN_OTEL, SCOPE_ADK, SCOPE_OPENAI_AGENTS} | SCOPES_OPENINFERENCE_FAMILY
    for span in spans:
        scope_name = get_scope_name(span)
        if scope_name not in known_scopes:
            attrs = span.get("attributes", {})
            if isinstance(attrs, dict) and "gen_ai.operation.name" in attrs:
                return GenericGenAISessionMapper()

    # Default to StrandsInMemorySessionMapper
    return StrandsInMemorySessionMapper()


def get_body(span: dict) -> dict | None:
    """Extract body from span, handling both normalized and raw formats.

    Normalized format: span_events[].body
    Raw format: span.body directly
    """
    # Try normalized format first (span_events[].body)
    span_events = span.get("span_events", [])
    for event in span_events:
        body = event.get("body")
        if isinstance(body, dict) and ("input" in body or "output" in body):
            return body

    # Fall back to raw format (body directly on span/record)
    body = span.get("body")
    if isinstance(body, dict):
        return body

    return None


def get_scope_name(span: Any) -> str:
    """Extract the instrumentation scope name from a span or event.

    Handles:
    - Dict-based spans with scope.name
    - Dict-based events with attributes.event.name (CloudWatch format)
    - ReadableSpan objects with instrumentation_scope

    Args:
        span: A span/event dictionary or ReadableSpan object

    Returns:
        The scope name, or empty string if not found
    """
    if isinstance(span, dict):
        # Try scope.name first (standard OTEL span format)
        scope = span.get("scope", {})
        if isinstance(scope, dict):
            scope_name = scope.get("name", "")
            if scope_name:
                return scope_name

        # Try attributes.event.name (CloudWatch event format)
        attrs = span.get("attributes", {})
        if isinstance(attrs, dict):
            event_name = attrs.get("event.name", "")
            if event_name:
                return event_name
    else:
        # Handle ReadableSpan objects
        if hasattr(span, "instrumentation_scope"):
            return getattr(span.instrumentation_scope, "name", "")

    return ""


def readable_spans_to_dicts(spans: Any) -> list[dict]:
    """Convert OpenTelemetry ReadableSpan objects to dict format.

    This utility converts spans from the OpenTelemetry SDK's InMemorySpanExporter
    (which returns ReadableSpan objects) to the dict format expected by mappers.

    Args:
        spans: Iterable of ReadableSpan objects from InMemorySpanExporter

    Returns:
        List of span dictionaries ready for use with mappers

    Example:
        >>> from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        ...     InMemorySpanExporter,
        ... )
        >>> exporter = InMemorySpanExporter()
        >>> # ... run instrumented code ...
        >>> spans = readable_spans_to_dicts(exporter.get_finished_spans())
        >>> mapper = detect_otel_mapper(spans)
        >>> session = mapper.map_to_session(spans, "session-123")
    """
    result = []
    for span in spans:
        span_dict = {
            "trace_id": format(span.context.trace_id, "032x"),
            "span_id": format(span.context.span_id, "016x"),
            "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
            "name": span.name,
            "start_time": span.start_time,
            "end_time": span.end_time,
            "attributes": dict(span.attributes) if span.attributes else {},
            "scope": {
                "name": span.instrumentation_scope.name if span.instrumentation_scope else "",
                "version": span.instrumentation_scope.version if span.instrumentation_scope else "",
            },
            "status": {"code": span.status.status_code.name if span.status else "UNSET"},
            "span_events": [],
        }

        # Convert events
        if span.events:
            for event in span.events:
                event_dict = {
                    "event_name": event.name,
                    "timestamp": event.timestamp,
                    "attributes": dict(event.attributes) if event.attributes else {},
                }
                span_dict["span_events"].append(event_dict)

        result.append(span_dict)
    return result


def bridge_parent_gaps(
    converted_spans: list[SpanUnion],
    raw_parent_map: dict[str, str | None],
) -> list[SpanUnion]:
    """Return spans with parent_span_id adjusted to skip unconverted intermediates.

    When a converted span's parent_span_id points to a span that wasn't
    converted (e.g. execute_event_loop_cycle in Strands SDK, call_llm in ADK),
    this walks up via raw_parent_map until it finds a converted ancestor — or
    sets parent_span_id to None if no converted ancestor exists.

    Args:
        converted_spans: Flat list of converted spans from a single trace.
        raw_parent_map: span_id -> parent_span_id for ALL raw spans, including
            unconverted ones.

    Returns:
        New list of spans with corrected parent_span_id values.
    """
    converted_ids = {s.span_info.span_id for s in converted_spans if s.span_info.span_id}
    result: list[SpanUnion] = []
    for span in converted_spans:
        parent_id = span.span_info.parent_span_id
        # Nothing to bridge: no parent, or the parent was converted
        if not parent_id or parent_id in converted_ids:
            result.append(span)
            continue

        # Walk up to find converted ancestor
        visited: set[str] = set()
        current: str | None = parent_id
        new_parent: str | None = None
        while current and current not in visited:
            visited.add(current)
            if current in converted_ids:
                new_parent = current
                break
            current = raw_parent_map.get(current)
        patched = span.model_copy(
            update={"span_info": span.span_info.model_copy(update={"parent_span_id": new_parent})}
        )
        result.append(patched)
    return result
