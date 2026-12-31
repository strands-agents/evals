"""Tests for CloudWatchSessionMapper — body-format CW log record → Session conversion."""

import json
from datetime import datetime, timezone

import pytest

from strands_evals.mappers.cloudwatch_session_mapper import CloudWatchSessionMapper
from strands_evals.types.trace import (
    AgentInvocationSpan,
    InferenceSpan,
    TextContent,
    ToolExecutionSpan,
)
from tests.strands_evals.cloudwatch_helpers import make_assistant_text_message, make_log_record, make_user_message


@pytest.fixture
def mapper():
    return CloudWatchSessionMapper()


# --- Helpers for body-format log records ---


def _make_assistant_tool_use_message(tool_name, tool_input, tool_use_id):
    """Build an assistant output message with a toolUse block."""
    return {
        "role": "assistant",
        "content": {
            "message": json.dumps([{"toolUse": {"name": tool_name, "input": tool_input, "toolUseId": tool_use_id}}]),
            "finish_reason": "tool_use",
        },
    }


def _make_tool_result_message(tool_use_id, result_text, **extra):
    """Build a tool result input message with double-encoded content."""
    return {
        "role": "tool",
        "content": {
            "content": json.dumps(
                [{"toolResult": {"content": [{"text": result_text}], "toolUseId": tool_use_id, **extra}}]
            )
        },
    }


# --- Span conversion (body-based parsing) ---


class TestSpanConversion:
    @pytest.mark.parametrize(
        "reasoning",
        [
            {"reasoningContent": {"reasoningText": {"text": "internal reasoning", "signature": "sig"}}},
            {"type": "reasoning", "text": "internal reasoning"},
        ],
        ids=["legacy", "typed"],
    )
    def test_reasoning_is_excluded_from_assistant_output(self, mapper, reasoning) -> None:
        blocks = ["metadata", reasoning, None, {"text": "391"}]
        record = make_log_record(
            input_messages=[make_user_message("What is 17 times 23?")],
            output_messages=[{"role": "assistant", "content": {"message": json.dumps(blocks)}}],
        )
        spans = mapper.map_to_session([record], "sess-1").traces[0].spans
        inference = next(span for span in spans if isinstance(span, InferenceSpan))
        agent = next(span for span in spans if isinstance(span, AgentInvocationSpan))

        assert inference.messages[-1].content == [TextContent(text="391")]
        assert agent.agent_response == "391"

    def test_single_record_produces_inference_span(self, mapper):
        """One log record produces an InferenceSpan with input/output messages."""
        record = make_log_record(
            input_messages=[make_user_message("Hi")],
            output_messages=[make_assistant_text_message("Hello!")],
        )
        session = mapper.map_to_session([record], "sess-1")
        spans = session.traces[0].spans
        inference_spans = [s for s in spans if isinstance(s, InferenceSpan)]
        assert len(inference_spans) == 1
        assert inference_spans[0].messages[0].content[0].text == "Hi"
        assert inference_spans[0].messages[1].content[0].text == "Hello!"

    def test_record_with_tool_use_and_result(self, mapper):
        """toolUse in output + toolResult in next record's input → ToolExecutionSpan."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("Calculate 6*7")],
            output_messages=[_make_assistant_tool_use_message("calculator", {"expr": "6*7"}, "tu-1")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[
                make_user_message("Calculate 6*7"),
                _make_tool_result_message("tu-1", "42"),
            ],
            output_messages=[make_assistant_text_message("The answer is 42.")],
            time_nano=2000,
        )
        session = mapper.map_to_session([record1, record2], "sess-1")
        tool_spans = [s for s in session.traces[0].spans if isinstance(s, ToolExecutionSpan)]
        assert len(tool_spans) == 1
        assert tool_spans[0].tool_call.name == "calculator"
        assert tool_spans[0].tool_call.arguments == {"expr": "6*7"}
        assert tool_spans[0].tool_result.content == "42"

    def test_agent_invocation_from_trace(self, mapper):
        """User prompt from first record, response from last → AgentInvocationSpan."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("Tell me a joke")],
            output_messages=[make_assistant_text_message("Why did the chicken cross the road?")],
            time_nano=1000,
        )
        session = mapper.map_to_session([record1], "sess-1")
        agent_spans = [s for s in session.traces[0].spans if isinstance(s, AgentInvocationSpan)]
        assert len(agent_spans) == 1
        assert agent_spans[0].user_prompt == "Tell me a joke"
        assert agent_spans[0].agent_response == "Why did the chicken cross the road?"

    def test_agent_invocation_extracts_tools(self, mapper):
        """available_tools populated from tool call names in the trace."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("Search for X")],
            output_messages=[_make_assistant_tool_use_message("web_search", {"q": "X"}, "tu-1")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[make_user_message("Search for X"), _make_tool_result_message("tu-1", "found X")],
            output_messages=[make_assistant_text_message("Here's what I found about X.")],
            time_nano=2000,
        )
        session = mapper.map_to_session([record1, record2], "sess-1")
        agent_spans = [s for s in session.traces[0].spans if isinstance(s, AgentInvocationSpan)]
        assert len(agent_spans) == 1
        tool_names = [t.name for t in agent_spans[0].available_tools]
        assert "web_search" in tool_names

    def test_double_encoded_content_parsed(self, mapper):
        """Content field is a JSON string that must be parsed to get content blocks."""
        record = make_log_record(
            input_messages=[make_user_message("test double encoding")],
            output_messages=[make_assistant_text_message("parsed correctly")],
        )
        session = mapper.map_to_session([record], "sess-1")
        inference_spans = [s for s in session.traces[0].spans if isinstance(s, InferenceSpan)]
        assert inference_spans[0].messages[0].content[0].text == "test double encoding"
        assert inference_spans[0].messages[1].content[0].text == "parsed correctly"

    def test_tool_call_matched_to_result_by_id(self, mapper):
        """toolUseId matching works across records in the same trace."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("Do two things")],
            output_messages=[
                _make_assistant_tool_use_message("tool_a", {"x": 1}, "tu-a"),
            ],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[
                make_user_message("Do two things"),
                _make_tool_result_message("tu-a", "result-a"),
            ],
            output_messages=[
                _make_assistant_tool_use_message("tool_b", {"y": 2}, "tu-b"),
            ],
            time_nano=2000,
        )
        record3 = make_log_record(
            trace_id="t1",
            span_id="s3",
            input_messages=[
                make_user_message("Do two things"),
                _make_tool_result_message("tu-a", "result-a"),
                _make_tool_result_message("tu-b", "result-b"),
            ],
            output_messages=[make_assistant_text_message("Both done.")],
            time_nano=3000,
        )
        session = mapper.map_to_session([record1, record2, record3], "sess-1")
        tool_spans = [s for s in session.traces[0].spans if isinstance(s, ToolExecutionSpan)]
        assert len(tool_spans) == 2
        tool_span_by_name = {ts.tool_call.name: ts for ts in tool_spans}
        assert tool_span_by_name["tool_a"].tool_result.content == "result-a"
        assert tool_span_by_name["tool_b"].tool_result.content == "result-b"


# --- Session building ---


class TestSessionBuilding:
    def test_multiple_records_grouped_by_trace_id(self, mapper):
        """Records with different traceIds become separate Trace objects."""
        records = [
            make_log_record(
                trace_id="t1",
                input_messages=[make_user_message("q1")],
                output_messages=[make_assistant_text_message("a1")],
            ),
            make_log_record(
                trace_id="t2",
                input_messages=[make_user_message("q2")],
                output_messages=[make_assistant_text_message("a2")],
            ),
        ]
        session = mapper.map_to_session(records, "sess-1")
        assert session.session_id == "sess-1"
        assert len(session.traces) == 2
        trace_ids = {t.trace_id for t in session.traces}
        assert trace_ids == {"t1", "t2"}

    def test_multi_step_agent_loop(self, mapper):
        """user->LLM->tool->LLM->response produces InferenceSpan + ToolExecutionSpan + AgentInvocationSpan."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("What is 6*7?")],
            output_messages=[_make_assistant_tool_use_message("calculator", {"expr": "6*7"}, "tu-1")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[
                make_user_message("What is 6*7?"),
                _make_tool_result_message("tu-1", "42"),
            ],
            output_messages=[make_assistant_text_message("The answer is 42.")],
            time_nano=2000,
        )
        session = mapper.map_to_session([record1, record2], "sess-1")
        assert len(session.traces) == 1
        spans = session.traces[0].spans
        span_types = [type(s).__name__ for s in spans]
        assert "InferenceSpan" in span_types
        assert "ToolExecutionSpan" in span_types
        assert "AgentInvocationSpan" in span_types

    def test_empty_records_list(self, mapper):
        session = mapper.map_to_session([], "sess-1")
        assert session.session_id == "sess-1"
        assert session.traces == []

    def test_record_with_no_body_skipped(self, mapper):
        """Malformed records without body don't crash."""
        records = [
            {"traceId": "t1", "spanId": "s1", "timeUnixNano": 1000},
            make_log_record(
                trace_id="t1",
                input_messages=[make_user_message("Hi")],
                output_messages=[make_assistant_text_message("Hello!")],
                time_nano=2000,
            ),
        ]
        session = mapper.map_to_session(records, "sess-1")
        assert len(session.traces) == 1
        assert len(session.traces[0].spans) > 0


# --- Regression tests: multi-block toolResult.content ---


def _make_multi_block_tool_result_message(tool_use_id, content_blocks):
    """Build a tool result message with arbitrary content blocks."""
    return {
        "role": "tool",
        "content": {"content": json.dumps([{"toolResult": {"content": content_blocks, "toolUseId": tool_use_id}}])},
    }


class TestMultiBlockToolResult:
    def test_multi_text_blocks_joined(self, mapper):
        """Multiple text blocks in toolResult.content are joined, not truncated to [0]."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("hi")],
            output_messages=[_make_assistant_tool_use_message("tool_x", {}, "tu-1")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[
                make_user_message("hi"),
                _make_multi_block_tool_result_message("tu-1", [{"text": "first"}, {"text": "second"}]),
            ],
            output_messages=[make_assistant_text_message("ok")],
            time_nano=2000,
        )
        session = mapper.map_to_session([record1, record2], "sess-1")
        tool_spans = [s for s in session.traces[0].spans if isinstance(s, ToolExecutionSpan)]
        assert len(tool_spans) == 1
        assert tool_spans[0].tool_result.content == "first\nsecond"

    def test_text_and_json_blocks_joined(self, mapper):
        """Mixed text+json blocks are both included in the joined string."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("hi")],
            output_messages=[_make_assistant_tool_use_message("tool_y", {}, "tu-2")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[
                make_user_message("hi"),
                _make_multi_block_tool_result_message("tu-2", [{"text": "val:"}, {"json": {"x": 1}}]),
            ],
            output_messages=[make_assistant_text_message("ok")],
            time_nano=2000,
        )
        session = mapper.map_to_session([record1, record2], "sess-1")
        tool_spans = [s for s in session.traces[0].spans if isinstance(s, ToolExecutionSpan)]
        assert len(tool_spans) == 1
        assert tool_spans[0].tool_result.content == 'val:\n{"x": 1}'


# --- Regression tests: string-encoded timeUnixNano (OTLP/JSON encodes uint64 as strings) ---


class TestStringEncodedTimestamps:
    EPOCH_NS = 1717000000000000000  # 2024-05-29T16:26:40Z

    def _inference_span(self, session):
        return next(s for s in session.traces[0].spans if isinstance(s, InferenceSpan))

    def test_string_time_unix_nano_matches_int(self, mapper):
        def start_time(time_nano):
            record = make_log_record(
                input_messages=[make_user_message("Hi")],
                output_messages=[make_assistant_text_message("Hello!")],
                time_nano=time_nano,
            )
            return self._inference_span(mapper.map_to_session([record], "sess-1")).span_info.start_time

        expected = datetime(2024, 5, 29, 16, 26, 40, tzinfo=timezone.utc)
        assert start_time(self.EPOCH_NS) == expected
        assert start_time(str(self.EPOCH_NS)) == expected

    def test_mixed_string_and_int_timestamps_sorted_chronologically(self, mapper):
        records = [
            make_log_record(
                span_id="later",
                input_messages=[make_user_message("Second")],
                output_messages=[make_assistant_text_message("B")],
                time_nano=str(self.EPOCH_NS + 1_000_000_000),
            ),
            make_log_record(
                span_id="earlier",
                input_messages=[make_user_message("First")],
                output_messages=[make_assistant_text_message("A")],
                time_nano=self.EPOCH_NS,
            ),
        ]
        session = mapper.map_to_session(records, "sess-1")
        inference = [s for s in session.traces[0].spans if isinstance(s, InferenceSpan)]
        assert [s.span_info.span_id for s in inference] == ["earlier", "later"]


# --- Regression tests: a failed tool's toolResult has status "error" ---


class TestToolResultStatus:
    @pytest.mark.parametrize(
        "extra, error",
        [({"status": "error"}, "error"), ({"status": "success"}, None), ({"status": "error", "error": "x"}, "x")],
    )
    def test_status_sets_error(self, mapper, extra, error):
        """Strands marks a failed tool with `status: "error"`; a tool's own `error` key wins."""
        record1 = make_log_record(
            trace_id="t1",
            span_id="s1",
            input_messages=[make_user_message("hi")],
            output_messages=[_make_assistant_tool_use_message("lookup", {}, "tu-1")],
            time_nano=1000,
        )
        record2 = make_log_record(
            trace_id="t1",
            span_id="s2",
            input_messages=[make_user_message("hi"), _make_tool_result_message("tu-1", "boom", **extra)],
            output_messages=[make_assistant_text_message("ok")],
            time_nano=2000,
        )
        spans = mapper.map_to_session([record1, record2], "sess-1").traces[0].spans
        tool_span = next(s for s in spans if isinstance(s, ToolExecutionSpan))
        inference = next(s for s in spans if isinstance(s, InferenceSpan) and s.span_info.span_id == "s2")

        assert tool_span.tool_result.error == error
        assert inference.messages[1].content[0].error == error
