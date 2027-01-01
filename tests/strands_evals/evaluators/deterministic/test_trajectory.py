from datetime import datetime, timezone

import pytest

from strands_evals.evaluators.deterministic.trajectory import ToolCalled
from strands_evals.extractors.tools_use_extractor import extract_agent_tools_used_from_messages
from strands_evals.types import EvaluationData
from strands_evals.types.trace import (
    Session,
    SpanInfo,
    ToolCall,
    ToolExecutionSpan,
    ToolResult,
    Trace,
)


def _make_span_info(session_id="s1"):
    now = datetime.now(timezone.utc)
    return SpanInfo(trace_id="t1", span_id="sp1", session_id=session_id, start_time=now, end_time=now)


def _make_tool_span(tool_name, session_id="s1"):
    return ToolExecutionSpan(
        span_info=_make_span_info(session_id),
        tool_call=ToolCall(name=tool_name, arguments={}),
        tool_result=ToolResult(content="result"),
    )


def _make_session(tool_names, session_id="s1"):
    spans = [_make_tool_span(name, session_id) for name in tool_names]
    return Session(
        session_id=session_id,
        traces=[Trace(trace_id="t1", session_id=session_id, spans=spans)],
    )


class TestToolCalled:
    def test_tool_found_in_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search", "calculator", "format"])
        results = evaluator.evaluate(data)
        assert len(results) == 1
        assert results[0].score == 1.0
        assert results[0].test_pass is True

    def test_tool_not_found_in_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search", "format"])
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False

    def test_tool_found_in_extractor_dict_trajectory(self):
        # The tools_use extractors return [{"name": ..., "input": ..., "tool_result": ...,
        # "is_error": ...}] rows, and the README passes that output to trajectory
        # evaluators, so ToolCalled must match dict rows and not only plain strings.
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(
            input="2+2?",
            actual_trajectory=[
                {"name": "search", "input": {}, "tool_result": None, "is_error": False},
                {"name": "calculator", "input": {"expression": "2+2"}, "tool_result": "4", "is_error": False},
            ],
        )
        results = evaluator.evaluate(data)
        assert results[0].score == 1.0
        assert results[0].test_pass is True
        assert "was called" in results[0].reason

    def test_tool_not_found_in_extractor_dict_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(
            input="q",
            actual_trajectory=[{"name": "search", "input": {}, "tool_result": None, "is_error": False}],
        )
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False
        assert "was not called" in results[0].reason

    def test_mixed_string_and_dict_trajectory(self):
        evaluator = ToolCalled(tool_name="format")
        data = EvaluationData(input="q", actual_trajectory=["search", {"name": "format", "input": {}}])
        results = evaluator.evaluate(data)
        assert results[0].test_pass is True

    def test_dict_without_name_does_not_crash(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=[{"input": {}}, "calculator"])
        results = evaluator.evaluate(data)
        # The nameless dict is skipped; the plain-string entry still matches.
        assert results[0].test_pass is True

    def test_extracted_messages_trajectory_matches_issue_repro(self):
        # strands-agents-evals#767: the issue's exact repro - ToolCalled over
        # tools_use_extractor output must report the tool as called.
        messages = [
            {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "1", "name": "calculator", "input": {"expression": "2+2"}}}],
            },
            {"role": "user", "content": [{"toolResult": {"toolUseId": "1", "content": [{"text": "4"}]}}]},
        ]
        trajectory = extract_agent_tools_used_from_messages(messages)
        results = ToolCalled(tool_name="calculator").evaluate(
            EvaluationData(input="2+2?", actual_trajectory=trajectory)
        )
        assert results[0].score == 1.0
        assert results[0].test_pass is True
        assert results[0].reason == "tool 'calculator' was called"

    def test_tool_found_in_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = _make_session(["search", "calculator"])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is True

    def test_tool_not_found_in_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = _make_session(["search", "format"])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_none_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=None)
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False
        assert "no trajectory" in results[0].reason

    def test_empty_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=[])
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_empty_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = Session(session_id="s1", traces=[])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_reason_on_found(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["calculator"])
        results = evaluator.evaluate(data)
        assert "was called" in results[0].reason

    def test_reason_on_not_found(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search"])
        results = evaluator.evaluate(data)
        assert "was not called" in results[0].reason

    @pytest.mark.asyncio
    async def test_evaluate_async_delegates_to_evaluate(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["calculator"])
        results = await evaluator.evaluate_async(data)
        assert results[0].test_pass is True

    def test_to_dict(self):
        evaluator = ToolCalled(tool_name="calculator")
        d = evaluator.to_dict()
        assert d["evaluator_type"] == "ToolCalled"
        assert d["tool_name"] == "calculator"
