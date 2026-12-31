from datetime import datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from strands_evals import Case, Experiment
from strands_evals.evaluators import HelpfulnessEvaluator
from strands_evals.evaluators.helpfulness_evaluator import HelpfulnessRating, HelpfulnessScore
from strands_evals.types import EvaluationData
from strands_evals.types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    EvaluationLevel,
    InferenceSpan,
    Role,
    Session,
    SpanInfo,
    SpanType,
    TextContent,
    ToolCall,
    ToolCallContent,
    ToolExecutionSpan,
    ToolResult,
    Trace,
    UserMessage,
)


@pytest.fixture
def evaluation_data():
    now = datetime.now()

    # Add inference span with tool call
    inference_span_info = SpanInfo(session_id="test-session", start_time=now, end_time=now)
    user_msg = UserMessage(role=Role.USER, content=[TextContent(text="What is the capital of France?")])
    assistant_msg = AssistantMessage(
        role=Role.ASSISTANT,
        content=[ToolCallContent(name="search_web", arguments={"query": "capital of France"}, tool_call_id="call_1")],
    )
    inference_span = InferenceSpan(span_info=inference_span_info, messages=[user_msg, assistant_msg])

    # Add tool execution span
    tool_span_info = SpanInfo(session_id="test-session", start_time=now, end_time=now)
    tool_call = ToolCall(name="search_web", arguments={"query": "capital of France"}, tool_call_id="call_1")
    tool_result = ToolResult(content="Paris is the capital and most populous city of France", tool_call_id="call_1")
    tool_span = ToolExecutionSpan(
        span_info=tool_span_info, span_type=SpanType.TOOL_EXECUTION, tool_call=tool_call, tool_result=tool_result
    )

    # Add agent invocation span (required for TRACE_LEVEL evaluators)
    agent_span_info = SpanInfo(session_id="test-session", start_time=now, end_time=now)
    agent_span = AgentInvocationSpan(
        span_info=agent_span_info,
        user_prompt="What is the capital of France?",
        agent_response="Paris",
        available_tools=[],
    )

    trace = Trace(spans=[inference_span, tool_span, agent_span], trace_id="trace1", session_id="test-session")
    session = Session(traces=[trace], session_id="test-session")

    return EvaluationData(
        input="What is the capital of France?", actual_output="Paris", actual_trajectory=session, name="test"
    )


def test_init_with_defaults():
    evaluator = HelpfulnessEvaluator()

    assert evaluator.version == "v0"
    assert evaluator.model is None
    assert evaluator.include_inputs is True
    assert evaluator.system_prompt is not None
    assert evaluator.evaluation_level == EvaluationLevel.TRACE_LEVEL


def test_init_with_custom_values():
    evaluator = HelpfulnessEvaluator(version="v1", model="gpt-4", system_prompt="Custom", include_inputs=False)

    assert evaluator.version == "v1"
    assert evaluator.model == "gpt-4"
    assert evaluator.include_inputs is False
    assert evaluator.system_prompt == "Custom"


@patch("strands_evals.evaluators.helpfulness_evaluator.Agent")
def test_evaluate(mock_agent_class, evaluation_data):
    mock_agent = Mock()
    mock_result = Mock()
    mock_result.structured_output = HelpfulnessRating(
        reasoning="The response is helpful", score=HelpfulnessScore.VERY_HELPFUL
    )
    mock_agent.return_value = mock_result
    mock_agent_class.return_value = mock_agent
    evaluator = HelpfulnessEvaluator()

    result = evaluator.evaluate(evaluation_data)

    assert len(result) == 1
    assert result[0].score == 0.833
    assert result[0].test_pass is True
    assert result[0].reason == "The response is helpful"
    assert result[0].label == HelpfulnessScore.VERY_HELPFUL

    # Verify that the prompt includes tool execution information
    mock_agent.assert_called_once()
    call_args = mock_agent.call_args[0]
    prompt = call_args[0]
    assert "Tool call: search_web(" in prompt
    assert "Tool result: Paris is the capital and most populous city of France" in prompt


@pytest.mark.parametrize(
    "score,expected_value,expected_pass",
    [
        (HelpfulnessScore.NOT_HELPFUL, 0.0, False),
        (HelpfulnessScore.VERY_UNHELPFUL, 0.167, False),
        (HelpfulnessScore.SOMEWHAT_UNHELPFUL, 0.333, False),
        (HelpfulnessScore.NEUTRAL, 0.5, True),
        (HelpfulnessScore.SOMEWHAT_HELPFUL, 0.667, True),
        (HelpfulnessScore.VERY_HELPFUL, 0.833, True),
        (HelpfulnessScore.ABOVE_AND_BEYOND, 1.0, True),
    ],
)
@patch("strands_evals.evaluators.helpfulness_evaluator.Agent")
def test_score_mapping(mock_agent_class, evaluation_data, score, expected_value, expected_pass):
    mock_agent = Mock()
    mock_result = Mock()
    mock_result.structured_output = HelpfulnessRating(reasoning="Test", score=score)
    mock_agent.return_value = mock_result
    mock_agent_class.return_value = mock_agent
    evaluator = HelpfulnessEvaluator()

    result = evaluator.evaluate(evaluation_data)

    assert len(result) == 1
    assert result[0].score == expected_value
    assert result[0].test_pass == expected_pass
    assert result[0].label == score


@pytest.mark.asyncio
@patch("strands_evals.evaluators.helpfulness_evaluator.Agent")
async def test_evaluate_async(mock_agent_class, evaluation_data):
    mock_agent = Mock()
    mock_result = Mock()
    mock_result.structured_output = HelpfulnessRating(
        reasoning="The response is helpful", score=HelpfulnessScore.VERY_HELPFUL
    )

    # Create a proper async mock that returns the result
    mock_agent.invoke_async = AsyncMock(return_value=mock_result)
    mock_agent_class.return_value = mock_agent
    evaluator = HelpfulnessEvaluator()

    result = await evaluator.evaluate_async(evaluation_data)

    assert len(result) == 1
    assert result[0].score == 0.833
    assert result[0].test_pass is True
    assert result[0].reason == "The response is helpful"
    assert result[0].label == HelpfulnessScore.VERY_HELPFUL

    # Verify that the prompt includes tool execution information
    mock_agent.invoke_async.assert_called_once()
    call_args = mock_agent.invoke_async.call_args[0]
    prompt = call_args[0]
    assert "Tool call: search_web(" in prompt
    assert "Tool result: Paris is the capital and most populous city of France" in prompt


@pytest.mark.parametrize(
    "pass_threshold,score,expected_pass",
    [
        (0.667, HelpfulnessScore.NEUTRAL, False),
        (0.667, HelpfulnessScore.SOMEWHAT_HELPFUL, True),
        (0.333, HelpfulnessScore.SOMEWHAT_UNHELPFUL, True),
        (1.0, HelpfulnessScore.VERY_HELPFUL, False),
    ],
)
@patch("strands_evals.evaluators.helpfulness_evaluator.Agent")
def test_pass_threshold_sets_test_pass(mock_agent_class, evaluation_data, pass_threshold, score, expected_pass):
    mock_agent = Mock()
    mock_agent.return_value = Mock(structured_output=HelpfulnessRating(reasoning="Test", score=score))
    mock_agent_class.return_value = mock_agent
    evaluator = HelpfulnessEvaluator(pass_threshold=pass_threshold)

    result = evaluator.evaluate(evaluation_data)

    assert result[0].test_pass is expected_pass


@pytest.mark.asyncio
@patch("strands_evals.evaluators.helpfulness_evaluator.Agent")
async def test_pass_threshold_sets_test_pass_async(mock_agent_class, evaluation_data):
    mock_agent = Mock()
    mock_agent.invoke_async = AsyncMock(
        return_value=Mock(structured_output=HelpfulnessRating(reasoning="Test", score=HelpfulnessScore.NEUTRAL))
    )
    mock_agent_class.return_value = mock_agent
    evaluator = HelpfulnessEvaluator(pass_threshold=0.667)

    result = await evaluator.evaluate_async(evaluation_data)

    assert result[0].test_pass is False


def test_pass_threshold_defaults_to_half():
    assert HelpfulnessEvaluator().pass_threshold == 0.5


def test_invalid_pass_threshold_raises():
    with pytest.raises(ValueError, match="pass_threshold"):
        HelpfulnessEvaluator(pass_threshold=1.5)


def test_default_pass_threshold_is_not_serialized():
    assert "pass_threshold" not in HelpfulnessEvaluator().to_dict()


def test_pass_threshold_round_trips_through_experiment():
    experiment = Experiment(cases=[Case(name="c", input="i")], evaluators=[HelpfulnessEvaluator(pass_threshold=0.75)])

    data = experiment.to_dict()
    reloaded = Experiment.from_dict(data)

    assert data["evaluators"][0]["pass_threshold"] == 0.75
    assert reloaded.evaluators[0].pass_threshold == 0.75
