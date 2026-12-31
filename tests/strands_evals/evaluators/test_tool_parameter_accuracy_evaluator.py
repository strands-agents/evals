from datetime import datetime
from unittest.mock import Mock, patch

import pytest

from strands_evals import Case, Experiment
from strands_evals.evaluators import ToolParameterAccuracyEvaluator
from strands_evals.evaluators.tool_parameter_accuracy_evaluator import (
    ToolParameterAccuracyRating,
    ToolParameterAccuracyScore,
)
from strands_evals.types import EvaluationData, EvaluationOutput
from strands_evals.types.trace import (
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

    inference_span_info = SpanInfo(session_id="test-session", start_time=now, end_time=now)
    user_msg = UserMessage(role=Role.USER, content=[TextContent(text="What's the weather in Seattle?")])
    assistant_msg = AssistantMessage(
        role=Role.ASSISTANT,
        content=[ToolCallContent(name="get_weather", arguments={"location": "Seattle"}, tool_call_id="call_1")],
    )
    inference_span = InferenceSpan(span_info=inference_span_info, messages=[user_msg, assistant_msg])

    tool_span_info = SpanInfo(session_id="test-session", start_time=now, end_time=now)
    tool_call = ToolCall(name="get_weather", arguments={"location": "Seattle"}, tool_call_id="call_1")
    tool_result = ToolResult(content="Sunny, 72°F", tool_call_id="call_1")
    tool_span = ToolExecutionSpan(
        span_info=tool_span_info, span_type=SpanType.TOOL_EXECUTION, tool_call=tool_call, tool_result=tool_result
    )

    trace = Trace(spans=[inference_span, tool_span], trace_id="trace1", session_id="test-session")
    session = Session(traces=[trace], session_id="test-session")

    return EvaluationData(
        input="What's the weather in Seattle?",
        actual_output="Sunny, 72°F",
        actual_trajectory=session,
        name="test",
    )


def test_init_with_defaults():
    evaluator = ToolParameterAccuracyEvaluator()

    assert evaluator.version == "v0"
    assert evaluator.model is None
    assert evaluator.system_prompt is not None
    assert evaluator.evaluation_level == EvaluationLevel.TOOL_LEVEL


def test_init_with_custom_values():
    evaluator = ToolParameterAccuracyEvaluator(version="v1", model="gpt-4", system_prompt="Custom")

    assert evaluator.version == "v1"
    assert evaluator.model == "gpt-4"
    assert evaluator.system_prompt == "Custom"


@patch("strands_evals.evaluators.tool_parameter_accuracy_evaluator.Agent")
def test_evaluate(mock_agent_class, evaluation_data):
    mock_agent = Mock()
    mock_result = Mock()
    mock_result.structured_output = ToolParameterAccuracyRating(
        reasoning="Parameters are faithful to context", score=ToolParameterAccuracyScore.YES
    )
    mock_agent.return_value = mock_result
    mock_agent_class.return_value = mock_agent
    evaluator = ToolParameterAccuracyEvaluator()

    result = evaluator.evaluate(evaluation_data)

    assert len(result) == 1
    assert result[0].score == 1.0
    assert result[0].test_pass is True
    assert result[0].reason == "Parameters are faithful to context"
    assert result[0].label == ToolParameterAccuracyScore.YES


@pytest.mark.parametrize(
    "score,expected_value,expected_pass",
    [
        (ToolParameterAccuracyScore.YES, 1.0, True),
        (ToolParameterAccuracyScore.NO, 0.0, False),
    ],
)
@patch("strands_evals.evaluators.tool_parameter_accuracy_evaluator.Agent")
def test_score_mapping(mock_agent_class, evaluation_data, score, expected_value, expected_pass):
    mock_agent = Mock()
    mock_result = Mock()
    mock_result.structured_output = ToolParameterAccuracyRating(reasoning="Test", score=score)
    mock_agent.return_value = mock_result
    mock_agent_class.return_value = mock_agent
    evaluator = ToolParameterAccuracyEvaluator()

    result = evaluator.evaluate(evaluation_data)

    assert len(result) == 1
    assert result[0].score == expected_value
    assert result[0].test_pass == expected_pass
    assert result[0].label == score


@pytest.mark.asyncio
@patch("strands_evals.evaluators.tool_parameter_accuracy_evaluator.Agent")
async def test_evaluate_async(mock_agent_class, evaluation_data):
    mock_agent = Mock()

    async def mock_invoke_async(*args, **kwargs):
        mock_result = Mock()
        mock_result.structured_output = ToolParameterAccuracyRating(
            reasoning="Parameters are faithful to context", score=ToolParameterAccuracyScore.YES
        )
        return mock_result

    mock_agent.invoke_async = mock_invoke_async
    mock_agent_class.return_value = mock_agent
    evaluator = ToolParameterAccuracyEvaluator()

    result = await evaluator.evaluate_async(evaluation_data)

    assert len(result) == 1
    assert result[0].score == 1.0
    assert result[0].test_pass is True
    assert result[0].reason == "Parameters are faithful to context"
    assert result[0].label == ToolParameterAccuracyScore.YES


def _rows(yes: int, no: int) -> list[EvaluationOutput]:
    rows = [EvaluationOutput(score=1.0, test_pass=True, reason="yes") for _ in range(yes)]
    return rows + [EvaluationOutput(score=0.0, test_pass=False, reason="no") for _ in range(no)]


@pytest.mark.parametrize(
    "pass_threshold,yes,no,expected_pass",
    [
        (1.0, 4, 0, True),
        (1.0, 4, 1, False),
        (0.8, 4, 1, True),
        (0.8, 3, 2, False),
    ],
)
def test_pass_threshold_applies_to_share_of_correct_calls(pass_threshold, yes, no, expected_pass):
    evaluator = ToolParameterAccuracyEvaluator(pass_threshold=pass_threshold)

    score, passed, _ = evaluator.aggregator(_rows(yes, no))

    assert score == yes / (yes + no)
    assert passed is expected_pass


def test_pass_threshold_defaults_to_one():
    assert ToolParameterAccuracyEvaluator().pass_threshold == 1.0


def test_invalid_pass_threshold_raises():
    with pytest.raises(ValueError, match="pass_threshold"):
        ToolParameterAccuracyEvaluator(pass_threshold=1.5)


def test_default_pass_threshold_is_not_serialized():
    assert "pass_threshold" not in ToolParameterAccuracyEvaluator().to_dict()


def test_pass_threshold_round_trips_through_experiment():
    experiment = Experiment(
        cases=[Case(name="c", input="i")], evaluators=[ToolParameterAccuracyEvaluator(pass_threshold=0.8)]
    )

    data = experiment.to_dict()
    reloaded = Experiment.from_dict(data)

    assert data["evaluators"][0]["pass_threshold"] == 0.8
    assert reloaded.evaluators[0].pass_threshold == 0.8
