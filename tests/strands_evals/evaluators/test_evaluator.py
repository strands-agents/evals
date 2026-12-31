from datetime import datetime
from unittest.mock import MagicMock

import pytest
from strands.models.model import Model

from strands_evals import Case, Experiment
from strands_evals.evaluators import Evaluator, OutputEvaluator
from strands_evals.evaluators.evaluator import DEFAULT_BEDROCK_MODEL_ID
from strands_evals.types import EvaluationData, EvaluationOutput
from strands_evals.types.trace import (
    AssistantMessage,
    SpanInfo,
    TextContent,
    ToolCall,
    ToolCallContent,
    ToolConfig,
    ToolExecution,
    ToolResult,
    ToolResultContent,
    TraceLevelInput,
    UserMessage,
)


class SimpleEvaluator(Evaluator[str, str]):
    """Simple implementation for testing"""

    def evaluate(self, evaluation_case: EvaluationData[str, str]) -> EvaluationOutput:
        score = 1.0 if evaluation_case.actual_output == evaluation_case.expected_output else 0.0
        return EvaluationOutput(score=score, test_pass=score > 0.5, reason="Test evaluation")


@pytest.fixture
def evaluation_data():
    return EvaluationData(input="test input", actual_output="actual", expected_output="expected", name="case")


def test_evaluator_not_implemented_evaluate(evaluation_data):
    """Test that base Evaluator raises NotImplementedError evaluate"""
    evaluator = Evaluator[str, str]()

    with pytest.raises(NotImplementedError, match="This method should be implemented in subclasses"):
        evaluator.evaluate(evaluation_data)


@pytest.mark.asyncio
async def test_evaluator_evaluate_async_delegates_to_evaluate(evaluation_data):
    """Test that base evaluate_async delegates to evaluate via asyncio.to_thread"""
    evaluator = Evaluator[str, str]()

    # Base evaluate() raises NotImplementedError, which should propagate through evaluate_async
    with pytest.raises(
        NotImplementedError,
        match="This method should be implemented in subclasses.",
    ):
        await evaluator.evaluate_async(evaluation_data)


@pytest.mark.asyncio
async def test_evaluator_evaluate_async_fallback_calls_evaluate(evaluation_data):
    """Test that evaluate_async correctly calls evaluate for subclasses that only implement evaluate"""
    evaluator = SimpleEvaluator()

    # SimpleEvaluator only needs evaluate() — evaluate_async should delegate to it
    result = await evaluator.evaluate_async(evaluation_data)
    assert result.score == 0.0
    assert result.test_pass is False


def test_evaluator_custom_implementation(evaluation_data):
    """Test that simple implementation works"""
    evaluator = SimpleEvaluator()

    result = evaluator.evaluate(evaluation_data)

    assert isinstance(result, EvaluationOutput)
    assert result.score == 0.0  # evaluation data has conflicting outputs
    assert result.test_pass is False
    assert result.reason == "Test evaluation"


@pytest.mark.asyncio
async def test_evaluator_custom_evaluate_async(evaluation_data):
    """Test that simple implementation works for evaluate_async"""
    evaluator = SimpleEvaluator()
    result = await evaluator.evaluate_async(evaluation_data)

    assert isinstance(result, EvaluationOutput)
    assert result.score == 0.0  # evaluation data has conflicting outputs
    assert result.test_pass is False
    assert result.reason == "Test evaluation"


def test_to_dict_evaluator():
    """Test that evaluator to_dict works properly"""
    evaluator = Evaluator()
    evaluator_dict = evaluator.to_dict()
    assert evaluator_dict["evaluator_type"] == "Evaluator"
    assert len(evaluator_dict) == 1


def test_get_model_id_with_string():
    """Test _get_model_id with string model ID"""
    evaluator = Evaluator()
    model_id = evaluator._get_model_id("anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert model_id == "anthropic.claude-3-5-sonnet-20241022-v2:0"


def test_get_model_id_with_none():
    """Test _get_model_id with None returns default Bedrock model ID"""
    evaluator = Evaluator()
    model_id = evaluator._get_model_id(None)
    assert model_id == DEFAULT_BEDROCK_MODEL_ID


def test_get_model_id_with_model_instance():
    """Test _get_model_id with Model instance"""

    evaluator = Evaluator()
    mock_model = MagicMock(spec=Model)
    mock_model.config = {"model_id": "test-model-id"}

    model_id = evaluator._get_model_id(mock_model)
    assert model_id == "test-model-id"


def test_get_model_id_with_model_instance_no_config():
    """Test _get_model_id with Model instance without config returns empty string"""

    evaluator = Evaluator()
    mock_model = MagicMock(spec=Model)
    del mock_model.config

    model_id = evaluator._get_model_id(mock_model)
    assert model_id == ""


def test_to_dict_with_model_instance():
    """Test that to_dict properly serializes Model instances to model_id"""

    mock_model = MagicMock(spec=Model)
    mock_model.config = {"model_id": "test-model-123"}

    evaluator = OutputEvaluator(rubric="test rubric", model=mock_model)
    evaluator_dict = evaluator.to_dict()

    assert evaluator_dict["evaluator_type"] == "OutputEvaluator"
    assert evaluator_dict["rubric"] == "test rubric"
    assert "model" not in evaluator_dict
    assert evaluator_dict["model_id"] == "test-model-123"


def test_to_dict_with_string_model():
    """Test that to_dict handles string model IDs correctly"""

    evaluator = OutputEvaluator(rubric="test rubric", model="bedrock-model-id")
    evaluator_dict = evaluator.to_dict()

    assert evaluator_dict["evaluator_type"] == "OutputEvaluator"
    assert evaluator_dict["rubric"] == "test rubric"
    assert evaluator_dict["model"] == "bedrock-model-id"


def test_to_dict_omits_default_none_model():
    """model=None means 'resolve the default at runtime', so it must not be serialized.

    Writing it out as model_id=DEFAULT_BEDROCK_MODEL_ID pins every reloaded experiment's
    judge to that specific model and loses the runtime-default semantics.
    """

    evaluator = OutputEvaluator(rubric="test rubric", model=None)
    evaluator_dict = evaluator.to_dict()

    assert evaluator_dict["evaluator_type"] == "OutputEvaluator"
    assert evaluator_dict["rubric"] == "test rubric"
    assert "model" not in evaluator_dict
    assert "model_id" not in evaluator_dict


def test_none_model_survives_round_trip_as_none():
    """A default-model evaluator must reload with model=None, not an explicit pin."""
    original = OutputEvaluator(rubric="test rubric", model=None)
    experiment = Experiment(cases=[Case(name="c", input="i", expected_output="o")], evaluators=[original])

    reloaded = Experiment.from_dict(experiment.to_dict())

    assert reloaded.evaluators[0].model is None


def test_has_text_content_with_single_text_at_start():
    """Test _has_text_content with TextContent at index 0"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[TextContent(text="Hello")])

    assert evaluator._has_text_content(msg) is True


def test_has_text_content_with_text_after_tool_call():
    """Test _has_text_content with TextContent not at index 0"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(
        content=[
            ToolCallContent(name="calculator", arguments={"x": 1}, tool_call_id="t1"),
            TextContent(text="Let me calculate that"),
        ]
    )

    assert evaluator._has_text_content(msg) is True


def test_has_text_content_with_no_text():
    """Test _has_text_content with no TextContent blocks"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[ToolCallContent(name="calculator", arguments={"x": 1}, tool_call_id="t1")])

    assert evaluator._has_text_content(msg) is False


def test_has_text_content_with_multiple_text_blocks():
    """Test _has_text_content with multiple TextContent blocks"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[TextContent(text="Hello"), TextContent(text="World")])

    assert evaluator._has_text_content(msg) is True


def test_has_text_content_with_empty_content():
    """Test _has_text_content with empty content list"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[])

    assert evaluator._has_text_content(msg) is False


def test_extract_text_content_single_block():
    """Test _extract_text_content with single TextContent block"""
    evaluator = SimpleEvaluator()
    msg = UserMessage(content=[TextContent(text="Hello world")])

    result = evaluator._extract_text_content(msg)
    assert result == "Hello world"


def test_extract_text_content_multiple_blocks():
    """Test _extract_text_content with multiple TextContent blocks"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[TextContent(text="Hello"), TextContent(text="world")])

    result = evaluator._extract_text_content(msg)
    assert result == "Hello world"


def test_extract_text_content_text_not_at_start():
    """Test _extract_text_content with TextContent not at index 0"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(
        content=[
            ToolCallContent(name="calculator", arguments={"x": 1}, tool_call_id="t1"),
            TextContent(text="Let me calculate"),
        ]
    )

    result = evaluator._extract_text_content(msg)
    assert result == "Let me calculate"


def test_extract_text_content_mixed_content():
    """Test _extract_text_content with mixed content types"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(
        content=[
            TextContent(text="First text"),
            ToolCallContent(name="calculator", arguments={"x": 1}, tool_call_id="t1"),
            TextContent(text="Second text"),
        ]
    )

    result = evaluator._extract_text_content(msg)
    assert result == "First text Second text"


def test_extract_text_content_no_text():
    """Test _extract_text_content with no TextContent blocks"""
    evaluator = SimpleEvaluator()
    msg = AssistantMessage(content=[ToolCallContent(name="calculator", arguments={"x": 1}, tool_call_id="t1")])

    result = evaluator._extract_text_content(msg)
    assert result == ""


def test_extract_text_content_empty_content():
    """Test _extract_text_content with empty content list"""
    evaluator = SimpleEvaluator()
    msg = UserMessage(content=[])

    result = evaluator._extract_text_content(msg)
    assert result == ""


def test_extract_text_content_user_message_with_tool_result():
    """Test _extract_text_content with UserMessage containing tool results and text"""
    evaluator = SimpleEvaluator()
    msg = UserMessage(
        content=[
            ToolResultContent(content="Result: 42", tool_call_id="t1"),
            TextContent(text="Here's the result"),
        ]
    )

    result = evaluator._extract_text_content(msg)
    assert result == "Here's the result"


def _span_info():
    now = datetime.now()
    return SpanInfo(session_id="s", start_time=now, end_time=now)


def _trace_input(session_history):
    return TraceLevelInput(
        span_info=_span_info(),
        agent_response=TextContent(text="final answer"),
        session_history=session_history,
    )


def test_extract_user_prompt_empty_history():
    """No session history yields an empty prompt."""
    evaluator = SimpleEvaluator()
    assert evaluator._extract_user_prompt(_trace_input([])) == ""


def test_extract_user_prompt_walks_back_past_tool_execution_list():
    """The user query is reachable when a tool-execution list is the last history entry (#355)."""
    evaluator = SimpleEvaluator()
    tool_exec = [
        ToolExecution(
            tool_call=ToolCall(name="calculator", arguments={"x": 1}, tool_call_id="t1"),
            tool_result=ToolResult(content="1", tool_call_id="t1"),
        )
    ]
    history = [UserMessage(content=[TextContent(text="What is 1?")]), tool_exec]

    assert evaluator._extract_user_prompt(_trace_input(history)) == "What is 1?"


def test_extract_user_prompt_text_not_first_content_block():
    """A user message whose text is not at index 0 still yields the query (PR #405 review).

    _has_text_content passes on any TextContent block, but reading only content[0]
    would miss the text here and fall through to the wrong (or no) turn.
    """
    evaluator = SimpleEvaluator()
    user_msg = UserMessage(
        content=[
            ToolResultContent(content="tool output", tool_call_id="t1"),
            TextContent(text="the real question"),
        ]
    )
    tool_exec = [
        ToolExecution(
            tool_call=ToolCall(name="calculator", arguments={"x": 1}, tool_call_id="t2"),
            tool_result=ToolResult(content="2", tool_call_id="t2"),
        )
    ]
    history = [user_msg, tool_exec]

    assert evaluator._extract_user_prompt(_trace_input(history)) == "the real question"


def test_extract_user_prompt_returns_most_recent_user_turn():
    """With multiple user turns, the nearest one (not an earlier turn) is returned."""
    evaluator = SimpleEvaluator()
    history = [
        UserMessage(content=[TextContent(text="first question")]),
        AssistantMessage(content=[TextContent(text="first answer")]),
        UserMessage(content=[ToolResultContent(content="ctx", tool_call_id="t1"), TextContent(text="second question")]),
        [
            ToolExecution(
                tool_call=ToolCall(name="calculator", arguments={"x": 1}, tool_call_id="t2"),
                tool_result=ToolResult(content="3", tool_call_id="t2"),
            )
        ],
    ]

    assert evaluator._extract_user_prompt(_trace_input(history)) == "second question"


def test_get_name_defaults_to_class_name():
    """Without a name kwarg, get_name() falls back to the class name."""
    evaluator = SimpleEvaluator()
    assert evaluator.get_name() == "SimpleEvaluator"
    assert evaluator.get_name() == evaluator.get_type_name()


def test_get_name_uses_explicit_name():
    """An explicit name kwarg overrides the class-name fallback."""
    evaluator = SimpleEvaluator(name="my_simple_check")
    assert evaluator.get_name() == "my_simple_check"
    # get_type_name() still reports the class for from_dict registry lookups.
    assert evaluator.get_type_name() == "SimpleEvaluator"


class TestFormatTools:
    """Tests for _format_tools covering parameter formatting behavior."""

    def setup_method(self):
        self.evaluator = SimpleEvaluator()

    def test_format_tools_no_parameters(self):
        """Tool with no parameters shows only name and description."""
        tools = [ToolConfig(name="get_time", description="Returns the current time")]
        result = self.evaluator._format_tools(tools)
        assert result == "- get_time: Returns the current time"

    def test_format_tools_no_description(self):
        """Tool with no description uses fallback text."""
        tools = [ToolConfig(name="noop", description=None)]
        result = self.evaluator._format_tools(tools)
        assert result == "- noop: No description"

    def test_format_tools_with_parameters_required_and_optional(self):
        """Tool with parameters shows type, required markers, and descriptions."""
        tools = [
            ToolConfig(
                name="search",
                description="Search the web",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "description": "Max results"},
                    },
                    "required": ["query"],
                },
            )
        ]
        result = self.evaluator._format_tools(tools)
        expected = (
            "- search: Search the web\n"
            "  Parameters:\n"
            "    - query (string (required)): Search query\n"
            "    - limit (integer): Max results"
        )
        assert result == expected

    def test_format_tools_parameter_missing_description(self):
        """Parameters without a description field render as empty string."""
        tools = [
            ToolConfig(
                name="ping",
                description="Ping a host",
                parameters={
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                    },
                    "required": ["host"],
                },
            )
        ]
        result = self.evaluator._format_tools(tools)
        expected = "- ping: Ping a host\n  Parameters:\n    - host (string (required)): "
        assert result == expected

    def test_format_tools_empty_properties(self):
        """Parameters dict with empty/absent properties should NOT produce a dangling 'Parameters:' header."""
        tools = [
            ToolConfig(
                name="health_check",
                description="Check system health",
                parameters={"type": "object", "properties": {}},
            )
        ]
        result = self.evaluator._format_tools(tools)
        assert result == "- health_check: Check system health"
        assert "Parameters:" not in result

    def test_format_tools_parameters_without_properties_key(self):
        """Parameters dict that has no 'properties' key at all should NOT produce a dangling header."""
        tools = [
            ToolConfig(
                name="reset",
                description="Reset state",
                parameters={"type": "object", "required": ["confirm"]},
            )
        ]
        result = self.evaluator._format_tools(tools)
        assert result == "- reset: Reset state"
        assert "Parameters:" not in result

    def test_format_tools_multiple_tools(self):
        """Multiple tools are separated by newlines."""
        tools = [
            ToolConfig(name="tool_a", description="First tool"),
            ToolConfig(
                name="tool_b",
                description="Second tool",
                parameters={
                    "type": "object",
                    "properties": {"x": {"type": "number", "description": "A number"}},
                    "required": ["x"],
                },
            ),
        ]
        result = self.evaluator._format_tools(tools)
        expected = "- tool_a: First tool\n- tool_b: Second tool\n  Parameters:\n    - x (number (required)): A number"
        assert result == expected


def test_extract_user_prompt_after_json_round_trip():
    """A TraceLevelInput reloaded from JSON must still yield the user's prompt, not the assistant's reply."""
    evaluator = SimpleEvaluator()
    now = datetime(2026, 1, 1)
    trace_input = TraceLevelInput(
        span_info=SpanInfo(session_id="s1", start_time=now, end_time=now),
        agent_response=TextContent(text="Paris"),
        session_history=[
            UserMessage(content=[TextContent(text="What is the capital of France?")]),
            AssistantMessage(content=[TextContent(text="Paris")]),
        ],
    )

    restored = TraceLevelInput.model_validate_json(trace_input.model_dump_json())

    assert evaluator._extract_user_prompt(restored) == "What is the capital of France?"


@pytest.mark.parametrize("value,expected", [(0, 0.0), (0.0, 0.0), (0.75, 0.75), (1, 1.0), (1.0, 1.0)])
def test_validate_pass_threshold_accepts_numbers_in_range(value, expected):
    result = Evaluator._validate_pass_threshold(value)

    assert result == expected
    assert isinstance(result, float)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_validate_pass_threshold_rejects_values_out_of_range(value):
    with pytest.raises(ValueError, match="pass_threshold must be between 0.0 and 1.0"):
        Evaluator._validate_pass_threshold(value)


@pytest.mark.parametrize("value", [True, False, "0.5", None])
def test_validate_pass_threshold_rejects_non_numbers(value):
    with pytest.raises(TypeError, match="pass_threshold must be a number"):
        Evaluator._validate_pass_threshold(value)


class ThresholdAggregatedEvaluator(Evaluator[str, str]):
    """Opts into `_aggregate_by_pass_threshold`, as the tool-level judges do."""

    def __init__(self, pass_threshold: float = 1.0):
        super().__init__()
        self.pass_threshold = self._validate_pass_threshold(pass_threshold)
        self.aggregator = self._aggregate_by_pass_threshold


def _yes_no_rows(yes: int, no: int) -> list[EvaluationOutput]:
    rows = [EvaluationOutput(score=1.0, test_pass=True, reason="yes") for _ in range(yes)]
    return rows + [EvaluationOutput(score=0.0, test_pass=False, reason="no") for _ in range(no)]


@pytest.mark.parametrize(
    "pass_threshold,yes,no,expected_pass",
    [
        (1.0, 5, 0, True),
        (1.0, 4, 1, False),
        (0.8, 4, 1, True),
        (0.8, 3, 1, False),
        (0.0, 0, 3, True),
    ],
)
def test_aggregate_by_pass_threshold_passes_on_share_of_yes_rows(pass_threshold, yes, no, expected_pass):
    evaluator = ThresholdAggregatedEvaluator(pass_threshold=pass_threshold)

    score, passed, _ = evaluator.aggregator(_yes_no_rows(yes, no))

    assert score == yes / (yes + no)
    assert passed is expected_pass


def test_aggregate_by_pass_threshold_fails_a_case_with_no_rows():
    """No tool calls means nothing was judged, so even a threshold of 0.0 must not pass the case."""
    evaluator = ThresholdAggregatedEvaluator(pass_threshold=0.0)

    assert evaluator.aggregator([]) == (0.0, False, "No evaluation outputs produced")


def test_aggregate_by_pass_threshold_at_default_matches_default_aggregator():
    evaluator = ThresholdAggregatedEvaluator()

    for rows in (_yes_no_rows(3, 0), _yes_no_rows(2, 1), _yes_no_rows(0, 2)):
        assert evaluator.aggregator(rows) == Evaluator._default_aggregator(rows)
