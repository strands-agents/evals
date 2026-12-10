import ast
import json
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.models import Model
from strands.types.exceptions import EventLoopException

import strands_evals
from strands_evals.evaluators import HelpfulnessEvaluator, InteractionsEvaluator, OutputEvaluator
from strands_evals.evaluators._judge_tools import MAX_REFUSED_TURNS, JudgeToolCallError, JudgeToolGuard
from strands_evals.evaluators.helpfulness_evaluator import HelpfulnessScore
from strands_evals.types import EvaluationData
from strands_evals.types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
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

Call = tuple[str, dict[str, Any]]


class ScriptedJudge(Model):
    """Replays one list of tool calls per model call; the last list repeats once the script runs out."""

    def __init__(self, turns: list[list[Call]]) -> None:
        self.turns = turns
        self.calls = 0
        self.seen: list[list[dict[str, Any]]] = []
        self.config: dict[str, Any] = {"model_id": "scripted-judge"}

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # noqa: ANN001
        raise NotImplementedError
        yield  # pragma: no cover

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs) -> AsyncIterator[dict]:  # noqa: ANN001
        self.seen.append(list(messages))
        turn = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        yield {"messageStart": {"role": "assistant"}}
        for index, (name, arguments) in enumerate(turn):
            tool_use = {"toolUseId": f"call-{self.calls}-{index}", "name": name}
            yield {"contentBlockStart": {"start": {"toolUse": tool_use}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
        yield {
            "metadata": {
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            }
        }


class Rating(BaseModel):
    score: int


def tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [block["toolResult"] for message in messages for block in message["content"] if "toolResult" in block]


@pytest.fixture
def evaluation_data():
    now = datetime.now()
    info = SpanInfo(session_id="s", start_time=now, end_time=now)
    question = UserMessage(role=Role.USER, content=[TextContent(text="What is the capital of France?")])
    call = AssistantMessage(
        role=Role.ASSISTANT,
        content=[ToolCallContent(name="search_web", arguments={"query": "capital of France"}, tool_call_id="c1")],
    )
    trace = Trace(
        spans=[
            InferenceSpan(span_info=info, messages=[question, call]),
            ToolExecutionSpan(
                span_info=info,
                span_type=SpanType.TOOL_EXECUTION,
                tool_call=ToolCall(name="search_web", arguments={"query": "capital of France"}, tool_call_id="c1"),
                tool_result=ToolResult(content="Paris is the capital of France", tool_call_id="c1"),
            ),
            AgentInvocationSpan(
                span_info=info, user_prompt="What is the capital of France?", agent_response="Paris", available_tools=[]
            ),
        ],
        trace_id="t",
        session_id="s",
    )
    return EvaluationData(
        input="What is the capital of France?",
        actual_output="Paris",
        actual_trajectory=Session(traces=[trace], session_id="s"),
        name="case",
    )


def test_a_call_to_a_missing_tool_is_refused_and_the_judge_then_rates():
    model = ScriptedJudge([[("get_details", {"id": 1})], [("Rating", {"score": 3})]])
    agent = Agent(model=model, callback_handler=None, plugins=[JudgeToolGuard()])

    result = agent("rate it", structured_output_model=Rating)

    assert result.structured_output == Rating(score=3)
    assert model.calls == 2
    assert tool_results(model.seen[1]) == [
        {
            "toolUseId": "call-1-0",
            "status": "error",
            "content": [
                {
                    "text": "There is no tool named 'get_details'. The tool calls in what you are evaluating were made "
                    "by the agent under evaluation and are not available to you. Give your evaluation now with the "
                    "structured output tool."
                }
            ],
        }
    ]


def test_a_judge_that_keeps_calling_missing_tools_is_stopped():
    model = ScriptedJudge([[("get_details", {"id": 1})]])
    agent = Agent(model=model, callback_handler=None, plugins=[JudgeToolGuard()])

    with pytest.raises(EventLoopException, match="called tools it doesn't have") as raised:
        agent("rate it", structured_output_model=Rating)

    assert isinstance(raised.value.__cause__, JudgeToolCallError)
    assert model.calls == MAX_REFUSED_TURNS + 1


def test_parallel_calls_in_one_turn_count_as_one_turn():
    parallel = [("get_details", {"id": i}) for i in range(21)]
    model = ScriptedJudge([parallel] * MAX_REFUSED_TURNS + [[("Rating", {"score": 1})]])
    agent = Agent(model=model, callback_handler=None, plugins=[JudgeToolGuard()])

    result = agent("rate it", structured_output_model=Rating)

    assert result.structured_output == Rating(score=1)
    assert len(tool_results(model.seen[1])) == 21


def test_a_tool_the_judge_was_given_still_runs():
    looked_up: list[str] = []

    @tool
    def lookup(term: str) -> str:
        """Look up a term."""
        looked_up.append(term)
        return "found"

    model = ScriptedJudge(
        [
            [("lookup", {"term": "Paris"})],
            [("EvaluationOutput", {"score": 1.0, "test_pass": True, "reason": "correct"})],
        ]
    )
    evaluator = OutputEvaluator(rubric="Is it correct?", model=model, tools=[lookup])

    [output] = evaluator.evaluate(EvaluationData(input="q", actual_output="Paris", name="case"))

    assert looked_up == ["Paris"]
    assert output.score == 1.0
    assert tool_results(model.seen[1])[0]["status"] == "success"


def test_an_evaluator_whose_judge_calls_the_evaluated_agents_tool_still_rates(evaluation_data):
    model = ScriptedJudge(
        [
            [("search_web", {"query": "capital of France"})],
            [("HelpfulnessRating", {"reasoning": "answers it", "score": HelpfulnessScore.VERY_HELPFUL.value})],
        ]
    )

    [output] = HelpfulnessEvaluator(model=model).evaluate(evaluation_data)

    assert output.label == HelpfulnessScore.VERY_HELPFUL
    assert model.calls == 2


@pytest.mark.asyncio
async def test_an_async_evaluator_whose_judge_keeps_calling_tools_raises(evaluation_data):
    model = ScriptedJudge([[("search_web", {"query": "capital of France"})]])

    with pytest.raises(EventLoopException, match="called tools it doesn't have") as raised:
        await HelpfulnessEvaluator(model=model).evaluate_async(evaluation_data)

    assert isinstance(raised.value.__cause__, JudgeToolCallError)
    assert model.calls == MAX_REFUSED_TURNS + 1


def interactions_case(count: int) -> EvaluationData:
    return EvaluationData(
        input="q",
        actual_output="a",
        name="case",
        actual_interactions=[
            {"node_name": f"node{i}", "dependencies": [], "messages": [f"m{i}"]} for i in range(count)
        ],
    )


@pytest.mark.parametrize("count", [1, 3])
def test_a_judge_whose_history_is_trimmed_is_still_stopped(count):
    # InteractionsEvaluator's judge trims its history before each model call, so its message count stays the same.
    model = ScriptedJudge([[("search_web", {})]])

    with pytest.raises(EventLoopException, match="called tools it doesn't have") as raised:
        InteractionsEvaluator(rubric="r", model=model).evaluate(interactions_case(count))

    assert isinstance(raised.value.__cause__, JudgeToolCallError)
    assert model.calls == MAX_REFUSED_TURNS + 1


@pytest.mark.asyncio
async def test_an_async_judge_whose_history_is_trimmed_is_still_stopped():
    model = ScriptedJudge([[("search_web", {})]])

    with pytest.raises(EventLoopException, match="called tools it doesn't have") as raised:
        await InteractionsEvaluator(rubric="r", model=model).evaluate_async(interactions_case(3))

    assert isinstance(raised.value.__cause__, JudgeToolCallError)
    assert model.calls == MAX_REFUSED_TURNS + 1


def test_the_limit_applies_to_each_invocation_of_a_judge():
    # One judge agent rates every interaction; refused turns don't add up across them.
    stray = [[("search_web", {})]] * MAX_REFUSED_TURNS
    rating = [("EvaluationOutput", {"score": 1.0, "test_pass": True, "reason": "ok"})]
    model = ScriptedJudge([*stray, rating] * 4)

    outputs = InteractionsEvaluator(rubric="r", model=model).evaluate(interactions_case(4))

    assert [output.score for output in outputs] == [1.0] * 4
    assert model.calls == 4 * (MAX_REFUSED_TURNS + 1)


def judge_sources() -> list[Path]:
    root = Path(strands_evals.__file__).parent
    return [*sorted((root / "evaluators").rglob("*.py")), root / "experimental" / "context_utilization_evaluator.py"]


def test_every_judge_agent_gets_its_own_guard():
    # A guard built inside each Agent(...) call can't be shared between judges running at once.
    missing = []
    agents = 0
    for path in judge_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Agent"):
                continue
            agents += 1
            plugins = next((keyword.value for keyword in node.keywords if keyword.arg == "plugins"), None)
            fresh = isinstance(plugins, ast.List) and any(
                isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id == "JudgeToolGuard"
                for item in plugins.elts
            )
            if not fresh:
                missing.append(f"{path.name}:{node.lineno}")

    assert agents >= 39
    assert missing == []
