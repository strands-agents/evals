import asyncio
import inspect
import logging
import os
import random
import shutil
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from strands import tool as strands_tool
from strands.models.model import Model
from strands.types.exceptions import ContextWindowOverflowException, EventLoopException, ModelThrottledException

from strands_evals import Case, DiagnosisConfig, EvaluationReport, Experiment
from strands_evals import evaluators as builtin_evaluators
from strands_evals._file_io import write_bytes_atomically
from strands_evals.evaluators import (
    Contains,
    Equals,
    Evaluator,
    InteractionsEvaluator,
    OutputEvaluator,
    SkillInstructionFollowingEvaluator,
    SkillInvoked,
    SkillSelectionAccuracyEvaluator,
    StartsWith,
    ToolCalled,
    TrajectoryEvaluator,
)
from strands_evals.evaluators._judge_tools import JudgeToolCallError
from strands_evals.evaluators.skill_selection_accuracy_evaluator import SkillSelectionScore
from strands_evals.experiment import is_throttling_error
from strands_evals.providers.trace_provider import TraceProvider
from strands_evals.tools.evaluation_tools import any_order_match_scorer, exact_match_scorer, in_order_match_scorer
from strands_evals.types import COULD_NOT_EVALUATE, EvaluationData, EvaluationOutput
from strands_evals.types.evaluation import NOT_APPLICABLE
from strands_evals.types.trace import (
    AgentInvocationSpan,
    Session,
    SpanInfo,
    ToolConfig,
    Trace,
)


class MockEvaluator(Evaluator[str, str]):
    def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
        # Simple mock: pass if actual equals expected
        score = 1.0 if evaluation_case.actual_output == evaluation_case.expected_output else 0.0
        return [EvaluationOutput(score=score, test_pass=score > 0.5, reason="Mock evaluation")]


class MockEvaluator2(Evaluator[str, str]):
    """Second mock evaluator that always returns 0.5 for distinguishable results"""

    def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
        return [EvaluationOutput(score=0.5, test_pass=True, reason="Mock evaluation 2")]


class ThrowingEvaluator(Evaluator[str, str]):
    """Evaluator that always throws an exception - used to test error isolation"""

    def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
        raise RuntimeError("Evaluator exploded")


class OverflowEvaluator(Evaluator[str, str]):
    """Evaluator whose judge prompt overflows the context window - used to test could-not-evaluate."""

    def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
        raise ContextWindowOverflowException("Input is too long for requested model")


@pytest.fixture
def mock_evaluator():
    return MockEvaluator()


@pytest.fixture
def mock_span():
    """Fixture that creates a mock span for tracing tests"""
    span = MagicMock()
    span.__enter__ = MagicMock(return_value=span)
    span.__exit__ = MagicMock(return_value=False)
    return span


@pytest.fixture
def simple_task():
    """Fixture that provides a simple echo task function"""

    def task(case):
        return case.input

    return task


def test_experiment__init__full(mock_evaluator):
    """Test creating an Experiment with test cases and evaluators"""
    cases = [
        Case(name="test1", input="hello", expected_output="world"),
        Case(name="test2", input="foo", expected_output="bar"),
    ]

    experiment = Experiment(cases=cases, evaluators=[mock_evaluator])

    assert len(experiment.cases) == 2
    assert experiment.evaluators == [mock_evaluator]

    # Test with multiple evaluators
    eval2 = MockEvaluator2()
    experiment2 = Experiment(cases=cases, evaluators=[mock_evaluator, eval2])
    assert len(experiment2.evaluators) == 2


def test_experiment__init__partial_cases():
    """Test creating an Experiment with test cases only"""
    cases = [
        Case(name="test1", input="hello", expected_output="world"),
        Case(name="test2", input="foo", expected_output="bar"),
    ]

    experiment = Experiment(cases=cases)

    assert len(experiment.cases) == 2
    # Should have default evaluator list
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], Evaluator)


def test_experiment__init__partial_evaluators():
    """Test creating an Experiment with evaluators only"""
    evaluator = Evaluator()
    experiment = Experiment(evaluators=[evaluator])

    assert len(experiment.cases) == 0
    assert experiment.evaluators == [evaluator]


def test_experiment_cases_getter_deep_copy():
    """Test cases getter should return deep copies"""
    case = Case(name="test", input="hello", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    retrieved = experiment.cases
    retrieved[0].name = "modified"

    assert experiment.cases == [case]


def test_experiment_cases_setter():
    """Test cases setter updates experiment"""
    case1 = Case(name="test1", input="hello", expected_output="world")
    case2 = Case(name="test2", input="hi", expected_output="there")
    experiment = Experiment(cases=[case1], evaluators=[MockEvaluator()])

    experiment.cases = [case2]
    assert experiment.cases == [case2]


def test_experiment_evaluators_getter():
    """Test evaluators getter returns evaluators"""
    evaluator = MockEvaluator()
    experiment = Experiment(cases=[], evaluators=[evaluator])

    retrieved = experiment.evaluators
    assert retrieved == [evaluator]


def test_experiment_evaluators_setter():
    """Test evaluators setter updates experiment"""
    eval1 = Evaluator()
    eval2 = MockEvaluator()
    experiment = Experiment(cases=[], evaluators=[eval1])

    experiment.evaluators = [eval2]
    assert experiment.evaluators == [eval2]

    # Test setting multiple evaluators
    eval3 = MockEvaluator2()
    experiment.evaluators = [eval2, eval3]
    assert experiment.evaluators == [eval2, eval3]


@pytest.mark.asyncio
async def test_experiment__run_task_async_with_input_update():
    """Test _run_task_async with dictionary output containing updated input"""
    case = Case(name="test", input="original_input", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    def task_with_input_update(c):
        return {"output": f"response to {c.input}", "input": "async_updated_input"}

    result = await experiment._run_task_async(task_with_input_update, case)

    assert result.input == "async_updated_input"
    assert result.actual_output == "response to original_input"


def test_experiment_run_evaluations_async_function_raises_error(mock_evaluator):
    """Test run_evaluations raises ValueError when async task is passed"""
    case = Case(name="test", input="hello", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[mock_evaluator])

    async def async_task(c):
        return f"response to {c.input}"

    with pytest.raises(ValueError, match="Async task is not supported. Please use run_evaluations_async instead."):
        experiment.run_evaluations(async_task)


@pytest.mark.asyncio
async def test_experiment__run_task_async_with_sync_task():
    """Test _run_task_async with a synchronous task function"""

    def sync_task(c):
        return c.input

    case = Case(name="test", input="hello", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])
    evaluation_context = await experiment._run_task_async(sync_task, case)
    assert evaluation_context.input == "hello"
    assert evaluation_context.actual_output == "hello"
    assert evaluation_context.expected_output == "world"


@pytest.mark.asyncio
async def test_experiment__run_task_async_with_async_task():
    """Test _run_task_async with an asynchronous task function"""

    async def async_task(c):
        return c.input

    case = Case(name="test", input="hello", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])
    evaluation_context = await experiment._run_task_async(async_task, case)
    assert evaluation_context.input == "hello"
    assert evaluation_context.actual_output == "hello"
    assert evaluation_context.expected_output == "world"


def test_experiment_run_evaluations(mock_evaluator):
    """Test complete evaluation run"""
    cases = [
        Case(name="match", input="hello", expected_output="hello"),
        Case(name="no_match", input="foo", expected_output="bar"),
    ]
    experiment = Experiment(cases=cases, evaluators=[mock_evaluator])

    def echo_task(c):
        return c.input

    report = experiment.run_evaluations(echo_task)

    # Single-evaluator runs tag every case row with the evaluator name.
    assert {row["evaluator"] for row in report.cases} == {"MockEvaluator"}
    assert len(report.scores) == 2
    assert report.scores[0] == 1.0  # match
    assert report.scores[1] == 0.0  # no match
    assert report.test_passes[0] is True
    assert report.test_passes[1] is False
    assert report.overall_score == 0.5
    assert len(report.cases) == 2

    # Multi-evaluator runs flatten across evaluators; each row is tagged with its evaluator.
    experiment2 = Experiment(cases=cases, evaluators=[mock_evaluator, MockEvaluator2()])
    report2 = experiment2.run_evaluations(echo_task)
    assert {row["evaluator"] for row in report2.cases} == {"MockEvaluator", "MockEvaluator2"}
    assert len(report2.scores) == 4

    by_evaluator: dict[str, list[float]] = {"MockEvaluator": [], "MockEvaluator2": []}
    for row, score in zip(report2.cases, report2.scores, strict=True):
        by_evaluator[row["evaluator"]].append(score)
    assert by_evaluator["MockEvaluator"] == [1.0, 0.0]  # match, no_match
    assert by_evaluator["MockEvaluator2"] == [0.5, 0.5]  # always 0.5


def test_experiment_run_evaluations_task_executed_once():
    """Test that task is executed only once per case even with multiple evaluators"""
    task_call_count = 0

    def counting_task(c):
        nonlocal task_call_count
        task_call_count += 1
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator(), MockEvaluator2()])

    experiment.run_evaluations(counting_task)

    # Task should be called once per case, not once per evaluator
    assert task_call_count == 1


def test_experiment_to_dict_empty(mock_evaluator):
    """Test converting empty experiment to dictionary"""
    experiment = Experiment(cases=[], evaluators=[mock_evaluator])
    assert experiment.to_dict() == {"cases": [], "evaluators": [{"evaluator_type": "MockEvaluator"}]}


def test_experiment_to_dict_non_empty(mock_evaluator):
    """Test converting non-empty experiment to dictionary"""
    cases = [Case(name="test", input="hello", expected_output="world")]
    experiment = Experiment(cases=cases, evaluators=[mock_evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [{"evaluator_type": "MockEvaluator"}],
    }

    # Test with multiple evaluators
    eval2 = OutputEvaluator(rubric="test rubric")
    experiment2 = Experiment(cases=cases, evaluators=[mock_evaluator, eval2])
    result = experiment2.to_dict()
    assert len(result["evaluators"]) == 2
    assert result["evaluators"][0] == {"evaluator_type": "MockEvaluator"}
    assert result["evaluators"][1]["evaluator_type"] == "OutputEvaluator"


def test_experiment_to_dict_OutputEvaluator_full():
    """Test converting experiment with OutputEvaluator to dictionary with no defaults."""
    cases = [Case(name="test", input="hello", expected_output="world")]
    evaluator = OutputEvaluator(rubric="rubric", model="model", include_inputs=False, system_prompt="system prompt")
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [
            {
                "evaluator_type": "OutputEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }


def test_experiment_to_dict_OutputEvaluator_default():
    """Test converting experiment with OutputEvaluator to dictionary with defaults.
    The evaluator's data should not include default information."""
    cases = [Case(name="test", input="hello", expected_output="world")]
    evaluator = OutputEvaluator(rubric="rubric")
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    result = experiment.to_dict()
    assert result == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [{"evaluator_type": "OutputEvaluator", "rubric": "rubric"}],
    }


def test_experiment_to_dict_TrajectoryEvaluator_default():
    """Test converting experiment with TrajectoryEvaluator to dictionary with defaults.
    The evaluator's data should not include default information."""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    evaluator = TrajectoryEvaluator(rubric="rubric")
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": ["step1", "step2"],
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [
            {
                "evaluator_type": "TrajectoryEvaluator",
                "rubric": "rubric",
            }
        ],
    }


def test_experiment_to_dict_TrajectoryEvaluator_full():
    """Test converting experiment with TrajectoryEvaluator to dictionary with no defaults."""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    evaluator = TrajectoryEvaluator(rubric="rubric", model="model", include_inputs=False, system_prompt="system prompt")
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": ["step1", "step2"],
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [
            {
                "evaluator_type": "TrajectoryEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }


def test_experiment_to_dict_InteractionsEvaluator_default():
    """Test converting experiment with InteractionsEvaluator to dictionary with defaults."""
    interactions = [{"node_name": "agent1", "dependencies": [], "messages": ["hello"]}]
    cases = [Case(name="test", input="hello", expected_output="world", expected_interactions=interactions)]
    evaluator = InteractionsEvaluator(rubric="rubric")
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": interactions,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [
            {
                "evaluator_type": "InteractionsEvaluator",
                "rubric": "rubric",
            }
        ],
    }


def test_experiment_to_dict_InteractionsEvaluator_full():
    """Test converting experiment with InteractionsEvaluator to dictionary with no defaults."""
    interactions = [{"node_name": "agent1", "dependencies": [], "messages": ["hello"]}]
    cases = [Case(name="test", input="hello", expected_output="world", expected_interactions=interactions)]
    evaluator = InteractionsEvaluator(
        rubric="rubric", model="model", include_inputs=False, system_prompt="system prompt"
    )
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": "hello",
                "expected_output": "world",
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": interactions,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [
            {
                "evaluator_type": "InteractionsEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }


def test_experiment_to_dict_case_dict():
    """Test converting experiment with Case with dictionaries as types."""
    case = Case(name="test", input={"field1": "hello"}, expected_output={"field2": "world"}, metadata={})
    evaluator = MockEvaluator()
    experiment = Experiment(cases=[case], evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": {"field1": "hello"},
                "expected_output": {"field2": "world"},
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": {},
            }
        ],
        "evaluators": [{"evaluator_type": "MockEvaluator"}],
    }


def test_experiment_to_dict_case_function():
    """Test converting experiment with Case with function as types."""

    def simple_echo(query):
        return query

    case = Case(name="test", input=simple_echo)
    evaluator = MockEvaluator()
    experiment = Experiment(cases=[case], evaluators=[evaluator])
    session_id = experiment.cases[0].session_id
    assert experiment.to_dict() == {
        "cases": [
            {
                "name": "test",
                "session_id": session_id,
                "input": simple_echo,
                "expected_output": None,
                "expected_assertion": None,
                "expected_trajectory": None,
                "expected_interactions": None,
                "expected_environment_state": None,
                "metadata": None,
            }
        ],
        "evaluators": [{"evaluator_type": "MockEvaluator"}],
    }


def test_experiment_from_dict_custom():
    """Test creating an Experiment with a custom evaluator and empty cases"""
    dict_experiment = {"cases": [], "evaluators": [{"evaluator_type": "MockEvaluator"}]}
    experiment = Experiment.from_dict(dict_experiment, custom_evaluators=[MockEvaluator])
    assert experiment.cases == []
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], MockEvaluator)

    # Test with multiple evaluators
    dict_experiment2 = {
        "cases": [],
        "evaluators": [
            {"evaluator_type": "MockEvaluator"},
            {"evaluator_type": "OutputEvaluator", "rubric": "test"},
        ],
    }
    experiment2 = Experiment.from_dict(dict_experiment2, custom_evaluators=[MockEvaluator])
    assert len(experiment2.evaluators) == 2
    assert isinstance(experiment2.evaluators[0], MockEvaluator)
    assert isinstance(experiment2.evaluators[1], OutputEvaluator)


def test_experiment_from_dict_OutputEvaluator():
    """Test creating an Experiment with a OutputEvaluator"""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    dict_experiment = {
        "cases": cases,
        "evaluators": [
            {
                "evaluator_type": "OutputEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }
    experiment = Experiment.from_dict(dict_experiment, custom_evaluators=[OutputEvaluator])
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], OutputEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model == "model"
    assert experiment.evaluators[0].include_inputs is False
    assert experiment.evaluators[0].system_prompt == "system prompt"


def test_experiment_from_dict_OutputEvaluator_defaults():
    """Test creating an Experiment with a OutputEvaluator with defaults"""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    dict_experiment = {"cases": cases, "evaluators": [{"evaluator_type": "OutputEvaluator", "rubric": "rubric"}]}
    experiment = Experiment.from_dict(dict_experiment, custom_evaluators=[OutputEvaluator])
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], OutputEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model is None
    assert experiment.evaluators[0].include_inputs is True


def test_experiment_from_dict_with_model_id():
    """Test creating an Experiment from dict with model_id (should convert to model parameter)"""
    cases = [Case(name="test", input="hello", expected_output="world")]
    dict_experiment = {
        "cases": cases,
        "evaluators": [
            {
                "evaluator_type": "OutputEvaluator",
                "rubric": "test rubric",
                "model_id": "anthropic.claude-3-5-sonnet-20241022-v2:0",
            }
        ],
    }
    experiment = Experiment.from_dict(dict_experiment)

    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], OutputEvaluator)
    assert experiment.evaluators[0].rubric == "test rubric"
    assert experiment.evaluators[0].model == "anthropic.claude-3-5-sonnet-20241022-v2:0"


def test_experiment_to_dict_from_dict_roundtrip_with_model():
    """Test that to_dict and from_dict work correctly for roundtrip with model"""

    # Create experiment with Model instance
    mock_model = MagicMock(spec=Model)
    mock_model.config = {"model_id": "test-model-roundtrip"}

    cases = [Case(name="test", input="hello", expected_output="world")]
    evaluator = OutputEvaluator(rubric="test rubric", model=mock_model)
    experiment = Experiment(cases=cases, evaluators=[evaluator])

    # Serialize to dict
    experiment_dict = experiment.to_dict()
    assert experiment_dict["evaluators"][0]["model_id"] == "test-model-roundtrip"
    assert "model" not in experiment_dict["evaluators"][0]

    # Deserialize from dict
    restored_experiment = Experiment.from_dict(experiment_dict)
    assert len(restored_experiment.evaluators) == 1
    assert isinstance(restored_experiment.evaluators[0], OutputEvaluator)
    assert restored_experiment.evaluators[0].model == "test-model-roundtrip"


def test_experiment_to_dict_from_dict_roundtrip_with_string_model():
    """Test that to_dict and from_dict work correctly for roundtrip with string model"""
    cases = [Case(name="test", input="hello", expected_output="world")]
    evaluator = OutputEvaluator(rubric="test rubric", model="bedrock-model-id")
    experiment = Experiment(cases=cases, evaluators=[evaluator])

    # Serialize to dict
    experiment_dict = experiment.to_dict()
    assert experiment_dict["evaluators"][0]["model"] == "bedrock-model-id"

    # Deserialize from dict
    restored_experiment = Experiment.from_dict(experiment_dict)
    assert len(restored_experiment.evaluators) == 1
    assert isinstance(restored_experiment.evaluators[0], OutputEvaluator)
    assert restored_experiment.evaluators[0].model == "bedrock-model-id"


def test_experiment_from_dict_TrajectoryEvaluator():
    """Test creating an Experiment with a TrajectoryEvaluator"""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    dict_experiment = {
        "cases": cases,
        "evaluators": [
            {
                "evaluator_type": "TrajectoryEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }
    experiment = Experiment.from_dict(dict_experiment, custom_evaluators=[TrajectoryEvaluator])
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], TrajectoryEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model == "model"
    assert experiment.evaluators[0].include_inputs is False
    assert experiment.evaluators[0].system_prompt == "system prompt"


def test_experiment_from_dict_TrajectoryEvaluator_defaults():
    """Test creating an Experiment with a Trajectory evaluator with defaults"""
    cases = [Case(name="test", input="hello", expected_output="world", expected_trajectory=["step1", "step2"])]
    dict_experiment = {"cases": cases, "evaluators": [{"evaluator_type": "TrajectoryEvaluator", "rubric": "rubric"}]}
    experiment = Experiment.from_dict(dict_experiment, custom_evaluators=[TrajectoryEvaluator])
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], TrajectoryEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model is None
    assert experiment.evaluators[0].include_inputs is True


def test_experiment_from_dict_InteractionsEvaluator():
    """Test creating an Experiment with an InteractionsEvaluator"""
    interactions = [{"node_name": "agent1", "dependencies": [], "message": "hello"}]
    cases = [Case(name="test", input="hello", expected_output="world", expected_interactions=interactions)]
    dict_experiment = {
        "cases": cases,
        "evaluators": [
            {
                "evaluator_type": "InteractionsEvaluator",
                "rubric": "rubric",
                "model": "model",
                "include_inputs": False,
                "system_prompt": "system prompt",
            }
        ],
    }
    experiment = Experiment.from_dict(dict_experiment)
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], InteractionsEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model == "model"
    assert experiment.evaluators[0].include_inputs is False
    assert experiment.evaluators[0].system_prompt == "system prompt"


def test_experiment_from_dict_InteractionsEvaluator_defaults():
    """Test creating an Experiment with an Interactions evaluator with defaults"""
    interactions = [{"node_name": "agent1", "dependencies": [], "message": "hello"}]
    cases = [Case(name="test", input="hello", expected_output="world", expected_interactions=interactions)]
    dict_experiment = {"cases": cases, "evaluators": [{"evaluator_type": "InteractionsEvaluator", "rubric": "rubric"}]}
    experiment = Experiment.from_dict(dict_experiment)
    assert experiment.cases == cases
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], InteractionsEvaluator)
    assert experiment.evaluators[0].rubric == "rubric"
    assert experiment.evaluators[0].model is None
    assert experiment.evaluators[0].include_inputs is True


@pytest.mark.parametrize(
    "evaluator_type",
    [
        "CoherenceEvaluator",
        "ConcisenessEvaluator",
        "CorrectnessEvaluator",
        "FaithfulnessEvaluator",
        "GoalSuccessRateEvaluator",
        "HarmfulnessEvaluator",
        "HelpfulnessEvaluator",
        "InstructionFollowingEvaluator",
        "RefusalEvaluator",
        "ResponseRelevanceEvaluator",
        "StereotypingEvaluator",
        "ToolParameterAccuracyEvaluator",
        "ToolSelectionAccuracyEvaluator",
        "MultimodalCorrectnessEvaluator",
        "MultimodalFaithfulnessEvaluator",
        "MultimodalInstructionFollowingEvaluator",
        "MultimodalOutputEvaluator",
        "MultimodalOverallQualityEvaluator",
    ],
)
def test_experiment_from_dict_builtin_evaluators_round_trip(evaluator_type):
    """Built-in evaluators serialized via to_dict round-trip through from_dict without custom_evaluators."""

    cls = getattr(builtin_evaluators, evaluator_type)
    sig = inspect.signature(cls.__init__)
    kwargs = {
        name: "rubric"
        for name, param in sig.parameters.items()
        if name != "self" and param.default is inspect.Parameter.empty
    }
    serialized = cls(**kwargs).to_dict()
    experiment = Experiment.from_dict({"cases": [], "evaluators": [serialized]})
    assert len(experiment.evaluators) == 1
    assert isinstance(experiment.evaluators[0], cls)


@pytest.mark.parametrize("evaluator_class", [OutputEvaluator, TrajectoryEvaluator])
def test_experiment_to_file_round_trip_with_evaluator_tools(tmp_path, evaluator_class):
    """An evaluator with tools survives to_file/from_file: string tools round-trip,
    decorated-function tools are skipped instead of crashing serialization (issues #373, #381)."""

    @strands_tool
    def verify_claim(claim: str) -> str:
        """Verify a claim."""
        return "verified"

    cases = [Case(name="test", input="hello")]
    evaluator = evaluator_class(rubric="rubric", tools=[verify_claim, "my_pkg.calculator"])
    experiment = Experiment(cases=cases, evaluators=[evaluator])
    file_path = tmp_path / "experiment.json"

    experiment.to_file(str(file_path))
    loaded = Experiment.from_file(str(file_path))

    assert len(loaded.evaluators) == 1
    assert isinstance(loaded.evaluators[0], evaluator_class)
    assert loaded.evaluators[0].tools == ["my_pkg.calculator"]
    if evaluator_class is TrajectoryEvaluator:  # the judge still gets the built-in scorers
        assert loaded.evaluators[0]._tools == [
            exact_match_scorer,
            in_order_match_scorer,
            any_order_match_scorer,
            "my_pkg.calculator",
        ]


def test_experiment_to_file_rejects_nan_without_corrupting_existing_file(tmp_path):
    """to_file() raises on NaN values instead of writing invalid JSON, and leaves an
    existing file untouched (issue #380)."""
    file_path = tmp_path / "experiment.json"
    Experiment(cases=[Case(name="ok", input="hello")]).to_file(str(file_path))
    original = file_path.read_bytes()

    bad = Experiment(cases=[Case(name="bad", input=float("nan"))])
    with pytest.raises(ValueError, match="Cannot write experiment"):
        bad.to_file(str(file_path))

    assert file_path.read_bytes() == original


def test_experiment_to_file_rejects_unpaired_surrogates_without_writing(tmp_path):
    """to_file() raises on strings with unpaired surrogates instead of leaving a
    truncated, invalid JSON file behind (issue #380)."""
    file_path = tmp_path / "experiment.json"
    bad = Experiment(cases=[Case(name="bad", input="path_\udcff")])

    # The UnicodeEncodeError is wrapped in the same ValueError as the NaN case.
    with pytest.raises(ValueError, match="Cannot write experiment"):
        bad.to_file(str(file_path))

    assert not file_path.exists()


def test_experiment_to_file_round_trips_after_skipping_unwritable_tools(tmp_path):
    """An experiment whose bad evaluator tools were skipped by to_dict() must save and
    reload cleanly. This guards against the tool check and the file writer drifting
    apart again (issue #380)."""
    evaluator = OutputEvaluator(
        rubric="rubric",
        tools=[{"name": "t", "default": float("nan")}, "my_pkg.calc_\udcff", "my_pkg.calculator"],
    )
    experiment = Experiment(cases=[Case(name="ok", input="hello")], evaluators=[evaluator])
    file_path = tmp_path / "experiment.json"

    experiment.to_file(str(file_path))
    loaded = Experiment.from_file(str(file_path))

    assert loaded.evaluators[0].tools == ["my_pkg.calculator"]


def test_experiment_to_file_preserves_existing_file_on_write_and_replace_errors(tmp_path, monkeypatch):
    """Partial write failures and os.replace errors leave the existing file intact and delete temp files."""
    file_path = tmp_path / "experiment.json"
    Experiment(cases=[Case(name="orig", input="hello")]).to_file(str(file_path))
    original = file_path.read_bytes()

    real_open = Path.open

    class _FailWriter:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def write(self, data):
            self._inner.write(data[:10])
            raise OSError("partial write error")

    with monkeypatch.context() as m:
        m.setattr(
            Path,
            "open",
            lambda self, mode="r", *a, **kw: (
                _FailWriter(real_open(self, mode, *a, **kw))
                if mode == "xb" and self.name.startswith(f".{file_path.name}.")
                else real_open(self, mode, *a, **kw)
            ),
        )
        with pytest.raises(OSError, match="partial write error"):
            Experiment(cases=[Case(name="new", input="world")]).to_file(str(file_path))
        assert file_path.read_bytes() == original and [p.name for p in tmp_path.iterdir()] == ["experiment.json"]

    monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("replace error")))
    with pytest.raises(OSError, match="replace error"):
        Experiment(cases=[Case(name="new", input="world")]).to_file(str(file_path))
    assert file_path.read_bytes() == original and [p.name for p in tmp_path.iterdir()] == ["experiment.json"]


@pytest.mark.parametrize("follow_symlinks", [True, False])
def test_write_bytes_atomically_symlinks_and_permissions(tmp_path, monkeypatch, follow_symlinks):
    """Atomic writer preserves POSIX permissions, follows symlinks when requested, and copies mode bits."""
    if os.name != "nt":
        fp = tmp_path / "perm.json"
        Experiment(cases=[Case(name="v1", input="a")]).to_file(str(fp))
        fp.chmod(0o640)
        Experiment(cases=[Case(name="v2", input="b")]).to_file(str(fp))
        assert stat.S_IMODE(fp.stat().st_mode) == 0o640 and Experiment.from_file(str(fp)).cases[0].input == "b"

    link, real = tmp_path / "latest.json", tmp_path / "real.json"
    real.write_bytes(b"old")
    link.write_bytes(b"old")  # stands for what the mocked link points to, so each mode replaces a file
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == link)
    monkeypatch.setattr(Path, "resolve", lambda self: real if self == link else self)
    copied, real_copymode = [], shutil.copymode
    monkeypatch.setattr(shutil, "copymode", lambda s, d: (copied.append((s, d)), real_copymode(s, d))[1])

    write_bytes_atomically(link, b"new", follow_symlinks=follow_symlinks)
    written, untouched = (real, link) if follow_symlinks else (link, real)
    assert written.read_bytes() == b"new" and untouched.read_bytes() == b"old"
    # The mode comes from the file that is replaced: the link's target when followed, else the link's own path.
    assert [source for source, _ in copied] == [written]


def test_experiment_to_file_rejects_readonly_destination(tmp_path):
    """Writing to an existing read-only file raises PermissionError and leaves it intact."""
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root bypasses read-only permissions")

    file_path = tmp_path / "experiment.json"
    Experiment(cases=[Case(name="orig", input="hello")]).to_file(str(file_path))
    original = file_path.read_bytes()
    file_path.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            Experiment(cases=[Case(name="new", input="world")]).to_file(str(file_path))
        assert file_path.read_bytes() == original
        assert [p.name for p in tmp_path.iterdir()] == ["experiment.json"]
    finally:
        file_path.chmod(0o644)


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async():
    """Test run_evaluations_async with a simple task"""

    def task(c):
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    case1 = Case(name="test1", input="world", expected_output="world")
    experiment = Experiment(cases=[case, case1], evaluators=[MockEvaluator()])

    report = await experiment.run_evaluations_async(task)

    assert {row["evaluator"] for row in report.cases} == {"MockEvaluator"}
    assert len(report.scores) == 2
    assert all(score == 1.0 for score in report.scores)
    assert all(test_pass for test_pass in report.test_passes)
    assert report.overall_score == 1.0

    # Multi-evaluator runs flatten across evaluators.
    experiment2 = Experiment(cases=[case], evaluators=[MockEvaluator(), MockEvaluator2()])
    report2 = await experiment2.run_evaluations_async(task)
    by_evaluator = {row["evaluator"]: report2.scores[i] for i, row in enumerate(report2.cases)}
    assert by_evaluator["MockEvaluator"] == 1.0
    assert by_evaluator["MockEvaluator2"] == 0.5


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_with_async_task():
    """Test run_evaluations_async with an async task"""

    async def async_task(c):
        await asyncio.sleep(0.01)
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    case1 = Case(name="test1", input="world", expected_output="world")
    experiment = Experiment(cases=[case, case1], evaluators=[MockEvaluator()])
    report = await experiment.run_evaluations_async(async_task)

    assert len(report.scores) == 2
    assert all(score == 1.0 for score in report.scores)
    assert all(test_pass for test_pass in report.test_passes)
    assert report.overall_score == 1.0


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_preserves_input_order():
    """Test that run_evaluations_async returns results in input order regardless of completion order"""
    cases = [Case(name=f"case_{i}", input=f"input_{i}", expected_output=f"input_{i}") for i in range(10)]
    experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

    async def variable_delay_task(c):
        await asyncio.sleep(random.uniform(0.01, 0.1))
        return c.input

    report = await experiment.run_evaluations_async(variable_delay_task, max_workers=5)

    for i, case_data in enumerate(report.cases):
        assert case_data["name"] == f"case_{i}", (
            f"report.cases[{i}] has name '{case_data['name']}', expected 'case_{i}'"
        )
        assert case_data["input"] == f"input_{i}"


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_runs_case_evaluators_concurrently():
    """Test that a case's evaluators run concurrently and keep their declared order in the report"""
    running = 0
    peak = 0

    class SleepingEvaluator(Evaluator[str, str]):
        def __init__(self, name: str, delay: float):
            super().__init__(name=name)
            self.delay = delay

        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            raise NotImplementedError

        async def evaluate_async(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(self.delay)
            running -= 1
            return [EvaluationOutput(score=1.0, test_pass=True, reason=self.get_name())]

    experiment = Experiment(
        cases=[Case(name="case", input="hello")],
        evaluators=[SleepingEvaluator("slow", 0.05), SleepingEvaluator("fast", 0.01)],
    )
    report = await experiment.run_evaluations_async(lambda c: c.input, max_workers=1)

    assert peak == 2
    assert [case_data["evaluator"] for case_data in report.cases] == ["slow", "fast"]


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_with_errors():
    """Test run_evaluations_async handles errors gracefully"""

    def failing_task(c):
        if c.input == "hello":
            raise ValueError("Test error")
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    case1 = Case(name="test1", input="world", expected_output="world")
    experiment = Experiment(cases=[case, case1], evaluators=[MockEvaluator()])
    report = await experiment.run_evaluations_async(failing_task)

    assert len(report.scores) == 2
    # One of the cases should have failed (score 0) and one passed (score 1)
    assert 0.0 in report.scores
    assert 1.0 in report.scores
    # Check that error message is in reasons
    error_reasons = [r for r in report.reasons if "Test error" in r]
    assert len(error_reasons) == 1


def test_experiment_run_evaluations_with_interactions():
    """Test evaluation run with interactions data"""
    interactions = [{"node_name": "agent1", "dependencies": [], "messages": ["test message"]}]
    case = Case(name="test", input="hello", expected_output="world", expected_interactions=interactions)
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    def task_with_interactions(c):
        return {"output": c.input, "interactions": interactions}

    report = experiment.run_evaluations(task_with_interactions)

    assert len(report.cases) == 1
    assert report.cases[0]["actual_interactions"] == interactions
    assert report.cases[0]["expected_interactions"] == interactions


def test_experiment_init_always_initializes_tracer():
    """Test that Experiment always initializes tracer in __init__"""
    with patch("strands_evals.experiment.get_tracer") as mock_get_tracer:
        mock_tracer = MagicMock()
        mock_get_tracer.return_value = mock_tracer

        experiment = Experiment(cases=[], evaluators=[MockEvaluator()])

        mock_get_tracer.assert_called_once()
        assert experiment._tracer == mock_tracer


def test_experiment_run_evaluations_creates_spans(mock_span, simple_task):
    """Test that run_evaluations creates spans with correct attributes"""
    case = Case(name="test_case", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span) as mock_start_span:
        experiment.run_evaluations(simple_task)

        # Verify spans were created
        assert mock_start_span.called
        # Verify set_attributes was called with evaluation results
        mock_span.set_attributes.assert_called()


def test_experiment_run_evaluations_with_trajectory_in_span(mock_span):
    """Test that run_evaluations includes trajectory in span attributes"""
    case = Case(name="test_case", input="hello", expected_output="world")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):

        def task_with_trajectory(c):
            return {"output": c.input, "trajectory": ["step1", "step2"]}

        experiment.run_evaluations(task_with_trajectory)

        # Check that set_attributes was called
        mock_span.set_attributes.assert_called()


def test_experiment_run_evaluations_with_interactions_in_span(mock_span):
    """Test that run_evaluations includes interactions in span attributes"""
    interactions = [{"node_name": "agent1", "dependencies": [], "messages": ["hello"]}]
    case = Case(name="test_case", input="hello", expected_output="world", expected_interactions=interactions)
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):

        def task_with_interactions(c):
            return {"output": c.input, "interactions": interactions}

        experiment.run_evaluations(task_with_interactions)

        # Check that set_attributes was called
        mock_span.set_attributes.assert_called()


def test_experiment_run_evaluations_records_exception_in_span(mock_span):
    """Test that run_evaluations handles exceptions gracefully"""
    case = Case(name="test_case", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    def failing_task(c):
        raise ValueError("Test error")

    report = experiment.run_evaluations(failing_task)

    # Verify error was handled and report contains error info
    assert len(report.scores) == 1
    assert report.scores[0] == 0
    assert report.test_passes[0] is False
    assert "Test error" in report.reasons[0]


def test_experiment_run_evaluations_with_unnamed_case(mock_span, simple_task):
    """Test that run_evaluations handles unnamed cases correctly"""
    case = Case(input="hello", expected_output="hello")  # No name
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):
        with patch("strands_evals.experiment.format_trace_id", return_value="mock_trace_id"):
            report = experiment.run_evaluations(simple_task)

            # Should complete successfully
            assert report.scores[0] == 1.0


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_creates_spans(mock_span):
    """Test that run_evaluations_async creates spans"""
    case = Case(name="async_test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span) as mock_start_span:
        with patch("strands_evals.experiment.format_trace_id", return_value="mock_trace_id"):

            async def async_task(c):
                return c.input

            await experiment.run_evaluations_async(async_task)

            # Verify execute_case, task_execution, and evaluator spans were created
            calls = mock_start_span.call_args_list
            assert len(calls) == 3

            # execute_case span has case.name and case.input attributes
            assert calls[0][0][0] == "execute_case async_test"
            assert calls[0][1]["attributes"]["gen_ai.evaluation.case.name"] == "async_test"
            assert calls[0][1]["attributes"]["gen_ai.evaluation.case.input"] == '"hello"'

            # task_execution span has task.type and case.name attributes
            assert calls[1][0][0] == "task_execution async_test"
            assert calls[1][1]["attributes"]["gen_ai.evaluation.task.type"] == "agent_task"
            assert calls[1][1]["attributes"]["gen_ai.evaluation.case.name"] == "async_test"

            # evaluator span has evaluation.name and case.name attributes
            assert calls[2][0][0] == "evaluator MockEvaluator"
            assert calls[2][1]["attributes"]["gen_ai.evaluation.name"] == "MockEvaluator"
            assert calls[2][1]["attributes"]["gen_ai.evaluation.case.name"] == "async_test"


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_data_attrs_on_task_span():
    """Test that data attributes (input, expected_output, etc.) are set on the task_execution span, not execute_case."""
    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    # Create distinct mock spans so we can tell which span gets which set_attributes call
    case_span = MagicMock()
    case_span.__enter__ = MagicMock(return_value=case_span)
    case_span.__exit__ = MagicMock(return_value=False)
    task_span = MagicMock()
    task_span.__enter__ = MagicMock(return_value=task_span)
    task_span.__exit__ = MagicMock(return_value=False)
    eval_span = MagicMock()
    eval_span.__enter__ = MagicMock(return_value=eval_span)
    eval_span.__exit__ = MagicMock(return_value=False)

    spans = [case_span, task_span, eval_span]
    span_index = 0

    def fake_start_span(name, **kwargs):
        nonlocal span_index
        span = spans[span_index]
        span_index += 1
        return span

    with patch.object(experiment._tracer, "start_as_current_span", side_effect=fake_start_span):
        with patch("strands_evals.experiment.format_trace_id", return_value="mock_trace_id"):

            async def async_task(c):
                return c.input

            await experiment.run_evaluations_async(async_task)

            # data attributes should be on task_span, NOT case_span
            task_span.set_attributes.assert_called_once()
            data_attrs = task_span.set_attributes.call_args[0][0]
            assert "gen_ai.evaluation.data.input" in data_attrs
            assert "gen_ai.evaluation.data.expected_output" in data_attrs
            assert "gen_ai.evaluation.data.actual_output" in data_attrs
            assert "gen_ai.evaluation.data.has_trajectory" in data_attrs
            assert "gen_ai.evaluation.data.has_interactions" in data_attrs

            # case_span should NOT have data attributes set via set_attributes
            for call in case_span.set_attributes.call_args_list:
                attrs = call[0][0]
                assert "gen_ai.evaluation.data.input" not in attrs


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_records_exception(mock_span):
    """Test that run_evaluations_async records exceptions"""
    case = Case(name="async_test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):

        async def failing_async_task(c):
            raise ValueError("Async test error")

        report = await experiment.run_evaluations_async(failing_async_task)

        # Verify the error was handled gracefully
        assert len(report.scores) == 1
        assert report.scores[0] == 0
        assert "Async test error" in report.reasons[0]


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_with_dict_output(mock_span):
    """Test that run_evaluations_async handles dict output with trajectory/interactions"""
    interactions = [{"node_name": "agent1", "dependencies": [], "messages": ["hello"]}]
    case = Case(name="async_test", input="hello", expected_output="world", expected_interactions=interactions)
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):
        with patch("strands_evals.experiment.format_trace_id", return_value="mock_trace_id"):

            async def async_task_with_dict(c):
                return {"output": c.input, "trajectory": ["step1"], "interactions": interactions}

            await experiment.run_evaluations_async(async_task_with_dict)

            # Check that set_attributes was called (trajectory/interactions are set via set_attributes)
            mock_span.set_attributes.assert_called()
            # Verify has_trajectory and has_interactions flags are set
            set_attrs_calls = mock_span.set_attributes.call_args_list
            has_trajectory_set = any(
                "gen_ai.evaluation.data.has_trajectory" in call[0][0] for call in set_attrs_calls if call[0]
            )
            has_interactions_set = any(
                "gen_ai.evaluation.data.has_interactions" in call[0][0] for call in set_attrs_calls if call[0]
            )
            assert has_trajectory_set
            assert has_interactions_set


def test_experiment_run_evaluations_multiple_cases(mock_span, simple_task):
    """Test that each case is evaluated correctly"""
    cases = [
        Case(name="case1", input="hello", expected_output="hello"),
        Case(name="case2", input="world", expected_output="world"),
    ]
    experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

    with patch.object(experiment._tracer, "start_as_current_span", return_value=mock_span):
        with patch("strands_evals.experiment.format_trace_id", return_value="mock_trace_id"):
            report = experiment.run_evaluations(simple_task)

            assert len(report.scores) == 2
            assert all(score == 1.0 for score in report.scores)


def test_experiment_run_evaluations_evaluator_error_isolated():
    """Test that one evaluator failing doesn't affect other evaluators."""
    case = Case(name="test", input="hello", expected_output="hello")

    # MockEvaluator succeeds, ThrowingEvaluator fails
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator(), ThrowingEvaluator()])

    def echo_task(c):
        return c.input

    report = experiment.run_evaluations(echo_task)

    # Multi-evaluator runs return one flattened report; rows are tagged by evaluator.
    assert len(report.scores) == 2

    rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
    mock_idx = rows_by_evaluator["MockEvaluator"]
    throwing_idx = rows_by_evaluator["ThrowingEvaluator"]

    # MockEvaluator should succeed
    assert report.scores[mock_idx] == 1.0
    assert report.test_passes[mock_idx] is True
    assert report.reasons[mock_idx] == "Mock evaluation"

    # ThrowingEvaluator should fail with error message
    assert report.scores[throwing_idx] == 0
    assert report.test_passes[throwing_idx] is False
    assert "Evaluator error" in report.reasons[throwing_idx]
    assert "Evaluator exploded" in report.reasons[throwing_idx]


def test_experiment_run_evaluations_context_overflow_is_not_applicable():
    """A judge whose prompt overflows the context window yields a could-not-evaluate result.

    Nothing was judged, so the row fails (pass/fail gates still catch it) but is marked
    COULD_NOT_EVALUATE, which keeps its placeholder 0.0 out of the overall score.
    """
    case = Case(name="test", input="hello", expected_output="hello")

    # MockEvaluator succeeds (1.0); OverflowEvaluator's judge overflows.
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator(), OverflowEvaluator()])

    report = experiment.run_evaluations(lambda c: c.input)

    rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
    overflow_idx = rows_by_evaluator["OverflowEvaluator"]

    # Fail-closed: a run where the judge never read the trace must not pass a gate.
    assert report.test_passes[overflow_idx] is False
    assert "Could not evaluate" in report.reasons[overflow_idx]
    overflow_rows = report.detailed_results[overflow_idx]
    assert len(overflow_rows) == 1
    assert overflow_rows[0].label == NOT_APPLICABLE
    assert overflow_rows[0].test_pass is False
    assert overflow_rows[0].could_not_evaluate is True
    assert overflow_rows[0].metadata == {COULD_NOT_EVALUATE: "judge_context_window_exceeded"}

    # The unjudged case is excluded from the overall score, so only MockEvaluator's 1.0 counts.
    assert EvaluationReport.is_applicable(overflow_rows) is False
    assert report.overall_score == 1.0


def test_experiment_run_evaluations_wrapped_context_overflow_is_detected():
    """An overflow re-raised from another exception is still recognized, by type, via the cause chain."""

    class WrappingEvaluator(Evaluator[str, str]):
        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            try:
                raise ContextWindowOverflowException("Input is too long for requested model")
            except ContextWindowOverflowException as e:
                raise RuntimeError("judge call failed") from e

    experiment = Experiment(cases=[Case(name="t", input="x")], evaluators=[WrappingEvaluator()])

    report = experiment.run_evaluations(lambda c: c.input)

    assert report.detailed_results[0][0].could_not_evaluate is True
    assert report.test_passes[0] is False


def test_experiment_run_evaluations_judge_stopped_for_missing_tools_is_not_applicable():
    """A judge stopped for calling tools it doesn't have never judged, so its row is could-not-evaluate."""

    class StrayingEvaluator(Evaluator[str, str]):
        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            # As the judge agent raises it: Strands wraps the hook's error in EventLoopException.
            try:
                raise JudgeToolCallError("The judge called tools it doesn't have")
            except JudgeToolCallError as e:
                raise EventLoopException(e) from e

    experiment = Experiment(
        cases=[Case(name="t", input="x", expected_output="x")], evaluators=[MockEvaluator(), StrayingEvaluator()]
    )

    report = experiment.run_evaluations(lambda c: c.input)

    rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
    straying = rows_by_evaluator["StrayingEvaluator"]
    assert report.test_passes[straying] is False
    assert "Could not evaluate: judge kept calling tools it doesn't have" in report.reasons[straying]
    [row] = report.detailed_results[straying]
    assert row.could_not_evaluate is True
    assert row.metadata == {COULD_NOT_EVALUATE: "judge_called_missing_tools"}
    assert report.overall_score == 1.0


def test_experiment_run_evaluations_error_after_a_handled_overflow_is_still_a_failure():
    """An overflow that was caught and handled sits only in `__context__`; a later real error is not an overflow."""

    class RetryingEvaluator(Evaluator[str, str]):
        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            try:
                raise ContextWindowOverflowException("Input is too long for requested model")
            except ContextWindowOverflowException:
                raise ValueError("retry with a shorter prompt failed: bad rubric")  # noqa: B904

    experiment = Experiment(cases=[Case(name="t", input="x")], evaluators=[RetryingEvaluator()])

    report = experiment.run_evaluations(lambda c: c.input)

    assert report.detailed_results[0] == []
    assert report.test_passes[0] is False
    assert "Evaluator error" in report.reasons[0]


@pytest.mark.parametrize(
    "message",
    ["expected_output too long for comparison", "context window", "max_tokens reached", "input too large"],
)
def test_experiment_run_evaluations_overflow_like_message_is_still_a_failure(message):
    """Only the exception type marks an overflow. A message that merely sounds like one is a real error."""

    class MessageEvaluator(Evaluator[str, str]):
        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            raise ValueError(message)

    experiment = Experiment(cases=[Case(name="t", input="x")], evaluators=[MessageEvaluator()])

    report = experiment.run_evaluations(lambda c: c.input)

    assert report.detailed_results[0] == []  # the generic failure shape, not an unjudged row
    assert report.test_passes[0] is False
    assert report.overall_score == 0.0
    assert "Evaluator error" in report.reasons[0]


def test_experiment_run_evaluations_evaluator_error_still_fails():
    """A non-overflow evaluator error stays a genuine score-0 failure (not dropped as N/A)."""
    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[ThrowingEvaluator()])

    report = experiment.run_evaluations(lambda c: c.input)

    assert report.scores[0] == 0
    assert report.test_passes[0] is False
    assert report.detailed_results[0] == []
    # Empty detailed_results is applicable, so this failure counts toward the score.
    assert report.overall_score == 0.0


def testis_throttling_error_detects_model_throttled_exception():
    """Test that ModelThrottledException is detected as throttling error"""
    exc = ModelThrottledException("Too many tokens")
    assert is_throttling_error(exc) is True


def testis_throttling_error_detects_event_loop_exception_wrapping_model_throttled():
    """Test that EventLoopException wrapping ModelThrottledException is detected as throttling error"""
    exc = EventLoopException(ModelThrottledException("Too many tokens"), {})
    assert is_throttling_error(exc) is True


def testis_throttling_error_detects_event_loop_exception_wrapping_botocore_throttling():
    """Test that EventLoopException wrapping a botocore throttling error is detected"""

    class ThrottlingException(Exception):
        pass

    exc = EventLoopException(ThrottlingException("Rate limit exceeded"), {})
    assert is_throttling_error(exc) is True

    client_error = ClientError({"Error": {"Code": "ThrottlingException", "Message": "Test"}}, "TestOperation")
    assert is_throttling_error(EventLoopException(client_error, {})) is True


def testis_throttling_error_ignores_event_loop_exception_wrapping_non_throttling():
    """Test that EventLoopException wrapping a non-throttling error is not detected"""
    exc = EventLoopException(ValueError("not throttling"), {})
    assert is_throttling_error(exc) is False


def testis_throttling_error_judges_nested_event_loop_exception_by_innermost_cause():
    """Test that nested EventLoopExceptions are judged by the innermost cause"""
    throttled = EventLoopException(EventLoopException(ModelThrottledException("Too many tokens"), {}), {})
    assert is_throttling_error(throttled) is True

    not_throttled = EventLoopException(EventLoopException(ValueError("not throttling"), {}), {})
    assert is_throttling_error(not_throttled) is False


def testis_throttling_error_detects_botocore_throttling():
    """Test that botocore ThrottlingException is detected"""

    # Create a mock exception with ThrottlingException class name
    class ThrottlingException(Exception):
        pass

    exc = ThrottlingException("Rate limit exceeded")
    assert is_throttling_error(exc) is True


def testis_throttling_error_detects_client_error_with_codes():
    """Test that ClientError with throttling codes is detected"""
    # Test various throttling error codes
    throttling_codes = [
        "ThrottlingException",
        "TooManyRequestsException",
        "RequestLimitExceeded",
        "ServiceUnavailable",
        "ProvisionedThroughputExceededException",
    ]

    for code in throttling_codes:
        exc = ClientError({"Error": {"Code": code, "Message": "Test"}}, "TestOperation")
        assert is_throttling_error(exc) is True, f"Failed to detect {code}"


def testis_throttling_error_ignores_regular_exceptions():
    """Test that regular exceptions are not detected as throttling"""
    regular_exceptions = [
        ValueError("Invalid input"),
        RuntimeError("Runtime error"),
        TypeError("Type error"),
    ]

    for exc in regular_exceptions:
        assert is_throttling_error(exc) is False


def testis_throttling_error_ignores_client_error_non_throttling():
    """Test that ClientError with non-throttling codes is not detected"""
    exc = ClientError({"Error": {"Code": "ValidationException", "Message": "Invalid"}}, "TestOperation")
    assert is_throttling_error(exc) is False


def test_experiment_run_evaluations_retries_on_throttling():
    """Test that run_evaluations retries task execution on throttling errors"""
    call_count = 0

    def throttling_task(c):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise ModelThrottledException("Too many tokens")
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
        with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
            report = experiment.run_evaluations(throttling_task)

    # Task should have been retried
    assert call_count == 3
    assert report.scores[0] == 1.0
    assert report.test_passes[0] is True


def test_experiment_run_evaluations_fails_after_max_retries():
    """Test that run_evaluations fails after max retries on throttling"""
    call_count = 0

    def always_throttling_task(c):
        nonlocal call_count
        call_count += 1
        raise ModelThrottledException("Too many tokens")

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("strands_evals.experiment._MAX_RETRY_ATTEMPTS", 3):
        with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
            with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
                report = experiment.run_evaluations(always_throttling_task)

    # Should have retried max times
    assert call_count == 3
    assert report.scores[0] == 0
    assert report.test_passes[0] is False
    assert "An error occurred" in report.reasons[0]


def test_experiment_run_evaluations_no_retry_on_non_throttling():
    """Test that run_evaluations doesn't retry on non-throttling errors"""
    call_count = 0

    def non_throttling_error_task(c):
        nonlocal call_count
        call_count += 1
        raise ValueError("Invalid input")

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    report = experiment.run_evaluations(non_throttling_error_task)

    # Should NOT have retried
    assert call_count == 1
    assert report.scores[0] == 0
    assert "Invalid input" in report.reasons[0]


def test_experiment_run_evaluations_no_retry_on_event_loop_exception_non_throttling():
    """Test that run_evaluations doesn't retry an EventLoopException wrapping a non-throttling error"""
    call_count = 0

    def event_loop_error_task(c):
        nonlocal call_count
        call_count += 1
        raise EventLoopException(ValueError("not throttling"), {})

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
        with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
            report = experiment.run_evaluations(event_loop_error_task)

    assert call_count == 1
    assert report.scores[0] == 0
    assert report.test_passes[0] is False
    assert "not throttling" in report.reasons[0]


def test_experiment_run_evaluations_exponential_backoff():
    """Test that run_evaluations uses exponential backoff for retries"""
    sleep_delays = []

    async def mock_async_sleep(delay):
        sleep_delays.append(delay)

    call_count = 0

    def throttling_task(c):
        nonlocal call_count
        call_count += 1
        if call_count <= 3:
            raise ModelThrottledException("Too many tokens")
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("asyncio.sleep", mock_async_sleep):
        with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 1):
            with patch("strands_evals.experiment._MAX_RETRY_DELAY", 10):
                experiment.run_evaluations(throttling_task)

    # Verify exponential backoff: 1, 2, 4
    assert len(sleep_delays) == 3
    assert sleep_delays[0] == 1
    assert sleep_delays[1] == 2
    assert sleep_delays[2] == 4


def test_experiment_run_evaluations_evaluator_retries_on_throttling():
    """Test that evaluator execution retries on throttling errors"""

    class ThrottlingEvaluator(Evaluator[str, str]):
        def __init__(self):
            super().__init__()
            self.call_count = 0

        def evaluate(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            self.call_count += 1
            if self.call_count <= 2:
                raise ModelThrottledException("Too many tokens")
            return [EvaluationOutput(score=1.0, test_pass=True, reason="Success after retry")]

    def simple_task(c):
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    evaluator = ThrottlingEvaluator()
    experiment = Experiment(cases=[case], evaluators=[evaluator])

    with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
        with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
            report = experiment.run_evaluations(simple_task)

    # Evaluator should have been retried
    assert evaluator.call_count == 3
    assert report.scores[0] == 1.0
    assert report.test_passes[0] is True


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_retries_on_throttling():
    """Test that run_evaluations_async retries task execution on throttling"""
    call_count = 0

    async def throttling_task(c):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise ModelThrottledException("Too many tokens")
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
        with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
            report = await experiment.run_evaluations_async(throttling_task, max_workers=1)

    # Task should have been retried
    assert call_count == 3
    assert report.scores[0] == 1.0
    assert report.test_passes[0] is True


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_fails_after_max_retries():
    """Test that run_evaluations_async fails after max retries"""
    call_count = 0

    async def always_throttling_task(c):
        nonlocal call_count
        call_count += 1
        raise ModelThrottledException("Too many tokens")

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("strands_evals.experiment._MAX_RETRY_ATTEMPTS", 3):
        with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
            with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
                report = await experiment.run_evaluations_async(always_throttling_task, max_workers=1)

    # Should have retried max times
    assert call_count == 3
    assert report.scores[0] == 0
    assert report.test_passes[0] is False
    assert "An error occurred" in report.reasons[0]


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_no_retry_on_non_throttling():
    """Test that run_evaluations_async doesn't retry on non-throttling errors"""
    call_count = 0

    async def non_throttling_error_task(c):
        nonlocal call_count
        call_count += 1
        raise ValueError("Invalid input")

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    report = await experiment.run_evaluations_async(non_throttling_error_task, max_workers=1)

    # Should NOT have retried
    assert call_count == 1
    assert report.scores[0] == 0
    assert "Invalid input" in report.reasons[0]


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_exponential_backoff():
    """Test that run_evaluations_async uses exponential backoff"""
    sleep_delays = []

    async def mock_async_sleep(delay):
        sleep_delays.append(delay)

    call_count = 0

    async def throttling_task(c):
        nonlocal call_count
        call_count += 1
        if call_count <= 3:
            raise ModelThrottledException("Too many tokens")
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator()])

    with patch("asyncio.sleep", mock_async_sleep):
        with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 1):
            with patch("strands_evals.experiment._MAX_RETRY_DELAY", 10):
                await experiment.run_evaluations_async(throttling_task, max_workers=1)

    # Verify exponential backoff: 1, 2, 4
    retry_delays = [d for d in sleep_delays if d >= 1]
    assert len(retry_delays) == 3
    assert retry_delays[0] == 1
    assert retry_delays[1] == 2
    assert retry_delays[2] == 4


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_evaluator_retries():
    """Test that async evaluator execution retries on throttling"""

    class AsyncThrottlingEvaluator(Evaluator[str, str]):
        def __init__(self):
            super().__init__()
            self.call_count = 0

        async def evaluate_async(self, evaluation_case: EvaluationData[str, str]) -> list[EvaluationOutput]:
            self.call_count += 1
            if self.call_count <= 2:
                raise ModelThrottledException("Too many tokens")
            return [EvaluationOutput(score=1.0, test_pass=True, reason="Success after retry")]

    async def simple_task(c):
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    evaluator = AsyncThrottlingEvaluator()
    experiment = Experiment(cases=[case], evaluators=[evaluator])

    with patch("strands_evals.experiment._INITIAL_RETRY_DELAY", 0.01):
        with patch("strands_evals.experiment._MAX_RETRY_DELAY", 0.02):
            report = await experiment.run_evaluations_async(simple_task, max_workers=1)

    # Evaluator should have been retried
    assert evaluator.call_count == 3
    assert report.scores[0] == 1.0
    assert report.test_passes[0] is True


@pytest.mark.asyncio
async def test_experiment_run_evaluations_async_task_executed_once_with_retry():
    """Test that task is executed once per case even with evaluator retries"""
    task_call_count = 0

    async def counting_task(c):
        nonlocal task_call_count
        task_call_count += 1
        return c.input

    case = Case(name="test", input="hello", expected_output="hello")
    experiment = Experiment(cases=[case], evaluators=[MockEvaluator(), MockEvaluator2()])

    await experiment.run_evaluations_async(counting_task, max_workers=1)

    # Task should be called once per case, not once per evaluator
    assert task_call_count == 1


def _simulate_agent(case):
    """Simulate an agent that processes queries and uses tools.

    Mimics the real pattern where a task function invokes a strands Agent,
    extracts tool usage from messages, and returns structured output.
    """
    knowledge = {
        "What is the capital of France?": {
            "response": "The capital of France is Paris.",
            "tools_used": ["knowledge_base", "formatter"],
        },
        "What is 2+2?": {
            "response": "2+2 equals 4.",
            "tools_used": ["calculator"],
        },
    }
    result = knowledge.get(case.input, {"response": f"I don't know about: {case.input}", "tools_used": []})
    return {
        "output": result["response"],
        "trajectory": result["tools_used"],
    }


def test_deterministic_evaluator_alongside_mock_evaluator():
    """Test deterministic evaluators alongside LLM-style evaluators in a realistic agent scenario."""
    cases = [
        Case(
            name="geography", input="What is the capital of France?", expected_output="The capital of France is Paris."
        ),
        Case(name="math", input="What is 2+2?", expected_output="2+2 equals 4."),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[Equals(), MockEvaluator()],
    )
    report = experiment.run_evaluations(_simulate_agent)

    # Multi-evaluator runs flatten across (case, evaluator) pairs.
    assert len(report.scores) == 4
    assert report.overall_score == 1.0

    by_evaluator: dict[str, list[tuple[float, bool]]] = {"Equals": [], "MockEvaluator": []}
    for row, score, test_pass in zip(report.cases, report.scores, report.test_passes, strict=True):
        by_evaluator[row["evaluator"]].append((score, test_pass))
    assert by_evaluator["Equals"] == [(1.0, True), (1.0, True)]
    assert by_evaluator["MockEvaluator"] == [(1.0, True), (1.0, True)]


@pytest.mark.asyncio
async def test_deterministic_evaluator_alongside_mock_evaluator_async():
    """Test deterministic evaluators in async experiment with realistic agent task."""
    cases = [
        Case(
            name="geography",
            input="What is the capital of France?",
            expected_output="The capital of France is Paris.",
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[Equals(), MockEvaluator()],
    )
    report = await experiment.run_evaluations_async(_simulate_agent)

    assert len(report.scores) == 2
    assert report.scores == [1.0, 1.0]
    assert report.test_passes == [True, True]


def test_multiple_deterministic_evaluators_in_experiment():
    """Test multiple deterministic evaluators validating different aspects of agent output."""
    cases = [
        Case(
            name="geography", input="What is the capital of France?", expected_output="The capital of France is Paris."
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[
            Equals(),
            Contains(value="Paris"),
            StartsWith(value="The capital"),
        ],
    )
    report = experiment.run_evaluations(_simulate_agent)

    assert len(report.scores) == 3
    assert report.scores == [1.0, 1.0, 1.0]
    assert report.test_passes == [True, True, True]
    assert {row["evaluator"] for row in report.cases} == {"Equals", "Contains", "StartsWith"}


def test_tool_called_evaluator_with_trajectory_task():
    """Test ToolCalled evaluator with agent task that returns tool usage trajectory."""
    cases = [
        Case(
            name="math_with_tools",
            input="What is 2+2?",
            expected_output="2+2 equals 4.",
            expected_trajectory=["calculator"],
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[
            ToolCalled(tool_name="calculator"),
            Contains(value="4"),
        ],
    )
    report = experiment.run_evaluations(_simulate_agent)

    assert len(report.scores) == 2

    rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
    # calculator was called in trajectory
    assert report.scores[rows_by_evaluator["ToolCalled"]] == 1.0
    assert report.test_passes[rows_by_evaluator["ToolCalled"]] is True
    # output contains "4"
    assert report.scores[rows_by_evaluator["Contains"]] == 1.0
    assert report.test_passes[rows_by_evaluator["Contains"]] is True


def test_tool_called_evaluator_tool_not_found():
    """Test ToolCalled evaluator when agent doesn't use expected tool."""
    cases = [
        Case(
            name="geography_no_calc",
            input="What is the capital of France?",
            expected_trajectory=["calculator"],
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[ToolCalled(tool_name="calculator")],
    )
    report = experiment.run_evaluations(_simulate_agent)

    # Agent used knowledge_base and formatter, not calculator
    assert report.scores == [0.0]
    assert report.test_passes == [False]


def test_deterministic_evaluator_from_dict_round_trip():
    """Test that Experiment with deterministic evaluators survives to_dict/from_dict."""
    cases = [
        Case(
            name="geography", input="What is the capital of France?", expected_output="The capital of France is Paris."
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[
            Equals(),
            Contains(value="Paris", case_sensitive=False),
            StartsWith(value="The capital"),
            ToolCalled(tool_name="knowledge_base"),
        ],
    )

    data = experiment.to_dict()
    restored = Experiment.from_dict(data)

    assert len(restored.evaluators) == 4
    assert restored.evaluators[0].get_type_name() == "Equals"
    assert restored.evaluators[1].get_type_name() == "Contains"
    assert restored.evaluators[2].get_type_name() == "StartsWith"
    assert restored.evaluators[3].get_type_name() == "ToolCalled"

    # Verify restored evaluators have correct parameters
    assert restored.evaluators[1].value == "Paris"
    assert restored.evaluators[1].case_sensitive is False
    assert restored.evaluators[3].tool_name == "knowledge_base"

    # Run restored experiment against the same agent — results should be identical
    original_report = experiment.run_evaluations(_simulate_agent)
    restored_report = restored.run_evaluations(_simulate_agent)

    assert original_report.scores == restored_report.scores
    assert original_report.test_passes == restored_report.test_passes


def test_skill_evaluator_from_dict_round_trip():
    """The skill evaluators must be loadable from an experiment file, like every other built-in.

    `from_dict` resolves `evaluator_type` against a fixed registry, so an evaluator missing from it
    raises "Cannot find ..." and the experiment file cannot be run at all.
    """
    experiment = Experiment(
        cases=[Case(name="pdf", input="Extract text from report.pdf")],
        evaluators=[
            SkillSelectionAccuracyEvaluator(),
            SkillInstructionFollowingEvaluator(),
            SkillInvoked(skill_name="pdf-processing"),
        ],
    )

    restored = Experiment.from_dict(experiment.to_dict())

    assert [e.get_type_name() for e in restored.evaluators] == [
        "SkillSelectionAccuracyEvaluator",
        "SkillInstructionFollowingEvaluator",
        "SkillInvoked",
    ]
    assert restored.evaluators[2].skill_name == "pdf-processing"


def test_all_not_applicable_case_is_not_labeled_with_a_verdict():
    """A case with nothing to judge must not report the score mapping's worst label.

    Its aggregate score is the 0.0 placeholder, which reverse-maps to the mapping's zero-scored
    label ("No" for selection). That would publish a failing verdict, on the span and in the
    CloudWatch record, for a run the judge never rated, while `test_pass` on the same rows is
    True. Passing the rows in lets the label say "not applicable" instead.
    """
    evaluator = SkillSelectionAccuracyEvaluator()
    not_applicable = [EvaluationOutput(score=0.0, test_pass=True, reason="nothing to judge", label=NOT_APPLICABLE)]
    judged_no = [EvaluationOutput(score=0.0, test_pass=False, reason="wrong pick", label="No")]

    assert evaluator._get_label(0.0, True, not_applicable) == NOT_APPLICABLE
    # A real zero-scored verdict still maps to the mapping's label, and so does every existing
    # caller that passes no rows at all.
    assert evaluator._get_label(0.0, False, judged_no) == str(SkillSelectionScore.NO)
    assert evaluator._get_label(0.0, False) == str(SkillSelectionScore.NO)


def test_default_label_follows_the_verdict():
    """The label must agree with `test_pass`. With the default aggregator, rows 0.9 (pass) and 0.4
    (fail) average 0.65 but the case fails, so a score-based label would report it as YES.
    """
    rows = [
        EvaluationOutput(score=0.9, test_pass=True, reason="a"),
        EvaluationOutput(score=0.4, test_pass=False, reason="b"),
    ]
    score, passed, _ = Evaluator._default_aggregator(rows)
    assert (score, passed) == (pytest.approx(0.65), False)
    assert MockEvaluator()._get_label(score, passed, rows) == "NO"
    assert MockEvaluator()._get_label(0.2, True, rows) == "YES"


def test_score_mapping_labels_are_kept():
    evaluator = SkillSelectionAccuracyEvaluator()
    judged = [EvaluationOutput(score=1.0, test_pass=True, reason="good pick", label="Yes")]
    assert evaluator._get_label(1.0, True, judged) == str(SkillSelectionScore.YES)


def test_deterministic_evaluator_error_isolation():
    """Test that a failing deterministic evaluator doesn't crash other evaluators."""
    cases = [
        Case(
            name="geography", input="What is the capital of France?", expected_output="The capital of France is Paris."
        ),
    ]

    experiment = Experiment(
        cases=cases,
        evaluators=[
            ThrowingEvaluator(),
            Equals(),
        ],
    )
    report = experiment.run_evaluations(_simulate_agent)

    rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
    throw = rows_by_evaluator["ThrowingEvaluator"]
    eq = rows_by_evaluator["Equals"]

    # ThrowingEvaluator failed with error isolation
    assert report.scores[throw] == 0
    assert report.test_passes[throw] is False
    assert "Evaluator exploded" in report.reasons[throw]

    # Equals still ran successfully despite the ThrowingEvaluator failure
    assert report.scores[eq] == 1.0
    assert report.test_passes[eq] is True


class DictEvaluationDataStore:
    """Simple in-memory store for testing."""

    def __init__(self):
        self._data: dict[str, EvaluationData] = {}

    def load(self, case_name: str) -> EvaluationData | None:
        return self._data.get(case_name)

    def save(self, case_name: str, result: EvaluationData) -> None:
        self._data[case_name] = result


class TestEvaluationDataStore:
    def test_run_evaluations_with_store_saves_results(self):
        """First run with empty store should execute task and save results."""
        store = DictEvaluationDataStore()
        task_call_count = 0

        def counting_task(c):
            nonlocal task_call_count
            task_call_count += 1
            return c.input

        cases = [Case(name="case1", input="hello", expected_output="hello")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        experiment.run_evaluations(counting_task, evaluation_data_store=store)

        assert task_call_count == 1
        # Verify result was saved
        loaded = store.load("case1")
        assert loaded is not None
        assert loaded.actual_output == "hello"

    def test_run_evaluations_with_store_loads_cached_results(self):
        """Second run with populated store should skip task and use cached results."""
        store = DictEvaluationDataStore()

        # Pre-populate the store
        cached_data = EvaluationData(
            input="hello",
            actual_output="hello",
            name="case1",
            expected_output="hello",
        )
        store.save("case1", cached_data)

        task_call_count = 0

        def counting_task(c):
            nonlocal task_call_count
            task_call_count += 1
            return c.input

        cases = [Case(name="case1", input="hello", expected_output="hello")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = experiment.run_evaluations(counting_task, evaluation_data_store=store)

        # Task should NOT have been called
        assert task_call_count == 0
        # Evaluators should still run on cached data
        assert report.scores[0] == 1.0

    def test_run_evaluations_with_store_requires_case_names(self):
        """Should raise ValueError if any case lacks a name when store is provided."""
        store = DictEvaluationDataStore()
        cases = [Case(input="hello", expected_output="hello")]  # no name
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        with pytest.raises(ValueError, match="name"):
            experiment.run_evaluations(lambda c: c.input, evaluation_data_store=store)

    def test_run_evaluations_with_store_requires_unique_names(self):
        """Should raise ValueError if case names are not unique when store is provided."""
        store = DictEvaluationDataStore()
        cases = [
            Case(name="dupe", input="a", expected_output="a"),
            Case(name="dupe", input="b", expected_output="b"),
        ]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        with pytest.raises(ValueError, match="unique"):
            experiment.run_evaluations(lambda c: c.input, evaluation_data_store=store)

    def test_run_evaluations_without_store_unchanged(self):
        """Default behavior without store should be unaffected."""
        cases = [Case(name="case1", input="hello", expected_output="hello")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = experiment.run_evaluations(lambda c: c.input)

        assert report.scores[0] == 1.0


class MockTraceProvider(TraceProvider):
    """Simple mock provider for testing."""

    def __init__(self, data: dict[str, dict]):
        self._data = data
        self.call_count = 0
        self.called_session_ids: list[str] = []

    def get_evaluation_data(self, session_id: str) -> dict:
        self.call_count += 1
        self.called_session_ids.append(session_id)
        return self._data[session_id]


class TestProviderIntegration:
    def test_run_evaluations_with_provider(self):
        """provider.as_task() should be called with each case's session_id."""
        cases = [
            Case(name="c1", session_id="sess-1", input="hello", expected_output="hello"),
            Case(name="c2", session_id="sess-2", input="foo", expected_output="foo"),
        ]
        provider = MockTraceProvider(
            {
                "sess-1": {"output": "hello"},
                "sess-2": {"output": "foo"},
            }
        )
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = experiment.run_evaluations(provider.as_task())

        assert provider.call_count == 2
        assert set(provider.called_session_ids) == {"sess-1", "sess-2"}
        assert report.scores == [1.0, 1.0]

    @pytest.mark.asyncio
    async def test_run_evaluations_async_with_provider(self):
        """Async variant should also accept a provider as the task arg."""
        cases = [
            Case(name="c1", session_id="sess-1", input="hello", expected_output="hello"),
        ]
        provider = MockTraceProvider(
            {
                "sess-1": {"output": "hello"},
            }
        )
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = await experiment.run_evaluations_async(provider.as_task())

        assert provider.call_count == 1
        assert provider.called_session_ids == ["sess-1"]
        assert report.scores == [1.0]

    def test_run_evaluations_with_provider_and_data_store_caches(self):
        """When data store has cached data, provider should not be called for that case."""
        store = DictEvaluationDataStore()
        cached_data = EvaluationData(
            input="hello",
            actual_output="hello",
            name="c1",
            expected_output="hello",
        )
        store.save("c1", cached_data)

        provider = MockTraceProvider(
            {
                "sess-1": {"output": "hello"},
            }
        )
        cases = [Case(name="c1", session_id="sess-1", input="hello", expected_output="hello")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = experiment.run_evaluations(provider.as_task(), evaluation_data_store=store)

        # Provider should NOT have been called - data was cached
        assert provider.call_count == 0
        assert report.scores == [1.0]

    def test_run_evaluations_with_task_positional_arg_unchanged(self):
        """Existing positional task argument should continue to work."""
        cases = [Case(name="c1", input="hello", expected_output="hello")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        # Positional arg - existing behavior
        report = experiment.run_evaluations(lambda c: c.input)

        assert report.scores == [1.0]


class TestDiagnoseOnFailure:
    def _make_session(self):
        now = datetime.now()
        info = SpanInfo(session_id="sess_1", span_id="span_1", trace_id="trace_1", start_time=now, end_time=now)
        spans = [
            AgentInvocationSpan(
                span_info=info,
                user_prompt="Hello",
                agent_response="Hi",
                available_tools=[ToolConfig(name="search")],
            ),
        ]
        return Session(
            session_id="sess_1",
            traces=[Trace(trace_id="trace_1", session_id="sess_1", spans=spans)],
        )

    def test_diagnosis_disabled_when_no_diagnosis_config(self):
        """When diagnosis_config is not set, diagnoses and recommendations should be empty."""
        cases = [Case(name="fail", input="foo", expected_output="bar")]
        experiment = Experiment(cases=cases, evaluators=[MockEvaluator()])

        report = experiment.run_evaluations(lambda c: c.input)

        assert report.diagnoses == [None]
        assert report.recommendations == [None]

    @patch("strands_evals.experiment.Experiment._run_diagnosis")
    def test_diagnosis_config_on_failure_calls_diagnosis_for_failing_case(self, mock_run_diag):
        """When diagnosis_config is set, diagnosis runs on failing cases."""
        mock_run_diag.return_value = (
            {
                "session_id": "sess_1",
                "failures": [{"span_id": "s1", "category": ["error"], "confidence": [0.9], "evidence": ["e"]}],
                "root_causes": [],
            },
            "Add disambiguation instructions",
        )

        session = self._make_session()
        cases = [Case(name="fail", input="foo", expected_output="bar")]
        experiment = Experiment(
            cases=cases,
            evaluators=[MockEvaluator()],
            diagnosis_config=DiagnosisConfig(),
        )

        def task_returning_session(c):
            return {"output": c.input, "trajectory": session}

        report = experiment.run_evaluations(task_returning_session)

        assert report.diagnoses[0] is not None
        assert report.diagnoses[0]["session_id"] == "sess_1"
        assert report.recommendations[0] == "Add disambiguation instructions"
        mock_run_diag.assert_called_once()

    @patch("strands_evals.experiment.Experiment._run_diagnosis")
    def test_diagnosis_config_on_failure_skips_passing_case(self, mock_run_diag):
        """When trigger is on_failure and case passes, diagnosis should not run."""
        cases = [Case(name="pass", input="hello", expected_output="hello")]
        experiment = Experiment(
            cases=cases,
            evaluators=[MockEvaluator()],
            diagnosis_config=DiagnosisConfig(),
        )

        report = experiment.run_evaluations(lambda c: c.input)

        assert report.diagnoses == [None]
        assert report.recommendations == [None]
        mock_run_diag.assert_not_called()

    def test_diagnosis_config_returns_none_for_non_session_trajectory(self):
        """Diagnosis should return None when trajectory is not a Session."""
        cases = [Case(name="fail", input="foo", expected_output="bar")]
        experiment = Experiment(
            cases=cases,
            evaluators=[MockEvaluator()],
            diagnosis_config=DiagnosisConfig(),
        )

        def task_with_list_trajectory(c):
            return {"output": c.input, "trajectory": ["step1", "step2"]}

        report = experiment.run_evaluations(task_with_list_trajectory)

        assert report.diagnoses == [None]
        assert report.recommendations == [None]

    @patch("strands_evals.experiment.Experiment._run_diagnosis")
    def test_diagnosis_config_with_multiple_evaluators(self, mock_run_diag):
        """Diagnosis runs once per case, result shared across evaluator reports."""
        mock_run_diag.return_value = (
            {"session_id": "s1", "failures": [], "root_causes": []},
            "Fix the prompt",
        )
        session = self._make_session()

        class AlwaysFailEvaluator(Evaluator[str, str]):
            def evaluate(self, evaluation_case):
                return [EvaluationOutput(score=0.0, test_pass=False, reason="fail")]

        cases = [Case(name="fail", input="foo", expected_output="bar")]
        experiment = Experiment(
            cases=cases,
            evaluators=[AlwaysFailEvaluator(), MockEvaluator2()],
            diagnosis_config=DiagnosisConfig(),
        )

        def task_with_session(c):
            return {"output": c.input, "trajectory": session}

        report = experiment.run_evaluations(task_with_session)

        # Multi-evaluator runs flatten across evaluators; one row per evaluator, same diagnosis.
        assert len(report.scores) == 2
        rows_by_evaluator = {row["evaluator"]: i for i, row in enumerate(report.cases)}
        af = rows_by_evaluator["AlwaysFailEvaluator"]
        m2 = rows_by_evaluator["MockEvaluator2"]
        assert report.diagnoses[af] == report.diagnoses[m2]
        assert report.recommendations[af] == report.recommendations[m2] == "Fix the prompt"
        mock_run_diag.assert_called_once()

    @patch("strands_evals.experiment.diagnose_session")
    def test_diagnosis_exception_returns_none(self, mock_diagnose):
        """If diagnosis throws, it should be caught and return None for both fields."""
        mock_diagnose.side_effect = RuntimeError("LLM unavailable")
        session = self._make_session()

        cases = [Case(name="fail", input="foo", expected_output="bar")]
        experiment = Experiment(
            cases=cases,
            evaluators=[MockEvaluator()],
            diagnosis_config=DiagnosisConfig(),
        )

        def task_with_session(c):
            return {"output": c.input, "trajectory": session}

        report = experiment.run_evaluations(task_with_session)

        assert report.diagnoses == [None]
        assert report.recommendations == [None]


def test_run_evaluations_two_same_class_evaluators_with_distinct_names():
    """Two instances of the same class with `name=...` produce distinct rows."""
    cases = [
        Case(name="france", input="france", expected_output="paris"),
        Case(name="japan", input="japan", expected_output="tokyo"),
    ]
    experiment = Experiment(
        cases=cases,
        evaluators=[
            Contains(value="paris", name="contains_paris"),
            Contains(value="tokyo", name="contains_tokyo"),
        ],
    )

    def task(case):
        return {"france": "paris", "japan": "tokyo"}[case.input]

    report = experiment.run_evaluations(task)

    tags = [row["evaluator"] for row in report.cases]
    assert sorted(tags) == ["contains_paris", "contains_paris", "contains_tokyo", "contains_tokyo"]

    # Both instances share the class name, so consumers can group/aggregate by type
    # even when instance names diverge.
    assert {row["evaluator_type"] for row in report.cases} == {"Contains"}

    rows = list(zip(report.cases, report.test_passes, strict=True))
    paris_by_case = {row["name"]: passed for row, passed in rows if row["evaluator"] == "contains_paris"}
    tokyo_by_case = {row["name"]: passed for row, passed in rows if row["evaluator"] == "contains_tokyo"}
    assert paris_by_case == {"france": True, "japan": False}
    assert tokyo_by_case == {"france": False, "japan": True}


def test_run_evaluations_rejects_duplicate_evaluator_names():
    """Two evaluators with the same effective name raise before running."""
    experiment = Experiment(
        cases=[Case(name="c1", input="x")],
        evaluators=[Contains(value="a"), Contains(value="b")],
    )

    with pytest.raises(ValueError, match="Evaluator names must be unique"):
        experiment.run_evaluations(lambda case: case.input)


def test_evaluator_name_round_trips_through_to_dict_from_dict():
    """to_dict emits `name` for explicitly-named evaluators, from_dict restores it."""
    experiment = Experiment(
        cases=[Case(name="c1", input="x")],
        evaluators=[Contains(value="hello", name="contains_hello")],
    )

    payload = experiment.to_dict()
    assert payload["evaluators"][0]["evaluator_type"] == "Contains"
    assert payload["evaluators"][0]["name"] == "contains_hello"

    restored = Experiment.from_dict(payload)
    assert restored.evaluators[0].get_name() == "contains_hello"
    assert restored.evaluators[0].get_type_name() == "Contains"


def test_evaluator_name_default_omitted_from_to_dict():
    """When no name is set, to_dict omits the field (matches existing default-stripping)."""
    experiment = Experiment(
        cases=[Case(name="c1", input="x")],
        evaluators=[Contains(value="hello")],
    )

    payload = experiment.to_dict()
    assert "name" not in payload["evaluators"][0]


class RichReport(EvaluationReport):
    """Report subclass exercising the `report_cls` extension point."""

    def pass_rate(self) -> float:
        return sum(self.test_passes) / len(self.test_passes) if self.test_passes else 0.0


class RichReportExperiment(Experiment[str, str, RichReport]):
    report_cls = RichReport


def test_experiment_report_cls_defaults_to_base(mock_evaluator, simple_task):
    """An unparameterized Experiment still returns the plain EvaluationReport."""
    cases = [Case(name="match", input="hello", expected_output="hello")]

    report = Experiment(cases=cases, evaluators=[mock_evaluator]).run_evaluations(simple_task)

    assert type(report) is EvaluationReport


def test_experiment_report_cls_returns_subclass(mock_evaluator, simple_task):
    """A subclass binding ReportT gets its report type back from run_evaluations."""
    cases = [
        Case(name="match", input="hello", expected_output="hello"),
        Case(name="no_match", input="foo", expected_output="bar"),
    ]

    report = RichReportExperiment(cases=cases, evaluators=[mock_evaluator]).run_evaluations(simple_task)

    assert type(report) is RichReport
    assert report.pass_rate() == 0.5
    assert report.overall_score == 0.5


def test_experiment_report_cls_flattens_as_subclass(mock_evaluator, simple_task):
    """The multi-evaluator path flattens with report_cls, not the base class."""
    cases = [Case(name="match", input="hello", expected_output="hello")]
    experiment = RichReportExperiment(cases=cases, evaluators=[mock_evaluator, MockEvaluator2()])

    report = experiment.run_evaluations(simple_task)

    assert type(report) is RichReport
    assert len(report.scores) == 2
    assert report.pass_rate() == 1.0


def test_experiment_report_cls_report_round_trips_as_base(mock_evaluator, simple_task, tmp_path):
    """A subclass-written report file reloads cleanly as the base EvaluationReport."""
    cases = [Case(name="match", input="hello", expected_output="hello")]
    report = RichReportExperiment(cases=cases, evaluators=[mock_evaluator]).run_evaluations(simple_task)

    path = str(tmp_path / "report.json")
    report.to_file(path)
    reloaded = EvaluationReport.from_file(path)

    assert type(reloaded) is EvaluationReport
    assert reloaded.model_dump() == EvaluationReport(**report.model_dump()).model_dump()

    rich_reloaded = RichReport.from_file(path)
    assert rich_reloaded.pass_rate() == report.pass_rate()


def test_experiment_report_cls_kwarg(mock_evaluator, simple_task):
    """Passing report_cls at construction returns the subclass without subclassing Experiment."""
    cases = [Case(name="match", input="hello", expected_output="hello")]

    report = Experiment(cases=cases, evaluators=[mock_evaluator], report_cls=RichReport).run_evaluations(simple_task)

    assert type(report) is RichReport
    assert report.pass_rate() == 1.0


def test_experiment_report_cls_kwarg_overrides_class_attribute(mock_evaluator, simple_task):
    """The constructor kwarg wins over a subclass's report_cls attribute."""
    cases = [Case(name="match", input="hello", expected_output="hello")]

    report = RichReportExperiment(
        cases=cases, evaluators=[mock_evaluator], report_cls=EvaluationReport
    ).run_evaluations(simple_task)

    assert type(report) is EvaluationReport


class MinScoreReport(EvaluationReport):
    """Report overriding the scoring hook, to prove report_cls drives overall_score."""

    @classmethod
    def calculate_overall_score(cls, scores, detailed_results):
        return min(scores) if scores else 0.0


def test_experiment_report_cls_scoring_override_applies_to_single_evaluator(mock_evaluator, simple_task):
    """The single-evaluator path scores with report_cls, same as the flatten path."""
    cases = [
        Case(name="match", input="hello", expected_output="hello"),
        Case(name="no_match", input="foo", expected_output="bar"),
    ]

    experiment = Experiment(cases=cases, evaluators=[mock_evaluator], report_cls=MinScoreReport)
    report = experiment.run_evaluations(simple_task)

    assert report.overall_score == 0.0  # min(1.0, 0.0), not the default average of 0.5

    multi = Experiment(cases=cases, evaluators=[mock_evaluator, MockEvaluator2()], report_cls=MinScoreReport)
    assert multi.run_evaluations(simple_task).overall_score == 0.0


@pytest.mark.asyncio
async def test_run_evaluations_async_cancelled_stops_its_workers(mock_evaluator):
    """A cancelled call cancels its workers too, so no case finishes on its own afterwards."""
    started, finished = asyncio.Event(), []

    async def task(case):
        started.set()
        await asyncio.sleep(0.2)
        finished.append(case.name)
        return case.input

    experiment = Experiment(cases=[Case(name="slow", input="hi")], evaluators=[mock_evaluator])
    call = asyncio.create_task(experiment.run_evaluations_async(task))
    await started.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(0.3)

    assert finished == []


def test_importing_strands_evals_leaves_the_root_logger_level_alone():
    """Importing the library must not change the application's logging configuration."""
    code = (
        "import logging; logging.getLogger().setLevel(logging.ERROR); "
        "import strands_evals; print(logging.getLogger().level)"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == str(logging.ERROR)
