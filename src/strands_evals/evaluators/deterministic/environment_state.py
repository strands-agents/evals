import logging
import os
from collections.abc import Iterator

from typing_extensions import Any

from ...types.evaluation import EnvironmentState, EvaluationData, EvaluationOutput, InputT, OutputT
from ..evaluator import Evaluator

logger = logging.getLogger(__name__)

_MAX_DIFFERENCES = 3
_MAX_VALUE_CHARS = 80


def _find_state_by_name(states: list[EnvironmentState], name: str) -> EnvironmentState | None:
    """Find an EnvironmentState by name in a list of states."""
    for state in states:
        if state.name == name:
            return state
    return None


def _shorten(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_VALUE_CHARS else f"{text[:_MAX_VALUE_CHARS]}..."


def _differences(expected: Any, actual: Any, path: str = "") -> Iterator[str]:
    """Yield one line per difference, descending into dicts and lists."""
    if expected is actual or expected == actual:
        return
    where = f"{path}: " if path else ""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key in actual:
                yield from _differences(value, actual[key], f"{path}[{key!r}]")
            else:
                yield f"{path}[{key!r}]: missing, expected {_shorten(value)}"
        for key, value in actual.items():
            if key not in expected:
                yield f"{path}[{key!r}]: unexpected {_shorten(value)}"
    elif isinstance(expected, list) and isinstance(actual, list):
        shared = min(len(expected), len(actual))
        for index in range(shared):
            yield from _differences(expected[index], actual[index], f"{path}[{index}]")
        for index in range(shared, len(expected)):
            yield f"{path}[{index}]: missing, expected {_shorten(expected[index])}"
        for index in range(shared, len(actual)):
            yield f"{path}[{index}]: unexpected {_shorten(actual[index])}"
    elif isinstance(expected, str) and isinstance(actual, str) and max(len(expected), len(actual)) > _MAX_VALUE_CHARS:
        # Long texts such as file contents often share their start, so show where they diverge.
        start = len(os.path.commonprefix([expected, actual]))
        yield f"{where}at character {start}, expected {_shorten(expected[start:])}, got {_shorten(actual[start:])}"
    else:
        yield f"{where}expected {_shorten(expected)}, got {_shorten(actual)}"


def _describe_mismatch(expected: Any, actual: Any) -> str:
    """Summarize how two unequal states differ, or return an empty string when they can't be described."""
    try:
        differences = list(_differences(expected, actual))
    except Exception:
        # States hold arbitrary objects whose `==` or `repr` may raise; that must not change the verdict.
        logger.debug("could not describe the state mismatch", exc_info=True)
        return ""
    if not differences:
        return ""
    summary = ": " + "; ".join(differences[:_MAX_DIFFERENCES])
    hidden = len(differences) - _MAX_DIFFERENCES
    if hidden > 0:
        summary += f" (and {hidden} more difference{'s' if hidden > 1 else ''})"
    return summary


class StateEquals(Evaluator[InputT, OutputT]):
    """Checks if a named environment state matches an expected value.

    The `name` arg doubles as the state key in `EnvironmentState` and the
    instance-level evaluator name surfaced through `get_name()`, so two
    `StateEquals(name="cart")` / `StateEquals(name="balance")` instances
    are naturally distinguishable in `EvaluationReport.cases`.

    On a mismatch, the reason names the first differences and their location in
    the state, with long values shortened.
    """

    name: str  # required, not Optional — narrows the base class annotation

    def __init__(self, name: str, value: Any | None = None):
        super().__init__(name=name)
        self.value = value

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        if not evaluation_case.actual_environment_state:
            return [
                EvaluationOutput(
                    score=0.0,
                    test_pass=False,
                    reason=f"state '{self.name}' not found: actual_environment_state is empty or None",
                )
            ]

        actual_state = _find_state_by_name(evaluation_case.actual_environment_state, self.name)
        if actual_state is None:
            return [
                EvaluationOutput(
                    score=0.0,
                    test_pass=False,
                    reason=f"state '{self.name}' not found in actual_environment_state",
                )
            ]

        if self.value is not None:
            expected = self.value
        elif evaluation_case.expected_environment_state:
            expected_state = _find_state_by_name(evaluation_case.expected_environment_state, self.name)
            if expected_state is None:
                raise ValueError(
                    f"state '{self.name}' not found in expected_environment_state and no explicit value provided"
                )
            expected = expected_state.state
        else:
            raise ValueError(
                f"no expected value for state '{self.name}': provide value param or expected_environment_state"
            )

        match = actual_state.state == expected
        reason = f"state '{self.name}' matches expected value"
        if not match:
            reason = f"state '{self.name}' does not match expected value"
            reason += _describe_mismatch(expected, actual_state.state)
        return [
            EvaluationOutput(
                score=1.0 if match else 0.0,
                test_pass=match,
                reason=reason,
            )
        ]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)
