from typing_extensions import Any

from ...types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..evaluator import Evaluator


def _same_bool_shape(actual: Any, expected: Any) -> bool:
    """True when booleans appear in the same positions on both sides.

    ``bool`` is a subclass of ``int`` in Python, so ``True == 1`` and
    ``==`` alone cannot tell them apart - including inside nested dicts,
    lists and tuples (#793). This is only called after ``==`` has already
    passed, so the two values are known to be equal; it walks the
    positions where one side holds a bool and the other does not. Dict
    keys, sets and the inside of other objects (e.g. Pydantic models)
    are deliberately not covered.
    """
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool)
    if isinstance(actual, dict) and isinstance(expected, dict):
        return all(_same_bool_shape(actual[key], expected[key]) for key in actual if key in expected)
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _same_bool_shape(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return True


class Equals(Evaluator[InputT, OutputT]):
    """Checks if actual_output equals an expected value.

    With ``strict_bool=True``, booleans and numbers are told apart:
    ``True`` no longer matches ``1``, including inside nested dicts,
    lists and tuples. The comparison still runs ``==`` first, so strict
    mode can only turn a pass into a fail - ``1`` vs ``1.0`` still
    matches, and dict keys, sets and the inside of other objects such
    as Pydantic models are not covered (#793).
    """

    def __init__(
        self,
        value: Any | None = None,
        name: str | None = None,
        strict_bool: bool = False,
    ):
        super().__init__(name=name)
        self.value = value
        self.strict_bool = strict_bool

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        expected = self.value if self.value is not None else evaluation_case.expected_output
        equal = evaluation_case.actual_output == expected
        match = equal and (not self.strict_bool or _same_bool_shape(evaluation_case.actual_output, expected))
        if match:
            reason = "actual_output matches expected value"
        elif equal:
            reason = "actual_output matches expected value, but strict_bool distinguishes booleans from numbers"
        else:
            reason = "actual_output does not match expected value"
        return [
            EvaluationOutput(
                score=1.0 if match else 0.0,
                test_pass=match,
                reason=reason,
            )
        ]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)


class Contains(Evaluator[InputT, OutputT]):
    """Checks if actual_output contains a substring."""

    def __init__(self, value: str, case_sensitive: bool = True, name: str | None = None):
        super().__init__(name=name)
        self.value = value
        self.case_sensitive = case_sensitive

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        actual = str(evaluation_case.actual_output)
        target = self.value
        if not self.case_sensitive:
            actual = actual.lower()
            target = target.lower()
        found = target in actual
        return [
            EvaluationOutput(
                score=1.0 if found else 0.0,
                test_pass=found,
                reason=f"actual_output {'contains' if found else 'does not contain'} '{self.value}'",
            )
        ]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)


class StartsWith(Evaluator[InputT, OutputT]):
    """Checks if actual_output starts with a prefix."""

    def __init__(self, value: str, case_sensitive: bool = True, name: str | None = None):
        super().__init__(name=name)
        self.value = value
        self.case_sensitive = case_sensitive

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        actual = str(evaluation_case.actual_output)
        target = self.value
        if not self.case_sensitive:
            actual = actual.lower()
            target = target.lower()
        found = actual.startswith(target)
        return [
            EvaluationOutput(
                score=1.0 if found else 0.0,
                test_pass=found,
                reason=f"actual_output {'starts with' if found else 'does not start with'} '{self.value}'",
            )
        ]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)
