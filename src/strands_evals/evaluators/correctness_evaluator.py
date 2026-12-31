from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.trace import EvaluationLevel, TraceLevelInput
from ._judge_tools import JudgeToolGuard
from ._trace_index import TraceIndex
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.correctness import get_reference_template, get_template


class CorrectnessScore(str, Enum):
    """Categorical correctness ratings."""

    PERFECTLY_CORRECT = "Perfectly Correct"
    PARTIALLY_CORRECT = "Partially Correct"
    INCORRECT = "Incorrect"


class CorrectnessRating(BaseModel):
    """Structured output for correctness evaluation."""

    reasoning: str = Field(
        description="Step by step reasoning to derive the final answer, using no more than 250 words"
    )
    score: CorrectnessScore = Field(
        description="Score should be one of 'Perfectly Correct', 'Partially Correct' or 'Incorrect'"
    )


class CorrectnessReferenceScore(str, Enum):
    """Binary correctness ratings for reference-based evaluation."""

    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"


class CorrectnessReferenceRating(BaseModel):
    """Structured output for reference-based correctness evaluation."""

    reasoning: str = Field(description="Explanation of the evaluation focusing on core information accuracy")
    verdict: CorrectnessReferenceScore = Field(description="Verdict should be one of 'CORRECT' or 'INCORRECT'")


class CorrectnessEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates the correctness of the assistant's response.

    Supports two modes:
    - **Basic mode**: Evaluates correctness based on the conversation context and the
      assistant's response alone. Uses a 3-level scoring rubric
      (Perfectly Correct=1.0, Partially Correct=0.5, Incorrect=0.0).
    - **Reference mode**: When `expected_assertion` or `expected_output` is provided on the
      evaluation case, evaluates whether the agent's response is correct by comparing it to
      the reference. `expected_assertion` is used when both are set. A blank `expected_output`
      string is not a reference.
      Uses a binary CORRECT/INCORRECT scoring rubric (CORRECT=1.0, INCORRECT=0.0).
    """

    evaluation_level = EvaluationLevel.TRACE_LEVEL

    _score_mapping = {
        CorrectnessScore.PERFECTLY_CORRECT: 1.0,
        CorrectnessScore.PARTIALLY_CORRECT: 0.5,
        CorrectnessScore.INCORRECT: 0.0,
    }

    _reference_score_mapping = {
        CorrectnessReferenceScore.CORRECT: 1.0,
        CorrectnessReferenceScore.INCORRECT: 0.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        reference_system_prompt: str | None = None,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
    ):
        # `disclosure` applies to the basic path only. The reference path (a case with
        # `expected_assertion` or `expected_output`) inlines no trajectory, just the user
        # query, the response and the expected text, so there is nothing to disclose there.
        super().__init__(name=name)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.reference_system_prompt = (
            reference_system_prompt
            if reference_system_prompt is not None
            else get_reference_template(version).SYSTEM_PROMPT
        )
        self.version = version
        self.model = model
        self.disclosure = self._validate_disclosure(disclosure)

    def _reference(self, evaluation_case: EvaluationData[InputT, OutputT]) -> str | None:
        """Return the reference answer: expected_assertion if set, otherwise expected_output.

        expected_output is checked against None, not truthiness, so `0` and `False` count.
        A blank string gives the judge nothing to compare against, so it is not a reference.
        """
        if evaluation_case.expected_assertion:
            return evaluation_case.expected_assertion
        if evaluation_case.expected_output is None:
            return None
        reference = str(evaluation_case.expected_output)
        return reference if reference.strip() else None

    def _has_reference(self, evaluation_case: EvaluationData[InputT, OutputT]) -> bool:
        """Check if the evaluation case has a reference answer for reference-based evaluation."""
        return self._reference(evaluation_case) is not None

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        parsed_input = self._get_last_turn(evaluation_case)

        if self._has_reference(evaluation_case):
            return self._evaluate_with_reference(parsed_input, evaluation_case)

        return self._evaluate_basic(parsed_input, evaluation_case)

    def _evaluate_basic(
        self, parsed_input: TraceLevelInput, evaluation_case: EvaluationData[InputT, OutputT]
    ) -> list[EvaluationOutput]:
        """Evaluate correctness using the basic 3-level prompt."""
        prompt, tools = self._render_with_disclosure(
            evaluation_case, lambda idx: self._format_prompt(parsed_input, idx)
        )
        evaluator_agent = Agent(
            model=self.model,
            system_prompt=self.system_prompt,
            tools=tools,
            callback_handler=None,
            plugins=[JudgeToolGuard()],
        )
        result = evaluator_agent(prompt, structured_output_model=CorrectnessRating)
        rating = cast(CorrectnessRating, result.structured_output)
        normalized_score = self._score_mapping[rating.score]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= 1.0,
                reason=rating.reasoning,
                label=rating.score,
            )
        ]

    def _evaluate_with_reference(
        self,
        parsed_input: TraceLevelInput,
        evaluation_case: EvaluationData[InputT, OutputT],
    ) -> list[EvaluationOutput]:
        """Evaluate correctness using reference-based prompt."""
        prompt = self._format_reference_prompt(parsed_input, evaluation_case)
        evaluator_agent = Agent(
            model=self.model,
            system_prompt=self.reference_system_prompt,
            callback_handler=None,
            plugins=[JudgeToolGuard()],
        )
        result = evaluator_agent(prompt, structured_output_model=CorrectnessReferenceRating)
        rating = cast(CorrectnessReferenceRating, result.structured_output)
        normalized_score = self._reference_score_mapping[rating.verdict]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= 1.0,
                reason=rating.reasoning,
                label=rating.verdict,
            )
        ]

    def _format_prompt(self, parsed_input: TraceLevelInput, trace_index: TraceIndex | None = None) -> str:
        """Format evaluation prompt for basic correctness evaluation."""
        parts = []

        # Format conversation context
        parts.append(f"Context: {self._format_trace_level_prompt(parsed_input, trace_index)}")

        # Format the candidate response (the assistant's last response)
        parts.append(f"Candidate Response: {parsed_input.agent_response.text}")

        return "\n\n".join(parts)

    def _format_reference_prompt(
        self,
        parsed_input: TraceLevelInput,
        evaluation_case: EvaluationData[InputT, OutputT],
    ) -> str:
        """Format evaluation prompt for reference-based correctness evaluation."""
        # Extract user prompt from the last user message in session history
        user_prompt = self._extract_user_prompt(parsed_input)

        parts = []
        parts.append(f"USER QUERY:\n{user_prompt}")
        parts.append(f"AGENT RESPONSE:\n{parsed_input.agent_response.text}")
        parts.append(f"EXPECTED RESPONSE:\n{self._reference(evaluation_case)}")

        return "\n\n".join(parts)
