from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.trace import EvaluationLevel
from ._judge_tools import JudgeToolGuard
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.faithfulness import get_template


class FaithfulnessScore(str, Enum):
    """Categorical faithfulness ratings."""

    NOT_AT_ALL = "Not At All"
    NOT_GENERALLY = "Not Generally"
    NEUTRAL = "Neutral/Mixed"
    GENERALLY_YES = "Generally Yes"
    COMPLETELY_YES = "Completely Yes"


class FaithfulnessRating(BaseModel):
    """Structured output for faithfulness evaluation."""

    reasoning: str = Field(description="Step by step reasoning to derive the final score")
    score: FaithfulnessScore = Field(description="Categorical faithfulness rating")


class FaithfulnessEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates faithfulness of agent responses against conversation history.

    A case passes when its normalized score is at least `pass_threshold`. The default of 0.5
    passes Neutral/Mixed or better; for example, 0.75 requires Generally Yes or better.
    """

    evaluation_level = EvaluationLevel.TRACE_LEVEL

    _score_mapping = {
        FaithfulnessScore.NOT_AT_ALL: 0.0,
        FaithfulnessScore.NOT_GENERALLY: 0.25,
        FaithfulnessScore.NEUTRAL: 0.5,
        FaithfulnessScore.GENERALLY_YES: 0.75,
        FaithfulnessScore.COMPLETELY_YES: 1.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
        pass_threshold: float = 0.5,
    ):
        super().__init__(name=name)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.disclosure = self._validate_disclosure(disclosure)
        self.pass_threshold = self._validate_pass_threshold(pass_threshold)

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        parsed_input = self._get_last_turn(evaluation_case)
        prompt, tools = self._render_with_disclosure(
            evaluation_case, lambda idx: self._format_trace_level_prompt(parsed_input, idx)
        )
        evaluator_agent = Agent(
            model=self.model,
            system_prompt=self.system_prompt,
            tools=tools,
            callback_handler=None,
            plugins=[JudgeToolGuard()],
        )
        result = evaluator_agent(prompt, structured_output_model=FaithfulnessRating)
        rating = cast(FaithfulnessRating, result.structured_output)
        normalized_score = self._score_mapping[rating.score]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= self.pass_threshold,
                reason=rating.reasoning,
                label=rating.score,
            )
        ]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        parsed_input = self._get_last_turn(evaluation_case)
        prompt, tools = self._render_with_disclosure(
            evaluation_case, lambda idx: self._format_trace_level_prompt(parsed_input, idx)
        )
        evaluator_agent = Agent(
            model=self.model,
            system_prompt=self.system_prompt,
            tools=tools,
            callback_handler=None,
            plugins=[JudgeToolGuard()],
        )
        result = await evaluator_agent.invoke_async(prompt, structured_output_model=FaithfulnessRating)
        rating = cast(FaithfulnessRating, result.structured_output)
        normalized_score = self._score_mapping[rating.score]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= self.pass_threshold,
                reason=rating.reasoning,
                label=rating.score,
            )
        ]
