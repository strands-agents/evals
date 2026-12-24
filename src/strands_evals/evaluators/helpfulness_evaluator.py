from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.trace import EvaluationLevel
from ._judge_tools import JudgeToolGuard
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.helpfulness import get_template


class HelpfulnessScore(str, Enum):
    """Categorical helpfulness ratings."""

    NOT_HELPFUL = "Not helpful at all"
    VERY_UNHELPFUL = "Very unhelpful"
    SOMEWHAT_UNHELPFUL = "Somewhat unhelpful"
    NEUTRAL = "Neutral/Mixed"
    SOMEWHAT_HELPFUL = "Somewhat helpful"
    VERY_HELPFUL = "Very helpful"
    ABOVE_AND_BEYOND = "Above and beyond"


class HelpfulnessRating(BaseModel):
    """Structured output for helpfulness evaluation."""

    reasoning: str = Field(description="Step by step reasoning to derive the final score")
    score: HelpfulnessScore = Field(description="Categorical helpfulness rating")


class HelpfulnessEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates helpfulness of agent responses from the user's perspective.

    A case passes when its normalized score is at least `pass_threshold`. The default of 0.5
    passes Neutral or better; for example, 0.667 requires Somewhat Helpful or better.
    """

    evaluation_level = EvaluationLevel.TRACE_LEVEL

    _score_mapping = {
        HelpfulnessScore.NOT_HELPFUL: 0.0,
        HelpfulnessScore.VERY_UNHELPFUL: 0.167,
        HelpfulnessScore.SOMEWHAT_UNHELPFUL: 0.333,
        HelpfulnessScore.NEUTRAL: 0.5,
        HelpfulnessScore.SOMEWHAT_HELPFUL: 0.667,
        HelpfulnessScore.VERY_HELPFUL: 0.833,
        HelpfulnessScore.ABOVE_AND_BEYOND: 1.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        include_inputs: bool = True,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
        pass_threshold: float = 0.5,
    ):
        super().__init__(name=name)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.include_inputs = include_inputs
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
        result = evaluator_agent(prompt, structured_output_model=HelpfulnessRating)
        rating = cast(HelpfulnessRating, result.structured_output)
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
        result = await evaluator_agent.invoke_async(prompt, structured_output_model=HelpfulnessRating)
        rating = cast(HelpfulnessRating, result.structured_output)
        normalized_score = self._score_mapping[rating.score]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= self.pass_threshold,
                reason=rating.reasoning,
                label=rating.score,
            )
        ]
