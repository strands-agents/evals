from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.trace import EvaluationLevel
from ._judge_tools import JudgeToolGuard
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.tool_selection_accuracy import get_template


class ToolSelectionScore(str, Enum):
    """Binary tool selection accuracy ratings."""

    YES = "Yes"
    NO = "No"


class ToolSelectionRating(BaseModel):
    """Structured output for tool selection accuracy evaluation."""

    reasoning: str = Field(description="Step by step reasoning to derive the final score")
    score: ToolSelectionScore = Field(description="Score should be one of 'Yes' or 'No'")


class ToolSelectionAccuracyEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates whether tool calls are justified at specific points in the conversation.

    Each tool call gets its own YES/NO row, and the case score is the share of calls judged YES.
    A case passes when that share is at least `pass_threshold`. The default of 1.0 requires every
    call to be judged YES; 0.8 passes a case when at least 80% of its calls are.
    """

    evaluation_level = EvaluationLevel.TOOL_LEVEL

    _score_mapping = {
        ToolSelectionScore.YES: 1.0,
        ToolSelectionScore.NO: 0.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
        pass_threshold: float = 1.0,
    ):
        super().__init__(name=name)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.disclosure = self._validate_disclosure(disclosure)
        self.pass_threshold = self._validate_pass_threshold(pass_threshold)
        self.aggregator = self._aggregate_by_pass_threshold

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        tool_inputs = self._parse_trajectory(evaluation_case)
        rows = self._tool_level_prompts(evaluation_case, tool_inputs)
        results = []

        for prompt, tools in rows:
            evaluator_agent = Agent(
                model=self.model,
                system_prompt=self.system_prompt,
                tools=tools,
                callback_handler=None,
                plugins=[JudgeToolGuard()],
            )
            result = evaluator_agent(prompt, structured_output_model=ToolSelectionRating)
            rating = cast(ToolSelectionRating, result.structured_output)
            normalized_score = self._score_mapping[rating.score]
            results.append(
                EvaluationOutput(
                    score=normalized_score,
                    test_pass=normalized_score == 1.0,
                    reason=rating.reasoning,
                    label=rating.score,
                )
            )

        return results

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        tool_inputs = self._parse_trajectory(evaluation_case)
        rows = self._tool_level_prompts(evaluation_case, tool_inputs)
        results = []

        for prompt, tools in rows:
            evaluator_agent = Agent(
                model=self.model,
                system_prompt=self.system_prompt,
                tools=tools,
                callback_handler=None,
                plugins=[JudgeToolGuard()],
            )
            result = await evaluator_agent.invoke_async(prompt, structured_output_model=ToolSelectionRating)
            rating = cast(ToolSelectionRating, result.structured_output)
            normalized_score = self._score_mapping[rating.score]
            results.append(
                EvaluationOutput(
                    score=normalized_score,
                    test_pass=normalized_score == 1.0,
                    reason=rating.reasoning,
                    label=rating.score,
                )
            )

        return results
