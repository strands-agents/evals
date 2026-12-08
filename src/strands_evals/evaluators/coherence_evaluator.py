from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.trace import EvaluationLevel, TextContent, ToolExecution, TraceLevelInput
from ._judge_tools import JudgeToolGuard
from ._trace_index import TraceIndex
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.coherence import get_template


class CoherenceScore(str, Enum):
    """Categorical coherence ratings."""

    NOT_AT_ALL = "Not At All"
    NOT_GENERALLY = "Not Generally"
    NEUTRAL_MIXED = "Neutral/Mixed"
    GENERALLY_YES = "Generally Yes"
    COMPLETELY_YES = "Completely Yes"


class CoherenceRating(BaseModel):
    """Structured output for coherence evaluation."""

    reasoning: str = Field(description="step by step reasoning to derive the final score, using no more than 250 words")
    score: CoherenceScore = Field(description="Categorical coherence rating")


class CoherenceEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates the logical cohesion of the assistant's response.

    This evaluator assesses whether the assistant's response maintains logical consistency,
    flows naturally, and presents ideas in a well-organized manner. It uses an LLM-as-judge
    approach to provide categorical ratings that are then normalized to numeric scores.

    Scores:
    - NOT_AT_ALL (0.0): Response is completely incoherent or contradictory
    - NOT_GENERALLY (0.25): Response has significant logical gaps or inconsistencies
    - NEUTRAL_MIXED (0.5): Response has both coherent and incoherent elements
    - GENERALLY_YES (0.75): Response is mostly coherent with minor reasoning issues
    - COMPLETELY_YES (1.0): Response is fully coherent and logically consistent
    """

    evaluation_level = EvaluationLevel.TRACE_LEVEL

    _score_mapping = {
        CoherenceScore.NOT_AT_ALL: 0.0,
        CoherenceScore.NOT_GENERALLY: 0.25,
        CoherenceScore.NEUTRAL_MIXED: 0.5,
        CoherenceScore.GENERALLY_YES: 0.75,
        CoherenceScore.COMPLETELY_YES: 1.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        include_inputs: bool = True,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
    ):
        super().__init__(name=name)
        self.system_prompt = system_prompt or get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.include_inputs = include_inputs
        self.disclosure = self._validate_disclosure(disclosure)

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        parsed_input = self._get_last_turn(evaluation_case)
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
        result = evaluator_agent(prompt, structured_output_model=CoherenceRating)
        return self._create_evaluation_output(result)

    def _create_evaluation_output(self, result) -> list[EvaluationOutput]:
        rating = cast(CoherenceRating, result.structured_output)
        normalized_score = self._score_mapping[rating.score]
        return [
            EvaluationOutput(
                score=normalized_score,
                test_pass=normalized_score >= 0.5,
                reason=rating.reasoning,
                label=rating.score,
            )
        ]

    def _format_prompt(self, parsed_input: TraceLevelInput, trace_index: TraceIndex | None = None) -> str:
        """Format evaluation prompt from parsed trace data.

        Args:
            parsed_input: Trace-level input containing agent response and session history
            trace_index: When set, the previous turns are too large to inline, so the
                paged trace-overview block replaces them and the judge reads spans
                through the trace tools.

        Returns:
            Formatted prompt string with conversation history and target turn
        """
        parts = []

        if trace_index is not None:
            # The inline path deliberately shows only the user/assistant text (tool
            # executions are skipped below); the trace tools expose everything, so the
            # judge is told to keep rating the conversation, not the tool activity.
            parts.append(
                f"# Previous turns:\n{self._disclosed_trace_section(trace_index)}\n"
                "Rate coherence on the user and assistant messages only; treat tool calls "
                "and tool results in the trace as background context, not as part of the "
                "conversation being rated."
            )
        elif parsed_input.session_history:
            history_lines = []
            for msg in parsed_input.session_history:
                if isinstance(msg, list) and msg and isinstance(msg[0], ToolExecution):
                    continue  # Skip tool execution lists
                if not isinstance(msg, list) and self._has_text_content(msg):
                    first_content = msg.content[0]
                    if isinstance(first_content, TextContent):
                        history_lines.append(f"{msg.role.value.capitalize()}: {first_content.text}")
            history_str = "\n".join(history_lines)
            parts.append(f"# Previous turns:\n{history_str}")

        user_prompt = self._extract_user_prompt(parsed_input)
        parts.append(f"# Target turn to evaluate:\nUser: {user_prompt}\nAssistant: {parsed_input.agent_response.text}")

        return "\n\n".join(parts)
