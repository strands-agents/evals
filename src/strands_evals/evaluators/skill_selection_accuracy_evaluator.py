from enum import Enum
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

from ..extractors.skills import (
    InvokedSkill,
    advertised_a_catalog,
    extract_selected_skills,
    parse_available_skills,
)
from ..types.evaluation import NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from ._judge_tools import JudgeToolGuard
from ._trace_index import TraceIndex
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.skill_selection_accuracy import get_template
from .prompt_templates.trajectory_prompt_template import serialize_trajectory


class SkillSelectionScore(str, Enum):
    """Binary skill selection appropriateness ratings."""

    YES = "Yes"
    NO = "No"


class SkillSelectionRating(BaseModel):
    """Structured output for skill selection accuracy evaluation."""

    reasoning: str = Field(description="Step by step reasoning to derive the final score")
    score: SkillSelectionScore = Field(description="Score should be one of 'Yes' or 'No'")


class SkillSelectionAccuracyEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates whether each skill the agent invoked was an appropriate selection.

    Returns one `EvaluationOutput` per invoked skill. A run that invoked nothing has no
    selection to judge and yields a single not-applicable row. Whether declining was correct
    is a question about the whole offered set rather than about any one invocation, so it is
    out of scope here and belongs to a session-level check.
    """

    _score_mapping = {
        SkillSelectionScore.YES: 1.0,
        SkillSelectionScore.NO: 0.0,
    }

    def __init__(
        self,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
    ):
        super().__init__(name=name)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.disclosure = self._validate_disclosure(disclosure)
        # A case with nothing to select from contributes a placeholder 0.0 row; averaging it in
        # would report a run that had no decision to make as a failed one.
        self.aggregator = self._aggregate_dropping_na

    def _available_str(self, evaluation_case: EvaluationData[InputT, OutputT]) -> str:
        """The offered skills as the judge sees them, or why the list is empty.

        The two empty cases have to read differently. A harness that advertises no skills is a
        fact about the run, and "none" is the honest rendering. A harness that never records what
        it offered is a gap in the telemetry, and rendering it as an empty set invites the judge to
        conclude the invoked skill did not exist and mark a correct pick wrong. Claude Code and the
        Claude Agent SDK never emit the block, so that is the common case, not a corner one.
        """
        available = parse_available_skills(evaluation_case.actual_trajectory)
        if available:
            return "\n".join(f"- {s.name}: {s.description}" for s in available)
        if advertised_a_catalog(evaluation_case.actual_trajectory):
            return "(none: this harness advertised no skills)"
        return "(not recorded by this harness)"

    def _has_catalog(self, evaluation_case: EvaluationData[InputT, OutputT]) -> bool:
        return bool(parse_available_skills(evaluation_case.actual_trajectory))

    def _case_context(
        self, evaluation_case: EvaluationData[InputT, OutputT], trace_index: TraceIndex | None = None
    ) -> tuple[str, str]:
        """The two halves of the prompt that do not depend on which decision is being judged.

        Built once per case: the skill catalog and the serialized trajectory are the same for
        every invoked skill, and serializing a long trajectory once per skill is wasted work.
        When `trace_index` is provided the trajectory would overflow the judge, so the paged
        trace-overview block replaces the inlined serialization.
        """
        head = f"## Task\n{evaluation_case.input}\n\n## Available skills\n{self._available_str(evaluation_case)}\n\n"
        trajectory = (
            self._disclosed_trace_section(trace_index)
            if trace_index is not None
            else serialize_trajectory(evaluation_case.actual_trajectory)
        )
        tail = f"## Agent trajectory\n{trajectory}\n\n## Agent's final response\n{evaluation_case.actual_output}"
        return head, tail

    @staticmethod
    def _prompt_for(context: tuple[str, str], focus_skill: InvokedSkill) -> str:
        """Prompt judging one focal decision: whether invoking `focus_skill` was appropriate."""
        head, tail = context
        decision = f"## Decision under evaluation\nThe agent invoked the skill: {focus_skill.name}\n"
        if focus_skill.status == "failed":
            # What is being judged is the choice, not the outcome. Without this the judge sees
            # an error in the trajectory and marks a correct selection wrong for failing.
            decision += (
                "The harness refused the load, so the agent never received the skill. "
                "Judge whether asking for this skill was the right choice, not whether it worked.\n"
            )
            if focus_skill.error:
                # The refusal text can still bear on the choice: a name the harness did not
                # recognize is a worse pick than a right one the harness could not mount.
                decision += f"The harness said: {focus_skill.error}\n"
        return f"{head}{decision}\n{tail}"

    def _build_prompt(
        self,
        evaluation_case: EvaluationData[InputT, OutputT],
        focus_skill: InvokedSkill,
    ) -> str:
        """Prompt judging one focal decision: whether invoking `focus_skill` was appropriate."""
        return self._prompt_for(self._case_context(evaluation_case), focus_skill)

    def _rating_to_output(self, rating: SkillSelectionRating, decision: str) -> EvaluationOutput:
        """One row for one decision.

        `label` carries the judge's rating, as every other judge in the framework does, so a
        consumer reading labels across evaluators sees verdicts rather than a mix of verdicts and
        skill names. Which decision the row is about is named in `reason` instead, since a case
        with several invoked skills produces several rows.
        """
        normalized_score = self._score_mapping[rating.score]
        return EvaluationOutput(
            score=normalized_score,
            test_pass=normalized_score == 1.0,
            reason=f"{decision}: {rating.reasoning}",
            label=rating.score.value,
        )

    def _new_judge(self, tools: list | None = None) -> Agent:
        """A fresh judge per decision.

        Each skill is judged independently, so reusing one `Agent` across the loop would both
        carry the previous verdicts into the next prompt as conversation history and resend the
        whole trajectory on top of it, growing every request. `tools` carries the trace-disclosure
        tools when the trajectory is read on demand instead of inlined.
        """
        return Agent(
            model=self.model,
            system_prompt=self.system_prompt,
            tools=tools or [],
            callback_handler=None,
            plugins=[JudgeToolGuard()],
        )

    def _judge(self, prompt: str, tools: list | None = None) -> SkillSelectionRating:
        result = self._new_judge(tools)(prompt, structured_output_model=SkillSelectionRating)
        return cast(SkillSelectionRating, result.structured_output)

    async def _judge_async(self, prompt: str, tools: list | None = None) -> SkillSelectionRating:
        result = await self._new_judge(tools).invoke_async(prompt, structured_output_model=SkillSelectionRating)
        return cast(SkillSelectionRating, result.structured_output)

    @staticmethod
    def _not_applicable_row(reason: str, test_pass: bool) -> EvaluationOutput:
        return EvaluationOutput(score=0.0, test_pass=test_pass, reason=reason, label=NOT_APPLICABLE)

    @classmethod
    def _missing_trajectory_row(cls) -> EvaluationOutput:
        """A missing trajectory is absent data, not a correct abstention, so it is not scored."""
        return cls._not_applicable_row("no trajectory provided", test_pass=False)

    @classmethod
    def _no_invocation_row(cls, has_catalog: bool) -> EvaluationOutput:
        """No invoked skill means no selection decision for this evaluator to judge.

        Whether declining was correct depends on the whole offered set, not on any one
        invocation, so it is a session-level question and out of scope here. The reason
        still distinguishes the two cases, because "nothing was on offer" and "something was
        on offer and none was taken" are different facts even when neither is scored.
        """
        reason = (
            "no skill invoked; whether declining was correct is not judged here"
            if has_catalog
            else "no skills were available to select from"
        )
        return cls._not_applicable_row(reason, test_pass=True)

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        if evaluation_case.actual_trajectory is None:
            return [self._missing_trajectory_row()]
        invoked = extract_selected_skills(evaluation_case.actual_trajectory)
        if not invoked:
            return [self._no_invocation_row(self._has_catalog(evaluation_case))]
        context, tools = self._case_context_and_tools(evaluation_case)
        results = []
        for skill in invoked:
            rating = self._judge(self._prompt_for(context, skill), tools)
            results.append(self._rating_to_output(rating, decision=skill.name))
        return results

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        if evaluation_case.actual_trajectory is None:
            return [self._missing_trajectory_row()]
        invoked = extract_selected_skills(evaluation_case.actual_trajectory)
        if not invoked:
            return [self._no_invocation_row(self._has_catalog(evaluation_case))]
        context, tools = self._case_context_and_tools(evaluation_case)
        results = []
        for skill in invoked:
            rating = await self._judge_async(self._prompt_for(context, skill), tools)
            results.append(self._rating_to_output(rating, decision=skill.name))
        return results

    def _case_context_and_tools(self, evaluation_case: EvaluationData[InputT, OutputT]) -> tuple[tuple[str, str], list]:
        """Case context plus the disclosure tools, deciding disclosure once for all skills.

        The trajectory is the same for every invoked skill, so the overflow decision and the
        trace tools are resolved once here and reused across the per-skill prompts.

        Under `"auto"` the size check measures the full inline context (task + skill
        catalog + trajectory + response), not the trajectory alone: the head can itself be
        large, and the decision must fit the whole prompt the judge actually receives. The per-skill decision block is
        small and roughly constant, so head+tail is a faithful size estimate.
        """
        # The inline context is serialized only when the size check needs it ("auto") or it is the prompt
        # actually returned; under "always" it would be built and then thrown away.
        inline_context = self._case_context(evaluation_case) if self.disclosure == "auto" else None
        index = self._resolve_disclosure_index(evaluation_case, "".join(inline_context) if inline_context else "")
        if index is None:
            return (inline_context if inline_context is not None else self._case_context(evaluation_case)), []
        return self._case_context(evaluation_case, index), list(index.tools)
