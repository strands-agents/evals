import asyncio
import inspect
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

from opentelemetry.trace import format_trace_id
from strands.types.exceptions import ContextWindowOverflowException
from tenacity import (
    RetryError,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from typing_extensions import Any, Generic

from .case import Case
from .detectors.diagnosis import diagnose_session
from .evaluation_data_store import EvaluationDataStore
from .evaluators._judge_tools import JudgeToolCallError
from .evaluators.cascade import Cascade
from .evaluators.coherence_evaluator import CoherenceEvaluator
from .evaluators.conciseness_evaluator import ConcisenessEvaluator
from .evaluators.correctness_evaluator import CorrectnessEvaluator
from .evaluators.deterministic import (
    Contains,
    Equals,
    SkillInvoked,
    StartsWith,
    StateEquals,
    StructuredOutputSimilarity,
    ToolCalled,
)
from .evaluators.evaluator import Evaluator
from .evaluators.faithfulness_evaluator import FaithfulnessEvaluator
from .evaluators.goal_success_rate_evaluator import GoalSuccessRateEvaluator
from .evaluators.harmfulness_evaluator import HarmfulnessEvaluator
from .evaluators.helpfulness_evaluator import HelpfulnessEvaluator
from .evaluators.instruction_following_evaluator import InstructionFollowingEvaluator
from .evaluators.interactions_evaluator import InteractionsEvaluator
from .evaluators.multimodal_correctness_evaluator import MultimodalCorrectnessEvaluator
from .evaluators.multimodal_faithfulness_evaluator import MultimodalFaithfulnessEvaluator
from .evaluators.multimodal_instruction_following_evaluator import MultimodalInstructionFollowingEvaluator
from .evaluators.multimodal_output_evaluator import MultimodalOutputEvaluator
from .evaluators.multimodal_overall_quality_evaluator import MultimodalOverallQualityEvaluator
from .evaluators.output_evaluator import OutputEvaluator
from .evaluators.refusal_evaluator import RefusalEvaluator
from .evaluators.response_relevance_evaluator import ResponseRelevanceEvaluator
from .evaluators.skill_instruction_following_evaluator import SkillInstructionFollowingEvaluator
from .evaluators.skill_selection_accuracy_evaluator import SkillSelectionAccuracyEvaluator
from .evaluators.stereotyping_evaluator import StereotypingEvaluator
from .evaluators.tool_parameter_accuracy_evaluator import ToolParameterAccuracyEvaluator
from .evaluators.tool_selection_accuracy_evaluator import ToolSelectionAccuracyEvaluator
from .evaluators.trajectory_evaluator import TrajectoryEvaluator
from .evaluators.typed_rubric_evaluator import TypedRubricEvaluator
from .experimental.context_utilization_evaluator import ContextUtilizationEvaluator
from .telemetry import get_tracer, serialize
from .telemetry._cloudwatch_logger import _send_to_cloudwatch
from .types.detector import DiagnosisConfig
from .types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from .types.evaluation_report import EvaluationReport, ReportT
from .types.trace import Session
from .utils import is_throttling_error

logger = logging.getLogger(__name__)

# Retry configuration for handling throttling
_MAX_RETRY_ATTEMPTS = 6
_INITIAL_RETRY_DELAY = 4
_MAX_RETRY_DELAY = 240  # 4 minutes


def _raised_from(exception: BaseException, kind: type[BaseException]) -> bool:
    """Whether `exception` is, or was explicitly raised from, an exception of type `kind`.

    Type-only on purpose. `detectors.utils._is_context_exceeded` also matches message substrings
    such as "too long", which is fine where a false positive only triggers chunking. Here a false
    positive would turn a real evaluator error (say `ValueError("expected_output too long")`) into
    an unjudged row and hide it, so only the type counts.
    """
    seen: set[int] = set()
    current: BaseException | None = exception
    while current is not None and id(current) not in seen:
        if isinstance(current, kind):
            return True
        seen.add(id(current))
        # Only an explicit `raise ... from` chain. Following `__context__` would misread a real
        # error raised after an overflow was caught and handled (e.g. a retry) as an overflow.
        current = current.__cause__
    return False


def _builtin_evaluator_types() -> dict[str, type[Evaluator]]:
    """The evaluator names `from_dict` resolves without any custom evaluators passed in."""
    return {
        "Evaluator": Evaluator,
        "OutputEvaluator": OutputEvaluator,
        "TrajectoryEvaluator": TrajectoryEvaluator,
        "InteractionsEvaluator": InteractionsEvaluator,
        "CoherenceEvaluator": CoherenceEvaluator,
        "ConcisenessEvaluator": ConcisenessEvaluator,
        "ContextUtilizationEvaluator": ContextUtilizationEvaluator,
        "CorrectnessEvaluator": CorrectnessEvaluator,
        "FaithfulnessEvaluator": FaithfulnessEvaluator,
        "GoalSuccessRateEvaluator": GoalSuccessRateEvaluator,
        "HarmfulnessEvaluator": HarmfulnessEvaluator,
        "HelpfulnessEvaluator": HelpfulnessEvaluator,
        "InstructionFollowingEvaluator": InstructionFollowingEvaluator,
        "RefusalEvaluator": RefusalEvaluator,
        "ResponseRelevanceEvaluator": ResponseRelevanceEvaluator,
        "SkillInstructionFollowingEvaluator": SkillInstructionFollowingEvaluator,
        "SkillSelectionAccuracyEvaluator": SkillSelectionAccuracyEvaluator,
        "StereotypingEvaluator": StereotypingEvaluator,
        "ToolParameterAccuracyEvaluator": ToolParameterAccuracyEvaluator,
        "ToolSelectionAccuracyEvaluator": ToolSelectionAccuracyEvaluator,
        "MultimodalCorrectnessEvaluator": MultimodalCorrectnessEvaluator,
        "MultimodalFaithfulnessEvaluator": MultimodalFaithfulnessEvaluator,
        "MultimodalInstructionFollowingEvaluator": MultimodalInstructionFollowingEvaluator,
        "MultimodalOutputEvaluator": MultimodalOutputEvaluator,
        "MultimodalOverallQualityEvaluator": MultimodalOverallQualityEvaluator,
        "Equals": Equals,
        "Contains": Contains,
        "StartsWith": StartsWith,
        "StateEquals": StateEquals,
        "StructuredOutputSimilarity": StructuredOutputSimilarity,
        "ToolCalled": ToolCalled,
        "SkillInvoked": SkillInvoked,
        "TypedRubricEvaluator": TypedRubricEvaluator,
        "Cascade": Cascade,
    }


class Experiment(Generic[InputT, OutputT, ReportT]):
    """
    An evaluation experiment containing test cases and evaluators.

    Experiment organizes a collection of test cases and evaluates them all with
    the defined evaluators on some task.

    Attributes:
        cases: A list of test cases in the experiment.
        evaluators: The list of evaluators to be used on the test cases.
        report_cls: The class `run_evaluations` builds its report with. Defaults to
            `EvaluationReport`. Pass it as a keyword argument to get a richer report type
            back without casting, e.g. one that adds evaluator-specific aggregation
            methods over `detailed_results`; `ReportT` is inferred from it. A subclass
            can set the class attribute as its default instead, but must also bind
            `ReportT` (`class Mine(Experiment[str, str, MyReport])`) for the two to
            agree: nothing checks the type parameter against the attribute.

    Example:
        experiment = Experiment[str, str](
            cases=[
                Case(name="Simple Knowledge",
                        input="What is the capital of France?",
                        expected_output="The capital of France is Paris.",
                        expected_trajectory=[],
                        metadata={"category": "knowledge"}),
               Case(name="Simple Math",
                        input="What is 2x2?",
                        expected_output="2x2 is 4.",
                        expected_trajectory=["calculator"],
                        metadata={"category": "math"})
            ],
            evaluators=[
                OutputEvaluator(
                    rubric=(
                        "The output is relevant and complete. 0 if the output is incorrect or irrelevant."
                    )
                )
            ]
        )
    """

    # The declared type is `type[ReportT]` so subclasses that bind `ReportT` can override
    # without `# type: ignore[override]`; mypy cannot see that the default matches the
    # TypeVar's own default, hence the assignment ignore here.
    report_cls: type[ReportT] = EvaluationReport  # type: ignore[assignment]

    def __init__(
        self,
        cases: list[Case[InputT, OutputT]] | None = None,
        evaluators: list[Evaluator[InputT, OutputT]] | None = None,
        diagnosis_config: DiagnosisConfig | None = None,
        *,
        report_cls: type[ReportT] | None = None,
    ):
        self._cases = cases or []
        self._evaluators = evaluators or [Evaluator()]
        self._tracer = get_tracer()
        if report_cls is not None:
            # The kwarg binds `ReportT` and the runtime class in one declaration, so
            # `Experiment(..., report_cls=MyReport)` needs no subclass. Note it is not
            # carried by `to_dict`/`from_dict`, which serialize cases and evaluators
            # only; a subclass setting the class attribute survives reload via `cls`.
            self.report_cls = report_cls

        self._config_id = os.environ.get("EVALUATION_RESULTS_LOG_GROUP", "default-strands-evals")
        self._diagnosis_config = diagnosis_config

    @property
    def cases(self) -> list[Case[InputT, OutputT]]:
        """
        Get a deep copy of all test cases in the experiment.

        Returns deep copies to prevent accidental mutation of the original test cases.
        Users can safely modify the returned cases without affecting the experiment.

        Returns:
            List of Case objects (deep copies) containing all test cases in the experiment
        """
        return [case.model_copy(deep=True) for case in self._cases]

    @property
    def evaluators(self) -> list[Evaluator[InputT, OutputT]]:
        """
        Get the evaluators used for assessing test case performance.

        Returns:
            The list of evaluator instances configured for this experiment
        """
        return self._evaluators

    @cases.setter
    def cases(self, new_cases: list[Case[InputT, OutputT]]):
        """
        Set the test cases for this experiment.

        Args:
            new_cases: List of Case objects to use as the experiment's test cases
        """
        self._cases = new_cases

    @evaluators.setter
    def evaluators(self, new_evaluators: list[Evaluator[InputT, OutputT]]):
        """
        Set the evaluators for assessing test case performance.

        Args:
            new_evaluators: List of Evaluator instances to use for evaluating test cases
        """
        self._evaluators = new_evaluators

    def _validate_evaluator_names(self) -> None:
        """Validate that all evaluators expose unique names.

        Two instances of the same Evaluator subclass collide on the default
        class-name fallback; pass `name="..."` to disambiguate.

        Raises:
            ValueError: If two evaluators resolve to the same `get_name()`.
        """
        names = [evaluator.get_name() for evaluator in self._evaluators]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"Evaluator names must be unique within an experiment. "
                f"Duplicates: {duplicates}. Pass `name=...` when constructing "
                f"multiple instances of the same Evaluator subclass."
            )

    def _validate_case_names(self) -> None:
        """Validate that all cases have unique, non-None names.

        Raises:
            ValueError: If any case is missing a name or if names are not unique.
        """
        missing_names = [i for i, case in enumerate(self._cases) if case.name is None]
        if missing_names:
            raise ValueError(
                f"All cases must have a name when using an evaluation_data_store. "
                f"Cases at indices {missing_names} are missing names."
            )
        case_names = [case.name for case in self._cases]
        if len(case_names) != len(set(case_names)):
            raise ValueError("All case names must be unique when using an evaluation_data_store.")

    async def _run_task_async(
        self, task: Callable[[Case[InputT, OutputT]], OutputT | dict[str, Any]], case: Case[InputT, OutputT]
    ) -> EvaluationData[InputT, OutputT]:
        """
        Run the task with the inputs from the test case asynchronously.

        Args:
            task: The task to run the test case on. This function should take in InputT and returns either
                OutputT or {"output": OutputT, "trajectory": ...}. The task can either run synchronously
                or asynchronously.
            case: The test case containing neccessary information to run the task

        Return:
            An EvaluationData record containing the input and actual output, name, expected output, and metadata.
        """
        # Create evaluation context
        evaluation_context = EvaluationData(
            name=case.name,
            input=case.input,
            expected_output=case.expected_output,
            expected_assertion=case.expected_assertion,
            expected_trajectory=case.expected_trajectory,
            expected_interactions=case.expected_interactions,
            expected_environment_state=case.expected_environment_state,
            metadata=case.metadata,
        )

        # Handle both async and sync tasks
        if asyncio.iscoroutinefunction(task):
            task_output = await task(case)
        else:
            # Run sync function in separate thread to avoid blocking
            task_output = await asyncio.to_thread(task, case)
            if inspect.isawaitable(task_output):
                task_output = await task_output

        if isinstance(task_output, dict):
            evaluation_context.actual_output = task_output.get("output")
            evaluation_context.actual_trajectory = task_output.get("trajectory")
            evaluation_context.actual_interactions = task_output.get("interactions")
            evaluation_context.actual_environment_state = task_output.get("environment_state")
            # allows the user to update the input in the task function
            new_input = task_output.get("input", None)
            if new_input is not None:
                evaluation_context.input = new_input
        else:
            evaluation_context.actual_output = task_output

        return evaluation_context

    async def _execute_task(
        self,
        task: Callable,
        case: Case[InputT, OutputT],
        case_name: str,
    ) -> EvaluationData[InputT, OutputT]:
        """Execute a task for a single case with retry logic, tracing, and optional result caching.

        Args:
            task: The task function to run on the case.
            case: The test case to execute.
            case_name: Display name for the case (used in spans and logs).

        Returns:
            EvaluationData containing the task's input, expected output, and actual output.

        Raises:
            Exception: The original exception from the last retry attempt if all retries are exhausted.
        """

        @retry(
            retry=retry_if_exception(is_throttling_error),
            stop=stop_after_attempt(_MAX_RETRY_ATTEMPTS),
            wait=wait_exponential(multiplier=_INITIAL_RETRY_DELAY, max=_MAX_RETRY_DELAY),
            reraise=True,
        )
        async def _run_with_retry(task=task, case=case):
            return await self._run_task_async(task, case)

        with self._tracer.start_as_current_span(
            f"task_execution {case_name}",
            attributes={
                "gen_ai.evaluation.task.type": "agent_task",
                "gen_ai.evaluation.case.name": case_name,
            },
        ) as task_span:
            try:
                evaluation_context = await _run_with_retry()
            except RetryError as e:
                original_exception = e.last_attempt.exception()
                if original_exception is None:
                    original_exception = Exception(f"Task execution failed after {_MAX_RETRY_ATTEMPTS} retries")
                logger.error(
                    f"Max retry attempts ({_MAX_RETRY_ATTEMPTS}) exceeded for task execution "
                    f"on case {case_name}. Last error: {str(original_exception)}"
                )
                raise original_exception from e

            task_span.set_attributes(
                {
                    "gen_ai.evaluation.data.input": serialize(evaluation_context.input),
                    "gen_ai.evaluation.data.expected_output": serialize(evaluation_context.expected_output),
                    "gen_ai.evaluation.data.actual_output": serialize(evaluation_context.actual_output),
                    "gen_ai.evaluation.data.has_trajectory": (evaluation_context.actual_trajectory is not None),
                    "gen_ai.evaluation.data.has_interactions": (evaluation_context.actual_interactions is not None),
                }
            )
        return evaluation_context

    async def _run_evaluator(
        self,
        evaluator: Evaluator,
        evaluation_context: EvaluationData,
        case_name: str,
        trace_id: str,
        session_id: str,
    ) -> dict:
        """Run a single evaluator against a case's evaluation context.

        Handles retry with exponential backoff, tracing, CloudWatch logging,
        and error isolation (failures are recorded as results, not raised).

        Args:
            evaluator: The evaluator to run.
            evaluation_context: The task result data to evaluate.
            case_name: Display name for the case (used in spans and logs).
            trace_id: The trace ID for CloudWatch logging.
            session_id: The session ID for CloudWatch logging.

        Returns:
            A dict with evaluator_name, test_pass, score, reason, and detailed_results.
            The evaluator's `case_summary` record is added under `case_summary` (None
            for most evaluators); the error paths leave it unset.
        """

        @retry(
            retry=retry_if_exception(is_throttling_error),
            stop=stop_after_attempt(_MAX_RETRY_ATTEMPTS),
            wait=wait_exponential(multiplier=_INITIAL_RETRY_DELAY, max=_MAX_RETRY_DELAY),
            reraise=True,
        )
        async def _evaluate_with_retry(evaluator=evaluator, evaluation_context=evaluation_context):
            outputs = await evaluator.evaluate_async(evaluation_context)
            (score, passed, reason) = evaluator.aggregator(outputs)
            return outputs, float(score), passed, reason

        try:
            with self._tracer.start_as_current_span(
                f"evaluator {evaluator.get_name()}",
                attributes={
                    "gen_ai.evaluation.name": evaluator.get_name(),
                    "gen_ai.evaluation.case.name": case_name,
                },
            ) as eval_span:
                (
                    evaluation_outputs,
                    aggregate_score,
                    aggregate_pass,
                    aggregate_reason,
                ) = await _evaluate_with_retry()

                try:
                    label = evaluator._get_label(aggregate_score, aggregate_pass, evaluation_outputs)
                except Exception:
                    label = "UNKNOWN"

                eval_span.set_attributes(
                    {
                        "gen_ai.evaluation.score.label": label,
                        "gen_ai.evaluation.score.value": str(aggregate_score),
                        "gen_ai.evaluation.test_pass": aggregate_pass,
                        "gen_ai.evaluation.explanation": aggregate_reason or "",
                    }
                )

                # CloudWatch logging for this evaluator
                try:
                    evaluator_full_name = f"Custom.{evaluator.get_name()}"
                    region = os.environ.get("AWS_REGION", "us-east-1")
                    _config_arn = f"arn:aws:strands:{region}::strands-evaluation-empty-config/{self._config_id}"
                    _evaluator_arn = f"arn:aws:strands-evals:::evaluator/{evaluator_full_name}"

                    log_data = {
                        "gen_ai.evaluation.name": evaluator_full_name,
                        "gen_ai.evaluation.score.value": str(aggregate_score),
                        "gen_ai.evaluation.explanation": aggregate_reason or "",
                        "gen_ai.evaluation.score.label": label,
                        "gen_ai.response.id": trace_id,
                        "aws.bedrock_agentcore.evaluator.rating_scale": "Numerical",
                        "aws.bedrock_agentcore.evaluation_level": (evaluator.evaluation_level or "Trace"),
                        "event.name": "gen_ai.evaluation.result",
                        "aws.bedrock_agentcore.online_evaluation_config.arn": _config_arn,
                        "aws.bedrock_agentcore.online_evaluation_config.name": ("strands-local-evaluation"),
                        "aws.bedrock_agentcore.evaluator.arn": _evaluator_arn,
                        "session.id": session_id,
                    }

                    agent_observability_enabled = os.environ.get("AGENT_OBSERVABILITY_ENABLED", "")
                    if agent_observability_enabled:
                        _send_to_cloudwatch(
                            message="gen_ai.evaluation.result",
                            log_data=log_data,
                            trace_id=trace_id,
                            evaluator_name=evaluator_full_name,
                            score=cast(float, aggregate_score),
                            config_id=self._config_id,
                            label=label,
                        )
                except Exception as e:
                    logger.debug(f"Skipping CloudWatch logging: {str(e)}")

                # Guarded like _get_label above: the verdict is already computed, so a
                # broken summary hook must not turn a judged case into an evaluator error.
                try:
                    summary = evaluator.case_summary(evaluation_outputs)
                    case_summary = dict(summary) if summary is not None else None
                except Exception as summary_error:
                    logger.warning(
                        "evaluator=<%s>, case=<%s>, error=<%s> | case_summary failed, storing none",
                        evaluator.get_name(),
                        case_name,
                        summary_error,
                    )
                    case_summary = None
                return {
                    "evaluator_name": evaluator.get_name(),
                    "evaluator_type": evaluator.get_type_name(),
                    "test_pass": aggregate_pass,
                    "score": aggregate_score,
                    "reason": aggregate_reason or "",
                    "detailed_results": evaluation_outputs,
                    "case_summary": case_summary,
                }

        except RetryError as e:
            # Max retries exceeded
            original_exception = e.last_attempt.exception()
            if original_exception is None:
                original_exception = Exception(
                    f"Evaluator {evaluator.get_name()} failed after {_MAX_RETRY_ATTEMPTS} retries"
                )
            logger.error(
                f"Max retry attempts ({_MAX_RETRY_ATTEMPTS}) exceeded for evaluator "
                f"{evaluator.get_name()} on case {case_name}. "
                f"Last error: {str(original_exception)}"
            )
            return {
                "evaluator_name": evaluator.get_name(),
                "evaluator_type": evaluator.get_type_name(),
                "test_pass": False,
                "score": 0,
                "reason": f"Evaluator error: {str(original_exception)}",
                "detailed_results": [],
            }
        except Exception as e:
            # A judge whose prompt overflowed its context window, or that kept calling tools it doesn't
            # have, never produced a verdict. Record a NOT_APPLICABLE row marked COULD_NOT_EVALUATE:
            # is_applicable leaves it out of averages (its 0.0 is not a judgment of the agent), and
            # test_pass=False keeps pass/fail gates failing, since nothing was judged. Every other
            # error keeps its score-0 failure shape.
            unjudged = None
            if _raised_from(e, ContextWindowOverflowException):
                unjudged = ("judge_context_window_exceeded", "judge context window exceeded")
            elif _raised_from(e, JudgeToolCallError):
                unjudged = ("judge_called_missing_tools", "judge kept calling tools it doesn't have")
            if unjudged is not None:
                cause, description = unjudged
                reason = f"Could not evaluate: {description} ({str(e)})"
                return {
                    "evaluator_name": evaluator.get_name(),
                    "evaluator_type": evaluator.get_type_name(),
                    "test_pass": False,
                    "score": 0,
                    "reason": reason,
                    "detailed_results": [
                        EvaluationOutput(
                            score=0.0,
                            test_pass=False,
                            reason=reason,
                            label=NOT_APPLICABLE,
                            metadata={COULD_NOT_EVALUATE: cause},
                        )
                    ],
                }
            # Catch non-throttling errors and record as failure (error isolation)
            return {
                "evaluator_name": evaluator.get_name(),
                "evaluator_type": evaluator.get_type_name(),
                "test_pass": False,
                "score": 0,
                "reason": f"Evaluator error: {str(e)}",
                "detailed_results": [],
            }

    async def _run_diagnosis(
        self,
        evaluation_context: EvaluationData,
        case_name: str,
    ) -> tuple[dict | None, str | None]:
        """Run diagnosis on a failing case's trajectory if it is a Session.

        Returns:
            (diagnosis_dict, recommendations_string) — both None if diagnosis
            cannot run or fails.
        """
        trajectory = evaluation_context.actual_trajectory
        if not isinstance(trajectory, Session) or self._diagnosis_config is None:
            return None, None

        try:
            result = await asyncio.to_thread(
                diagnose_session,
                trajectory,
                model=self._diagnosis_config.model,
                confidence_threshold=self._diagnosis_config.confidence_threshold,
            )
            recs = result.recommendations
            recs_str = "; ".join(recs) if recs else None
            return result.model_dump(), recs_str
        except Exception as e:
            logger.warning("Diagnosis failed for case %s: %s", case_name, e)
            return None, None

    async def _worker(
        self,
        queue: asyncio.Queue,
        task: Callable,
        results: list,
        evaluation_data_store: EvaluationDataStore | None = None,
    ):
        """
        Worker that processes cases from the queue. Run evaluation on the task.

        Args:
            queue: Queue containing (index, case) tuples to process
            task: Task function to run on each case
            results: List to store results
            evaluation_data_store: Optional store for loading/saving evaluation data
        """
        while True:
            try:
                index, case = queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            case_name = case.name or f"case_{index}"
            trace_id = None

            try:
                with self._tracer.start_as_current_span(
                    f"execute_case {case_name}",
                    attributes={
                        "gen_ai.evaluation.case.name": case_name,
                        "gen_ai.evaluation.case.input": serialize(case.input),
                    },
                ) as case_span:
                    try:
                        # Try loading cached result from store
                        cached_result = None
                        if evaluation_data_store is not None:
                            cached_result = await asyncio.to_thread(evaluation_data_store.load, case.name)

                        if cached_result is not None:
                            evaluation_context = cached_result
                        else:
                            evaluation_context = await self._execute_task(task, case, case_name)
                            if evaluation_data_store is not None:
                                await asyncio.to_thread(evaluation_data_store.save, case.name, evaluation_context)
                        trace_id = format_trace_id(case_span.get_span_context().trace_id)

                        # Evaluate with each evaluator concurrently; _run_evaluator isolates errors
                        # and gather keeps results in evaluator order
                        evaluator_results = await asyncio.gather(
                            *(
                                self._run_evaluator(evaluator, evaluation_context, case_name, trace_id, case.session_id)
                                for evaluator in self._evaluators
                            )
                        )

                        # Run diagnosis on failing cases if enabled
                        diagnosis = None
                        recommendation = None
                        if self._diagnosis_config is not None:
                            trigger = self._diagnosis_config.trigger
                            any_failed = any(not r["test_pass"] for r in evaluator_results)
                            if trigger == "always" or (trigger == "on_failure" and any_failed):
                                diagnosis, recommendation = await self._run_diagnosis(evaluation_context, case_name)

                        # Store results
                        results[index] = {
                            "case": evaluation_context.model_dump(),
                            "evaluator_results": evaluator_results,
                            "diagnosis": diagnosis,
                            "recommendation": recommendation,
                        }

                    except Exception as e:
                        case_span.record_exception(e)
                        # Handle task execution errors
                        evaluator_results = []
                        for evaluator in self._evaluators:
                            evaluator_results.append(
                                {
                                    "evaluator_name": evaluator.get_name(),
                                    "evaluator_type": evaluator.get_type_name(),
                                    "test_pass": False,
                                    "score": 0,
                                    "reason": f"An error occurred: {str(e)}",
                                    "detailed_results": [],
                                }
                            )
                        results[index] = {
                            "case": case.model_dump(),
                            "evaluator_results": evaluator_results,
                            "diagnosis": None,
                            "recommendation": None,
                        }
            finally:
                queue.task_done()

    def run_evaluations(
        self,
        task: Callable[[Case[InputT, OutputT]], OutputT | dict[str, Any]],
        evaluation_data_store: EvaluationDataStore | None = None,
    ) -> ReportT:
        """
        Run the evaluations for all of the test cases with all evaluators.

        Delegates to run_evaluations_async with max_workers=1 for sequential execution.

        Args:
            task: The task to run the test case on. This function should take in InputT and returns either
                OutputT or {"output": OutputT, "trajectory": ...}.
            evaluation_data_store: Optional store for loading/saving evaluation data. When provided, cached
                results are loaded instead of running the task, and new results are saved after task execution.

        Return:
            A single EvaluationReport containing every (case, evaluator) result. Each case row is
            tagged with its evaluator via the `evaluator` field on `cases`.
        """
        if asyncio.iscoroutinefunction(task):
            raise ValueError("Async task is not supported. Please use run_evaluations_async instead.")

        return asyncio.run(self.run_evaluations_async(task, max_workers=1, evaluation_data_store=evaluation_data_store))

    async def run_evaluations_async(
        self,
        task: Callable,
        max_workers: int = 10,
        evaluation_data_store: EvaluationDataStore | None = None,
    ) -> ReportT:
        """
        Run evaluations asynchronously using a queue for parallel processing.

        Args:
            task: The task function to run on each case. This function should take in InputT and returns
                either OutputT or {"output": OutputT, "trajectory": ...}. The task can either run
                synchronously or asynchronously.
            max_workers: Maximum number of parallel workers (default: 10)
            evaluation_data_store: Optional store for loading/saving evaluation data. When provided, cached
                results are loaded instead of running the task, and new results are saved after task execution.

        Returns:
            A single EvaluationReport flattened across every evaluator. Each row in `cases` carries
            an `evaluator` key naming which evaluator produced it.
        """
        self._validate_evaluator_names()

        if evaluation_data_store is not None:
            self._validate_case_names()

        queue: asyncio.Queue[tuple[int, Case[InputT, OutputT]]] = asyncio.Queue()
        results: list[Any] = [None] * len(self._cases)

        for i, case in enumerate(self._cases):
            queue.put_nowait((i, case))

        num_workers = min(max_workers, len(self._cases))

        workers = [
            asyncio.create_task(self._worker(queue, task, results, evaluation_data_store)) for _ in range(num_workers)
        ]

        try:
            await queue.join()
        finally:
            # also when this call is cancelled: a worker left running would finish its case on its own
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        # Organize results by evaluator (keyed on instance name so two instances
        # of the same class with distinct `name=` kwargs do not collide).
        evaluator_data: dict[str, dict[str, list]] = {
            evaluator.get_name(): {
                "scores": [],
                "test_passes": [],
                "cases": [],
                "reasons": [],
                "detailed_results": [],
                "diagnoses": [],
                "recommendations": [],
                "case_summaries": [],
            }
            for evaluator in self._evaluators
        }

        for result in results:
            case_data = result["case"]
            diagnosis = result.get("diagnosis")
            recommendation = result.get("recommendation")
            for eval_result in result["evaluator_results"]:
                eval_name = eval_result["evaluator_name"]
                evaluator_data[eval_name]["cases"].append(
                    {**case_data, "evaluator": eval_name, "evaluator_type": eval_result["evaluator_type"]}
                )
                evaluator_data[eval_name]["scores"].append(eval_result["score"])
                evaluator_data[eval_name]["test_passes"].append(eval_result["test_pass"])
                evaluator_data[eval_name]["reasons"].append(eval_result["reason"])
                evaluator_data[eval_name]["detailed_results"].append(eval_result["detailed_results"])
                evaluator_data[eval_name]["diagnoses"].append(diagnosis)
                evaluator_data[eval_name]["recommendations"].append(recommendation)
                evaluator_data[eval_name]["case_summaries"].append(eval_result.get("case_summary"))

        reports: list[ReportT] = []
        for evaluator in self._evaluators:
            eval_name = evaluator.get_name()
            data = evaluator_data[eval_name]
            scores = data["scores"]
            report = self.report_cls(
                overall_score=self.report_cls.calculate_overall_score(
                    scores,
                    data["detailed_results"],
                ),
                scores=scores,
                test_passes=data["test_passes"],
                cases=data["cases"],
                reasons=data["reasons"],
                detailed_results=data["detailed_results"],
                diagnoses=data["diagnoses"],
                recommendations=data["recommendations"],
                case_summaries=data["case_summaries"],
            )
            reports.append(report)

        # Each case row already carries its evaluator tag (see worker aggregation above), so
        # single-evaluator runs return as-is and multi-evaluator runs simply concatenate.
        if len(reports) == 1:
            return reports[0]
        return self.report_cls.flatten(reports)

    def to_dict(self) -> dict:
        """
        Convert the experiment to a dictionary.

        Return:
            A dictionary representation of the experiment.
        """
        return {
            "cases": [case.model_dump() for case in self._cases],
            "evaluators": [evaluator.to_dict() for evaluator in self._evaluators],
        }

    def to_file(self, path: str):
        """
        Write the experiment to a JSON file.

        Args:
            path: The file path where the experiment will be saved. Can be:
                  - A filename only (e.g., "foo.json" or "foo") - saves in current working directory
                  - A relative path (e.g., "relative_path/foo.json") - saves relative to current working directory
                  - An absolute path (e.g., "/path/to/dir/foo.json") - saves in exact directory

                  If no extension is provided, ".json" will be added automatically.
                  Only .json format is supported.

        Raises:
            ValueError: If the path has a non-JSON extension, or if the experiment contains
                values that are not allowed in valid JSON, such as NaN or Infinity floats,
                or strings with unpaired surrogates.
            TypeError: If the experiment contains objects that are not JSON-serializable,
                such as a custom class instance in case data or metadata.
        """
        file_path = Path(path)

        if file_path.suffix:
            if file_path.suffix != ".json":
                raise ValueError(
                    f"Only .json format is supported. Got path with extension: {path}. "
                    f"Please use a .json extension or provide a path without an extension."
                )
        else:
            file_path = file_path.with_suffix(".json")

        # Serialize before touching the file. If the data cannot become valid JSON,
        # the error is raised here and any existing file stays intact.
        experiment_dict = self.to_dict()
        try:
            data = json.dumps(experiment_dict, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except ValueError as e:
            # UnicodeEncodeError is a subclass of ValueError, so this also catches
            # unpaired surrogates. The original error stays attached as __cause__.
            raise ValueError(
                f"Cannot write experiment to {file_path}: it contains values that are not "
                f"allowed in valid JSON, such as NaN or Infinity floats, or strings with "
                f"unpaired surrogates. Check the case inputs, outputs, metadata, and evaluator fields."
            ) from e

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(data)

    @classmethod
    def from_dict(cls, data: dict, custom_evaluators: list[type[Evaluator]] | None = None):
        """
        Create an experiment from a dictionary.

        Args:
            data: A dictionary representation of the experiment.
            custom_evaluators: A list of relevant custom evaluators.

        Return:
            An Experiment object.
        """
        custom_evaluators = custom_evaluators or []
        cases: list[Case] = [Case.model_validate(case_data) for case_data in data["cases"]]
        default_evaluators = _builtin_evaluator_types()
        all_evaluators: dict[str, type[Evaluator]] = {
            **default_evaluators,
            **{v.get_type_name(): v for v in custom_evaluators},
        }

        def build(evaluator_dict: dict) -> Evaluator:
            evaluator_type = evaluator_dict["evaluator_type"]
            if evaluator_type not in all_evaluators:
                raise Exception(
                    f"Cannot find {evaluator_type}. Make sure the evaluator type is spelled correctly and "
                    f"all relevant custom evaluators are passed in."
                )
            evaluator_class = all_evaluators[evaluator_type]
            # Only the arguments the class declares as evaluators, such as a `Cascade`'s `fast` and
            # `fallback`, are rebuilt; every other argument is passed through unchanged.
            evaluator_args: dict[str, Any] = {
                k: build(v) if k in evaluator_class._evaluator_args else v
                for k, v in evaluator_dict.items()
                if k != "evaluator_type"
            }

            if "model_id" in evaluator_args:
                evaluator_args["model"] = evaluator_args.pop("model_id")

            return evaluator_class(**evaluator_args)

        evaluators = [build(evaluator_dict) for evaluator_dict in data["evaluators"]]
        return cls(cases=cases, evaluators=evaluators)

    @classmethod
    def from_file(cls, path: str, custom_evaluators: list[type[Evaluator]] | None = None):
        """
        Create an experiment from a JSON file.

        Args:
            path: Path to the JSON file.
            custom_evaluators: A list of relevant custom evaluators.

        Return:
            An Experiment object.

        Raises:
            ValueError: If the file does not have a .json extension.
        """
        file_path = Path(path)

        if file_path.suffix != ".json":
            raise ValueError(
                f"Only .json format is supported. Got file: {path}. Please provide a path with .json extension."
            )

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls.from_dict(data, custom_evaluators)
