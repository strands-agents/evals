import asyncio
import inspect
import json
import logging

from strands.models.model import Model
from typing_extensions import Any, ClassVar, Generic, TypeGuard

from ..extractors import TraceExtractor
from ..types.evaluation import NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.evaluation_report import EvaluationReport
from ..types.trace import (
    AssistantMessage,
    Context,
    EvaluationLevel,
    Session,
    TextContent,
    ToolConfig,
    ToolLevelInput,
    TraceLevelInput,
    UserMessage,
)

logger = logging.getLogger(__name__)

DEFAULT_BEDROCK_MODEL_ID = "global.anthropic.claude-sonnet-4-6"


def _serializable_tools(tools: list[Any] | None) -> list[Any]:
    """Return the tools that can be written as valid JSON in a utf-8 file.

    Used by evaluators that take a `tools` argument to keep those tools in `to_dict()`.
    Tools that cannot be written (decorated functions, NaN or Infinity floats, strings with
    unpaired surrogates) are skipped with a warning and must be re-attached after loading.

    Args:
        tools: The tools given to the evaluator, or None.

    Returns:
        The tools that can be written, in their original order.
    """
    serializable_tools = []
    for tool in tools or []:
        try:
            # Check each tool with the same settings Experiment.to_file() uses.
            # The utf-8 encode rejects unpaired surrogates. allow_nan=False
            # rejects NaN and Infinity, which are not allowed in valid JSON.
            # UnicodeEncodeError is a subclass of ValueError.
            json.dumps(tool, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            tool_name = getattr(tool, "tool_name", None) or getattr(tool, "__name__", None)
            if not isinstance(tool_name, str):
                # The tool may be a plain string or a dict with no name attribute.
                # A short ascii() preview identifies it better than a type name.
                tool_name = ascii(tool)
                if len(tool_name) > 80:
                    tool_name = tool_name[:77] + "..."
            logger.warning(
                "tool_name=<%s> | skipping tool that cannot be written as valid utf-8 JSON, "
                "re-attach it via the `tools` attribute after loading",
                tool_name,
            )
        else:
            serializable_tools.append(tool)
    return serializable_tools


class Evaluator(Generic[InputT, OutputT]):
    """
    Base class for evaluators.

    Evaluators can assess the performance of a task on all test cases.
    Subclasses must implement the `evaluate` method.
    """

    # Optional: subclasses can set this to enable trace parsing
    evaluation_level: EvaluationLevel | None = None
    _trace_extractor: TraceExtractor | None = None
    # Constructor arguments that take a single evaluator. `Experiment.from_dict` rebuilds these
    # from their serialized dicts and passes every other argument through unchanged. Internal for
    # now: a class that sets it must also write those arguments in its own `to_dict`.
    _evaluator_args: ClassVar[tuple[str, ...]] = ()

    def __init__(self, trace_extractor: TraceExtractor | None = None, name: str | None = None):
        """Initialize evaluator with optional custom trace extractor.

        Args:
            trace_extractor: Custom trace extractor. If None and evaluation_level is set,
                           a default TraceExtractor will be created.
            name: Instance-level identifier used as the evaluator tag in
                `EvaluationReport.cases[i]["evaluator"]` and as
                `gen_ai.evaluation.name` on emitted spans/logs. When two
                instances of the same class run in one experiment (e.g.,
                `Contains(value="x")` and `Contains(value="y")`), distinct
                names keep their results from colliding. Defaults to the
                class name when unset.
        """
        self.aggregator = self._default_aggregator
        self.name = name
        if trace_extractor:
            self._trace_extractor = trace_extractor
        elif self.evaluation_level:
            self._trace_extractor = TraceExtractor(self.evaluation_level)

    def _get_model_id(self, model: Model | str | None) -> str:
        """Extract model_id from a Model instance or string for serialization.

        This helper method should be called in subclass __init__ methods that accept a model parameter.

        Args:
            model: Model instance, string model ID, or None

        Returns:
            The model ID string, DEFAULT_BEDROCK_MODEL_ID if None, or empty string for invalid types
        """
        if isinstance(model, str):
            return model
        elif isinstance(model, Model) and hasattr(model, "config") and isinstance(model.config, dict):
            return model.config.get("model_id", "")
        elif model is None:
            return DEFAULT_BEDROCK_MODEL_ID
        else:
            return ""

    def _get_label(self, score: float, passed: bool, outputs: list[EvaluationOutput] | None = None) -> str:
        """Label a case's aggregate result for experiment telemetry.

        Uses the evaluator's `_score_mapping` when the score maps to one of its labels, otherwise
        "YES" or "NO" from the aggregate verdict, so the label always agrees with `test_pass`.

        Args:
            score: The aggregate score.
            passed: The aggregate verdict.
            outputs: The rows the score was aggregated from, when available. A case whose every
                row was not-applicable has no verdict to report, and its 0.0 is a placeholder
                rather than a score, so reverse-mapping it would emit the mapping's worst label for
                a case that was never judged.

        Returns:
            The label for the case.
        """
        if outputs is not None and not EvaluationReport.is_applicable(outputs):
            return NOT_APPLICABLE

        score_mapping = getattr(self, "_score_mapping", None)
        if score_mapping:
            reverse_mapping = {v: k for k, v in score_mapping.items()}
            if score in reverse_mapping:
                return str(reverse_mapping[score])

        return "YES" if passed else "NO"

    @staticmethod
    def _default_aggregator(outputs: list[EvaluationOutput]) -> tuple[float, bool, str]:
        # Handle empty outputs list to avoid division by zero
        if not outputs:
            return (0.0, False, "No evaluation outputs produced")

        avg_score = sum(o.score for o in outputs) / len(outputs)
        all_pass = all(o.test_pass for o in outputs)
        combined_reason = " | ".join(o.reason for o in outputs if o.reason)
        return avg_score, all_pass, combined_reason

    @staticmethod
    def _aggregate_dropping_na(outputs: list[EvaluationOutput]) -> tuple[float, bool, str]:
        """Average only the rows that carry a verdict.

        For evaluators that emit one row per decision and can find some of those decisions
        unjudgeable, the not-applicable rows score 0.0 as a placeholder. Averaging that in would
        report a case with one perfectly judged decision and one unjudgeable one as half right.
        Set `self.aggregator` to this in `__init__` to opt in.
        """
        scored = [o for o in outputs if not o.not_applicable]
        if not scored:
            reason = " | ".join(o.reason for o in outputs if o.reason) or "not applicable"
            # Carry the rows' own verdicts: "nothing to judge" passes, but absent data fails.
            all_pass = all(o.test_pass for o in outputs) if outputs else True
            return (0.0, all_pass, reason)
        avg = sum(o.score for o in scored) / len(scored)
        all_pass = all(o.test_pass for o in scored)
        reason = " | ".join(o.reason for o in scored if o.reason)
        return avg, all_pass, reason

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        """
        Evaluate the performance of the task on the given test cases.

        Args:
            evaluation_case: The test case with all of the neccessary context to be evaluated.

        Raises:
            NotImplementedError: This method is not implemented in the base class.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        """
        Evaluate the performance of the task on the given test cases asynchronously.

        Delegates to evaluate() via asyncio.to_thread by default, ensuring subclasses
        that only implement evaluate() work in the async path.

        Args:
            evaluation_case: The test case with all of the neccessary context to be evaluated.
        """
        return await asyncio.to_thread(self.evaluate, evaluation_case)

    def _parse_trajectory(self, evaluation_case: EvaluationData[InputT, OutputT]) -> Any:
        """Parse Session trajectory using TraceExtractor."""
        if not self._trace_extractor:
            raise ValueError("No trace extractor configured. Set evaluation_level or provide trace_extractor.")

        trajectory = evaluation_case.actual_trajectory
        if not isinstance(trajectory, Session):
            raise TypeError(
                f"Trace parsing requires actual_trajectory to be a Session object, got {type(trajectory).__name__}."
            )

        return self._trace_extractor.extract(trajectory)

    def _get_last_turn(self, evaluation_case: EvaluationData[InputT, OutputT]) -> TraceLevelInput:
        """Extract the most recent turn from the conversation for evaluation."""
        parsed_inputs = self._parse_trajectory(evaluation_case)
        if not parsed_inputs:
            raise ValueError(
                "No turn-level inputs could be parsed from the trajectory. "
                "Ensure actual_trajectory is a Session with at least one AgentInvocationSpan."
            )
        return parsed_inputs[-1]

    def _extract_user_prompt(self, parsed_input: TraceLevelInput) -> str:
        """Extract the most recent user prompt from session history.

        Searches backward through session history for the nearest user message,
        skipping trailing tool-execution lists and assistant messages. This keeps
        the user query reachable when a tool call precedes the final answer, which
        leaves the tool-execution list (not the user message) at the end of history.

        Args:
            parsed_input: Trace-level input containing session history

        Returns:
            User prompt text, or empty string if not available
        """
        if not parsed_input.session_history:
            return ""

        # Walk back past trailing tool-execution lists (and any assistant messages)
        # to the most recent user message. A tool call before the final answer leaves
        # the tool-execution list as session_history[-1], not the UserMessage.
        # Use _extract_text_content so text is found even when it isn't the first
        # content block (e.g. an image or tool-result precedes it).
        for msg in reversed(parsed_input.session_history):
            if isinstance(msg, UserMessage) and self._has_text_content(msg):
                return self._extract_text_content(msg)

        return ""

    def _format_tools(self, tools: list[ToolConfig]) -> str:
        """Format available tools for prompt display, including parameter schemas."""
        tool_lines = []
        for tool in tools:
            desc = tool.description or "No description"
            if tool.parameters:
                params = tool.parameters
                properties = params.get("properties", {})
                required = params.get("required", [])
                param_details = []
                for param_name, param_info in properties.items():
                    param_type = param_info.get("type", "any")
                    param_desc = param_info.get("description", "")
                    req_marker = " (required)" if param_name in required else ""
                    param_details.append(f"    - {param_name} ({param_type}{req_marker}): {param_desc}")
                if param_details:
                    params_str = "\n".join(param_details)
                    tool_lines.append(f"- {tool.name}: {desc}\n  Parameters:\n{params_str}")
                else:
                    tool_lines.append(f"- {tool.name}: {desc}")
            else:
                tool_lines.append(f"- {tool.name}: {desc}")
        return "\n".join(tool_lines)

    def _format_session_history(self, contexts: list[Context]) -> str:
        """Format session history with tool executions for prompt display."""
        lines = []
        for ctx in contexts:
            lines.append(f"User: {ctx.user_prompt.text}")
            if ctx.tool_execution_history:
                for tool_exec in ctx.tool_execution_history:
                    lines.append(f"Action: {tool_exec.tool_call.name}({tool_exec.tool_call.arguments})")
                    lines.append(f"Tool: {tool_exec.tool_result.content}")
            lines.append(f"Assistant: {ctx.agent_response.text}")
        return "\n".join(lines)

    def _format_tool_level_prompt(self, tool_input: ToolLevelInput) -> str:
        """Format evaluation prompt from tool-level input."""
        parts = []

        # Format available tools
        if tool_input.available_tools:
            parts.append(f"## Available tool-calls\n{self._format_tools(tool_input.available_tools)}")
        else:
            logger.debug(
                "span_id=<%s> | no available tools resolved for tool-level evaluation",
                tool_input.span_info.span_id,
            )
            parts.append(
                "## Available tool-calls\n"
                "No tool list could be resolved for this agent. "
                "Evaluate the tool call based on the user's request and conversation context."
            )

        # Format previous conversation history
        if tool_input.session_history:
            history_lines = []
            for msg in tool_input.session_history:
                if isinstance(msg, list):
                    # Handle tool execution lists
                    for tool_exec in msg:
                        history_lines.append(f"Tool call: {tool_exec.tool_call.name}({tool_exec.tool_call.arguments})")
                        history_lines.append(f"Tool result: {tool_exec.tool_result.content}")
                else:
                    text = msg.content[0].text if msg.content and hasattr(msg.content[0], "text") else ""
                    history_lines.append(f"{msg.role.value.capitalize()}: {text}")
            history_str = "\n".join(history_lines)
            parts.append(f"## Previous conversation history\n{history_str}")

        # Format target tool call to evaluate
        tool_details = tool_input.tool_execution_details
        tool_call_str = f"Tool call: {tool_details.tool_call.name}({tool_details.tool_call.arguments})"
        parts.append(f"## Target tool-call to evaluate\n{tool_call_str}")

        return "\n\n".join(parts)

    def _format_trace_level_prompt(self, parsed_input: TraceLevelInput) -> str:
        """Format evaluation prompt from parsed turn data."""
        parts = []

        if parsed_input.session_history:
            history_lines = []
            for msg in parsed_input.session_history:
                if isinstance(msg, list):
                    # Handle tool execution lists
                    for tool_exec in msg:
                        history_lines.append(f"Tool call: {tool_exec.tool_call.name}({tool_exec.tool_call.arguments})")
                        history_lines.append(f"Tool result: {tool_exec.tool_result.content}")
                else:
                    text = msg.content[0].text if msg.content and hasattr(msg.content[0], "text") else ""
                    history_lines.append(f"{msg.role.value.capitalize()}: {text}")
            history_str = "\n".join(history_lines)
            parts.append(f"# Conversation History:\n{history_str}")

        parts.append(f"# Assistant's Response:\n{parsed_input.agent_response.text}")

        return "\n\n".join(parts)

    def _has_text_content(self, msg: UserMessage | AssistantMessage) -> TypeGuard[UserMessage | AssistantMessage]:
        """Check if a message object has accessible text content.

        Args:
            msg: Message object to check (UserMessage or AssistantMessage)

        Returns:
            True if msg has content attribute with at least one TextContent block.
            Note: TextContent may not be at index 0 due to tool calls or other content types.
        """
        if not hasattr(msg, "content") or not msg.content:
            return False

        # Check if ANY content block is TextContent, not just the first
        return any(isinstance(content_block, TextContent) for content_block in msg.content)

    def _extract_text_content(self, msg: UserMessage | AssistantMessage) -> str:
        """Extract and concatenate text from all TextContent blocks in a message.

        Args:
            msg: Message object containing content blocks

        Returns:
            Concatenated text from all TextContent blocks, or empty string if none found.
            Multiple text blocks are joined with a space.
            Note: Iterates through all content blocks since TextContent may not be first.
        """
        if not hasattr(msg, "content") or not msg.content:
            return ""

        # Collect all TextContent blocks - there could be multiple
        text_blocks = []
        for content_block in msg.content:
            if isinstance(content_block, TextContent):
                text_blocks.append(content_block.text)

        # Join multiple text blocks with space
        return " ".join(text_blocks) if text_blocks else ""

    @classmethod
    def get_type_name(cls) -> str:
        """
        Get the name of the evaluator type.

        Returns:
            str: The name of the evaluator type.
        """
        return cls.__name__

    def get_name(self) -> str:
        """Get the instance-level evaluator name, falling back to the class name.

        Used for the per-row `evaluator` tag in `EvaluationReport` and the
        `gen_ai.evaluation.name` OTel attribute. `get_type_name()` is still
        used for class-keyed lookups such as `from_dict` registry resolution.

        Returns:
            str: The instance name if set, otherwise the class name.
        """
        return self.name or self.get_type_name()

    def to_dict(self) -> dict:
        """
        Convert the evaluator into a dictionary.

        Returns:
            dict: A dictionary containing the evaluator's information. Omit private attributes
            (attributes starting with '_') and attributes with default values.
        """

        _dict = {"evaluator_type": self.get_type_name()}

        # Get default values from __init__ signature
        sig = inspect.signature(self.__class__.__init__)
        defaults = {k: v.default for k, v in sig.parameters.items() if v.default != inspect.Parameter.empty}
        exclude_attrs = {"aggregator"}
        for k, v in self.__dict__.items():
            if not k.startswith("_") and k not in exclude_attrs:
                # Handle model attribute specially
                if k == "model":
                    if isinstance(v, Model):
                        # Serialize Model instance to model_id
                        _dict["model_id"] = self._get_model_id(v)
                    elif v is None:
                        # model=None means "resolve the default at runtime". Omit it (like any
                        # other default-valued field) so reload restores None rather than pinning
                        # the judge to whatever DEFAULT_BEDROCK_MODEL_ID happens to be.
                        pass
                    else:
                        # Explicit string model ID, include as-is
                        _dict[k] = v
                elif k not in defaults or v != defaults[k]:
                    _dict[k] = v
        return _dict
