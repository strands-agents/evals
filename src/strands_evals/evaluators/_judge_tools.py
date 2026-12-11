"""An LLM judge's tools: keeping it from calling tools it doesn't have, and saving the ones it was given."""

import json
import logging
from typing import Any

from strands.hooks import AfterModelCallEvent, BeforeInvocationEvent, BeforeToolCallEvent
from strands.plugins import Plugin, hook

logger = logging.getLogger(__name__)

MAX_REFUSED_TURNS = 3
"""Model turns with a refused tool call a judge may make in one invocation before its evaluation fails."""


class JudgeToolCallError(RuntimeError):
    """A judge kept calling tools it doesn't have, so it never gave its evaluation."""


class JudgeToolGuard(Plugin):
    """Refuses a judge's calls to tools it doesn't have, and fails the evaluation if they keep coming.

    A judge reads the session it evaluates, tool calls included, and sometimes calls those tools by
    name. The judge has none of them, so Strands would return a "tool not found" error and ask the
    model again, with no limit on the number of attempts. This plugin answers such a call with a
    message saying those calls are part of what is evaluated, and after `MAX_REFUSED_TURNS` model
    turns that called one in the same invocation, raises `JudgeToolCallError` (the agent raises it
    wrapped in Strands' `EventLoopException`). The structured output tool and any tool the judge was
    given run as usual.

    Use a new instance for every judge agent: the count is kept on the instance, and starts over
    at each invocation of the agent.
    """

    name = "strands-evals-judge-tool-guard"

    def __init__(self) -> None:
        super().__init__()
        self._model_calls = 0
        self._refused_turns = 0
        self._last_turn: int | None = None

    @hook  # type: ignore[call-overload]
    def before_invocation(self, event: BeforeInvocationEvent) -> None:
        """Start the count over for each invocation of the judge."""
        self._refused_turns = 0
        self._last_turn = None

    @hook  # type: ignore[call-overload]
    def after_model_call(self, event: AfterModelCallEvent) -> None:
        """Number the model's responses, so the calls of one response share a turn."""
        self._model_calls += 1

    @hook  # type: ignore[call-overload]
    def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        """Refuse a call to a tool the judge doesn't have; raise `JudgeToolCallError` once too many turns did."""
        if event.selected_tool is not None:
            return
        if self._model_calls != self._last_turn:
            self._last_turn = self._model_calls
            self._refused_turns += 1
        tool_name = event.tool_use["name"]
        if self._refused_turns > MAX_REFUSED_TURNS:
            raise JudgeToolCallError(
                f"The judge called tools it doesn't have ({tool_name!r} last) in more than {MAX_REFUSED_TURNS} "
                "turns, so its evaluation was stopped."
            )
        event.cancel_tool = (
            f"There is no tool named {tool_name!r}. The tool calls in what you are evaluating were made by the "
            "agent under evaluation and are not available to you. Give your evaluation now with the structured "
            "output tool."
        )


def serializable_tools(tools: list[Any] | None) -> list[Any]:
    """The judge tools that can be written as valid JSON in a utf-8 file, for an evaluator's `to_dict()`.

    The rest (decorated functions, NaN or Infinity floats, strings with unpaired surrogates) are skipped,
    each with a warning to re-attach it via the evaluator's `tools` attribute after loading.
    """
    kept = []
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
            kept.append(tool)
    return kept
