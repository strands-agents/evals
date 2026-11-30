"""Keeps an LLM judge from calling tools it doesn't have."""

from strands.hooks import AfterModelCallEvent, BeforeInvocationEvent, BeforeToolCallEvent
from strands.plugins import Plugin, hook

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
