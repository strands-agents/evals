import logging
from bisect import bisect_right
from datetime import datetime

from ..types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    Context,
    EvaluationLevel,
    Session,
    SessionLevelInput,
    SpanInfo,
    SpanUnion,
    TextContent,
    ToolConfig,
    ToolExecution,
    ToolExecutionSpan,
    ToolLevelInput,
    Trace,
    TraceLevelInput,
    UserMessage,
    _find_root_agent_span,
    _to_aware_utc,
)

logger = logging.getLogger(__name__)


class TraceExtractor:
    """Extracts structured evaluation inputs from Session traces."""

    def __init__(self, evaluation_level: EvaluationLevel):
        self.evaluation_level = evaluation_level

    def extract(self, session: Session) -> list[TraceLevelInput] | list[ToolLevelInput] | SessionLevelInput:
        """Extract evaluation inputs based on configured level."""
        if not isinstance(session, Session):
            raise TypeError(f"Expected Session object, got {type(session).__name__}")

        if self.evaluation_level == EvaluationLevel.TRACE_LEVEL:
            return self._extract_trace_level(session)
        elif self.evaluation_level == EvaluationLevel.TOOL_LEVEL:
            return self._extract_tool_level(session)
        elif self.evaluation_level == EvaluationLevel.SESSION_LEVEL:
            return self._extract_session_level(session)
        else:
            raise ValueError(f"Unsupported evaluation level: {self.evaluation_level}")

    def _extract_trace_level(self, session: Session) -> list[TraceLevelInput]:
        """Extract trace-level inputs with session history up to each turn."""
        evaluation_inputs: list[TraceLevelInput] = []
        previous_turns: list[UserMessage | list[ToolExecution] | AssistantMessage] = []

        for trace in session.traces:
            agent_spans = self._find_agent_invocation_spans(trace.spans)
            tool_spans = self._find_tool_execution_spans(trace.spans)

            for span in agent_spans:
                try:
                    text_content = TextContent(text=span.user_prompt)
                    previous_turns.append(UserMessage(content=[text_content]))
                except (AttributeError, TypeError, ValueError) as e:
                    logger.warning(f"Failed to create user message: {e}")
                    continue

                # Include only tool executions owned by this agent
                ownership_assigned = any(ts.agent_span_id for ts in tool_spans)
                if len(agent_spans) > 1 and ownership_assigned:
                    owned_tools = [ts for ts in tool_spans if ts.agent_span_id == span.span_info.span_id]
                else:
                    owned_tools = tool_spans

                if owned_tools:
                    try:
                        tool_executions = [
                            ToolExecution(tool_call=ts.tool_call, tool_result=ts.tool_result) for ts in owned_tools
                        ]
                        previous_turns.append(tool_executions)
                    except (AttributeError, TypeError, ValueError) as e:
                        logger.warning(f"Failed to create tool executions: {e}")

                trace_input = TraceLevelInput(
                    span_info=span.span_info,
                    agent_response=TextContent(text=span.agent_response),
                    session_history=list(previous_turns),
                )
                evaluation_inputs.append(trace_input)

                try:
                    text_content = TextContent(text=span.agent_response)
                    previous_turns.append(AssistantMessage(content=[text_content]))
                except (AttributeError, TypeError, ValueError) as e:
                    logger.warning(f"Failed to create assistant message: {e}")

        return evaluation_inputs

    def _extract_tool_level(self, session: Session) -> list[ToolLevelInput]:
        """Extract tool-level inputs with session and tool context.

        Note: spans are not scoped by parent_span_id, so nested agent-as-tool traces
        may leak child-agent internals into the parent's history.
        """
        evaluator_inputs: list[ToolLevelInput] = []
        session_history: list[UserMessage | list[ToolExecution] | AssistantMessage] = []
        available_tools: list[ToolConfig] = []

        for spans in (turn for trace in session.traces for turn in self._split_turns(trace)):
            agent_spans = self._find_agent_invocation_spans(spans)
            tool_spans = self._find_tool_execution_spans(spans)

            # Determine root agent for session history
            agent_span: AgentInvocationSpan | None = None
            if agent_spans:
                agent_span = _find_root_agent_span(agent_spans)

                if agent_span and agent_span.available_tools:
                    available_tools = agent_span.available_tools
                if agent_span and agent_span.user_prompt:
                    session_history.append(UserMessage(content=[TextContent(text=agent_span.user_prompt)]))

            # Build agent lookup for multi-agent scoping
            agent_by_id = {s.span_info.span_id: s for s in agent_spans if s.span_info.span_id}

            tool_executions = [
                ToolExecution(tool_call=span.tool_call, tool_result=span.tool_result) for span in tool_spans
            ]
            tool_end_times = [
                max(_to_aware_utc(span.span_info.end_time), _to_aware_utc(span.span_info.start_time))
                for span in tool_spans
            ]

            for index, tool_span in enumerate(tool_spans):
                target_start = _to_aware_utc(tool_span.span_info.start_time)
                prior_executions = [
                    tool_executions[position]
                    for position in range(len(tool_spans))
                    if position != index
                    and tool_end_times[position] <= target_start
                    and (tool_end_times[position] < target_start or position < index)
                ]

                if tool_span.agent_span_id and len(agent_spans) > 1:
                    owning_agent = agent_by_id.get(tool_span.agent_span_id)
                    scoped_tools = owning_agent.available_tools if owning_agent and owning_agent.available_tools else []
                else:
                    scoped_tools = available_tools

                evaluator_inputs.append(
                    ToolLevelInput(
                        span_info=tool_span.span_info,
                        available_tools=scoped_tools,
                        tool_execution_details=tool_span,
                        session_history=list(session_history) + ([prior_executions] if prior_executions else []),
                    )
                )

            if tool_spans:
                session_history.append(tool_executions)

            if agent_span and agent_span.agent_response:
                session_history.append(AssistantMessage(content=[TextContent(text=agent_span.agent_response)]))

        return evaluator_inputs

    def _find_agent_invocation_spans(self, spans: list[SpanUnion]) -> list[AgentInvocationSpan]:
        """Find all AgentInvocationSpans among a trace's spans."""
        return [span for span in spans if isinstance(span, AgentInvocationSpan)]

    def _find_tool_execution_spans(self, spans: list[SpanUnion]) -> list[ToolExecutionSpan]:
        """Find all ToolExecutionSpans among a trace's spans."""
        return [span for span in spans if isinstance(span, ToolExecutionSpan)]

    @staticmethod
    def _split_turns(trace: Trace) -> list[list[SpanUnion]]:
        """Split a trace into its turns, one per top-level agent invocation.

        A trace can hold several turns, e.g. a conversation run inside `Experiment`'s task span,
        where every agent call shares one trace. Root agents are found the way
        `ContextUtilizationEvaluator` finds them: the parentless agents, or, when every agent keeps
        a parent outside the trace, the agents sharing the earliest agent's parent. A root that
        starts after the previous turn's root ended starts a new turn; one that starts while it is
        still running (a flat multi-agent trace) stays in that turn. Spans are assigned by start
        time, and spans before the first turn belong to it. A trace with one turn is returned whole.
        """
        agents = [s for s in trace.spans if isinstance(s, AgentInvocationSpan)]
        roots = [a for a in agents if a.span_info.parent_span_id is None]
        if not roots and (earliest := _find_root_agent_span(agents)):
            roots = [a for a in agents if a.span_info.parent_span_id == earliest.span_info.parent_span_id]
        roots.sort(key=lambda s: _to_aware_utc(s.span_info.start_time))
        turn_starts: list[datetime] = []
        turn_end: datetime | None = None
        for root in roots:
            start, end = _to_aware_utc(root.span_info.start_time), _to_aware_utc(root.span_info.end_time)
            if turn_end is None or start > turn_end:
                turn_starts.append(start)
                turn_end = end
            else:
                turn_end = max(turn_end, end)
        if len(turn_starts) <= 1:
            return [list(trace.spans)]

        turns: list[list[SpanUnion]] = [[] for _ in turn_starts]
        for span in trace.spans:
            index = bisect_right(turn_starts, _to_aware_utc(span.span_info.start_time)) - 1
            turns[max(index, 0)].append(span)
        return turns

    def _extract_session_level(self, session: Session) -> SessionLevelInput:
        """Extract session-level input with full history."""
        session_history: list[Context] = []
        available_tools: list[ToolConfig] = []
        span_info: SpanInfo | None = None

        for spans in (turn for trace in session.traces for turn in self._split_turns(trace)):
            tool_calls: list[ToolExecutionSpan] = []

            for span in spans:
                if isinstance(span, ToolExecutionSpan):
                    tool_calls.append(span)

            for span in spans:
                if isinstance(span, AgentInvocationSpan):
                    if not span_info:
                        span_info = span.span_info
                    if span.available_tools and not available_tools:
                        available_tools = span.available_tools

                    tool_executions = (
                        [ToolExecution(tool_call=tc.tool_call, tool_result=tc.tool_result) for tc in tool_calls]
                        if tool_calls
                        else None
                    )

                    session_history.append(
                        Context(
                            user_prompt=TextContent(text=span.user_prompt),
                            agent_response=TextContent(text=span.agent_response),
                            tool_execution_history=tool_executions,
                        )
                    )

        if not span_info:
            raise ValueError("No AgentInvocationSpan found in session")

        return SessionLevelInput(
            span_info=span_info,
            session_history=session_history,
            available_tools=available_tools if available_tools else None,
        )
