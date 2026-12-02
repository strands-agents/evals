import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from ..types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    InferenceSpan,
    Session,
    SpanInfo,
    SpanUnion,
    TextContent,
    ToolCall,
    ToolCallContent,
    ToolConfig,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    Trace,
    UserMessage,
)
from .session_mapper import SessionMapper

logger = logging.getLogger(__name__)

_SCHEMA_VERSION_PREFIX = "ATIF-v1."
_ROOT_TRAJECTORY_KEY = "root"
_CONTEXT_RESET_BOUNDARIES = frozenset({"replace", "truncate"})
_NO_TEXT_PLACEHOLDER = "(tool calls)"

_Message = UserMessage | AssistantMessage
_Trajectory = Mapping[str, Any]


class _Source(str, Enum):
    SYSTEM = "system"
    USER = "user"
    AGENT = "agent"


@dataclass(frozen=True)
class _Step:
    data: Mapping[str, Any]
    span_id: str
    time: datetime


@dataclass(frozen=True)
class _Agent:
    span_id: str
    config: Mapping[str, Any]
    subagents: Mapping[str, _Trajectory]
    resolvable_subagents: Mapping[str, _Trajectory]


class AtifSessionMapper(SessionMapper):
    def map_to_session(self, data: Any, session_id: str) -> Session:
        trajectory = _v1_trajectory(data)
        trace_id = str(trajectory.get("trajectory_id") or trajectory.get("session_id") or session_id)
        assembler = _TraceAssembler(session_id=session_id, trace_id=trace_id, parse_time=self.parse_timestamp)
        spans = assembler.agent_spans(trajectory, None, datetime.now(timezone.utc), {})
        return Session(session_id=session_id, traces=[Trace(trace_id=trace_id, session_id=session_id, spans=spans)])


@dataclass
class _TraceAssembler:
    session_id: str
    trace_id: str
    parse_time: Callable[[Any], datetime]
    mapped: set[str] = field(default_factory=set)

    def agent_spans(
        self,
        trajectory: _Trajectory,
        parent_span_id: str | None,
        default_time: datetime,
        inherited_subagents: Mapping[str, _Trajectory],
    ) -> list[SpanUnion]:
        span_id = str(trajectory.get("trajectory_id") or _ROOT_TRAJECTORY_KEY)
        self.mapped.add(span_id)
        subagents = _embedded_subagents(trajectory)
        agent = _Agent(
            span_id=span_id,
            config=trajectory.get("agent") or {},
            subagents=subagents,
            resolvable_subagents={**inherited_subagents, **subagents},
        )
        steps = _steps(trajectory, span_id, default_time, self.parse_time)
        first_turn = next((i for i, step in enumerate(steps) if step.data.get("source") != _Source.SYSTEM), len(steps))
        turn_spans = self._turn_spans(agent, steps[first_turn:])
        start, end = (steps[0].time, steps[-1].time) if steps else (default_time, default_time)
        unreferenced = self._unreferenced_subagent_spans(agent, end)
        agent_span = AgentInvocationSpan(
            span_info=self._span_info(span_id, parent_span_id, start, end),
            user_prompt=_first_message_text(steps, _Source.USER),
            agent_response=_last_message_text(steps, _Source.AGENT),
            available_tools=_tool_configs(agent.config),
            system_prompt="\n\n".join(_step_text(step.data) for step in steps[:first_turn]) or None,
            metadata={"agent_name": agent.config["name"]} if agent.config.get("name") else {},
        )
        return [agent_span, *turn_spans, *unreferenced]

    def _turn_spans(self, agent: _Agent, steps: Sequence[_Step]) -> list[SpanUnion]:
        spans: list[SpanUnion] = []
        conversation: list[_Message] = []
        for step in steps:
            source = step.data.get("source")
            if source == _Source.AGENT:
                conversation.append(_assistant_message(step.data))
                spans += self._agent_step_spans(agent, step, list(conversation))
                conversation += _observation_messages(step.data)
            elif source == _Source.USER:
                conversation.append(_user_message(_step_text(step.data)))
            elif source == _Source.SYSTEM:
                conversation = _apply_system_step(conversation, step.data)
        return spans

    def _agent_step_spans(self, agent: _Agent, step: _Step, messages: list[_Message]) -> list[SpanUnion]:
        if step.data.get("is_copied_context"):
            return []
        spans: list[SpanUnion] = []
        if step.data.get("llm_call_count") != 0:
            spans.append(
                InferenceSpan(
                    span_info=self._span_info(step.span_id, agent.span_id, step.time, step.time),
                    messages=messages,
                    metadata=_inference_metadata(step.data, agent.config),
                )
            )
        return spans + self._tool_spans(agent, step)

    def _tool_spans(self, agent: _Agent, step: _Step) -> list[SpanUnion]:
        results = {result["source_call_id"]: result for result in _results(step.data) if result.get("source_call_id")}
        spans: list[SpanUnion] = []
        for index, call in enumerate(step.data.get("tool_calls") or []):
            span_id = f"{step.span_id}/call-{index}"
            result = results.get(call.get("tool_call_id")) or {}
            spans.append(
                ToolExecutionSpan(
                    span_info=self._span_info(span_id, agent.span_id, step.time, step.time),
                    tool_call=ToolCall(**_tool_call_fields(call)),
                    tool_result=ToolResult(content=_text(result.get("content")), tool_call_id=call.get("tool_call_id")),
                    agent_span_id=agent.span_id,
                )
            )
            spans += self._referenced_subagent_spans(agent, result, span_id, step.time)
        return spans

    def _referenced_subagent_spans(
        self, agent: _Agent, result: Mapping[str, Any], parent_span_id: str, time: datetime
    ) -> list[SpanUnion]:
        spans: list[SpanUnion] = []
        for reference in result.get("subagent_trajectory_ref") or []:
            subagent = agent.resolvable_subagents.get(reference.get("trajectory_id"))
            if subagent is None:
                logger.debug("reference=<%s> | skipped a subagent trajectory that is not embedded", reference)
            elif reference["trajectory_id"] not in self.mapped:
                spans += self.agent_spans(subagent, parent_span_id, time, agent.resolvable_subagents)
        return spans

    def _unreferenced_subagent_spans(self, agent: _Agent, time: datetime) -> list[SpanUnion]:
        spans: list[SpanUnion] = []
        for trajectory_id, subagent in agent.subagents.items():
            if trajectory_id not in self.mapped:
                spans += self.agent_spans(subagent, agent.span_id, time, agent.resolvable_subagents)
        return spans

    def _span_info(self, span_id: str, parent_span_id: str | None, start: datetime, end: datetime) -> SpanInfo:
        return SpanInfo(
            trace_id=self.trace_id,
            span_id=span_id,
            session_id=self.session_id,
            parent_span_id=parent_span_id,
            start_time=start,
            end_time=end,
        )


def _v1_trajectory(data: Any) -> _Trajectory:
    version = data.get("schema_version") if isinstance(data, Mapping) else None
    if not isinstance(version, str) or not version.startswith(_SCHEMA_VERSION_PREFIX):
        found = f"schema_version={version!r}" if isinstance(data, Mapping) else type(data).__name__
        raise ValueError(f"expected an ATIF v1 trajectory with schema_version 'ATIF-v1.x', got {found}")
    return data


def _steps(
    trajectory: _Trajectory, span_id: str, default_time: datetime, parse_time: Callable[[Any], datetime]
) -> list[_Step]:
    raw_steps = list(trajectory.get("steps") or [])
    time = next((parse_time(step["timestamp"]) for step in raw_steps if step.get("timestamp")), default_time)
    steps = []
    for position, data in enumerate(raw_steps, start=1):
        time = parse_time(data["timestamp"]) if data.get("timestamp") else time
        steps.append(_Step(data=data, span_id=f"{span_id}/step-{position}", time=time))
    return steps


def _embedded_subagents(trajectory: _Trajectory) -> dict[str, _Trajectory]:
    return {
        str(subagent["trajectory_id"]): subagent
        for subagent in trajectory.get("subagent_trajectories") or []
        if subagent.get("trajectory_id")
    }


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            part["text"]
            for part in value
            if isinstance(part, Mapping) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    return ""


def _step_text(step: Mapping[str, Any]) -> str:
    text = _text(step.get("message"))
    return "" if step.get("source") == _Source.AGENT and text == _NO_TEXT_PLACEHOLDER else text


def _first_message_text(steps: Sequence[_Step], source: _Source) -> str:
    return next((_step_text(step.data) for step in steps if step.data.get("source") == source), "")


def _last_message_text(steps: Sequence[_Step], source: _Source) -> str:
    texts = (_step_text(step.data) for step in reversed(steps) if step.data.get("source") == source)
    return next((text for text in texts if text), "")


def _results(step: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    observation = step.get("observation") or {}
    return list(observation.get("results") or [])


def _tool_call_fields(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": str(call.get("function_name", "")),
        "arguments": dict(call.get("arguments") or {}),
        "tool_call_id": call.get("tool_call_id"),
    }


def _user_message(text: str) -> UserMessage:
    return UserMessage(content=[TextContent(text=text)])


def _assistant_message(step: Mapping[str, Any]) -> AssistantMessage:
    text = _step_text(step)
    parts: list[TextContent | ToolCallContent] = [TextContent(text=text)] if text else []
    calls = [ToolCallContent(**_tool_call_fields(call)) for call in step.get("tool_calls") or []]
    return AssistantMessage(content=[*parts, *calls])


def _observation_messages(step: Mapping[str, Any]) -> list[_Message]:
    parts: list[TextContent | ToolResultContent] = []
    for result in _results(step):
        text = _text(result.get("content"))
        if result.get("source_call_id"):
            parts.append(ToolResultContent(content=text, tool_call_id=result["source_call_id"]))
        elif text:
            parts.append(TextContent(text=text))
    return [UserMessage(content=parts)] if parts else []


def _apply_system_step(conversation: list[_Message], step: Mapping[str, Any]) -> list[_Message]:
    management = (step.get("extra") or {}).get("context_management")
    if not management:
        message = _step_text(step)
        return [*conversation, _user_message(message)] if message else conversation
    kept = [] if management.get("boundary") in _CONTEXT_RESET_BOUNDARIES else conversation
    summary = "\n".join(text for text in (_text(result.get("content")) for result in _results(step)) if text)
    return [*kept, _user_message(summary)] if summary else list(kept)


def _tool_configs(agent: Mapping[str, Any]) -> list[ToolConfig]:
    configs = []
    for definition in agent.get("tool_definitions") or []:
        function = definition.get("function") if isinstance(definition, Mapping) else None
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            continue
        parameters = function.get("parameters")
        configs.append(
            ToolConfig(
                name=function["name"],
                description=function.get("description"),
                parameters=parameters if isinstance(parameters, dict) else None,
            )
        )
    return configs


def _inference_metadata(step: Mapping[str, Any], agent: Mapping[str, Any]) -> dict[str, Any]:
    metrics = step.get("metrics") or {}
    values = {
        "model": step.get("model_name") or agent.get("model_name"),
        "input_tokens": metrics.get("prompt_tokens"),
        "output_tokens": metrics.get("completion_tokens"),
        "cache_read_tokens": metrics.get("cached_tokens"),
    }
    return {key: value for key, value in values.items() if value is not None}
