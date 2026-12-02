"""
ATIFSessionMapper - Maps ATIF v1 trajectory documents to Session format.

ATIF (Agent Trajectory Interchange Format) is the trajectory format that Harbor writes for each
trial, as `agent/trajectory.json`. This mapper reads one parsed ATIF v1.x document.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Record:
    span_id: str
    parent_span_id: str | None
    start: datetime
    end: datetime
    agent: _Agent


@dataclass(frozen=True)
class _AgentRecord(_Record):
    steps: Sequence[_Step]
    first_turn: int


@dataclass(frozen=True)
class _ModelCallRecord(_Record):
    step: Mapping[str, Any]
    messages: list[_Message]


@dataclass(frozen=True)
class _ToolCallRecord(_Record):
    call: Mapping[str, Any]
    result: Mapping[str, Any]


class ATIFSessionMapper(SessionMapper):
    """Maps one ATIF v1.x trajectory to a Session with one trace.

    The trajectory and each embedded subagent trajectory become an `AgentInvocationSpan`. Each agent
    step that calls a model becomes an `InferenceSpan` with the conversation up to and including that
    step. Each tool call becomes a `ToolExecutionSpan` with the result that has the same
    `source_call_id`. A subagent goes below the tool span whose result refers to it, else below its
    parent agent span. Steps copied from an earlier trajectory (`is_copied_context`) stay in the
    conversation but get no spans, and a system step whose `context_management.boundary` is `replace`
    or `truncate` starts the conversation again.
    """

    def map_to_session(self, data: Any, session_id: str) -> Session:
        """Map an ATIF v1.x trajectory to Session format.

        Args:
            data: One parsed ATIF document, a dict whose `schema_version` starts with `ATIF-v1.`.
            session_id: Session identifier for the Session, its trace, and its spans.

        Returns:
            Session object with one trace, ready for evaluation.

        Raises:
            ValueError: `data` is not an ATIF v1 trajectory.
        """
        trajectory = _v1_trajectory(data)
        trace_id = str(trajectory.get("trajectory_id") or trajectory.get("session_id") or session_id)
        records = self._agent_records(trajectory, None, datetime.now(timezone.utc), {}, set())
        return Session(session_id=session_id, traces=[self._build_trace(trace_id, records, session_id)])

    def _build_trace(self, trace_id: str, records: Sequence[_Record], session_id: str) -> Trace:
        converted_spans: list[SpanUnion] = []
        for record in records:
            if isinstance(record, _ModelCallRecord):
                converted_spans.append(self._convert_inference_span(record, trace_id, session_id))
            elif isinstance(record, _ToolCallRecord):
                converted_spans.append(self._convert_tool_execution_span(record, trace_id, session_id))
            elif isinstance(record, _AgentRecord):
                converted_spans.append(self._convert_agent_invocation_span(record, trace_id, session_id))
        return Trace(spans=converted_spans, trace_id=trace_id, session_id=session_id)

    def _agent_records(
        self,
        trajectory: _Trajectory,
        parent_span_id: str | None,
        default_time: datetime,
        inherited_subagents: Mapping[str, _Trajectory],
        mapped: set[str],
    ) -> list[_Record]:
        span_id = str(trajectory.get("trajectory_id") or _ROOT_TRAJECTORY_KEY)
        mapped.add(span_id)
        subagents = {
            str(subagent["trajectory_id"]): subagent
            for subagent in trajectory.get("subagent_trajectories") or []
            if subagent.get("trajectory_id")
        }
        agent = _Agent(
            span_id=span_id,
            config=trajectory.get("agent") or {},
            subagents=subagents,
            resolvable_subagents={**inherited_subagents, **subagents},
        )
        steps = _steps(trajectory, span_id, default_time, self.parse_timestamp)
        first_turn = next((i for i, step in enumerate(steps) if step.data.get("source") != _Source.SYSTEM), len(steps))
        start, end = (steps[0].time, steps[-1].time) if steps else (default_time, default_time)
        records: list[_Record] = [_AgentRecord(span_id, parent_span_id, start, end, agent, steps, first_turn)]
        records += self._turn_records(agent, steps[first_turn:], mapped)
        for trajectory_id, subagent in subagents.items():
            if trajectory_id not in mapped:
                records += self._agent_records(subagent, span_id, end, agent.resolvable_subagents, mapped)
        return records

    def _turn_records(self, agent: _Agent, steps: Sequence[_Step], mapped: set[str]) -> list[_Record]:
        records: list[_Record] = []
        conversation: list[_Message] = []
        for step in steps:
            source = step.data.get("source")
            if source == _Source.AGENT:
                conversation.append(_assistant_message(step.data))
                records += self._agent_step_records(agent, step, list(conversation), mapped)
                conversation += _observation_messages(step.data)
            elif source == _Source.USER:
                conversation.append(_user_message(_step_text(step.data)))
            elif source == _Source.SYSTEM:
                conversation = _apply_system_step(conversation, step.data)
        return records

    def _agent_step_records(
        self, agent: _Agent, step: _Step, messages: list[_Message], mapped: set[str]
    ) -> list[_Record]:
        if step.data.get("is_copied_context"):
            return []
        records: list[_Record] = []
        if step.data.get("llm_call_count") != 0:
            records.append(
                _ModelCallRecord(step.span_id, agent.span_id, step.time, step.time, agent, step.data, messages)
            )
        results = {result["source_call_id"]: result for result in _results(step.data) if result.get("source_call_id")}
        for index, call in enumerate(step.data.get("tool_calls") or []):
            result = results.get(call.get("tool_call_id")) or {}
            tool = _ToolCallRecord(
                f"{step.span_id}/call-{index}", agent.span_id, step.time, step.time, agent, call, result
            )
            records.append(tool)
            records += self._subagent_records(tool, mapped)
        return records

    def _subagent_records(self, tool: _ToolCallRecord, mapped: set[str]) -> list[_Record]:
        records: list[_Record] = []
        for reference in tool.result.get("subagent_trajectory_ref") or []:
            subagent = tool.agent.resolvable_subagents.get(reference.get("trajectory_id"))
            if subagent is None:
                logger.debug("reference=<%s> | skipped a subagent trajectory that is not embedded", reference)
            elif reference["trajectory_id"] not in mapped:
                records += self._agent_records(
                    subagent, tool.span_id, tool.start, tool.agent.resolvable_subagents, mapped
                )
        return records

    def _convert_agent_invocation_span(
        self, record: _AgentRecord, trace_id: str, session_id: str
    ) -> AgentInvocationSpan:
        native = [step for step in record.steps if not step.data.get("is_copied_context")]
        prompt_steps = native if any(step.data.get("source") == _Source.USER for step in native) else record.steps
        config = record.agent.config
        return AgentInvocationSpan(
            span_info=self._create_span_info(record, trace_id, session_id),
            user_prompt=_first_message_text(prompt_steps, _Source.USER),
            agent_response=_last_message_text(native, _Source.AGENT),
            available_tools=_tool_configs(config),
            system_prompt="\n\n".join(_step_text(step.data) for step in record.steps[: record.first_turn]) or None,
            metadata={"agent_name": config["name"]} if config.get("name") else {},
        )

    def _convert_inference_span(self, record: _ModelCallRecord, trace_id: str, session_id: str) -> InferenceSpan:
        return InferenceSpan(
            span_info=self._create_span_info(record, trace_id, session_id),
            messages=record.messages,
            metadata=_inference_metadata(record.step, record.agent.config),
        )

    def _convert_tool_execution_span(
        self, record: _ToolCallRecord, trace_id: str, session_id: str
    ) -> ToolExecutionSpan:
        call_id = record.call.get("tool_call_id")
        return ToolExecutionSpan(
            span_info=self._create_span_info(record, trace_id, session_id),
            tool_call=ToolCall(**_tool_call_fields(record.call)),
            tool_result=ToolResult(content=_text(record.result.get("content")), tool_call_id=call_id),
            agent_span_id=record.agent.span_id,
        )

    def _create_span_info(self, record: _Record, trace_id: str, session_id: str) -> SpanInfo:
        return SpanInfo(
            trace_id=trace_id,
            span_id=record.span_id,
            session_id=session_id,
            parent_span_id=record.parent_span_id,
            start_time=record.start,
            end_time=record.end,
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
