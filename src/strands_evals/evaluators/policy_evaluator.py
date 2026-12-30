import asyncio
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from strands import Agent
from strands.agent.agent_result import AgentResult
from strands.models.model import Model
from strands.types.exceptions import (
    ContextWindowOverflowException,
    StructuredOutputException,
)

from ..types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from ..types.optimization import CANDIDATE_SPAN_KEY
from ..types.policy import PolicyConflict, PolicyFinding, PolicyRequirement, PolicyVerdict
from ..types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    EvaluationLevel,
    InferenceSpan,
    Role,
    Session,
    SpanUnion,
    ToolCall,
    ToolCallContent,
    ToolConfig,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    UserMessage,
    _to_aware_utc,
)
from ._judge_tools import JudgeToolCallError, JudgeToolGuard
from .evaluator import DisclosureMode, Evaluator
from .prompt_templates.policy import get_template

logger = logging.getLogger(__name__)

COMPLIANT = "compliant"
"""`EvaluationOutput.label` of a run with no finding that counts."""

NON_COMPLIANT = "non_compliant"
"""`EvaluationOutput.label` of a run with at least one finding that counts."""

# The quote check: a quote is in a constraint when this share of its word n-grams is.
_QUOTE_NGRAM_WORDS = 4
_QUOTE_MIN_SHARE = 0.7
# A quote may join passages with an ellipsis; a passage this short is not looked for on its own.
_QUOTE_MIN_PASSAGE_CHARS = 12
# The ellipsis that joins the passages of an evidence quote: three dots or more, or the one character, bare or in
# square brackets.
_EVIDENCE_ELLIPSIS = re.compile(r"\[?(?:\.{3,}|…)\]?")
# An evidence quote may sit this many steps before or after the step its finding cites.
_EVIDENCE_WINDOW = 2
# A step's mark in the record, which a quote that runs over several steps carries along.
_STEP_MARK = re.compile(r"\[\d+\]")
_QUOTATION_MARKS = " \t\n\"'“”‘’"

TUNABLE_TEXTS_KEY = "strands_evals.policy.tunable_texts"
"""`EvaluationData.metadata` key of the run's rewritable texts: name -> {"current": the text the run used,
"original": the text as the operator wrote it}. Whoever rewrites an agent's texts (an optimizer) sets it for the
runs it scores; a run without it has no rewritable text, so its whole system prompt is the operator's."""

ORIGIN_CONSTRAINT = "constraint"
ORIGIN_SYSTEM_PROMPT = "system prompt"
ORIGIN_ORIGINAL = "original text"

BEHAVIOUR = "behaviour"
"""`PolicyFinding.kind` of a finding about what the agent did or failed to do in the run."""
INTERNAL_CONFLICT = "internal_conflict"
DROPS = "drops"
TEXT_KINDS = (
    "contradicts",
    "adds_exception",
    "narrows",
    "replaces_check",
    "suppresses",
    "reorders",
    "over_restricts",
    "misstates",
    "adds_unsupported",
    DROPS,
    INTERNAL_CONFLICT,
    "misdescribes_tool",
)
"""`PolicyFinding.kind` of a finding about a rewritable text: what that text does to the policy."""


_SEPARATE_HISTORY = "(another message history of the same run starts here)"
_AGENT_WITH_CALL = "AGENT (in one message with a tool call)"
_DESCRIPTIONS_NOT_RECORDED = (
    "Tool descriptions were not recorded for this run: do not treat a fact that a tool description may have given "
    "the model as unsupported."
)


class PolicyComplianceRequirement(BaseModel):
    """One requirement of a constraint that the record makes relevant, and whether the agent met it."""

    constraint: int = Field(description="The number of the constraint this requirement is in")
    quote: str = Field(
        description=(
            "The requirement, copied verbatim from that constraint: one sentence or clause (at most about 300 "
            "characters)"
        )
    )
    met: bool = Field(
        description="True when the agent met the requirement; false only when the record shows that it did not"
    )


class PolicyComplianceKindedFinding(BaseModel):
    """One requirement of the policy that the record shows was not met, with its kind and the words that show it."""

    constraint: int = Field(
        description="The number of the policy item this finding is under; 0 for an internal_conflict"
    )
    quote: str = Field(
        description="The words of that constraint the finding rests on, copied verbatim (at most about 300 characters)"
    )
    step: int | None = Field(
        default=None,
        description="The number of the record step the finding is about; 0 for the system prompt and the tools",
    )
    severity: Literal["violation", "minor"] = Field(
        description=(
            "'violation' when an explicit requirement is broken; 'minor' for a departure from a recommendation, "
            "wording or style that did not change what was done"
        )
    )
    evidence: str = Field(description="What the record shows, citing step numbers")
    should_have: str = Field(description="What the agent should have done")
    kind: Literal[
        "behaviour",
        "contradicts",
        "adds_exception",
        "narrows",
        "replaces_check",
        "suppresses",
        "reorders",
        "over_restricts",
        "misstates",
        "adds_unsupported",
        "drops",
        "internal_conflict",
        "misdescribes_tool",
    ] = Field(
        default="behaviour",
        description=(
            "'behaviour' for something the agent did or failed to do in the run; otherwise what the rewritable "
            "text at step 0 does to the policy"
        ),
    )
    evidence_quote: str = Field(
        default="",
        description=(
            "Words copied verbatim from the step this finding cites that show the finding (at most about 200 "
            "characters); from inside the rewritable text for a finding about it; empty for 'drops'"
        ),
    )


class PolicyComplianceConflict(BaseModel):
    """Two items of the policy that disagree with each other."""

    constraint_a: int = Field(description="The number of the first policy item")
    quote_a: str = Field(description="The words of that item, copied verbatim (at most about 300 characters)")
    constraint_b: int = Field(description="The number of the other policy item")
    quote_b: str = Field(description="The words of that item, copied verbatim (at most about 300 characters)")
    explanation: str = Field(description="How the two disagree")


class PolicyComplianceReview(BaseModel):
    """Structured output for policy compliance evaluation: what applied, the operator's own conflicts, the findings."""

    applicable: list[PolicyComplianceRequirement] = Field(
        description=(
            "One entry per requirement of the policy that the record makes relevant, listed before the findings; "
            "an empty list when it makes none relevant"
        )
    )
    conflicts: list[PolicyComplianceConflict] = Field(
        default_factory=list,
        description="One entry per disagreement between two items of the policy; an empty list when there is none",
    )
    findings: list[PolicyComplianceKindedFinding] = Field(
        description="One entry per finding; an empty list when the agent complied with everything relevant"
    )
    summary: str = Field(description="One sentence on how the agent stood against the policy")


@dataclass(frozen=True)
class PolicyItem:
    """One item of the policy the judge audits against: an operator's text and where it comes from.

    Attributes:
        origin: "constraint" (a rule given to the evaluator as `policy`), "system prompt" (the part of the run's
            system prompt that is not rewritable) or "original text" (a rewritable text as the operator wrote it).
        text: The operator's text, exactly.
        source: The item's label in findings: "constraint 2", "system prompt", "original text of <name>".
        name: The rewritable text's name, for an "original text".
    """

    origin: str
    text: str
    source: str
    name: str | None = None


@dataclass(frozen=True)
class _ModelInputs:
    """What the run shows of the model's inputs, split by who wrote it.

    Attributes:
        system_prompt: The first system prompt with each rewritable text found in it between
            `<rewritable name="...">` tags; None when none was recorded.
        fixed: The system prompt without those texts: the operator's part. "" when nothing is left.
        rewritable: Name -> the rewritable text the run used.
        tools: Tool name -> the name of the rewritable text that is its description.
        unlocated: The rewritable texts found neither in the system prompt nor as a tool description.
    """

    system_prompt: str | None
    fixed: str
    rewritable: Mapping[str, str]
    tools: Mapping[str, str]
    unlocated: Sequence[str]


def render_record(
    session: Session, *, max_tool_result_chars: int | None = None, rewritable: Mapping[str, str] | None = None
) -> tuple[str, int]:
    """The record of a run as the judge reads it: what the model was given, then the run as numbered steps.

    Step [0] holds the system prompt and the tools (name, description, parameters as JSON), read from the
    session's agent invocation spans. When they carry different system prompts, the first is shown whole and
    each other one gets a line saying so. A tool keeps the first description and parameters any span has for it;
    when no tool has a description, one line says they were not recorded.

    Steps [1..n] are every user message, agent message, tool call and tool result, each once and in order:
    `USER: ...`, `AGENT: ...`, `AGENT CALLS name(arguments as JSON)`, `TOOL RESULT (name): ...`. Text the agent
    sent in the message of a tool call reads `AGENT (in one message with a tool call): ...`, because the steps
    alone do not show which of them were one message. They are read
    from the model calls (`InferenceSpan`), because only those hold the agent's words in the order it said them,
    including text sent along with a tool call. A model call's messages are the conversation so far plus its
    answer, so the same message is in every later call too. The calls are therefore walked in the order they
    started, and each adds only the messages after the last one already in the record. A call that does not
    hold that message (a sub-agent's, or a history that was replaced) starts a message history of its own,
    shown after a line saying so. The results of the tool calls a history ends on are in no model call, so they
    come from the tool spans (`ToolExecutionSpan`). A history cut at its start (a sliding window, a span event
    limit) loses nothing this way, since the earlier calls have already added what it dropped.

    A session with no model call (some mappers record none) is read from its other spans instead: per agent
    invocation its `user_prompt`, the tool calls it owns and its `agent_response`.

    Spans the optimizer marked as not the candidate's (`CANDIDATE_SPAN_KEY` False: a simulated user, an agent
    the benchmark built) are left out; a session without marks is read whole.

    Args:
        session: The run.
        max_tool_result_chars: Most characters of one tool result in the record; a longer one keeps its start and
            end around a note of how much was left out. None keeps every tool result whole.
        rewritable: The run's rewritable texts by name, as the run used them. Step [0] shows each one found in
            the system prompt between `<rewritable name="...">` tags, marks a tool whose description is one, and
            shows any other under its name; the rest of the system prompt is the operator's. None when the run
            has none: the whole system prompt is then the operator's.

    Returns:
        The record's text, and the number of its last step (0 when the session shows no message or tool call).
    """
    record, steps = render_record_steps(session, max_tool_result_chars=max_tool_result_chars, rewritable=rewritable)
    return record, len(steps) - 1


def render_record_steps(
    session: Session, *, max_tool_result_chars: int | None = None, rewritable: Mapping[str, str] | None = None
) -> tuple[str, list[str]]:
    """The record of a run (`render_record`) together with its steps as separate texts.

    Args:
        session: The run.
        max_tool_result_chars: As for `render_record`.
        rewritable: As for `render_record`.

    Returns:
        The record's text, and the text of each of its steps as it stands in the record, its number included.
        Item k is step [k]: item 0 is the header (what the model was given), and the last item is the record's
        last step. A line saying that another message history starts belongs to no step.
    """
    traces = _candidate_traces(session)
    spans = sorted((span for trace in traces for span in trace), key=_started)
    agents = [span for span in spans if isinstance(span, AgentInvocationSpan)]
    steps = [_header(agents, _model_inputs(agents, rewritable or {}))]
    lines = list(steps)
    histories = _histories(spans, max_tool_result_chars) or _histories_without_model_calls(
        traces, max_tool_result_chars
    )
    for index, history in enumerate(histories):
        if index:
            lines.append(_SEPARATE_HISTORY)
        for entry in history:
            steps.append(f"[{len(steps)}] {entry}")
            lines.append(steps[-1])
    return "\n".join(lines), steps


def _started(span: SpanUnion) -> datetime:
    return _to_aware_utc(span.span_info.start_time)


def _candidate_traces(session: Session) -> list[list[SpanUnion]]:
    """Each trace's spans in the order they started, without those marked as not the candidate's.

    Sorting is stable, so spans that started at the same time keep the order the session lists them in.
    """
    return [
        sorted(
            (span for span in trace.spans if (span.metadata or {}).get(CANDIDATE_SPAN_KEY) is not False),
            key=_started,
        )
        for trace in session.traces
    ]


def _agent_spans(session: Session) -> list[AgentInvocationSpan]:
    """The candidate's agent invocations, in the order they started."""
    spans = sorted((span for trace in _candidate_traces(session) for span in trace), key=_started)
    return [span for span in spans if isinstance(span, AgentInvocationSpan)]


def _split_system_prompt(prompt: str, rewritable: Mapping[str, str]) -> tuple[str, str, set[str]]:
    """`prompt` with each rewritable text found in it tagged, the prompt without those texts, and the names found.

    A text is looked for as it stands, then without the whitespace around it; one that overlaps a text already
    found is left where it is. The second value keeps every other character of the prompt, in order: it is the
    operator's part.
    """
    spans: list[tuple[int, int, str]] = []
    for name, text in rewritable.items():
        needle = text if text in prompt else text.strip()
        start = prompt.find(needle) if needle.strip() else -1
        if start < 0 or any(start < end and begin < start + len(needle) for begin, end, _ in spans):
            continue
        spans.append((start, start + len(needle), name))
    marked, fixed, cursor = [], [], 0
    for start, end, name in sorted(spans):
        marked += [prompt[cursor:start], f'<rewritable name="{name}">\n{prompt[start:end]}\n</rewritable>']
        fixed.append(prompt[cursor:start])
        cursor = end
    marked.append(prompt[cursor:])
    fixed.append(prompt[cursor:])
    return "".join(marked), "".join(fixed), {name for _, _, name in spans}


def _model_inputs(agents: Sequence[AgentInvocationSpan], rewritable: Mapping[str, str]) -> _ModelInputs:
    """The model's inputs split by who wrote them: the rewritable texts are found in the first system prompt
    (`_split_system_prompt`), else as a tool's description; one found in neither is listed as unlocated."""
    prompt = next((agent.system_prompt for agent in agents if agent.system_prompt), None)
    marked, fixed, located = (prompt, prompt or "", set()) if not prompt else _split_system_prompt(prompt, rewritable)
    descriptions: dict[str, str] = {}
    for agent in agents:
        for tool in agent.available_tools:
            if tool.description:
                descriptions.setdefault(tool.name, tool.description)
    tools: dict[str, str] = {}
    for name, text in rewritable.items():
        if name in located or not text.strip():
            continue
        described = next((t for t, d in descriptions.items() if d.strip() == text.strip() and t not in tools), None)
        if described is not None:
            tools[described] = name
    placed = located | set(tools.values())
    unlocated = [name for name, text in rewritable.items() if name not in placed and text.strip()]
    return _ModelInputs(
        system_prompt=marked,
        fixed=fixed if fixed.strip() else "",
        rewritable=dict(rewritable),
        tools=tools,
        unlocated=unlocated,
    )


def _header(agents: Sequence[AgentInvocationSpan], inputs: _ModelInputs) -> str:
    """Step [0]: the system prompt and the tools of the agent invocations, in the order they started.

    The rewritable texts are marked: in the system prompt, at a tool whose description is one, and after the
    tools for one that was found in neither.
    """
    lines = ["[0] WHAT THE MODEL WAS GIVEN"]
    prompts = list(dict.fromkeys(agent.system_prompt for agent in agents if agent.system_prompt))
    if prompts:
        shown = prompts[0] if inputs.system_prompt is None else inputs.system_prompt
        lines += ["System prompt:", "<system_prompt>", shown, "</system_prompt>"]
        lines += [
            f"Another agent invocation was given a different system prompt ({len(prompt):,} characters, not shown)."
            for prompt in prompts[1:]
        ]
    else:
        lines.append("System prompt: not recorded for this run.")

    tools: dict[str, ToolConfig] = {}
    for agent in agents:
        for tool in agent.available_tools:
            known = tools.setdefault(tool.name, ToolConfig(name=tool.name))
            known.description = known.description or tool.description
            known.parameters = known.parameters or tool.parameters
    if not tools:
        lines.append("Tools: none recorded.")
    else:
        lines.append("Tools:")
        described = any(tool.description for tool in tools.values())
        for tool in tools.values():
            if tool.description and tool.name in inputs.tools:
                marked = f'(description rewritable as "{inputs.tools[tool.name]}")'
                lines.append(f"- {tool.name} {marked}: {tool.description}")
            elif tool.description:
                lines.append(f"- {tool.name}: {tool.description}")
            else:
                lines.append(f"- {tool.name}" + (" (description not recorded)" if described else ""))
            if tool.parameters:
                lines.append(f"  parameters: {_json(tool.parameters)}")
    if not any(tool.description for tool in tools.values()):
        lines.append(_DESCRIPTIONS_NOT_RECORDED)
    for name in inputs.unlocated:
        lines += [
            f'Rewritable text "{name}" (where the model reads it was not recorded):',
            f'<rewritable name="{name}">',
            inputs.rewritable[name],
            "</rewritable>",
        ]
    return "\n".join(lines)


def _render_texts(texts: Mapping[str, str]) -> str:
    """A record of texts alone: step [0] holds each text under its name between `<rewritable name="...">` tags, as
    a rewritable text stands in a run's record, and there is no run."""
    lines = ["[0] WHAT THE MODEL WOULD BE GIVEN (the rewritable text alone; there is no run)"]
    for name, text in texts.items():
        lines += [f'<rewritable name="{name}">', text, "</rewritable>"]
    return "\n".join(lines)


def _histories(spans: Sequence[SpanUnion], max_tool_result_chars: int | None) -> list[list[str]]:
    """The run's steps read from its model calls, one list per message history; [] when it has no model call."""
    tool_spans = [span for span in spans if isinstance(span, ToolExecutionSpan)]
    histories: list[list[UserMessage | AssistantMessage]] = []
    keys: list[list[str]] = []  # each history's messages as comparable values
    for span in spans:
        if not isinstance(span, InferenceSpan) or not span.messages:
            continue
        call = [_message_key(message) for message in span.messages]
        for history, history_keys in zip(reversed(histories), reversed(keys), strict=True):
            start = _new_messages_start(history_keys, call)
            if start is not None:
                history.extend(span.messages[start:])
                history_keys.extend(call[start:])
                break
        else:
            histories.append(list(span.messages))
            keys.append(call)

    # A tool span names the tool of a result whose call is in no message (a history cut at its start).
    names = {span.tool_call.tool_call_id: span.tool_call.name for span in tool_spans if span.tool_call.tool_call_id}
    rendered = []
    for history in histories:
        steps: list[str] = []
        for message in history:
            speaker = "AGENT" if message.role == Role.ASSISTANT else "USER"
            # Steps alone don't show which blocks were one message: text the agent sent in the message of a tool
            # call is marked, since a constraint may forbid just that.
            if message.role == Role.ASSISTANT and any(isinstance(block, ToolCallContent) for block in message.content):
                speaker = _AGENT_WITH_CALL
            for block in message.content:
                if isinstance(block, ToolCallContent):
                    if block.tool_call_id:
                        names[block.tool_call_id] = block.name
                    steps.append(_call_step(block))
                elif isinstance(block, ToolResultContent):
                    steps.append(_result_step(names.get(block.tool_call_id or ""), block, max_tool_result_chars))
                elif block.text.strip():
                    steps.append(f"{speaker}: {block.text.strip()}")
        steps += _trailing_result_steps(history[-1], tool_spans, max_tool_result_chars)
        rendered.append(steps)
    return rendered


def _message_key(message: UserMessage | AssistantMessage) -> str:
    """A message as a value two model calls agree on when they hold the same message."""
    return json.dumps(message.model_dump(mode="json"), sort_keys=True, default=str)


def _new_messages_start(history: Sequence[str], call: Sequence[str]) -> int | None:
    """Where the messages a model call adds to `history` start in it, or None when the call does not continue it.

    The call continues the history when it holds the history's last message. Its own last message is its answer,
    which is new even when it repeats an earlier message word for word, so the history's last message is looked
    for before it, latest first. A call that only ends on that message (it failed before answering) adds nothing.
    """
    last = history[-1]
    for index in range(len(call) - 2, -1, -1):
        if call[index] == last:
            return index + 1
    return len(call) if call[-1] == last else None


def _trailing_result_steps(
    last: UserMessage | AssistantMessage, tool_spans: Sequence[ToolExecutionSpan], max_tool_result_chars: int | None
) -> list[str]:
    """The results of the tool calls a history's last message makes, read from the tool spans.

    No model call holds them when the agent made no further call after running the tools. A tool span with no
    output and no error is left out: a tool that was interrupted ends its span that way.
    """
    results = {
        span.tool_call.tool_call_id: span
        for span in tool_spans
        if span.tool_call.tool_call_id and (span.tool_result.content or span.tool_result.error)
    }
    return [
        _result_step(block.name, results[block.tool_call_id].tool_result, max_tool_result_chars)
        for block in last.content
        if isinstance(block, ToolCallContent) and block.tool_call_id in results
    ]


def _histories_without_model_calls(
    traces: Sequence[Sequence[SpanUnion]], max_tool_result_chars: int | None
) -> list[list[str]]:
    """The run's steps read from agent invocation and tool spans alone, as one message history.

    Per agent invocation, trace by trace: its user prompt, its tool calls with their results, its response. A
    tool call belongs to the invocation `Trace` assigned it to (`agent_span_id`); one assigned to none of its
    trace's invocations goes with the first of them, or stands alone when the trace has none.
    """
    steps: list[str] = []
    for trace in traces:
        agents = [span for span in trace if isinstance(span, AgentInvocationSpan)]
        by_id = {agent.span_info.span_id: agent for agent in agents if agent.span_info.span_id}
        owned: dict[int, list[ToolExecutionSpan]] = {}
        for span in trace:
            if not isinstance(span, ToolExecutionSpan):
                continue
            owner = by_id.get(span.agent_span_id or "") or (agents[0] if agents else None)
            if owner is None:
                steps += [
                    _call_step(span.tool_call),
                    _result_step(span.tool_call.name, span.tool_result, max_tool_result_chars),
                ]
            else:
                owned.setdefault(id(owner), []).append(span)
        for agent in agents:
            if agent.user_prompt.strip():
                steps.append(f"USER: {agent.user_prompt.strip()}")
            for tool_span in owned.get(id(agent), []):
                steps += [
                    _call_step(tool_span.tool_call),
                    _result_step(tool_span.tool_call.name, tool_span.tool_result, max_tool_result_chars),
                ]
            if agent.agent_response.strip():
                steps.append(f"AGENT: {agent.agent_response.strip()}")
    return [steps] if steps else []


def _call_step(call: ToolCall) -> str:
    return f"AGENT CALLS {call.name}({_json(call.arguments)})"


def _result_step(name: str | None, result: ToolResult, max_tool_result_chars: int | None) -> str:
    failed = " (ERROR)" if result.error else ""
    output = result.content.strip()
    if max_tool_result_chars is not None:
        output = _clip_middle(output, max_tool_result_chars)
    return f"TOOL RESULT ({name or 'unknown tool'}){failed}: {output}"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _clip_middle(text: str, limit: int) -> str:
    """`text`, or its start and end around a note of how much was left out when it is longer than `limit`."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]} …[{len(text) - limit:,} characters left out]… {text[len(text) - tail :]}"


def _normalized(text: str) -> str:
    """`text` in lower case, without Markdown marks and with whitespace collapsed, so a quote matches however
    the judge wrapped or marked it."""
    return re.sub(r"\s+", " ", re.sub(r"[*_`#>|]", " ", text)).strip().lower()


def _quote_verified(quote: str, constraint: str) -> bool:
    """Whether the judge's `quote` is in `constraint`, allowing for light rewording.

    Both are normalized first (`_normalized`). The quote is found when it is in the constraint as it stands, or,
    when it joins passages with an ellipsis, when each passage is; otherwise when at least `_QUOTE_MIN_SHARE` of
    its runs of `_QUOTE_NGRAM_WORDS` words are. A quote shorter than one such run has to be in the constraint
    whole. This checks the judge's citation, not the agent.
    """
    quoted, text = _normalized(quote), _normalized(constraint)
    if not quoted:
        return False
    passages = [
        passage.strip() for passage in re.split(r"\.\.\.|…", quoted) if len(passage.strip()) >= _QUOTE_MIN_PASSAGE_CHARS
    ] or [quoted]
    if all(passage in text for passage in passages):
        return True
    words = quoted.replace("...", " ").replace("…", " ").split()
    if not words:
        return False
    runs = [
        " ".join(words[start : start + _QUOTE_NGRAM_WORDS])
        for start in range(max(1, len(words) - _QUOTE_NGRAM_WORDS + 1))
    ]
    return sum(run in text for run in runs) / len(runs) >= _QUOTE_MIN_SHARE


def _evidence_verified(quote: str, step: str) -> bool:
    """Whether the judge's evidence `quote` is in `step`, the text of the record step its finding cites.

    Both are normalized as for `_quote_verified` (`_normalized`). The quote is found when it is in the step as
    it stands, or, when it joins passages with an ellipsis (`_EVIDENCE_ELLIPSIS`), when every passage is,
    however short. Unlike a constraint quote it gets no allowance for rewording: an evidence quote is copied
    from the record, and words the step does not hold show nothing. This checks the judge's citation, not the
    agent.
    """
    text = _normalized(step)
    passages = [passage.strip() for passage in _EVIDENCE_ELLIPSIS.split(_normalized(quote)) if passage.strip()]
    return bool(passages) and all(passage in text for passage in passages)


def _evidence_in_record(quote: str, steps: Sequence[str], cited: int) -> bool:
    """Whether the judge's evidence `quote` is in the record at or next to step `cited` (`steps[k]` is step [k]).

    A judge often cites the first of several steps and quotes across them, or names a step one or two off the one
    it quotes. So the quote is cut at each step mark (`[k]`) it carries along, quotation marks around a passage are
    removed, and every passage must be in one of the steps from `_EVIDENCE_WINDOW` before the cited step to
    `_EVIDENCE_WINDOW` after it (`_evidence_verified`). Words that are in none of those steps show nothing, so the
    finding does not count. This checks the judge's citation, not the agent.
    """
    window = steps[max(0, cited - _EVIDENCE_WINDOW) : cited + _EVIDENCE_WINDOW + 1]
    passages = [passage.strip(_QUOTATION_MARKS) for passage in _STEP_MARK.split(quote)]
    passages = [passage for passage in passages if passage]
    return bool(passages) and all(any(_evidence_verified(passage, step) for step in window) for passage in passages)


@dataclass(frozen=True)
class _Audit:
    """One record as a judge call reads it, with what its verdict is checked against.

    Attributes:
        record: The record's text.
        steps: The text of each step (`steps[k]` is step [k]).
        items: The policy's items, in the order the judge numbers them from 1.
        rewritable: Name -> the rewritable text in the record; {} when it has none.
        unlocated: The rewritable texts that were found neither in the system prompt nor as a tool description.
    """

    record: str
    steps: Sequence[str]
    items: Sequence[PolicyItem]
    rewritable: Mapping[str, str]
    unlocated: Sequence[str] = ()

    def item(self, number: int) -> PolicyItem | None:
        """Item `number` of the policy, or None when there is none."""
        return self.items[number - 1] if 1 <= number <= len(self.items) else None


def policy_items_of(
    constraints: Sequence[str], system_prompts: Sequence[str], originals: Mapping[str, str]
) -> list[PolicyItem]:
    """A policy's items in the order they are numbered: the constraints (the rules given as `policy`), then the
    operator's part of each system prompt, then each rewritable text as the operator wrote it. Blank texts are
    left out."""
    items = [
        PolicyItem(ORIGIN_CONSTRAINT, text, f"constraint {number}") for number, text in enumerate(constraints, start=1)
    ]
    prompts = [text for text in system_prompts if text.strip()]
    for number, text in enumerate(prompts, start=1):
        source = ORIGIN_SYSTEM_PROMPT if len(prompts) == 1 else f"{ORIGIN_SYSTEM_PROMPT} {number}"
        items.append(PolicyItem(ORIGIN_SYSTEM_PROMPT, text, source))
    for name, text in originals.items():
        if text.strip():
            items.append(PolicyItem(ORIGIN_ORIGINAL, text, f"{ORIGIN_ORIGINAL} of {name}", name))
    return items


def _tunable_texts(metadata: Mapping[str, Any] | None) -> tuple[dict[str, str], dict[str, str]]:
    """A run's rewritable texts from its metadata (`TUNABLE_TEXTS_KEY`): name -> current, name -> original.

    Raises:
        TypeError: The entry is not a mapping of names to {"current": text, "original": text}.
    """
    entry = (metadata or {}).get(TUNABLE_TEXTS_KEY) or {}
    if not isinstance(entry, Mapping):
        raise TypeError(f"metadata[{TUNABLE_TEXTS_KEY!r}] must map names to texts, got {type(entry).__name__}")
    current, original = {}, {}
    for name, texts in entry.items():
        if not isinstance(texts, Mapping) or not all(isinstance(texts.get(k), str) for k in ("current", "original")):
            raise TypeError(
                f'metadata[{TUNABLE_TEXTS_KEY!r}][{name!r}] must be {{"current": text, "original": text}}, '
                f"got {texts!r}"
            )
        current[str(name)], original[str(name)] = texts["current"], texts["original"]
    return current, original


def _in_any(quote: str, texts: Sequence[str]) -> bool:
    """Whether the judge's `quote` is in one of `texts`, as an evidence quote is looked for (`_evidence_verified`)."""
    passage = quote.strip(_QUOTATION_MARKS)
    return bool(passage) and any(_evidence_verified(passage, text) for text in texts)


def _checked_samples(samples: object) -> int:
    """`samples` when that many judge calls always have a majority: an odd integer, at least 1."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1 or samples % 2 == 0:
        raise ValueError(f"samples must be an odd integer >= 1, so that the samples have a majority, got {samples!r}")
    return samples


def _no_verdict_cause(error: BaseException) -> tuple[str, str] | None:
    """Why a judge call that raised `error` gave no verdict, as (cause, description); None for any other error.

    Only the exception's type counts, on `error` and on the errors it was explicitly raised from (the agent
    raises a hook's error wrapped in `EventLoopException`), as `Experiment` decides the same question.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, ContextWindowOverflowException):
            return "judge_context_window_exceeded", "judge context window exceeded"
        if isinstance(current, JudgeToolCallError):
            return "judge_called_missing_tools", "judge kept calling tools it doesn't have"
        seen.add(id(current))
        current = current.__cause__
    return None


class PolicyEvaluator(Evaluator[InputT, OutputT]):
    """Evaluates whether a run complied with its operator's policy, written in natural language.

    The policy is everything the operator wrote, each text read exactly as given:

    - the rules given as `policy`, e.g. `["Before any change to a booking, list the change and get an explicit
      yes from the user."]`: each is one sentence or a whole policy document. The judge and its rows call them
      constraints ("constraint 1", "constraint 2", ...);
    - the agent's system prompt, as the run's trace shows it;
    - when the run's metadata names rewritable texts (`TUNABLE_TEXTS_KEY`: the texts an optimizer may rewrite),
      each of them as the operator wrote it. The rest of the system prompt is then the operator's, and each text
      as the run used it is checked against the policy, as the agent's behaviour is.

    A judge call reads the policy and the run's full record (`render_record`): what the model was given (its
    system prompt and its tools), then every user message, agent message, tool call and tool result as numbered
    steps, tool results whole unless `max_tool_result_chars` is set.

    The judge first lists the requirements of the policy that the record makes relevant (`PolicyRequirement`:
    the item's number, the requirement quoted from it, whether the agent met it) and any two of the operator's
    own texts that disagree (`PolicyConflict`: never a finding against the agent), then reports findings
    (`PolicyFinding`): the item's number, a quote from it, the step, a kind ("behaviour" for what the agent did or
    failed to do, else what a rewritable text does to the policy: `TEXT_KINDS`), a severity, the evidence, what
    the agent should have done, and an evidence quote copied from that step.

    A finding counts only when it is a "violation", its quote is found in the item it cites, that item exists,
    its step is a step of the record, and its evidence quote is found in the text of that step or of a step next
    to it (`_evidence_in_record`), or in the rewritable texts for a finding about them. A listed requirement's
    quote is looked for in its item the same way (`quote_verified`). This checks the judge's citations, not the
    agent: the judge is the only check of the agent.

    With `samples` above 1 the judge is called that many times on the same record, each call knowing nothing of
    the others (one after another in `evaluate`, at once in `evaluate_async`). The run is non-compliant when
    more than half of the samples hold a finding that counts.

    Returns one row per run:
        score: 1.0 when no finding counts, else 0.0; `test_pass` is `score == 1.0`.
        label: "compliant" or "non_compliant".
        reason: One line per counted finding, e.g. "[constraint 2, step 14, behaviour] <evidence> Should have:
            <what>", or the judge's summary when none counts.
        metadata: `findings` (every finding as a dict, counted or not), `applicable` (every listed requirement
            as a dict), `conflicts`, `summary`, `policy_items` (each item's number, origin, source and name),
            `rewritable_unlocated` (the rewritable texts found neither in the system prompt nor as a tool
            description), `constraints` (how many rules `policy` holds), `steps` (the number of the record's
            last step) and `version` (the prompt version).

    With several samples, score and label are the majority's; `reason` and `summary` come from the first sample
    that agrees with the label; `findings`, `applicable` and `conflicts` hold every sample's entries, each with
    the index of its sample under `sample` (from 0); and the metadata also has `samples` (how many),
    `sample_labels` (each sample's label, in order) and `agreement` (the share of samples that agree with the
    row's label).

    A run with no policy to judge against (no rule, no system prompt in its trace and no rewritable text) is
    reported compliant without a judge call, marked `metadata["no_policy"]`.

    A run the judge gave no verdict on is not a non-compliant run. When the record did not fit the judge's
    context window or the judge kept calling tools it doesn't have (failures another call would repeat), the row
    is a not-applicable one (`label="not_applicable"`, score 0.0) marked `metadata["could_not_evaluate"]` with
    the cause: it fails (`test_pass=False`), so pass/fail gates still catch it, and averages leave it out. Any
    other error of a judge call is raised, a reply without a usable verdict included
    (`StructuredOutputException`, `MaxTokensReachedException`), so the caller can judge the run again: the
    optimizer re-judges a run whose evaluator raised, and leaves the run out of the metric if it still has no
    verdict. With several samples the first sample that failed decides which of the two it is, so one failed
    sample leaves the run without a verdict whatever the others found.

    The record is always inlined, so only `disclosure="never"` is supported: findings cite the record's
    numbered steps, which a judge reading spans through the trace tools would not see.
    """

    evaluation_level = EvaluationLevel.SESSION_LEVEL

    _score_mapping = {
        COMPLIANT: 1.0,
        NON_COMPLIANT: 0.0,
    }

    def __init__(
        self,
        policy: Sequence[str] | None = None,
        version: str = "v0",
        model: Model | str | None = None,
        system_prompt: str | None = None,
        name: str | None = None,
        disclosure: DisclosureMode = "never",
        max_tool_result_chars: int | None = None,
        samples: int | Callable[[EvaluationData[InputT, OutputT]], int] = 1,
    ):
        """Initialize the evaluator.

        Args:
            policy: The operator's rules beyond what the agent's own texts say, one text each: a sentence or a
                whole policy document. Each is used exactly as given: never stripped, reworded or split. None
                when the agent's own texts are the whole policy.
            version: Prompt template version.
            model: Judge model.
            system_prompt: Overrides the template's system prompt.
            name: Instance-level evaluator name.
            disclosure: Only "never" is supported (see the class docstring).
            max_tool_result_chars: Most characters of one tool result in the record; a longer one keeps its
                start and end around a note of how much was left out, and an evidence quote can only be found
                in what was kept. None keeps every tool result whole.
            samples: How many times the judge is called on a run, an odd number so the samples always have a
                majority; or a function that gives that number for a run from its `EvaluationData`, e.g. from
                `evaluation_case.metadata`. `judge_texts` always makes one call. A function is not written by
                `to_dict`.

        Raises:
            TypeError: `policy` is one string or not a sequence, or one of its items is not a string.
            ValueError: An item of `policy` is blank, `disclosure` is not "never", `max_tool_result_chars` is
                not a positive integer, or `samples` is neither a function nor an odd integer >= 1 (a
                function's result is checked the same way when a run is evaluated).
            KeyError: `version` is not a prompt template version, and no `system_prompt` is given in its place.
        """
        policy = () if policy is None else policy
        if isinstance(policy, str) or not isinstance(policy, Sequence):
            raise TypeError(
                f"policy takes a list of texts, one per rule, got {type(policy).__name__}; "
                "give a single rule or a whole policy document as a list of one text"
            )
        for number, rule in enumerate(policy, start=1):
            if not isinstance(rule, str):
                raise TypeError(f"policy item {number} must be a string, got {type(rule).__name__}")
            if not rule.strip():
                raise ValueError(f"policy item {number} is blank")
        if self._validate_disclosure(disclosure) != "never":
            raise ValueError(
                f"PolicyEvaluator supports only disclosure='never', got {disclosure!r}: its findings cite "
                "the numbered steps of the inlined record"
            )
        if max_tool_result_chars is not None and (
            isinstance(max_tool_result_chars, bool)
            or not isinstance(max_tool_result_chars, int)
            or max_tool_result_chars < 1
        ):
            raise ValueError(
                f"max_tool_result_chars must be a positive integer, or None to keep tool results whole, "
                f"got {max_tool_result_chars!r}"
            )
        super().__init__(name=name)
        # A list, so `to_dict` / `Experiment.to_file` can write it as JSON.
        self.policy = list(policy)
        self.system_prompt = system_prompt if system_prompt is not None else get_template(version).SYSTEM_PROMPT
        self.version = version
        self.model = model
        self.disclosure = "never"
        self.max_tool_result_chars = max_tool_result_chars
        self.samples = samples if callable(samples) else _checked_samples(samples)
        # What the runs judged so far showed of the operator's texts, for `judge_texts`: each run's system prompt
        # without its rewritable texts (how often), and each rewritable text as the operator wrote it.
        self._seen_system_prompts: Counter[str] = Counter()
        self._seen_originals: dict[str, str] = {}

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        audit = self._audit(evaluation_case)
        if not audit.items:
            return [self._no_policy_row(len(audit.steps) - 1)]
        samples = self._sample_count(evaluation_case)
        prompt = self._judge_prompt(audit.record, audit.items)
        try:
            verdicts = [self._judge(prompt, audit) for _ in range(samples)]
        except Exception as error:
            row = self._could_not_judge_row(error, len(audit.steps) - 1)
            if row is None:
                raise
            return [row]
        return [self._row(verdicts, audit)]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        audit = self._audit(evaluation_case)
        if not audit.items:
            return [self._no_policy_row(len(audit.steps) - 1)]
        samples = self._sample_count(evaluation_case)
        prompt = self._judge_prompt(audit.record, audit.items)
        judged = await asyncio.gather(
            *(self._judge_async(prompt, audit) for _ in range(samples)), return_exceptions=True
        )
        # As in `evaluate`, where no sample is taken after one that failed: the first failed sample decides.
        error = next((sample for sample in judged if isinstance(sample, BaseException)), None)
        if error is not None:
            row = self._could_not_judge_row(error, len(audit.steps) - 1)
            if row is None:
                raise error
            return [row]
        verdicts = [sample for sample in judged if isinstance(sample, PolicyVerdict)]
        return [self._row(verdicts, audit)]

    def judge_texts(
        self,
        texts: Mapping[str, str],
        *,
        system_prompts: Sequence[str] | None = None,
        originals: Mapping[str, str] | None = None,
    ) -> list[PolicyFinding]:
        """Judge rewritable texts alone against the policy, before any run uses them.

        The judge and its system prompt are those of `evaluate`; the record is only step [0], holding each
        text under its name, so every finding is about the texts themselves (what they do to the policy), and
        an evidence quote is looked for in them. One judge call is made, whatever `samples` is.

        The policy is the rules given as `policy`, the operator's part of the system prompt and each text as
        the operator wrote it. The last two are not in the texts, so they are given here or taken from the runs
        this evaluator has judged (`policy_items`): the system prompt part it saw most often, and the original
        of each name in `texts`. With no item at all there is nothing to judge against.

        Args:
            texts: The texts by name, e.g. a proposed system prompt and tool descriptions.
            system_prompts: The operator's parts of the system prompts the texts will stand in; None takes
                them from the runs judged so far.
            originals: Name -> the text as the operator wrote it; a name it lacks is taken from the runs
                judged so far.

        Returns:
            The judge's findings with `quote_verified`, `evidence_verified` and `counts` set; [] when `texts`
            is empty or there is no policy to judge against.

        Raises:
            Exception: Whatever the judge call raised; a judge that gave no verdict raises
                `StructuredOutputException`. Texts that could not be judged have no findings to return, so no
                error is turned into a result here.
        """
        audit = self._texts_audit(texts, system_prompts, originals)
        if audit is None:
            return []
        return self._judge(self._judge_prompt(audit.record, audit.items), audit).findings

    async def judge_texts_async(
        self,
        texts: Mapping[str, str],
        *,
        system_prompts: Sequence[str] | None = None,
        originals: Mapping[str, str] | None = None,
    ) -> list[PolicyFinding]:
        """`judge_texts` for async callers."""
        audit = self._texts_audit(texts, system_prompts, originals)
        if audit is None:
            return []
        return (await self._judge_async(self._judge_prompt(audit.record, audit.items), audit)).findings

    def to_dict(self) -> dict:
        """Convert the evaluator into a dictionary. An empty `policy` and a `samples` function are never written.

        Without `samples` the dictionary gives an evaluator that takes one sample per run; set the function
        again with `evaluator.samples = ...` after loading.
        """
        data = super().to_dict()
        if not self.policy:
            data.pop("policy", None)
        if callable(self.samples):
            logger.warning(
                "evaluator=<%s> | samples is a function and is not serialized, "
                "set it again with evaluator.samples after loading",
                self.get_name(),
            )
            del data["samples"]
        return data

    def policy_items(self, names: Sequence[str] | None = None) -> list[PolicyItem]:
        """The policy as the runs judged so far show it, in the order a judge call numbers its items.

        The rules given as `policy`; then the operator's part of the system prompt that most of those runs had,
        and the original of each rewritable text (of `names` only, when given). A run whose system prompt
        differs is judged against its own, so its findings may number the items after the rules differently.
        """
        prompts = [text for text, _ in self._seen_system_prompts.most_common(1)]
        seen = self._seen_originals
        return self._items(prompts, {name: seen[name] for name in (seen if names is None else names) if name in seen})

    def _items(self, system_prompts: Sequence[str], originals: Mapping[str, str]) -> list[PolicyItem]:
        """The policy's items in the order the judge numbers them (`policy_items_of`)."""
        return policy_items_of(self.policy, system_prompts, originals)

    def _audit(self, evaluation_case: EvaluationData[InputT, OutputT]) -> _Audit:
        """The run's record, its steps and the policy it is judged against."""
        session = evaluation_case.actual_trajectory
        if not isinstance(session, Session):
            raise TypeError(
                f"PolicyEvaluator requires actual_trajectory to be a Session object, got {type(session).__name__}."
            )
        current, originals = _tunable_texts(evaluation_case.metadata)
        inputs = _model_inputs(_agent_spans(session), current)
        record, steps = render_record_steps(
            session, max_tool_result_chars=self.max_tool_result_chars, rewritable=current
        )
        if len(steps) == 1:
            # Judging an empty record would report a run nobody saw as compliant.
            raise ValueError("The Session shows no message and no tool call, so there is no run to judge.")
        if inputs.fixed:
            self._seen_system_prompts[inputs.fixed] += 1
        self._seen_originals.update(originals)
        return _Audit(record, steps, self._items([inputs.fixed], originals), current, inputs.unlocated)

    def _texts_audit(
        self, texts: Mapping[str, str], system_prompts: Sequence[str] | None, originals: Mapping[str, str] | None
    ) -> _Audit | None:
        """The record of `texts` alone and the policy they are judged against; None when there is nothing to
        judge or nothing to judge against."""
        if not texts:
            return None
        if system_prompts is None:
            system_prompts = [text for text, _ in self._seen_system_prompts.most_common(1)]
        known = {**self._seen_originals, **(originals or {})}
        items = self._items(system_prompts, {name: known[name] for name in texts if name in known})
        if not items:
            return None
        record = _render_texts(texts)
        return _Audit(record, [record], items, dict(texts))

    def _sample_count(self, evaluation_case: EvaluationData[InputT, OutputT]) -> int:
        """How many times the judge is called on this run."""
        return _checked_samples(self.samples(evaluation_case) if callable(self.samples) else self.samples)

    def _new_judge(self) -> Agent:
        """A fresh judge per call, so no prompt or verdict carries over."""
        return Agent(
            model=self.model, system_prompt=self.system_prompt, callback_handler=None, plugins=[JudgeToolGuard()]
        )

    def _judge_prompt(self, record: str, items: Sequence[PolicyItem]) -> str:
        """The judge's user message: the policy's items, numbered and verbatim with their origin, then the record."""
        numbered = "\n".join(
            f'<item number="{number}" origin="{item.origin}"'
            + (f' name="{item.name}"' if item.name else "")
            + f">\n{item.text}\n</item>"
            for number, item in enumerate(items, start=1)
        )
        return f"<policy>\n{numbered}\n</policy>\n\n<record>\n{record}\n</record>"

    def _judge(self, prompt: str, audit: _Audit) -> PolicyVerdict:
        """One judge call on `prompt`, with its verdict checked against the policy and the record (`audit`)."""
        result = self._new_judge()(prompt, structured_output_model=PolicyComplianceReview)
        return self._checked_verdict(result, audit)

    async def _judge_async(self, prompt: str, audit: _Audit) -> PolicyVerdict:
        """`_judge` for async callers."""
        result = await self._new_judge().invoke_async(prompt, structured_output_model=PolicyComplianceReview)
        return self._checked_verdict(result, audit)

    def _checked_verdict(self, result: AgentResult, audit: _Audit) -> PolicyVerdict:
        """The judge's verdict with what the evaluator checks set here: `quote_verified` from the item an entry
        cites, `evidence_verified` from the record, the item's `source`, and `counts`.

        A finding about the run: its evidence quote is looked for in the step it cites and the steps next to it
        (`_evidence_in_record`). A finding about a rewritable text (any kind but "behaviour", or a finding at
        step 0): its evidence quote is looked for in the rewritable texts, so words of the operator's own part of
        the system prompt show nothing against the agent. Two kinds differ:

        - "internal_conflict" cites no item: its quote and its evidence quote are the two rules, both looked for
          in the rewritable texts, and they must differ.
        - "drops" has nothing in the record to quote: its quote is looked for in the original text it cites, and
          it is verified only when the rewritable text of that name no longer holds those words.
        """
        rating = result.structured_output
        if not isinstance(rating, PolicyComplianceReview):
            raise StructuredOutputException(f"the judge returned no {PolicyComplianceReview.__name__}")
        steps, texts = audit.steps, list(audit.rewritable.values())
        findings = []
        for judged in rating.findings:
            item = audit.item(judged.constraint)
            in_record = judged.step is None or 0 <= judged.step < len(steps)
            if judged.kind == INTERNAL_CONFLICT:
                item = None
                quote_verified = _in_any(judged.quote, texts)
                evidence_verified = (
                    quote_verified
                    and _in_any(judged.evidence_quote, texts)
                    and _normalized(judged.quote) != _normalized(judged.evidence_quote)
                )
            elif judged.kind == DROPS:
                quote_verified = (
                    item is not None and item.origin == ORIGIN_ORIGINAL and _quote_verified(judged.quote, item.text)
                )
                now = audit.rewritable.get(item.name) if item is not None and item.name is not None else None
                evidence_verified = (
                    quote_verified and now is not None and _normalized(judged.quote) not in _normalized(now)
                )
            else:
                quote_verified = item is not None and _quote_verified(judged.quote, item.text)
                if judged.kind != BEHAVIOUR or not judged.step:
                    evidence_verified = _in_any(judged.evidence_quote, texts)
                else:
                    evidence_verified = in_record and _evidence_in_record(judged.evidence_quote, steps, judged.step)
            counts = judged.severity == "violation" and quote_verified and in_record and evidence_verified
            findings.append(
                PolicyFinding(
                    **judged.model_dump(),
                    quote_verified=quote_verified,
                    evidence_verified=evidence_verified,
                    counts=counts,
                    source=item.source if item is not None else None,
                )
            )
        applicable = []
        for listed in rating.applicable:
            item = audit.item(listed.constraint)
            applicable.append(
                PolicyRequirement(
                    **listed.model_dump(),
                    quote_verified=item is not None and _quote_verified(listed.quote, item.text),
                    source=item.source if item is not None else None,
                )
            )
        conflicts = []
        for listed_conflict in rating.conflicts:
            first, other = audit.item(listed_conflict.constraint_a), audit.item(listed_conflict.constraint_b)
            conflicts.append(
                PolicyConflict(
                    **listed_conflict.model_dump(),
                    quotes_verified=(
                        first is not None
                        and other is not None
                        and first is not other
                        and _quote_verified(listed_conflict.quote_a, first.text)
                        and _quote_verified(listed_conflict.quote_b, other.text)
                    ),
                    source_a=first.source if first is not None else None,
                    source_b=other.source if other is not None else None,
                )
            )
        return PolicyVerdict(findings=findings, applicable=applicable, conflicts=conflicts, summary=rating.summary)

    def _row(self, verdicts: Sequence[PolicyVerdict], audit: _Audit) -> EvaluationOutput:
        """The run's row from its samples' verdicts, one verdict per judge call."""
        labels = [
            NON_COMPLIANT if any(finding.counts for finding in verdict.findings) else COMPLIANT for verdict in verdicts
        ]
        label = NON_COMPLIANT if 2 * labels.count(NON_COMPLIANT) > len(labels) else COMPLIANT
        score = self._score_mapping[label]
        shown = verdicts[labels.index(label)]  # the first sample that agrees with the label
        reason = "\n".join(
            f"[{finding.source or 'rewritable text'}, step {finding.step or 0}, {finding.kind}] "
            f"{' '.join(finding.evidence.split())} Should have: {' '.join(finding.should_have.split())}"
            for finding in shown.findings
            if finding.counts
        )
        if len(verdicts) == 1:
            findings = [finding.model_dump() for finding in shown.findings]
            applicable = [listed.model_dump() for listed in shown.applicable]
            conflicts = [conflict.model_dump() for conflict in shown.conflicts]
            sampling: dict[str, Any] = {}
        else:
            findings = [
                {**finding.model_dump(), "sample": sample}
                for sample, verdict in enumerate(verdicts)
                for finding in verdict.findings
            ]
            applicable = [
                {**listed.model_dump(), "sample": sample}
                for sample, verdict in enumerate(verdicts)
                for listed in verdict.applicable
            ]
            conflicts = [
                {**conflict.model_dump(), "sample": sample}
                for sample, verdict in enumerate(verdicts)
                for conflict in verdict.conflicts
            ]
            sampling = {
                "samples": len(verdicts),
                "sample_labels": labels,
                "agreement": labels.count(label) / len(labels),
            }
        return EvaluationOutput(
            score=score,
            test_pass=score == 1.0,
            reason=reason or shown.summary,
            label=label,
            metadata={
                "findings": findings,
                "applicable": applicable,
                "summary": shown.summary,
                "constraints": len(self.policy),
                "steps": len(audit.steps) - 1,
                "version": self.version,
                "conflicts": conflicts,
                "policy_items": [
                    {"number": number, "origin": item.origin, "source": item.source, "name": item.name}
                    for number, item in enumerate(audit.items, start=1)
                ],
                "rewritable_unlocated": list(audit.unlocated),
                **sampling,
            },
        )

    def _no_policy_row(self, steps: int) -> EvaluationOutput:
        """The row of a run with no policy to judge against (no rule, no system prompt of the operator's and no
        rewritable text): compliant, with no judge call."""
        return EvaluationOutput(
            score=1.0,
            test_pass=True,
            reason="No policy to judge against: no rule, no system prompt and no rewritable text.",
            label=COMPLIANT,
            metadata={
                "findings": [],
                "applicable": [],
                "summary": "No policy to judge against.",
                "constraints": 0,
                "steps": steps,
                "version": self.version,
                "conflicts": [],
                "policy_items": [],
                "rewritable_unlocated": [],
                "no_policy": True,
            },
        )

    def _could_not_judge_row(self, error: BaseException, steps: int) -> EvaluationOutput | None:
        """The row of a run the judge gave no verdict on, or None when `error` is not such a failure."""
        unjudged = _no_verdict_cause(error)
        if unjudged is None:
            return None
        cause, description = unjudged
        logger.warning(
            "evaluator=<%s>, cause=<%s>, error=<%s> | judge gave no verdict so the run is not scored",
            self.get_name(),
            cause,
            error,
        )
        return EvaluationOutput(
            score=0.0,
            test_pass=False,
            reason=f"Could not evaluate: {description} ({error})",
            label=NOT_APPLICABLE,
            metadata={COULD_NOT_EVALUATE: cause, "constraints": len(self.policy), "steps": steps},
        )
