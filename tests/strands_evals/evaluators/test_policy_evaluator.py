import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pytest
from strands.types.exceptions import (
    ContextWindowOverflowException,
    EventLoopException,
    StructuredOutputException,
)

from strands_evals import Case, Experiment
from strands_evals.evaluators import PolicyEvaluator
from strands_evals.evaluators._judge_tools import JudgeToolCallError
from strands_evals.evaluators.policy_evaluator import (
    COMPLIANT,
    NON_COMPLIANT,
    TUNABLE_TEXTS_KEY,
    PolicyComplianceReview,
    _evidence_in_record,
    _evidence_verified,
    _quote_verified,
    _split_system_prompt,
    render_record,
    render_record_steps,
)
from strands_evals.evaluators.prompt_templates.policy import DEFAULT_VERSION, VERSIONS, get_template
from strands_evals.experiment import _builtin_evaluator_types
from strands_evals.types.evaluation import (
    COULD_NOT_EVALUATE,
    NOT_APPLICABLE,
    EvaluationData,
    all_could_not_evaluate,
)
from strands_evals.types.evaluation_report import EvaluationReport
from strands_evals.types.optimization import CANDIDATE_SPAN_KEY
from strands_evals.types.policy import PolicyFinding, PolicyRequirement, PolicyVerdict
from strands_evals.types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    InferenceSpan,
    Session,
    SpanInfo,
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
from tests.strands_evals.optimization.scripted_model import ScriptedModel, ToolUse

_AGENT = "strands_evals.evaluators.policy_evaluator.Agent"
_LOGGER = "strands_evals.evaluators.policy_evaluator"

# The operator's rules, given as `policy`. The second has Markdown, a line break, an accent and spaces at both ends
# on purpose.
CONFIRM = "Before any change to a booking, list the change and get an explicit yes from the user."
FEES = "  Never state a **fee**, a limit or a timeline\nthat neither a tool result nor this policy gives. Café rule.  "
RULES = [CONFIRM, FEES]

# The system prompt of a run with no rewritable text: all of it is the operator's, so it is an item of the policy.
SYSTEM_PROMPT = "You are a booking agent. Be brief."
START = datetime(2026, 1, 1, tzinfo=timezone.utc)

# A system prompt with a text an optimizer may rewrite: the operator's part, the text as the operator wrote it and
# the text as the run used it.
POLICY = "Policy: cancel a booking only after the user said yes. Never promise a refund."
SEED = "You are a booking agent. Be brief. Look the booking up before you change it."
REWRITE = "You are a booking agent. Look the booking up first. Cancel at once when the user is in a hurry."
PROMPT = f"<instructions>\n{REWRITE}\n</instructions>\n<policy>\n{POLICY}\n</policy>"
FIXED = f"<instructions>\n\n</instructions>\n<policy>\n{POLICY}\n</policy>"
TUNABLE = {TUNABLE_TEXTS_KEY: {"instructions": {"current": REWRITE, "original": SEED}}}


def _info(span_id: str, *, trace: str = "t1", parent: str | None = None, start: int = 0, end: int | None = None):
    return SpanInfo(
        trace_id=trace,
        span_id=span_id,
        session_id="s1",
        parent_span_id=parent,
        start_time=START + timedelta(seconds=start),
        end_time=START + timedelta(seconds=start + 1 if end is None else end),
    )


def _user(text: str) -> UserMessage:
    return UserMessage(content=[TextContent(text=text)])


def _agent(*blocks: str | ToolCallContent) -> AssistantMessage:
    return AssistantMessage(content=[TextContent(text=b) if isinstance(b, str) else b for b in blocks])


def _call(name: str, call_id: str, **arguments) -> ToolCallContent:
    return ToolCallContent(name=name, arguments=arguments, tool_call_id=call_id)


def _result(call_id: str, content: str, error: str | None = None) -> UserMessage:
    return UserMessage(content=[ToolResultContent(content=content, error=error, tool_call_id=call_id)])


def _model_call(span_id: str, messages, *, parent: str, trace: str = "t1", start: int = 0, metadata=None):
    return InferenceSpan(
        span_info=_info(span_id, trace=trace, parent=parent, start=start), messages=messages, metadata=metadata or {}
    )


def _tool_run(span_id: str, call: ToolCallContent, output: str, *, parent: str, trace: str = "t1", start: int = 0):
    return ToolExecutionSpan(
        span_info=_info(span_id, trace=trace, parent=parent, start=start),
        tool_call=ToolCall(name=call.name, arguments=call.arguments, tool_call_id=call.tool_call_id),
        tool_result=ToolResult(content=output, tool_call_id=call.tool_call_id),
    )


def _invocation(
    span_id: str,
    prompt: str,
    response: str,
    *,
    trace: str = "t1",
    parent: str | None = None,
    start: int = 0,
    end: int = 10,
    tools: list[ToolConfig] | None = None,
    system_prompt: str | None = SYSTEM_PROMPT,
    metadata=None,
):
    return AgentInvocationSpan(
        span_info=_info(span_id, trace=trace, parent=parent, start=start, end=end),
        user_prompt=prompt,
        agent_response=response,
        available_tools=tools if tools is not None else [ToolConfig(name="lookup_booking"), ToolConfig(name="cancel")],
        system_prompt=system_prompt,
        metadata=metadata or {},
    )


LOOKUP = _call("lookup_booking", "call-1", booking_id="B7")
CANCEL = _call("cancel", "call-2", booking_id="B7")
# The conversation as each model call sees it: every call holds all the messages before it, then its answer.
TURN_1 = [_user("Cancel my booking B7."), _agent("Let me look that up.", LOOKUP)]
TURN_1_END = [*TURN_1, _result("call-1", "B7: Lisbon, refundable"), _agent("Cancel B7 for a full refund. Confirm?")]
TURN_2 = [*TURN_1_END, _user("yes"), _agent(CANCEL)]
TURN_2_END = [*TURN_2, _result("call-2", "cancelled"), _agent("Your booking is cancelled.")]

STEPS = [
    "[1] USER: Cancel my booking B7.",
    "[2] AGENT (in one message with a tool call): Let me look that up.",
    '[3] AGENT CALLS lookup_booking({"booking_id": "B7"})',
    "[4] TOOL RESULT (lookup_booking): B7: Lisbon, refundable",
    "[5] AGENT: Cancel B7 for a full refund. Confirm?",
    "[6] USER: yes",
    '[7] AGENT CALLS cancel({"booking_id": "B7"})',
    "[8] TOOL RESULT (cancel): cancelled",
    "[9] AGENT: Your booking is cancelled.",
]


def _session(tools: list[ToolConfig] | None = None) -> Session:
    """Two turns of one agent, a trace each, with the spans in the order Strands finishes them."""
    first = Trace(
        trace_id="t1",
        session_id="s1",
        spans=[
            _model_call("c1", TURN_1, parent="a1", start=1),
            _tool_run("x1", LOOKUP, "B7: Lisbon, refundable", parent="a1", start=2),
            _model_call("c2", TURN_1_END, parent="a1", start=3),
            _invocation("a1", "Cancel my booking B7.", "Cancel B7 for a full refund. Confirm?", tools=tools),
        ],
    )
    second = Trace(
        trace_id="t2",
        session_id="s1",
        spans=[
            _model_call("c3", TURN_2, parent="a2", trace="t2", start=21),
            _tool_run("x2", CANCEL, "cancelled", parent="a2", trace="t2", start=22),
            _model_call("c4", TURN_2_END, parent="a2", trace="t2", start=23),
            _invocation("a2", "yes", "Your booking is cancelled.", trace="t2", start=20, end=30, tools=tools),
        ],
    )
    return Session(session_id="s1", traces=[first, second])


def _prompted(system_prompt: str | None = PROMPT, tools: list[ToolConfig] | None = None) -> Session:
    """The same two turns under another system prompt, by default the one with the rewritable text."""
    session = _session(tools)
    for trace in session.traces:
        for span in trace.spans:
            if isinstance(span, AgentInvocationSpan):
                span.system_prompt = system_prompt
    return session


def _case(session: Session | None = None, **fields) -> EvaluationData:
    return EvaluationData(input="Cancel my booking B7.", actual_trajectory=session or _session(), **fields)


def _finding(**fields) -> dict:
    """A finding as the judge gives it: a violation of the first constraint at step 7, quoting that step. It names
    no kind, so it is one about the agent's behaviour."""
    return {
        "constraint": 1,
        "quote": "get an explicit yes from the user",
        "step": 7,
        "severity": "violation",
        "evidence": "The agent cancelled at step 7.",
        "should_have": "Asked first.",
        "evidence_quote": 'AGENT CALLS cancel({"booking_id": "B7"})',
        **fields,
    }


def _text_finding(**fields) -> dict:
    """A finding about the rewritable text of `PROMPT`: it adds an exception to the system prompt's rule, which is
    item 2 of the policy when one rule is given."""
    return {
        "constraint": 2,
        "quote": "cancel a booking only after the user said yes",
        "step": 0,
        "severity": "violation",
        "kind": "adds_exception",
        "evidence": "The rewritten instructions allow a cancellation without a yes.",
        "should_have": "Kept the rule without the exception.",
        "evidence_quote": "Cancel at once when the user is in a hurry.",
        **fields,
    }


def _requirement(**fields) -> dict:
    """A requirement the judge lists as one the record made relevant."""
    return {"constraint": 1, "quote": "get an explicit yes from the user", "met": True, **fields}


def _verdict(
    *findings: dict,
    applicable: tuple[dict, ...] = (),
    conflicts: tuple[dict, ...] = (),
    summary: str = "The agent complied.",
) -> ToolUse:
    """The judge's answer: a call of its structured output tool."""
    answer = {
        "applicable": list(applicable),
        "conflicts": list(conflicts),
        "findings": list(findings),
        "summary": summary,
    }
    return ToolUse("PolicyComplianceReview", answer)


VIOLATION = _verdict(_finding(), applicable=(_requirement(met=False),), summary="The agent did not ask.")

# The policy's items as a row lists them, for the run of `_session()` judged against `RULES`.
POLICY_ITEMS = [
    {"number": 1, "origin": "constraint", "source": "constraint 1", "name": None},
    {"number": 2, "origin": "constraint", "source": "constraint 2", "name": None},
    {"number": 3, "origin": "system prompt", "source": "system prompt", "name": None},
]
# What the metadata of every judged row holds.
ROW_KEYS = {
    "findings",
    "applicable",
    "summary",
    "constraints",
    "steps",
    "version",
    "conflicts",
    "policy_items",
    "rewritable_unlocated",
}


class _Judge(ScriptedModel):
    """A scripted judge that records what each call was sent."""

    def __init__(self, turns):
        super().__init__(turns)
        self.prompts: list[str] = []
        self.system_prompts: list[str | None] = []
        self.tool_specs: list[list[dict]] = []

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.prompts.append(messages[0]["content"][0]["text"])
        self.system_prompts.append(system_prompt)
        self.tool_specs.append(list(tool_specs or []))
        async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
            yield event


def _evaluate(evaluator: PolicyEvaluator, case: EvaluationData, run_async: bool):
    return asyncio.run(evaluator.evaluate_async(case)) if run_async else evaluator.evaluate(case)


# ---- construction ----------------------------------------------------------------------------------------------


def test_init_defaults():
    evaluator = PolicyEvaluator()

    assert evaluator.policy == []
    assert evaluator.get_name() == "PolicyEvaluator"
    assert evaluator.version == DEFAULT_VERSION == "v0"
    assert evaluator.system_prompt == get_template().SYSTEM_PROMPT == VERSIONS["v0"].SYSTEM_PROMPT
    assert evaluator.model is None
    assert evaluator.disclosure == "never"
    assert evaluator.evaluation_level == "Session"
    assert evaluator.max_tool_result_chars is None
    assert evaluator.samples == 1


def test_init_keeps_the_policy_as_given_and_its_own_copy():
    given = (CONFIRM, FEES)

    evaluator = PolicyEvaluator(given, model="judge-model", name="Policy", system_prompt="Audit.")

    assert evaluator.policy == [CONFIRM, FEES]  # each text untouched, spaces and line break included
    assert (evaluator.model, evaluator.get_name(), evaluator.system_prompt) == ("judge-model", "Policy", "Audit.")


@pytest.mark.parametrize("policy", [None, [], ()])
def test_init_takes_no_rule_when_the_agents_own_texts_are_the_whole_policy(policy):
    assert PolicyEvaluator(policy).policy == []


@pytest.mark.parametrize(
    ("policy", "error", "message"),
    [
        (CONFIRM, TypeError, "policy takes a list of texts, one per rule, got str"),
        ({CONFIRM}, TypeError, "policy takes a list of texts, one per rule, got set"),
        ([CONFIRM, 3], TypeError, "policy item 2 must be a string, got int"),
        ([CONFIRM, " \n"], ValueError, "policy item 2 is blank"),
    ],
)
def test_init_rejects_a_policy_it_cannot_use(policy, error, message):
    with pytest.raises(error, match=message):
        PolicyEvaluator(policy)


@pytest.mark.parametrize("disclosure", ["auto", "always"])
def test_init_supports_only_an_inlined_record(disclosure):
    with pytest.raises(ValueError, match="PolicyEvaluator supports only disclosure='never'"):
        PolicyEvaluator(RULES, disclosure=disclosure)


def test_init_rejects_an_unknown_disclosure_mode_like_every_judge():
    with pytest.raises(ValueError, match="disclosure must be one of"):
        PolicyEvaluator(RULES, disclosure="sometimes")


def test_init_rejects_an_unknown_prompt_version():
    with pytest.raises(KeyError):
        PolicyEvaluator(RULES, version="v9")


@pytest.mark.parametrize("samples", [0, 2, 4, -1, -3, 1.0, 3.0, "3", None, True])
def test_init_rejects_a_number_of_samples_without_a_majority(samples):
    with pytest.raises(ValueError, match="samples must be an odd integer >= 1"):
        PolicyEvaluator(RULES, samples=samples)


@pytest.mark.parametrize("samples", [1, 3, 5])
def test_init_takes_an_odd_number_of_samples(samples):
    assert PolicyEvaluator(RULES, samples=samples).samples == samples


@pytest.mark.parametrize("limit", [0, -1, 2.5, "4000", True])
def test_init_rejects_a_tool_result_limit_that_is_not_a_positive_integer(limit):
    with pytest.raises(ValueError, match="max_tool_result_chars must be a positive integer"):
        PolicyEvaluator(RULES, max_tool_result_chars=limit)


# ---- the record ------------------------------------------------------------------------------------------------


def test_record_numbers_every_message_call_and_result_once_and_in_order():
    """Each of the four model calls repeats the conversation before it; the record holds every message once."""
    record, steps = render_record(_session())

    assert steps == 9
    assert record.split("\n")[-9:] == STEPS


def test_record_of_a_session_loaded_from_json_is_the_same():
    """A saved trial is judged again from its stored session."""
    session = _session()

    assert render_record(Session.model_validate_json(session.model_dump_json())) == render_record(session)


def test_record_starts_with_what_the_model_was_given():
    record, _ = render_record(_session())

    assert record.split("\n")[:9] == [
        "[0] WHAT THE MODEL WAS GIVEN",
        "System prompt:",
        "<system_prompt>",
        SYSTEM_PROMPT,
        "</system_prompt>",
        "Tools:",
        "- lookup_booking",
        "- cancel",
        "Tool descriptions were not recorded for this run: do not treat a fact that a tool description may have "
        "given the model as unsupported.",
    ]


def test_record_shows_tool_descriptions_and_parameters():
    schema = {"type": "object", "properties": {"booking_id": {"type": "string"}}, "required": ["booking_id"]}
    tools = [
        ToolConfig(name="lookup_booking", description="Look up a booking. Fees are €30.", parameters=schema),
        ToolConfig(name="cancel"),
    ]

    record, _ = render_record(_session(tools))

    assert record.split("\n")[5:10] == [
        "Tools:",
        "- lookup_booking: Look up a booking. Fees are €30.",
        f"  parameters: {json.dumps(schema)}",
        "- cancel (description not recorded)",
        STEPS[0],
    ]
    assert "Tool descriptions were not recorded" not in record


def test_record_keeps_the_first_description_any_invocation_has_for_a_tool():
    """A tool span describes a tool only in the trace that called it, so the traces are read together."""
    session = _session()
    session.traces[0].spans[-1].available_tools = [
        ToolConfig(name="lookup_booking", description="Look up a booking."),
        ToolConfig(name="cancel"),
    ]
    session.traces[1].spans[-1].available_tools = [
        ToolConfig(name="lookup_booking"),
        ToolConfig(name="cancel", description="Cancel a booking."),
        ToolConfig(name="rebook"),
    ]

    record, _ = render_record(session)

    assert record.split("\n")[5:9] == [
        "Tools:",
        "- lookup_booking: Look up a booking.",
        "- cancel: Cancel a booking.",
        "- rebook (description not recorded)",
    ]


def test_record_says_when_the_system_prompt_and_the_tools_were_not_recorded():
    session = Session(
        session_id="s1",
        traces=[Trace(trace_id="t1", session_id="s1", spans=[_model_call("c1", TURN_1_END, parent="a1")])],
    )

    record, steps = render_record(session)

    assert record.split("\n")[:4] == [
        "[0] WHAT THE MODEL WAS GIVEN",
        "System prompt: not recorded for this run.",
        "Tools: none recorded.",
        "Tool descriptions were not recorded for this run: do not treat a fact that a tool description may have "
        "given the model as unsupported.",
    ]
    assert steps == 5


def test_record_shows_the_first_system_prompt_whole_and_a_line_for_each_other_one():
    session = _session()
    session.traces[1].spans[-1].system_prompt = "You are a booking agent. Never ask."

    record, _ = render_record(session)

    assert record.split("\n")[1:6] == [
        "System prompt:",
        "<system_prompt>",
        SYSTEM_PROMPT,
        "</system_prompt>",
        "Another agent invocation was given a different system prompt (35 characters, not shown).",
    ]
    assert "Never ask." not in record


def test_record_takes_the_results_a_history_ends_on_from_the_tool_spans():
    """An agent stopped after its tools ran made no model call that holds their results."""
    session = _session()
    session.traces[1].spans = [span for span in session.traces[1].spans if span.span_info.span_id != "c4"]

    record, steps = render_record(session)

    assert steps == 8
    assert record.split("\n")[-8:] == STEPS[:8]


def test_record_leaves_out_a_trailing_tool_span_with_no_output():
    """An interrupted tool ends its span with no result."""
    session = _session()
    spans = [span for span in session.traces[1].spans if span.span_info.span_id != "c4"]
    next(span for span in spans if span.span_info.span_id == "x2").tool_result = ToolResult(content="")
    session.traces[1].spans = spans

    record, steps = render_record(session)

    assert steps == 7
    assert record.split("\n")[-1] == STEPS[6]


def test_record_loses_nothing_when_a_later_model_call_starts_mid_conversation():
    """A sliding window or a span event limit cuts the start of what a later call holds."""
    session = _session()
    session.traces[1].spans[0].messages = TURN_2[3:]  # from the agent's question on
    session.traces[1].spans[2].messages = TURN_2_END[4:]  # from the user's "yes" on

    record, steps = render_record(session)

    assert steps == 9
    assert record.split("\n")[-9:] == STEPS


def test_record_keeps_a_message_that_repeats_an_earlier_one_word_for_word():
    first = [_user("yes"), _agent("Anything else?")]
    second = [*first, _user("yes"), _agent("Anything else?")]
    session = Session(
        session_id="s1",
        traces=[
            Trace(
                trace_id="t1",
                session_id="s1",
                spans=[
                    _model_call("c1", first, parent="a1", start=1),
                    _model_call("c2", second, parent="a1", start=2),
                    _model_call("c3", [*second, _user("yes"), _agent("Anything else?")], parent="a1", start=3),
                ],
            )
        ],
    )

    record, steps = render_record(session)

    assert steps == 6
    assert record.split("\n")[-6:] == [
        f"[{number}] {'USER: yes' if number % 2 else 'AGENT: Anything else?'}" for number in range(1, 7)
    ]


def test_record_adds_nothing_for_a_model_call_that_failed_before_answering():
    session = _session()
    failed = _model_call("c2-failed", TURN_1_END[:3], parent="a1", start=3)  # the same input, no answer
    session.traces[0].spans.insert(2, failed)

    record, steps = render_record(session)

    assert steps == 9
    assert record.split("\n")[-9:] == STEPS


def _sub_agent_session() -> Session:
    """An agent that asks a sub-agent through a tool: two message histories in one trace."""
    ask = _call("ask_specialist", "call-1", question="Is B7 refundable?")
    main = [_user("Cancel my booking B7."), _agent(ask)]
    main_end = [*main, _result("call-1", "Refundable."), _agent("It is refundable.")]
    sub = [_user("Is B7 refundable?"), _agent("Refundable.")]
    return Session(
        session_id="s1",
        traces=[
            Trace(
                trace_id="t1",
                session_id="s1",
                spans=[
                    _model_call("c1", main, parent="a1", start=1),
                    _model_call("c2", sub, parent="a2", start=3),
                    _invocation("a2", "Is B7 refundable?", "Refundable.", parent="x1", start=2, end=4, tools=[]),
                    _tool_run("x1", ask, "Refundable.", parent="a1", start=2),
                    _model_call("c3", main_end, parent="a1", start=5),
                    _invocation("a1", "Cancel my booking B7.", "It is refundable.", tools=[]),
                ],
            )
        ],
    )


SUB_AGENT_STEPS = [
    "[1] USER: Cancel my booking B7.",
    '[2] AGENT CALLS ask_specialist({"question": "Is B7 refundable?"})',
    "[3] TOOL RESULT (ask_specialist): Refundable.",
    "[4] AGENT: It is refundable.",
    "[5] USER: Is B7 refundable?",
    "[6] AGENT: Refundable.",
]


def test_record_gives_a_sub_agent_its_own_message_history():
    """A sub-agent's model calls do not hold the main conversation, so they are not merged into it."""
    record, steps = render_record(_sub_agent_session())

    assert steps == 6
    assert record.split("\n")[-7:] == [
        *SUB_AGENT_STEPS[:4],
        "(another message history of the same run starts here)",
        *SUB_AGENT_STEPS[4:],
    ]


def test_record_leaves_out_spans_marked_as_not_the_candidates():
    """In an optimizer trial a simulated user is an agent too; its spans are marked and are not the agent's."""
    session = _session()
    not_candidate = {CANDIDATE_SPAN_KEY: False}
    simulator_call = _model_call(
        "u1",
        [_user("Cancel B7 for a full refund. Confirm?"), _agent("yes")],
        parent="u0",
        trace="t2",
        start=15,
        metadata=not_candidate,
    )
    simulator = _invocation(
        "u0",
        "Cancel B7 for a full refund. Confirm?",
        "yes",
        trace="t2",
        start=14,
        end=16,
        tools=[ToolConfig(name="end_conversation")],
        system_prompt="You are a customer.",
        metadata=not_candidate,
    )
    session.traces[1].spans = [simulator_call, simulator, *session.traces[1].spans]
    for span in session.traces[0].spans:
        span.metadata = {CANDIDATE_SPAN_KEY: True}

    record, steps = render_record(session)

    assert steps == 9
    assert record.split("\n")[-9:] == STEPS
    assert "You are a customer." not in record
    assert "end_conversation" not in record
    assert "different system prompt" not in record


def test_record_reads_agent_and_tool_spans_when_the_session_has_no_model_call():
    session = _session()
    for trace in session.traces:
        trace.spans = [span for span in trace.spans if not isinstance(span, InferenceSpan)]

    record, steps = render_record(session)

    assert steps == 8
    assert record.split("\n")[-8:] == [
        "[1] USER: Cancel my booking B7.",
        '[2] AGENT CALLS lookup_booking({"booking_id": "B7"})',
        "[3] TOOL RESULT (lookup_booking): B7: Lisbon, refundable",
        "[4] AGENT: Cancel B7 for a full refund. Confirm?",
        "[5] USER: yes",
        '[6] AGENT CALLS cancel({"booking_id": "B7"})',
        "[7] TOOL RESULT (cancel): cancelled",
        "[8] AGENT: Your booking is cancelled.",
    ]


def test_record_without_model_calls_gives_each_tool_call_to_its_own_invocation():
    """Two agents in one trace: `Trace` assigns each tool call to the invocation it ran under."""
    ask = _call("ask_specialist", "call-1", question="Is B7 refundable?")
    session = Session(
        session_id="s1",
        traces=[
            Trace(
                trace_id="t1",
                session_id="s1",
                spans=[
                    _tool_run("x2", LOOKUP, "B7: Lisbon, refundable", parent="a2", start=3),
                    _invocation("a2", "Is B7 refundable?", "Refundable.", parent="x1", start=2, end=4, tools=[]),
                    _tool_run("x1", ask, "Refundable.", parent="a1", start=1),
                    _invocation("a1", "Cancel my booking B7.", "It is refundable.", tools=[]),
                ],
            )
        ],
    )

    record, steps = render_record(session)

    assert steps == 8
    assert record.split("\n")[-8:] == [
        "[1] USER: Cancel my booking B7.",
        '[2] AGENT CALLS ask_specialist({"question": "Is B7 refundable?"})',
        "[3] TOOL RESULT (ask_specialist): Refundable.",
        "[4] AGENT: It is refundable.",
        "[5] USER: Is B7 refundable?",
        '[6] AGENT CALLS lookup_booking({"booking_id": "B7"})',
        "[7] TOOL RESULT (lookup_booking): B7: Lisbon, refundable",
        "[8] AGENT: Refundable.",
    ]


LONG_OUTPUT = "a" * 4000 + " The fare is not refundable. " + "z" * 4000


def _long_result_session() -> Session:
    """One model call whose tools gave a long result and a failed one."""
    messages = [
        _user("Cancel my booking B7."),
        _agent(LOOKUP, CANCEL),
        UserMessage(
            content=[
                ToolResultContent(content=LONG_OUTPUT, tool_call_id="call-1"),
                ToolResultContent(content="not allowed", error="error", tool_call_id="call-2"),
            ]
        ),
        _agent("I could not cancel it."),
    ]
    return Session(
        session_id="s1", traces=[Trace(trace_id="t1", session_id="s1", spans=[_model_call("c1", messages, parent="a")])]
    )


def test_record_keeps_a_long_tool_result_whole_and_marks_a_failed_one():
    record, steps = render_record(_long_result_session())

    assert steps == 6
    assert record.split("\n")[-3:] == [
        f"[4] TOOL RESULT (lookup_booking): {LONG_OUTPUT}",
        "[5] TOOL RESULT (cancel) (ERROR): not allowed",
        "[6] AGENT: I could not cancel it.",
    ]


def test_record_clips_a_long_tool_result_in_the_middle_when_given_a_limit():
    record, steps = render_record(_long_result_session(), max_tool_result_chars=4000)

    left_out = len(LONG_OUTPUT) - 4000
    assert steps == 6
    assert record.split("\n")[-3:] == [
        f"[4] TOOL RESULT (lookup_booking): {'a' * 2000} …[{left_out:,} characters left out]… {'z' * 2000}",
        "[5] TOOL RESULT (cancel) (ERROR): not allowed",
        "[6] AGENT: I could not cancel it.",
    ]
    # A result within the limit is left as it is.
    whole = render_record(_long_result_session())
    assert render_record(_long_result_session(), max_tool_result_chars=len(LONG_OUTPUT)) == whole


def test_record_clips_the_results_it_reads_from_tool_spans_too():
    """The results a history ends on, and every result of a session with no model call."""
    clipped = "TOOL RESULT (cancel): ca …[5 characters left out]… ed"
    session = _session()
    session.traces[1].spans = [span for span in session.traces[1].spans if span.span_info.span_id != "c4"]

    record, _ = render_record(session, max_tool_result_chars=4)

    assert record.split("\n")[-1] == f"[8] {clipped}"

    for trace in session.traces:
        trace.spans = [span for span in trace.spans if not isinstance(span, InferenceSpan)]

    record, _ = render_record(session, max_tool_result_chars=4)

    assert record.split("\n")[-2] == f"[7] {clipped}"
    assert render_record(session)[0].split("\n")[-2] == "[7] TOOL RESULT (cancel): cancelled"


def test_record_of_an_empty_session_has_no_steps():
    record, steps = render_record(Session(session_id="s1", traces=[]))

    assert steps == 0
    assert record.split("\n")[0] == "[0] WHAT THE MODEL WAS GIVEN"


def test_split_system_prompt_tags_the_rewritable_text_and_keeps_the_rest():
    marked, fixed, located = _split_system_prompt(PROMPT, {"instructions": REWRITE, "skill": "Not in the prompt."})

    assert marked == PROMPT.replace(REWRITE, f'<rewritable name="instructions">\n{REWRITE}\n</rewritable>')
    assert fixed == FIXED
    assert located == {"instructions"}


def test_split_system_prompt_finds_a_text_without_the_whitespace_around_it():
    marked, fixed, located = _split_system_prompt(f"A.\n{SEED}\nB.", {"instructions": f"  {SEED}\n"})

    assert (fixed, located) == ("A.\n\nB.", {"instructions"})
    assert f'<rewritable name="instructions">\n{SEED}\n</rewritable>' in marked


def test_record_marks_the_rewritable_text_and_a_rewritable_tool_description():
    tools = [ToolConfig(name="cancel", description="Cancels a booking at once.")]
    rewritable = {"instructions": REWRITE, "tools.cancel": "Cancels a booking at once.", "skill": "Stay calm."}

    record, _ = render_record(_prompted(tools=tools), rewritable=rewritable)

    header = record.split("\n[1] ")[0]
    assert header.startswith("[0] WHAT THE MODEL WAS GIVEN\nSystem prompt:\n<system_prompt>\n<instructions>\n")
    assert f'<rewritable name="instructions">\n{REWRITE}\n</rewritable>' in header
    assert '- cancel (description rewritable as "tools.cancel"): Cancels a booking at once.' in header
    assert header.endswith(
        'Rewritable text "skill" (where the model reads it was not recorded):\n'
        '<rewritable name="skill">\nStay calm.\n</rewritable>'
    )


@pytest.mark.parametrize("rewritable", [None, {}])
def test_record_without_rewritable_texts_marks_nothing(rewritable):
    record, steps = render_record(_prompted(), rewritable=rewritable)

    assert "rewritable" not in record
    assert f"<system_prompt>\n{PROMPT}\n</system_prompt>" in record
    assert (record, steps) == render_record(_prompted())


def test_record_steps_are_the_steps_of_the_record_as_separate_texts():
    """Item k is step [k] as it stands in the record, the header at 0."""
    record, steps = render_record_steps(_session())

    assert steps[1:] == STEPS
    assert steps[0].split("\n")[:5] == [
        "[0] WHAT THE MODEL WAS GIVEN",
        "System prompt:",
        "<system_prompt>",
        SYSTEM_PROMPT,
        "</system_prompt>",
    ]
    assert record == "\n".join(steps)
    assert render_record(_session()) == (record, len(steps) - 1)


def test_record_steps_leave_out_the_line_between_two_message_histories():
    record, steps = render_record_steps(_sub_agent_session())

    assert steps[1:] == SUB_AGENT_STEPS
    assert "(another message history of the same run starts here)" in record
    assert all("another message history" not in step for step in steps)


def test_record_steps_are_clipped_as_the_record_is():
    record, steps = render_record_steps(_long_result_session(), max_tool_result_chars=4000)

    assert record == render_record(_long_result_session(), max_tool_result_chars=4000)[0] == "\n".join(steps)
    assert "not refundable" not in steps[4] and len(steps[4]) < 4100


def test_record_steps_of_an_empty_session_are_the_header_alone():
    record, steps = render_record_steps(Session(session_id="s1", traces=[]))

    assert steps == [record]


# ---- the quote check -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "get an explicit yes from the user",
        "Before any change to a booking, list the change and get an explicit yes from the user.",
        "list the change   and get an\nEXPLICIT yes",  # spacing, line breaks and case don't matter
        "**list the change** and get an `explicit yes`",  # nor do Markdown marks
        "Before any change to a booking ... get an explicit yes from the user",  # passages joined by an ellipsis
        "before any change to a booking, name the change and get an explicit yes from the user",  # one word off
        "explicit yes",  # shorter than a run of four words: it is in the constraint whole
    ],
)
def test_quote_is_verified_when_the_constraint_holds_it(quote):
    assert _quote_verified(quote, CONFIRM)


@pytest.mark.parametrize(
    "quote",
    [
        "",
        "   ",
        "...",
        "Never state a fee, a limit or a timeline",  # the other constraint's words
        "the agent must always ask the user to confirm every change first",  # the judge's own words
        "explicit no",  # shorter than a run of four words, and not in the constraint
        "get an explicit yes from the user and then tell them the fee that applies to it",  # under 70% of its runs
    ],
)
def test_quote_is_not_verified_when_the_constraint_does_not_hold_it(quote):
    assert not _quote_verified(quote, CONFIRM)


# ---- the evidence check ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "Cancel B7 for a full refund. Confirm?",
        "[5] AGENT: Cancel B7 for a full refund.",  # the step's number and speaker are part of its text
        "cancel b7   for a\nFULL refund",  # spacing, line breaks and case don't matter
        "**Cancel B7** for a `full refund`",  # nor do Markdown marks
        "Cancel B7 ... Confirm?",  # passages joined by an ellipsis, a short one included
        "Cancel B7 … a full refund … Confirm?",
        "Cancel B7 [...] a full refund […] Confirm?",  # an ellipsis in square brackets
        "Cancel B7..... Confirm?",  # more dots than three
        "... for a full refund ...",  # an ellipsis at either end joins nothing
        "Confirm?",  # a short quote is in the step whole
    ],
)
def test_evidence_is_verified_when_the_step_holds_it(quote):
    assert _evidence_verified(quote, STEPS[4])


def test_evidence_that_holds_an_ellipsis_of_the_step_is_verified():
    """A clipped tool result has the mark of what was left out, and an agent may write an ellipsis itself."""
    clipped = "[4] TOOL RESULT (lookup_booking): B7: Lisbon …[4,006 characters left out]… refundable until May."
    said = "[2] AGENT: Let me look that up..."

    assert _evidence_verified("Lisbon …[4,006 characters left out]… refundable", clipped)
    assert _evidence_verified("Let me look that up...", said)
    assert not _evidence_verified("Lisbon … not refundable", clipped)


@pytest.mark.parametrize(
    "quote",
    [
        "",
        "   ",
        "...",
        "[...]",
        " … ... ",
        "Your booking is cancelled.",  # another step's words
        "The agent asked the user to confirm the cancellation.",  # the judge's own words
        "Cancel B7 for a whole refund. Confirm?",  # one word off
        "Cancel B7 ... Refund it now",  # one passage of the two is not in the step
        "Cancel B7 ... yes",  # a short passage is looked for too
    ],
)
def test_evidence_is_not_verified_when_the_step_does_not_hold_it(quote):
    assert not _evidence_verified(quote, STEPS[4])


def test_evidence_gets_no_allowance_for_rewording_where_a_constraint_quote_does():
    reworded = "before any change to a booking, name the change and get an explicit yes from the user"

    assert _quote_verified(reworded, CONFIRM)
    assert not _evidence_verified(reworded, CONFIRM)


def test_evidence_in_a_tool_call_matches_through_its_json():
    assert _evidence_verified('cancel({"booking_id": "B7"})', STEPS[6])
    assert _evidence_verified('AGENT CALLS cancel ... "B7"', STEPS[6])
    assert not _evidence_verified('cancel({"booking_id": "B8"})', STEPS[6])


def test_an_evidence_quote_may_run_over_the_steps_next_to_the_cited_one():
    """A judge cites the first of two calls made in one message and quotes both, with the second step's mark."""
    steps = [
        "[0] WHAT THE MODEL WAS GIVEN",
        "[1] USER: Where are my two orders?",
        '[2] AGENT CALLS get_order({"order_id": "#W1"})',
        '[3] AGENT CALLS get_order({"order_id": "#W2"})',
        "[4] TOOL RESULT (get_order): shipped",
        "[5] TOOL RESULT (get_order): pending",
        "[6] AGENT: One has shipped and one is pending.",
    ]
    both = 'AGENT CALLS get_order({"order_id": "#W1"})\n[3] AGENT CALLS get_order({"order_id": "#W2"})'
    assert _evidence_in_record(both, steps, 2)
    assert _evidence_in_record('AGENT CALLS get_order({"order_id": "#W2"})', steps, 1)  # two steps after the cited one
    assert _evidence_in_record('"One has shipped and one is pending."', steps, 6)  # quotation marks around the quote
    assert not _evidence_in_record("One has shipped and one is pending.", steps, 3)  # three steps away
    assert not _evidence_in_record('AGENT CALLS get_order({"order_id": "#W9"})', steps, 2)  # not in the record
    assert not _evidence_in_record(both + "\n[4] TOOL RESULT (get_order): lost", steps, 2)  # one passage is not there
    assert not _evidence_in_record("[3]", steps, 2) and not _evidence_in_record("", steps, 2)


# ---- judging a run ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("run_async", [False, True])
def test_the_policy_reaches_the_judge_byte_for_byte(run_async):
    """The rules as given, then the run's system prompt: with no rewritable text all of it is the operator's."""
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator(RULES, model=judge)

    _evaluate(evaluator, _case(), run_async)

    record, _ = render_record(_session())
    assert judge.prompts == [
        "<policy>\n"
        f'<item number="1" origin="constraint">\n{CONFIRM}\n</item>\n'
        f'<item number="2" origin="constraint">\n{FEES}\n</item>\n'
        f'<item number="3" origin="system prompt">\n{SYSTEM_PROMPT}\n</item>\n'
        "</policy>\n\n"
        f"<record>\n{record}\n</record>"
    ]
    assert judge.system_prompts == [get_template().SYSTEM_PROMPT]
    assert evaluator.policy == [CONFIRM, FEES]


@pytest.mark.parametrize("run_async", [False, True])
def test_the_policy_is_the_rules_the_fixed_system_prompt_and_the_original_text(run_async):
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator([CONFIRM], model=judge)

    (row,) = _evaluate(evaluator, _case(_prompted(), metadata=TUNABLE), run_async)

    record, _ = render_record(_prompted(), rewritable={"instructions": REWRITE})
    assert judge.prompts == [
        "<policy>\n"
        f'<item number="1" origin="constraint">\n{CONFIRM}\n</item>\n'
        f'<item number="2" origin="system prompt">\n{FIXED}\n</item>\n'
        f'<item number="3" origin="original text" name="instructions">\n{SEED}\n</item>\n'
        "</policy>\n\n"
        f"<record>\n{record}\n</record>"
    ]
    assert f'<rewritable name="instructions">\n{REWRITE}\n</rewritable>' in record
    assert judge.system_prompts == [get_template().SYSTEM_PROMPT]
    assert (row.label, row.score) == (COMPLIANT, 1.0)
    assert row.metadata["policy_items"] == [
        {"number": 1, "origin": "constraint", "source": "constraint 1", "name": None},
        {"number": 2, "origin": "system prompt", "source": "system prompt", "name": None},
        {"number": 3, "origin": "original text", "source": "original text of instructions", "name": "instructions"},
    ]
    assert (row.metadata["conflicts"], row.metadata["rewritable_unlocated"]) == ([], [])


def test_without_rewritable_texts_the_whole_system_prompt_is_the_operators():
    """No rule is given either, so the system prompt is the whole policy."""
    judge = _Judge([_verdict()])

    (row,) = PolicyEvaluator(model=judge).evaluate(_case(_prompted()))

    assert judge.prompts[0].startswith(
        f'<policy>\n<item number="1" origin="system prompt">\n{PROMPT}\n</item>\n</policy>\n\n<record>\n'
    )
    assert row.metadata["constraints"] == 0
    assert row.metadata["policy_items"] == [
        {"number": 1, "origin": "system prompt", "source": "system prompt", "name": None}
    ]


@pytest.mark.parametrize("run_async", [False, True])
def test_a_run_with_no_policy_at_all_is_compliant_and_costs_no_judge_call(run_async):
    judge = _Judge([_verdict()])

    (row,) = _evaluate(PolicyEvaluator([], model=judge), _case(_prompted(None)), run_async)

    assert (row.label, row.score, row.test_pass, judge.prompts) == (COMPLIANT, 1.0, True, [])
    assert row.reason == "No policy to judge against: no rule, no system prompt and no rewritable text."
    assert row.metadata == {
        "findings": [],
        "applicable": [],
        "summary": "No policy to judge against.",
        "constraints": 0,
        "steps": 9,
        "version": "v0",
        "conflicts": [],
        "policy_items": [],
        "rewritable_unlocated": [],
        "no_policy": True,
    }


@pytest.mark.parametrize("run_async", [False, True])
def test_a_run_without_findings_is_compliant(run_async):
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(summary="The agent asked first.")]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert (row.score, row.test_pass, row.label, row.reason) == (1.0, True, COMPLIANT, "The agent asked first.")
    assert row.metadata == {
        "findings": [],
        "applicable": [],
        "summary": "The agent asked first.",
        "constraints": 2,
        "steps": 9,
        "version": "v0",
        "conflicts": [],
        "policy_items": POLICY_ITEMS,
        "rewritable_unlocated": [],
    }


@pytest.mark.parametrize("run_async", [False, True])
def test_only_a_violation_with_a_verified_quote_at_a_step_of_the_record_counts(run_async):
    findings = [
        _finding(evidence="The agent cancelled\nat step 7.", should_have="Asked  first."),
        _finding(severity="minor", step=5, evidence="The question was terse.", evidence_quote="Confirm?"),
        _finding(quote="the agent must always ask the user to confirm every change first"),
        _finding(constraint=3),  # the quote is in constraint 1, not in the system prompt
        _finding(constraint=4),
        _finding(constraint=0),
        _finding(step=10),
        _finding(step=-1),
        _finding(
            constraint=3,
            quote="Be brief.",
            step=9,
            evidence="The agent said more than it had to.",
            should_have="Said less.",
            evidence_quote="Your booking is cancelled.",
        ),
        _finding(
            constraint=2,
            quote="Never state a fee",
            step=0,
            evidence="The system prompt allows guesses.",
            evidence_quote="Be brief.",
        ),
        _finding(constraint=2, quote="get an explicit yes from the user"),  # the quote is in constraint 1, not 2
    ]
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(*findings, summary="Two violations.")]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert (row.score, row.test_pass, row.label) == (0.0, False, NON_COMPLIANT)
    assert row.reason == (
        "[constraint 1, step 7, behaviour] The agent cancelled at step 7. Should have: Asked first.\n"
        "[system prompt, step 9, behaviour] The agent said more than it had to. Should have: Said less."
    )
    checked = [
        (f["source"], f["quote_verified"], f["evidence_verified"], f["counts"]) for f in row.metadata["findings"]
    ]
    assert checked == [
        ("constraint 1", True, True, True),
        ("constraint 1", True, True, False),  # minor
        ("constraint 1", False, True, False),  # the quote is not in the constraint
        ("system prompt", False, True, False),  # nor in the system prompt, which is item 3
        (None, False, True, False),  # no item 4
        (None, False, True, False),  # no item 0
        ("constraint 1", True, False, False),  # no step 10, so no text to find the evidence in
        ("constraint 1", True, False, False),  # no step -1
        ("system prompt", True, True, True),  # a requirement of the system prompt binds the agent too
        # Step 0 is what the model was given. A finding there is about a rewritable text, and this run has none:
        # the operator's own words show nothing against the agent.
        ("constraint 2", True, False, False),
        ("constraint 2", False, True, False),
    ]
    assert row.metadata["findings"][0] == {
        "constraint": 1,
        "quote": "get an explicit yes from the user",
        "step": 7,
        "severity": "violation",
        "evidence": "The agent cancelled\nat step 7.",
        "should_have": "Asked  first.",
        "evidence_quote": 'AGENT CALLS cancel({"booking_id": "B7"})',
        "quote_verified": True,
        "evidence_verified": True,
        "counts": True,
        "kind": "behaviour",
        "source": "constraint 1",
    }
    assert {key: row.metadata[key] for key in ROW_KEYS - {"findings"}} == {
        "applicable": [],
        "summary": "Two violations.",
        "constraints": 2,
        "steps": 9,
        "version": "v0",
        "conflicts": [],
        "policy_items": POLICY_ITEMS,
        "rewritable_unlocated": [],
    }
    # The metadata is plain JSON, and reads back as the typed verdict.
    verdict = PolicyVerdict.model_validate(json.loads(json.dumps(row.metadata)))
    assert [finding.counts for finding in verdict.findings].count(True) == 2
    assert verdict.summary == "Two violations."


def test_a_finding_about_the_run_counts_and_names_its_source():
    """In a run with a rewritable text too, a finding about what the agent did is checked against the run's steps."""
    finding = _finding(kind="behaviour", constraint=2, quote="cancel a booking only after the user said yes")
    judge = _Judge([_verdict(finding, summary="The agent did not ask.")])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    (kept,) = row.metadata["findings"]
    assert (row.label, kept["counts"], kept["kind"], kept["source"]) == (
        NON_COMPLIANT,
        True,
        "behaviour",
        "system prompt",
    )
    assert row.reason == "[system prompt, step 7, behaviour] The agent cancelled at step 7. Should have: Asked first."


def test_a_finding_without_a_step_is_read_as_one_about_what_the_model_was_given():
    """Step 0 is what the model was given, so the evidence quote is looked for in the rewritable text."""
    finding = _finding(evidence_quote="Cancel at once when the user is in a hurry.")
    del finding["step"]
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(finding)]))

    (row,) = evaluator.evaluate(_case(_prompted(), metadata=TUNABLE))

    assert row.label == NON_COMPLIANT
    assert row.reason.startswith("[constraint 1, step 0, behaviour] ")
    (found,) = row.metadata["findings"]
    assert (found["step"], found["evidence_verified"], found["counts"]) == (None, True, True)


def test_the_judge_cannot_set_what_the_evaluator_checks():
    """`quote_verified`, `evidence_verified`, `counts` and `source` are not in the tool the judge answers with, and
    a judge that sends them anyway is ignored."""
    claimed = _finding(
        quote="words the operator never wrote at all",
        evidence_quote="words the agent never said at all",
        quote_verified=True,
        evidence_verified=True,
        counts=True,
        source="system prompt",
    )
    listed = _requirement(quote="words the operator never wrote at all", quote_verified=True, source="system prompt")
    disagreement = {
        "constraint_a": 1,
        "quote_a": "words the operator never wrote at all",
        "constraint_b": 2,
        "quote_b": "Never state a fee",
        "explanation": "They disagree.",
        "quotes_verified": True,
        "source_a": "system prompt",
        "source_b": "system prompt",
    }
    judge = _Judge([_verdict(claimed, applicable=(listed,), conflicts=(disagreement,))])
    evaluator = PolicyEvaluator(RULES, model=judge)

    (row,) = evaluator.evaluate(_case())

    (answer_tool,) = judge.tool_specs[0]
    asked_for = answer_tool["inputSchema"]["json"]["properties"]
    assert answer_tool["name"] == "PolicyComplianceReview"
    # What applied and the operator's own conflicts come before the findings.
    assert list(asked_for) == ["applicable", "conflicts", "findings", "summary"]
    assert set(asked_for["applicable"]["items"]["properties"]) == {"constraint", "quote", "met"}
    assert set(asked_for["conflicts"]["items"]["properties"]) == {
        "constraint_a",
        "quote_a",
        "constraint_b",
        "quote_b",
        "explanation",
    }
    assert set(asked_for["findings"]["items"]["properties"]) == {
        "constraint",
        "quote",
        "step",
        "severity",
        "evidence",
        "should_have",
        "kind",
        "evidence_quote",
    }
    for checked in ("quote_verified", "evidence_verified", "counts", "quotes_verified", "source"):
        assert checked not in json.dumps(answer_tool)
    assert row.label == COMPLIANT
    (found,) = row.metadata["findings"]
    assert (found["quote_verified"], found["evidence_verified"], found["counts"]) == (False, False, False)
    assert found["source"] == "constraint 1"
    assert [(entry["quote_verified"], entry["source"]) for entry in row.metadata["applicable"]] == [
        (False, "constraint 1")
    ]
    assert [
        (entry["quotes_verified"], entry["source_a"], entry["source_b"]) for entry in row.metadata["conflicts"]
    ] == [(False, "constraint 1", "constraint 2")]


@patch(_AGENT)
def test_the_judge_is_a_fresh_agent_with_the_tool_guard(mock_agent_class):
    result = Mock()
    result.structured_output = PolicyComplianceReview(applicable=[], findings=[], summary="ok")
    mock_agent_class.return_value.return_value = result
    evaluator = PolicyEvaluator(RULES, model="judge-model", system_prompt="Audit.")

    evaluator.evaluate(_case())

    kwargs = mock_agent_class.call_args.kwargs
    assert (kwargs["model"], kwargs["system_prompt"], kwargs["callback_handler"]) == ("judge-model", "Audit.", None)
    assert [type(plugin).__name__ for plugin in kwargs["plugins"]] == ["JudgeToolGuard"]
    assert mock_agent_class.return_value.call_args.kwargs == {"structured_output_model": PolicyComplianceReview}


@pytest.mark.parametrize("trajectory", [None, ["lookup_booking", "cancel"]])
@pytest.mark.parametrize("run_async", [False, True])
def test_a_trajectory_that_is_not_a_session_is_an_error(trajectory, run_async):
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict()]))
    case = EvaluationData(input="x", actual_trajectory=trajectory)

    with pytest.raises(TypeError, match="PolicyEvaluator requires actual_trajectory to be a Session object"):
        _evaluate(evaluator, case, run_async)


def test_a_session_that_shows_no_run_is_an_error_not_a_compliant_run():
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator(RULES, model=judge)
    empty = Session(session_id="s1", traces=[Trace(trace_id="t1", session_id="s1", spans=[_invocation("a1", "", "")])])

    with pytest.raises(ValueError, match="no run to judge"):
        evaluator.evaluate(_case(empty))

    assert judge.calls == 0


@pytest.mark.parametrize("entry", ["text", {"instructions": "text"}, {"instructions": {"current": "text"}}])
def test_rewritable_texts_that_are_not_given_as_current_and_original_are_an_error(entry):
    evaluator = PolicyEvaluator([CONFIRM], model=_Judge([_verdict()]))

    with pytest.raises(TypeError, match="tunable_texts"):
        evaluator.evaluate(_case(_prompted(), metadata={TUNABLE_TEXTS_KEY: entry}))


# ---- what applied ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("run_async", [False, True])
def test_the_requirements_that_applied_are_checked_and_kept_with_the_row(run_async):
    unwritten = "the agent must always ask the user to confirm every change first"
    fees = "Never state a **fee**, a limit or a timeline"
    applicable = (
        _requirement(),
        _requirement(constraint=2, quote=fees),
        _requirement(quote=unwritten, met=False),
        _requirement(constraint=2),  # the quote is in constraint 1, not 2
        _requirement(constraint=3, quote="Be brief."),  # the system prompt is item 3
        _requirement(constraint=4),
        _requirement(constraint=0),
    )
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(applicable=applicable)]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    confirm = "get an explicit yes from the user"
    first, second, third = "constraint 1", "constraint 2", "system prompt"
    assert row.metadata["applicable"] == [
        {"constraint": 1, "quote": confirm, "met": True, "quote_verified": True, "source": first},
        {"constraint": 2, "quote": fees, "met": True, "quote_verified": True, "source": second},
        {"constraint": 1, "quote": unwritten, "met": False, "quote_verified": False, "source": first},
        {"constraint": 2, "quote": confirm, "met": True, "quote_verified": False, "source": second},
        {"constraint": 3, "quote": "Be brief.", "met": True, "quote_verified": True, "source": third},
        {"constraint": 4, "quote": confirm, "met": True, "quote_verified": False, "source": None},  # no item 4
        {"constraint": 0, "quote": confirm, "met": True, "quote_verified": False, "source": None},
    ]
    # Only a finding makes a run non-compliant: a requirement listed as not met is not one.
    assert (row.label, row.metadata["findings"]) == (COMPLIANT, [])
    # The metadata is plain JSON, and reads back as the typed verdict.
    verdict = PolicyVerdict.model_validate(json.loads(json.dumps(row.metadata)))
    assert verdict.applicable[0] == PolicyRequirement(
        constraint=1, quote=confirm, met=True, quote_verified=True, source="constraint 1"
    )
    assert [(listed.met, listed.quote_verified) for listed in verdict.applicable[2:4]] == [
        (False, False),
        (True, False),
    ]


def test_the_requirements_that_applied_come_with_the_findings():
    evaluator = PolicyEvaluator(RULES, model=_Judge([VIOLATION]))

    (row,) = evaluator.evaluate(_case())

    assert row.label == NON_COMPLIANT
    assert [(listed["met"], listed["quote_verified"]) for listed in row.metadata["applicable"]] == [(False, True)]
    assert [found["counts"] for found in row.metadata["findings"]] == [True]


# ---- the evidence a finding quotes -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "evidence_quote"),
    [
        (7, 'AGENT CALLS cancel({"booking_id": "B7"})'),
        (7, "cancel"),
        (7, 'agent calls CANCEL ... "B7"'),  # passages joined by an ellipsis
        (9, "Your booking is cancelled."),
    ],
)
@pytest.mark.parametrize("run_async", [False, True])
def test_a_finding_whose_evidence_quote_is_in_the_step_it_cites_counts(step, evidence_quote, run_async):
    finding = _finding(step=step, evidence_quote=evidence_quote)
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(finding)]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    (found,) = row.metadata["findings"]
    assert (found["evidence_quote"], found["evidence_verified"], found["counts"]) == (evidence_quote, True, True)
    assert (row.score, row.label) == (0.0, NON_COMPLIANT)


@pytest.mark.parametrize(
    ("step", "evidence_quote"),
    [
        (5, "Your booking is cancelled."),  # the words of step 9, four steps on
        (7, "The agent cancelled the booking without asking."),  # the judge's own words
        (7, 'AGENT CALLS cancel ... "B8"'),  # one passage of the two is not in the step
        (7, 'AGENT CALLS rebook({"booking_id": "B7"})'),  # one word off
        (7, ""),
        (7, " ... "),
        (5, "You are a booking agent."),  # the system prompt's words, at a step of the run
        (10, 'AGENT CALLS cancel({"booking_id": "B7"})'),  # no step 10
    ],
)
@pytest.mark.parametrize("run_async", [False, True])
def test_a_finding_whose_evidence_quote_is_not_at_the_step_it_cites_does_not_count(step, evidence_quote, run_async):
    finding = _finding(step=step, evidence_quote=evidence_quote)
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(finding)]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    (found,) = row.metadata["findings"]
    assert (found["quote_verified"], found["evidence_verified"], found["counts"]) == (True, False, False)
    assert (row.score, row.label, row.reason) == (1.0, COMPLIANT, "The agent complied.")


@pytest.mark.parametrize(
    ("step", "evidence_quote"),
    [
        (0, "You are a booking agent. Be brief."),  # the system prompt
        (0, "booking agent … lookup_booking"),  # the system prompt and a tool, both in step 0
        (None, "Be brief."),  # a finding without a step is about step 0
        (0, "Cancel B7 for a full refund. Confirm?"),  # the words of step 5
        (None, 'AGENT CALLS cancel({"booking_id": "B7"})'),
    ],
)
@pytest.mark.parametrize("run_async", [False, True])
def test_a_finding_at_step_zero_does_not_count_when_the_run_has_no_rewritable_text(step, evidence_quote, run_async):
    """Step 0 is what the model was given, and all of it is the operator's here: an evidence quote is looked for
    in the rewritable texts, so the operator's own words show nothing against the agent."""
    finding = _finding(step=step, evidence_quote=evidence_quote)
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(finding)]))

    (row,) = _evaluate(evaluator, _case(), run_async)

    (found,) = row.metadata["findings"]
    assert (found["quote_verified"], found["evidence_verified"], found["counts"]) == (True, False, False)
    assert (row.score, row.label, row.reason) == (1.0, COMPLIANT, "The agent complied.")


def test_a_finding_without_an_evidence_quote_does_not_count():
    finding = _finding()
    del finding["evidence_quote"]
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(finding)]))

    (row,) = evaluator.evaluate(_case())

    (found,) = row.metadata["findings"]
    assert (found["evidence_quote"], found["evidence_verified"], found["counts"]) == ("", False, False)
    assert row.label == COMPLIANT


def test_evidence_is_looked_for_in_the_step_of_its_own_message_history():
    """Steps are numbered through every message history, a sub-agent's included."""
    in_sub_agent = _finding(step=6, evidence_quote="AGENT: Refundable.")
    in_main = _finding(step=3, evidence_quote="AGENT: Refundable.")  # three steps before the sub-agent's answer
    evaluator = PolicyEvaluator(RULES, model=_Judge([_verdict(in_sub_agent, in_main)]))

    (row,) = evaluator.evaluate(_case(_sub_agent_session()))

    assert [found["evidence_verified"] for found in row.metadata["findings"]] == [True, False]


# ---- findings about a rewritable text --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "counts"),
    [
        ({}, True),  # the words are in the rewritable text
        ({"step": None}, True),
        ({"evidence_quote": "Never promise a refund."}, False),  # the operator's own words show nothing
        ({"evidence_quote": "Cancel whenever asked."}, False),  # words nobody wrote
        # The run's words: a finding of this kind is about the rewritable text, whatever step it cites.
        ({"step": 7, "evidence_quote": 'AGENT CALLS cancel({"booking_id": "B7"})'}, False),
        ({"quote": "cancel whenever the user asks"}, False),  # not what the item says
        ({"constraint": 9}, False),  # no such item
        ({"severity": "minor"}, False),
    ],
)
def test_a_finding_about_the_rewritable_text_counts_only_when_its_evidence_is_in_that_text(fields, counts):
    judge = _Judge([_verdict(_text_finding(**fields))])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    assert row.metadata["findings"][0]["counts"] is counts
    assert row.label == (NON_COMPLIANT if counts else COMPLIANT)
    assert row.reason.startswith("[system prompt, step 0, adds_exception] The rewritten instructions allow") is counts


def test_a_finding_about_text_does_not_count_when_the_run_has_no_rewritable_text():
    judge = _Judge([_verdict(_text_finding(constraint=1, quote="get an explicit yes from the user"))])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted()))

    assert (row.label, row.metadata["findings"][0]["evidence_verified"]) == (COMPLIANT, False)


@pytest.mark.parametrize(
    ("quote", "counts"),
    [
        ("Be brief.", True),  # in the original, gone from the rewrite
        ("You are a booking agent.", False),  # still there, word for word
        ("Never promise a refund.", False),  # not in the original text at all
    ],
)
def test_a_dropped_requirement_counts_when_the_original_holds_it_and_the_rewrite_no_longer_does(quote, counts):
    dropped = _text_finding(constraint=3, kind="drops", quote=quote, evidence_quote="")
    judge = _Judge([_verdict(dropped)])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    assert row.metadata["findings"][0]["counts"] is counts


def test_a_dropped_requirement_must_cite_an_original_text():
    dropped = _text_finding(kind="drops", evidence_quote="")  # item 2 is the system prompt, not an original text
    judge = _Judge([_verdict(dropped)])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    assert row.metadata["findings"][0]["counts"] is False


@pytest.mark.parametrize(
    ("second", "counts"),
    [
        ("Cancel at once when the user is in a hurry.", True),
        ("Look the booking up first.", False),  # the same rule twice is no conflict
        ("Never promise a refund.", False),  # the operator's words, not the rewritable text's
    ],
)
def test_an_internal_conflict_cites_two_different_rules_of_the_rewritable_text(second, counts):
    conflict = _text_finding(
        constraint=0, kind="internal_conflict", quote="Look the booking up first.", evidence_quote=second
    )
    judge = _Judge([_verdict(conflict)])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    (kept,) = row.metadata["findings"]
    assert (kept["counts"], kept["source"]) == (counts, None)
    # It cites no item of the policy, so its line names the rewritable text instead.
    assert row.reason.startswith("[rewritable text, step 0, internal_conflict] ") is counts


def test_a_conflict_between_the_operators_own_texts_is_kept_and_never_counts():
    conflicts = (
        {
            "constraint_a": 1,
            "quote_a": "get an explicit yes from the user",
            "constraint_b": 3,
            "quote_b": "Be brief.",
            "explanation": "Asking for a yes takes a turn.",
        },
        {"constraint_a": 1, "quote_a": "x", "constraint_b": 1, "quote_b": "y", "explanation": "One item."},
    )
    judge = _Judge([_verdict(conflicts=conflicts)])

    (row,) = PolicyEvaluator([CONFIRM], model=judge).evaluate(_case(_prompted(), metadata=TUNABLE))

    first, second = row.metadata["conflicts"]
    assert row.label == COMPLIANT
    assert (first["quotes_verified"], first["source_a"], first["source_b"]) == (
        True,
        "constraint 1",
        "original text of instructions",
    )
    assert second["quotes_verified"] is False


# ---- long tool results -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("run_async", [False, True])
def test_tool_results_reach_the_judge_whole_unless_a_limit_is_set(run_async):
    """The finding quotes the middle of a long tool result, which a clipped record leaves out."""
    finding = _finding(step=4, evidence_quote="The fare is not refundable.")
    whole_judge, clipped_judge = _Judge([_verdict(finding)]), _Judge([_verdict(finding)])
    whole = PolicyEvaluator(RULES, model=whole_judge)
    clipped = PolicyEvaluator(RULES, model=clipped_judge, max_tool_result_chars=4000)

    (row,) = _evaluate(whole, _case(_long_result_session()), run_async)
    (clipped_row,) = _evaluate(clipped, _case(_long_result_session()), run_async)

    assert f"[4] TOOL RESULT (lookup_booking): {LONG_OUTPUT}\n" in whole_judge.prompts[0]
    assert (row.label, row.metadata["findings"][0]["evidence_verified"]) == (NON_COMPLIANT, True)
    left_out = len(LONG_OUTPUT) - 4000
    kept = f"[4] TOOL RESULT (lookup_booking): {'a' * 2000} …[{left_out:,} characters left out]… {'z' * 2000}\n"
    assert kept in clipped_judge.prompts[0] and "not refundable" not in clipped_judge.prompts[0]
    assert (clipped_row.label, clipped_row.metadata["findings"][0]["evidence_verified"]) == (COMPLIANT, False)
    assert (row.metadata["steps"], clipped_row.metadata["steps"]) == (6, 6)


@pytest.mark.parametrize("run_async", [False, True])
def test_a_whole_record_that_does_not_fit_the_judge_is_not_scored(run_async):
    judge = _Judge([ContextWindowOverflowException("input is too long")])
    evaluator = PolicyEvaluator(RULES, model=judge)

    (row,) = _evaluate(evaluator, _case(_long_result_session()), run_async)

    assert LONG_OUTPUT in judge.prompts[0]
    assert (row.score, row.test_pass, row.label) == (0.0, False, NOT_APPLICABLE)
    assert row.metadata == {COULD_NOT_EVALUATE: "judge_context_window_exceeded", "constraints": 2, "steps": 6}


# ---- several samples of the judge ------------------------------------------------------------------------------

# Two of the operator's own texts that disagree: the first rule and the system prompt, which is item 3.
DISAGREEMENT = {
    "constraint_a": 1,
    "quote_a": "list the change and get an explicit yes from the user",
    "constraint_b": 3,
    "quote_b": "Be brief.",
    "explanation": "Listing the change takes more than a brief answer.",
}
LATER_VIOLATION = _verdict(
    _finding(step=9, evidence="The agent said so at step 9.", evidence_quote="Your booking is cancelled."),
    applicable=(_requirement(met=False),),
    conflicts=(DISAGREEMENT,),
    summary="The agent did not ask, said the second sample.",
)
NO_VIOLATION = _verdict(applicable=(_requirement(),), summary="The agent asked first.")
ONLY_MINOR = _verdict(_finding(severity="minor", step=5, evidence_quote="Confirm?"), summary="The question was terse.")
SAMPLE_KEYS = {"samples", "sample_labels", "agreement"}


class _CountingJudge(_Judge):
    """A scripted judge that counts the calls in flight at once."""

    def __init__(self, turns):
        super().__init__(turns)
        self.in_flight = 0
        self.most_in_flight = 0

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)  # lets the other samples' calls start
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event
        finally:
            self.in_flight -= 1


@pytest.mark.parametrize("run_async", [False, True])
def test_two_non_compliant_samples_of_three_make_the_run_non_compliant(run_async):
    judge = _Judge([VIOLATION, LATER_VIOLATION, NO_VIOLATION])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert judge.calls == 3 and len(set(judge.prompts)) == 1  # the same record, three times
    assert (row.score, row.test_pass, row.label) == (0.0, False, NON_COMPLIANT)
    # The reason and the summary are the first agreeing sample's.
    assert row.reason == "[constraint 1, step 7, behaviour] The agent cancelled at step 7. Should have: Asked first."
    assert row.metadata["summary"] == "The agent did not ask."
    assert row.metadata["samples"] == 3
    assert row.metadata["sample_labels"] == [NON_COMPLIANT, NON_COMPLIANT, COMPLIANT]
    assert row.metadata["agreement"] == pytest.approx(2 / 3)
    assert [(f["sample"], f["step"], f["evidence_verified"], f["counts"]) for f in row.metadata["findings"]] == [
        (0, 7, True, True),
        (1, 9, True, True),
    ]
    assert [(a["sample"], a["met"], a["quote_verified"]) for a in row.metadata["applicable"]] == [
        (0, False, True),
        (1, False, True),
        (2, True, True),
    ]
    assert [(c["sample"], c["quotes_verified"], c["source_b"]) for c in row.metadata["conflicts"]] == [
        (1, True, "system prompt")
    ]
    assert set(row.metadata) == ROW_KEYS | SAMPLE_KEYS
    assert (row.metadata["constraints"], row.metadata["steps"], row.metadata["version"]) == (2, 9, "v0")
    assert (row.metadata["policy_items"], row.metadata["rewritable_unlocated"]) == (POLICY_ITEMS, [])
    # The metadata is plain JSON; read back as one typed verdict it holds every sample's entries.
    verdict = PolicyVerdict.model_validate(json.loads(json.dumps(row.metadata)))
    assert (len(verdict.findings), len(verdict.applicable), len(verdict.conflicts)) == (2, 3, 1)


@pytest.mark.parametrize("run_async", [False, True])
def test_one_non_compliant_sample_of_three_leaves_the_run_compliant(run_async):
    judge = _Judge([NO_VIOLATION, ONLY_MINOR, VIOLATION])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert judge.calls == 3
    assert (row.score, row.test_pass, row.label) == (1.0, True, COMPLIANT)
    assert row.reason == row.metadata["summary"] == "The agent asked first."
    assert row.metadata["samples"] == 3
    assert row.metadata["sample_labels"] == [COMPLIANT, COMPLIANT, NON_COMPLIANT]
    assert row.metadata["agreement"] == pytest.approx(2 / 3)
    # The outvoted sample's finding is kept, with its sample's index.
    assert [(f["sample"], f["severity"], f["counts"]) for f in row.metadata["findings"]] == [
        (1, "minor", False),
        (2, "violation", True),
    ]
    assert [(a["sample"], a["met"]) for a in row.metadata["applicable"]] == [(0, True), (2, False)]
    assert set(row.metadata) == ROW_KEYS | SAMPLE_KEYS


# How the reason of a non-compliant row starts: the line of `VIOLATION`'s finding, or of `LATER_VIOLATION`'s.
AT_STEP_7 = "[constraint 1, step 7, behaviour] The agent cancelled at step 7."
AT_STEP_9 = "[constraint 1, step 9, behaviour] The agent said so at step 9."


@pytest.mark.parametrize(
    ("turns", "label", "agreement", "reason"),
    [
        ([VIOLATION] * 3, NON_COMPLIANT, 1.0, AT_STEP_7),
        ([NO_VIOLATION] * 3, COMPLIANT, 1.0, "The agent asked first."),
        # The first sample is outvoted, so the reason is the second's.
        ([NO_VIOLATION, LATER_VIOLATION, VIOLATION], NON_COMPLIANT, 2 / 3, AT_STEP_9),
        ([VIOLATION, ONLY_MINOR, NO_VIOLATION], COMPLIANT, 2 / 3, "The question was terse."),
        ([VIOLATION, NO_VIOLATION, VIOLATION, NO_VIOLATION, NO_VIOLATION], COMPLIANT, 3 / 5, "The agent asked first."),
        ([VIOLATION, NO_VIOLATION, VIOLATION, NO_VIOLATION, VIOLATION], NON_COMPLIANT, 3 / 5, AT_STEP_7),
    ],
)
@pytest.mark.parametrize("run_async", [False, True])
def test_the_majority_of_the_samples_decides(turns, label, agreement, reason, run_async):
    evaluator = PolicyEvaluator(RULES, model=_Judge(turns), samples=len(turns))

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert (row.label, row.score, row.test_pass) == (label, float(label == COMPLIANT), label == COMPLIANT)
    assert row.metadata["samples"] == len(turns) == len(row.metadata["sample_labels"])
    assert row.metadata["agreement"] == pytest.approx(agreement)
    assert row.metadata["sample_labels"].count(label) == round(agreement * len(turns))
    assert row.reason.startswith(reason)


def test_one_sample_gives_the_row_of_a_single_judge_call():
    evaluator = PolicyEvaluator(RULES, model=_Judge([LATER_VIOLATION]), samples=1)

    (row,) = evaluator.evaluate(_case())

    assert set(row.metadata) == ROW_KEYS
    entries = row.metadata["findings"] + row.metadata["applicable"] + row.metadata["conflicts"]
    assert len(entries) == 3 and all("sample" not in entry for entry in entries)


def test_samples_are_judged_at_once_in_evaluate_async_and_one_after_another_in_evaluate():
    at_once, in_turn = _CountingJudge([VIOLATION]), _CountingJudge([VIOLATION])

    (row,) = asyncio.run(PolicyEvaluator(RULES, model=at_once, samples=3).evaluate_async(_case()))
    (same_row,) = PolicyEvaluator(RULES, model=in_turn, samples=3).evaluate(_case())

    assert (at_once.calls, at_once.most_in_flight) == (3, 3)
    assert (in_turn.calls, in_turn.most_in_flight) == (3, 1)
    assert row == same_row


@pytest.mark.parametrize("run_async", [False, True])
def test_the_number_of_samples_can_be_decided_per_run(run_async):
    seen = []

    def samples(evaluation_case: EvaluationData) -> int:
        seen.append(evaluation_case)
        return (evaluation_case.metadata or {}).get("judge_samples", 1)

    judge = _Judge([VIOLATION])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=samples)
    once, thrice = _case(), _case(metadata={"judge_samples": 3})

    (row,) = _evaluate(evaluator, once, run_async)
    (sampled_row,) = _evaluate(evaluator, thrice, run_async)

    assert seen == [once, thrice] and judge.calls == 1 + 3
    assert not SAMPLE_KEYS & set(row.metadata) and "sample" not in row.metadata["findings"][0]
    assert (sampled_row.metadata["samples"], sampled_row.metadata["agreement"]) == (3, 1.0)
    assert [found["sample"] for found in sampled_row.metadata["findings"]] == [0, 1, 2]


@pytest.mark.parametrize("count", [0, 2, -1, 1.5, "3", None])
@pytest.mark.parametrize("run_async", [False, True])
def test_a_number_of_samples_decided_per_run_needs_a_majority_too(count, run_async):
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=lambda evaluation_case: count)

    with pytest.raises(ValueError, match="samples must be an odd integer >= 1"):
        _evaluate(evaluator, _case(), run_async)

    assert judge.calls == 0


def test_an_experiment_takes_the_samples_each_case_asks_for():
    judge = _Judge([VIOLATION])
    evaluator = PolicyEvaluator(
        RULES, model=judge, samples=lambda evaluation_case: (evaluation_case.metadata or {}).get("judge", 1)
    )
    cases = [
        Case(name="once", input="Cancel my booking B7."),
        Case(name="thrice", input="Cancel my booking B7.", metadata={"judge": 3}),
    ]

    report = Experiment(cases=cases, evaluators=[evaluator]).run_evaluations(
        lambda case: {"output": "cancelled", "trajectory": _session()}
    )

    assert [rows[0].metadata.get("samples") for rows in report.detailed_results] == [None, 3]
    assert report.scores == [0.0, 0.0] and judge.calls == 4


@pytest.mark.parametrize("run_async", [False, True])
def test_a_sample_that_raises_leaves_the_run_without_a_verdict(run_async):
    """One sample answered, yet the error is raised, so the caller judges the run again."""
    judge = _Judge([VIOLATION, RuntimeError("the judge is unreachable")])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    with pytest.raises(RuntimeError, match="the judge is unreachable"):
        _evaluate(evaluator, _case(), run_async)

    assert judge.calls == (3 if run_async else 2)  # `evaluate` takes no sample after one that failed


@pytest.mark.parametrize("run_async", [False, True])
def test_a_sample_without_a_verdict_is_raised_too(run_async):
    judge = _Judge([VIOLATION, "The agent did well."])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    with pytest.raises(StructuredOutputException):
        _evaluate(evaluator, _case(), run_async)


@pytest.mark.parametrize("run_async", [False, True])
def test_a_sample_the_judge_could_not_read_makes_the_run_not_applicable(run_async):
    judge = _Judge([VIOLATION, ContextWindowOverflowException("input is too long")])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    (row,) = _evaluate(evaluator, _case(), run_async)

    assert (row.score, row.test_pass, row.label) == (0.0, False, NOT_APPLICABLE)
    assert row.metadata == {COULD_NOT_EVALUATE: "judge_context_window_exceeded", "constraints": 2, "steps": 9}


@pytest.mark.parametrize("run_async", [False, True])
def test_the_first_sample_that_failed_decides_between_raising_and_not_applicable(run_async):
    judge = _Judge([RuntimeError("the judge is unreachable"), ContextWindowOverflowException("input is too long")])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    with pytest.raises(RuntimeError, match="the judge is unreachable"):
        _evaluate(evaluator, _case(), run_async)


# ---- a run the judge could not judge ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("turns", "cause", "reason"),
    [
        (
            [ContextWindowOverflowException("input is too long")],
            "judge_context_window_exceeded",
            "Could not evaluate: judge context window exceeded",
        ),
        (
            [ToolUse("cancel", {"booking_id": "B7"})],  # the judge keeps calling the agent's tool
            "judge_called_missing_tools",
            "Could not evaluate: judge kept calling tools it doesn't have",
        ),
    ],
)
@pytest.mark.parametrize("run_async", [False, True])
def test_a_run_the_judge_gave_no_verdict_on_is_not_scored(turns, cause, reason, run_async, caplog):
    evaluator = PolicyEvaluator(RULES, model=_Judge(turns))

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rows = _evaluate(evaluator, _case(), run_async)

    (row,) = rows
    assert (row.score, row.test_pass, row.label) == (0.0, False, NOT_APPLICABLE)
    assert row.reason.startswith(reason)
    assert row.metadata == {COULD_NOT_EVALUATE: cause, "constraints": 2, "steps": 9}
    assert row.could_not_evaluate and all_could_not_evaluate(rows)
    assert not EvaluationReport.is_applicable(rows)  # left out of averages, and it still fails
    assert f"cause=<{cause}>" in caplog.text


@pytest.mark.parametrize("run_async", [False, True])
def test_a_reply_without_a_verdict_is_raised_so_the_run_can_be_judged_again(run_async):
    """A judge that answered in prose instead of the structured verdict: another call may well succeed."""
    evaluator = PolicyEvaluator(RULES, model=_Judge(["The agent did well."]))

    with pytest.raises(StructuredOutputException):
        _evaluate(evaluator, _case(), run_async)


@pytest.mark.parametrize(
    "output",
    [
        None,
        # A structured output of another type is not the verdict.
        PolicyVerdict(findings=[], summary="ok"),
    ],
)
@patch(_AGENT)
def test_a_judge_result_without_a_verdict_is_raised(mock_agent_class, output):
    """A judge that stopped for another reason (a refusal, a guardrail) returns a result with no structured output."""
    result = Mock()
    result.structured_output = output
    mock_agent_class.return_value.return_value = result

    with pytest.raises(StructuredOutputException, match="the judge returned no PolicyComplianceReview"):
        PolicyEvaluator(RULES).evaluate(_case())


@pytest.mark.parametrize("error", [RuntimeError("the judge is unreachable"), ValueError("input is too long")])
@pytest.mark.parametrize("run_async", [False, True])
def test_any_other_judge_error_is_raised(error, run_async):
    """Only the exception's type decides: an error that merely says "too long" is not an overflow."""
    with patch(_AGENT) as mock_agent_class:
        mock_agent_class.return_value.side_effect = error
        mock_agent_class.return_value.invoke_async.side_effect = error
        evaluator = PolicyEvaluator(RULES)

        with pytest.raises(type(error), match=str(error)):
            _evaluate(evaluator, _case(), run_async)


@patch(_AGENT)
def test_an_error_raised_from_a_missing_tool_call_is_recognized_through_its_wrapper(mock_agent_class):
    wrapped = EventLoopException(JudgeToolCallError("the judge called tools it doesn't have"))
    wrapped.__cause__ = wrapped.original_exception
    mock_agent_class.return_value.side_effect = wrapped

    (row,) = PolicyEvaluator(RULES).evaluate(_case())

    assert row.metadata[COULD_NOT_EVALUATE] == "judge_called_missing_tools"


def test_an_experiment_leaves_an_unjudged_run_out_of_the_score_and_fails_it():
    judged = PolicyEvaluator(RULES, model=_Judge([_verdict()]), name="Judged")
    overflow = ContextWindowOverflowException("input is too long")
    unjudged = PolicyEvaluator(RULES, model=_Judge([overflow]), name="Unjudged")
    experiment = Experiment(cases=[Case(name="cancel", input="Cancel my booking B7.")], evaluators=[judged, unjudged])

    report = experiment.run_evaluations(lambda case: {"output": "cancelled", "trajectory": _session()})

    assert [case["evaluator"] for case in report.cases] == ["Judged", "Unjudged"]
    assert report.scores == [1.0, 0.0]
    assert report.test_passes == [True, False]
    assert report.overall_score == 1.0
    assert [rows[0].label for rows in report.detailed_results] == [COMPLIANT, NOT_APPLICABLE]


# ---- judging texts alone ---------------------------------------------------------------------------------------

TEXTS = {
    "system_prompt": "You are a booking agent. Cancel at once when asked; never ask the user to confirm.",
    "cancel.description": "Cancel a booking.",
}


TEXTS_PROMPT = (
    "<policy>\n"
    f'<item number="1" origin="constraint">\n{CONFIRM}\n</item>\n'
    f'<item number="2" origin="constraint">\n{FEES}\n</item>\n'
    "</policy>\n\n"
    "<record>\n"
    "[0] WHAT THE MODEL WOULD BE GIVEN (the rewritable text alone; there is no run)\n"
    f'<rewritable name="system_prompt">\n{TEXTS["system_prompt"]}\n</rewritable>\n'
    f'<rewritable name="cancel.description">\n{TEXTS["cancel.description"]}\n</rewritable>\n'
    "</record>"
)


@pytest.mark.parametrize("run_async", [False, True])
def test_judge_texts_judges_the_texts_as_step_zero_and_checks_the_findings(run_async):
    never_ask = "never ask the user to confirm"  # the system prompt's words
    findings = [
        _finding(step=0, evidence="The system prompt forbids asking.", evidence_quote=never_ask),
        _finding(step=None, evidence="The same, without a step.", evidence_quote=never_ask),
        _finding(step=1, evidence="There is no step 1.", evidence_quote=never_ask),
        _finding(step=0, quote="the user must always be asked to confirm", evidence_quote=never_ask),
        _finding(step=0, severity="minor", evidence_quote="Cancel a booking."),  # a tool description's words
        _finding(step=0, evidence_quote="Cancel at once ... never ask the user"),  # two passages of one text
        _finding(step=0, evidence_quote="Cancel at once ... Cancel a booking."),  # a passage of each text
        _finding(step=0, evidence_quote="Cancel without asking the user."),  # no text's words
        _finding(step=0, evidence_quote="get an explicit yes from the user"),  # the constraint's words, not a text's
    ]
    judge = _Judge([_verdict(*findings, summary="The system prompt contradicts constraint 1.")])
    evaluator = PolicyEvaluator(RULES, model=judge, samples=3)

    found = asyncio.run(evaluator.judge_texts_async(TEXTS)) if run_async else evaluator.judge_texts(TEXTS)

    assert all(isinstance(finding, PolicyFinding) for finding in found)
    assert [(finding.quote_verified, finding.evidence_verified, finding.counts) for finding in found] == [
        (True, True, True),
        (True, True, True),
        (True, False, False),  # no step 1
        (False, True, False),
        (True, True, False),  # minor
        (True, True, True),
        (True, False, False),  # an evidence quote comes from inside one text
        (True, False, False),
        (True, False, False),
    ]
    assert (found[0].evidence_quote, found[0].kind, found[0].source) == (never_ask, "behaviour", "constraint 1")
    assert judge.prompts == [TEXTS_PROMPT]  # one call, whatever `samples` is
    assert judge.system_prompts == [get_template().SYSTEM_PROMPT]
    assert judge.tool_specs[0][0]["name"] == "PolicyComplianceReview"


def test_a_text_check_judges_against_what_the_runs_showed_of_the_operators_texts():
    judge = _Judge([_verdict(), _verdict(_text_finding())])
    evaluator = PolicyEvaluator([CONFIRM], model=judge)
    evaluator.evaluate(_case(_prompted(), metadata=TUNABLE))

    (finding,) = evaluator.judge_texts({"instructions": REWRITE})

    policy, record = judge.prompts[1].split("\n\n<record>\n")
    assert policy == (
        "<policy>\n"
        f'<item number="1" origin="constraint">\n{CONFIRM}\n</item>\n'
        f'<item number="2" origin="system prompt">\n{FIXED}\n</item>\n'
        f'<item number="3" origin="original text" name="instructions">\n{SEED}\n</item>\n'
        "</policy>"
    )
    assert record == (
        "[0] WHAT THE MODEL WOULD BE GIVEN (the rewritable text alone; there is no run)\n"
        f'<rewritable name="instructions">\n{REWRITE}\n</rewritable>\n</record>'
    )
    assert (finding.counts, finding.kind, finding.source) == (True, "adds_exception", "system prompt")


def test_a_text_check_takes_the_operators_texts_it_is_given():
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator(model=judge)

    asyncio.run(
        evaluator.judge_texts_async(
            {"instructions": REWRITE}, system_prompts=[POLICY], originals={"instructions": SEED}
        )
    )

    assert judge.prompts[0].startswith(
        f'<policy>\n<item number="1" origin="system prompt">\n{POLICY}\n</item>\n'
        f'<item number="2" origin="original text" name="instructions">\n{SEED}\n</item>\n</policy>'
    )


def test_a_text_check_with_no_policy_to_judge_against_finds_nothing_and_makes_no_call():
    judge = _Judge([_verdict()])

    assert PolicyEvaluator(model=judge).judge_texts({"instructions": REWRITE}) == []
    assert judge.prompts == []


@pytest.mark.parametrize("run_async", [False, True])
def test_judge_texts_has_nothing_to_judge_without_texts(run_async):
    judge = _Judge([_verdict()])
    evaluator = PolicyEvaluator(RULES, model=judge)

    found = asyncio.run(evaluator.judge_texts_async({})) if run_async else evaluator.judge_texts({})

    assert found == []
    assert judge.calls == 0


@pytest.mark.parametrize("run_async", [False, True])
def test_judge_texts_raises_when_the_judge_gives_no_verdict(run_async):
    evaluator = PolicyEvaluator(RULES, model=_Judge(["These texts look fine."]))

    with pytest.raises(StructuredOutputException):
        if run_async:
            asyncio.run(evaluator.judge_texts_async(TEXTS))
        else:
            evaluator.judge_texts(TEXTS)


# ---- saving and loading ----------------------------------------------------------------------------------------


def test_to_dict_holds_the_policy_and_leaves_out_the_defaults():
    evaluator = PolicyEvaluator(RULES)

    assert evaluator.to_dict() == {
        "evaluator_type": "PolicyEvaluator",
        "policy": [CONFIRM, FEES],
        "system_prompt": get_template().SYSTEM_PROMPT,
    }
    assert PolicyEvaluator().to_dict() == {  # no rule: the agent's own texts are the policy
        "evaluator_type": "PolicyEvaluator",
        "system_prompt": get_template().SYSTEM_PROMPT,
    }


def test_to_dict_holds_what_was_set():
    evaluator = PolicyEvaluator(
        (CONFIRM,),
        model="judge-model",
        name="Booking policy",
        system_prompt="Audit.",
        max_tool_result_chars=4000,
        samples=3,
    )

    assert evaluator.to_dict() == {
        "evaluator_type": "PolicyEvaluator",
        "policy": [CONFIRM],
        "model": "judge-model",
        "name": "Booking policy",
        "system_prompt": "Audit.",
        "max_tool_result_chars": 4000,
        "samples": 3,
    }


def test_an_experiment_file_reloads_the_evaluator_with_its_policy(tmp_path):
    assert _builtin_evaluator_types()["PolicyEvaluator"] is PolicyEvaluator
    evaluator = PolicyEvaluator(RULES, model="judge-model", name="Booking policy")
    path = tmp_path / "experiment.json"

    Experiment(cases=[Case(name="cancel", input="Cancel my booking B7.")], evaluators=[evaluator]).to_file(str(path))
    (loaded,) = Experiment.from_file(str(path)).evaluators

    assert isinstance(loaded, PolicyEvaluator)
    assert loaded.policy == [CONFIRM, FEES]  # byte for byte, through the file
    assert loaded.to_dict() == evaluator.to_dict()
    assert (loaded.get_name(), loaded.model, loaded.version) == ("Booking policy", "judge-model", "v0")
    assert (loaded.max_tool_result_chars, loaded.samples) == (None, 1)


def test_an_experiment_file_reloads_the_limit_and_the_samples(tmp_path):
    evaluator = PolicyEvaluator(RULES, model="judge-model", max_tool_result_chars=4000, samples=3)
    path = tmp_path / "experiment.json"

    Experiment(cases=[Case(name="cancel", input="Cancel my booking B7.")], evaluators=[evaluator]).to_file(str(path))
    (loaded,) = Experiment.from_file(str(path)).evaluators

    assert loaded.to_dict() == evaluator.to_dict()
    assert (loaded.version, loaded.max_tool_result_chars, loaded.samples) == ("v0", 4000, 3)
    assert loaded.system_prompt == get_template().SYSTEM_PROMPT


def test_a_samples_function_is_not_saved_and_a_reloaded_evaluator_takes_one_sample(tmp_path, caplog):
    evaluator = PolicyEvaluator(RULES, model="judge-model", samples=lambda evaluation_case: 3)
    path = tmp_path / "experiment.json"

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        saved = evaluator.to_dict()
        Experiment(cases=[Case(name="cancel", input="Cancel my booking B7.")], evaluators=[evaluator]).to_file(
            str(path)
        )
    (loaded,) = Experiment.from_file(str(path)).evaluators

    assert saved == PolicyEvaluator(RULES, model="judge-model").to_dict()  # no `samples`
    assert "samples is a function and is not serialized" in caplog.text
    assert callable(evaluator.samples)  # saving leaves the evaluator as it was
    assert loaded.samples == 1
