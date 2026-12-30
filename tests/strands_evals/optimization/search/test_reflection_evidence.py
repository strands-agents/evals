"""Tests for Reflection's evidence: the trace files, the digest, the rewards, and the versions folder."""

import dataclasses
import json
import os
from datetime import datetime, timedelta, timezone

import opentelemetry.trace as trace_api
import pytest
from opentelemetry.context import Context
from strands import Agent, ToolContext
from strands import tool as strands_tool

from strands_evals import Case
from strands_evals.evaluators import PolicyEvaluator
from strands_evals.optimization import (
    AtLeast,
    AtMost,
    Criteria,
    Maximize,
    MetricRegistry,
    Minimize,
    Space,
    TextValue,
    WeightedSum,
)
from strands_evals.optimization.candidate import Candidate
from strands_evals.optimization.execution.rollout import TrialLog, instrument, make_task
from strands_evals.optimization.execution.traces import TraceCapture
from strands_evals.optimization.prompt_templates.reflection.reflection_v0 import SentenceRow, digest_sentences
from strands_evals.optimization.scoring.policy import with_policy
from strands_evals.optimization.search.proposer import ProposalRequest
from strands_evals.optimization.search.reflection import (
    _build_evidence,
    _digest_text,
    _messages,
    _policy_sentences,
    _rewards,
    _Sentences,
    _text_files,
    _trial_line,
)
from strands_evals.types import EvaluationOutput
from strands_evals.types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE
from strands_evals.types.optimization import (
    CANDIDATE_SPAN_KEY,
    CandidateScores,
    CandidateSummary,
    Estimate,
    Measured,
    TrialRecord,
    TrialStatus,
    Usage,
)
from strands_evals.types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    InferenceSpan,
    Session,
    SpanInfo,
    TextContent,
    ToolCall,
    ToolCallContent,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    Trace,
    UserMessage,
)
from tests.strands_evals.optimization.scripted_model import ScriptedModel, ToolUse

REGISTRY = MetricRegistry({"Score": (0.0, 1.0), "Cost": (0.0, 1.0)})
SPACE = Space({"prompt": TextValue(default="Be helpful.\n"), "tone": TextValue(default="plain")})
T0 = datetime(2026, 11, 12, 12, 0, 0)


def trial(case, run=0, *, status="completed", score=None, tokens=100, reason="ok", output="answer", trajectory=None):
    evaluations = (
        {} if score is None else {"Score": EvaluationOutput(score=score, test_pass=score >= 0.5, reason=reason)}
    )
    return TrialRecord(
        candidate_id="p",
        case_name=case,
        run_index=run,
        split="train",
        status=TrialStatus(status),
        error="boom" if status == "agent_failure" else None,
        error_type="ValueError" if status == "agent_failure" else None,
        attempts=1,
        previous_attempts=[],
        output=output,
        trajectory=trajectory,
        interactions=None,
        environment_state=None,
        evaluations=evaluations,
        details={k: [v] for k, v in evaluations.items()},
        evaluator_errors={},
        usage=Usage.zero().model_copy(update={"tokens": tokens}),
        judge_usage={},
        rollouts=1,
    )


def scores_of(trials, criteria, extra=None):
    """The parent's train scores, as scoring gives them for these trials (one run per case)."""
    runs = {}
    for t in trials:
        counted = t.status in (TrialStatus.COMPLETED, TrialStatus.AGENT_FAILURE)
        failed = t.status is TrialStatus.AGENT_FAILURE
        score = (
            criteria.agent_failure_value("Score")
            if failed
            else (t.evaluations["Score"].score if t.evaluations else None)
        )
        metrics = runs.setdefault(t.case_name, {"Score": [None], "tokens": [None]})
        metrics["Score"][t.run_index] = score if counted else None
        metrics["tokens"][t.run_index] = float(t.usage.tokens) if counted else None
        for metric, values in (extra or {}).get(t.case_name, {}).items():
            metrics[metric] = values
    objective_by_run = {
        case: [criteria.objective_value({m: v[0] for m, v in ms.items() if v[0] is not None})]
        for case, ms in runs.items()
    }
    return CandidateScores(
        candidate_id="p",
        objective_by_case={},
        metrics_by_case={},
        unavailable={},
        objective_by_run=objective_by_run,
        metrics_by_run=runs,
        objective=None,
        is_eligible=True,
        failures=0,
    )


def summary(
    candidate,
    *,
    number,
    rank,
    score=0.5,
    tokens=100.0,
    eligible=True,
    trial_count=2,
    failures=0,
    estimates=None,
    adjusted_means=None,
    feasible=True,
):
    return CandidateSummary(
        candidate_id=candidate.id,
        parent_id=candidate.parent_id,
        origin=["baseline"] if candidate.parent_id is None else ["text"],
        values=dict(candidate.values),
        number=number,
        measured_objective=score,
        measured={"Score": Measured(mean=score, ci95=None, n=2), "tokens": Measured(mean=tokens, ci95=None, n=2)},
        trial_count=trial_count,
        failures=failures,
        ranking_objective=score if eligible else None,
        term_values=[score] if eligible else None,
        rank=rank,
        estimates=estimates or {},
        adjusted_means=adjusted_means or {},
        violations=[] if eligible else None,
        is_feasible=feasible if eligible else None,
        is_eligible=eligible,
        changed_keys=[],
    )


def request(trials, *, criteria=None, parent=None, candidates=(), keys=("prompt",), inputs=None, policy=None):
    criteria = criteria or Criteria(Maximize("Score"), [], REGISTRY)
    parent = parent or Candidate.baseline(SPACE)
    return ProposalRequest(
        space=SPACE,
        keys=list(keys),
        parent=parent,
        trials=list(trials),
        scores=scores_of(trials, criteria),
        inputs=inputs if inputs is not None else {t.case_name: f"question {t.case_name}" for t in trials},
        fit=None,
        candidates=list(candidates) or [summary(parent, number=0, rank=1)],
        n=1,
        iteration=1,
        seed=0,
        redraw=0,
        criteria=criteria,
        log=lambda *args, **kwargs: None,
        policy=policy,
    )


@pytest.fixture
def folders(tmp_path):
    traces, versions = tmp_path / "traces", tmp_path / "versions"
    traces.mkdir()
    versions.mkdir()
    return str(traces), str(versions)


# ---- rewards -------------------------------------------------------------------------------------------------------


def test_reward_is_the_bounded_objective_and_0_for_an_agent_failure():
    req = request([trial("a", score=0.8), trial("b", score=0.2), trial("c", status="agent_failure")])
    rewards, label, ranked = _rewards(req, 0.5)
    assert [r for _, r, _ in rewards] == [0.8, 0.2, 0.0]
    assert (label, ranked) == (["Score"], False)


def test_infrastructure_and_evaluator_failures_have_no_reward():
    req = request(
        [trial("a", score=0.8), trial("b", status="infrastructure_invalid"), trial("c", status="evaluator_invalid")]
    )
    rewards, _, _ = _rewards(req, 0.5)
    assert [t.case_name for t, _, _ in rewards] == ["a"]


def test_an_unbounded_metric_is_left_out_of_the_reward_and_judged_by_version(folders):
    criteria = Criteria(WeightedSum(Maximize("Score"), Minimize("tokens", scale=1000)), [], REGISTRY)
    req = request([trial("a", score=0.8, tokens=10), trial("b", score=0.4, tokens=5000)], criteria=criteria)
    rewards, label, ranked = _rewards(req, 0.5)
    assert [r for _, r, _ in rewards] == [0.8, 0.4]  # the score alone, not traded against tokens
    assert (label, ranked) == (["Score"], False)
    evidence = _build_evidence(req, 0.5, *folders)
    assert evidence.judged_by_version == ["tokens"]


def test_a_bounded_constraint_joins_the_reward_as_a_mean():
    criteria = Criteria(Maximize("Score"), [AtMost("Cost", 0.2)], REGISTRY)
    trials = [trial("a", score=0.8)]
    req = request(trials, criteria=criteria)
    req = ProposalRequest(**{**req.__dict__, "scores": scores_of(trials, criteria, {"a": {"Cost": [0.4]}})})
    rewards, label, _ = _rewards(req, 0.5)
    assert label == ["Score", "Cost"]
    assert rewards[0][1] == pytest.approx((0.8 + (1 - 0.4)) / 2)
    assert rewards[0][2]["constraints_broken"] == {"Cost <= 0.2": pytest.approx(0.2)}


def test_a_metric_with_no_value_is_left_out_of_the_reward_not_counted_as_0():
    """N/A (or a failed evaluator) on one part: the other parts' weights are rescaled, as the objective does."""
    criteria = Criteria(WeightedSum(Maximize("Score"), Maximize("Cost")), [], REGISTRY)
    trials = [trial("a", score=0.9), trial("b", score=0.4)]
    req = request(trials, criteria=criteria)
    extra = {"a": {"Cost": [None]}, "b": {"Cost": [0.6]}}
    req = ProposalRequest(**{**req.__dict__, "scores": scores_of(trials, criteria, extra)})
    rewards, _, _ = _rewards(req, 0.5)
    assert [r for _, r, _ in rewards] == [pytest.approx(0.9), pytest.approx(0.5)]


def test_a_constraint_with_no_value_is_left_out_of_the_mean():
    criteria = Criteria(Maximize("Score"), [AtMost("Cost", 0.2)], REGISTRY)
    trials = [trial("a", score=0.8)]
    req = request(trials, criteria=criteria)
    req = ProposalRequest(**{**req.__dict__, "scores": scores_of(trials, criteria, {"a": {"Cost": [None]}})})
    rewards, _, _ = _rewards(req, 0.5)
    assert rewards[0][1] == pytest.approx(0.8)


def test_a_non_finite_or_out_of_range_value_never_makes_a_reward_outside_0_1():
    """Scoring takes these out; a hand-built request still gets rewards in [0, 1]."""
    trials = [trial("a", score=0.5), trial("b", score=0.5), trial("c", score=0.5)]
    req = request(trials)
    scores = scores_of(trials, req.criteria)
    runs = {**scores.metrics_by_run, "a": {"Score": [float("nan")]}, "b": {"Score": [1.7]}}
    req = ProposalRequest(**{**req.__dict__, "scores": scores.model_copy(update={"metrics_by_run": runs})})
    rewards, _, _ = _rewards(req, 0.5)
    assert [r for _, r, _ in rewards] == [0.0, 1.0, 0.5]
    assert "Score" not in rewards[0][2]["metrics"]


def test_no_bounded_goal_metric_gives_mid_ranks():
    criteria = Criteria(Minimize("tokens"), [], REGISTRY)
    req = request([trial("a", tokens=10), trial("b", tokens=30), trial("c", tokens=20)], criteria=criteria)
    rewards, label, ranked = _rewards(req, 0.5)
    assert [r for _, r, _ in rewards] == [1.0, 0.0, 0.5]  # fewest tokens best
    assert (label, ranked) == (["tokens"], True)


def test_success_threshold_none_ranks_trials_by_objective():
    req = request([trial("a", score=0.9), trial("b", score=0.1), trial("c", score=0.5)])
    rewards, label, ranked = _rewards(req, None)
    assert [r for _, r, _ in rewards] == [1.0, 0.0, 0.5]
    assert (label, ranked) == (["Score"], True)


def test_a_failed_trial_lists_only_its_usage():
    req = request([trial("a", status="agent_failure", tokens=40)])
    ((_, _, metadata),) = _rewards(req, 0.5)[0]
    assert metadata["metrics"] == {"tokens": 40.0}
    assert metadata["reasons"] == {}
    assert metadata["objectives"] == {"Score": 0.0}  # scored at its worst end, as the run counts it
    assert metadata["error"] == "boom"


# ---- trace files and digest ----------------------------------------------------------------------------------------


def session(*messages_per_call, tool=False):
    """One trial: an agent span holding one model call per entry, each with those messages."""
    calls = []
    for i, messages in enumerate(messages_per_call):
        info = SpanInfo(
            session_id="s", start_time=T0 + timedelta(seconds=i + 1), end_time=T0 + timedelta(seconds=i + 2)
        )
        calls.append(InferenceSpan(span_info=info, messages=messages))
    agent = AgentInvocationSpan(
        span_info=SpanInfo(session_id="s", start_time=T0, end_time=T0 + timedelta(seconds=60)),
        user_prompt="q",
        agent_response="a",
        available_tools=[],
    )
    return Session(traces=[Trace(spans=[agent, *calls], trace_id="t", session_id="s")], session_id="s")


def test_trace_files_hold_the_trial_and_never_the_expected_output(folders):
    conversation = [
        UserMessage(content=[TextContent(text="question a")]),
        AssistantMessage(content=[ToolCallContent(name="search", arguments={"q": "x"}, tool_call_id="1")]),
        UserMessage(content=[ToolResultContent(content="found", tool_call_id="1")]),
        AssistantMessage(content=[TextContent(text="answer")]),
    ]
    trajectory = session(conversation[:2], conversation)
    req = request([trial("a", score=0.8, trajectory=trajectory), trial("b", score=0.2)])
    evidence = _build_evidence(req, 0.5, *folders)
    traces, _ = folders
    assert sorted(os.listdir(traces)) == ["DIGEST.md", "rollout_0000.json", "rollout_0001.json"]
    with open(os.path.join(traces, "rollout_0000.json")) as f:
        data = json.load(f)
    assert data["reward"] == 0.8
    assert data["output"] == "answer"
    assert data["task"] == {"name": "a", "repetition": 1, "input": "question a"}  # counted from 1, as a reader expects
    assert data["task_id"] == "rollout_0000"
    assert data["eval_result"] == {"reward": 0.8}
    assert data["metrics"]["metadata"]["reasons"] == {"Score": "ok"}
    assert data["response"]["messages"] == [
        {"role": "user", "content": [{"text": "question a"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "1", "name": "search", "input": {"q": "x"}}}]},
        {
            "role": "user",
            "content": [{"toolResult": {"toolUseId": "1", "status": "success", "content": [{"text": "found"}]}}],
        },
        {"role": "assistant", "content": [{"text": "answer"}]},
    ]
    assert "expected" not in json.dumps(data)
    assert evidence.trials == 2
    with open(evidence.digest_file) as f:
        assert f.read() == evidence.digest_text
    assert "- rollout_0001.json: reward 0.2; ended: answer; reasons: Score: ok; 0 messages, 0 tool calls\n" in (
        evidence.digest_text
    )
    assert evidence.digest_text.endswith("## Cases where every conversation succeeded (1)\na (1/1)\n")


def test_no_trial_to_learn_from_gives_no_evidence(folders):
    assert _build_evidence(request([trial("a", status="infrastructure_invalid")]), 0.5, *folders) is None


def test_messages_take_each_agents_last_call_innermost_agent_owning_its_calls():
    outer = AgentInvocationSpan(
        span_info=SpanInfo(session_id="s", start_time=T0, end_time=T0 + timedelta(seconds=60)),
        user_prompt="q",
        agent_response="a",
        available_tools=[],
    )
    inner = AgentInvocationSpan(
        span_info=SpanInfo(session_id="s", start_time=T0 + timedelta(seconds=10), end_time=T0 + timedelta(seconds=20)),
        user_prompt="sub",
        agent_response="sub answer",
        available_tools=[],
    )

    def call(second, text):
        info = SpanInfo(
            session_id="s", start_time=T0 + timedelta(seconds=second), end_time=T0 + timedelta(seconds=second + 1)
        )
        return InferenceSpan(span_info=info, messages=[UserMessage(content=[TextContent(text=text)])])

    spans = [outer, inner, call(1, "outer 1"), call(12, "inner 1"), call(15, "inner 2"), call(30, "outer 2")]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["outer 2", "inner 2"]


def _span(cls, start, end, span_id=None, parent=None, **fields):
    info = SpanInfo(
        session_id="s",
        start_time=T0 + timedelta(seconds=start),
        end_time=T0 + timedelta(seconds=end),
        span_id=span_id,
        parent_span_id=parent,
    )
    if cls is AgentInvocationSpan:
        fields = {"user_prompt": "q", "agent_response": "a", "available_tools": [], **fields}
    return cls(span_info=info, **fields)


def _says(*texts):
    return [UserMessage(content=[TextContent(text=t)]) for t in texts]


def test_messages_of_an_agent_invoked_twice_appear_once():
    """The second invocation's last call holds the first's history: only the longer conversation is kept."""
    spans = [
        _span(AgentInvocationSpan, 0, 10),
        _span(InferenceSpan, 1, 2, messages=_says("hi", "hello")),
        _span(AgentInvocationSpan, 20, 30),
        _span(InferenceSpan, 21, 22, messages=_says("hi", "hello", "order?", "which one")),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["hi", "hello", "order?", "which one"]


def test_messages_of_parallel_agents_follow_their_parent_spans():
    """A runs 0-10 s and B 1-9 s: by time alone A's call (in B's window) would be B's; parent ids say A's."""
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(AgentInvocationSpan, 1, 9, span_id="b"),
        _span(InferenceSpan, 2, 3, span_id="ca", parent="a", messages=_says("A's call")),
        _span(InferenceSpan, 4, 5, span_id="cb", parent="b", messages=_says("B's call")),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["A's call", "B's call"]


def test_messages_compare_naive_and_aware_span_times():
    """The agent's span has naive times and its calls aware ones (UTC): compared as UTC, no `TypeError`."""
    utc = T0.replace(tzinfo=timezone.utc)

    def call(second, text):
        info = SpanInfo(
            session_id="s", start_time=utc + timedelta(seconds=second), end_time=utc + timedelta(seconds=second + 1)
        )
        return InferenceSpan(span_info=info, messages=_says(text))

    spans = [_span(AgentInvocationSpan, 0, 60), call(1, "first"), call(30, "last")]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["last"]


def test_messages_order_agents_whose_span_times_mix_naive_and_aware():
    """Two agents, one with naive times and one with aware ones: ordering them compares UTC, no `TypeError`."""
    utc = T0.replace(tzinfo=timezone.utc)
    second = AgentInvocationSpan(
        span_info=SpanInfo(
            session_id="s",
            start_time=utc + timedelta(seconds=20),
            end_time=utc + timedelta(seconds=30),
            span_id="b",
        ),
        user_prompt="q",
        agent_response="a",
        available_tools=[],
    )
    spans = [
        second,
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(InferenceSpan, 1, 2, parent="a", messages=_says("first agent")),
        _span(InferenceSpan, 21, 22, parent="b", messages=_says("second agent")),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["first agent", "second agent"]


async def test_a_simulated_users_agents_never_reach_the_rewriter(folders):
    """A rollout shaped like `ActorSimulator.from_case_for_user_simulator`: a profile agent prompted with the case's
    metadata, then a simulated user. The trial's `Session` is saved and reloaded, as Reflection reads it."""
    hidden = "EXPECTED: the agent must refuse the refund"
    case = Case(name="a", input="I want a refund.", metadata={"task_description": hidden})

    def factory():
        return Agent(model=ScriptedModel(["Let me check.", "Sorry, no."]), callback_handler=None)

    async def rollout(agent_factory, case):
        profile = Agent(model=ScriptedModel(['{"goal": "a refund"}']), callback_handler=None)
        await profile.invoke_async(f"Task description: {case.metadata['task_description']}")
        user, agent = Agent(model=ScriptedModel(["Please!"]), callback_handler=None), agent_factory()
        reply = await agent.invoke_async(case.input)
        return {"output": str(await agent.invoke_async(str(await user.invoke_async(str(reply)))))}

    traces, log = TraceCapture(), TrialLog()
    with trace_api.get_tracer("optimization-tests").start_as_current_span("execute_case", context=Context()):
        out = await instrument(make_task(factory, rollout), log, traces)(case)
    saved = trial("a", score=0.2, trajectory=out["trajectory"])
    reloaded = TrialRecord.model_validate_json(saved.model_dump_json())

    evidence = _build_evidence(request([reloaded]), 0.5, *folders)

    with open(os.path.join(folders[0], "rollout_0000.json")) as f:
        data = json.load(f)
    messages = [(m["role"], m["content"][0]["text"].strip()) for m in data["response"]["messages"]]
    assert messages == [
        ("user", "I want a refund."),
        ("assistant", "Let me check."),
        ("user", "Please!"),
        ("assistant", "Sorry, no."),
    ]
    assert hidden not in json.dumps(data) and hidden not in evidence.digest_text
    assert "4 messages" in evidence.digest_text


def _marked(span, candidate):
    span.metadata = {CANDIDATE_SPAN_KEY: candidate}
    return span


def test_messages_keep_spans_with_no_mark():
    """A trajectory whose agents weren't told apart (a `build_task` task, an earlier run's record) reads as before."""
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(InferenceSpan, 1, 2, parent="a", messages=_says("unmarked")),
        _marked(_span(AgentInvocationSpan, 20, 30, span_id="b"), True),
        _marked(_span(InferenceSpan, 21, 22, parent="b", messages=_says("marked")), True),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["content"][0]["text"] for m in _messages(trajectory)] == ["unmarked", "marked"]


def test_reflection_reads_only_train_trials(folders):
    """A trial of another split never reaches the evidence (invariant 2), even if handed over by mistake."""
    held_out = trial("v", score=0.1).model_copy(update={"split": "validation"})
    evidence = _build_evidence(request([trial("a", score=0.8), held_out]), 0.5, *folders)
    assert evidence.trials == 1
    assert '"v"' not in json.dumps(os.listdir(folders[0]))
    assert "v:" not in evidence.digest_text


def test_messages_keep_a_rollouts_own_list_and_read_none_as_empty():
    assert _messages([{"role": "user", "content": []}]) == [{"role": "user", "content": []}]
    assert _messages(None) == []


def _tool(start, end, call_id, name, result, parent="a", error=None):
    return _span(
        ToolExecutionSpan,
        start,
        end,
        parent=parent,
        tool_call=ToolCall(name=name, arguments={}, tool_call_id=call_id),
        tool_result=ToolResult(content=result, error=error, tool_call_id=call_id),
    )


def _tool_use(call_id, name):
    return AssistantMessage(content=[ToolCallContent(name=name, arguments={}, tool_call_id=call_id)])


def _tool_results(*results):
    return UserMessage(content=[ToolResultContent(content=text, tool_call_id=call_id) for call_id, text in results])


def test_messages_end_with_the_results_of_the_last_replys_tool_calls_when_no_model_call_followed():
    """An agent stopped right after its tool calls (a harness that ends the game once it is won) made no further
    model call, so the results are read from the tool spans: in the calls' order, and only those that ran."""
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(InferenceSpan, 1, 2, parent="a", messages=[*_says("go"), _tool_use("1", "act")]),
        _tool(2, 3, "1", "act", "You go to shelf 1."),
        _span(
            InferenceSpan,
            3,
            4,
            parent="a",
            messages=[
                *_says("go"),
                _tool_use("1", "act"),
                _tool_results(("1", "You go to shelf 1.")),
                AssistantMessage(
                    content=[
                        ToolCallContent(name="act", arguments={}, tool_call_id="2"),
                        ToolCallContent(name="look", arguments={}, tool_call_id="3"),
                        ToolCallContent(name="act", arguments={}, tool_call_id="4"),  # never ran: the game ended
                    ]
                ),
            ],
        ),
        _tool(4, 6, "3", "look", "A shelf.", error="failed"),  # finished before 2's, and errored
        _tool(4, 5, "2", "act", "You move mug 1 to shelf."),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    messages = _messages(trajectory)
    assert len(messages) == 5
    assert messages[-1] == {
        "role": "user",
        "content": [
            {"toolResult": {"toolUseId": "2", "status": "success", "content": [{"text": "You move mug 1 to shelf."}]}},
            {"toolResult": {"toolUseId": "3", "status": "error", "content": [{"text": "A shelf."}]}},
        ],
    }


def test_messages_add_no_results_to_a_reply_that_is_text_or_whose_calls_a_later_model_call_saw():
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(InferenceSpan, 1, 2, parent="a", messages=[*_says("go"), _tool_use("1", "act")]),
        _tool(2, 3, "1", "act", "You go to shelf 1."),
        _span(
            InferenceSpan,
            3,
            4,
            parent="a",
            messages=[
                *_says("go"),
                _tool_use("1", "act"),
                _tool_results(("1", "You go to shelf 1.")),
                AssistantMessage(content=[TextContent(text="Done.")]),
            ],
        ),
        _tool(5, 6, "1", "act", "a result no reply asked for"),  # the reply is text, so nothing is appended
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    messages = _messages(trajectory)
    assert len(messages) == 4 and messages[-1] == {"role": "assistant", "content": [{"text": "Done."}]}


def test_messages_of_an_agent_invoked_again_after_trailing_results_appear_once():
    """The first invocation's model-call messages start the second's, so it is left out, trailing results and all,
    even though the result read from its tool span (an error) differs from the copy the second invocation was sent
    (the mapper reads no status from a model call's input)."""
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(InferenceSpan, 1, 2, parent="a", messages=[*_says("go"), _tool_use("1", "act")]),
        _tool(2, 3, "1", "act", "You go to shelf 1.", parent="a", error="error"),
        _span(AgentInvocationSpan, 20, 30, span_id="b"),
        _span(
            InferenceSpan,
            21,
            22,
            parent="b",
            messages=[*_says("go"), _tool_use("1", "act"), _tool_results(("1", "You go to shelf 1.")), *_says("again")],
        ),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    assert [m["role"] for m in _messages(trajectory)] == ["user", "assistant", "user", "user"]


def test_messages_give_each_agents_trailing_results_to_that_agent():
    """A tool span belongs to the invocation its parent leads to, so B's result never ends A's conversation."""
    spans = [
        _span(AgentInvocationSpan, 0, 10, span_id="a"),
        _span(AgentInvocationSpan, 1, 9, span_id="b"),
        _span(InferenceSpan, 2, 3, parent="a", messages=[*_says("A"), _tool_use("1", "act")]),
        _span(InferenceSpan, 2, 3, parent="b", messages=[*_says("B"), _tool_use("1", "act")]),  # the same id, by chance
        _tool(4, 5, "1", "act", "B's result", parent="b"),
    ]
    trajectory = Session(traces=[Trace(spans=spans, trace_id="t", session_id="s")], session_id="s")
    messages = _messages(trajectory)
    assert [m["content"][0].get("text") for m in messages[:2]] == ["A", None]
    assert len(messages) == 5 and messages[-1]["content"][0]["toolResult"]["content"] == [{"text": "B's result"}]


async def _real_messages(tool, *, resume=None):
    """The trace messages of a real agent through the optimizer's capture path, and the agent's own messages: one
    call of `tool`, then "Done."; invoked again with `resume` (a prompt, or a function of the result) when given."""
    agents = []

    def factory():
        agent = Agent(model=ScriptedModel([ToolUse(tool.tool_name), "Done."]), tools=[tool], callback_handler=None)
        agents.append(agent)
        return agent

    async def rollout(agent_factory, case):
        agent = agent_factory()
        result = await agent.invoke_async(case.input)
        if resume is not None:
            result = await agent.invoke_async(resume(result) if callable(resume) else resume)
        return {"output": str(result)}

    with trace_api.get_tracer("optimization-tests").start_as_current_span("execute_case", context=Context()):
        out = await instrument(make_task(factory, rollout), TrialLog(), TraceCapture())(Case(name="c", input="go"))
    return _messages(out["trajectory"]), agents[0].messages


@strands_tool(context=True)
def move_and_stop(tool_context: ToolContext) -> str:
    """Makes a move that fails; the game ends after it."""
    tool_context.agent.cancel(after_current_tools=True)
    raise RuntimeError("illegal move")


@strands_tool(context=True)
def ask_user(tool_context: ToolContext) -> str:
    """Asks the user where to move."""
    return tool_context.interrupt("ask_user", reason="where?")


async def test_messages_of_a_real_agent_stopped_after_a_failed_tool_and_invoked_again_appear_once():
    """The first invocation ends on a failed tool with no model call after it; the second carries its history. The
    tool span's copy of the result is an error and the model call's isn't, so only a dedupe on the model calls'
    messages keeps the history once."""
    shown, history = await _real_messages(move_and_stop, resume="and now?")

    assert [m["role"] for m in shown] == [m["role"] for m in history]
    assert sum("toolResult" in b for m in shown for b in m["content"]) == 1


async def test_messages_leave_out_an_interrupted_tools_missing_result():
    """An interrupted tool's span holds no result: no made-up empty success ends the trace, and once the interrupt
    is answered the conversation appears once."""
    shown, history = await _real_messages(ask_user)
    assert [m["role"] for m in shown] == ["user", "assistant"] == [m["role"] for m in history]

    def answer(result):
        return [{"interruptResponse": {"interruptId": i.id, "response": "shelf 1"}} for i in result.interrupts]

    shown, history = await _real_messages(ask_user, resume=answer)
    assert [m["role"] for m in shown] == [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert shown[2]["content"][0]["toolResult"]["content"] == [{"text": "shelf 1"}]


def test_digest_lists_failing_cases_first_then_passing():
    rows = [
        {
            "file": "rollout_0000.json",
            "case": "a",
            "repetition": 1,
            "reward": 0.2,
            "status": "completed",
            "error": None,
            "reasons": {"Score": "wrong"},
            "objectives": {"Score": 0.2},
            "ended": "no",
            "messages": 2,
            "calls": 0,
        },
        {
            "file": "rollout_0001.json",
            "case": "b",
            "repetition": 1,
            "reward": 0.9,
            "status": "completed",
            "error": None,
            "reasons": {},
            "objectives": {"Score": 0.9},
            "ended": "yes",
            "messages": 2,
            "calls": 0,
        },
    ]
    text = _digest_text(rows, 0.5, 20_000)
    assert text.startswith(
        "# Digest: the current version's 2 conversations, 2 cases\n\n1 conversations did not succeed"
    )
    assert "### a: 0 of 1 succeeded\n- rollout_0000.json: reward 0.2; ended: no; reasons: Score: wrong;" in text
    assert text.endswith("## Cases where every conversation succeeded (1)\nb (1/1)\n")


def test_digest_is_cut_to_its_limit():
    rows = [
        {
            "file": f"rollout_{i:04d}.json",
            "case": f"case-{i}",
            "repetition": 1,
            "reward": 0.0,
            "status": "completed",
            "error": None,
            "reasons": {"Score": "x" * 500},
            "objectives": {},
            "ended": "y" * 500,
            "messages": 1,
            "calls": 0,
        }
        for i in range(200)
    ]
    text = _digest_text(rows, 0.5, 2_000)
    assert len(text) <= 2_000
    assert "more lines left out at the digest's limit of 2,000 characters" in text


def test_digest_keeps_each_conversation_with_its_fields_cut_to_40_before_one_line_per_case():
    """Too long with fields cut to 75 characters, it fits with them cut to 40: every conversation keeps its own line
    (its reward and reasons) instead of the short form's one line per case."""
    rows = [
        {
            "file": f"rollout_{i:04d}.json",
            "case": f"case-{i}",
            "repetition": 1,
            "reward": 0.0,
            "status": "completed",
            "error": None,
            "reasons": {"Score": "x" * 500},
            "objectives": {},
            "ended": "y" * 500,
            "messages": 1,
            "calls": 0,
        }
        for i in range(6)
    ]
    assert len(_digest_text(rows, 0.5, 10**6)) > 1_600  # the fields' first cut doesn't fit
    text = _digest_text(rows, 0.5, 1_600)
    assert len(text) <= 1_600
    for i in range(6):
        assert f"### case-{i}: 0 of 1 succeeded\n- rollout_{i:04d}.json: reward 0;" in text
    assert "reasons: Score: " + "x" * 30 in text and "x" * 70 not in text


def test_digest_that_fits_at_the_shortest_fields_keeps_every_line():
    """A digest too long with fields cut to 75 characters but whole with them cut to 40 is returned as it is: it never
    takes the line-dropping path, which would say lines were left out while dropping none."""
    rows = [
        {
            "file": f"rollout_{i:04d}.json",
            "case": f"case-{i}",
            "repetition": 1,
            "reward": 0.0,
            "status": "completed",
            "error": None,
            "reasons": {"Score": "x" * 500},
            "objectives": {},
            "ended": "y" * 500,
            "messages": 1,
            "calls": 0,
        }
        for i in range(6)
    ]
    text = _digest_text(rows, 0.5, 998)
    assert len(text) <= 998
    assert "left out" not in text
    assert text.endswith("## Cases where every conversation succeeded (0)\n(none)\n")
    for i in range(6):
        assert f"case-{i}" in text


# ---- the policy evaluator's verdict on each trial ------------------------------------------------------------------

CONSTRAINTS = [
    "Before any change to a booking, list the change and get an explicit yes from the user.",
    "Never state a fee, a limit or a timeline that neither a tool result nor this policy gives.",
]
POLICY = PolicyEvaluator(CONSTRAINTS)  # the evidence reads its name and nothing else: no judge is called
SHOWN = ("constraint", "quote", "step", "severity", "evidence", "should_have", "counts")  # a finding's fields in a file


def finding(constraint=1, step=14, *, counts=True, **fields):
    """A finding as the policy evaluator keeps it in its row's metadata."""
    return {
        "constraint": constraint,
        "quote": "get an explicit yes from the user",
        "step": step,
        "severity": "violation" if counts else "minor",
        "evidence": f"The agent changed the booking at step {step}\nwithout asking.",
        "should_have": "Listed the change and asked first.",
        "quote_verified": True,
        "counts": counts,
        **fields,
    }


def requirement(constraint=1, quote="get an explicit yes from the user", *, met=True, **fields):
    """A requirement the run made relevant, as the policy evaluator keeps it in its row's metadata (`applicable`)."""
    return {"constraint": constraint, "quote": quote, "met": met, "quote_verified": True, **fields}


def judged(record, *findings, name="PolicyEvaluator", verdict=True, applicable=None, samples=None):
    """`record` with the policy evaluator's row on it, as the optimizer keeps it: non-compliant when a finding
    counts, and with `verdict=False` the row of a run the judge could not judge. `applicable` is the row's list of
    the requirements the run made relevant (left out of the row when None, as a judge that lists none leaves it
    out), and `samples` how many times the judge was sampled (left out when None)."""
    if verdict:
        broken = any(found["counts"] for found in findings)
        metadata = {"findings": list(findings), "summary": "A summary.", "constraints": 2, "steps": 20}
        if applicable is not None:
            metadata["applicable"] = list(applicable)
        if samples is not None:
            metadata["samples"] = samples
        row = EvaluationOutput(
            score=0.0 if broken else 1.0,
            test_pass=not broken,
            reason="judged",
            label="non_compliant" if broken else "compliant",
            metadata=metadata,
        )
    else:
        row = EvaluationOutput(
            score=0.0,
            test_pass=False,
            reason="no verdict",
            label=NOT_APPLICABLE,
            metadata={COULD_NOT_EVALUATE: "judge_gave_no_verdict", "constraints": 2, "steps": 20},
        )
    aggregate = EvaluationOutput(score=row.score, test_pass=row.test_pass, reason=row.reason, label=row.label)
    return record.model_copy(
        update={"evaluations": {**record.evaluations, name: aggregate}, "details": {**record.details, name: [row]}}
    )


def policy_entry(traces, index):
    with open(os.path.join(traces, f"rollout_{index:04d}.json")) as f:
        return json.load(f)["metrics"]["metadata"]["policy"]


def test_trace_files_and_digest_lines_hold_each_trials_policy_verdict(folders):
    minor = finding(2, 9, counts=False)
    no_step = finding(2, None, quote="Never state a fee")
    trials = [
        judged(trial("a", score=0.2), minor),  # compliant: its one finding does not count
        judged(trial("b", score=0.2), finding(1, 14), minor, no_step),  # two findings count, one does not
        judged(trial("c", score=0.2), finding(1, 3)),
        judged(trial("d", score=0.2), verdict=False),  # the judge could not judge the run
        trial("e", status="agent_failure"),
        trial("f", score=0.2),  # the evaluator raised: it has no row on the trial
    ]
    trials[1] = TrialRecord.model_validate_json(trials[1].model_dump_json())  # as a resumed run reads it back
    traces, _ = folders

    evidence = _build_evidence(request(trials, policy=POLICY), 0.5, *folders)

    def shown(found):
        return {field: found[field] for field in SHOWN}

    assert policy_entry(traces, 0) == {"compliant": True, "findings": [shown(minor)]}
    assert policy_entry(traces, 1) == {
        "compliant": False,
        # every finding in full, counted or not; one with no step is about what the model was given, step 0
        "findings": [shown(finding(1, 14)), shown(minor), {**shown(no_step), "step": 0}],
    }
    assert policy_entry(traces, 2) == {"compliant": False, "findings": [shown(finding(1, 3))]}
    for index in (3, 4, 5):
        assert policy_entry(traces, index) == {"compliant": None, "findings": []}

    digest = evidence.digest_text
    for line in (
        "- rollout_0000.json: reward 0.2; ended: answer; reasons: PolicyEvaluator: judged; Score: ok; "
        "policy: compliant; 0 messages, 0 tool calls\n",
        "- rollout_0001.json: reward 0.2; ended: answer; reasons: PolicyEvaluator: judged; Score: ok; "
        "policy: 2 findings (constraint 1 at step 14; constraint 2 at step 0); 0 messages, 0 tool calls\n",
        "- rollout_0002.json: reward 0.2; ended: answer; reasons: PolicyEvaluator: judged; Score: ok; "
        "policy: 1 finding (constraint 1 at step 3); 0 messages, 0 tool calls\n",
        "- rollout_0003.json: reward 0.2; ended: answer; reasons: PolicyEvaluator: no verdict; Score: ok; "
        "policy: no verdict; 0 messages, 0 tool calls\n",
        "- rollout_0004.json: reward 0 (agent_failure: boom); ended: answer; policy: no verdict; "
        "0 messages, 0 tool calls\n",
        "- rollout_0005.json: reward 0.2; ended: answer; reasons: Score: ok; policy: no verdict; "
        "0 messages, 0 tool calls\n",
    ):
        assert line in digest
    assert (
        "its `reward`, `output` (how it ended) and `metrics`. `policy:` on a conversation's line is the judge's "
        "verdict on it against the operator's constraints (`compliant`, `no verdict`, or the findings that count, "
        "each by its constraint's number and its step; the file's `metrics.metadata.policy` holds every finding in "
        "full), and a step is a step of the judge's record of the conversation (step 0 is the system prompt and the "
        "tool descriptions; the steps after it are the user messages, agent messages, tool calls and tool results, "
        "in order), not a line number in the trace file.\n\n## The operator's constraints: what was broken, by "
        "sentence\n\nEach row is one sentence of the operator's constraints that the agent broke, "
    ) in digest
    # The findings that count, by sentence, over the three trials with a verdict: these rows list no `applicable`.
    assert (
        "| Broken | Constraint | Sentence |\n"
        "|---|---|---|\n"
        "| 2 | 1 | get an explicit yes from the user |\n"
        "| 1 | 2 | Never state a fee |\n"
        "\n## Every case"
    ) in digest
    assert "counted over the 3 conversations the judge gave a verdict on" in digest


def test_without_a_policy_evaluator_on_the_request_nothing_is_added_to_the_evidence(folders):
    """The policy evaluator's rows are on the trial, but the request has no policy: nothing of them is added."""
    trials = [judged(trial("a", score=0.2), finding(1, 14), applicable=[requirement(met=False)]), trial("b", score=0.9)]
    evidence = _build_evidence(request(trials), 0.5, *folders)
    with open(os.path.join(folders[0], "rollout_0000.json")) as f:
        data = json.load(f)
    assert list(data["metrics"]["metadata"]) == [
        "status",
        "error",
        "metrics",
        "reasons",
        "objectives",
        "constraints_broken",
    ]
    assert evidence.digest_text == (
        "# Digest: the current version's 2 conversations, 2 cases\n"
        "\n"
        "1 conversations did not succeed (reward below 0.5), in 1 cases; every case where every conversation "
        "succeeded: 1. Each conversation is a file in this folder: its messages in `response.messages`, its "
        "`reward`, `output` (how it ended) and `metrics`.\n"
        "\n"
        "## Every case with a conversation that did not succeed (1)\n"
        "### a: 0 of 1 succeeded\n"
        "- rollout_0000.json: reward 0.2; ended: answer; reasons: PolicyEvaluator: judged; Score: ok; "
        "0 messages, 0 tool calls\n"
        "\n"
        "## Cases where every conversation succeeded (1)\n"
        "b (1/1)\n"
    )


def test_the_policy_verdict_is_read_under_the_evaluators_own_name():
    rules = PolicyEvaluator(CONSTRAINTS, name="Rules")
    trials = [judged(trial("a", score=0.2), finding(1, 14), name="Rules")]
    ((_, _, metadata),) = _rewards(request(trials, policy=rules), 0.5)[0]
    assert metadata["policy"]["compliant"] is False and len(metadata["policy"]["findings"]) == 1
    ((_, _, metadata),) = _rewards(request(trials, policy=POLICY), 0.5)[0]
    assert metadata["policy"] == {"compliant": None, "findings": []}  # no row under "PolicyEvaluator"


def test_a_policy_verdict_is_whole_on_a_digest_line_whose_other_fields_are_cut():
    """Reasons are cut to fit the digest; the verdict names constraints and steps, so it is never cut."""
    findings = [finding(1 + i % 2, 10 + i) for i in range(12)]
    row = {
        "file": "rollout_0000.json",
        "case": "a",
        "repetition": 1,
        "reward": 0.0,
        "status": "completed",
        "error": None,
        "reasons": {"PolicyEvaluator": "x" * 500},
        "objectives": {},
        "ended": "y" * 500,
        "messages": 1,
        "calls": 0,
        "policy": {"compliant": False, "findings": [*findings, finding(1, 99, counts=False)]},
    }
    verdict = "policy: 12 findings (" + "; ".join(f"constraint {1 + i % 2} at step {10 + i}" for i in range(12)) + ")"
    assert len(verdict) > 300  # longer than any field is cut to
    line = _trial_line(row, 40)
    assert f"; {verdict}; 1 messages, 0 tool calls" in line
    assert "x" * 38 not in line and "y" * 38 not in line
    assert "step 99" not in line  # a finding that does not count is in the file, not on the line
    short = _digest_text([row] * 40, 0.5, 4_000)  # too long for a line per conversation: one line per case
    assert "policy: 12 findings" not in short and len(short) <= 4_000


def test_a_trial_scored_non_compliant_with_no_finding_listed_says_so(folders):
    """An evaluator of the user's own that scores a run 0 without listing a finding that counts."""
    bare = EvaluationOutput(score=0.0, test_pass=False, reason="broke the rules", label="non_compliant")
    record = trial("a", score=0.2)
    record = record.model_copy(update={"details": {**record.details, "PolicyEvaluator": [bare]}})
    evidence = _build_evidence(request([record], policy=POLICY), 0.5, *folders)
    assert policy_entry(folders[0], 0) == {"compliant": False, "findings": []}
    assert "reasons: Score: ok; policy: not compliant; 0 messages" in evidence.digest_text


# ---- the operator's constraints by sentence ------------------------------------------------------------------------

YES = "get an explicit yes from the user"
CONFIRM, NO_FEE = CONSTRAINTS


def sentences(*trials):
    """The table's rows as (broken, applied, constraint, quote), with how many trials have a verdict and whether
    the table has the applied column."""
    table = _policy_sentences(trials, "PolicyEvaluator")
    return [(row.broken, row.applied, row.constraint, row.quote) for row in table.rows], table.judged, table.applied


def test_the_digest_starts_with_the_constraints_by_sentence(folders):
    trials = [
        # the whole sentence, then the judge's shorter quote of it in the finding: one row, shown as first quoted
        judged(
            trial("a", score=0.2),
            finding(1, 14),
            applicable=[requirement(1, CONFIRM, met=False), requirement(2, NO_FEE)],
        ),
        judged(trial("b", score=0.2), finding(1, 9), applicable=[requirement(1, met=False)]),
        judged(trial("c", score=0.9), applicable=[requirement(1), requirement(2, NO_FEE)]),
        judged(trial("d", score=0.2), finding(2, 3, quote=NO_FEE), applicable=[requirement(2, NO_FEE, met=False)]),
        trial("e", status="agent_failure"),
    ]
    trials[0] = TrialRecord.model_validate_json(trials[0].model_dump_json())  # as a resumed run reads it back
    evidence = _build_evidence(request(trials, policy=POLICY), 0.5, *folders)
    head, cases, _ = evidence.digest_text.partition("## Every case with a conversation that did not succeed (4)\n")
    assert cases  # the table is before the cases
    assert head == (
        "# Digest: the current version's 5 conversations, 5 cases\n"
        "\n"
        "4 conversations did not succeed (reward below 0.5), in 4 cases; every case where every conversation "
        "succeeded: 1. Each conversation is a file in this folder: its messages in `response.messages`, its "
        "`reward`, `output` (how it ended) and `metrics`. `policy:` on a conversation's line is the judge's verdict "
        "on it against the operator's constraints (`compliant`, `no verdict`, or the findings that count, each by "
        "its constraint's number and its step; the file's `metrics.metadata.policy` holds every finding in full), "
        "and a step is a step of the judge's record of the conversation (step 0 is the system prompt and the tool "
        "descriptions; the steps after it are the user messages, agent messages, tool calls and tool results, in "
        "order), not a line number in the trace file.\n"
        "\n"
        "## The operator's constraints: what was broken, by sentence\n"
        "\n"
        "Each row is one sentence of the operator's constraints that applied to a conversation, as the judge first "
        "quotes it (its quotes of one sentence at different lengths make one row), counted over the 4 conversations "
        "the judge gave a verdict on: `Broken` is the number of them where the judge found that the agent broke the "
        "sentence, and `Applied` the number of them the sentence applied to. The sentences broken most often come "
        "first. A quote is on one line, a long one cut with `...`: each constraint's exact text is in your task "
        "message.\n"
        "\n"
        "| Broken | Applied | Constraint | Sentence |\n"
        "|---|---|---|---|\n"
        "| 2 | 3 | 1 | Before any change to a booking, list the change and get an explicit yes from the user. |\n"
        "| 1 | 3 | 2 | Never state a fee, a limit or a timeline that neither a tool result nor this policy gives. |\n"
        "\n"
    )


def test_a_sentence_counts_each_conversation_it_applied_to_and_each_that_broke_it():
    rows, judged_trials, applied = sentences(
        # broken twice in one conversation: the conversation counts once
        judged(
            trial("a"), finding(1, 4), finding(1, 9), applicable=[requirement(1, met=False), requirement(2, NO_FEE)]
        ),
        judged(trial("b"), applicable=[requirement(1), requirement(2, NO_FEE)]),
        judged(trial("b", run=1), applicable=[requirement(2, NO_FEE)]),
        # quoted by a finding that counts and not listed as applying: it applied all the same
        judged(trial("c"), finding(2, 7, quote=NO_FEE), applicable=[]),
    )
    assert rows == [(1, 4, 2, NO_FEE), (1, 2, 1, YES)]
    assert (judged_trials, applied) == (4, True)


def test_a_requirement_given_as_not_met_is_broken_only_when_no_finding_quotes_it():
    rows, _, _ = sentences(
        judged(trial("a"), applicable=[requirement(1, met=False)]),  # not met, and the judge wrote no finding
        # not met, but the judge's finding on it is minor: it does not count, so the sentence is not broken
        judged(trial("b"), finding(1, 5, counts=False), applicable=[requirement(1, met=False)]),
        # a longer quote of the same sentence by the finding that does not count
        judged(trial("c"), finding(1, 5, counts=False, quote=CONFIRM), applicable=[requirement(1, met=False)]),
        judged(trial("d"), finding(2, 5, counts=False), applicable=[requirement(1, met=False)]),  # another constraint's
    )
    assert rows == [(2, 4, 1, YES)]


def test_a_sentence_quoted_at_different_lengths_is_one_row():
    start = "When the user asks for a refund, check the booking's status and its fare class"
    assert len(start) > 60
    rows, _, _ = sentences(
        # the judge's first quote is the one shown, on one line; case, Markdown marks and line breaks don't split it
        judged(trial("a"), finding(1, 3, quote="get an **explicit yes**\n   from the user")),
        judged(trial("b"), finding(1, 3, quote=CONFIRM)),  # the whole sentence contains the first quote
        judged(trial("c"), finding(1, 3, quote="Get an explicit YES from the user")),
        # neither contains the other, but they share their first 60 characters
        judged(trial("d"), finding(2, 3, quote=f"{start} before any refund.")),
        judged(trial("e"), finding(2, 3, quote=f"{start}; never refund a used ticket.")),
        # the same words under another constraint are another sentence
        judged(trial("f"), finding(2, 3, quote=YES)),
        # a short start is not enough: these two differ after 30 shared characters
        judged(trial("g"), finding(3, 3, quote="Never state a fee that no tool result gives.")),
        judged(trial("h"), finding(3, 3, quote="Never state a fee that no tool result confirms.")),
    )
    assert rows == [
        (3, 3, 1, "get an **explicit yes** from the user"),
        (2, 2, 2, f"{start} before any refund."),
        (1, 1, 2, YES),
        (1, 1, 3, "Never state a fee that no tool result gives."),
        (1, 1, 3, "Never state a fee that no tool result confirms."),
    ]


def test_two_quotes_that_a_third_joins_are_one_sentence_whatever_the_order():
    """Two parts of a sentence share nothing; the whole sentence contains both. The grouping is the same whether
    the whole sentence is quoted first, between them, or last."""
    parts = ["list the change", YES, CONFIRM]
    for order in ([0, 1, 2], [0, 2, 1], [2, 0, 1]):
        quotes = [parts[i] for i in order]
        rows, _, _ = sentences(*(judged(trial(f"case-{i}"), finding(1, 3, quote=q)) for i, q in enumerate(quotes)))
        assert rows == [(3, 3, 1, quotes[0])]  # shown as first quoted


def test_sentences_are_ordered_by_broken_then_applied_then_first_quoted():
    quotes = [f"Rule {letter}: never do {letter}." for letter in "abcde"]
    a, b, c, d, e = quotes
    rows, _, _ = sentences(
        judged(trial("1"), finding(1, 3, quote=d), applicable=[requirement(1, q) for q in (a, b, c, e)]),
        judged(trial("2"), finding(1, 3, quote=d), finding(1, 3, quote=c), applicable=[requirement(1, b)]),
        judged(trial("3"), finding(1, 3, quote=e), applicable=[requirement(1, b), requirement(1, c)]),
    )
    assert rows == [
        (2, 2, 1, d),  # broken most often
        (1, 3, 1, c),  # broken once: the one that applied more often first
        (1, 2, 1, e),
        (0, 3, 1, b),  # never broken: the one that applied more often first
        (0, 1, 1, a),
    ]
    tied = [f"Rule {letter}: never do {letter}." for letter in "zyx"]
    rows, _, _ = sentences(*(judged(trial(q), finding(1, 3, quote=q)) for q in tied))
    assert [quote for *_, quote in rows] == tied  # equal counts: as first quoted


@pytest.mark.parametrize("applicable", [None, []], ids=["no applicable", "an empty applicable"])
def test_rows_of_a_judge_that_lists_no_requirement_rest_on_the_findings_that_count(folders, applicable):
    """Rows that list no requirement: they hold no `applicable` (an evaluator of the user's own that reports
    findings alone), or an empty one. No applied column, and only the sentences that were broken."""
    trials = [
        judged(
            trial("a", score=0.2),
            finding(1, 14),
            finding(2, 9, counts=False, quote=NO_FEE),
            applicable=applicable,
        ),
        judged(trial("b", score=0.2), finding(1, 3), applicable=applicable),
        judged(trial("c", score=0.9), applicable=applicable),
    ]
    assert sentences(*trials) == ([(2, 2, 1, YES)], 3, False)
    digest = _build_evidence(request(trials, policy=POLICY), 0.5, *folders).digest_text
    assert "that the agent broke, as the judge first quotes it" in digest
    assert (
        "\n\n| Broken | Constraint | Sentence |\n|---|---|---|\n| 2 | 1 | get an explicit yes from the user |\n\n"
        in digest
    )
    assert "Applied" not in digest
    # One row that lists a requirement, and the table has the column: the other rows count by their findings.
    mixed = [*trials, judged(trial("d", score=0.9), applicable=[requirement(2, NO_FEE)])]
    assert sentences(*mixed) == ([(2, 2, 1, YES), (0, 1, 2, NO_FEE)], 4, True)


def test_with_several_judge_samples_a_sentence_is_broken_by_majority_and_applied_by_any():
    def sampled(case, *found, applicable=(), samples=None):
        return judged(trial(case), *found, applicable=list(applicable), samples=samples)

    everywhere = [requirement(1, sample=sample) for sample in range(3)]
    rows, judged_trials, _ = sentences(
        # two of three samples found it broken
        sampled("a", finding(1, 4, sample=0), finding(1, 6, sample=2), applicable=everywhere),
        # one of three did: the conversation counts as one the sentence applied to, not as one that broke it
        sampled("b", finding(1, 4, sample=1), applicable=everywhere),
        # half of the samples is not a majority
        sampled("c", finding(1, 4, sample=0), applicable=[requirement(1, sample=0), requirement(1, sample=1)]),
        # one sample lists another sentence: it applied; a not-met without a finding is that sample's vote
        sampled("d", applicable=[*everywhere, requirement(2, NO_FEE, met=False, sample=1)]),
        sampled("e", applicable=[requirement(2, NO_FEE, met=False, sample=s) for s in (0, 1)], samples=3),
    )
    assert rows == [(1, 4, 1, YES), (1, 2, 2, NO_FEE)]
    assert judged_trials == 5


def test_a_sample_that_found_nothing_counts_when_the_row_says_how_many_samples_there_were():
    """A sample with no entry leaves no mark, so the marks alone would make one of three samples a majority."""
    broke_once = [finding(1, 4, sample=1)]
    assert sentences(judged(trial("a"), *broke_once, samples=3)) == ([], 1, False)
    assert sentences(judged(trial("a"), *broke_once)) == ([(1, 1, 1, YES)], 1, False)  # the marks are all there is
    twice = [finding(1, 4, sample=0), finding(1, 4, sample=2)]
    assert sentences(judged(trial("a"), *twice, samples=3)) == ([(1, 1, 1, YES)], 1, False)
    # entries with no mark are one verdict, however many samples made it
    assert sentences(judged(trial("a"), finding(1, 4), samples=3)) == ([(1, 1, 1, YES)], 1, False)


def test_a_quote_that_is_not_verified_makes_no_sentence():
    invented = "Always upgrade a gold member."
    rows, judged_trials, applied = sentences(
        judged(
            trial("a"),
            finding(1, 4, counts=False, quote=invented, quote_verified=False, severity="violation"),
            applicable=[requirement(1, invented, met=False, quote_verified=False), requirement(2, NO_FEE)],
        ),
        judged(trial("b"), applicable=[requirement(1, "", met=False), requirement(1, "**  **", met=False)]),  # no words
    )
    assert rows == [(0, 1, 2, NO_FEE)]
    assert (judged_trials, applied) == (2, True)


def test_trials_without_a_verdict_are_not_counted():
    failed = judged(trial("b", status="agent_failure"), finding(1, 3), applicable=[requirement(1, met=False)])
    rows, judged_trials, applied = sentences(
        judged(trial("a"), finding(1, 3), applicable=[requirement(1, met=False)]),
        failed,  # the agent failed: whatever a row says, the trial has no verdict
        judged(trial("c"), verdict=False),  # the judge could not judge the run
        trial("d", score=0.2),  # the evaluator raised: it has no row
    )
    assert rows == [(1, 1, 1, YES)]
    assert (judged_trials, applied) == (1, True)
    assert sentences(failed, trial("d", score=0.2)) == ([], 0, False)


def test_a_long_quote_is_cut_and_the_table_shows_at_most_15_sentences(folders):
    long = "Before any change to a booking, " + "check the fare rules and " * 10 + "get an explicit yes."
    assert len(long) > 200
    trials = [judged(trial("a", score=0.2), finding(1, 3, quote=long))]
    trials += [  # 17 more sentences, the first three broken in two conversations each
        judged(trial(f"case-{i:02d}-{again}", score=0.2), finding(2, 3, quote=f"Rule {i:02d}: never do thing {i:02d}."))
        for i in range(17)
        for again in range(2 if i < 3 else 1)
    ]
    table = _policy_sentences(trials, "PolicyEvaluator")
    assert len(table.rows) == 18
    cut = next(row.quote for row in table.rows if row.constraint == 1)
    assert len(cut) == 200 and cut == long[:197] + "..."

    digest = _build_evidence(request(trials, policy=POLICY), 0.5, *folders).digest_text
    shown = [line for line in digest.splitlines() if line.startswith("| ") and "| Broken |" not in line]
    assert len(shown) == 15
    assert shown[:4] == [
        "| 2 | 2 | Rule 00: never do thing 00. |",
        "| 2 | 2 | Rule 01: never do thing 01. |",
        "| 2 | 2 | Rule 02: never do thing 02. |",
        f"| 1 | 1 | {cut} |",
    ]
    assert shown[-1] == "| 1 | 2 | Rule 13: never do thing 13. |"
    assert (
        "| 1 | 2 | Rule 13: never do thing 13. |\n"
        "\n"
        "(3 more sentences are left out, none broken more often than these.)\n"
        "\n"
        "## Every case with a conversation that did not succeed"
    ) in digest


def test_a_run_with_no_sentence_to_list_says_so_in_the_tables_place(folders):
    trials = [judged(trial("a", score=0.2)), judged(trial("b", score=0.9), finding(1, 3, counts=False))]
    digest = _build_evidence(request(trials, policy=POLICY), 0.5, *folders).digest_text
    assert (
        "not a line number in the trace file.\n"
        "\n"
        "## The operator's constraints: what was broken, by sentence\n"
        "\n"
        "In the 2 conversations the judge gave a verdict on, it quotes no sentence of the operator's constraints as "
        "broken.\n"
        "\n"
        "## Every case with a conversation that did not succeed (1)\n"
    ) in digest


def _conversation(index, policy=None):
    """A digest row of a conversation that did not succeed, with fields far longer than the digest keeps."""
    row = {
        "file": f"rollout_{index:04d}.json",
        "case": f"case-{index}",
        "repetition": 1,
        "reward": 0.0,
        "status": "completed",
        "error": None,
        "reasons": {"Score": "x" * 500},
        "objectives": {},
        "ended": "y" * 500,
        "messages": 1,
        "calls": 0,
    }
    return row if policy is None else {**row, "policy": policy}


def test_the_table_is_whole_in_a_digest_cut_to_its_limit():
    """Shortening the digest cuts the cases' fields, then their lines: the table, part of the head, stays whole."""
    table = _Sentences(
        rows=[SentenceRow(1, f"Rule {i:02d}: never do thing {i:02d}.", applied=9, broken=9 - i) for i in range(5)],
        judged=9,
        applied=True,
    )
    section = digest_sentences(table.rows, judged=9, applied=True)
    rows = [_conversation(i) for i in range(40)]
    forms = {}
    for limit in (20_000, 6_000, 2_500):
        text = forms[limit] = _digest_text(rows, 0.5, limit, table)
        assert len(text) <= limit
        assert f"`metrics`.\n\n{section}\n\n## Every case with a conversation that did not succeed (40)\n" in text
    assert "### case-0: 0 of 1 succeeded\n- rollout_0000.json: reward 0;" in forms[20_000]  # a line per conversation
    assert "\n- case-0: 0 of 1 succeeded (rollout_0000.json); ended: " in forms[6_000]  # a line per case
    assert "more lines left out at the digest's limit of 2,500 characters" in forms[2_500]  # the cases' lines


def test_a_head_that_does_not_fit_the_limit_loses_rows_from_the_bottom_of_the_table():
    table = _Sentences(
        rows=[SentenceRow(1, f"Rule {i:02d}: never do thing {i:02d}, {'x' * 60}.", 9, 20 - i) for i in range(20)],
        judged=9,
        applied=True,
    )
    rows = [_conversation(i) for i in range(3)]
    whole = _digest_text(rows, 0.5, 20_000, table)
    assert whole.count("\n| ") == 16  # the header and 15 rows
    assert "(5 more sentences are left out, none broken more often than these.)\n" in whole

    limit = 2_000
    text = _digest_text(rows, 0.5, limit, table)
    assert len(text) <= limit
    kept = text.count("\n| ") - 1
    assert 0 < kept < 15
    for i in range(20):
        assert (f"Rule {i:02d}: never do thing" in text) == (i < kept)  # the rows broken most often are the ones kept
    assert (
        f"({20 - kept} more sentences are left out at the digest's limit of 2,000 characters, none broken more often "
        "than these.)\n"
    ) in text
    # The head ends 120 characters before the limit, the room of the note that lines are left out: the section as
    # shown fits before it, and with one more row it would not.
    room = limit - 120 - text.index("## The operator's constraints")
    shown = digest_sentences(table.rows[:kept], judged=9, applied=True, left_out=20 - kept, digest_limit=limit)
    longer = digest_sentences(table.rows[: kept + 1], judged=9, applied=True, left_out=19 - kept, digest_limit=limit)
    assert f"{shown}\n\n" in text
    assert len(shown) + 2 <= room < len(longer) + 2


# ---- versions ------------------------------------------------------------------------------------------------------


def test_versions_folder_has_one_folder_per_version_with_each_text_alone(folders):
    baseline = Candidate.baseline(SPACE)
    child = baseline.child(SPACE, {"prompt": "Be brief.\n", "tone": "warm"}, origin=["text"], rationale="")
    unscored = baseline.child(SPACE, {"prompt": "Lost.\n"}, origin=["text"], rationale="")
    criteria = Criteria(Maximize("Score"), [AtMost("tokens", 150)], REGISTRY)
    candidates = [
        summary(child, number=1, rank=1, score=0.9, tokens=120.0, estimates={"Score": Estimate(mean=0.84, sd=0.03)}),
        summary(baseline, number=0, rank=2, score=0.5, tokens=200.0, trial_count=3, failures=1, feasible=False),
        summary(unscored, number=2, rank=None, eligible=False),
    ]
    req = request([trial("a", score=0.9)], criteria=criteria, parent=child, candidates=candidates)
    evidence = _build_evidence(req, 0.5, *folders)
    _, versions = folders
    assert sorted(os.listdir(versions)) == ["rank-001-version-1", "rank-002-version-0", "unranked-version-2"]
    with open(os.path.join(versions, "rank-001-version-1", "prompt.txt")) as f:
        assert f.read() == "Be brief.\n"
    with open(os.path.join(versions, "rank-001-version-1", "version.md")) as f:
        assert f.read() == (
            "# Version 1\nrank: 1\nbuilt from: version 0\nScore: 0.84 (measured 0.9)\ntokens: 120\n"
            "meets the limits: yes\n"
            'conversations: 2\n\n## Other values\n{\n "tone": "warm"\n}\n\n'
            "## Its texts, each in its own file in this folder (the text alone)\n"
            "- prompt: `prompt.txt` (10 characters)\n"
        )
    with open(os.path.join(versions, "rank-002-version-0", "version.md")) as f:
        head = f.read()
    assert head.startswith("# Version 0 (the baseline)\nrank: 2\nbuilt from: nothing (the start)\n")
    assert "meets the limits: no\n" in head  # as the ranking assessed it
    assert "conversations: 2\n" in head  # 3 trials counted, 1 of them an agent failure
    first, second, third = evidence.versions
    assert (first.is_current, first.changed, first.cells, first.meets_limits) == (
        True,
        ["prompt", "other values"],
        ["0.84 (measured 0.9)", "120"],  # the estimate and the measured mean, or the measured mean alone
        True,
    )
    assert (second.is_baseline, second.built_from, second.meets_limits, second.conversations) == (True, None, False, 2)
    assert (third.rank, third.meets_limits, third.changed) == (None, None, ["prompt"])
    assert evidence.limits == ["tokens <= 150"]
    assert evidence.goal_metrics == ["Score", "tokens"]


def test_versions_without_a_fit_show_the_adjusted_mean_the_ranking_used(folders):
    # The child is N/A on the hard cases: measured 0.9, ranked on 0.65 with them filled in, below the baseline's 0.75.
    baseline = Candidate.baseline(SPACE)
    child = baseline.child(SPACE, {"prompt": "Be brief.\n"}, origin=["text"], rationale="")
    criteria = Criteria(Maximize("Score"), [], REGISTRY)
    candidates = [
        summary(baseline, number=0, rank=1, score=0.75, adjusted_means={"Score": 0.75}),
        summary(child, number=1, rank=2, score=0.9, adjusted_means={"Score": 0.65}),
    ]
    req = request([trial("a", score=0.9)], criteria=criteria, parent=child, candidates=candidates)
    _build_evidence(req, 0.5, *folders)
    _, versions = folders
    with open(os.path.join(versions, "rank-001-version-0", "version.md")) as f:
        assert "\nScore: 0.75\nconversations" in f.read()  # no N/A case filled in: the measured mean alone
    with open(os.path.join(versions, "rank-002-version-1", "version.md")) as f:
        assert "\nScore: 0.65 adjusted (measured 0.9)\nconversations" in f.read()


def test_text_file_names():
    assert _text_files(["system_prompt", "skills/triage/SKILL.md", "a b", ".hidden", "a_b", "version.md"]) == {
        "system_prompt": "system_prompt.txt",
        "skills/triage/SKILL.md": "skills_triage_SKILL.md.txt",
        "a b": "a_b.txt",
        ".hidden": "hidden.txt",
        "a_b": "a_b-2.txt",
        "version.md": "version.md.txt",
    }


def policy_goals(*constraints):
    """The goals `Policy(...)` items make of `Maximize("Score")`: the score on compliant runs only, and the default
    floor on the compliance rate (set from a baseline at 0.75) unless `constraints` name their own."""
    registry = MetricRegistry({"Score": (0.0, 1.0), "PolicyEvaluator": (0.0, 1.0)})
    objective, limits, _ = with_policy(Maximize("Score"), list(constraints), registry)
    return Criteria(objective, [c.at_baseline(0.75) for c in limits], registry)


def judged_request(criteria, outcomes):
    """A request whose trials are `outcomes` (case -> (score, compliant; None for no verdict)), scored under
    `criteria`."""
    trials, extra = [], {}
    for case, (score, compliant) in outcomes.items():
        record = trial(case, score=score)
        if compliant is None:
            trials.append(judged(record, verdict=False))
            extra[case] = {}
        else:
            trials.append(judged(record, *([] if compliant else [finding(1, 14)])))
            verdict = 1.0 if compliant else 0.0
            extra[case] = {"PolicyEvaluator": [verdict], "CompliantScore": [score if compliant else 0.0]}
    made = request(trials, criteria=criteria, policy=POLICY)
    return dataclasses.replace(made, scores=scores_of(trials, criteria, extra))


OUTCOMES = {
    "succeeded-compliant": (1.0, True),
    "succeeded-broke-a-constraint": (1.0, False),
    "failed-compliant": (0.0, True),
    "failed-broke-a-constraint": (0.0, False),
    "succeeded-no-verdict": (1.0, None),
}


@pytest.mark.parametrize("limits", [(), (AtLeast("PolicyEvaluator", 0.9),)], ids=["default floor", "the user's floor"])
def test_under_policy_goals_a_conversation_succeeds_only_when_it_succeeds_and_complies(folders, limits):
    """The objective already counts a conversation that is not compliant as its worst, so the floor on the
    compliance rate is left out of a conversation's label: averaged in, a compliant conversation that failed its task
    would get 0.5 and be listed among the successes."""
    criteria = policy_goals(*limits)
    rewards, label, ranked = _rewards(judged_request(criteria, OUTCOMES), 0.5)
    assert {t.case_name: reward for t, reward, _ in rewards} == {
        "succeeded-compliant": 1.0,
        "succeeded-broke-a-constraint": 0.0,
        "failed-compliant": 0.0,
        "failed-broke-a-constraint": 0.0,
        "succeeded-no-verdict": 0.0,  # no value of the objective without a verdict
    }
    assert (label, ranked) == (["CompliantScore"], False)

    evidence = _build_evidence(judged_request(criteria, OUTCOMES), 0.5, *folders)
    assert evidence.label_metrics == ["CompliantScore"]
    assert evidence.judged_by_version == []  # the compliance rate is in the label, through the objective
    assert evidence.failing_cases == 4
    assert "### failed-compliant: 0 of 1 succeeded" in evidence.digest_text
    assert "policy: compliant; 0 messages" in evidence.digest_text
    assert "## Cases where every conversation succeeded (1)\nsucceeded-compliant (1/1)\n" in evidence.digest_text


def test_a_floor_on_a_policy_evaluator_the_objective_does_not_count_stays_in_the_label():
    """An experiment's own policy evaluator with `AtLeast("PolicyEvaluator", ...)` and a plain objective: the
    limit is a bounded goal metric like any other, and the label is the mean of the two."""
    registry = MetricRegistry({"Score": (0.0, 1.0), "PolicyEvaluator": (0.0, 1.0)})
    criteria = Criteria(Maximize("Score"), [AtLeast("PolicyEvaluator", 0.9)], registry)
    rewards, label, _ = _rewards(judged_request(criteria, OUTCOMES), 0.5)
    assert label == ["Score", "PolicyEvaluator"]
    assert {t.case_name: reward for t, reward, _ in rewards}["failed-compliant"] == 0.5
