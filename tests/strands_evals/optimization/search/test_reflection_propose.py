"""Tests for `Reflection.propose`: a scripted model drives the real agent, shell, and submit tool."""

import asyncio
import hashlib
import json
import os
import tempfile
import time
from types import SimpleNamespace

import pytest
from botocore.exceptions import (
    ClientError,
    EventStreamError,
    NoCredentialsError,
    ReadTimeoutError,
    TokenRetrievalError,
)
from strands.types.exceptions import (
    ContextWindowOverflowException,
    EventLoopException,
    MaxTokensReachedException,
    ModelThrottledException,
)

from strands_evals.evaluators import PolicyEvaluator
from strands_evals.optimization import Criteria, InfrastructureError, Maximize, Reflection, Space, TextValue
from strands_evals.optimization.candidate import Candidate
from strands_evals.optimization.prompt_templates.reflection.reflection_v0 import CUT_OFF
from strands_evals.optimization.search import reflection as reflection_module
from strands_evals.optimization.search.proposer import ProposalRequest
from strands_evals.optimization.search.reflection import (
    _guard,
    _PolicyCheck,
    _ShortenToolResultsOnOverflow,
    _submit_tool,
)
from strands_evals.types.policy import PolicyFinding
from strands_evals.types.trace import TextContent, ToolResultContent, UserMessage
from tests.strands_evals.optimization.scripted_model import CutOff, ScriptedModel, ToolUse
from tests.strands_evals.optimization.search.test_reflection_evidence import (
    REGISTRY,
    scores_of,
    session,
    summary,
    trial,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Reflection needs Linux or macOS")

SPACE = Space(
    {
        "prompt": TextValue(default="Be helpful.\n", size_cap=60),
        "tone": TextValue(default="plain", size_cap=40),
    }
)


def request(*, n=1, keys=("prompt", "tone"), trials=None, events=None, policy=None):
    criteria = Criteria(Maximize("Score"), [], REGISTRY)
    trials = trials or [
        trial("order-123", score=0.2, output="I could not find the order you asked about, sorry."),
        trial("b", score=0.9),
    ]
    parent = Candidate.baseline(SPACE)
    log = events.append if events is not None else None
    return ProposalRequest(
        space=SPACE,
        keys=list(keys),
        parent=parent,
        trials=trials,
        scores=scores_of(trials, criteria),
        inputs={t.case_name: f"Where is my order {t.case_name}?" for t in trials},
        fit=None,
        candidates=[summary(parent, number=0, rank=1)],
        n=n,
        iteration=1,
        seed=0,
        redraw=0,
        criteria=criteria,
        log=(lambda event, **fields: log((event, fields))) if log else (lambda *args, **kwargs: None),
        policy=policy,
    )


def write(name, text):
    """A turn that writes `text` to `name` in the work folder (the shell's working directory)."""
    return ToolUse("shell", {"command": f"cat > {name} << 'EOF'\n{text}\nEOF"})


def submit(**files):
    return ToolUse("submit_optimized_params", {"file_path_dict": files})


async def propose(turns, *, warn=False, **kwargs):
    """Run one proposal with a scripted model; the warning is silenced unless `warn`."""
    reflection = Reflection(ScriptedModel(turns), **kwargs)
    reflection._warned = not warn
    events = []
    patches = await reflection.propose(request(events=events))
    return patches, events, reflection


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    """Strands' backoff before a failed model call is tried again, made 0 seconds."""
    monkeypatch.setattr("strands_evals.optimization.search.reflection._RETRY_DELAY", 0)


class Recording(ScriptedModel):
    """A scripted model that keeps the conversation each call was sent."""

    def __init__(self, turns):
        super().__init__(turns)
        self.sent = []

    async def stream(self, messages, *args, **kwargs):
        self.sent.append(list(messages))
        async for event in super().stream(messages, *args, **kwargs):
            yield event


@pytest.fixture(autouse=True)
def temp_root(tmp_path, monkeypatch):
    """Every temp folder in `tmp_path/tmp`, so a test can see none is left behind."""
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


async def test_a_rewrite_becomes_a_patch_and_its_folders_are_removed(temp_root):
    turns = [write("p.txt", "Be helpful. Ask for the order number."), submit(prompt="p.txt"), "Asked for the number."]
    (patch,), events, reflection = await propose(turns)
    assert patch.updates == {"prompt": "Be helpful. Ask for the order number.\n"}  # the parent's final newline kept
    assert patch.rationale == "Asked for the number."
    assert patch.usage.tokens == 45 and patch.usage.output_tokens == 15 and patch.usage.models == ["scripted-model"]
    assert patch.state["trials"] == 2 and patch.state["versions"] == 1
    assert patch.state["digest"]["failing_cases"] == 1 and len(patch.state["digest"]["sha256"]) == 64
    assert patch.state["revised"] == [] and patch.state["dropped"] == {} and patch.state["rejected"] == []
    assert events == []
    assert os.listdir(temp_root) == []


async def test_the_first_proposal_warns_that_the_shell_is_not_a_sandbox():
    with pytest.warns(UserWarning, match="not a sandbox") as caught:
        await propose(["Nothing to change."], warn=True)
    assert caught[0].filename.endswith("reflection.py")  # not asyncio's: the coroutine's caller is the event loop


async def test_the_agents_shell_gets_shell_env_and_not_this_process_environment(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    command = 'printf "%s %s" "$GIVEN" "${AWS_SECRET_ACCESS_KEY-unset}" > p.txt'
    turns = [ToolUse("shell", {"command": command}), submit(prompt="p.txt"), "Done."]
    (patch,), _, _ = await propose(turns, shell_env={"GIVEN": "given"})
    assert patch.updates == {"prompt": "given unset\n"}


async def test_nothing_submitted_or_nothing_changed_proposes_nothing():
    assert (await propose(["I see nothing to change."]))[0] == []
    unchanged = [write("p.txt", "Be helpful."), submit(prompt="p.txt"), "Same."]
    assert (await propose(unchanged))[0] == []


async def test_a_value_over_its_size_cap_is_sent_back_and_the_shorter_one_merged():
    long = "Be helpful and always ask for the order number first, politely and clearly."
    turns = [
        write("p.txt", long),
        write("t.txt", "warm"),
        submit(prompt="p.txt", tone="t.txt"),
        "Done.",
        write("p.txt", "Ask for the order number."),
        submit(prompt="p.txt"),  # only the shortened value: the tone is kept from the first submission
        "Shortened.",
    ]
    (patch,), _, _ = await propose(turns)
    assert patch.updates == {"prompt": "Ask for the order number.\n", "tone": "warm"}
    assert patch.state["revised"] == [{"prompt": len(long)}]  # over the cap: the parent's newline isn't restored
    assert patch.rationale == "Done."  # the first call's final text, not the shortening turn's


async def test_a_value_still_over_its_size_cap_is_dropped_and_the_parents_kept():
    turns = [write("p.txt", "x" * 80), write("t.txt", "warm"), submit(prompt="p.txt", tone="t.txt"), "Done."]
    (patch,), _, _ = await propose(turns, over_limit_retries=0)
    assert patch.updates == {"tone": "warm"}
    assert "over the size_cap of 60" in patch.state["dropped"]["prompt"]


async def test_a_refused_submission_is_sent_back_once_more():
    turns = [
        write("p.txt", "# Version 0 (the baseline)\nrank: 1\n\nBe brief."),
        submit(prompt="p.txt"),
        "Submitted.",
        write("p.txt", "Be brief."),
        submit(prompt="p.txt"),
        "Fixed.",
    ]
    (patch,), _, _ = await propose(turns)
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert patch.state["rejected"][0]["name"] == "prompt"


async def test_every_submission_refused_proposes_nothing():
    header = "# Version 0 (the baseline)\nrank: 1\n\nBe brief."
    turns = [write("p.txt", header), submit(prompt="p.txt"), "Submitted."]
    assert (await propose(turns, over_limit_retries=1))[0] == []


TRANSIENT = [
    ModelThrottledException("ThrottlingException: Too many tokens, please wait before trying again."),
    EventStreamError({"Error": {"Code": "modelStreamErrorException", "Message": "Retry."}}, "ConverseStream"),
    ClientError({"Error": {"Code": "ServiceUnavailableException", "Message": "Unavailable."}}, "ConverseStream"),
    ReadTimeoutError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com/model/m/converse-stream"),
]


@pytest.mark.parametrize("error", TRANSIENT, ids=lambda error: type(error).__name__)
async def test_a_transient_model_error_is_retried_in_the_same_conversation(error):
    model = Recording([write("p.txt", "Be brief."), error, error, submit(prompt="p.txt"), "Done."])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    (patch,) = await reflection.propose(request(events=events))
    assert patch.updates == {"prompt": "Be brief.\n"} and patch.rationale == "Done."
    assert events == [("proposer_retry", {"error_type": type(error).__name__, "error": str(error)})] * 2
    # The task, then the write and its result, sent again after each failure, then the submit and its result.
    assert [len(sent) for sent in model.sent] == [1, 3, 3, 3, 5]


async def test_the_tries_are_counted_per_model_call():
    error = TRANSIENT[1]
    turns = [*[error] * 7, write("p.txt", "Be brief."), *[error] * 7, submit(prompt="p.txt"), "Done."]
    (patch,), events, _ = await propose(turns)
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert [e for e, _ in events] == ["proposer_retry"] * 14


async def test_a_transient_error_on_every_try_is_raised_after_8_tries():
    error = EventStreamError({"Error": {"Code": "internalServerException", "Message": "Oops."}}, "ConverseStream")
    model = ScriptedModel([error])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    with pytest.raises(EventStreamError):
        await reflection.propose(request(events=events))
    assert model.calls == 8
    assert [e for e, _ in events] == ["proposer_retry"] * 8 + ["proposer_usage"]  # the 8th failure is raised


@pytest.mark.parametrize("attempts", [1, 3])
async def test_model_attempts_sets_how_many_times_a_failing_call_is_tried(attempts):
    """Also for a transient error that isn't a throttle: the retried errors stay Reflection's own."""
    error = EventStreamError({"Error": {"Code": "internalServerException", "Message": "Oops."}}, "ConverseStream")
    model = ScriptedModel([error])
    reflection = Reflection(model, model_attempts=attempts)
    reflection._warned = True
    with pytest.raises(EventStreamError):
        await reflection.propose(request())
    assert model.calls == attempts


async def test_max_retry_delay_caps_the_wait_before_a_call_is_tried_again(monkeypatch):
    monkeypatch.setattr("strands_evals.optimization.search.reflection._RETRY_DELAY", 4)  # the real first wait
    turns = [ModelThrottledException("slow down")] * 2
    turns += [write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."]
    started = time.monotonic()
    (patch,), events, _ = await propose(turns, max_retry_delay=0)
    assert time.monotonic() - started < 3  # uncapped, the two waits would be 4 s and 8 s
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert [e for e, _ in events] == ["proposer_retry"] * 2


async def test_an_infrastructure_failure_on_every_try_raises():
    model = ScriptedModel([InfrastructureError("bedrock is down")])
    reflection = Reflection(model)
    reflection._warned = True
    with pytest.raises(InfrastructureError):
        await reflection.propose(request())
    assert model.calls == 8


async def test_a_stream_broken_after_it_started_is_retried_in_the_same_conversation():
    class BreaksMidStream(Recording):
        """The second call's stream breaks after its first delta."""

        async def stream(self, *args, **kwargs):
            broken = self.calls == 1
            async for event in super().stream(*args, **kwargs):
                yield event
                if broken and "contentBlockDelta" in event:
                    raise TRANSIENT[1]

    turns = [ToolUse("shell", {"command": "ls"}), write("p.txt", "Be")]
    turns += [write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."]
    model = BreaksMidStream(turns)
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    (patch,) = await reflection.propose(request(events=events))
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert [e for e, _ in events] == ["proposer_retry"]
    assert [len(sent) for sent in model.sent] == [1, 3, 3, 5, 7]  # the broken reply was never added


CREDENTIAL_ERRORS = [
    NoCredentialsError(),
    TokenRetrievalError(provider="sso", error_msg="the SSO session has expired"),
    ClientError(
        {"Error": {"Code": "ExpiredTokenException", "Message": "The security token is expired."}}, "ConverseStream"
    ),
]


@pytest.mark.parametrize("error", CREDENTIAL_ERRORS, ids=lambda error: type(error).__name__)
async def test_a_credential_error_is_raised_at_once(error):
    """Missing, unloadable, or expired credentials: waiting doesn't fix them, so no try is spent on a retry."""
    model = ScriptedModel([error])
    reflection = Reflection(model)
    reflection._warned = True
    with pytest.raises(type(error)):
        await reflection.propose(request())
    assert model.calls == 1


NOT_TRANSIENT = [
    ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "You don't have access to the model."}},
        "ConverseStream",
    ),
    ClientError(
        {"Error": {"Code": "ValidationException", "Message": "The provided model identifier is invalid."}},
        "ConverseStream",
    ),
    ValueError("no such model"),
]


@pytest.mark.parametrize("error", NOT_TRANSIENT, ids=lambda error: str(error)[:40])
async def test_an_error_not_worth_retrying_is_raised_at_once(error):
    """A wrong model id or no access fails every try the same way: raised at once, never hidden as `[]`."""
    model = ScriptedModel([error])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    with pytest.raises(type(error)):
        await reflection.propose(request(events=events))
    assert model.calls == 1
    assert [e for e, _ in events] == ["proposer_usage"]


async def test_a_reply_cut_at_the_output_limit_is_sent_back_in_the_same_conversation():
    model = Recording(
        [ToolUse("shell", {"command": "ls"}), CutOff(), write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."]
    )
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    (patch,) = await reflection.propose(request(events=events))
    assert patch.updates == {"prompt": "Be brief.\n"} and patch.rationale == "Done."
    assert events == []
    after = model.sent[2]  # the task, the `ls` call and its result, the cut reply, then the send-back
    assert len(after) == 5 and "Write a new version of the parameters" in after[0]["content"][0]["text"]
    assert after[3]["role"] == "assistant" and not any("toolUse" in block for block in after[3]["content"])
    assert after[4] == {"role": "user", "content": [{"text": CUT_OFF}]}


async def test_a_value_submitted_before_a_cut_reply_is_kept():
    (patch,), events, _ = await propose([write("p.txt", "Be brief."), submit(prompt="p.txt"), CutOff(), "Done."])
    assert patch.updates == {"prompt": "Be brief.\n"} and patch.rationale == "Done."
    assert events == []


async def test_a_send_back_cut_at_the_output_limit_is_sent_back_again():
    turns = [write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done.", CutOff()]
    turns += [write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Shortened."]
    (patch,), events, _ = await propose(turns)
    assert patch.updates == {"prompt": "Ask for the number.\n"} and patch.state["revised"] == [{"prompt": 80}]
    assert events == []


async def test_the_cut_replies_are_counted_over_the_whole_conversation():
    """One cut in the first call and two in an over-limit send-back: the third is raised."""
    model = ScriptedModel([CutOff(), write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done.", CutOff()])
    reflection = Reflection(model)
    reflection._warned = True
    with pytest.raises(MaxTokensReachedException, match="3 times"):
        await reflection.propose(request())
    assert model.calls == 6  # the cut, the write, the submit, the answer, then the send-back's two cuts


async def test_a_third_cut_discards_an_earlier_submission():
    model = ScriptedModel([write("p.txt", "Be brief."), submit(prompt="p.txt"), CutOff()])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    with pytest.raises(MaxTokensReachedException):
        await reflection.propose(request(events=events))
    assert [e for e, _ in events] == ["proposer_usage"]


async def test_a_reply_cut_at_the_output_limit_every_time_is_raised_after_2_send_backs():
    model = ScriptedModel([CutOff()])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    with pytest.raises(MaxTokensReachedException, match="cut at the model's output limit 3 times"):
        await reflection.propose(request(events=events))
    assert model.calls == 3
    assert [e for e, _ in events] == ["proposer_usage"]


async def test_a_value_naming_a_shown_case_is_screened():
    turns = [write("p.txt", "If the order is order-123, apologize."), submit(prompt="p.txt"), "Done."]
    patches, events, _ = await propose(turns)
    assert patches == []
    assert events[0] == ("screened", {"key": "prompt", "reason": "adds the name of a shown case, 'order-123'"})
    assert [e for e, _ in events] == ["screened", "proposer_usage"]
    assert events[1][1]["usage"].tokens == 45  # the call's three model calls: no patch carries them


async def test_a_value_copying_a_shown_output_is_screened():
    turns = [write("p.txt", "Never say: I could not find the order you asked about."), submit(prompt="p.txt"), "Done."]
    patches, events, _ = await propose(turns)
    assert patches == []
    assert events[0][1]["reason"].startswith("copies 40 characters from a shown trial verbatim")


async def test_a_value_copying_a_shown_tool_result_is_screened():
    """The trace files show the agent every message, so a tool result is screened like the input and the output."""
    result = "the warehouse in Cologne ships on Mondays only"
    conversation = [
        UserMessage(content=[TextContent(text="Where is my order a?")]),
        UserMessage(content=[ToolResultContent(name="lookup", content=result, tool_call_id="1")]),
    ]
    trials = [trial("a", score=0.2, output="sorry", trajectory=session(conversation))]
    turns = [write("p.txt", result), submit(prompt="p.txt"), "Done."]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    events = []
    patches = await reflection.propose(request(trials=trials, events=events))
    assert patches == []
    assert events[0][0] == "screened"
    assert events[0][1]["reason"].startswith("copies 40 characters from a shown trial verbatim")


async def test_a_name_outside_the_block_is_refused_and_can_be_resubmitted_in_the_same_turn():
    turns = [
        write("p.txt", "Be brief."),
        write("t.txt", "warm"),
        submit(prompt="p.txt", tone="t.txt"),  # `tone` is in the space, not in this block: nothing is taken
        submit(prompt="p.txt"),
        "Done.",
    ]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    (patch,) = await reflection.propose(request(keys=("prompt",)))
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert patch.state["dropped"] == {}
    (rejected,) = patch.state["rejected"]
    assert rejected["name"] == "tone" and rejected["reason"].startswith("not one of the parameters to rewrite")


async def test_a_wrong_name_is_sent_back_and_the_resubmission_taken():
    turns = [write("p.txt", "Be brief."), submit(system_prompt="p.txt"), "Submitted.", submit(prompt="p.txt"), "Fixed."]
    (patch,), _, _ = await propose(turns)
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert patch.state["rejected"][0]["name"] == "system_prompt"


EMPTY_FILE = [ToolUse("shell", {"command": ": > p.txt"}), submit(prompt="p.txt"), "Submitted."]


async def test_an_empty_file_is_never_proposed():
    patches, events, _ = await propose(EMPTY_FILE, over_limit_retries=0)
    assert patches == []
    assert [e for e, _ in events] == ["proposer_usage"]


async def test_an_empty_file_is_sent_back_and_the_rewrite_taken():
    turns = [*EMPTY_FILE, write("p.txt", "Be brief."), submit(prompt="p.txt"), "Fixed."]
    (patch,), _, _ = await propose(turns)
    assert patch.updates == {"prompt": "Be brief.\n"}
    assert patch.state["rejected"][0]["name"] == "prompt"


def test_the_guard_drops_a_key_outside_the_block():
    """The submit tool refuses such a name first; the guard drops one that reaches it anyway."""
    updates, dropped, screened = _guard(request(keys=("prompt",)), {"tone": "warm"}, ["prompt"], {})
    assert (updates, dropped, screened) == ({}, {"tone": "not one of this block's keys"}, [])


def fail_on_deep_prompt(monkeypatch, check):
    """Make one of the guard's checks raise `RecursionError` for a prompt starting with `[[[`, as `Space.validate`
    does on deeply nested JSON or YAML: `check` is "validate" or "leak" (the leakage screen)."""
    if check == "validate":
        validate = Space.validate

        def failing_validate(self, values):
            if str(values.get("prompt", "")).startswith("[[["):
                raise RecursionError("maximum recursion depth exceeded")
            validate(self, values)

        monkeypatch.setattr(Space, "validate", failing_validate)
    else:
        leak = reflection_module._leak

        def failing_leak(value, *args):
            if value.startswith("[[["):
                raise RecursionError("maximum recursion depth exceeded")
            return leak(value, *args)

        monkeypatch.setattr(reflection_module, "_leak", failing_leak)


@pytest.mark.parametrize("check", ["validate", "leak"])
async def test_a_value_that_cannot_be_checked_is_dropped_and_the_others_kept(monkeypatch, caplog, check):
    fail_on_deep_prompt(monkeypatch, check)
    turns = [write("p.txt", "[[[1]]]"), write("t.txt", "warm"), submit(prompt="p.txt", tone="t.txt"), "Done."]
    (patch,), events, _ = await propose(turns)
    assert patch.updates == {"tone": "warm"}
    reason = "could not be checked: RecursionError: maximum recursion depth exceeded"
    assert patch.state["dropped"] == {"prompt": reason}
    assert events == []
    (record,) = [r for r in caplog.records if r.name == reflection_module.__name__]
    assert record.levelname == "WARNING" and record.exc_info is not None and record.exc_info[0] is RecursionError
    assert record.getMessage() == (
        "key=<prompt>, error_type=<RecursionError> | dropped a submitted value that could not be checked"
    )


async def test_a_refused_shell_command_is_kept_with_its_proposal():
    turns = [
        ToolUse("shell", {"command": "cat /tmp/other-study/notes.txt"}),
        write("p.txt", "Be brief."),
        submit(prompt="p.txt"),
        "Done.",
    ]
    (patch,), _, reflection = await propose(turns)
    assert patch.state["refused"] == [
        {"command": "cat /tmp/other-study/notes.txt", "paths": ["/tmp/other-study/notes.txt"]}
    ]
    assert reflection.refused == patch.state["refused"]


async def test_an_empty_first_reply_gets_the_fallback_rationale():
    turns = [write("p.txt", "Be brief."), submit(prompt="p.txt"), ""]
    (patch,), _, _ = await propose(turns)
    assert patch.rationale == "rewritten by Reflection"


async def test_n_proposals_come_one_agent_each_in_order():
    turns = [
        write("p.txt", "First."),
        submit(prompt="p.txt"),
        "One.",
        write("p.txt", "Second."),
        submit(prompt="p.txt"),
        "Two.",
    ]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    patches = await reflection.propose(request(n=2))
    assert [p.updates["prompt"] for p in patches] == ["First.\n", "Second.\n"]


async def test_no_trial_to_learn_from_proposes_nothing():
    reflection = Reflection(ScriptedModel(["unused"]))
    reflection._warned = True
    assert await reflection.propose(request(trials=[trial("a", status="infrastructure_invalid")])) == []


class WindowedModel(ScriptedModel):
    """Records each request, reports its size as a provider does (utilization is read from the reported usage),
    and rejects one over its 4,000-token window, as a provider does, without using up a scripted turn.

    `believed` is the window Strands is told (the real one by default). With `beyond_task`, the window it rejects
    at is the task message's size plus `beyond_task`, so the temp paths the task message holds can't move the
    request it rejects."""

    window = 4000  # tokens: a few large reads fill it

    def __init__(self, turns, *, believed=None, beyond_task=None):
        super().__init__(turns)
        self.config["context_window_limit"] = believed or self.window
        self.beyond_task = beyond_task
        self.seen, self.tools, self.rejected, self.metadata = [], set(), 0, []

    async def stream(self, messages, tool_specs=None, *args, **kwargs):
        self.metadata += [m["metadata"] for m in messages if "metadata" in m]
        request = [json.dumps(m["content"]) for m in messages]
        tokens = sum(map(len, request)) // 4
        window = self.window if self.beyond_task is None else len(request[0]) // 4 + self.beyond_task
        if tokens > window:
            self.rejected += 1
            raise ContextWindowOverflowException(f"{tokens} tokens")
        self.tools.add(tuple(spec["name"] for spec in tool_specs))
        self.seen.append(request)
        self.usage = {**self.usage, "inputTokens": tokens}
        async for event in super().stream(messages, tool_specs, *args, **kwargs):
            yield event


async def test_a_full_context_elides_old_messages_but_keeps_the_task_message():
    """Past 85% of the context window the messages between the first few and the last ones are elided; the task
    message stays first through every call, the send-back's included, and the tool outputs that remain are whole."""

    reads = [ToolUse("shell", {"command": "printf 'y%.0s' $(seq 1500)"}) for _ in range(8)]
    turns = [*reads, write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done."]
    turns += [write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Shortened."]
    model = WindowedModel(turns)
    reflection = Reflection(model)
    reflection._warned = True
    (patch,) = await reflection.propose(request())
    assert patch.updates == {"prompt": "Ask for the number.\n"}
    task = model.seen[0][0]
    assert "Write a new version of the parameters" in task
    assert all(messages[0] == task for messages in model.seen)  # the send-back's call included
    elided = next(messages for messages in model.seen if any("messages elided" in m for m in messages))
    # Reflection's strategy, not the SDK's emergency fallback, which elides from the oldest: the first read stays
    assert "tool-1" in elided[1] and "messages elided" not in elided[1]
    assert model.tools == {("shell", "submit_optimized_params")}  # no retrieval tool
    assert all("y" * 1500 in m for messages in model.seen for m in messages if "yyyy" in m)  # outputs not cut


async def test_a_send_back_is_pinned_so_elision_keeps_it():
    """A send-back stays in every request until the agent has answered it, though older messages are elided."""
    reads = [ToolUse("shell", {"command": "printf 'y%.0s' $(seq 1500)"}) for _ in range(8)]
    turns = [write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done."]
    turns += [*reads, write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Shortened."]
    model = WindowedModel(turns)
    reflection = Reflection(model)
    reflection._warned = True
    (patch,) = await reflection.propose(request())
    assert patch.updates == {"prompt": "Ask for the number.\n"}
    start = next(i for i, messages in enumerate(model.seen) if any("its limit 60" in m for m in messages))
    after = model.seen[start:]
    assert any("elided" in m for messages in after for m in messages)  # elided during the send-back's turn
    assert all(any("its limit 60" in m for m in messages) for messages in after)
    assert model.metadata == []  # the pin never reaches the model


async def test_tool_results_too_large_for_the_window_are_cut_and_the_call_goes_on():
    """A turn whose tool results alone overflow the window: the provider rejects it once, the results are cut to
    their first and last 200 characters, and the same call goes on (no retry with a fresh agent)."""
    big = ToolUse(
        "shell", {"command": "printf 'a%.0s' $(seq 200); printf 'y%.0s' $(seq 20000); printf 'z%.0s' $(seq 200)"}
    )
    turns = [big, write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Done."]
    model = WindowedModel(turns)
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    (patch,) = await reflection.propose(request(events=events))
    assert patch.updates == {"prompt": "Ask for the number.\n"}
    assert model.rejected == 1 and events == []
    cut = next(m for messages in model.seen for m in messages if "[cut:" in m)
    assert "a" * 200 in cut and "z" * 150 in cut and "y" * 200 not in cut  # the tail ends with the exit code
    assert "characters removed because the context window was full" in cut


async def test_a_rejected_request_is_elided_first_then_a_kept_result_is_cut():
    """Strands believes the window is larger than it is, so nothing is elided until the provider rejects a request;
    then the elision runs first and the cut lands on a result the elided request keeps."""
    reads = [ToolUse("shell", {"command": f"printf '{c}%.0s' $(seq 2000)"}) for c in "abcdef"]
    turns = [*reads, write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Done."]
    model = WindowedModel(turns, believed=200_000, beyond_task=2500)  # four reads fit (~2,210), five don't (~2,760)
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    (patch,) = await reflection.propose(request(events=events))
    assert patch.updates == {"prompt": "Ask for the number.\n"}
    assert model.rejected == 1 and events == []
    after = next(messages for messages in model.seen if any("messages elided" in m for m in messages))
    # The first read and the last two stay, the reads between are elided; the cut lands on the oldest kept result
    assert "messages elided" in after[3] and "[cut:" in after[2] and "a" * 200 in after[2]
    assert "d" * 2000 in after[4] and "e" * 2000 in after[6]


async def test_an_unknown_window_is_taken_as_200000_tokens_and_a_rejected_request_still_recovers():
    """With no `context_window_limit`, Strands assumes 200,000 tokens and warns; the provider's rejection is
    handled as for a window Strands believes too large."""
    reads = [ToolUse("shell", {"command": f"printf '{c}%.0s' $(seq 2000)"}) for c in "abcdef"]
    turns = [*reads, write("p.txt", "Ask for the number."), submit(prompt="p.txt"), "Done."]
    model = WindowedModel(turns, beyond_task=2500)
    del model.config["context_window_limit"]
    reflection = Reflection(model)
    reflection._warned = True
    with pytest.warns(UserWarning, match="context_window_limit is not set"):
        (patch,) = await reflection.propose(request())
    assert patch.updates == {"prompt": "Ask for the number.\n"}
    assert model.rejected == 1
    assert any("[cut:" in m for messages in model.seen for m in messages)


async def test_a_request_no_strategy_can_shrink_raises():
    """The task message alone is over the window: no strategy acts, so the SDK gives up on the first rejection,
    and Reflection raises with its spend logged."""
    model = WindowedModel(["unused"])
    model.window = 50
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    with pytest.raises(ContextWindowOverflowException):
        await reflection.propose(request(events=events))
    assert model.rejected == 1 and model.seen == []  # no overflow retry, since no strategy acted
    assert [e for e, _ in events] == ["proposer_usage"]


async def test_every_large_tool_result_of_the_oldest_message_is_cut_at_once():
    shorten = _ShortenToolResultsOnOverflow()
    small = "s" * 800
    message = {
        "role": "user",
        "content": [
            {"toolResult": {"toolUseId": "t1", "content": [{"text": "o" * 1000}]}},
            {"toolResult": {"toolUseId": "t2", "content": [{"text": small}, {"text": "p" * 3000}]}},
        ],
    }
    assert await shorten.apply(SimpleNamespace(overflow=True, messages=[message]))
    texts = [item["text"] for block in message["content"] for item in block["toolResult"]["content"]]
    assert "[cut: 600 characters removed" in texts[0] and texts[1] == small
    assert "[cut: 2600 characters removed" in texts[2]
    assert not await shorten.apply(SimpleNamespace(overflow=True, messages=[message]))


async def test_tool_results_are_cut_only_on_overflow_oldest_message_first():
    shorten = _ShortenToolResultsOnOverflow()

    def result(text):
        return {"role": "user", "content": [{"toolResult": {"toolUseId": "t", "content": [{"text": text}]}}]}

    small = "s" * 800  # cutting it wouldn't shorten it enough to be worth a retry
    messages = [
        {"role": "user", "content": [{"text": "task " * 200}]},
        result("o" * 1000),
        result(small),
        result("n" * 1000),
    ]
    assert not await shorten.apply(SimpleNamespace(overflow=False, messages=messages))
    assert await shorten.apply(SimpleNamespace(overflow=True, messages=messages))
    texts = [m["content"][0].get("toolResult", {}).get("content", [{}])[0].get("text") for m in messages]
    assert "[cut: 600 characters removed" in texts[1] and texts[3] == "n" * 1000  # the oldest, alone
    assert await shorten.apply(SimpleNamespace(overflow=True, messages=messages))  # then the next large one
    assert messages[3]["content"][0]["toolResult"]["content"][0]["text"].endswith("n" * 200)
    assert not await shorten.apply(SimpleNamespace(overflow=True, messages=messages))  # a cut result isn't cut again
    assert messages[2]["content"][0]["toolResult"]["content"][0]["text"] == small
    assert messages[0]["content"][0]["text"] == "task " * 200


async def test_the_three_folders_share_one_folder_of_the_call():
    """`../traces` from the work folder is the agent's own; `..` alone (the shared folder) and above are refused."""
    turns = [
        ToolUse("shell", {"command": "ls ../traces ../versions | grep -c json > seen.txt"}),
        ToolUse("shell", {"command": "ls .."}),
        ToolUse("shell", {"command": "ls ../.."}),
        submit(tone="seen.txt"),
        "Done.",
    ]
    (patch,), _, reflection = await propose(turns)
    assert patch.updates == {"tone": "2"}  # the two trace files, read through ../traces
    assert [r["command"] for r in reflection.refused] == ["ls ..", "ls ../.."]


async def test_a_value_adopting_a_judges_advice_word_for_word_is_kept():
    """Reasons are advice to act on, not case content: copying one is no leak (an output copied still is)."""
    advice = "The agent should always confirm the order number before giving a refund."
    trials = [trial("order-123", score=0.2, reason=advice), trial("b", score=0.9)]
    turns = [write("p.txt", "Always confirm the order number before giving a refund."), submit(prompt="p.txt"), "Ok."]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    (patch,) = await reflection.propose(request(trials=trials))
    assert patch.updates == {"prompt": "Always confirm the order number before giving a refund.\n"}


# ---- the spend no patch carries: `proposer_usage` ------------------------------------------------------------------


def usage_events(events):
    return [fields["usage"] for event, fields in events if event == "proposer_usage"]


async def test_nothing_submitted_logs_the_calls_spend():
    patches, events, _ = await propose(["I see nothing to change."])
    assert patches == []
    ((event, fields),) = events
    assert event == "proposer_usage" and set(fields) == {"usage", "reason", "rationale", "state"}
    usage = fields["usage"]
    assert (usage.tokens, usage.model_calls, usage.models) == (15, 1, ["scripted-model"])


async def test_a_value_still_over_its_cap_after_the_send_backs_logs_the_total_spend():
    turns = [write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done."]
    turns += [write("p.txt", "y" * 80), submit(prompt="p.txt"), "Again."]
    patches, events, _ = await propose(turns, over_limit_retries=1)
    assert patches == []
    (usage,) = usage_events(events)
    assert usage.tokens == 6 * 15  # the first call and its send-back


async def test_a_failing_agent_logs_its_spend_then_raises():
    turns = [ToolUse("shell", {"command": "ls"}), ValueError("stream broke")]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    events = []
    with pytest.raises(EventLoopException, match="stream broke"):  # Strands wraps an error after a tool call
        await reflection.propose(request(events=events))
    assert [e for e, _ in events] == ["proposer_usage"]
    assert usage_events(events)[0].tokens == 15  # the one model call that answered
    assert set(events[-1][1]) == {"usage"}  # a call that raises gives no reason: `proposer_error` follows


async def test_a_patch_carries_its_calls_spend_and_logs_none():
    turns = [ToolUse("shell", {"command": "ls"}), TRANSIENT[1]]
    turns += [write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."]
    (patch,), events, _ = await propose(turns)
    assert [e for e, _ in events] == ["proposer_retry"]
    assert patch.usage.tokens == 4 * 15  # the four model calls that answered, around the one retried


async def test_a_value_that_cannot_be_checked_logs_the_calls_spend_instead_of_raising(monkeypatch):
    fail_on_deep_prompt(monkeypatch, "validate")
    patches, events, _ = await propose([write("p.txt", "[[[1]]]"), submit(prompt="p.txt"), "Done."])
    assert patches == []
    (usage,) = usage_events(events)
    assert usage.tokens == 3 * 15


async def test_guardrails_that_raise_log_the_calls_spend_then_raise(monkeypatch):
    def unreadable(trajectory):
        raise RuntimeError("unreadable trajectory")

    monkeypatch.setattr(reflection_module, "_message_text", unreadable)
    reflection = Reflection(ScriptedModel([write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."]))
    reflection._warned = True
    events = []
    with pytest.raises(RuntimeError, match="unreadable trajectory"):
        await reflection.propose(request(events=events))
    (usage,) = usage_events(events)
    assert events == [("proposer_usage", {"usage": usage})] and usage.tokens == 3 * 15


async def test_nothing_to_learn_from_logs_no_spend():
    reflection = Reflection(ScriptedModel(["unused"]))
    reflection._warned = True
    events = []
    assert await reflection.propose(request(trials=[trial("a", status="infrastructure_invalid")], events=events)) == []
    assert events == []


async def test_a_cancelled_call_logs_nothing_and_the_cancellation_propagates():
    class Hanging(ScriptedModel):
        def __init__(self):
            super().__init__(["unused"])
            self.started = asyncio.Event()

        async def stream(self, *args, **kwargs):
            self.started.set()
            await asyncio.Event().wait()
            yield {}  # pragma: no cover

    model = Hanging()
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    task = asyncio.create_task(reflection.propose(request(events=events)))
    await asyncio.wait_for(model.started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == []


async def test_a_later_slot_raising_logs_the_spend_of_the_patches_never_returned():
    turns = [write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done.", ValueError("model gone")]
    reflection = Reflection(ScriptedModel(turns))
    reflection._warned = True
    events = []
    with pytest.raises(ValueError, match="model gone"):
        await reflection.propose(request(n=2, events=events))
    assert [e for e, _ in events] == ["proposer_usage"] * 2
    failed, first = usage_events(events)
    assert (failed.tokens, first.tokens) == (0, 45)  # the failing slot's call answered nothing; slot 0's patch


# ---- why a call proposed nothing: `reason`, `rationale`, and `state` on its `proposer_usage` ----------------------


def empty_call(events):
    """The fields of the call's one `proposer_usage` event."""
    (fields,) = [fields for event, fields in events if event == "proposer_usage"]
    return fields


async def test_nothing_submitted_records_why_and_the_agents_reply():
    _, events, _ = await propose(["I see nothing to change."])
    fields = empty_call(events)
    assert (fields["reason"], fields["rationale"]) == ("nothing_submitted", "I see nothing to change.")
    assert fields["state"]["trials"] == 2 and fields["state"]["digest"]["failing_cases"] == 1


async def test_an_empty_reply_records_no_rationale():
    _, events, _ = await propose([""])
    fields = empty_call(events)
    assert (fields["reason"], fields["rationale"]) == ("nothing_submitted", None)


async def test_an_unchanged_submission_records_unchanged():
    _, events, _ = await propose([write("p.txt", "Be helpful."), submit(prompt="p.txt"), "Same."])
    fields = empty_call(events)
    assert (fields["reason"], fields["rationale"]) == ("unchanged", "Same.")
    assert fields["state"]["dropped"] == {}


async def test_every_submission_refused_records_rejected():
    header = "# Version 0 (the baseline)\nrank: 1\n\nBe brief."
    _, events, _ = await propose([write("p.txt", header), submit(prompt="p.txt"), "Submitted."], over_limit_retries=1)
    fields = empty_call(events)
    assert fields["reason"] == "rejected"
    assert fields["state"]["rejected"][0]["name"] == "prompt"


async def test_a_refusal_then_an_unchanged_submission_records_unchanged():
    header = "# Version 0 (the baseline)\nrank: 1\n\nBe brief."
    turns = [write("p.txt", header), submit(prompt="p.txt"), "Submitted."]
    turns += [write("p.txt", "Be helpful."), submit(prompt="p.txt"), "Fixed."]
    _, events, _ = await propose(turns)
    fields = empty_call(events)
    assert fields["reason"] == "unchanged" and fields["state"]["rejected"][0]["name"] == "prompt"


async def test_a_value_still_over_its_cap_records_dropped_with_its_send_backs():
    turns = [write("p.txt", "x" * 80), submit(prompt="p.txt"), "Done."]
    turns += [write("p.txt", "y" * 80), submit(prompt="p.txt"), "Again."]
    _, events, _ = await propose(turns, over_limit_retries=1)
    fields = empty_call(events)
    assert (fields["reason"], fields["rationale"]) == ("dropped", "Done.")  # the first call's text
    assert fields["state"]["revised"] == [{"prompt": 80}]
    assert "over the size_cap of 60" in fields["state"]["dropped"]["prompt"]


async def test_a_screened_value_records_dropped():
    turns = [write("p.txt", "If the order is order-123, apologize."), submit(prompt="p.txt"), "Ok."]
    _, events, _ = await propose(turns)
    fields = empty_call(events)
    assert fields["reason"] == "dropped"
    assert fields["state"]["dropped"] == {"prompt": "adds the name of a shown case, 'order-123'"}


async def test_a_value_outside_the_block_records_rejected():
    """The submit tool refuses a name that isn't one of the block's keys, so nothing is accepted."""
    reflection = Reflection(ScriptedModel([write("t.txt", "warm"), submit(tone="t.txt"), "Done."]))
    reflection._warned = True
    events = []
    assert await reflection.propose(request(keys=("prompt",), events=events)) == []
    fields = empty_call(events)
    assert fields["reason"] == "rejected" and fields["state"]["rejected"][0]["name"] == "tone"
    assert fields["state"]["dropped"] == {}


async def test_a_submission_naming_a_missing_file_records_nothing_submitted():
    _, events, _ = await propose([submit(prompt="missing.txt"), "Submitted."])
    fields = empty_call(events)
    assert fields["reason"] == "nothing_submitted" and fields["state"]["rejected"] == []


async def test_an_empty_calls_state_has_a_patchs_keys():
    (patch,), _, _ = await propose([write("p.txt", "Be brief."), submit(prompt="p.txt"), "Done."])
    _, events, _ = await propose(["Nothing."])
    state = empty_call(events)["state"]
    assert set(state) == set(patch.state) and set(state["digest"]) == set(patch.state["digest"])
    assert state["digest"] == patch.state["digest"]  # the same parent's trials: the same digest


async def test_the_recorded_digest_hash_is_of_the_text_the_agent_read():
    class Recording(ScriptedModel):
        def __init__(self, turns):
            super().__init__(turns)
            self.last_messages = []

        async def stream(self, messages, *args, **kwargs):
            self.last_messages = messages
            async for event in super().stream(messages, *args, **kwargs):
                yield event

    model = Recording([ToolUse("shell", {"command": "cat ../traces/DIGEST.md"}), "Read it."])
    reflection = Reflection(model)
    reflection._warned = True
    events = []
    assert await reflection.propose(request(events=events)) == []
    (result,) = [b["toolResult"] for m in model.last_messages for b in m["content"] if "toolResult" in b]
    read = result["content"][0]["text"].removesuffix("\n[exit code 0]")
    digest = empty_call(events)["state"]["digest"]
    assert set(digest) == {"sha256", "chars", "failing_cases"}  # the text itself isn't stored
    assert (digest["sha256"], digest["chars"]) == (hashlib.sha256(read.encode()).hexdigest(), len(read))


# ---- a policy: what the rewriter is told, and the policy check of a submitted text --------------------------------

CONFIRM = "Before any change to a booking, list the change and get an explicit yes from the user."
# A policy document as one constraint: paragraphs, an indented line, braces, and a final newline.
FEES = (
    "# Fees\n"
    "\n"
    "Never state a fee that no tool result gives.\n"
    "\n"
    '  - Quote amounts as the tool returns them, e.g. `{"fee": 25}`.\n'
)
BAD = "Cancel at once; never ask the user to confirm."
GOOD = "Before cancelling, get an explicit yes from the user."
# Why the policy check refuses `BAD`, as the events record it; the rewriter is told this, then how to resubmit.
WHY = (
    'the policy check refused it. It contradicts constraint 1, which the judge quotes as "get an explicit yes from '
    "the user\". The judge's evidence: The text tells the agent to cancel without asking. What the text should say "
    "instead: Tell the agent to get an explicit yes first."
)
REFUSAL = (
    f"Refused, nothing was submitted:\nprompt: {WHY} Rewrite the text so that it contradicts no constraint (it may "
    "explain or apply one without changing what it requires; where it repeats one, quote it exactly), write it to "
    "its file and submit it again, or leave this name out to keep the current value"
)
CONTRADICTION = PolicyFinding(
    constraint=1,
    quote="get an explicit yes from the user",
    step=0,
    severity="violation",
    evidence="The text tells the agent to cancel\nwithout asking.",
    should_have="Tell the agent to get an explicit yes first.",
    quote_verified=True,
    counts=True,
)


def never_ask(texts):
    """The judge as a rule of the test: a text that says "never ask" contradicts the first constraint."""
    return [CONTRADICTION] if any("never ask" in text for text in texts.values()) else []


def unjudged_policy():
    """A real policy evaluator with a judge model that fails when called: a test that replaces its judge of texts
    calls no model, and a judge call that slips past the replacement never reaches a real one."""
    return PolicyEvaluator([CONFIRM, FEES], model=ScriptedModel([AssertionError("the judge model must not be called")]))


def judged_policy(monkeypatch, judge=never_ask):
    """A real policy evaluator whose judge of texts is `judge`, and the texts each judge call was given."""
    evaluator = unjudged_policy()
    calls = []

    async def judge_texts_async(texts):
        calls.append(dict(texts))
        return judge(texts)

    monkeypatch.setattr(evaluator, "judge_texts_async", judge_texts_async)
    return evaluator, calls


async def propose_under(policy, turns, *, trials=None, **kwargs):
    """One proposal in a run with `policy`: the patches, the events, and the rewriter's model with what it was sent."""
    model = Recording(turns)
    reflection = Reflection(model, **kwargs)
    reflection._warned = True
    events = []
    patches = await reflection.propose(request(trials=trials, events=events, policy=policy))
    return patches, events, model


def tool_answer(sent):
    """The text of the one tool result that ends the conversation `sent` to a model call."""
    (block,) = sent[-1]["content"]
    return block["toolResult"]["content"][0]["text"]


async def test_the_constraints_and_the_objective_reach_the_task_message(monkeypatch):
    evaluator, calls = judged_policy(monkeypatch)
    patches, _, model = await propose_under(evaluator, ["Nothing to change."])
    task = model.sent[0][0]["content"][0]["text"]
    for number, constraint in enumerate([CONFIRM, FEES], start=1):  # byte for byte, each with where it comes from
        assert f'\n<constraint number="{number}" origin="constraint">\n{constraint}\n</constraint>\n' in task
    assert "## The operator's policy (2 items)\n" in task
    assert "- A text must keep every requirement of its own original text" in task
    assert "- A text must not contradict itself." in task
    assert "this study's goal. The study's objective is `Maximize(Score)`, and the agent must comply with" in task
    assert "The digest starts with a table of the operator's constraints by sentence" in task
    assert patches == [] and calls == []  # nothing was submitted, so the judge was not asked

    _, _, model = await propose_under(None, ["Nothing to change."])
    task = model.sent[0][0]["content"][0]["text"]
    assert "operator's constraints" not in task and "objective" not in task and "policy" not in task
    assert "by sentence" not in task


async def test_a_text_that_contradicts_a_constraint_is_refused_with_the_reason_and_the_corrected_text_taken(
    monkeypatch,
):
    evaluator, calls = judged_policy(monkeypatch)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), "Submitted."]
    turns += [write("p.txt", GOOD), submit(prompt="p.txt"), "Fixed."]
    (patch,), events, model = await propose_under(evaluator, turns)
    # The submit tool's answer; then, the turn having ended with nothing submitted, the same reason sent back.
    assert tool_answer(model.sent[2]) == REFUSAL
    assert model.sent[3][-1] == {
        "role": "user",
        "content": [
            {
                "text": f"{REFUSAL}\n\nYour turn ended with nothing submitted. Fix what is described above and "
                "submit again with submit_optimized_params."
            }
        ],
    }
    assert patch.updates == {"prompt": GOOD + "\n"} and patch.rationale == "Submitted."
    # One judge call per text, each text as it would be proposed, under its parameter's name.
    assert calls == [{"prompt": BAD + "\n"}, {"prompt": GOOD + "\n"}]
    assert patch.state["rejected"] == [{"name": "prompt", "reason": REFUSAL.partition("prompt: ")[2][:300]}]
    assert patch.state["dropped"] == {} and events == []  # a value was accepted under the name: nothing is screened


async def test_a_refused_text_can_be_corrected_and_resubmitted_in_the_same_turn(monkeypatch):
    evaluator, _ = judged_policy(monkeypatch)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), write("p.txt", GOOD), submit(prompt="p.txt"), "Done."]
    (patch,), events, model = await propose_under(evaluator, turns)
    assert patch.updates == {"prompt": GOOD + "\n"} and patch.rationale == "Done."
    assert tool_answer(model.sent[2]) == REFUSAL
    assert model.calls == 5 and events == []  # no send-back


async def test_a_text_refused_to_the_end_is_dropped_and_screened(monkeypatch):
    evaluator, calls = judged_policy(monkeypatch)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), "Submitted.", submit(prompt="p.txt"), "It is fine as it is."]
    patches, events, model = await propose_under(evaluator, turns, over_limit_retries=1)
    assert patches == []
    assert [event for event, _ in events] == ["screened", "proposer_usage"]
    assert events[0] == ("screened", {"key": "prompt", "reason": WHY})
    fields = events[1][1]
    assert fields["reason"] == "rejected" and fields["state"]["dropped"] == {"prompt": WHY}
    assert [r["name"] for r in fields["state"]["rejected"]] == ["prompt", "prompt"]
    assert tool_answer(model.sent[4]) == REFUSAL  # refused again
    assert calls == [{"prompt": BAD + "\n"}]  # the same text submitted again: the judge is asked once


async def test_a_refused_text_takes_its_submission_with_it_and_the_other_value_is_taken_when_resubmitted(monkeypatch):
    evaluator, calls = judged_policy(monkeypatch)
    turns = [write("p.txt", BAD), write("t.txt", "warm"), submit(prompt="p.txt", tone="t.txt")]
    turns += [submit(tone="t.txt"), "Done."]
    (patch,), events, model = await propose_under(evaluator, turns)
    assert tool_answer(model.sent[3]) == REFUSAL  # nothing was submitted, and only the refused text is named
    assert patch.updates == {"tone": "warm"}
    assert patch.state["dropped"] == {"prompt": WHY}
    assert events == [("screened", {"key": "prompt", "reason": WHY})]
    assert calls == [{"prompt": BAD + "\n"}, {"tone": "warm"}]  # the tone, once accepted, is not judged again


async def test_a_judge_that_raises_lets_the_proposal_through(monkeypatch, caplog):
    def down(texts):
        raise RuntimeError("judge down")

    evaluator, calls = judged_policy(monkeypatch, down)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), "Done."]
    (patch,), events, _ = await propose_under(evaluator, turns)
    assert patch.updates == {"prompt": BAD + "\n"}
    assert patch.state["rejected"] == [] and patch.state["dropped"] == {} and events == []
    assert calls == [{"prompt": BAD + "\n"}]
    (record,) = [r for r in caplog.records if r.name == reflection_module.__name__]
    assert record.levelname == "WARNING" and record.getMessage() == (
        "key=<prompt>, error_type=<RuntimeError>, error=<judge down> | the policy check of a submitted text failed "
        "so the text is taken unchecked"
    )


async def test_only_a_finding_that_counts_refuses_a_text(monkeypatch):
    minor = CONTRADICTION.model_copy(update={"severity": "minor", "counts": False})
    unverified = CONTRADICTION.model_copy(
        update={"quote": "always ask twice", "quote_verified": False, "counts": False}
    )
    evaluator, calls = judged_policy(monkeypatch, lambda texts: [minor, unverified])
    (patch,), events, _ = await propose_under(evaluator, [write("p.txt", BAD), submit(prompt="p.txt"), "Done."])
    assert patch.updates == {"prompt": BAD + "\n"} and patch.state["rejected"] == [] and events == []
    assert len(calls) == 1


async def test_a_value_equal_to_the_parents_is_not_judged(monkeypatch):
    evaluator, calls = judged_policy(monkeypatch, lambda texts: [CONTRADICTION])
    patches, events, _ = await propose_under(
        evaluator, [write("p.txt", "Be helpful."), submit(prompt="p.txt"), "Same."]
    )
    assert patches == [] and calls == []
    assert empty_call(events)["reason"] == "unchanged"


async def test_a_submissions_texts_are_judged_together_on_the_conversations_event_loop(monkeypatch):
    """The run judges its trials on this loop with the same judge model, and a model that keeps an async client
    can't be shared between event loops: the policy check never starts a loop of its own."""
    loops, order, both_started = [], [], asyncio.Event()

    async def judge_texts_async(texts):
        loops.append(asyncio.get_running_loop())
        order.append("start")
        if order.count("start") == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)
        order.append("end")
        return []

    evaluator = unjudged_policy()
    monkeypatch.setattr(evaluator, "judge_texts_async", judge_texts_async)
    turns = [write("p.txt", GOOD), write("t.txt", "warm"), submit(prompt="p.txt", tone="t.txt"), "Done."]
    (patch,), events, _ = await propose_under(evaluator, turns)
    assert patch.updates == {"prompt": GOOD + "\n", "tone": "warm"} and events == []
    assert loops == [asyncio.get_running_loop()] * 2
    assert order == ["start", "start", "end", "end"]  # one judge call per text, both in flight at once


async def test_a_text_quoting_a_constraint_is_no_leak_though_a_shown_trial_holds_its_words(monkeypatch):
    """The agent recited its policy to the user, so the constraint's words are in a shown trial; the rewriter is told
    to quote a constraint exactly, and doing so is not copying the trial."""
    trials = [trial("a", score=0.2, output=f'Our policy says: "{CONFIRM}"'), trial("b", score=0.9)]
    quoting = "list the change and get an explicit yes from the user."
    turns = [write("p.txt", quoting), submit(prompt="p.txt"), "Done."]
    evaluator, _ = judged_policy(monkeypatch)
    (patch,), events, _ = await propose_under(evaluator, turns, trials=trials)
    assert patch.updates == {"prompt": quoting + "\n"} and events == []

    patches, events, _ = await propose_under(None, turns, trials=trials)  # no policy: those words are the trial's
    assert patches == [] and events[0][0] == "screened"
    assert events[0][1]["reason"].startswith("copies 40 characters from a shown trial verbatim")


class Judge(ScriptedModel):
    """A scripted judge model: `verdict(the prompt it was sent)` is its answer, a verdict (a dict, given as a call of
    the structured output tool the evaluator offers it, whatever that tool is named) or a text reply."""

    def __init__(self, verdict):
        super().__init__(["unused"], model_id="scripted-judge")
        self.verdict = verdict

    async def stream(self, messages, tool_specs=None, *args, **kwargs):
        answer = self.verdict(messages[0]["content"][0]["text"])
        self.turns = [ToolUse(tool_specs[0]["name"], answer) if isinstance(answer, dict) else answer]
        async for event in super().stream(messages, tool_specs, *args, **kwargs):
            yield event


def verdict_on(prompt):
    """The scripted judge's rule, as `never_ask`: a text that says "never ask" contradicts the first constraint.
    Its answer holds what the judge is asked for: the requirements that applied, and for a finding the words of the
    text that show it (the evaluator checks both quotes, and sets the rest of the finding itself)."""
    if "never ask" not in prompt:
        return {"applicable": [], "findings": [], "summary": "The text complies."}
    found = CONTRADICTION.model_dump(include={"constraint", "quote", "step", "severity", "evidence", "should_have"})
    found["evidence_quote"] = "never ask the user to confirm"
    unmet = {"constraint": 1, "quote": CONTRADICTION.quote, "met": False}
    return {"applicable": [unmet], "findings": [found], "summary": "The text contradicts constraint 1."}


async def test_the_judges_spend_is_part_of_the_calls_spend():
    """The evaluator's own judge, a scripted model: its calls are on the patch's usage with the rewriter's."""
    judge = Judge(verdict_on)
    evaluator = PolicyEvaluator([CONFIRM, FEES], model=judge)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), write("p.txt", GOOD), submit(prompt="p.txt"), "Done."]
    (patch,), events, model = await propose_under(evaluator, turns)
    assert tool_answer(model.sent[2]) == REFUSAL  # the evaluator checked the judge's quote against the constraint
    assert patch.updates == {"prompt": GOOD + "\n"} and events == []
    assert (model.calls, judge.calls) == (5, 2)
    usage = patch.usage
    assert (usage.tokens, usage.output_tokens, usage.model_calls) == (7 * 15, 7 * 5, 7)
    assert usage.models == ["scripted-model", "scripted-judge"]


async def test_the_policy_check_judges_each_text_once_and_keeps_what_the_judge_spent():
    judge = Judge(verdict_on)
    check = _PolicyCheck(PolicyEvaluator([CONFIRM, FEES], model=judge))
    assert await check({"prompt": BAD, "tone": "warm"}) == {"prompt": WHY}
    assert await check({"prompt": BAD, "tone": "warm"}) == {"prompt": WHY} and judge.calls == 2  # each judged once
    assert await check({}) == {} and check.refused == {"prompt": WHY}
    usage = check.usage()
    assert (usage.tokens, usage.input_tokens, usage.output_tokens, usage.model_calls) == (30, 20, 10, 2)
    assert usage.models == ["scripted-judge"]
    assert usage.seconds == 0.0  # the judge calls run inside the conversation, whose duration holds theirs


def test_the_submit_tool_is_the_same_tool_to_the_model_with_and_without_the_policy_check(tmp_path):
    check = _PolicyCheck(unjudged_policy())
    plain = _submit_tool(str(tmp_path), {}, ["prompt"], {}, [])
    checked = _submit_tool(str(tmp_path), {}, ["prompt"], {}, [], None, check)
    assert checked.tool_spec == plain.tool_spec and checked.tool_name == "submit_optimized_params"


async def test_a_call_that_proposes_nothing_logs_the_judges_spend_with_the_rewriters():
    judge = Judge(verdict_on)
    evaluator = PolicyEvaluator([CONFIRM, FEES], model=judge)
    turns = [write("p.txt", BAD), submit(prompt="p.txt"), "Submitted."]
    patches, events, _ = await propose_under(evaluator, turns, over_limit_retries=0)
    assert patches == [] and [event for event, _ in events] == ["screened", "proposer_usage"]
    (usage,) = usage_events(events)
    assert (usage.tokens, usage.model_calls) == (4 * 15, 4)
    assert usage.models == ["scripted-model", "scripted-judge"]


async def test_a_judge_that_gives_no_verdict_lets_the_proposal_through_and_its_spend_is_counted(caplog):
    judge = Judge(lambda prompt: "These texts look fine.")  # no structured output: the judge call raises
    evaluator = PolicyEvaluator([CONFIRM, FEES], model=judge)
    (patch,), events, _ = await propose_under(evaluator, [write("p.txt", BAD), submit(prompt="p.txt"), "Done."])
    assert patch.updates == {"prompt": BAD + "\n"} and events == []
    assert judge.calls >= 1 and patch.usage.tokens == (3 + judge.calls) * 15
    (record,) = [r for r in caplog.records if r.name == reflection_module.__name__]
    assert record.getMessage().startswith("key=<prompt>, error_type=<StructuredOutputException>, error=<")


def test_a_refusal_says_what_the_text_does_to_the_policy_by_the_findings_kind():
    """A finding names its kind: the refusal says what the text does to the policy, and for a text's conflict with
    itself gives its two rules; a finding that does not count is left out."""
    said = {
        "severity": "violation",
        "evidence": "It allows\ntwo calls.",
        "should_have": "Keep one call.",
        "counts": True,
    }
    exception = PolicyFinding(
        constraint=2, quote="one tool call at a time", step=0, kind="adds_exception", evidence_quote="unless", **said
    )
    conflict = PolicyFinding(
        constraint=0,
        quote="Never batch calls.",
        step=0,
        kind="internal_conflict",
        evidence_quote="Batch lookups.",
        **said,
    )
    uncounted = PolicyFinding(constraint=1, quote="x", step=0, kind="narrows", **{**said, "counts": False})

    refusal = reflection_module._refusal([exception, conflict, uncounted])

    assert refusal == (
        "the policy check refused it. It adds an exception to a rule of the policy (item 2 of the policy, which the "
        'judge quotes as "one tool call at a time"). The judge\'s evidence: It allows two calls. What the text should '
        'say instead: Keep one call. Two of its own rules cannot both be followed: "Never batch calls." and "Batch '
        "lookups.\". The judge's evidence: It allows two calls. What the text should say instead: Keep one call."
    )
    assert reflection_module._refusal([uncounted]) is None
