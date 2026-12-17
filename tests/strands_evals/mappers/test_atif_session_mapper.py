import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from strands_evals.extractors.trace_extractor import TraceExtractor
from strands_evals.mappers import ATIFSessionMapper
from strands_evals.types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    EvaluationLevel,
    InferenceSpan,
    TextContent,
    ToolCallContent,
    ToolExecutionSpan,
    ToolResultContent,
    UserMessage,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "atif_v1_7_trajectory.json"
SESSION_ID = "session-1"
PROMPT = "How many Python files are in the repo, and what does the README say about tests?"
FINAL_ANSWER = "There are 42 Python files. The README says to run hatch test."
SUBAGENT_ANSWER = "The README says to run hatch test."


@pytest.fixture
def trajectory():
    return json.loads(FIXTURE_PATH.read_text())


@pytest.fixture
def session(trajectory):
    return _map(trajectory)


def _map(trajectory):
    return ATIFSessionMapper().map_to_session(trajectory, SESSION_ID)


def _trajectory(*steps):
    return {
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "agent", "version": "1"},
        "steps": [{"step_id": step_id, **step} for step_id, step in enumerate(steps, start=1)],
    }


def _spans(session, span_type):
    return [span for span in session.traces[0].spans if isinstance(span, span_type)]


def _root_agent(session):
    return next(span for span in _spans(session, AgentInvocationSpan) if span.span_info.parent_span_id is None)


def _children(session, span_type, parent):
    return [span for span in _spans(session, span_type) if span.span_info.parent_span_id == parent.span_info.span_id]


def _tool_span(session, name):
    return next(span for span in _spans(session, ToolExecutionSpan) if span.tool_call.name == name)


def _contents(message):
    return [
        part.text if isinstance(part, TextContent) else part.name if isinstance(part, ToolCallContent) else part.content
        for part in message.content
    ]


def _conversation(inference_span):
    return [_contents(message) for message in inference_span.messages]


def test_should_map_the_trajectory_to_one_trace_when_given_an_atif_v1_document(session):
    assert session.session_id == SESSION_ID
    assert len(session.traces) == 1
    assert session.traces[0].session_id == SESSION_ID


def test_should_describe_the_run_on_the_root_agent_span_when_mapping_a_trajectory(session):
    root = _root_agent(session)

    assert root.user_prompt == PROMPT
    assert root.agent_response == FINAL_ANSWER
    assert root.system_prompt == "You are a careful coding agent."
    assert [tool.name for tool in root.available_tools] == ["shell", "research"]
    assert root.available_tools[0].description == "Run a shell command"
    assert root.available_tools[0].parameters["required"] == ["command"]


def test_should_name_each_agent_when_mapping_agent_spans(session):
    names = sorted(span.metadata["agent_name"] for span in _spans(session, AgentInvocationSpan))

    assert names == ["coding-agent", "researcher"]


def test_should_emit_one_inference_span_per_agent_step_when_each_step_calls_the_model(session):
    assert len(_children(session, InferenceSpan, _root_agent(session))) == 2


def test_should_carry_the_whole_conversation_in_the_last_inference_span_when_the_agent_takes_several_steps(session):
    last_call = _children(session, InferenceSpan, _root_agent(session))[-1]

    assert [type(message) for message in last_call.messages] == [
        UserMessage,
        AssistantMessage,
        UserMessage,
        AssistantMessage,
    ]
    assert _conversation(last_call) == [
        [PROMPT],
        ["I will count the files and ask a subagent about the README.", "shell", "research"],
        ["42", SUBAGENT_ANSWER],
        [FINAL_ANSWER],
    ]
    assert [part.tool_call_id for part in last_call.messages[2].content if isinstance(part, ToolResultContent)] == [
        "call_shell_1",
        "call_research_1",
    ]


def test_should_record_the_model_and_token_counts_when_a_step_reports_metrics(session):
    first_call = _children(session, InferenceSpan, _root_agent(session))[0]

    assert first_call.metadata == {
        "model": "claude-sonnet-4-6",
        "input_tokens": 1200,
        "output_tokens": 80,
        "cache_read_tokens": 1000,
    }


@pytest.mark.parametrize(
    ("tool_name", "arguments", "result"),
    [
        ("shell", {"command": "find . -name '*.py' | wc -l"}, "42"),
        ("research", {"question": "What does the README say about tests?"}, SUBAGENT_ANSWER),
    ],
)
def test_should_pair_each_tool_call_with_its_result_when_results_name_their_call_ids(
    session, tool_name, arguments, result
):
    tool_span = _tool_span(session, tool_name)

    assert tool_span.tool_call.arguments == arguments
    assert tool_span.tool_result.content == result
    assert tool_span.agent_span_id == _root_agent(session).span_info.span_id


def test_should_nest_the_subagent_under_its_tool_span_when_a_result_references_an_embedded_trajectory(session):
    [subagent] = _children(session, AgentInvocationSpan, _tool_span(session, "research"))
    read_span = _tool_span(session, "file_read")

    assert subagent.user_prompt == "What does the README say about tests?"
    assert subagent.agent_response == SUBAGENT_ANSWER
    assert [tool.name for tool in subagent.available_tools] == ["file_read"]
    assert len(_children(session, InferenceSpan, subagent)) == 2
    assert read_span.agent_span_id == subagent.span_info.span_id
    assert read_span.tool_result.content == "## Testing\nRun hatch test."


def test_should_attach_an_embedded_subagent_to_the_root_agent_when_no_result_references_it(trajectory):
    del trajectory["steps"][2]["observation"]["results"][1]["subagent_trajectory_ref"]

    session = _map(trajectory)

    [subagent] = _children(session, AgentInvocationSpan, _root_agent(session))
    assert subagent.user_prompt == "What does the README say about tests?"


def test_should_keep_the_tool_span_without_a_subagent_when_the_reference_points_to_a_file(trajectory):
    trajectory["steps"][2]["observation"]["results"][1]["subagent_trajectory_ref"] = [{"trajectory_path": "sub.json"}]
    del trajectory["subagent_trajectories"]

    session = _map(trajectory)

    assert len(_spans(session, AgentInvocationSpan)) == 1
    assert _tool_span(session, "research").tool_result.content == SUBAGENT_ANSWER


def test_should_feed_trace_level_evaluators_when_the_session_comes_from_atif(session):
    inputs = TraceExtractor(EvaluationLevel.TRACE_LEVEL).extract(session)

    assert [item.agent_response.text for item in inputs] == [FINAL_ANSWER, SUBAGENT_ANSWER]


def test_should_keep_copied_steps_as_context_only_when_is_copied_context_is_set():
    trajectory = _trajectory(
        {"source": "user", "message": "Earlier task", "is_copied_context": True},
        {
            "source": "agent",
            "message": "Earlier answer",
            "is_copied_context": True,
            "tool_calls": [{"tool_call_id": "old", "function_name": "shell", "arguments": {}}],
            "observation": {"results": [{"source_call_id": "old", "content": "old output"}]},
        },
        {"source": "user", "message": "New task"},
        {"source": "agent", "message": "New answer"},
    )

    session = _map(trajectory)

    [model_call] = _spans(session, InferenceSpan)
    assert _conversation(model_call) == [
        ["Earlier task"],
        ["Earlier answer", "shell"],
        ["old output"],
        ["New task"],
        ["New answer"],
    ]
    assert _spans(session, ToolExecutionSpan) == []


def test_should_take_the_prompt_and_response_from_the_new_turn_when_a_continuation_starts_with_copied_history():
    trajectory = _trajectory(
        {"source": "user", "message": "Old request", "is_copied_context": True},
        {"source": "agent", "message": "Old answer", "is_copied_context": True},
        {"source": "user", "message": "New request"},
        {
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "c1", "function_name": "shell", "arguments": {}}],
            "observation": {"results": [{"source_call_id": "c1", "content": "done"}]},
        },
    )

    root = _root_agent(_map(trajectory))

    assert (root.user_prompt, root.agent_response) == ("New request", "")


def test_should_take_the_copied_prompt_when_the_new_turn_has_no_user_message():
    trajectory = _trajectory(
        {"source": "user", "message": "Original task", "is_copied_context": True},
        {"source": "agent", "message": "Partial answer", "is_copied_context": True},
        {"source": "agent", "message": "Final answer"},
    )

    root = _root_agent(_map(trajectory))

    assert (root.user_prompt, root.agent_response) == ("Original task", "Final answer")


def test_should_skip_the_inference_span_when_a_step_makes_no_model_call():
    trajectory = _trajectory(
        {"source": "user", "message": "Run the checks"},
        {
            "source": "agent",
            "message": "",
            "llm_call_count": 0,
            "tool_calls": [{"tool_call_id": "c1", "function_name": "shell", "arguments": {"command": "make check"}}],
            "observation": {"results": [{"source_call_id": "c1", "content": "ok"}]},
        },
        {"source": "agent", "message": "All checks pass."},
    )

    session = _map(trajectory)

    assert len(_spans(session, InferenceSpan)) == 1
    assert _tool_span(session, "shell").tool_result.content == "ok"


@pytest.mark.parametrize(
    ("boundary", "expected"),
    [
        ("replace", [["Summary: the task is half done."], ["Continue"], ["Done"]]),
        ("truncate", [["Summary: the task is half done."], ["Continue"], ["Done"]]),
        (
            "append",
            [["Long task"], ["Working on it"], ["Summary: the task is half done."], ["Continue"], ["Done"]],
        ),
    ],
)
def test_should_follow_the_context_boundary_when_a_system_step_manages_context(boundary, expected):
    trajectory = _trajectory(
        {"source": "user", "message": "Long task"},
        {"source": "agent", "message": "Working on it"},
        {
            "source": "system",
            "message": "Context compaction performed",
            "observation": {"results": [{"content": "Summary: the task is half done."}]},
            "extra": {"context_management": {"type": "compaction", "boundary": boundary}},
        },
        {"source": "user", "message": "Continue"},
        {"source": "agent", "message": "Done"},
    )

    session = _map(trajectory)

    assert _conversation(_spans(session, InferenceSpan)[-1]) == expected
    assert _root_agent(session).system_prompt is None


def test_should_start_from_the_next_turn_when_a_replace_boundary_has_no_summary():
    trajectory = _trajectory(
        {"source": "user", "message": "Long task"},
        {"source": "agent", "message": "Working on it"},
        {
            "source": "system",
            "message": "Performed context summarization and handoff to continue task.",
            "observation": {"results": [{"subagent_trajectory_ref": [{"trajectory_path": "summary.json"}]}]},
            "extra": {"context_management": {"type": "compaction", "boundary": "replace"}},
        },
        {"source": "user", "message": "Here is the handoff"},
        {"source": "agent", "message": "Done"},
    )

    session = _map(trajectory)

    assert _conversation(_spans(session, InferenceSpan)[-1]) == [["Here is the handoff"], ["Done"]]


def test_should_add_a_system_message_to_the_conversation_when_it_comes_mid_run_without_context_management():
    trajectory = _trajectory(
        {"source": "user", "message": "Task"},
        {"source": "agent", "message": "Step one"},
        {"source": "system", "message": "Reminder: keep answers short"},
        {"source": "agent", "message": "Done"},
    )

    session = _map(trajectory)

    assert _conversation(_spans(session, InferenceSpan)[-1]) == [
        ["Task"],
        ["Step one"],
        ["Reminder: keep answers short"],
        ["Done"],
    ]


def test_should_add_results_without_a_call_id_as_text_when_an_agent_step_reports_them():
    trajectory = _trajectory(
        {"source": "user", "message": "Check the build"},
        {"source": "agent", "message": "Checking", "observation": {"results": [{"content": "Build is green"}]}},
        {"source": "agent", "message": "The build is green."},
    )

    session = _map(trajectory)

    assert _conversation(_spans(session, InferenceSpan)[-1]) == [
        ["Check the build"],
        ["Checking"],
        ["Build is green"],
        ["The build is green."],
    ]


def test_should_keep_a_tool_call_without_a_result_when_the_run_stopped_mid_call():
    trajectory = _trajectory(
        {"source": "user", "message": "Run it"},
        {
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "c1", "function_name": "shell", "arguments": {}}],
        },
    )

    session = _map(trajectory)

    assert _tool_span(session, "shell").tool_result.content == ""
    assert _conversation(_spans(session, InferenceSpan)[-1]) == [["Run it"], ["shell"]]


def test_should_drop_the_tool_calls_placeholder_when_an_agent_turn_has_no_text():
    trajectory = _trajectory(
        {"source": "user", "message": "Answer the question in a file"},
        {
            "source": "agent",
            "message": "(tool calls)",
            "tool_calls": [{"tool_call_id": "c1", "function_name": "write", "arguments": {"path": "answer.txt"}}],
            "observation": {"results": [{"source_call_id": "c1", "content": "Wrote 1 line"}]},
        },
        {"source": "agent", "message": "(tool calls)"},
    )

    session = _map(trajectory)

    assert _root_agent(session).agent_response == ""
    assert _conversation(_spans(session, InferenceSpan)[-1]) == [
        ["Answer the question in a file"],
        ["write"],
        ["Wrote 1 line"],
        [],
    ]


def test_should_leave_the_tool_result_empty_when_a_call_without_an_id_meets_a_result_without_one():
    trajectory = _trajectory(
        {"source": "user", "message": "Run it"},
        {
            "source": "agent",
            "message": "",
            "tool_calls": [{"function_name": "shell", "arguments": {}}],
            "observation": {"results": [{"content": "Unrelated note"}]},
        },
    )

    session = _map(trajectory)

    assert _tool_span(session, "shell").tool_result.content == ""


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Plain text", "Plain text"),
        (
            [
                {"type": "text", "text": "First"},
                {"type": "image", "source": {"media_type": "image/png", "path": "a.png"}},
                {"type": "text", "text": "Second"},
            ],
            "First\nSecond",
        ),
        ("", ""),
    ],
)
def test_should_read_the_text_parts_when_a_message_is_a_string_or_a_content_part_list(message, expected):
    session = _map(_trajectory({"source": "user", "message": message}, {"source": "agent", "message": "Answer"}))

    assert _root_agent(session).user_prompt == expected


def test_should_reuse_the_previous_time_when_a_step_has_no_timestamp(trajectory):
    del trajectory["steps"][2]["timestamp"]

    session = _map(trajectory)

    first_call = _children(session, InferenceSpan, _root_agent(session))[0]
    assert first_call.span_info.start_time == datetime(2026, 11, 30, 10, 0, 1, tzinfo=timezone.utc)


def test_should_give_all_spans_one_time_when_no_step_has_a_timestamp(trajectory):
    for step in [*trajectory["steps"], *trajectory["subagent_trajectories"][0]["steps"]]:
        del step["timestamp"]

    session = _map(trajectory)

    assert len({span.span_info.start_time for span in session.traces[0].spans}) == 1


@pytest.mark.parametrize("data", [{}, {"schema_version": "ATIF-v2.0"}, {"schema_version": 1.7}, [], "ATIF-v1.7"])
def test_should_reject_the_input_when_it_is_not_an_atif_v1_trajectory(data):
    with pytest.raises(ValueError, match="ATIF v1"):
        ATIFSessionMapper().map_to_session(data, SESSION_ID)
