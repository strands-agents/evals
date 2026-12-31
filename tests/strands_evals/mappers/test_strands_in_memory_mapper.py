import json

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.trace import SpanContext, SpanKind, TraceFlags

from strands_evals.extractors import parse_available_skills
from strands_evals.mappers import GenAIConventionVersion, StrandsInMemorySessionMapper
from strands_evals.types.trace import (
    AgentInvocationSpan,
    InferenceSpan,
    TextContent,
    ToolCallContent,
    ToolExecutionSpan,
)


@pytest.fixture
def provider():
    return TracerProvider()


def make_span(provider, trace_id, span_id, parent_id, operation, attributes, events_fn):
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span(operation, kind=SpanKind.CLIENT) as s:
        for k, v in attributes.items():
            s.set_attribute(k, v)
        events_fn(s)

    return ReadableSpan(
        name=operation,
        context=SpanContext(trace_id, span_id, False, TraceFlags(0x01)),
        parent=SpanContext(trace_id, parent_id, False, TraceFlags(0x01)) if parent_id else None,
        resource=provider.resource,
        attributes=attributes,
        events=tuple(s._events),
        start_time=1700000000000000000,
        end_time=1700000001000000000,
    )


def test_inference_span(provider):
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: (
            s.add_event("gen_ai.user.message", {"content": '[{"text": "hello"}]'}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "hi"}]'}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")

    inference = session.traces[0].spans[0]
    assert isinstance(inference, InferenceSpan)
    assert inference.messages[0].content[0].text == "hello"
    assert inference.messages[1].content[0].text == "hi"


@pytest.mark.parametrize(
    ("event_name", "attribute"),
    [("gen_ai.assistant.message", "content"), ("gen_ai.choice", "message")],
)
def test_inference_excludes_reasoning_from_assistant_text(provider, event_name, attribute) -> None:
    blocks = [
        "metadata",
        {"reasoningContent": {"reasoningText": {"text": "legacy reasoning", "signature": "sig"}}},
        {"type": "reasoning", "text": "typed reasoning"},
        {"text": "391"},
        {"toolUse": {"name": "calculator", "input": {"expression": "17*23"}, "toolUseId": "call-1"}},
    ]
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: s.add_event(event_name, {attribute: json.dumps(blocks)}),
    )
    inference = StrandsInMemorySessionMapper().map_to_session([span], "sid").traces[0].spans[0]

    assert isinstance(inference, InferenceSpan)
    assert inference.messages[0].content == [
        TextContent(text="391"),
        ToolCallContent(name="calculator", arguments={"expression": "17*23"}, tool_call_id="call-1"),
    ]


def test_agent_span(provider):
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        None,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.tools": '["calc"]'},
        lambda s: (
            s.add_event("gen_ai.user.message", {"content": '[{"text": "2+2"}]'}),
            s.add_event("gen_ai.choice", {"message": "4"}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")

    agent = session.traces[0].spans[0]
    assert isinstance(agent, AgentInvocationSpan)
    assert agent.user_prompt == "2+2"
    assert agent.agent_response == "4"
    assert agent.available_tools[0].name == "calc"


def test_system_prompt_is_read_from_a_span_attribute_too(provider):
    """The other wire shape: `gen_ai.system_instructions` as a span attribute, not an event.

    The SDK's tracer writes it as an attribute when Langfuse or `gen_ai_span_attributes_only` is
    active, and unconditionally for bidi sessions. Only the event branch was covered, so the
    attribute branch could be deleted with every mapper test still green, and the skill catalog
    would silently vanish for those runs.
    """
    available_block = (
        "<available_skills><skill><name>pdf-processing</name>"
        "<description>Read PDFs.</description></skill></available_skills>"
    )
    chat_span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xAAA1,
        "chat",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "strands-agents",
            "gen_ai.system_instructions": json.dumps([{"type": "text", "content": available_block}]),
        },
        lambda span: span.add_event("gen_ai.user.message", {"content": '[{"text": "read it"}]'}),
    )
    agent_span = make_span(
        provider,
        0xAAA,
        0xCCC,
        None,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", "gen_ai.provider.name": "strands-agents"},
        lambda span: span.add_event("gen_ai.user.message", {"content": '[{"text": "read it"}]'}),
    )

    session = StrandsInMemorySessionMapper().map_to_session([chat_span, agent_span], "sid")
    agent = next(span for span in session.traces[0].spans if isinstance(span, AgentInvocationSpan))

    assert agent.system_prompt == available_block
    assert [skill.name for skill in parse_available_skills(session)] == ["pdf-processing"]


@pytest.mark.parametrize("latest", [False, True])
def test_agent_span_receives_system_prompt_from_chat_span(provider, latest):
    available_block = (
        "<available_skills><skill><name>pdf-processing</name>"
        "<description>Read PDFs.</description></skill></available_skills>"
    )
    convention_attrs = {"gen_ai.provider.name": "strands-agents"} if latest else {"gen_ai.system": "strands-agents"}

    if latest:

        def chat_events(span):
            span.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.system_instructions": json.dumps([{"type": "text", "content": available_block}]),
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "parts": [{"type": "text", "content": "read it"}]}]
                    ),
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": "done"}]}]
                    ),
                },
            )

        def agent_events(span):
            span.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "parts": [{"type": "text", "content": "read it"}]}]
                    ),
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": "done"}]}]
                    ),
                },
            )
    else:

        def chat_events(span):
            span.add_event("gen_ai.system.message", {"content": json.dumps([{"text": available_block}])})
            span.add_event("gen_ai.user.message", {"content": '[{"text": "read it"}]'})
            span.add_event("gen_ai.choice", {"message": '[{"text": "done"}]'})

        def agent_events(span):
            span.add_event("gen_ai.user.message", {"content": '[{"text": "read it"}]'})
            span.add_event("gen_ai.choice", {"message": "done"})

    chat_span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xAAA1,
        "chat",
        {"gen_ai.operation.name": "chat", **convention_attrs},
        chat_events,
    )
    agent_span = make_span(
        provider,
        0xAAA,
        0xCCC,
        None,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", **convention_attrs},
        agent_events,
    )

    session = StrandsInMemorySessionMapper().map_to_session([chat_span, agent_span], "sid")
    agent = next(span for span in session.traces[0].spans if isinstance(span, AgentInvocationSpan))

    assert agent.system_prompt == available_block
    assert [skill.name for skill in parse_available_skills(session)] == ["pdf-processing"]


def test_tool_span(provider):
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "execute_tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "calc",
            "gen_ai.tool.call.id": "t1",
            "tool.status": "success",
        },
        lambda s: (
            s.add_event("gen_ai.tool.message", {"content": '{"expr": "2+2"}'}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "4"}]'}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")

    tool = session.traces[0].spans[0]
    assert isinstance(tool, ToolExecutionSpan)
    assert tool.tool_call.name == "calc"
    assert tool.tool_result.content == "4"


def test_tool_use_in_message(provider):
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: (
            s.add_event("gen_ai.user.message", {"content": '[{"text": "calc"}]'}),
            s.add_event(
                "gen_ai.choice", {"message": '[{"toolUse": {"toolUseId": "t1", "name": "calc", "input": {"x": 1}}}]'}
            ),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")

    msg = session.traces[0].spans[0].messages[1]
    assert msg.content[0].name == "calc"
    assert msg.content[0].tool_call_id == "t1"


def test_multiple_traces(provider):
    s1 = make_span(
        provider,
        0xAAA,
        0xB1,
        0xC1,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "a"}]'}),
    )
    s2 = make_span(
        provider,
        0xBBB,
        0xB2,
        0xC2,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "b"}]'}),
    )

    session = StrandsInMemorySessionMapper().map_to_session([s1, s2], "sid")

    assert len(session.traces) == 2


# Tests for convention version auto-detection


def test_auto_detect_legacy_convention(provider):
    """Test that legacy convention (gen_ai.system) is auto-detected."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.system": "strands-agents"},
        lambda s: (
            s.add_event("gen_ai.user.message", {"content": '[{"text": "hello"}]'}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "hi"}]'}),
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    # Verify auto-detection worked
    assert mapper._convention_version == GenAIConventionVersion.LEGACY

    # Verify message extraction worked
    inference = session.traces[0].spans[0]
    assert isinstance(inference, InferenceSpan)
    assert inference.messages[0].content[0].text == "hello"
    assert inference.messages[1].content[0].text == "hi"


def test_auto_detect_latest_convention(provider):
    """Test that latest convention (gen_ai.provider.name) is auto-detected."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "strands-agents"},
        lambda s: s.add_event(
            "gen_ai.client.inference.operation.details",
            {
                "gen_ai.input.messages": """[
                    {"role": "user", "parts": [{"type": "text", "content": "hello"}]}
                    ]""",
                "gen_ai.output.messages": """[
                    {"role": "assistant", "parts": [{"type": "text", "content": "hi"}], "finish_reason": "stop"}
                ]""",
            },
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    # Verify auto-detection worked
    assert mapper._convention_version == GenAIConventionVersion.LATEST_EXPERIMENTAL

    # Verify message extraction worked
    inference = session.traces[0].spans[0]
    assert isinstance(inference, InferenceSpan)
    assert inference.messages[0].content[0].text == "hello"
    assert inference.messages[1].content[0].text == "hi"


def test_latest_convention_with_tool_call(provider):
    """Test latest convention format with tool calls."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "strands-agents"},
        lambda s: s.add_event(
            "gen_ai.client.inference.operation.details",
            {
                "gen_ai.input.messages": """
                [
                    {"role": "user", "parts": [{"type": "text", "content": "calculate 2+2"}]}
                ]""",
                "gen_ai.output.messages": """
                [{"role": "assistant", "parts": [
                    {"type": "text", "content": "Let me calculate"},
                    {
                        "type": "tool_call", 
                        "name": "calc",
                        "id": "t1", 
                        "arguments": {"expr": "2+2"}}
                    ], "finish_reason": "tool_use"}
                ]
                """,
            },
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    inference = session.traces[0].spans[0]
    assert isinstance(inference, InferenceSpan)

    # Check user message
    assert inference.messages[0].content[0].text == "calculate 2+2"

    # Check assistant message with tool call
    assert inference.messages[1].content[0].text == "Let me calculate"
    assert inference.messages[1].content[1].name == "calc"
    assert inference.messages[1].content[1].tool_call_id == "t1"
    assert inference.messages[1].content[1].arguments == {"expr": "2+2"}


def test_latest_convention_with_tool_result(provider):
    """Test latest convention format with tool results."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "strands-agents"},
        lambda s: s.add_event(
            "gen_ai.client.inference.operation.details",
            {
                "gen_ai.input.messages": """
                    [
                        {"role": "user", "parts": [
                            {"type": "tool_call_response", "id": "t1", "response": [{"text": "4"}]}]}
                    ]
                """,
                "gen_ai.output.messages": """
                    [{"role": "assistant", "parts": [
                        {"type": "text", "content": "The answer is 4"}
                    ], "finish_reason": "stop"}]
                """,
            },
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    inference = session.traces[0].spans[0]

    # Check tool result in user message
    assert inference.messages[0].content[0].content == "4"
    assert inference.messages[0].content[0].tool_call_id == "t1"

    # Check assistant response
    assert inference.messages[1].content[0].text == "The answer is 4"


def test_latest_convention_tool_execution_span(provider):
    """Test tool execution span with latest convention."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "execute_tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.provider.name": "strands-agents",
            "gen_ai.tool.name": "calc",
            "gen_ai.tool.call.id": "t1",
            "gen_ai.tool.status": "success",
        },
        lambda s: (
            s.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.input.messages": """[
                        {
                            "role": "tool",
                            "parts": [
                                {"type": "tool_call", 
                                "name": "calc", 
                                "id": "t1", 
                                "arguments": {"expr": "2+2"}}]
                        }
                    ]"""
                },
            ),
            s.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.output.messages": """[
                        {"role": "tool", "parts": [
                            {"type": "tool_call_response", "id": "t1", "response": [{"text": "4"}]}],
                        "finish_reason": "stop"}
                    ]"""
                },
            ),
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    tool = session.traces[0].spans[0]
    assert isinstance(tool, ToolExecutionSpan)
    assert tool.tool_call.name == "calc"
    assert tool.tool_call.arguments == {"expr": "2+2"}
    assert tool.tool_result.content == "4"
    assert tool.tool_result.tool_call_id == "t1"


def test_latest_convention_agent_invocation_span(provider):
    """Test agent invocation span with latest convention."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        None,
        "invoke_agent",
        {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.provider.name": "strands-agents",
            "gen_ai.agent.tools": '["calc", "search"]',
        },
        lambda s: (
            s.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.input.messages": """[
                    {"role": "user", "parts": [{"type": "text", "content": "What is 2+2?"}]}
                 ]"""
                },
            ),
            s.add_event(
                "gen_ai.client.inference.operation.details",
                {
                    "gen_ai.output.messages": """[
                        {
                            "role": "assistant", 
                            "parts": [{"type": "text", "content": "The answer is 4"}],
                            "finish_reason": "stop"
                        }
                    ]"""
                },
            ),
        ),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "sid")

    agent = session.traces[0].spans[0]
    assert isinstance(agent, AgentInvocationSpan)
    assert agent.user_prompt == "What is 2+2?"
    assert agent.agent_response == "The answer is 4"
    assert len(agent.available_tools) == 2
    assert agent.available_tools[0].name == "calc"
    assert agent.available_tools[1].name == "search"


def test_convention_detection_defaults_to_legacy_when_no_markers(provider):
    """Test that auto-detection defaults to legacy when no convention markers found."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},  # No convention markers
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    mapper.map_to_session([span], "sid")

    # Should default to legacy
    assert mapper._convention_version == GenAIConventionVersion.LEGACY


# Tests for session_id filtering


def test_session_id_filtering_with_matching_session_id(provider):
    """Test that spans with matching session.id are included."""
    span1 = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "session.id": "session-123"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response1"}]'}),
    )
    span2 = make_span(
        provider,
        0xAAA,
        0xDDD,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "session.id": "session-456"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response2"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span1, span2], "session-123")

    # Should only include span1 with matching session_id
    assert len(session.traces) == 1
    assert len(session.traces[0].spans) == 1
    assert session.traces[0].spans[0].messages[0].content[0].text == "response1"


def test_session_id_filtering_with_gen_ai_conversation_id(provider):
    """Test that spans with matching gen_ai.conversation.id are included."""
    span1 = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.conversation.id": "conv-123"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response1"}]'}),
    )
    span2 = make_span(
        provider,
        0xAAA,
        0xDDD,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.conversation.id": "conv-456"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response2"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span1, span2], "conv-123")

    # Should only include span1 with matching gen_ai.conversation.id
    assert len(session.traces) == 1
    assert len(session.traces[0].spans) == 1
    assert session.traces[0].spans[0].messages[0].content[0].text == "response1"


def test_session_id_filtering_no_session_ids_includes_all(provider):
    """Test that when no spans have session IDs, all spans are included."""
    span1 = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},  # No session ID
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response1"}]'}),
    )
    span2 = make_span(
        provider,
        0xBBB,
        0xDDD,
        0xEEE,
        "chat",
        {"gen_ai.operation.name": "chat"},  # No session ID
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response2"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span1, span2], "any-session-id")

    # Should include all spans since none have session IDs
    assert len(session.traces) == 2


def test_session_id_filtering_mixed_with_and_without_session_id(provider):
    """Test filtering when some spans have session IDs and some don't."""
    span1 = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "session.id": "session-123"},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response1"}]'}),
    )
    span2 = make_span(
        provider,
        0xAAA,
        0xDDD,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},  # No session ID
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response2"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span1, span2], "session-123")

    # Should only include span1 since span2 has no session ID and at least one span has a session ID
    assert len(session.traces) == 1
    assert len(session.traces[0].spans) == 1
    assert session.traces[0].spans[0].messages[0].content[0].text == "response1"


def test_session_id_filtering_gen_ai_conversation_id_takes_precedence(provider):
    """Test that gen_ai.conversation.id is checked before session.id."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.conversation.id": "conv-123",
            "session.id": "session-456",  # This should be ignored
        },
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "response"}]'}),
    )

    mapper = StrandsInMemorySessionMapper()
    session = mapper.map_to_session([span], "conv-123")

    # Should match on gen_ai.conversation.id
    assert len(session.traces) == 1
    assert len(session.traces[0].spans) == 1

    # Should NOT match on session.id when gen_ai.conversation.id is present
    session2 = mapper.map_to_session([span], "session-456")
    assert len(session2.traces) == 0


# --- Regression tests: multi-part toolResult.content ---


def test_legacy_process_tool_results_multi_text(provider):
    """Legacy _process_tool_results joins all text blocks, not just content[0]."""
    payload = json.dumps(
        [
            {
                "toolResult": {
                    "toolUseId": "tr1",
                    "content": [{"text": "first"}, {"text": "second"}],
                }
            }
        ]
    )
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: (
            s.add_event("gen_ai.tool.message", {"content": payload}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "ok"}]'}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    tool_msg = session.traces[0].spans[0].messages[0]
    assert tool_msg.content[0].content == "first\nsecond"


def test_legacy_process_tool_results_text_and_json(provider):
    """Legacy _process_tool_results handles mixed text+json blocks."""
    payload = json.dumps(
        [
            {
                "toolResult": {
                    "toolUseId": "tr2",
                    "content": [{"text": "label:"}, {"json": {"value": 42}}],
                }
            }
        ]
    )
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: (
            s.add_event("gen_ai.tool.message", {"content": payload}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "ok"}]'}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    tool_msg = session.traces[0].spans[0].messages[0]
    assert tool_msg.content[0].content == 'label:\n{"value": 42}'


def test_latest_convention_inference_multi_text_tool_result(provider):
    """Latest _convert_inference_messages joins all blocks in tool_call_response."""
    input_msg = json.dumps(
        [
            {
                "role": "user",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": "t1",
                        "response": [{"text": "alpha"}, {"text": "beta"}],
                    }
                ],
            }
        ]
    )
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "strands-agents"},
        lambda s: s.add_event(
            "gen_ai.client.inference.operation.details",
            {
                "gen_ai.input.messages": input_msg,
                "gen_ai.output.messages": '[{"role": "assistant", "parts": [{"type": "text", "content": "done"}]}]',
            },
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    inference = session.traces[0].spans[0]
    assert inference.messages[0].content[0].content == "alpha\nbeta"


def test_latest_convention_tool_execution_multi_text(provider):
    """Latest _convert_tool_execution_span joins all blocks in tool_call_response."""
    output_msg = json.dumps(
        [
            {
                "role": "tool",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": "t1",
                        "response": [{"text": "part1"}, {"text": "part2"}],
                    }
                ],
            }
        ]
    )
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "execute_tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.provider.name": "strands-agents",
            "gen_ai.tool.name": "search",
            "gen_ai.tool.call.id": "t1",
            "gen_ai.tool.status": "success",
        },
        lambda s: s.add_event(
            "gen_ai.client.inference.operation.details",
            {"gen_ai.output.messages": output_msg},
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    tool = session.traces[0].spans[0]
    assert isinstance(tool, ToolExecutionSpan)
    assert tool.tool_result.content == "part1\npart2"


def test_legacy_tool_execution_span_joins_every_block(provider):
    """Legacy _convert_tool_execution_span joins all blocks of gen_ai.choice, not just a first text block."""
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "execute_tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup",
            "gen_ai.tool.call.id": "t1",
            "gen_ai.tool.status": "success",
        },
        lambda s: s.add_event("gen_ai.choice", {"message": json.dumps([{"json": {"value": 42}}, {"text": "done"}])}),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    tool = session.traces[0].spans[0]
    assert isinstance(tool, ToolExecutionSpan)
    assert tool.tool_result.content == '{"value": 42}\ndone'


@pytest.mark.parametrize(
    "extra, error",
    [({"status": "error"}, "error"), ({"status": "success"}, None), ({"status": "error", "error": "x"}, "x")],
)
def test_legacy_process_tool_results_reads_the_status(provider, extra, error):
    """Strands marks a failed tool result with `status: "error"`; a tool that returns its own `error` key keeps it."""
    payload = json.dumps([{"toolResult": {"toolUseId": "t1", "content": [{"text": "boom"}], **extra}}])
    span = make_span(
        provider,
        0xAAA,
        0xBBB,
        0xCCC,
        "chat",
        {"gen_ai.operation.name": "chat"},
        lambda s: (
            s.add_event("gen_ai.tool.message", {"content": payload}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "ok"}]'}),
        ),
    )

    session = StrandsInMemorySessionMapper().map_to_session([span], "sid")
    assert session.traces[0].spans[0].messages[0].content[0].error == error


CALC_SCHEMA = {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}


def _agent_span(provider, span_id, attributes):
    return make_span(
        provider,
        0xAAA,
        span_id,
        None,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", **attributes},
        lambda s: s.add_event("gen_ai.user.message", {"content": '[{"text": "2+2"}]'}),
    )


def _tool_span(provider, span_id, parent_id, name, attributes):
    return make_span(
        provider,
        0xAAA,
        span_id,
        parent_id,
        "execute_tool",
        {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name, "gen_ai.tool.call.id": "t1", **attributes},
        lambda s: s.add_event("gen_ai.choice", {"message": '[{"text": "4"}]'}),
    )


def _tools(session):
    return [
        [tool.model_dump() for tool in span.available_tools]
        for span in session.traces[0].spans
        if isinstance(span, AgentInvocationSpan)
    ]


def test_agent_span_tools_have_a_name_only_when_no_span_describes_them(provider):
    agent = _agent_span(provider, 0xB01, {"gen_ai.agent.tools": '["calc", "search"]'})
    tool = _tool_span(provider, 0xB02, 0xB01, "calc", {})

    session = StrandsInMemorySessionMapper().map_to_session([tool, agent], "sid")

    assert _tools(session) == [
        [
            {"name": "calc", "description": None, "parameters": None},
            {"name": "search", "description": None, "parameters": None},
        ]
    ]


def test_agent_span_tools_take_description_and_parameters_from_tool_definitions(provider):
    """Strands writes `gen_ai.tool.definitions` under the `gen_ai_tool_definitions` opt-in, for every tool it has."""
    definitions = [
        {"name": "calc", "description": "Does math.", "inputSchema": {"json": CALC_SCHEMA}, "outputSchema": None},
        {"name": "search", "description": None, "inputSchema": None, "outputSchema": None},
    ]
    agent = _agent_span(
        provider,
        0xB01,
        {"gen_ai.agent.tools": '["calc", "search", "undefined"]', "gen_ai.tool.definitions": json.dumps(definitions)},
    )

    session = StrandsInMemorySessionMapper().map_to_session([agent], "sid")

    assert _tools(session) == [
        [
            {"name": "calc", "description": "Does math.", "parameters": CALC_SCHEMA},
            {"name": "search", "description": None, "parameters": None},
            {"name": "undefined", "description": None, "parameters": None},
        ]
    ]


@pytest.mark.parametrize("definitions", ["not json", '{"name": "calc"}', '[["calc"], {"description": "no name"}]'])
def test_agent_span_ignores_tool_definitions_it_cannot_read(provider, definitions):
    agent = _agent_span(provider, 0xB01, {"gen_ai.agent.tools": '["calc"]', "gen_ai.tool.definitions": definitions})

    session = StrandsInMemorySessionMapper().map_to_session([agent], "sid")

    assert _tools(session) == [[{"name": "calc", "description": None, "parameters": None}]]


def test_called_tools_take_description_and_parameters_from_their_tool_span(provider):
    """Without the opt-in, Strands still describes a tool on each `execute_tool` span: only called tools are filled."""
    agent = _agent_span(provider, 0xB01, {"gen_ai.agent.tools": '["calc", "search"]'})
    tool = _tool_span(
        provider,
        0xB02,
        0xB01,
        "calc",
        {"gen_ai.tool.description": "Does math.", "gen_ai.tool.json_schema": json.dumps(CALC_SCHEMA)},
    )

    session = StrandsInMemorySessionMapper().map_to_session([tool, agent], "sid")

    assert _tools(session) == [
        [
            {"name": "calc", "description": "Does math.", "parameters": CALC_SCHEMA},
            {"name": "search", "description": None, "parameters": None},
        ]
    ]


def test_tool_span_fills_only_what_the_tool_definitions_left_out(provider):
    definitions = [{"name": "calc", "description": "From the agent span.", "inputSchema": None}]
    agent = _agent_span(
        provider, 0xB01, {"gen_ai.agent.tools": '["calc"]', "gen_ai.tool.definitions": json.dumps(definitions)}
    )
    tool = _tool_span(
        provider,
        0xB02,
        0xB01,
        "calc",
        {"gen_ai.tool.description": "From the tool span.", "gen_ai.tool.json_schema": json.dumps(CALC_SCHEMA)},
    )

    session = StrandsInMemorySessionMapper().map_to_session([tool, agent], "sid")

    assert _tools(session) == [[{"name": "calc", "description": "From the agent span.", "parameters": CALC_SCHEMA}]]


def test_a_tool_span_describes_the_tool_of_the_agent_that_called_it(provider):
    """Two agents in one trace each have a `calc`: a call under the sub-agent describes the sub-agent's tool only."""
    root = _agent_span(provider, 0xB01, {"gen_ai.agent.tools": '["calc"]'})
    sub = make_span(
        provider,
        0xAAA,
        0xB03,
        0xB01,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.tools": '["calc"]'},
        lambda s: s.add_event("gen_ai.user.message", {"content": '[{"text": "3+3"}]'}),
    )
    tool = _tool_span(provider, 0xB04, 0xB03, "calc", {"gen_ai.tool.description": "The sub-agent's calculator."})

    session = StrandsInMemorySessionMapper().map_to_session([tool, sub, root], "sid")

    by_span = {
        span.span_info.span_id: [tool.description for tool in span.available_tools]
        for span in session.traces[0].spans
        if isinstance(span, AgentInvocationSpan)
    }
    assert by_span == {format(0xB01, "016x"): [None], format(0xB03, "016x"): ["The sub-agent's calculator."]}
