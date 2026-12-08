import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.trace import SpanContext, SpanKind, TraceFlags

from strands_evals.evaluators._trace_index import TraceIndex
from strands_evals.mappers import OpenInferenceSessionMapper, StrandsInMemorySessionMapper
from strands_evals.types.trace import (
    AgentInvocationSpan,
    InferenceSpan,
    Session,
    SpanInfo,
    TextContent,
    ToolCall,
    ToolConfig,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    Trace,
    UserMessage,
)


def _span_info(second: int, tz: timezone | None = timezone.utc) -> SpanInfo:
    return SpanInfo(
        session_id="s1",
        span_id=f"sp{second}",
        start_time=datetime(2026, 1, 1, 0, 0, second, tzinfo=tz),
        end_time=datetime(2026, 1, 1, 0, 0, second + 1, tzinfo=tz),
    )


@pytest.fixture
def session():
    spans = [
        AgentInvocationSpan(
            span_info=_span_info(0),
            user_prompt="Look up ticket TKT-1042",
            agent_response="Ticket TKT-1042 was refunded $150.",
            system_prompt="You are a support agent. Never issue a refund over $500.",
            available_tools=[ToolConfig(name="lookup_ticket", description="Look up a ticket by id")],
        ),
        ToolExecutionSpan(
            span_info=_span_info(1),
            tool_call=ToolCall(name="lookup_ticket", arguments={"id": "TKT-1042"}),
            tool_result=ToolResult(content="x" * 20_000 + " refund_amount=$150"),
        ),
        ToolExecutionSpan(
            span_info=_span_info(2),
            tool_call=ToolCall(name="get_customer", arguments={"id": "C-7"}),
            tool_result=ToolResult(content="customer name: Alex"),
        ),
    ]
    return Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")


def test_overview_is_compact_and_ordered(session):
    index = TraceIndex(session)
    overview = index.overview()

    lines = overview.splitlines()
    assert "3 spans" in lines[0]
    # Header + "Showing spans" banner precede the span lines.
    span_lines = [ln for ln in lines if ln.startswith("[")]
    assert span_lines[0].startswith("[0] AGENT")
    assert "lookup_ticket" in span_lines[1]
    assert "get_customer" in span_lines[2]
    # Overview must not inline the 20K-char tool result.
    assert len(overview) < 2_000
    # Result size of the big span is surfaced exactly.
    assert "20019 chars" in span_lines[1]


def test_overview_header_tells_the_model_previews_are_truncated(session):
    index = TraceIndex(session)
    header = index.overview().splitlines()[0]
    assert "truncated" in header.lower()
    assert "verify" in header.lower()
    assert "8000" in header  # max_read_chars surfaced so N-chars counts are actionable


def test_overview_pages_when_it_exceeds_max_read_chars(session):
    # Tiny budget forces paging across the three spans.
    index = TraceIndex(session, max_read_chars=200)
    first = index.overview()
    assert "Showing spans 0-" in first
    assert "MORE:" in first

    # Follow the offset the tool reported, not a hand-computed one.
    next_offset = int(first.split("offset=")[1].split("]")[0])
    assert next_offset > 0
    second = index.overview(offset=next_offset)
    assert f"Showing spans {next_offset}-" in second

    # Every span shows up exactly once across the pages.
    seen = set()
    offset, guard = 0, 0
    while True:
        page = index.overview(offset=offset)
        for ln in page.splitlines():
            idx = ln[1 : ln.index("]")] if ln.startswith("[") and "]" in ln else ""
            if idx.isdigit():
                seen.add(int(idx))
        if "MORE:" not in page:
            break
        offset = int(page.split("offset=")[1].split("]")[0])
        guard += 1
        assert guard < 10, "paging did not terminate"
    assert seen == {0, 1, 2}


def test_overview_rejects_out_of_range_offset(session):
    index = TraceIndex(session)
    assert "ERROR" in index.overview(offset=99)
    assert "ERROR" in index.overview(offset=-1)


def test_list_spans_tool_is_paged(session):
    index = TraceIndex(session, max_read_chars=200)
    list_spans = index.tools[0]
    assert list_spans(offset=0) == index.overview(0)
    assert "MORE:" in list_spans(offset=0)


def test_max_read_chars_must_be_positive(session):
    with pytest.raises(ValueError, match="max_read_chars"):
        TraceIndex(session, max_read_chars=0)
    with pytest.raises(ValueError, match="max_read_chars"):
        TraceIndex(session, max_read_chars=-5)


def test_get_span_returns_full_content_for_small_span(session):
    index = TraceIndex(session)
    get_span = index.tools[1]

    content = get_span(index=2)

    assert "customer name: Alex" in content
    assert "TRUNCATED" not in content


def test_get_span_exposes_system_prompt_and_tools(session):
    index = TraceIndex(session)
    get_span = index.tools[1]

    content = get_span(index=0)

    assert "Never issue a refund over $500" in content
    assert "lookup_ticket" in content


def test_get_span_windows_oversized_content_and_pages(session):
    index = TraceIndex(session, max_read_chars=5_000)
    get_span = index.tools[1]

    first = get_span(index=1)
    assert "TRUNCATED" in first
    assert "offset=5000" in first

    second = get_span(index=1, offset=5_000)
    assert second.startswith("x") or '"' in second  # continuation, not a restart
    assert first[:100] != second[:100]


def test_get_span_index_out_of_range(session):
    index = TraceIndex(session)
    get_span = index.tools[1]

    assert "ERROR" in get_span(index=99)
    assert "ERROR" in get_span(index=-1)


def test_get_span_rejects_negative_offset(session):
    index = TraceIndex(session)
    get_span = index.tools[1]
    out = get_span(index=2, offset=-10)
    assert "ERROR" in out
    assert "-10" not in out.split("offset=")[-1] if "offset=" in out else True


def test_search_finds_literal_the_judge_would_quote(session):
    """The flagship case: a literal '$150' the judge copies from the overview must
    match without the judge knowing to escape regex metacharacters."""
    index = TraceIndex(session)
    search_spans = index.tools[2]

    result = search_spans(pattern="$150")

    assert result.startswith("[0]") or "\n[0]" in result  # agent_response has "$150"
    assert "[1]" in result  # tool result has "refund_amount=$150"
    assert "No matches" not in result


def test_search_literal_does_not_treat_pattern_as_regex(session):
    index = TraceIndex(session)
    search_spans = index.tools[2]
    # refund_amount=$150 as a literal matches the tool result exactly.
    result = search_spans(pattern="refund_amount=$150")
    assert result.startswith("[1]")


def test_search_regex_opt_in(session):
    index = TraceIndex(session)
    search_spans = index.tools[2]
    result = search_spans(pattern=r"refund_amount=\$\d+", is_regex=True)
    assert "[1]" in result


def test_search_invalid_regex_reports_error_not_silent_miss(session):
    index = TraceIndex(session)
    search_spans = index.tools[2]
    result = search_spans(pattern="refund[", is_regex=True)
    assert "ERROR" in result
    assert "is_regex=False" in result  # actionable hint


def test_search_covers_system_prompt(session):
    index = TraceIndex(session)
    search_spans = index.tools[2]
    result = search_spans(pattern="Never issue a refund")
    assert result.startswith("[0]")


def test_search_does_not_false_positive_on_serialization_artifacts(session):
    """'error' must not match the JSON key that every successful tool span carries."""
    index = TraceIndex(session)
    search_spans = index.tools[2]
    assert "No matches" in search_spans(pattern="error")


def test_search_reports_per_span_match_count(session):
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(0),
            tool_call=ToolCall(name="t", arguments={}),
            tool_result=ToolResult(content="foo foo foo bar"),
        ),
    ]
    sess = Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")
    search_spans = TraceIndex(sess).tools[2]
    result = search_spans(pattern="foo")
    assert "3 matches" in result


def test_search_signals_truncation_at_max_matches(session):
    # Build many matching spans, cap below the total.
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(i),
            tool_call=ToolCall(name="t", arguments={}),
            tool_result=ToolResult(content="needle here"),
        )
        for i in range(5)
    ]
    sess = Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")
    search_spans = TraceIndex(sess).tools[2]
    result = search_spans(pattern="needle", max_matches=2)
    assert "stopped at 2" in result
    assert result.count("[") >= 3  # 2 hits + the truncation marker line


def test_search_no_matches(session):
    index = TraceIndex(session)
    search_spans = index.tools[2]

    assert "No matches" in search_spans(pattern="nonexistent-zzz")


def _many_matching_spans(n: int, content: str) -> Session:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    spans = [
        ToolExecutionSpan(
            span_info=SpanInfo(
                session_id="s1",
                span_id=f"sp{i}",
                start_time=base + timedelta(seconds=i),
                end_time=base + timedelta(seconds=i + 1),
            ),
            tool_call=ToolCall(name="t", arguments={}),
            tool_result=ToolResult(content=content),
        )
        for i in range(n)
    ]
    return Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")


def test_search_bounded_by_max_read_chars(session):
    """Finding #1: search output must honor max_read_chars, not max_matches alone.

    With a generous max_matches on a long trace, the accumulated excerpts must not
    blow past the per-call budget every other tool respects.
    """
    sess = _many_matching_spans(800, "needle in a reasonably sized tool result payload")
    search_spans = TraceIndex(sess, max_read_chars=2_000).tools[2]

    result = search_spans(pattern="needle", max_matches=800)

    assert len(result) <= 2_000 + 200  # bounded (+ slack for the closing marker line)
    assert "budget reached" in result
    # Far fewer than 800 spans are shown because the budget, not max_matches, stops it.
    assert result.count("[") < 800


def test_search_still_signals_max_matches_when_budget_not_hit(session):
    """The max_matches marker (not the budget one) fires when the cap is the limit."""
    sess = _many_matching_spans(5, "needle here")
    search_spans = TraceIndex(sess).tools[2]  # default 8000-char budget, tiny lines

    result = search_spans(pattern="needle", max_matches=2)

    assert "stopped at 2" in result
    assert "budget reached" not in result


def test_search_regex_anchors_match_line_boundaries(session):
    """Finding #3: ^/$ must anchor to lines in the newline-joined search text (MULTILINE)."""
    index = TraceIndex(session)
    search_spans = index.tools[2]

    # "lookup_ticket" is the tool name on its own line of the agent span's search text.
    assert search_spans(pattern=r"^lookup_ticket", is_regex=True).startswith("[")
    # And a value ending a line is reachable with $.
    assert "No matches" not in search_spans(pattern=r"\$150\.?$", is_regex=True)


def _inference_session(*results: ToolResult) -> Session:
    """A session with one inference span carrying tool-result content blocks."""
    msg = UserMessage(
        content=[TextContent(text="checking payment")]
        + [ToolResultContent(content=r.content, error=r.error, tool_call_id="tc") for r in results]
    )
    spans = [InferenceSpan(span_info=_span_info(0), messages=[msg])]
    return Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")


def test_search_error_no_false_positive_on_inference_span():
    """Finding #2a: a successful inference span must not match 'error'.

    Rendering messages via model_dump() leaks 'error': None into the searched text, so
    every inference span with a tool result falsely matches an "error" search.
    """
    sess = _inference_session(ToolResult(content="payment approved"))  # error defaults None
    search_spans = TraceIndex(sess).tools[2]

    assert "No matches" in search_spans(pattern="error")


def test_search_finds_genuine_inference_tool_error():
    """Finding #2b: a real tool failure inside an inference span must be findable."""
    sess = _inference_session(ToolResult(content="", error="CardDeclined: insufficient funds"))
    search_spans = TraceIndex(sess).tools[2]

    assert search_spans(pattern="error").startswith("[")
    assert search_spans(pattern="CardDeclined").startswith("[")


def test_search_finds_failed_tool_execution_via_error_token():
    """A failed ToolExecutionSpan is reachable by the same 'error' vocabulary as the overview."""
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(0),
            tool_call=ToolCall(name="charge", arguments={}),
            tool_result=ToolResult(content="", error="CardDeclined: insufficient funds"),
        ),
    ]
    sess = Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")
    search_spans = TraceIndex(sess).tools[2]

    assert search_spans(pattern="error").startswith("[")


def test_overview_flags_tool_errors(session):
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(0),
            tool_call=ToolCall(name="fetch", arguments={}),
            tool_result=ToolResult(content="", error="ConnectionError: timed out"),
        ),
    ]
    sess = Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")
    overview = TraceIndex(sess).overview()
    assert "[ERROR]" in overview
    assert "ConnectionError" in overview


def test_flatten_tolerates_mixed_naive_and_aware_timestamps():
    """Different mappers can emit naive and aware start_time; construction must not crash."""
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(1, tz=None),  # naive
            tool_call=ToolCall(name="a", arguments={}),
            tool_result=ToolResult(content="first"),
        ),
        ToolExecutionSpan(
            span_info=_span_info(0, tz=timezone.utc),  # aware, earlier
            tool_call=ToolCall(name="b", arguments={}),
            tool_result=ToolResult(content="second"),
        ),
    ]
    sess = Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")
    index = TraceIndex(sess)  # must not raise TypeError
    overview = index.overview()
    # Sorted by normalized time: the aware second==0 span comes first.
    span_lines = [ln for ln in overview.splitlines() if ln.startswith("[")]
    assert "TOOL b" in span_lines[0]
    assert "TOOL a" in span_lines[1]


def test_list_spans_tool_matches_overview(session):
    index = TraceIndex(session)
    list_spans = index.tools[0]

    assert list_spans() == index.overview()


def test_for_judge_returns_overview_block_and_tools(session):
    index = TraceIndex(session)
    prompt_section, tools = index.for_judge()

    assert prompt_section.startswith("<TraceOverview>")
    assert prompt_section.endswith("</TraceOverview>")
    assert index.overview() in prompt_section
    # Same tools, but a copy: mutating the returned list must not touch the index's set.
    assert tools == index.tools
    assert tools is not index.tools
    tools.clear()
    assert len(index.tools) == 3


def test_tools_are_strands_tools(session):
    index = TraceIndex(session)

    for t in index.tools:
        assert hasattr(t, "tool_spec") or hasattr(t, "TOOL_SPEC") or callable(t)


def test_search_matches_phrase_straddling_a_newline_in_source():
    """A literal a judge copies from the (whitespace-collapsed) preview matches source text
    that had a newline where the preview shows a space."""
    spans = [
        ToolExecutionSpan(
            span_info=_span_info(0),
            tool_call=ToolCall(name="refund", arguments={}),
            tool_result=ToolResult(content="Refund approved.\nAmount: $150 total."),
        )
    ]
    index = TraceIndex(Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1"))
    search = index.tools[2]

    # The phrase spans the newline in the source but appears with a space in the preview.
    result = search(pattern="approved. Amount")
    assert "No matches" not in result
    assert "[0]" in result


def test_search_rejects_empty_pattern(session):
    search = TraceIndex(session).tools[2]

    assert search(pattern="") == "ERROR: empty pattern; provide text to search for"
    assert search(pattern="   ") == "ERROR: empty pattern; provide text to search for"


def test_get_span_on_empty_session_reports_no_spans():
    get_span = TraceIndex(Session(traces=[], session_id="s1")).tools[1]

    assert get_span(index=0) == "ERROR: trace has no spans"


def test_search_rejects_nonpositive_max_matches(session):
    """max_matches <= 0 must error, not report a false 'No matches' on present text."""
    search = TraceIndex(session).tools[2]

    assert search(pattern="refund_amount", max_matches=0) == "ERROR: max_matches must be >= 1, got 0"
    assert search(pattern="refund_amount", max_matches=-1) == "ERROR: max_matches must be >= 1, got -1"


# --- judged_span scoping ------------------------------------------------------


def test_judged_span_scopes_index_to_prior_same_trace_spans(session):
    """The judge of one tool call sees only what the agent had seen when it started."""
    judged = session.traces[0].spans[1]  # lookup_ticket, started at second 1
    index = TraceIndex(session, judged_span=judged)

    overview = index.overview()
    # Only the agent span (completed at second 1) precedes the judged call.
    assert "1 spans" in overview.splitlines()[0]
    assert "lookup_ticket(" not in overview  # the judged call itself is excluded
    assert "get_customer" not in overview  # later spans are invisible: no hindsight


def test_judged_span_keeps_earlier_completed_spans_visible(session):
    judged = session.traces[0].spans[2]  # get_customer, started at second 2
    index = TraceIndex(session, judged_span=judged)

    overview = index.overview()
    assert "2 spans" in overview.splitlines()[0]
    assert "lookup_ticket" in overview
    assert "get_customer" not in overview


def _other_trace(trace_id: str, seconds: int, name: str) -> Trace:
    return Trace(
        spans=[
            ToolExecutionSpan(
                span_info=_span_info(seconds),
                tool_call=ToolCall(name=name, arguments={}),
                tool_result=ToolResult(content=f"result of {name}"),
            )
        ],
        trace_id=trace_id,
        session_id="s1",
    )


def test_judged_span_keeps_earlier_traces_whole(session):
    """Earlier turns stay visible in full, mirroring ToolLevelInput.session_history."""
    two_trace_session = Session(
        traces=[_other_trace("t0", 30, "earlier_turn_tool"), session.traces[0]], session_id="s1"
    )
    judged = two_trace_session.traces[1].spans[1]

    overview = TraceIndex(two_trace_session, judged_span=judged).overview()
    assert "earlier_turn_tool" in overview
    assert "get_customer" not in overview  # same-trace later span still filtered


def test_judged_span_hides_later_traces(session):
    """A later turn is hindsight: the inline history for an earlier call never contains it."""
    two_trace_session = Session(traces=[session.traces[0], _other_trace("t2", 30, "later_turn_tool")], session_id="s1")
    judged = two_trace_session.traces[0].spans[1]

    overview = TraceIndex(two_trace_session, judged_span=judged).overview()
    assert "later_turn_tool" not in overview
    assert "get_customer" not in overview


def test_judged_span_copy_matches_by_span_id(session):
    """A pydantic copy of the judged span (identity lost) still scopes via span_id."""
    judged_copy = session.traces[0].spans[1].model_copy(deep=True)
    index = TraceIndex(session, judged_span=judged_copy)

    overview = index.overview()
    assert "1 spans" in overview.splitlines()[0]
    assert "lookup_ticket(" not in overview


def test_unmatched_judged_span_time_filters_every_span(session):
    """A judged span found in no trace hides later spans everywhere: less, never more."""
    unmatched = ToolExecutionSpan(
        span_info=SpanInfo(
            session_id="s1",
            span_id=None,
            start_time=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc),
            end_time=datetime(2026, 1, 1, 0, 0, 3, tzinfo=timezone.utc),
        ),
        tool_call=ToolCall(name="hand_built", arguments={}),
        tool_result=ToolResult(content=""),
    )
    overview = TraceIndex(session, judged_span=unmatched).overview()
    # The agent span (started before second 2) stays. lookup_ticket ends exactly at
    # second 2, and without a position in the judged span's trace the tie is hidden.
    assert "1 spans" in overview.splitlines()[0]
    assert "AGENT" in overview
    assert "lookup_ticket(" not in overview
    assert "get_customer" not in overview


def test_enclosing_agent_span_stays_visible():
    """A real invoke_agent span wraps its tool calls and ends after all of them. The
    judge of a tool call must still see it: it carries the user's request and the
    system prompt, which the inline history always includes."""
    agent = AgentInvocationSpan(
        span_info=SpanInfo(
            session_id="s1",
            span_id="root",
            start_time=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 1, 1, 0, 1, 0, tzinfo=timezone.utc),
        ),
        user_prompt="Refund ticket TKT-1042",
        agent_response="done",
        available_tools=[],
    )
    first = ToolExecutionSpan(
        span_info=_span_info(5),
        tool_call=ToolCall(name="lookup_ticket", arguments={}),
        tool_result=ToolResult(content="found"),
    )
    second = ToolExecutionSpan(
        span_info=_span_info(20),
        tool_call=ToolCall(name="issue_refund", arguments={}),
        tool_result=ToolResult(content="refunded"),
    )
    enclosing = Session(traces=[Trace(spans=[agent, first, second], trace_id="t1", session_id="s1")], session_id="s1")

    overview_first = TraceIndex(enclosing, judged_span=first).overview()
    assert "1 spans" in overview_first.splitlines()[0]
    assert "Refund ticket TKT-1042" in overview_first
    assert "issue_refund" not in overview_first
    # The enclosing span's response is the turn's outcome, produced after the judged
    # call, so it is redacted in the overview and in get_span alike.
    assert "done" not in overview_first
    assert "not yet produced" in overview_first
    assert "done" not in TraceIndex(enclosing, judged_span=first).tools[1](index=0)

    overview_second = TraceIndex(enclosing, judged_span=second).overview()
    assert "2 spans" in overview_second.splitlines()[0]
    assert "lookup_ticket" in overview_second
    assert "issue_refund" not in overview_second


def test_equal_end_time_counts_only_when_listed_earlier(session):
    """Boundary ties follow the extractor: a span ending exactly when the judged call
    starts is history only when it is listed earlier in the trace."""
    spans = session.traces[0].spans
    late_listed = ToolExecutionSpan(
        span_info=SpanInfo(
            session_id="s1",
            span_id="tie",
            start_time=spans[1].span_info.start_time,
            end_time=spans[1].span_info.start_time,  # ends exactly when lookup_ticket starts
        ),
        tool_call=ToolCall(name="tie_listed_after", arguments={}),
        tool_result=ToolResult(content=""),
    )
    tied = Session(traces=[Trace(spans=[*spans, late_listed], trace_id="t1", session_id="s1")], session_id="s1")

    overview = TraceIndex(tied, judged_span=tied.traces[0].spans[1]).overview()
    assert "tie_listed_after" not in overview  # listed after the judged span, so hidden


def test_scoped_matches_a_directly_scoped_index_and_shares_the_span_work(session):
    """`scoped()` must behave exactly like `TraceIndex(session, judged_span=...)` while
    reusing the base index's flattened spans and descriptions, so per-decision judges
    cost one pass per case instead of one per judged call."""
    base = TraceIndex(session)
    judged = session.traces[0].spans[2]

    scoped = base.scoped(judged)

    assert scoped.overview() == TraceIndex(session, judged_span=judged).overview()
    assert scoped._described is base._described
    assert scoped._all_spans is base._all_spans


# --- a scripted judge's discovery loop ------------------------------------------


def _big_session(refund_amount: str = "$150") -> Session:
    """A session whose tool results are too big to inline: 30 spans x ~11K chars."""
    spans: list = [
        AgentInvocationSpan(
            span_info=_span_info(0),
            user_prompt="What was the refund for TKT-1042?",
            agent_response=f"Ticket TKT-1042 was refunded {refund_amount}.",
            available_tools=[],
        )
    ]
    for i in range(1, 30):
        content = ("filler row data " * 700) + (f" refund_amount={refund_amount} TKT-1042" if i == 17 else "")
        spans.append(
            ToolExecutionSpan(
                span_info=_span_info(i),
                tool_call=ToolCall(name="query_db", arguments={"page": i}),
                tool_result=ToolResult(content=content),
            )
        )
    return Session(traces=[Trace(spans=spans, trace_id="t1", session_id="s1")], session_id="s1")


def test_scripted_judge_finds_evidence_via_discovery():
    """Simulate the judge's tool-use loop: overview -> search -> get_span.

    This is the skill-discovery flow: the overview says *what exists*, the
    tools load *what is needed*, and the judge never sees the full 300K trace.
    """
    session = _big_session(refund_amount="$150")
    index = TraceIndex(session)
    overview, get_span, search_spans = index.tools

    judge_context_chars = 0

    # Step 1: judge reads the overview
    overview = overview()
    judge_context_chars += len(overview)
    assert "query_db" in overview

    # Step 2: judge searches for the claim from the agent's answer
    hits = search_spans(pattern="refund_amount=$150")
    judge_context_chars += len(hits)
    assert hits.startswith("["), "evidence must be locatable"
    evidence_index = int(hits.split("]")[0][1:])
    assert evidence_index == 17

    # Step 3: judge loads the evidence span, paging when told to
    span_content = get_span(index=evidence_index)
    judge_context_chars += len(span_content)
    offset = 0
    while "refund_amount=$150" not in span_content and "TRUNCATED" in span_content:
        offset += index.max_read_chars
        span_content = get_span(index=evidence_index, offset=offset)
        judge_context_chars += len(span_content)
    assert "refund_amount=$150" in span_content

    # The judge verified the claim while reading a fraction of the trace
    full_trace_chars = len(str(session.model_dump()))
    assert judge_context_chars < full_trace_chars / 10


# --- the index over Sessions from every trace source ---------------------------
# (Strands-native OTEL via StrandsInMemorySessionMapper, Langfuse observations,
# and OpenInference ADOT spans must all index identically.)


_FIXTURES_DIR = Path(__file__).parent.parent / "mappers" / "fixtures"

LARGE_RESULT = json.dumps({"rows": [{"ticket": f"TKT-{i}", "status": "resolved"} for i in range(500)]})


# --- Strands-native OTEL (gen_ai semconv) ---


def _otel_span(provider, trace_id, span_id, parent_id, operation, attributes, events_fn):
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


@pytest.fixture
def strands_native_session() -> Session:
    provider = TracerProvider()
    agent_span = _otel_span(
        provider,
        0xAAA,
        0xBB1,
        None,
        "invoke_agent",
        {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "support-agent"},
        lambda s: (
            s.add_event("gen_ai.user.message", {"content": '[{"text": "Check ticket TKT-42"}]'}),
            s.add_event("gen_ai.choice", {"message": '[{"text": "TKT-42 is resolved."}]'}),
        ),
    )
    tool_result_message = json.dumps([{"text": LARGE_RESULT}])
    tool_span = _otel_span(
        provider,
        0xAAA,
        0xBB2,
        0xBB1,
        "execute_tool lookup_ticket",
        {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup_ticket"},
        lambda s: (
            s.add_event("gen_ai.tool.message", {"content": '{"id": "TKT-42"}', "id": "call-1"}),
            s.add_event("gen_ai.choice", {"message": tool_result_message, "id": "call-1"}),
        ),
    )
    return StrandsInMemorySessionMapper().map_to_session([agent_span, tool_span], "native-session")


# --- Langfuse observations ---


def _lf_obs(obs_id, trace_id, obs_type, name=None, obs_input=None, obs_output=None, parent=None, start=None):
    o = MagicMock()
    o.id, o.trace_id, o.type, o.name = obs_id, trace_id, obs_type, name
    o.start_time = start or datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    o.end_time = datetime(2025, 1, 15, 10, 0, 5, tzinfo=timezone.utc)
    o.input, o.output = obs_input, obs_output
    o.parent_observation_id = parent
    o.metadata, o.model = {}, None
    o.level, o.usage, o.usage_details = "DEFAULT", None, None
    return o


@pytest.fixture
def langfuse_session() -> Session:
    import strands_evals.providers.langfuse_provider as lf_module

    with patch.object(lf_module, "Langfuse", return_value=MagicMock()):
        provider = lf_module.LangfuseProvider(public_key="pk-test", secret_key="sk-test")

    observations = [
        _lf_obs(
            "obs-agent",
            "trace-1",
            "SPAN",
            name="invoke_agent support-agent",
            obs_input=[{"text": "Check ticket TKT-42"}],
            obs_output="TKT-42 is resolved.",
            start=datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
        ),
        _lf_obs(
            "obs-tool",
            "trace-1",
            "TOOL",
            name="lookup_ticket",
            obs_input={"id": "TKT-42"},
            obs_output=LARGE_RESULT,
            parent="obs-agent",
            start=datetime(2025, 1, 15, 10, 0, 1, tzinfo=timezone.utc),
        ),
    ]
    spans = provider._convert_observations(observations, "lf-session")
    spans = [s for s in spans if s is not None]
    if not spans:
        pytest.skip("Langfuse conversion produced no spans for this synthetic shape")

    return Session(traces=[Trace(spans=spans, trace_id="trace-1", session_id="lf-session")], session_id="lf-session")


# --- OpenInference (ADOT fixture from the repo) ---


@pytest.fixture
def openinference_session() -> Session:
    fixture = _FIXTURES_DIR / "openinference_adot_spans.json"
    if not fixture.exists():
        pytest.skip("ADOT fixture not present")
    with open(fixture) as f:
        spans = json.load(f)
    return OpenInferenceSessionMapper().map_to_session(spans, "oi-session")


# --- Shared assertions across patterns ---


def _assert_index_works(session: Session):
    index = TraceIndex(session)
    list_spans, get_span, search_spans = index.tools

    overview = index.overview()
    n_spans = sum(len(t.spans) for t in session.traces)
    assert f"{n_spans} spans" in overview.splitlines()[0]
    # Overview stays compact regardless of payload size
    assert len(overview) < 400 * max(n_spans, 1) + 200

    # Every span index is retrievable
    for i in range(n_spans):
        content = get_span(index=i)
        assert not content.startswith("ERROR"), f"span {i} failed: {content[:80]}"

    assert isinstance(list_spans(), str)


def test_index_on_strands_native_session(strands_native_session):
    _assert_index_works(strands_native_session)

    index = TraceIndex(strands_native_session)
    _, get_span, search_spans = index.tools

    # Content-level checks: the judge can find the ticket in the tool result
    hits = search_spans(pattern="TKT-42")
    assert hits.startswith("[")


def test_index_on_langfuse_session(langfuse_session):
    _assert_index_works(langfuse_session)

    index = TraceIndex(langfuse_session)
    _, _, search_spans = index.tools
    assert search_spans(pattern="TKT-42").startswith("[")


def test_index_on_openinference_session(openinference_session):
    _assert_index_works(openinference_session)


def test_overview_compression_on_large_native_trace(strands_native_session):
    """The overview must be dramatically smaller than the inline serialization."""
    index = TraceIndex(strands_native_session)
    inline_size = len(str(strands_native_session.model_dump()))
    overview_size = len(index.overview())

    assert inline_size > 10_000  # LARGE_RESULT made it big
    assert overview_size < inline_size / 10
