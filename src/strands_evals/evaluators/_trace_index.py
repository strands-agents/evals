"""Progressive trace disclosure for judge agents (internal engine).

A large agent trajectory does not fit in a judge's context window. Rather than
inlining the whole Session into the evaluation prompt (which overflows and gets
scored as a failure), `TraceIndex` builds a small in-memory index over the trace
and gives the judge two things:

1. An `overview()`: one line per span (index, type, tool name, sizes, truncated
   preview), paged so it always fits in context, and
2. **Lookup tools** the judge calls to load only the spans it needs to verify the
   rubric: `list_spans`, `get_span`, `search_spans`.

This is the same list / get / search shape used to query any indexed collection:
the overview is the "name + description" line; the tools load the full content on
demand.

This module is internal (note the leading underscore). Callers do not build a
`TraceIndex` themselves: the evaluator base class preflights each judge prompt and,
when the rendered trajectory would overflow the judge model's context window,
substitutes `for_judge()`'s overview for the inlined trajectory and attaches its
tools to the judge `Agent` automatically. See `Evaluator._render_with_disclosure`.
"""

import json
import re

from strands import tool
from strands.types.tools import AgentTool

from ..types.trace import (
    AgentInvocationSpan,
    AssistantMessage,
    InferenceSpan,
    Session,
    SpanUnion,
    TextContent,
    ToolCallContent,
    ToolExecutionSpan,
    ToolResultContent,
    UserMessage,
    _to_aware_utc,
)

_PREVIEW_CHARS = 120
_DEFAULT_MAX_READ_CHARS = 8_000


def _flatten_spans(session: Session) -> list[SpanUnion]:
    """Flatten all spans across traces in start_time order.

    Timestamps are normalized to timezone-aware UTC before sorting so a mix of
    naive and aware `start_time` values (produced by different mappers) can't
    raise `TypeError` at construction time.
    """
    spans = [span for trace in session.traces for span in trace.spans]
    spans.sort(key=lambda s: _to_aware_utc(s.span_info.start_time))
    return spans


def _scope_to_before(session: Session, spans: list[SpanUnion], judged_span: SpanUnion) -> list[SpanUnion]:
    """The subset of `spans` visible to the judge of `judged_span`.

    Mirrors how the extractor builds `ToolLevelInput.session_history`. Traces before the
    judged span's trace are kept whole, later traces are dropped. Within the judged
    span's own trace, an agent-invocation span is kept when it started at or before the
    judged call: it carries the user's request and the system prompt, and in a real
    trace it encloses its tool calls and ends after them, so an end-time rule would
    always hide it. Every other span is kept when it completed before the judged call
    started, using the extractor's rule: an end time earlier than its own start is
    clamped to the start, and a span ending exactly when the judged call starts counts
    only when it is listed earlier in the trace. The judged span itself is never kept.
    When the judged span is not found in any trace (for example a hand-built input),
    the same rules apply without the listed-earlier tie-break, so an unmatched span can
    only hide history, never leak the future.

    A kept agent-invocation span that had not completed when the judged call started
    is returned as a copy with its `agent_response` replaced by a placeholder: the
    request and system prompt existed when the call ran, but the response is the
    turn's outcome.
    """

    def is_judged(span: SpanUnion) -> bool:
        # Identity first (the extractor passes the session's own span object); fall
        # back to span_id for copies, requiring a real id so None never matches None.
        if span is judged_span:
            return True
        span_id = judged_span.span_info.span_id
        return span_id is not None and span.span_info.span_id == span_id

    own_trace = next((i for i, trace in enumerate(session.traces) if any(is_judged(s) for s in trace.spans)), None)
    earlier_span_ids = (
        {id(s) for trace in session.traces[:own_trace] for s in trace.spans} if own_trace is not None else set()
    )
    if own_trace is not None:
        own_positions = {id(s): position for position, s in enumerate(session.traces[own_trace].spans)}
        judged_position = next(position for position, s in enumerate(session.traces[own_trace].spans) if is_judged(s))
    else:
        own_positions, judged_position = None, None
    cutoff = _to_aware_utc(judged_span.span_info.start_time)

    def completed_before(span: SpanUnion) -> bool:
        info = span.span_info
        end = max(_to_aware_utc(info.end_time), _to_aware_utc(info.start_time))
        if end != cutoff:
            return end < cutoff
        # Ends exactly when the judged call starts: count it only when it is listed
        # earlier, as the extractor does; without positions, hide it.
        position = own_positions.get(id(span)) if own_positions is not None else None
        return position is not None and judged_position is not None and position < judged_position

    def visible(span: SpanUnion) -> bool:
        if is_judged(span):
            return False
        if id(span) in earlier_span_ids:
            return True
        if own_positions is not None and id(span) not in own_positions:
            return False  # a later trace: the agent had not reached it when the judged call ran
        if isinstance(span, AgentInvocationSpan):
            return _to_aware_utc(span.span_info.start_time) <= cutoff
        return completed_before(span)

    # The enclosing agent-invocation span stays visible for its request and system
    # prompt, but its response is the turn's outcome, produced after the judged call:
    # showing it would hand the judge the hindsight this scoping exists to prevent.
    return [
        span.model_copy(update={"agent_response": "[not yet produced when the judged call ran]"})
        if isinstance(span, AgentInvocationSpan) and not completed_before(span) and id(span) not in earlier_span_ids
        else span
        for span in spans
        if visible(span)
    ]


def _span_text(span: SpanUnion) -> str:
    """Full text content of a span, for retrieval via get_span."""
    if isinstance(span, ToolExecutionSpan):
        return json.dumps(
            {
                "tool_call": span.tool_call.model_dump(),
                "tool_result": span.tool_result.model_dump(),
            },
            default=str,
        )
    if isinstance(span, AgentInvocationSpan):
        return json.dumps(
            {
                "user_prompt": span.user_prompt,
                "agent_response": span.agent_response,
                "system_prompt": span.system_prompt,
                "available_tools": [t.model_dump() for t in span.available_tools],
            },
            default=str,
        )
    if isinstance(span, InferenceSpan):
        return json.dumps([m.model_dump() for m in span.messages], default=str)
    return json.dumps(span.model_dump(), default=str)


def _render_message(msg: UserMessage | AssistantMessage) -> str:
    """Plain-text rendering of one inference message from its fields.

    Renders role + each content block by field (text, or tool name/args/result/
    error) like the tool and agent branches, rather than dumping the pydantic dict.
    A raw `model_dump()` repr leaks structural keys such as `'error': None` into the
    text, which turns an "error" search into a false positive on every inference span
    and hides genuine failures behind serialization noise.
    """
    parts = [msg.role.value]
    for block in msg.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, ToolCallContent):
            parts.append(f"{block.name}({json.dumps(block.arguments, default=str)})")
        elif isinstance(block, ToolResultContent):
            parts.append(str(block.content))
            if block.error:
                parts.append(f"error: {block.error}")
    return " ".join(p for p in parts if p)


def _span_search_text(span: SpanUnion) -> str:
    """Plain-text rendering of a span for search matching.

    Unlike `_span_text`, this joins the raw field values without JSON escaping so
    a literal a judge copies from the overview (`$150`, `refund_amount`) matches
    the bytes it sees. Every human-visible field is searchable, including
    `system_prompt` and `available_tools`.
    """
    if isinstance(span, ToolExecutionSpan):
        parts = [
            span.tool_call.name,
            json.dumps(span.tool_call.arguments, default=str),
            str(span.tool_result.content),
        ]
        if span.tool_result.error:
            # Prefix with an "error:" token so a judge searching the overview's
            # [ERROR] vocabulary finds the failed tool; the raw value alone
            # (e.g. "CardDeclined: insufficient funds") carries no such token.
            parts.append(f"error: {span.tool_result.error}")
        return "\n".join(parts)
    if isinstance(span, AgentInvocationSpan):
        parts = [span.user_prompt, span.agent_response]
        if span.system_prompt:
            parts.append(span.system_prompt)
        parts += [f"{t.name}: {t.description or ''}" for t in span.available_tools]
        return "\n".join(parts)
    if isinstance(span, InferenceSpan):
        return "\n".join(_render_message(m) for m in span.messages)
    return str(span.model_dump())


def _collapse_whitespace(text: str) -> str:
    """Collapse runs of whitespace to single spaces, matching `_preview`.

    The overview preview collapses whitespace, so a phrase a judge copies from a
    preview has its interior newlines/tabs collapsed. Literal search collapses the
    searched text the same way so such a copied phrase still matches text that
    straddled a line break in the source.
    """
    return re.sub(r"\s+", " ", text)


def _preview(text: str, limit: int = _PREVIEW_CHARS) -> str:
    text = _collapse_whitespace(text).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _describe(span: SpanUnion) -> str:
    """One overview line describing a span without its full payload."""
    if isinstance(span, ToolExecutionSpan):
        args = json.dumps(span.tool_call.arguments, default=str)
        result_size = len(str(span.tool_result.content))
        status = "ERROR" if span.tool_result.error else "ok"
        line = (
            f"TOOL {span.tool_call.name}({_preview(args, 80)}) "
            f"-> [{status}] result: {result_size} chars: {_preview(str(span.tool_result.content))}"
        )
        if span.tool_result.error:
            line += f" | error: {_preview(str(span.tool_result.error), 80)}"
        return line
    if isinstance(span, AgentInvocationSpan):
        return (
            f"AGENT prompt: {_preview(span.user_prompt, 80)} "
            f"-> response: {len(span.agent_response)} chars: {_preview(span.agent_response)}"
        )
    if isinstance(span, InferenceSpan):
        rendered = [_render_message(m) for m in span.messages]
        size = sum(len(r) for r in rendered)
        preview = _preview(" ".join(rendered))
        return f"INFERENCE {len(span.messages)} messages, {size} chars: {preview}"
    return f"{type(span).__name__}"


class TraceIndex:
    """Read-only list / get / search index over a Session for judge agents.

    Attributes:
        session: The Session being evaluated.
        max_read_chars: Budget on any single tool return, so a large span or a long
            overview can't overflow the judge's context in one call. Oversized
            content is windowed and the tool reports how to page through it. The
            budget is approximate: the paging banner and the MORE/TRUNCATED/stop
            markers are added on top of it, so a return can run up to roughly 200
            characters past it.
        judged_span: When set, the index exposes only what the agent had already
            seen when this span started, mirroring how `ToolLevelInput.session_history`
            scopes the inline history. Within the judged span's own trace, that is the
            agent-invocation span that encloses it (the user's request and system
            prompt) and the spans that completed before it started; the judged span
            itself is excluded. Per-decision judges set this so disclosure doesn't hand
            them hindsight (later spans, later turns, the final outcome) that the
            inline judge never had. Earlier traces are indexed whole and later traces
            not at all, matching the inline history. When the span is not found in any
            trace, the same rules apply without position tie-breaks, erring on the side
            of showing less. See `_scope_to_before` for the exact rules.
    """

    def __init__(
        self,
        session: Session,
        max_read_chars: int = _DEFAULT_MAX_READ_CHARS,
        judged_span: SpanUnion | None = None,
        _base: "TraceIndex | None" = None,
    ):
        if max_read_chars < 1:
            raise ValueError(f"max_read_chars must be >= 1, got {max_read_chars}")
        self.session = session
        self.max_read_chars = max_read_chars
        # Flattening, sorting, and describing every span is the expensive part, so it is
        # done once and shared: `scoped()` reuses `_all_spans` and `_described` instead
        # of redoing the per-span work for every judged call in the same case.
        self._all_spans: list[SpanUnion] = _base._all_spans if _base is not None else _flatten_spans(session)
        self._described: dict[int, str] = (
            _base._described if _base is not None else {id(s): _describe(s) for s in self._all_spans}
        )
        self._spans = self._all_spans
        if judged_span is not None:
            self._spans = _scope_to_before(session, self._spans, judged_span)
        # A span `_scope_to_before` copied to redact its response isn't in `_described`
        # and is described here; everything else reuses the shared description.
        self._describe_lines = [
            f"[{i}] {self._described.get(id(span)) or _describe(span)}" for i, span in enumerate(self._spans)
        ]

        # Bind instance state into plain functions so @tool sees clean signatures.
        # `this` (not `index`) so the public get_span(index=...) arg name is free.
        this = self

        @tool
        def list_spans(offset: int = 0) -> str:
            """List spans in the trace: one line per span with its index, type, tool
            name, argument preview, and result size. Call this first to decide which
            spans to inspect. Long traces are paged; the response says how to page with
            offset. Previews are truncated; load a span with get_span before you rely
            on its content to score.

            Args:
                offset: Span index to start the listing from, for paging long traces.
            """
            return this.overview(offset)

        @tool
        def get_span(index: int, offset: int = 0) -> str:
            """Get the full content of one span by its index from the span list.
            Large spans are windowed; the response says how to page with offset.

            Args:
                index: Span index as shown by list_spans.
                offset: Character offset for paging through oversized spans.
            """
            if not this._spans:
                return "ERROR: trace has no spans"
            if not 0 <= index < len(this._spans):
                return f"ERROR: index {index} out of range (0..{len(this._spans) - 1})"
            return this._window(_span_text(this._spans[index]), offset)

        @tool
        def search_spans(pattern: str, max_matches: int = 20, is_regex: bool = False) -> str:
            """Search all span content for a literal string (default) or a regex.
            Matching is case-insensitive and covers every visible field, including
            system prompts and tool configs. Regex anchors ^/$ match line boundaries.
            Returns matching span indices with a short excerpt and per-span match
            count, capped at max_read_chars total; use get_span to load a match in full.

            Args:
                pattern: Text to search for. Treated literally unless is_regex=True.
                max_matches: Maximum number of matching spans to return. Results are
                    also capped at max_read_chars total, whichever comes first.
                is_regex: Set True to treat pattern as a regular expression.
            """
            if not pattern.strip():
                return "ERROR: empty pattern; provide text to search for"
            if max_matches < 1:
                # Without this, the first-span break fires immediately and an existing
                # match reads as "No matches", which a judge takes as "claim unsupported".
                return f"ERROR: max_matches must be >= 1, got {max_matches}"
            if is_regex:
                try:
                    # MULTILINE so ^/$ anchor to line boundaries in the newline-joined
                    # searched text: LLMs write anchored regexes and would otherwise read a
                    # silent "No matches" as "claim unsupported".
                    rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
                except re.error as exc:
                    return f"ERROR: invalid regex {pattern!r}: {exc}. Retry with is_regex=False for a literal search."
                matcher = lambda text: [(m.start(), m.end()) for m in rx.finditer(text)]  # noqa: E731
            else:
                # Collapse the pattern's whitespace the same way the searched text is below, so a
                # phrase copied from a whitespace-collapsed preview still matches.
                needle = _collapse_whitespace(pattern).lower()

                def matcher(text: str) -> list[tuple[int, int]]:
                    spans, low, start = [], text.lower(), 0
                    while (i := low.find(needle, start)) != -1:
                        spans.append((i, i + len(needle)))
                        start = i + max(len(needle), 1)
                    return spans

            hits: list[str] = []
            stop_reason: str | None = None
            used = 0
            for i, span in enumerate(this._spans):
                if len(hits) >= max_matches:
                    stop_reason = "max_matches"
                    break
                # Regex matches raw text so ^/$ anchors line boundaries; literal search
                # matches the whitespace-normalized text so copy-from-preview phrases hit.
                text = _span_search_text(span)
                if not is_regex:
                    text = _collapse_whitespace(text)
                positions = matcher(text)
                if not positions:
                    continue
                s, e = positions[0]
                excerpt = _preview(text[max(0, s - 60) : e + 60], 160)
                count = len(positions)
                suffix = f" ({count} matches)" if count > 1 else ""
                line = f"[{i}]{suffix} ...{excerpt}..."
                # Bound the whole response by max_read_chars, not max_matches alone:
                # a generous max_matches on a long trace would otherwise blow past the
                # per-call budget every other tool honors. Always keep at least one hit.
                if hits and used + len(line) + 1 > this.max_read_chars:
                    stop_reason = "budget"
                    break
                hits.append(line)
                used += len(line) + 1
            if not hits:
                return f"No matches for {pattern!r}"
            if stop_reason == "max_matches":
                hits.append(
                    f"[stopped at {max_matches} matching spans; later spans were not searched. "
                    "Refine the pattern or raise max_matches to search further.]"
                )
            elif stop_reason == "budget":
                hits.append(
                    f"[budget reached at {this.max_read_chars} chars ({len(hits)} spans shown); "
                    f"refine the pattern to narrow results]"
                )
            return "\n".join(hits)

        self.tools: list[AgentTool] = [list_spans, get_span, search_spans]

    def overview(self, offset: int = 0) -> str:
        """Compact one-line-per-span overview of the session, paged by span index.

        Args:
            offset: Span index to start from. The listing is capped at
                `max_read_chars`; if it doesn't fit, the response says the next offset.
        """
        total = len(self._spans)
        if offset < 0:
            return f"ERROR: offset {offset} is negative; use offset >= 0"
        if total and offset >= total:
            return f"ERROR: offset {offset} beyond last span index {total - 1}"

        header = (
            f"Trace overview: {total} spans (session {self.session.session_id}). "
            f"Previews are truncated; call get_span/search_spans to load full content "
            f"(up to {self.max_read_chars} chars per call) and verify claims before scoring."
        )
        lines: list[str] = []
        used, end = len(header), offset
        for i in range(offset, total):
            line = self._describe_lines[i]
            if lines and used + len(line) + 1 > self.max_read_chars:
                break
            lines.append(line)
            used += len(line) + 1
            end = i + 1
        shown = f"Showing spans {offset}-{end - 1} of {total}." if lines else f"0 spans (of {total})."
        parts = [header, shown, *lines]
        if end < total:
            parts.append(f"[MORE: {total - end} spans remain; call again with offset={end}]")
        return "\n".join(parts)

    def for_judge(self) -> tuple[str, list[AgentTool]]:
        """Return the two pieces a judge needs, together, so neither is forgotten.

        Composing a `TraceIndex` into an evaluator has two halves: the overview must
        go into the judged output, and the discovery tools must be passed to the
        evaluator. Doing only one silently degrades the judge (previews with no
        way to drill in, or a bare answer with no trace map). This hands back both:

            prompt_section, tools = index.for_judge()
            evaluator = OutputEvaluator(rubric="...", tools=tools)
            output = f"{agent_answer}\n{prompt_section}"
            evaluator.evaluate(EvaluationData(input=..., actual_output=output))

        Returns:
            A `(prompt_section, tools)` pair. `prompt_section` is the overview
            wrapped in a `<TraceOverview>` block ready to concatenate onto the judged
            output; `tools` is `self.tools`.
        """
        prompt_section = f"<TraceOverview>\n{self.overview()}\n</TraceOverview>"
        # Hand back a copy so a caller mutating the returned list (or two indexes wired to
        # one judge) can't mutate this index's tool set.
        return prompt_section, list(self.tools)

    def scoped(self, judged_span: SpanUnion) -> "TraceIndex":
        """An index over the same session limited to what `judged_span`'s judge may see.

        Per-decision judges call this once per judged call. It shares this index's
        flattened spans and per-span overview lines, so scoping costs one pass over the
        session per case plus a filter per call, not a rows-times-spans rebuild.
        """
        return TraceIndex(self.session, self.max_read_chars, judged_span, _base=self)

    def _window(self, text: str, offset: int) -> str:
        if offset < 0:
            return f"ERROR: offset {offset} is negative; use offset >= 0"
        if offset >= len(text):
            return f"ERROR: offset {offset} beyond content length {len(text)}"
        window = text[offset : offset + self.max_read_chars]
        if offset + len(window) < len(text):
            remaining = len(text) - offset - len(window)
            window += f"\n[TRUNCATED: {remaining} chars remain; call again with offset={offset + len(window)}]"
        return window
