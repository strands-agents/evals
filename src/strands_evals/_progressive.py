"""Shared paging, windowing, and search for progressive-disclosure indexes.

`TraceIndex` (over a `Session`) and `KnowledgeIndex` (over a keyed reference corpus)
give a judge the same list / get / search shape. The logic that keeps every tool
return inside a `max_read_chars` budget is the same for both, so it lives here and
the two indexes can't drift apart.

None of these helpers know about spans or entries. Callers pass in pre-rendered
lines, per-item text accessors, and the noun used in the paging markers
(``span``/``spans`` or ``entry``/``entries``).
"""

import re
from collections.abc import Callable

PREVIEW_CHARS = 120
DEFAULT_MAX_READ_CHARS = 8_000


def collapse_whitespace(text: str) -> str:
    """Collapse runs of whitespace to single spaces, matching `preview`.

    The overview preview collapses whitespace, so a phrase a judge copies from a
    preview has its interior newlines/tabs collapsed. Literal search collapses the
    searched text the same way so such a copied phrase still matches text that
    straddled a line break in the source.
    """
    return re.sub(r"\s+", " ", text)


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """Collapse whitespace and truncate ``text`` to ``limit`` chars with an ellipsis."""
    text = collapse_whitespace(text).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def window(text: str, offset: int, max_read_chars: int) -> str:
    """Return ``text`` from ``offset``, capped at ``max_read_chars``, with a paging marker.

    Oversized content is windowed rather than returned whole so a single large item
    can't overflow the judge's context; the marker says the next offset.
    """
    if offset < 0:
        return f"ERROR: offset {offset} is negative; use offset >= 0"
    if offset >= len(text):
        return f"ERROR: offset {offset} beyond content length {len(text)}"
    win = text[offset : offset + max_read_chars]
    if offset + len(win) < len(text):
        remaining = len(text) - offset - len(win)
        win += f"\n[TRUNCATED: {remaining} chars remain; call again with offset={offset + len(win)}]"
    return win


def paged_listing(
    header: str,
    lines_all: list[str],
    offset: int,
    max_read_chars: int,
    *,
    unit_sg: str,
    unit_pl: str,
) -> str:
    """Render a one-line-per-item overview, paged by item index to fit ``max_read_chars``.

    Args:
        header: A leading line describing the whole collection.
        lines_all: Pre-rendered per-item lines (already prefixed with ``[id]``).
        offset: Item index to start from.
        max_read_chars: Cap on the returned listing.
        unit_sg: Singular noun for the error marker (``span``).
        unit_pl: Plural noun for the paging markers (``spans``).
    """
    total = len(lines_all)
    if offset < 0:
        return f"ERROR: offset {offset} is negative; use offset >= 0"
    if total and offset >= total:
        return f"ERROR: offset {offset} beyond last {unit_sg} index {total - 1}"

    lines: list[str] = []
    used, end = len(header), offset
    for i in range(offset, total):
        line = lines_all[i]
        if lines and used + len(line) + 1 > max_read_chars:
            break
        lines.append(line)
        used += len(line) + 1
        end = i + 1
    shown = f"Showing {unit_pl} {offset}-{end - 1} of {total}." if lines else f"0 {unit_pl} (of {total})."
    parts = [header, shown, *lines]
    if end < total:
        parts.append(f"[MORE: {total - end} {unit_pl} remain; call again with offset={end}]")
    return "\n".join(parts)


def search_matches(
    count: int,
    haystack_of: Callable[[int], str],
    ident_of: Callable[[int], str],
    pattern: str,
    max_matches: int,
    is_regex: bool,
    max_read_chars: int,
    *,
    unit_pl: str,
) -> str:
    """Search ``count`` items, returning matching identifiers with excerpts.

    Case-insensitive. Literal by default, matched against whitespace-collapsed text so a
    phrase copied from a preview still hits. With ``is_regex`` it matches the raw text with
    ``re.MULTILINE`` so ``^``/``$`` anchor to line boundaries. Output is bounded by
    ``max_read_chars`` as well as ``max_matches``, whichever comes first.

    Args:
        count: Number of items to search (indices ``0..count-1``).
        haystack_of: Maps an item index to its searchable text.
        ident_of: Maps an item index to the identifier shown in brackets (span index or key).
        pattern: Text or regex to search for.
        max_matches: Maximum number of matching items to return.
        is_regex: Treat ``pattern`` as a regular expression.
        max_read_chars: Cap on the whole response.
        unit_pl: Plural noun for the stop markers (``spans``/``entries``).
    """
    if not pattern.strip():
        return "ERROR: empty pattern; provide text to search for"
    if max_matches < 1:
        # Without this, the first-item break fires immediately and an existing match
        # reads as "No matches", which a judge takes as "claim unsupported".
        return f"ERROR: max_matches must be >= 1, got {max_matches}"
    if is_regex:
        try:
            # MULTILINE so ^/$ anchor to line boundaries in the newline-joined searched
            # text: LLMs write anchored regexes and would otherwise read a silent
            # "No matches" as "claim unsupported".
            rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
        except re.error as exc:
            return f"ERROR: invalid regex {pattern!r}: {exc}. Retry with is_regex=False for a literal search."

        def matcher(text: str) -> list[tuple[int, int]]:
            return [(m.start(), m.end()) for m in rx.finditer(text)]
    else:
        # Collapse the pattern's whitespace the same way the searched text is below, so a
        # phrase copied from a whitespace-collapsed preview still matches.
        needle = collapse_whitespace(pattern).lower()

        def matcher(text: str) -> list[tuple[int, int]]:
            out, low, start = [], text.lower(), 0
            while (i := low.find(needle, start)) != -1:
                out.append((i, i + len(needle)))
                start = i + max(len(needle), 1)
            return out

    hits: list[str] = []
    stop_reason: str | None = None
    used = 0
    for i in range(count):
        if len(hits) >= max_matches:
            stop_reason = "max_matches"
            break
        # Regex matches raw text so ^/$ anchors line boundaries; literal search matches
        # the whitespace-normalized text so copy-from-preview phrases hit.
        text = haystack_of(i)
        if not is_regex:
            text = collapse_whitespace(text)
        positions = matcher(text)
        if not positions:
            continue
        s, e = positions[0]
        excerpt = preview(text[max(0, s - 60) : e + 60], 160)
        n = len(positions)
        suffix = f" ({n} matches)" if n > 1 else ""
        line = f"[{ident_of(i)}]{suffix} ...{excerpt}..."
        # Bound the whole response by max_read_chars, not max_matches alone: a generous
        # max_matches on a large collection would otherwise blow past the per-call budget
        # every other tool honors. Always keep at least one hit.
        if hits and used + len(line) + 1 > max_read_chars:
            stop_reason = "budget"
            break
        hits.append(line)
        used += len(line) + 1
    if not hits:
        return f"No matches for {pattern!r}"
    if stop_reason == "max_matches":
        hits.append(
            f"[stopped at {max_matches} matching {unit_pl}; later {unit_pl} were not searched. "
            "Refine the pattern or raise max_matches to search further.]"
        )
    elif stop_reason == "budget":
        hits.append(
            f"[budget reached at {max_read_chars} chars ({len(hits)} {unit_pl} shown); "
            f"refine the pattern to narrow results]"
        )
    return "\n".join(hits)
