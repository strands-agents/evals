"""
SessionMapper - Base class for mapping telemetry data to Session format
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone

from typing_extensions import Any

from ..types.trace import Session


class SessionMapper(ABC):
    """Base class for mapping telemetry data to Session format for evaluation."""

    @abstractmethod
    def map_to_session(self, data: Any, session_id: str) -> Session:
        """
        Map trace data to Session format.

        Args:
            data: Trace data in various formats:
                - Flat list of spans: [{"trace_id": "x", "span_id": "y", ...}, ...]
                - Grouped by trace_id: {"trace_1": [spans], "trace_2": [spans]}
                - List of trace objects: [{"trace_id": "x", "spans": [...]}, ...]
            session_id: Session identifier

        Returns:
            Session object ready for evaluation
        """
        pass

    def _normalize_to_flat_spans(self, data: Any) -> list[dict]:
        """Normalize various input formats to a flat list of spans.

        Accepts:
        - Flat list of spans: [{"trace_id": "x", "span_id": "y", ...}, ...]
        - Grouped by trace_id: {"trace_1": [spans], "trace_2": [spans]}
        - List of trace objects: [{"trace_id": "x", "spans": [...]}, ...]

        Returns:
            Flat list of span dictionaries
        """
        if not data:
            return []

        # Case 1: Grouped by trace_id: {"trace_1": [spans], "trace_2": [spans]}
        if isinstance(data, dict):
            result: list[dict] = []
            for value in data.values():
                if isinstance(value, list):
                    result.extend(span for span in value if isinstance(span, dict))
            return result

        # Case 2: List input
        if isinstance(data, list):
            # Check if it's a list of trace objects with "spans" key
            # by looking for any element with "spans"
            has_spans_key = any(isinstance(item, dict) and "spans" in item for item in data)

            if has_spans_key:
                # List of trace objects: [{"trace_id": "x", "spans": [...]}, ...]
                result = []
                for trace in data:
                    if isinstance(trace, dict):
                        spans = trace.get("spans", [])
                        if isinstance(spans, list):
                            result.extend(span for span in spans if isinstance(span, dict))
                return result
            else:
                # Flat list of spans: [{"trace_id": "x", "span_id": "y", ...}, ...]
                return [item for item in data if isinstance(item, dict)]

        # Fallback for unexpected types
        return []

    @staticmethod
    def _epoch_to_datetime(value: int | float) -> datetime:
        """Convert a numeric epoch (seconds, ms, us, or ns) to an aware UTC datetime."""
        # Scale by power-of-1000 bands so post-1973 s/ms/us/ns timestamps map accurately.
        abs_value = abs(value)
        if abs_value >= 1e17:
            seconds = value / 1e9
        elif abs_value >= 1e14:
            seconds = value / 1e6
        elif abs_value >= 1e11:
            seconds = value / 1e3
        else:
            seconds = value
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            return datetime.now(timezone.utc)

    def parse_timestamp(self, value: Any) -> datetime:
        """Parse timestamp from various formats.

        Handles:
        - None → current UTC time
        - datetime → converted to UTC
        - ISO 8601 string (with optional trailing Z) → parsed and normalized to UTC
        - Numeric (int/float) epoch (s, ms, µs, or ns) → converted to UTC datetime
        - ASCII digit string epoch (s, ms, µs, or ns) → converted to UTC datetime

        Naive datetimes and offset-less ISO strings are assumed to be UTC, not
        local time: a source emitting local timestamps is shifted by its offset.

        Args:
            value: Raw timestamp value from a span dict.

        Returns:
            Timezone-aware datetime in UTC.
        """
        if value is None:
            return datetime.now(timezone.utc)
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc)
            try:
                return value.astimezone(timezone.utc)
            except (ValueError, OverflowError):
                return datetime.now(timezone.utc)
        if isinstance(value, str):
            try:
                if value.isascii() and value.isdigit():
                    return self._epoch_to_datetime(int(value))
                if value.endswith("Z"):
                    value = value[:-1] + "+00:00"
                dt = datetime.fromisoformat(value)
                if dt.tzinfo is None:
                    return dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except (ValueError, OverflowError):
                return datetime.now(timezone.utc)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return self._epoch_to_datetime(value)
        return datetime.now(timezone.utc)
