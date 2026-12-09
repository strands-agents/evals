"""TraceProvider interface for retrieving agent trace data from observability backends."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..case import Case
from ..types.evaluation import TaskOutput


class SessionFilter(BaseModel):
    """Filter criteria for discovering sessions from a provider.

    Universal fields (`start_time`, `end_time`, `limit`) are defined here.
    Provider-specific parameters that do not generalize go in `additional_fields`.
    An unknown field raises a `ValidationError`, and so does a value that cannot
    describe a filter: a `limit` below 1, or a `start_time` after `end_time`.

    Both time bounds are inclusive. Use timezone-aware datetimes: a naive datetime
    carries no zone and is passed to the provider as it is. One naive and one aware
    bound cannot be ordered and are rejected. Which timestamp of a session is
    compared with the bounds (for example its first span or its last activity)
    depends on the backend; a provider that overrides `list_sessions` documents it.

    Attributes:
        start_time: Only include sessions at or after this time. None means no lower bound.
        end_time: Only include sessions at or before this time. None means no upper bound.
        limit: Maximum number of sessions to return, at least 1. None means no limit.
        additional_fields: Provider-specific filter parameters that have no universal field.
    """

    # A misspelled field would otherwise be dropped, and the filter would match every session.
    model_config = ConfigDict(extra="forbid")

    start_time: datetime | None = None
    end_time: datetime | None = None
    limit: int | None = Field(default=None, ge=1)
    additional_fields: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_time_bounds(self) -> "SessionFilter":
        if self.start_time is None or self.end_time is None:
            return self
        if (self.start_time.utcoffset() is None) != (self.end_time.utcoffset() is None):
            raise ValueError("start_time and end_time must both be timezone-aware or both be naive")
        if self.start_time > self.end_time:
            raise ValueError("start_time must not be after end_time")
        return self


class TraceProvider(ABC):
    """Retrieves agent trace data from observability backends for evaluation.

    Implementations handle authentication, pagination, and conversion from
    provider-native formats to the types the evals system consumes.
    """

    @abstractmethod
    def get_evaluation_data(self, session_id: str) -> TaskOutput:
        """Retrieve all data needed to evaluate a session.

        This is the primary access pattern — given a session ID, fetch all
        traces, extract the agent output and trajectory, and return them
        in a format ready for evaluation.

        Args:
            session_id: The session identifier (maps to Strands session_id)

        Returns:
            TaskOutput with 'output' (final agent response) and
            'trajectory' (Session containing all traces/spans)

        Raises:
            SessionNotFoundError: If no traces found for session_id
            ProviderError: If the provider is unreachable or returns an error
        """
        ...

    def as_task(self) -> Callable[[Case], TaskOutput]:
        """Return a task callable that fetches evaluation data by session_id.

        Returns:
            A callable that takes a single Case and returns the TaskOutput
            for that case's session.
        """
        return lambda case: self.get_evaluation_data(case.session_id)

    def list_sessions(
        self,
        session_filter: SessionFilter | None = None,
    ) -> Iterator[str]:
        """Discover session IDs matching filter criteria.

        Returns session IDs that can be fed to `get_evaluation_data()`. This
        method is intentionally not abstract: providers only override it when
        their backend supports session discovery. The default raises
        `NotImplementedError` with a message pointing at the known-session-id
        access pattern.

        Args:
            session_filter: Optional filter criteria. If None, provider-specific
                defaults apply.

        Yields:
            Session ID strings.

        Raises:
            NotImplementedError: If the provider does not support session discovery.
            ProviderError: If the provider is unreachable or returns an error.
        """
        raise NotImplementedError(
            "this provider does not support session discovery; "
            "use get_evaluation_data() with a known session_id instead"
        )
