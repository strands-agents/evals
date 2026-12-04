"""Trial status from the real exception object."""

from __future__ import annotations

import errno
from collections.abc import Mapping

import botocore.exceptions
from botocore.exceptions import (
    ConnectionClosedError,
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    ReadTimeoutError,
    RefreshWithMFAUnsupportedError,
    ResponseStreamingError,
    SSOError,
    TokenRetrievalError,
)
from strands.types.exceptions import EventLoopException
from urllib3.exceptions import NewConnectionError, ProtocolError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from ...types.optimization import TrialStatus
from ...utils import is_throttling_error


class InfrastructureError(Exception):
    """Raise from a rollout or environment to mark the trial `infrastructure_invalid`.

    The trial is re-run, never scored, e.g. when a sandbox failed to start.
    """


# No connection, or a response that stopped or broke while read. urllib3's own timeouts reach the agent
# unwrapped when a streamed response stalls.
_TRANSPORT_ERRORS = (
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
    ConnectionClosedError,
    Urllib3TimeoutError,
    ProtocolError,
    NewConnectionError,
)

# Credentials that are missing or can't be loaded or refreshed: a credential process that fails, an expired SSO,
# `aws login`, or MFA role session. The environment's, never the agent's.
_CREDENTIAL_ERRORS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    RefreshWithMFAUnsupportedError,
    SSOError,
    # Also what botocore reports when it couldn't open the config file (configparser skips a file it can't read,
    # e.g. out of file descriptors). A misspelled profile is permanent but can't be told apart: it stops the run at
    # the baseline after its re-runs.
    ProfileNotFound,
    # botocore >= 1.41 only: the `aws login` provider's errors.
    *filter(None, [getattr(botocore.exceptions, "LoginError", None)]),
)

# Error codes of expired caller credentials, lowercased: how an expired Bedrock session or a request signed too
# long ago arrives (`requestexpired` is the EC2-style APIs' code).
_EXPIRED_CREDENTIAL_CODES = frozenset({"expiredtokenexception", "expiredtoken", "requestexpired"})

# Out of file descriptors: the process (`EMFILE`) or the whole system (`ENFILE`).
_DESCRIPTOR_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE})

# Error codes of the service's own failures and of expired caller credentials, lowercased; botocore reports them
# in `response["Error"]["Code"]`, also for an error inside a streamed response (`EventStreamError`). A wrong key
# (`UnrecognizedClientException`) or missing model access (`AccessDeniedException`) isn't here: no re-run fixes it.
_SERVICE_ERROR_CODES = (
    frozenset(
        {
            "internalserverexception",
            "serviceunavailableexception",
            "modelstreamerrorexception",
            "modelnotreadyexception",
            "throttlingexception",
        }
    )
    | _EXPIRED_CREDENTIAL_CODES
)

# A model client other than botocore (OpenAI's, Anthropic's, Google's, LiteLLM): an agent of another framework, or a
# Strands model that doesn't map its errors. Judged by HTTP status, the one thing the clients share, so no list per
# provider: a timeout, a conflict, or throttling, besides 5xx (what OpenAI's and Anthropic's clients retry themselves).
_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 429})

# Those clients' lost connections and timeouts carry no status. By the name of the error or one of its bases, since
# the packages are optional: the two names OpenAI's and Anthropic's clients (and LiteLLM) share; httpx's base for a
# timeout, a failed connection, or a dropped stream; and `requests`' and the socket layer's `ConnectionError`. Not
# `TimeoutError`: it is `asyncio.TimeoutError` on 3.11+, a user's own deadline (rule 9).
_TRANSIENT_CLIENT_ERROR_NAMES = frozenset(
    {"APIConnectionError", "APITimeoutError", "TransportError", "ConnectionError"}
)


def is_credential_error(error: BaseException) -> bool:
    """Whether the environment's credentials failed: missing, unloadable, or expired (`_CREDENTIAL_ERRORS`, or a
    `response["Error"]["Code"]` in `_EXPIRED_CREDENTIAL_CODES`).

    Waiting doesn't fix these (a fresh `aws login` or SSO session does), so a model-call retry strategy should
    raise them at once; `classify` still counts them as `INFRASTRUCTURE_INVALID`, since a later re-run of the
    trial may see refreshed credentials.
    """
    cause = _cause(error)
    return isinstance(cause, _CREDENTIAL_ERRORS) or _error_code(cause) in _EXPIRED_CREDENTIAL_CODES


def _cause(error: BaseException) -> BaseException:
    """Follow `EventLoopException.original_exception` to the underlying error."""
    while isinstance(error, EventLoopException) and error.original_exception is not None:
        error = error.original_exception
    return error


def _error_code(error: BaseException) -> str:
    """The botocore error code (`response["Error"]["Code"]`), lowercased; empty when there is none."""
    response = getattr(error, "response", None)
    details = response.get("Error") if isinstance(response, Mapping) else None
    code = details.get("Code") if isinstance(details, Mapping) else None
    return str(code or "").lower()


def _http_status(error: BaseException) -> int | None:
    """The HTTP status of a model client's error, or None when it carries none.

    `status_code` on the error or its response (OpenAI's and Anthropic's clients, LiteLLM, httpx), else a `code` in
    the 400s or 500s (Google's clients).
    """
    candidates = (getattr(error, "status_code", None), getattr(getattr(error, "response", None), "status_code", None))
    status = next((s for s in candidates if isinstance(s, int) and not isinstance(s, bool)), None)
    if status is None:
        code = getattr(error, "code", None)
        status = code if isinstance(code, int) and not isinstance(code, bool) and 400 <= code < 600 else None
    return status


def classify(error: BaseException) -> TrialStatus:
    """`INFRASTRUCTURE_INVALID` or `AGENT_FAILURE`, by these rules, in order.

    1. Unwrap: follow `EventLoopException.original_exception` to the cause.
    2. `InfrastructureError` -> `INFRASTRUCTURE_INVALID`.
    3. `utils.is_throttling_error(cause)` -> `INFRASTRUCTURE_INVALID`.
    4. A transport error -> `INFRASTRUCTURE_INVALID`: botocore `ConnectTimeoutError`, `EndpointConnectionError`,
       `ReadTimeoutError`, `ResponseStreamingError`, `ConnectionClosedError`; urllib3 `TimeoutError`,
       `ProtocolError`, `NewConnectionError`.
    5. A credential error -> `INFRASTRUCTURE_INVALID`: botocore `NoCredentialsError`, `PartialCredentialsError`,
       `CredentialRetrievalError`, `TokenRetrievalError`, `RefreshWithMFAUnsupportedError`, and `SSOError` and
       `LoginError` (botocore >= 1.41) with their subclasses; also `ProfileNotFound`.
    6. An `OSError` whose `errno` is `EMFILE` or `ENFILE` ("Too many open files") -> `INFRASTRUCTURE_INVALID`.
       Any other `OSError` goes on to the next rules.
    7. The service's own failure, or expired credentials, by error code (`response["Error"]["Code"]`,
       lowercased; read with `getattr`, so it also covers botocore `EventStreamError` in a streamed response):
       `internalserverexception`, `serviceunavailableexception`, `modelstreamerrorexception`,
       `modelnotreadyexception`, `throttlingexception`, `expiredtokenexception`, `expiredtoken`,
       `requestexpired` -> `INFRASTRUCTURE_INVALID`. A wrong key (`UnrecognizedClientException`) or missing
       model access (`AccessDeniedException`) is not: no re-run fixes it.
    8. Another model client's error (OpenAI's, Anthropic's, Google's, LiteLLM, httpx) with an HTTP status of 408,
       409, 429, or 500 and up (`status_code` on the error or its `response`, or a 4xx or 5xx `code`) ->
       `INFRASTRUCTURE_INVALID`; so is one with no status whose class, or a base of it, is named `APIConnectionError`,
       `APITimeoutError`, `TransportError` (httpx) or `ConnectionError` (a lost connection or a timeout). Any other
       status (a 400, a 404) is not. `ConnectionError` includes the builtin one and its subclasses
       (`ConnectionRefusedError`, `ConnectionResetError`, `BrokenPipeError`), so a tool that can't reach its own
       server is re-run too, not scored.
    9. Anything else -> `AGENT_FAILURE`, a user's own deadline (`asyncio.TimeoutError`) included, so a
       slow agent never sheds its hard cases by being re-run.

    Only these two come from an exception: `make_task` raises an environment setup error as
    `InfrastructureError` (rule 2) whatever its type, and `TrialRunner` sets `EVALUATOR_INVALID` when every
    evaluator is in `evaluator_errors` or `Experiment` failed on the case after the task returned. Under
    `agent_failure_score="worst"` an infrastructure failure misread as `AGENT_FAILURE` would score the worst
    end instead of being re-run.

    Rules 5 and 6 also cover what models that each build their own `boto3.Session` raise when many trials run at
    once (see `Optimizer`): the trials share one process and one credential source, so running out of file
    descriptors or failing to get credentials says nothing about the candidate.
    """
    cause = _cause(error)
    if isinstance(cause, InfrastructureError) or is_throttling_error(cause):
        return TrialStatus.INFRASTRUCTURE_INVALID
    if isinstance(cause, _TRANSPORT_ERRORS + _CREDENTIAL_ERRORS):
        return TrialStatus.INFRASTRUCTURE_INVALID
    if isinstance(cause, OSError) and cause.errno in _DESCRIPTOR_ERRNOS:
        return TrialStatus.INFRASTRUCTURE_INVALID
    if _error_code(cause) in _SERVICE_ERROR_CODES:
        return TrialStatus.INFRASTRUCTURE_INVALID
    status = _http_status(cause)
    if status is not None:
        transient = status in _TRANSIENT_HTTP_STATUSES or status >= 500
        return TrialStatus.INFRASTRUCTURE_INVALID if transient else TrialStatus.AGENT_FAILURE
    if any(cls.__name__ in _TRANSIENT_CLIENT_ERROR_NAMES for cls in type(cause).__mro__):
        return TrialStatus.INFRASTRUCTURE_INVALID
    return TrialStatus.AGENT_FAILURE
