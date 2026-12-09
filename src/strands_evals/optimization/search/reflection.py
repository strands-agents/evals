"""Reflection: an agent contrasts the parent's train conversations and every measured version, then rewrites texts."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, cast

from botocore.config import Config as BotocoreConfig
from strands import Agent, ModelRetryStrategy, tool
from strands.agent.agent_result import AgentResult
from strands.context_manager import ContextState, Offload
from strands.hooks.events import AfterToolCallEvent
from strands.models.bedrock import BedrockModel
from strands.models.model import CacheConfig, Model
from strands.types.agent import Limits
from strands.types.content import Message
from strands.types.exceptions import MaxTokensReachedException
from strands.types.tools import AgentTool

from ...types.optimization import (
    CANDIDATE_SPAN_KEY,
    CandidateSummary,
    Observation,
    Patch,
    TrialRecord,
    TrialStatus,
    Usage,
    Value,
)
from ...types.trace import (
    AgentInvocationSpan,
    InferenceSpan,
    Session,
    ToolCallContent,
    ToolExecutionSpan,
    ToolResult,
    ToolResultContent,
    _to_aware_utc,
)
from ..declaration.space import ParamKind
from ..execution.status import classify, is_credential_error
from ..prompt_templates.reflection.reflection_v0 import (
    CUT_OFF,
    REFUSED,
    SUBMIT_INSTRUCTIONS,
    TextVariable,
    VersionRow,
    over_limit_message,
    system_prompt,
    task_message,
)
from ..scoring.objectives import AtLeast, AtMost, Maximize, Pareto, WeightedSum
from .proposer import ProposalRequest, Proposer

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "global.anthropic.claude-sonnet-5-5"  # run at temperature 1.0
# The cap on the default `max_tokens`: room for a block's texts in one reply, while Bedrock counts each request's
# `max_tokens` against the account's tokens-per-minute quota.
_MAX_TOKENS = 32_000

# A tool result longer than this is cut, with a note telling the agent to read less at once.
_MAX_TOOL_OUTPUT = 100_000

# What the shell takes from this process's environment: what bash, coreutils, grep and python need to find programs
# and read text in the user's locale. The model is called from this process, so the shell needs no credentials.
_INHERITED_ENV = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_COLLATE",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_MONETARY",
    "LC_NUMERIC",
    "LC_TIME",
)

# On a context window overflow, a tool result keeps this many characters at each end (`_ShortenToolResultsOnOverflow`).
_OVERFLOW_KEPT_CHARS = 200

# Directories where other work on the machine keeps its files: a command that names a path in one of them, outside
# the agent's own folders, is refused.
_PRIVATE_DIRS = ("/tmp", "/private", "/home", "/Users", "/root", "/var", "/mnt", "/opt", "/srv", "/data", "/run/user")
_SEGMENT = r"[^\s'\"|;&<>()`*?\[\]{},]"  # a character a path is read with, up to shell punctuation
_PATH = re.compile(
    # also a path joined to one or more short options (`tar -C/tmp`, `tar -xf/tmp/x`)
    rf"(?:(?<=[\s;|&(])-[A-Za-z]+|(?<![\w.:/~-]))("
    rf"/{_SEGMENT}*"  # absolute
    rf"|~[\w.+-]*(?:/{_SEGMENT}*)?"  # `~` (the shell's HOME, the work folder), `~user`, `~+`, `~-`
    rf"|(?:[\w.-]+/)*\.\.(?![\w.-])(?:/{_SEGMENT}*)?"  # relative, with a `..` segment
    rf")"
)

# A version's results and other values, in its folder of the versions folder; its texts are files beside it.
_VERSION_FILE = "version.md"
# A version's header as the versions folder writes it, a line `# Version N` and the line below it: a submitted text
# carrying it was copied from `version.md`, and is refused.
_VERSION_HEADER = re.compile(r"^# Version \d+(?: \(the baseline\))?[ \t]*\r?\n(?:rank|built from): ", re.M)

# The digest's length limit, about 5k tokens: the agent reads it once instead of opening every trace to learn how
# each one went.
_DIGEST_CHARS = 20_000
_DIGEST_FILE = "DIGEST.md"

# Default retries of a model call on a transient error: 8 tries, waiting 4 s and doubling up to 240 s (about 8
# minutes in all).
_MODEL_ATTEMPTS = 8
_RETRY_DELAY = 4
_MAX_RETRY_DELAY = 240
_CUT_OFF_RETRIES = 2  # replies cut at the output limit sent back per conversation; the next one is raised
_RATIONALE_CHARS = 2_000
_FALLBACK_RATIONALE = "rewritten by Reflection"  # when the agent's first call ends with no text, or at a limit
_VERBATIM_CHARS = 40  # a run this long copied from a shown trial is a leak


class Reflection(Proposer):
    """An agentic, contrastive proposer: complete new text values for its block.

    An agent reads the parent's train conversations (built from `request.trials`: a traces folder with
    `DIGEST.md`; of each case only its input, no expected field or metadata) and every measured version
    (`request.candidates`: a versions folder plus a ranked table, re-ranked by the latest refit on every
    request), then rewrites the block's texts in full. The versions table is its only history; it keeps no
    record of its own attempts. Its tools are a shell confined by a path check to its own folders and a submit
    tool; tool output is cut at 100,000 characters. The shell's environment holds only `PATH`, the locale
    variables (`LANG`, `LC_ALL` and the six POSIX `LC_` categories) and `shell_env`, with `HOME` and `TMPDIR`
    set to its working folder. It is not a sandbox: it has this machine's network, it can read every file and
    process this user can (another process's environment included), and a path built at run time
    (`$(dirname "$HOME")`) passes the path check.

    Which of the parent's train trials went well: each trial gets a reward in [0, 1] from the goal's
    bounded metrics (an `agent_failure` gets 0), and a trial succeeds when reward >= `success_threshold`;
    a case is failing when any of its trials isn't. A metric with no value on a trial (N/A, or its evaluator
    failed) is left out of that trial's reward, not counted as 0. `success_threshold=None` ranks trials by
    objective instead (a median split). A goal with no bounded metric also ranks them: each reward is
    the objectives' mid-ranks in [0, 1], weighted, compared against `success_threshold` (a median split only at
    0.5).

    Each `propose` call (n=1) runs one agent conversation (`concurrent = True`). A model call that fails with an
    error a trial would be re-run for (throttling from any model; with Bedrock, also the service's own errors and a
    lost connection) is tried again in the same conversation with Strands' exponential backoff, up to 8 tries
    (about 8 minutes of waiting between them), each such failure logged as `proposer_retry`. A reply cut at the
    model's output limit is sent back in the same conversation to continue, up to 2 times. Any other error (no
    access to the model, missing credentials, an invalid model id, a rejected request), or one that outlasts those
    retries, is raised at once. Nothing submitted, or every value dropped, returns `[]`. A returned patch's `usage`
    holds its call's model spend, every retry and send-back included; a call that returns nothing after its agent
    ran, whose agent raised, or whose guardrails raise, logs that spend as `proposer_usage` instead (nothing when
    cancelled). The submit tool refuses a name outside the block and an empty file, and tells the agent why.
    Guardrails run in code after the agent returns, including the leakage screen (drop a value that adds a shown
    case's identifier-like name, or a verbatim run of >= 40 characters from a shown trial's input, output, or
    conversation, that the parent's value didn't contain), logged as `screened`; a value they fail to check is
    dropped. A submitted value over its `size_cap` is sent back, in the same conversation, to be shortened, up to
    `over_limit_retries` times; one still over is dropped and the parent's value kept.

    Each proposal (one agent, with its send-backs and its model calls tried again) has a turn limit, `max_turns`
    model turns, and a time limit, `max_seconds` from its agent's first turn. At the turn limit the last allowed
    turn's tool calls still run; at the time limit the agent is cancelled where it is (a model call cut off there
    reports no tokens, and a wait before a model call is tried again ends) and its shell commands are killed.
    Either way nothing more is sent back, what was submitted by then goes through the guardrails as usual, and the
    patch's `state["stopped_by"]` names the limit (`"max_turns"`, `"max_seconds"`, or None).

    Runs on Linux and macOS only (`propose` raises `RuntimeError` on Windows; use WSL or a Linux container there).

    Attributes:
        refused: Every command the shell refused over this instance's calls, oldest first: {"command": its first
            500 characters, "paths": the paths it named}. Each patch's `state` also holds its own call's first 10.
    """

    kinds: ClassVar[frozenset[ParamKind]] = frozenset({"text"})
    concurrent: ClassVar[bool] = True

    def __init__(
        self,
        model: Model | str | None = None,
        *,
        system_prompt: str | None = None,
        success_threshold: float | None = 0.5,
        over_limit_retries: int = 2,
        shell_env: Mapping[str, str] | None = None,
        max_tokens: int | None = None,
        model_attempts: int = _MODEL_ATTEMPTS,
        max_retry_delay: int = _MAX_RETRY_DELAY,
        max_turns: int | None = 100,
        max_seconds: float | None = 3600,
    ):
        """Configure the proposer agent.

        Args:
            model: The proposer's model; None means Claude Sonnet 5.5 on Bedrock
                (`global.anthropic.claude-sonnet-5-5`) at temperature 1.0. For an id Strands has no context window
                for (an inference-profile or provisioned-model ARN, a model newer than the installed Strands), pass
                a `Model` with `context_window_limit` set: else Strands assumes 200,000 tokens and warns on almost
                every model call (its warning is meant to fire once, but each shell command's `subprocess` call
                resets Python's record of warnings already shown).
            system_prompt: Replaces the default prompt; each literal `{work_folder}` in it becomes the agent's
                working folder (the only folder it may write in). The submit instructions are appended either way.
            success_threshold: Reward a trial needs to count as a success; None splits by rank.
            over_limit_retries: How many times a submission with a value over its `size_cap` is sent back to be
                shortened, or a turn that ended with its submission refused is sent back to be fixed; 0 sends
                nothing back and drops a value over its cap at once.
            shell_env: Variables added to the shell's environment, which otherwise holds only `PATH` and the
                locale variables from this process's environment; it may replace those. `HOME` and `TMPDIR` are
                always the working folder, and `OLDPWD` is never set. Copied here: `shell_env=os.environ` gives
                the shell this process's environment as it is now, credentials included. To pass a few through:
                `{k: os.environ[k] for k in ("LD_LIBRARY_PATH",) if k in os.environ}`.
            max_tokens: The most output tokens per reply of the model built from a model id. None: the limit
                Strands knows for the model, capped at 32,000, or no limit sent when Strands knows none. For a
                `Model`, set it on the `Model`.
            model_attempts: Tries per model call on a throttle or another transient error (a service error, a
                timeout, a lost connection). Other errors are raised at once.
            max_retry_delay: The longest wait, in seconds, between those tries; waits double from 4 s.
            max_turns: The most model turns one proposal's agent takes, over its first reply and its send-backs;
                None for no limit.
            max_seconds: The most seconds one proposal's agent runs, from its first turn, over its send-backs and
                the waits before a model call is tried again; None for no limit.

        These five are not in `config()`, so a run may resume with other values.

        Raises:
            TypeError: `model` is not a `Model`, a model id, or None, `system_prompt` is not a string,
                `success_threshold` is not a number or None, `over_limit_retries` is not an integer, `shell_env`
                is not a mapping of strings to strings, `max_tokens` or `max_turns` is not an integer or None,
                `model_attempts` or `max_retry_delay` is not an integer, or `max_seconds` is not a number or None.
            ValueError: `success_threshold` is outside [0, 1], `over_limit_retries` is below 0, a `shell_env` name
                holds `=` or NUL or a value holds NUL, the `PATH` in `shell_env` has no `bash` on it, `max_tokens`
                is below 1, `max_tokens` is given with a `Model`, `model_attempts` is below 1, `max_retry_delay`
                is below 0, `max_turns` is below 1, or `max_seconds` is not a finite number above 0.
        """
        if model is not None and not isinstance(model, (Model, str)):
            raise TypeError(f"Reflection(model=...) takes a Model, a model id, or None, not {model!r}")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError(f"Reflection(system_prompt=...) must be a string, not {system_prompt!r}")
        if success_threshold is not None:
            if not isinstance(success_threshold, (int, float)) or isinstance(success_threshold, bool):
                raise TypeError(
                    f"Reflection(success_threshold=...) must be a number or None, not {success_threshold!r}"
                )
            if not math.isfinite(success_threshold) or not 0 <= success_threshold <= 1:
                raise ValueError(f"Reflection(success_threshold=...) must be in [0, 1], not {success_threshold!r}")
        if not isinstance(over_limit_retries, int) or isinstance(over_limit_retries, bool):
            raise TypeError(f"Reflection(over_limit_retries=...) must be an integer, not {over_limit_retries!r}")
        if over_limit_retries < 0:
            raise ValueError(f"Reflection(over_limit_retries=...) must be 0 or more, not {over_limit_retries!r}")
        if max_tokens is not None:
            if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
                raise TypeError(f"Reflection(max_tokens=...) must be an integer or None, not {max_tokens!r}")
            if max_tokens < 1:
                raise ValueError(f"Reflection(max_tokens=...) must be 1 or more, not {max_tokens!r}")
            if isinstance(model, Model):
                raise ValueError(
                    "Reflection(max_tokens=...) applies to the model built from a model id; a Model keeps its own "
                    "max_tokens: set it on the Model"
                )
        for setting, number, least in (("model_attempts", model_attempts, 1), ("max_retry_delay", max_retry_delay, 0)):
            if not isinstance(number, int) or isinstance(number, bool):
                raise TypeError(f"Reflection({setting}=...) must be an integer, not {number!r}")
            if number < least:
                raise ValueError(f"Reflection({setting}=...) must be {least} or more, not {number!r}")
        if max_turns is not None:
            if not isinstance(max_turns, int) or isinstance(max_turns, bool):
                raise TypeError(f"Reflection(max_turns=...) must be an integer or None, not {max_turns!r}")
            if max_turns < 1:
                raise ValueError(f"Reflection(max_turns=...) must be 1 or more, not {max_turns!r}")
        if max_seconds is not None:
            if not isinstance(max_seconds, (int, float)) or isinstance(max_seconds, bool):
                raise TypeError(f"Reflection(max_seconds=...) must be a number or None, not {max_seconds!r}")
            if not math.isfinite(max_seconds) or max_seconds <= 0:
                raise ValueError(f"Reflection(max_seconds=...) must be a finite number above 0, not {max_seconds!r}")
        # Error messages name a variable, never print a value: values may be secrets.
        if shell_env is not None and not isinstance(shell_env, Mapping):
            raise TypeError(f"Reflection(shell_env=...) must be a mapping or None, not a {type(shell_env).__name__}")
        env = dict(shell_env or {})
        for name, value in env.items():
            if not isinstance(name, str):
                raise TypeError(f"Reflection(shell_env=...) takes string names, not a {type(name).__name__}")
            shown = name.partition("=")[0].partition("\0")[0]  # of a `NAME=value` key, the name only
            if not isinstance(value, str):
                raise TypeError(
                    f"Reflection(shell_env=...) takes string values; {shown!r} maps to a {type(value).__name__}"
                )
            if "=" in name or "\0" in name or "\0" in value:
                raise ValueError(
                    f"Reflection(shell_env=...): {shown!r} can't be passed (a name holds no `=` or NUL, a value no NUL)"
                )
        if "PATH" in env and shutil.which("bash", path=env["PATH"]) is None:
            raise ValueError(
                "Reflection(shell_env=...) has a PATH with no bash on it: the shell runs each command in bash"
            )
        self.model = model
        self.system_prompt = system_prompt
        self.success_threshold = success_threshold
        self.over_limit_retries = over_limit_retries
        self.max_tokens = max_tokens
        self.model_attempts = model_attempts
        self.max_retry_delay = max_retry_delay
        self.max_turns = max_turns
        self.max_seconds = max_seconds
        self.refused: list[dict[str, Any]] = []
        self._shell_env = env
        self._warned = False
        self._warned_max_tokens = False

    async def propose(self, request: ProposalRequest) -> list[Patch]:
        """Up to `request.n` patches, one agent each, one after another (the optimizer calls a concurrent proposer
        with n=1, several at once). Warns once per instance, on the first call, that the shell is not a sandbox.

        Raises:
            RuntimeError: Running on Windows: the agent's shell needs Linux or macOS.
            Exception: The agent's error, whatever it is: one not worth retrying (a wrong model id or no access to
                the model, which proposing nothing would hide), a transient one still failing after 8 tries, or
                `MaxTokensReachedException` after 2 send-backs. Strands wraps an error after the conversation's
                first tool call in `EventLoopException` (the error is its `original_exception`).
        """
        if os.name == "nt":
            raise RuntimeError(
                "Reflection needs Linux or macOS: its agent works through a bash shell whose commands run in their "
                "own process group, which Windows doesn't have (installing Git Bash is not enough). On Windows, run "
                "the optimizer inside WSL or a Linux container, or give the text keys another proposer."
            )
        if not self._warned:
            self._warned = True
            warnings.warn(
                "Reflection runs model-written shell commands on this machine. Their environment holds only PATH, "
                "the locale variables and Reflection(shell_env=...), but they have this machine's network (a cloud "
                "host's metadata service included) and can read every file and process this user can (credential "
                "files and other processes' environments included). Reflection's path check guards a cooperative "
                "model's mistakes and is not a sandbox, and trace text can carry prompt injection. Run the optimizer "
                "in a container or VM without credentials it doesn't need.",
                UserWarning,
                stacklevel=1,  # here: `propose` is a coroutine, so the frame above it is the event loop's
            )
        patches: list[Patch] = []
        for _ in range(request.n):
            try:
                patch = await self._propose_one(request)
            except Exception:
                for built in patches:  # never returned, so no patch carries their spend
                    request.log("proposer_usage", usage=built.usage)
                raise
            if patch is not None:
                patches.append(patch)
        return patches

    async def _propose_one(self, request: ProposalRequest) -> Patch | None:
        """One agent over fresh folders: the evidence, the conversation (with its send-backs), then the guardrails.
        None when there is nothing to learn from, nothing usable was submitted, or every value was dropped.

        The call's three folders (`traces`, `versions`, `work`) are made inside one temp folder of its own, which the
        shell lets the agent name: a model that `cd`s to the folder holding them, or reads `../versions/...` from
        `work`, is not refused. Writing the evidence and the guardrails run in a worker thread, so concurrent calls
        keep streaming; a shell command still running when the call ends (cancelled, or at its time limit) is killed
        before its folders are removed."""
        keys = list(request.keys)
        parent = dict(request.parent.values)
        running: set[subprocess.Popen[bytes]] = set()
        with tempfile.TemporaryDirectory(prefix="reflection_") as root, contextlib.ExitStack() as cleanup:

            def kill_running() -> None:
                for process in list(running):
                    _kill_group(process)

            cleanup.callback(kill_running)
            traces, versions, work = (os.path.join(root, name) for name in ("traces", "versions", "work"))
            for folder in (traces, versions, work):
                os.mkdir(folder)
            evidence = await asyncio.to_thread(_build_evidence, request, self.success_threshold, traces, versions)
            if evidence is None:
                return None
            prompt = (
                system_prompt(work) if self.system_prompt is None else self.system_prompt.replace("{work_folder}", work)
            )
            message = task_message(
                versions=evidence.versions,
                versions_folder=versions,
                goal_metrics=evidence.goal_metrics,
                limits=evidence.limits,
                traces_folder=traces,
                digest_file=evidence.digest_file,
                label_metrics=evidence.label_metrics,
                label_ranked=evidence.label_ranked,
                judged_by_version=evidence.judged_by_version,
                variables=[
                    TextVariable(
                        name=k,
                        value=str(parent.get(k, "")),
                        edit_instructions=request.space.param(k).edit_instructions,
                        size_cap=request.space.param(k).size_cap,
                    )
                    for k in keys
                ],
                work_folder=work,
            )
            caps = {k: request.space.param(k).size_cap for k in keys}
            refused: list[dict[str, Any]] = []
            rejected: list[dict[str, str]] = []
            submitted: dict[str, str] = {}
            deadline = None if self.max_seconds is None else time.monotonic() + self.max_seconds
            retry = _TransientRetry(
                lambda error: request.log("proposer_retry", error_type=type(error).__name__, error=str(error)[:2000]),
                max_attempts=self.model_attempts,
                max_delay=self.max_retry_delay,
            )
            agent = Agent(
                model=self._model(),
                system_prompt=prompt + SUBMIT_INSTRUCTIONS,
                tools=[
                    _confined_shell(
                        work,
                        [traces, versions, work],
                        refused,
                        root,
                        running,
                        shell_env=self._shell_env,
                        deadline=deadline,
                    ),
                    _submit_tool(work, submitted, keys, parent, rejected, caps),
                ],
                # At 85% of the model's context window the messages between the first few and the last ones (the
                # last 4 at least) are elided; the first message, the task, is never removed, nor is a pinned
                # send-back (except by the SDK's last-resort truncation, when even the last messages don't fit).
                # Tool outputs stay whole unless the provider rejects a request as too large, nothing calls a model
                # (so `usage` is the whole spend), and with no archive there is no retrieval tool: the agent rereads a
                # file through its shell.
                context_manager={
                    "strategies": [
                        Offload.truncate("*").when(context_utilization=0.85, preserve_recent=4),
                        _ShortenToolResultsOnOverflow(),
                    ],
                    "archive": False,
                },
                retry_strategy=retry,
                callback_handler=None,
            )
            agent.add_hook(_cap_tool_output, AfterToolCallEvent)
            started = time.monotonic()
            try:
                params, rationale, revised, stopped = await self._converse(
                    agent, message, submitted, caps, rejected, deadline, retry.stop
                )
            except Exception:  # a cancellation (not an `Exception`) propagates with no event
                self.refused.extend(refused)
                # The agent ran, and no patch will carry its spend.
                request.log("proposer_usage", usage=_agent_usage(agent, time.monotonic() - started, self._model_id()))
                raise
            usage = _agent_usage(agent, time.monotonic() - started, self._model_id())
            self.refused.extend(refused)
            if stopped is not None:
                logger.warning("limit=<%s> | reflection agent stopped at its turn or time limit", stopped)
            try:
                updates, dropped, screened = await asyncio.to_thread(_guard, request, params or {}, keys, parent)
            except Exception:
                request.log("proposer_usage", usage=usage)  # as below: the agent ran, and no patch carries its spend
                raise
            for key in screened:
                request.log("screened", key=key, reason=dropped[key])
        if not updates:
            request.log("proposer_usage", usage=usage)  # as above: the agent ran, and no patch carries its spend
            return None
        state = {
            "trials": evidence.trials,
            "versions": len(evidence.versions),
            "revised": revised,
            "dropped": dropped,
            "rejected": [{"name": k, "reason": r[:300]} for reasons in rejected for k, r in reasons.items()][:10],
            "refused": refused[:10],
            "stopped_by": stopped,
            "digest": {
                "sha256": hashlib.sha256(evidence.digest_text.encode()).hexdigest(),
                "chars": len(evidence.digest_text),
                "failing_cases": evidence.failing_cases,
            },
        }
        return Patch(updates=dict[str, Value](updates), rationale=rationale, state=state, usage=usage)

    async def _converse(
        self,
        agent: Agent,
        message: str,
        submitted: dict[str, str],
        caps: Mapping[str, int | None],
        rejected: list[dict[str, str]],
        deadline: float | None,
        on_cancel: Callable[[], None],
    ) -> tuple[dict[str, str] | None, str, list[dict[str, int]], str | None]:
        """Send the task message, then send back, in the same conversation and up to `over_limit_retries` times, a
        submission with values over their `size_cap` (`over_limit_message`) or a turn that ended with nothing
        accepted on a refused submission (`REFUSED`); each new submission replaces the values it gives.

        A reply cut at the model's output limit is answered with `CUT_OFF` in the same conversation (Strands has
        already added the reply, its tool calls replaced by notes), up to `_CUT_OFF_RETRIES` times in all.

        Nothing is sent back, for either reason, once the proposal's turns (`max_turns`) or time (`deadline`, a
        `time.monotonic()`) ran out (`_invoke`, which calls `on_cancel` before it cancels the agent).

        Returns:
            What was submitted (None for nothing), the rationale (the first call's final text, after any cut-off
            send-backs, capped at `_RATIONALE_CHARS`; `_FALLBACK_RATIONALE` when it has none or was stopped at a
            limit), the lengths sent back to be shortened, and the limit that ended the conversation (`"max_turns"`,
            `"max_seconds"`, or None).

        Raises:
            MaxTokensReachedException: A reply was cut at the output limit after `_CUT_OFF_RETRIES` send-backs.
        """
        cut_offs = 0

        async def send(text: str, *, pin: bool = True) -> tuple[AgentResult | None, str | None]:
            nonlocal cut_offs
            while True:
                # A send-back is pinned, so elision keeps it while the agent is still answering it (the SDK strips
                # the metadata before the model call); the task message, the first, is never removed anyway.
                pinned: Message = {
                    "role": "user",
                    "content": [{"text": text}],
                    "metadata": {"custom": {"pinned": True}},
                }
                try:
                    return await _invoke(agent, [pinned] if pin else text, self.max_turns, deadline, on_cancel)
                except MaxTokensReachedException as error:
                    if cut_offs == _CUT_OFF_RETRIES:
                        raise MaxTokensReachedException(
                            f"the agent's reply was cut at the model's output limit {cut_offs + 1} times in one "
                            "conversation; raise it with Reflection(max_tokens=...), or with a Model's own max_tokens"
                        ) from error
                    cut_offs += 1
                    text, pin = CUT_OFF, True

        before = len(rejected)
        result, stopped = await send(message, pin=False)
        reply = "" if stopped is not None else str(result)  # an agent stopped at a limit gave no final reply
        rationale = (reply.strip() or _FALLBACK_RATIONALE)[:_RATIONALE_CHARS]
        params: dict[str, str] | None = dict(submitted) or None
        submitted.clear()
        revised: list[dict[str, int]] = []
        for _ in range(self.over_limit_retries):
            over = {
                k: (len(v), cap) for k, v in (params or {}).items() if (cap := caps.get(k)) is not None and len(v) > cap
            }
            if params and over:
                text = over_limit_message(over)
            elif not params and len(rejected) > before:
                refusal = "Refused, nothing was submitted:\n" + "\n".join(f"{k}: {r}" for k, r in rejected[-1].items())
                text = REFUSED.format(refusal=refusal)
            else:
                break
            stopped = stopped or _limit_reached(agent, self.max_turns, deadline)
            if stopped is not None:  # a send-back is due, but the proposal has no turn or time left for it
                break
            if over:
                revised.append({k: n for k, (n, _) in over.items()})
            before = len(rejected)
            _, stopped = await send(text)
            if submitted:
                params = {**(params or {}), **submitted}
                submitted.clear()
        return params, rationale, revised, stopped

    def _model(self) -> Model:
        """The proposer's model: the given `Model`, else Bedrock at temperature 1.0, streaming, with prompt caching
        (the agent rereads its whole conversation every turn; a cache point covers everything before it, the tool
        definitions included), adaptive retries, and `max_tokens` (see `__init__`)."""
        if isinstance(self.model, Model):
            return self.model
        model = BedrockModel(
            model_id=self.model if isinstance(self.model, str) else _DEFAULT_MODEL_ID,
            temperature=1.0,
            streaming=True,
            cache_config=CacheConfig(strategy="auto"),
            boto_client_config=BotocoreConfig(
                retries={"max_attempts": 3, "mode": "adaptive"}, connect_timeout=256, read_timeout=256
            ),
        )
        known = model.get_config().get("max_tokens")  # the limit Strands knows for the model, or None
        if self.max_tokens is not None:
            # Sent as given even above `known`, since Strands' limits can be behind the model's; Bedrock refuses one
            # above the model's real limit, so the warning names both.
            if known is not None and self.max_tokens > known and not self._warned_max_tokens:
                self._warned_max_tokens = True
                logger.warning(
                    "max_tokens=<%d>, known_limit=<%d>, model_id=<%s> | Reflection's max_tokens is above the output "
                    "limit Strands knows for the model, which Bedrock may refuse",
                    self.max_tokens,
                    known,
                    model.get_config()["model_id"],
                )
            model.update_config(max_tokens=self.max_tokens)
        elif known is not None and known > _MAX_TOKENS:
            model.update_config(max_tokens=_MAX_TOKENS)
        return model

    def _model_id(self) -> str | None:
        return self.config()["model"]

    def observe(self, observation: Observation) -> None:
        """Nothing to keep: the versions table in each request is the history."""

    def config(self) -> dict[str, Any]:
        """Model id, the sha256 of the system prompt (None for the default prompt), `success_threshold`, and
        `over_limit_retries`. `shell_env` is left out (its values may be secrets), so a run may resume with a
        different one; so are `max_tokens`, `model_attempts`, `max_retry_delay`, `max_turns` and `max_seconds`."""
        if isinstance(self.model, str):
            model_id: str | None = self.model
        elif self.model is None:
            model_id = _DEFAULT_MODEL_ID
        else:
            model_id = self.model.get_config().get("model_id")
        prompt = None if self.system_prompt is None else hashlib.sha256(self.system_prompt.encode()).hexdigest()
        return {
            "model": model_id,
            "system_prompt_sha256": prompt,
            "success_threshold": self.success_threshold,
            "over_limit_retries": self.over_limit_retries,
        }


def _limit_reached(agent: Agent, turns: int | None, deadline: float | None) -> str | None:
    """The proposal's limit that leaves `agent` no further turn: `"max_turns"` once it has taken `turns` (model calls,
    counted as event-loop cycles), `"max_seconds"` once `deadline` (`time.monotonic()`) has passed, else None."""
    if turns is not None and agent.event_loop_metrics.cycle_count >= turns:
        return "max_turns"
    if deadline is not None and time.monotonic() >= deadline:
        return "max_seconds"
    return None


async def _invoke(
    agent: Agent,
    prompt: str | list[Message],
    turns: int | None,
    deadline: float | None,
    on_cancel: Callable[[], None],
) -> tuple[AgentResult | None, str | None]:
    """Send `prompt` to `agent` within the proposal's limits: Strands' turn limit for the turns it has left (the last
    turn's tool calls still run), and a task cancelled at `deadline` wherever the agent is, in a model stream that
    never ends, a wait before a model call is tried again, or a running tool.

    The agent runs in a task of its own, so that how it ends once cancelled (a `CancelledError`, or an error a model
    raises instead) never reads as its own failure, and a cancellation of this call always propagates. `on_cancel`
    is called just before the task is cancelled (`_TransientRetry.stop`): an error the model raises then, even one
    worth waiting out at any other time, must end the task, not start another model call that nothing would stop.

    Returns:
        The agent's result (None when a limit was reached before it replied) and the limit that ended it
        (`"max_turns"`, `"max_seconds"`, or None).

    Raises:
        Exception: The agent's own error, before the deadline.
    """
    stopped = _limit_reached(agent, turns, deadline)
    if stopped is not None:
        return None, stopped
    limits: Limits | None = None if turns is None else {"turns": turns - agent.event_loop_metrics.cycle_count}
    task = asyncio.create_task(agent.invoke_async(prompt, limits=limits))
    task.add_done_callback(lambda ended: ended.cancelled() or ended.exception())  # read, so asyncio never logs it
    try:
        done, _ = await asyncio.wait({task}, timeout=None if deadline is None else deadline - time.monotonic())
    finally:
        if not task.done():  # the deadline passed, or this call was cancelled
            on_cancel()
            task.cancel()
            await asyncio.wait({task})
    if not done:
        return None, "max_seconds"
    result = task.result()
    return result, "max_turns" if result.stop_reason == "limit_turns" else None


def _outside(command: str, roots: Sequence[str], cwd: str, home: str | None = None) -> list[str]:
    """The paths `command` names that the agent may not use, sorted: an absolute path (or one under `~`, the shell's
    HOME, which is `cwd`, or under `~user`, that user's home) outside `roots` and `home` in a directory where other
    work keeps its files (`_PRIVATE_DIRS`), and a relative path with a `..` segment (or under `~+` / `~-`, read
    from `cwd`) that doesn't land inside a root.

    A path is inside a root when it is, as written or with symlinks resolved, so a root's real path counts too: on
    macOS a temp folder is `/var/folders/...` while `pwd` in it prints `/private/var/folders/...`.

    `home`, the folder holding the roots, may be named by an absolute path (`cd` to it, then use short names). A
    relative `..` path is resolved from `cwd`, since the text doesn't say where earlier `cd`s left the shell: it must
    land inside a root, never just in `home` (else `..` repeated would climb above it), and in a command that also
    names `home` it is refused (there `..` starts from `home`, not from `cwd`).

    A guard against a cooperative model's mistakes, such as reading or writing a fixed name in a shared `/tmp`; not a
    sandbox: a program can still build a path (`$HOME/..`), and paths elsewhere (`/etc`) are not checked.
    """

    def real(folders: Sequence[str]) -> set[str]:
        return {r.rstrip(os.sep) for f in folders for r in (os.path.normpath(f), os.path.realpath(f))}

    def within(path: str, folders: set[str]) -> bool:
        return any(p == r or p.startswith(r + os.sep) for p in (path, os.path.realpath(path)) for r in folders)

    inside, named = real(roots), real(roots) | real([home] if home else [])
    paths = []  # (token, its path, whether it is a relative `..` path)
    # Read as written and with quotes removed (the shell reads `'a'/..` as one word, but removing the quotes of
    # `'a /'..` splits one), refused when either reading is. A leading `//`, which `normpath` keeps, is made `/`.
    for token in {*_PATH.findall(command), *_PATH.findall(re.sub(r"['\"]", "", command))}:
        base, rest, relative = cwd, token, not token.startswith("/")
        if token.startswith("~"):
            prefix, _, rest = token.partition("/")
            if prefix == "~":
                relative = False  # the shell's HOME is `cwd`
            elif prefix in ("~+", "~-"):
                pass  # the current / previous directory: read from `cwd`, as a `..` path is
            elif (expanded := os.path.expanduser(prefix)) != prefix:
                base, relative = expanded, False  # `~user`: that user's home
            else:
                rest = token  # an unknown user: bash keeps the word as written, a name in `cwd`
        paths.append((token, "/" + os.path.normpath(os.path.join(base, rest)).lstrip("/"), relative))
    names_home = any(not relative and within(path, named) and not within(path, inside) for _, path, relative in paths)
    found = []
    for token, path, relative in paths:
        if relative:
            if names_home or not within(path, inside):
                found.append(token)
        elif not within(path, named) and any(path == d or path.startswith(d + "/") for d in _PRIVATE_DIRS):
            found.append(token)
    return sorted(set(found))


def _confined_shell(
    work: str,
    roots: Sequence[str],
    refused: list[dict[str, Any]],
    home: str | None = None,
    running: set[subprocess.Popen[bytes]] | None = None,
    *,
    shell_env: Mapping[str, str] | None = None,
    deadline: float | None = None,
) -> AgentTool:
    """A shell tool that runs each command with `bash -c` in `work` (also `HOME` and `TMPDIR`) and no standard input,
    and refuses a command naming a path outside `roots` and `home` (`_outside`), appending it to `refused`. Its
    environment, read when the tool is built, is `_INHERITED_ENV` from this process's environment, then
    `shell_env`, then `HOME` and `TMPDIR`, with no `OLDPWD`: `_outside` reads `~` as `work` and resolves `~-` from
    it, while bash expands them to `HOME` and to an inherited `OLDPWD`.

    Each command runs in its own process group, killed when `bash` exits or its timeout passes, so a process it left
    in the background neither holds the call open until the timeout nor outlives it; `bash` is reaped only after, so
    its process id (the group's) can't be reused first. While it runs it is in `running`, for the caller to kill when
    the call ends early (cancelled, or at its time limit); with a `deadline` (`time.monotonic()`), a command's timeout
    is also cut to the seconds left before it, rounded up (at least 1). Output that isn't valid UTF-8 (a `head -c`
    cutting a character) is decoded with replacement characters."""
    env = {name: os.environ[name] for name in _INHERITED_ENV if name in os.environ}
    env.update(shell_env or {})
    env.pop("OLDPWD", None)
    env.update(HOME=work, TMPDIR=work)

    @tool
    def shell(command: str, timeout: int = 300) -> str:
        """Run a bash command in your working folder and return its output (stdout, stderr and the exit code).
        Read only your trajectory folder and the other folders you were given, and write only in your working
        folder (also HOME and TMPDIR): other work on this machine is not yours to read.

        Args:
            command: The bash command to run.
            timeout: Seconds before the command is stopped, from 1 to 3600.
        """
        named = _outside(command, roots, work, home)
        if named:
            refused.append({"command": command[:500], "paths": named})
            shared = (
                f" Their shared folder, {home}, may be named by its absolute path, never reached by `..`."
                if home
                else ""
            )
            return (
                f"Refused: {', '.join(named)} is outside your folders ({', '.join(roots)}). Read only those "
                f"folders and write only in your working folder, {work}.{shared}"
            )
        timeout = min(max(timeout, 1), 3600)
        if deadline is not None:  # never past it, even for a command that starts as the agent is stopped
            timeout = min(timeout, max(math.ceil(deadline - time.monotonic()), 1))
        # Files, not pipes: a background process holding a pipe open would keep the call waiting until it exits.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            process = subprocess.Popen(
                ["bash", "-c", command],
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            if running is not None:
                running.add(process)
            try:
                stopped = not _wait_unreaped(process.pid, timeout)
            finally:
                _kill_group(process)
                code = process.wait()
                if running is not None:
                    running.discard(process)
            out.seek(0)
            err.seek(0)
            stdout = out.read().decode("utf-8", errors="replace")
            stderr = err.read().decode("utf-8", errors="replace")
        tail = f"\n[stderr]\n{stderr}" if stderr else ""
        if stopped:
            return f"{stdout}{tail}\n[stopped after {timeout} seconds: the command and what it started were killed]"
        return f"{stdout}{tail}\n[exit code {code}]"

    return shell


def _wait_unreaped(pid: int, timeout: float) -> bool:
    """Wait up to `timeout` seconds for process `pid` to exit, without reaping it; True when it exited.

    `os.waitid` with `WNOWAIT` where Python has it (Linux; macOS from Python 3.13), else a kqueue exit event
    (macOS on Python 3.10-3.12), which fires at once for a process that already exited.
    """
    if hasattr(os, "waitid"):
        deadline = time.monotonic() + timeout
        while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True
    queue = select.kqueue()
    try:
        exited = select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT)
        return bool(queue.control([exited], 1, timeout))
    finally:
        queue.close()


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """Kill the process group a shell command runs in (its id is `bash`'s); nothing if it already exited."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        pass


def _submit_tool(
    work: str,
    submitted: dict[str, str],
    keys: Sequence[str],
    parent: Mapping[str, Any],
    rejected: list[dict[str, str]],
    caps: Mapping[str, int | None] | None = None,
) -> AgentTool:
    """A tool that reads each submitted value from a file in `work` (real path checked) into `submitted`, replacing
    only the values it names (an earlier submission's others are kept); all or nothing: one name outside `keys`, one
    bad file, one empty value, or one value carrying a version's header (`_VERSION_HEADER`), and nothing from this
    submission is taken. Names are checked first, so a wrong name is refused even when its file can't be read, and the
    parameters are listed once after the reasons. A
    value is empty when nothing is left after stripping, unless that leaves the parent's value as it was (a blank
    parent). Each submission refused for a name, an empty value, or a version's header is appended to
    `rejected` (value name -> why); a bad file, or an empty `file_path_dict`, is only reported to the agent, which is
    told why either way.

    Each value is stripped (a shell's `echo` and heredocs add a newline the agent didn't mean), then given the leading
    and trailing whitespace of the parent's value under that key, so a file's final newline survives: an unchanged
    rewrite equals the parent's value, and the diff doesn't show a changed first or last line. The whitespace is
    restored only when the value still fits its `size_cap` (`caps`), so it never pushes a value over.
    """
    names = ", ".join(f"`{key}`" for key in keys)

    def refuse(reasons: dict[str, str], note: str = "") -> str:
        """The refusal, `reasons` recorded; `note` is said once after them, to the agent only (`_converse` rebuilds a
        send-back from `rejected`, so each reason stands on its own)."""
        rejected.append(reasons)
        return "Refused, nothing was submitted:\n" + "\n".join(f"{k}: {r}" for k, r in reasons.items()) + note

    @tool
    def submit_optimized_params(file_path_dict: dict[str, str]) -> str:
        """Submit optimized parameters by providing a mapping of param names to file paths.

        Each file should contain ONLY the parameter value as plain text.

        Args:
            file_path_dict: Dict mapping parameter names to file paths.
                e.g., {"system_prompt": "<working folder>/system_prompt.txt"}
        """
        if not file_path_dict:
            return (
                "Errors:\nfile_path_dict is empty, so nothing was submitted. Name each value to change, mapped to its "
                f"file in your working folder (the parameters are {names}); to change nothing, don't submit."
            )
        unknown = [key for key in file_path_dict if key not in keys]
        if unknown:
            # One short reason per name, the list once: the message would otherwise grow as unknown names x keys.
            reason = (
                "not one of the parameters to rewrite. Submit each value under its exact name, as your task message "
                "gives it, and leave any other name out"
            )
            return refuse(dict.fromkeys(unknown, reason), note=f"\nThe parameters are {names}.")
        values = {}
        errors = []
        for key, path in file_path_dict.items():
            full = os.path.realpath(os.path.join(work, path))
            if not full.startswith(os.path.realpath(work) + os.sep):
                errors.append(f"{key}: {path} is not in your working folder; write it in {work} and submit that")
                continue
            try:
                with open(full, encoding="utf-8") as f:
                    value = f.read().strip()
                held = parent.get(key)
                restored = value
                if isinstance(held, str) and held.strip():
                    restored = held[: len(held) - len(held.lstrip())] + value + held[len(held.rstrip()) :]
                elif isinstance(held, str):
                    restored = value + held  # a parent of whitespace alone: kept after the new text
                cap = (caps or {}).get(key)
                values[key] = restored if cap is None or len(restored) <= cap else value
            except FileNotFoundError:
                errors.append(f"{key}: file not found: {full}")
            except Exception as e:
                errors.append(f"{key}: error reading {full}: {e}")
        if errors:
            return "Errors:\n" + "\n".join(errors)
        reasons = {}
        for key, value in values.items():
            found = _VERSION_HEADER.search(value)
            if not value.strip() and value != parent.get(key):
                reasons[key] = (
                    "the file is empty or holds only whitespace. Write the complete new value to it and submit again, "
                    "or leave this name out to keep the current value"
                )
            elif found is not None:
                first = found.group(0).splitlines()[0].strip()
                reasons[key] = (
                    f"it holds a version's header from the versions folder (`{first}` and the results below it), "
                    f"which is not part of the text. Write the text alone to the file (a version's text is alone in "
                    f"its `.txt` file, never in {_VERSION_FILE}) and submit it again"
                )
        if reasons:
            return refuse(reasons)
        submitted.update(values)
        summary = ", ".join(f"{k} ({len(v)} chars)" for k, v in values.items())
        return f"Parameters submitted successfully: {summary}"

    return submit_optimized_params


def _cap_tool_output(event: AfterToolCallEvent) -> None:
    """Cut each text item of a tool result to `_MAX_TOOL_OUTPUT` characters, telling the agent to read less."""
    result = event.result
    if not result or "content" not in result:
        return
    for item in result["content"]:
        if isinstance(item, dict) and "text" in item and len(item["text"]) > _MAX_TOOL_OUTPUT:
            text = item["text"]
            item["text"] = (
                f"{text[:_MAX_TOOL_OUTPUT]}\n\n"
                f"[TRUNCATED: Output exceeded {_MAX_TOOL_OUTPUT} characters. Original length: {len(text)} "
                f"characters. Use targeted commands (grep, head, tail) to extract specific content.]"
            )
            logger.warning("original=<%d>, limit=<%d> | truncated tool output", len(text), _MAX_TOOL_OUTPUT)


class _ShortenToolResultsOnOverflow:
    """Only when the provider rejects a request as too large: cut the tool results of the oldest message with any
    over `4 * _OVERFLOW_KEPT_CHARS` characters to their first and last `_OVERFLOW_KEPT_CHARS`, one message per retry.
    A cut result is shorter than that threshold, so it is never cut again.

    The context manager's own strategies remove whole messages and always keep the newest, so a turn whose tool
    results alone overflow the window (several large reads at once) could never be sent. This runs after the
    elision, in the same pass, so a rejected request also costs the oldest kept result even when the elision alone
    would have made it fit. A request is rejected when the newest messages alone exceed the window, when Strands'
    estimate of its size undercounts, or when the model's real window is smaller than Strands believes.
    """

    name = "reflection:shorten-tool-results-on-overflow"

    async def apply(self, context: ContextState) -> bool:
        if not context.overflow:
            return False
        for message in context.messages:
            cut = False
            # Text items only: both of Reflection's tools return strings.
            for block in message["content"]:
                for item in block.get("toolResult", {}).get("content", []):
                    text = item.get("text")
                    if text and len(text) > 4 * _OVERFLOW_KEPT_CHARS:
                        removed = len(text) - 2 * _OVERFLOW_KEPT_CHARS
                        item["text"] = (
                            f"{text[:_OVERFLOW_KEPT_CHARS]}\n\n... [cut: {removed} characters removed because the "
                            f"context window was full; re-read the part you need with grep, head or tail] ...\n\n"
                            f"{text[-_OVERFLOW_KEPT_CHARS:]}"
                        )
                        cut = True
            if cut:
                return True
        return False


@dataclass(frozen=True)
class _Evidence:
    """What the evidence folders hold, as the task message needs it.

    Attributes:
        versions: The versions table's rows, in `request.candidates` order.
        goal_metrics: The table's metric columns: every goal metric.
        limits: The constraints, as written.
        digest_file: The digest's path in the traces folder.
        digest_text: The digest's text.
        label_metrics: The metrics a trial's reward comes from.
        label_ranked: Whether the reward is a rank among the parent's trials.
        judged_by_version: Goal metrics left out of the reward, judged on whole versions.
        trials: How many trace files were written.
        failing_cases: How many cases the digest lists as not succeeding.
    """

    versions: list[VersionRow]
    goal_metrics: list[str]
    limits: list[str]
    digest_file: str
    digest_text: str
    label_metrics: list[str]
    label_ranked: bool
    judged_by_version: list[str]
    trials: int
    failing_cases: int


def _build_evidence(
    request: ProposalRequest, success_threshold: float | None, traces_folder: str, versions_folder: str
) -> _Evidence | None:
    """Write the parent's train trials (one file each, plus `DIGEST.md`) into `traces_folder` and every measured
    version into `versions_folder`; None when the parent has no trial to learn from (none completed or failed).

    Train data only: each trace holds the case's input from `request.inputs`, never its expected output,
    trajectory, interactions, environment state, assertion, or metadata.
    """
    rewards, label_metrics, label_ranked = _rewards(request, success_threshold)
    if not rewards:
        return None
    rows = _write_traces(traces_folder, request, rewards)
    digest_file = os.path.join(traces_folder, _DIGEST_FILE)
    threshold = 0.5 if success_threshold is None else success_threshold
    text = _digest_text(rows, threshold, _DIGEST_CHARS)
    with open(digest_file, "w", encoding="utf-8") as f:
        f.write(text)
    goal = list(request.criteria.goal_metrics)
    return _Evidence(
        versions=_write_versions(versions_folder, request, goal),
        goal_metrics=goal,
        limits=[str(c) for c in request.criteria.constraints],
        digest_file=digest_file,
        digest_text=text,
        label_metrics=label_metrics,
        label_ranked=label_ranked,
        judged_by_version=[m for m in goal if m not in label_metrics],
        trials=len(rewards),
        failing_cases=len({r["case"] for r in rows if r["reward"] < threshold}),
    )


def _rewards(
    request: ProposalRequest, success_threshold: float | None
) -> tuple[list[tuple[TrialRecord, float, dict[str, Any]]], list[str], bool]:
    """One reward in [0, 1] per parent train trial that completed or failed (0 when the agent failed), each with
    what its trace lists; and the metrics the rewards come from, and whether they are ranks.

    With a `success_threshold`: from the goal's bounded metrics (each scaled by its range and oriented so higher is
    better: the objectives', then the constraints'), combined with the objectives' weights when they are exactly the
    objectives' metrics, else their mean. A metric with no range, such as tokens, would rank a trial only against the
    parent's other trials, so it is judged on whole versions instead. With no bounded goal metric, each objective's
    mid-rank among the parent's trials, combined with the objectives' weights. A part with no value on a trial (N/A,
    or its evaluator failed) is left out and the others' weights rescaled; a trial with no part known gets 0. With
    `success_threshold=None`: each trial's mid-rank by its objective among the parent's trials.
    """
    criteria = request.criteria
    registry = criteria.registry
    objective = criteria.objective
    objectives = list(objective.objectives) if isinstance(objective, (WeightedSum, Pareto)) else [objective]

    def bounded(metric: str) -> bool:
        low, high = registry.range(metric)
        return low is not None and high is not None and high > low

    goal: dict[str, bool] = {}  # bounded goal metric -> whether higher is better
    for o in objectives:
        if bounded(o.metric):
            goal.setdefault(o.metric, isinstance(o, Maximize))
    for c in criteria.constraints:
        if bounded(c.metric):
            goal.setdefault(c.metric, isinstance(c, AtLeast))
    trials = [
        t
        for t in request.trials
        if t.split == "train" and t.status in (TrialStatus.COMPLETED, TrialStatus.AGENT_FAILURE)
    ]
    runs = request.scores.metrics_by_run

    def value(trial: TrialRecord, metric: str) -> float | None:
        """The trial's value of `metric`; None when it has none, or a non-finite one (scoring takes those out)."""
        values = runs.get(trial.case_name, {}).get(metric)
        v = values[trial.run_index] if values is not None and trial.run_index < len(values) else None
        return v if v is not None and math.isfinite(v) else None

    def unit(trial: TrialRecord, metric: str, maximize: bool) -> float | None:
        v = value(trial, metric)
        if v is None:
            return None
        low, high = registry.range(metric)
        assert low is not None and high is not None
        s = min(max((v - low) / (high - low), 0.0), 1.0)  # scoring takes out-of-range values out too
        return s if maximize else 1.0 - s

    def mid_ranks(values: list[float | None], maximize: bool) -> list[float | None]:
        known = [v for v in values if v is not None]
        out: list[float | None] = []
        for v in values:
            if v is None:
                out.append(None)
            elif len(known) < 2 or len(set(known)) == 1:
                out.append(0.5)
            else:
                better = sum(1 for w in known if (w < v if maximize else w > v))
                equal = sum(1 for w in known if w == v) - 1
                out.append((better + 0.5 * equal) / (len(known) - 1))
        return out

    if success_threshold is None:
        label, ranked = [o.metric for o in objectives], True
        by_run = request.scores.objective_by_run
        values = [
            v if v is not None and math.isfinite(v) else None
            for t in trials
            for v in [
                by_run.get(t.case_name, [])[t.run_index] if t.run_index < len(by_run.get(t.case_name, [])) else None
            ]
        ]
        scores = [0.0 if r is None else r for r in mid_ranks(values, True)]
    else:
        label, ranked = (list(goal), False) if goal else ([o.metric for o in objectives], True)
        columns = []
        for o in objectives:
            maximize = isinstance(o, Maximize)
            if bounded(o.metric):
                columns.append([unit(t, o.metric, maximize) for t in trials])
            else:
                columns.append(mid_ranks([value(t, o.metric) for t in trials], maximize))
        combined = all(bounded(o.metric) for o in objectives) and set(goal) == {o.metric for o in objectives}
        weights = [o.weight if len(objectives) > 1 else 1.0 for o in objectives]
        scores = []
        for i, t in enumerate(trials):
            if combined or not goal:
                known = [(w, x) for w, col in zip(weights, columns, strict=True) if (x := col[i]) is not None]
                scores.append(sum(w * x for w, x in known) / sum(w for w, _ in known) if known else 0.0)
            else:
                units = [u for m, maximize in goal.items() if (u := unit(t, m, maximize)) is not None]
                scores.append(sum(units) / len(units) if units else 0.0)
    out = []
    for t, score in zip(trials, scores, strict=True):
        broken = {}
        for c in criteria.constraints:
            v = value(t, c.metric)
            excess = None if v is None else (v - c.bound if isinstance(c, AtMost) else c.bound - v)
            if excess is not None and excess > 0:
                broken[str(c)] = excess
        failed = t.status is TrialStatus.AGENT_FAILURE
        metrics = {
            m: v
            for m, vs in runs.get(t.case_name, {}).items()
            if (not failed or registry.is_usage(m) or registry.is_derived(m)) and (v := value(t, m)) is not None
        }
        metadata = {
            "status": t.status.value,
            "error": t.error,
            "metrics": metrics,
            "reasons": {} if failed else {name: e.reason for name, e in t.evaluations.items()},
            "objectives": {o.metric: value(t, o.metric) for o in objectives},
            "constraints_broken": broken,
        }
        out.append((t, 0.0 if failed else score, metadata))
    return out, label, ranked


def _write_traces(
    folder: str, request: ProposalRequest, rewards: Sequence[tuple[TrialRecord, float, dict[str, Any]]]
) -> list[dict[str, Any]]:
    """One JSON file per trial (`rollout_0000.json`, ...): its reward, how it ended (`output`), its messages once
    (`response.messages`), and its task (case name, repetition counted from 1, and input: no expected field or
    metadata). Returns each trial's row for the digest."""
    rows = []
    for i, (trial, reward, metadata) in enumerate(rewards):
        messages = _messages(trial.trajectory)
        name = f"rollout_{i:04d}"
        data = {
            "reward": reward,
            "output": trial.output,
            "response": {"messages": messages, "eval_result": {"reward": reward}},
            "eval_result": {"reward": reward},
            "task_id": name,
            "task": {
                "name": trial.case_name,
                "repetition": trial.run_index + 1,
                "input": request.inputs.get(trial.case_name),
            },
            "metrics": {"reward": reward, "metadata": metadata},
        }
        with open(os.path.join(folder, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        calls = sum(
            1
            for m in messages
            if isinstance(m, dict)
            for b in (m.get("content") or [])
            if isinstance(b, dict) and "toolUse" in b
        )
        rows.append(
            {
                "file": f"{name}.json",
                "case": trial.case_name,
                "repetition": trial.run_index + 1,
                "reward": float(reward),
                "status": metadata["status"],
                "error": metadata["error"],
                "reasons": {k: v for k, v in metadata["reasons"].items() if v},
                "objectives": {k: v for k, v in metadata["objectives"].items() if v is not None},
                "ended": trial.output,
                "messages": len(messages),
                "calls": calls,
            }
        )
    return rows


def _messages(trajectory: Any) -> list[Any]:
    """The trial's conversation as Strands messages (`{"role", "content": [{"text"} | {"toolUse"} | {"toolResult"}]}`):
    for each agent invocation in the trial, in the order they started, the messages of its last model call (what it
    sent, then what it answered), then the results of the tool calls that answer makes, when the agent ran them but
    made no further model call (a harness that stops the agent once the task is done). A trajectory that isn't a
    `Session` (a rollout's own list) is kept as is. Spans marked as not the candidate's (`CANDIDATE_SPAN_KEY` False:
    a simulated user, an agent the benchmark built) are left out. A `Session` with no marks (a `build_task` task, a
    factory that built something it couldn't tag, a record saved before the marks) is read whole.

    A model call or tool call belongs to the agent invocation its parent spans lead to; when they lead to none, to
    the innermost invocation whose time contains it; calls under no invocation form one conversation, placed first.
    An invocation whose conversation is the start of a later one's (the same agent invoked again, its history
    carried over) is left out, so a multi-turn rollout's messages appear once. That is decided on the model calls'
    messages alone, before the trailing results are added: a result read from a tool span can differ from the copy
    the next model call was sent (a status or content the mapper reads differently, a hook that rewrote it), so the
    two would never match.

    Messages are read by `role`, never by class: a reloaded assistant message can come back as a `UserMessage` with
    role "assistant".
    """
    if not isinstance(trajectory, Session):
        return list(trajectory) if isinstance(trajectory, list) else []
    conversations: list[list[dict[str, Any]]] = []
    trailing: list[list[dict[str, Any]]] = []  # each conversation's trailing results, kept apart for the dedupe
    for trace in trajectory.traces:
        spans = [s for s in trace.spans if (s.metadata or {}).get(CANDIDATE_SPAN_KEY) is not False]
        agents = sorted(
            (s for s in spans if isinstance(s, AgentInvocationSpan)),
            key=lambda s: _to_aware_utc(s.span_info.start_time),
        )
        index = {id(a): i for i, a in enumerate(agents)}
        by_id = {s.span_info.span_id: s for s in spans if s.span_info.span_id}
        last: dict[int, InferenceSpan] = {}  # agent's index -> its last model call
        tools: dict[int, list[ToolExecutionSpan]] = {}  # agent's index -> its tool calls
        for span in spans:
            if not isinstance(span, (InferenceSpan, ToolExecutionSpan)):
                continue
            owner, current, seen = None, cast(Any, span), set()
            while (parent := current.span_info.parent_span_id) in by_id and parent not in seen:
                seen.add(parent)
                current = by_id[parent]
                if isinstance(current, AgentInvocationSpan):
                    owner = index[id(current)]
                    break
            if owner is None:
                inside = [
                    i
                    for i, a in enumerate(agents)
                    if _to_aware_utc(a.span_info.start_time) <= _to_aware_utc(span.span_info.start_time)
                    and _to_aware_utc(span.span_info.end_time) <= _to_aware_utc(a.span_info.end_time)
                ]
                # The innermost.
                owner = max(inside, key=lambda i: _to_aware_utc(agents[i].span_info.start_time)) if inside else -1
            if isinstance(span, ToolExecutionSpan):
                tools.setdefault(owner, []).append(span)
                continue
            held = last.get(owner)
            if held is None or _to_aware_utc(span.span_info.end_time) >= _to_aware_utc(held.span_info.end_time):
                last[owner] = span
        for owner in sorted(
            last, key=lambda i: (i >= 0, _to_aware_utc(agents[i].span_info.start_time) if i >= 0 else None)
        ):
            conversation = []
            for message in last[owner].messages:
                content: list[dict[str, Any]] = []
                for item in message.content:
                    if isinstance(item, ToolCallContent):
                        content.append(
                            {"toolUse": {"toolUseId": item.tool_call_id, "name": item.name, "input": item.arguments}}
                        )
                    elif isinstance(item, ToolResultContent):
                        content.append(_tool_result_block(item))
                    else:
                        content.append({"text": item.text})
                role = getattr(message.role, "value", message.role)
                conversation.append({"role": role, "content": content})
            conversations.append(conversation)
            trailing.append(_trailing_results(conversation, tools.get(owner, [])))
    return [
        message
        for i, conversation in enumerate(conversations)
        if not any(later[: len(conversation)] == conversation for later in conversations[i + 1 :])
        for message in conversation + trailing[i]
    ]


def _tool_result_block(result: ToolResult) -> dict[str, Any]:
    """A tool's result as a Strands `toolResult` block, for a result read from a model call's input or from the tool's
    own span."""
    return {
        "toolResult": {
            "toolUseId": result.tool_call_id,
            "status": "error" if result.error else "success",
            "content": [{"text": result.content}],
        }
    }


def _trailing_results(conversation: list[dict[str, Any]], tools: Sequence[ToolExecutionSpan]) -> list[dict[str, Any]]:
    """The results of the tool calls `conversation`'s last message makes, read from the agent's tool spans `tools`,
    as the one user message Strands would have sent next; [] when it makes none, or none was run.

    No model call holds them: the agent made no further call after running the tools (a benchmark's harness that
    stops it once the task is done), so a won game's trace would end on the move that won it, without the result.
    Matched by tool call id, in the order the calls are made. A tool span with no text and no error is left out: an
    interrupted tool (`tool_context.interrupt`, `handoff_to_user`) ends its span with no result, which the mapper
    reads as an empty success; a tool that returned "" is left out with it. The text is the tool's own result, which
    may differ from what the model would have been sent: a hook such as `ContextOffloader` can rewrite it, and the
    span keeps the original; under the default conventions the mapper keeps one block of a span's output.
    """
    if not conversation or conversation[-1]["role"] != "assistant":
        return []
    pending = [b["toolUse"]["toolUseId"] for b in conversation[-1]["content"] if b.get("toolUse", {}).get("toolUseId")]
    results = {s.tool_call.tool_call_id: s.tool_result for s in tools if s.tool_result.content or s.tool_result.error}
    content = [_tool_result_block(results[call_id]) for call_id in pending if call_id in results]
    return [{"role": "user", "content": content}] if content else []


def _short(text: Any, limit: int) -> str:
    """`text` on one line, cut to `limit` characters."""
    flat = " ".join(str(text).split()) if text is not None else ""
    return flat if len(flat) <= limit else flat[: max(0, limit - 3)] + "..."


def _digest_number(x: Any) -> str:
    if isinstance(x, (int, float)) and abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def _trial_line(r: dict[str, Any], cap: int) -> str:
    parts = [f"{r['file']}: reward {r['reward']:.3g}"]
    if r["status"] and r["status"] != "completed":
        parts[0] += f" ({r['status']}{': ' + _short(r['error'], cap) if r['error'] else ''})"
    if r["ended"] is not None:
        parts.append(f"ended: {_short(r['ended'], cap)}")
    if r["reasons"]:
        parts.append("reasons: " + "; ".join(f"{k}: {_short(v, cap)}" for k, v in sorted(r["reasons"].items())))
    others = {k: v for k, v in r["objectives"].items() if not isinstance(v, float) or not 0 <= v <= 1}
    if others:
        parts.append(", ".join(f"{k} {_digest_number(v)}" for k, v in others.items()))
    parts.append(f"{r['messages']} messages, {r['calls']} tool calls")
    return "- " + "; ".join(parts)


def _digest_text(rows: Sequence[dict[str, Any]], threshold: float, limit: int) -> str:
    """The digest of every trace: a header, then every case with a conversation whose reward is below `threshold`
    (each of its conversations: its file, reward, how it ended, the evaluators' reasons, its size; in the short
    form, one line per case naming only its failing files), then the cases where every conversation succeeded. Its
    fields are cut until it fits in `limit` characters; every case that did not succeed is always named (when even their
    names do not fit, the digest says how many lines are left out)."""
    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)
    failing = sorted(
        (c for c, rs in by_case.items() if any(r["reward"] < threshold for r in rs)),
        key=lambda c: (-sum(r["reward"] < threshold for r in by_case[c]), c),
    )
    passing = sorted(c for c in by_case if c not in failing)
    bad = sum(r["reward"] < threshold for r in rows)
    head = [
        f"# Digest: the current version's {len(rows)} conversations, {len(by_case)} cases",
        "",
        f"{bad} conversations did not succeed (reward below {threshold:g}), in {len(failing)} cases; "
        f"every case where every conversation succeeded: {len(passing)}. Each conversation is a file in this folder: "
        "its messages in `response.messages`, its `reward`, `output` (how it ended) and `metrics`.",
        "",
    ]

    def build(cap: int, detailed: bool) -> str:
        out = list(head)
        out.append(f"## Every case with a conversation that did not succeed ({len(failing)})")
        for c in failing:
            rs = by_case[c]
            ok = sum(r["reward"] >= threshold for r in rs)
            if detailed:
                out.append(f"### {c}: {ok} of {len(rs)} succeeded")
                out += [_trial_line(r, cap) for r in sorted(rs, key=lambda r: (r["reward"], r["file"]))]
            else:
                worst = min(rs, key=lambda r: r["reward"])
                ended = f"; ended: {_short(worst['ended'], cap)}" if worst["ended"] is not None else ""
                files = ", ".join(r["file"] for r in rs if r["reward"] < threshold)
                out.append(f"- {c}: {ok} of {len(rs)} succeeded ({files}){ended}")
        out += ["", f"## Cases where every conversation succeeded ({len(passing)})"]
        out.append(", ".join(f"{c} ({len(by_case[c])}/{len(by_case[c])})" for c in passing) or "(none)")
        return "\n".join(out) + "\n"

    for detailed in (True, False):
        for cap in (300, 150, 75, 40):
            text = build(cap, detailed)
            if len(text) <= limit:
                return text
    lines, kept = text.splitlines(), list[str]()
    for line in lines:  # still over: keep what fits, and say what was left out
        if sum(len(x) + 1 for x in kept) + len(line) + 1 > limit - 120:
            break
        kept.append(line)
    left = len(lines) - len(kept)
    note = f"({left} more lines left out at the digest's limit of {limit:,} characters: see the files)"
    return "\n".join(kept) + f"\n\n{note}\n"


def _write_versions(folder: str, request: ProposalRequest, goal_metrics: Sequence[str]) -> list[VersionRow]:
    """One folder per measured version, in `request.candidates` order, named by its rank (`rank-001-version-26`,
    `unranked-version-5`): `version.md` holds its results (each goal metric as `_shown`, and whether it meets
    the limits as the ranking assessed it) and other values, and each of the block's texts is a file of its own
    (`_text_files`) holding the text alone, so a copy of a version's text is the text and nothing else. Returns the
    versions table's rows."""
    keys = list(request.keys)
    by_id = {c.candidate_id: c for c in request.candidates}
    rows = []
    files = _text_files(keys)
    for c in request.candidates:
        parent = by_id.get(c.parent_id) if c.parent_id is not None else None
        changed = [k for k in keys if parent is not None and c.values.get(k) != parent.values.get(k)]
        if parent is not None and any(c.values.get(k) != parent.values.get(k) for k in set(c.values) - set(keys)):
            changed.append("other values")
        row = VersionRow(
            rank=c.rank,
            number=c.number,
            built_from=None if parent is None else parent.number,
            is_current=c.candidate_id == request.parent.id,
            is_baseline=c.parent_id is None,
            changed=changed,
            cells=[_shown(c, m) for m in goal_metrics],
            meets_limits=c.is_feasible if request.criteria.constraints else None,
            conversations=c.trial_count - c.failures,
        )
        rows.append(row)
        rank = f"rank-{c.rank:03d}" if c.rank is not None else "unranked"
        path = os.path.join(folder, f"{rank}-version-{c.number}")
        os.makedirs(path)
        lines = [f"# Version {c.number}" + (" (the baseline)" if row.is_baseline else "")]
        lines.append(f"rank: {c.rank if c.rank is not None else 'not ranked (a result is missing)'}")
        lines.append(
            f"built from: version {row.built_from}" if row.built_from is not None else "built from: nothing (the start)"
        )
        lines += [f"{m}: {cell}" for m, cell in zip(goal_metrics, row.cells, strict=True)]
        if row.meets_limits is not None:
            lines.append(f"meets the limits: {'yes' if row.meets_limits else 'no'}")
        lines.append(f"conversations: {row.conversations}")
        others = {k: v for k, v in c.values.items() if k not in keys}
        if others:
            lines += ["", "## Other values", json.dumps(others, indent=1, default=str)]
        lines += ["", "## Its texts, each in its own file in this folder (the text alone)"]
        for k in keys:
            text = c.values.get(k)
            value = "" if text is None else str(text)
            lines.append(f"- {k}: `{files[k]}` ({len(value):,} characters)")
            with open(os.path.join(path, files[k]), "w", encoding="utf-8") as f:
                f.write(value)
        with open(os.path.join(path, _VERSION_FILE), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return rows


def _cell(x: float | None) -> str:
    """A metric's mean as the versions table shows it."""
    if x is None:
        return "-"
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3g}"


def _shown(c: CandidateSummary, metric: str) -> str:
    """A metric as the versions table shows it: the value the ranking used, then the measured mean over the version's
    train cases. The value used is the fit's estimate (`0.84 (measured 0.9)`), or without one the adjusted mean (its
    N/A cases filled in from the other versions), marked so the two can't be confused (`0.65 adjusted (measured
    0.9)`) and shown only when it differs from the measured mean; the measured mean alone otherwise (no N/A case
    filled in, an ineligible version)."""
    measured = c.measured[metric].mean if metric in c.measured else None
    if metric in c.estimates:
        estimate = _cell(c.estimates[metric].mean)
        return estimate if measured is None else f"{estimate} (measured {_cell(measured)})"
    shown = _cell(measured)
    adjusted = _cell(c.adjusted_means[metric]) if metric in c.adjusted_means else shown
    return shown if adjusted == shown else f"{adjusted} adjusted (measured {shown})"


def _text_files(names: Sequence[str]) -> dict[str, str]:
    """Each text's file name in a version's folder: its name, with anything but letters, digits, `.`, `_` and `-`
    made `_` and leading dots dropped, then `.txt` (numbered when two names would share one, compared ignoring
    case: on a case-insensitive disk `Prompt.txt` and `prompt.txt` are one file)."""
    out: dict[str, str] = {}
    for name in names:
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip(".") or "text"
        file, i = f"{stem}.txt", 2
        while file.casefold() in {f.casefold() for f in out.values()}:
            file, i = f"{stem}-{i}.txt", i + 1
        out[name] = file
    return out


def _guard(
    request: ProposalRequest, params: Mapping[str, str], keys: Sequence[str], parent: Mapping[str, Any]
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """The submitted values that become the patch, why each other one was dropped (the parent's value kept), and the
    keys the leakage screen dropped (for the caller to log as `screened`; this runs in a worker thread).

    In order: a key outside the block is dropped; a value equal to the parent's is left out (nothing to change); a
    value `space.validate` refuses (over its `size_cap`, a `SKILL.md` that changes its `name`, invalid JSON) is
    dropped; a value that leaks a shown train trial (`_leak`) is dropped. A value whose check raises anything else
    (`RecursionError` on deeply nested JSON or YAML, say) is dropped too, with the error as its reason and a warning
    logged.
    """
    shown = [
        t
        for t in request.trials
        if t.split == "train" and t.status in (TrialStatus.COMPLETED, TrialStatus.AGENT_FAILURE)
    ]
    names = sorted({t.case_name for t in shown})
    sources = [str(request.inputs.get(name, "")) for name in names]
    for t in shown:
        sources.append("" if t.output is None else str(t.output))
        sources += _message_text(t.trajectory)
    updates: dict[str, str] = {}
    dropped: dict[str, str] = {}
    screened: list[str] = []
    for key, value in params.items():
        if key not in keys:
            dropped[key] = "not one of this block's keys"
            continue
        if value == parent.get(key):
            continue
        try:
            try:
                request.space.validate({**parent, key: value})
            except ValueError as error:
                dropped[key] = str(error)
                continue
            leak = _leak(value, parent.get(key), names, sources)
        except Exception as error:  # noqa: BLE001 - a value that can't be checked is dropped, never proposed
            dropped[key] = f"could not be checked: {type(error).__name__}: {error}"[:300]
            logger.warning(
                "key=<%s>, error_type=<%s> | dropped a submitted value that could not be checked",
                key,
                type(error).__name__,
                exc_info=True,
            )
            continue
        if leak is not None:
            dropped[key] = leak
            screened.append(key)
            continue
        updates[key] = value
    return updates, dropped, screened


def _message_text(trajectory: Any) -> list[str]:
    """Every string in a trial's conversation (`_messages`): each text block, each tool call's arguments, each tool
    result. The leakage screen reads them because the trace files show the agent the whole conversation, not only the
    case input and the final output, so a tool result is as copyable as either."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, Mapping):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    for message in _messages(trajectory):
        walk(message)
    return out


def _leak(value: str, held: Any, names: Sequence[str], sources: Sequence[str]) -> str | None:
    """Why `value` leaks a shown trial, or None: it adds an identifier-like case name (4 or more characters with a
    letter, and a digit, `_`, `-`, or `/`, or CamelCase such as "RefundFlow"; plain words such as "refund", acronyms
    such as "API", and short names such as "3" or "v2" are skipped: a rewrite says those for its own reasons) as a
    whole word, or a run of `_VERBATIM_CHARS` characters (whitespace-normalized, case-insensitive) from a shown
    trial's input, output, or any message of its conversation, that the parent's value `held` didn't already contain.
    Evaluator reasons are not checked for copied runs: they are advice about the agent's behavior, which a rewrite is
    meant to adopt."""
    held = held if isinstance(held, str) else ""
    for name in names:
        camel = re.fullmatch(r"(?=.*[a-z])[A-Za-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+", name)
        if len(name) < 4 or not re.search(r"[A-Za-z]", name) or not (re.search(r"[\d_/-]", name) or camel):
            continue
        word = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
        if word.search(value) and not word.search(held):
            return f"adds the name of a shown case, {name!r}"

    def normal(text: str) -> str:
        return " ".join(text.split()).lower()

    n = _VERBATIM_CHARS
    new, old = normal(value), normal(held)
    runs = {new[i : i + n] for i in range(len(new) - n + 1)} - {old[i : i + n] for i in range(len(old) - n + 1)}
    if runs:
        for source in sources:
            text = normal(source)
            for i in range(len(text) - n + 1):
                if text[i : i + n] in runs:
                    return f"copies {n} characters from a shown trial verbatim: {text[i : i + n]!r}"
    return None


class _TransientRetry(ModelRetryStrategy):
    """Strands' retry of a failed model call (`max_attempts` tries, waits of at most `max_delay` seconds), extended
    from throttling to the other errors a trial is re-run for (`classify`) except credential errors: the model
    service's own errors, also inside a streamed response, and a lost connection. Each failure with one of these goes
    to `on_retry`. Anything else is raised at once: no access to the model, an invalid model id, or credentials that
    are missing or expired (`is_credential_error`), which waiting can't fix. After `stop()` nothing is tried again."""

    def __init__(
        self,
        on_retry: Callable[[Exception], None],
        *,
        max_attempts: int = _MODEL_ATTEMPTS,
        max_delay: int = _MAX_RETRY_DELAY,
    ) -> None:
        super().__init__(max_attempts=max_attempts, initial_delay=_RETRY_DELAY, max_delay=max_delay)
        self._on_retry = on_retry
        self._stopped = False

    def stop(self) -> None:
        """Try no model call again from now on: the agent is being cancelled, and what a model raises in place of
        the cancellation (a throttle, a lost connection) is not a failure to wait out."""
        self._stopped = True

    def is_retryable(self, exception: Exception) -> bool:
        """Whether the failed model call is tried again after a wait, while tries remain."""
        if self._stopped:
            return False
        retryable = super().is_retryable(exception) or (
            classify(exception) is TrialStatus.INFRASTRUCTURE_INVALID and not is_credential_error(exception)
        )
        if retryable:
            self._on_retry(exception)
        return retryable


def _agent_usage(agent: Agent, seconds: float, model_id: str | None) -> Usage:
    """The proposer agent's spend, from `event_loop_metrics` (its own spans are dropped at export): `tokens`
    includes cache, `input_tokens` is `tokens - output_tokens`, cache tokens None when never reported, model calls
    counted as event-loop cycles."""
    metrics = agent.event_loop_metrics
    used: Mapping[str, Any] = metrics.accumulated_usage
    total, output = int(used.get("totalTokens", 0)), int(used.get("outputTokens", 0))
    read, write = used.get("cacheReadInputTokens"), used.get("cacheWriteInputTokens")
    return Usage(
        tokens=total,
        input_tokens=total - output,
        output_tokens=output,
        cache_read_tokens=None if read is None else int(read),
        cache_write_tokens=None if write is None else int(write),
        model_calls=int(metrics.cycle_count),
        seconds=seconds,
        models=[model_id] if model_id else [],
    )
