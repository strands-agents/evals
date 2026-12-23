"""`SkillCuration`: an agent curates a skill library from the parent's train conversations."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from strands.models.model import Model

from ...types.optimization import Observation, Patch, Usage, Value
from ..declaration.files import _ignore_containing, _skills_json
from ..declaration.space import ParamKind
from ..prompt_templates.skill_curation.skill_curation_v0 import SEND_BACK, SYSTEM_PROMPT, task_message
from .proposer import ProposalRequest, Proposer
from .reflection import (
    _DIGEST_CHARS,
    _DIGEST_FILE,
    _MAX_RETRY_DELAY,
    _MODEL_ATTEMPTS,
    _RATIONALE_CHARS,
    _VERBATIM_CHARS,
    _agent_usage,
    _checked_model_limits,
    _checked_shell_env,
    _confined_shell,
    _digest_text,
    _kill_group,
    _leak,
    _proposer_agent,
    _proposer_model,
    _proposer_model_id,
    _proposer_send,
    _rewards,
    _shown_sources,
    _write_traces,
)

logger = logging.getLogger(__name__)

_FALLBACK_RATIONALE = "curated by SkillCuration"  # when the agent's reply ends with no text
_MANIFEST_CHARS = 20_000  # of the curator's manifest.json, kept in the patch's state
_SKILL_FILE = "SKILL.md"


class SkillCuration(Proposer):
    """An agentic proposer for a `DynamicSkillLibrary`, a skill library as one value: it creates, revises, and
    retires skills, or leaves the library as it is.

    An agent reads the parent's train conversations (a traces folder with `DIGEST.md`, as `Reflection` writes it:
    of each case only its input, no expected field or metadata) and the parent's library (a folder holding each
    skill's `SKILL.md`), then writes its decisions in its working folder: `create/<name>/SKILL.md` for a new skill,
    `update/<name>/SKILL.md` for a revision (the whole file), `retire.txt` with one skill name per line, and a
    `manifest.json` saying why, which is kept in the patch's `state`. Leaving the library as it is is a decision too:
    with a manifest and no edit (or only edits that change nothing) the call proposes nothing, and the step's redraws
    on the same parent propose nothing again without asking the model (the evidence hasn't changed; after a resume,
    such a redraw asks once more). Only `SKILL.md` files are read back; any other file the agent writes in a skill's
    folder is left out, so a revised skill keeps its other files and a new one holds only its `SKILL.md`. Each edit
    is checked on its own (the skill's frontmatter, its name, its `size_cap`, and the leakage screen `Reflection`
    uses). Edits that fail are sent back in the same conversation, naming each file and why, up to `send_backs`
    times; one still failing is dropped with its reason while the others are kept. A retirement is then undone when
    a dropped edit carried the retired skill's text (a fold or rename whose new text was refused), so the skill isn't
    lost. Only a verbatim carry is found (a run of 40 characters): a fold that rewords the skill's text and is also
    refused still retires it, so the send-back tells the agent that `retire.txt` still applies.

    The agent's tool is the shell `Reflection` uses, confined by the same path check to its own folders, with the same
    environment rules (`PATH`, the locale variables, and `shell_env`); it is not a sandbox. Its prompts are in
    `prompt_templates/skill_curation/`. Model errors are retried and raised as in `Reflection`; a call's spend is on
    its patch, else logged as `proposer_usage`. One call at a time (`concurrent = False`).

    A curation whose agent ran and changed nothing writes on its `proposer_usage` event, as `Reflection` does, the
    `state` a patch would have held for that library, the agent's reply to the task message as `rationale` (None when
    empty), and a `reason`:

    - `dropped`: an edit was dropped (`state[key]["dropped"]` says why) and none was kept;
    - `skipped`: a manifest and no edit that changes the library, the deliberate skip;
    - `unchanged`: edits that change nothing, and no manifest;
    - `nothing_written`: neither decisions nor a manifest.

    A curation that runs no agent (nothing to learn from, or a skip already made on this step and parent) logs
    nothing.

    Runs on Linux and macOS only (`propose` raises `RuntimeError` on Windows).
    """

    kinds: ClassVar[frozenset[ParamKind]] = frozenset({"skills"})

    def __init__(
        self,
        model: Model | str | None = None,
        *,
        system_prompt: str | None = None,
        success_threshold: float | None = 0.5,
        send_backs: int = 2,
        shell_env: Mapping[str, str] | None = None,
        max_tokens: int | None = None,
        model_attempts: int = _MODEL_ATTEMPTS,
        max_retry_delay: int = _MAX_RETRY_DELAY,
    ):
        """Configure the curator agent.

        Args:
            model: The curator's model; None means Claude Sonnet 5.5 on Bedrock
                (`global.anthropic.claude-sonnet-5-5`) at temperature 1.0, as `Reflection`'s.
            system_prompt: Replaces the default system prompt (how to curate). The folders and what to write where
                stay in the task message, which is not replaceable; it refers to the default prompt's passes
                (`Pass A` to `C`) and finding fields (`failure`, `trigger_match`, `content_covers`,
                `guidance_followed`), so a replacement should keep those names.
            success_threshold: Reward a trial needs to count as a success in `DIGEST.md`; None splits by rank.
            send_backs: How many times edits that fail a check are sent back, in the same conversation, to be
                fixed; 0 drops them at once.
            shell_env: Variables added to the shell's environment, as `Reflection(shell_env=...)`.
            max_tokens: The most output tokens per reply of the model built from a model id, as `Reflection`'s.
            model_attempts: Tries per model call on a throttle or another transient error, as `Reflection`'s.
            max_retry_delay: The longest wait, in seconds, between those tries, as `Reflection`'s.

        These three are not in `config()`, so a run may resume with other values.

        Raises:
            TypeError: `model` is not a `Model`, a model id, or None, `system_prompt` is not a string,
                `success_threshold` is not a number or None, `send_backs` is not an integer, `shell_env` is not
                a mapping of strings to strings, `max_tokens` is not an integer or None, or `model_attempts` or
                `max_retry_delay` is not an integer.
            ValueError: `success_threshold` is outside [0, 1], `send_backs` is below 0, `shell_env` can't be
                passed, `max_tokens` is below 1 or is given with a `Model`, `model_attempts` is below 1, or
                `max_retry_delay` is below 0 (see `Reflection`).
        """
        if model is not None and not isinstance(model, (Model, str)):
            raise TypeError(f"SkillCuration(model=...) takes a Model, a model id, or None, not {model!r}")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError(f"SkillCuration(system_prompt=...) must be a string, not {system_prompt!r}")
        if success_threshold is not None:
            if not isinstance(success_threshold, (int, float)) or isinstance(success_threshold, bool):
                raise TypeError(
                    f"SkillCuration(success_threshold=...) must be a number or None, not {success_threshold!r}"
                )
            if not math.isfinite(success_threshold) or not 0 <= success_threshold <= 1:
                raise ValueError(f"SkillCuration(success_threshold=...) must be in [0, 1], not {success_threshold!r}")
        if not isinstance(send_backs, int) or isinstance(send_backs, bool):
            raise TypeError(f"SkillCuration(send_backs=...) must be an integer, not {send_backs!r}")
        if send_backs < 0:
            raise ValueError(f"SkillCuration(send_backs=...) must be 0 or more, not {send_backs!r}")
        _checked_model_limits("SkillCuration", model, max_tokens, model_attempts, max_retry_delay)
        self.model = model
        self.system_prompt = system_prompt
        self.success_threshold = success_threshold
        self.send_backs = send_backs
        self.max_tokens = max_tokens
        self.model_attempts = model_attempts
        self.max_retry_delay = max_retry_delay
        self.refused: list[dict[str, Any]] = []
        # (iteration, parent id, key) of each deliberate skip: a redraw on the same evidence decides the same.
        self._skipped: set[tuple[int, str, str]] = set()
        self._shell_env = _checked_shell_env("SkillCuration", shell_env)
        self._warned = False
        self._warned_max_tokens = [False]

    async def propose(self, request: ProposalRequest) -> list[Patch]:
        """Up to `request.n` patches, one curation each, one after another. Warns once per instance, on the first
        call, that the shell is not a sandbox.

        Raises:
            RuntimeError: Running on Windows: the agent's shell needs Linux or macOS.
            Exception: The agent's error, as `Reflection.propose` raises it.
        """
        if os.name == "nt":
            raise RuntimeError(
                "SkillCuration needs Linux or macOS: its agent works through a bash shell whose commands run in their "
                "own process group, which Windows doesn't have. On Windows, run the optimizer inside WSL or a Linux "
                "container, or give the library another proposer."
            )
        if not self._warned:
            self._warned = True
            warnings.warn(
                "SkillCuration runs model-written shell commands on this machine. Their environment holds only PATH, "
                "the locale variables and SkillCuration(shell_env=...), but they have this machine's network (a "
                "cloud host's metadata service included) and can read every file and process this user can "
                "(credential files and other processes' environments included). The path check guards a cooperative "
                "model's mistakes and is not a sandbox, and trace text can carry prompt injection. Run the optimizer "
                "in a container or VM without credentials it doesn't need.",
                UserWarning,
                stacklevel=1,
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
        """One patch: each of the block's libraries curated by an agent of its own, one after another. None when no
        library changes. The patch carries the spend of the curations that changed a library; one that changed
        nothing logged its own (`_curate`). A curation that raises logs the spend the patch would have carried as
        `proposer_usage`."""
        updates: dict[str, Value] = {}
        states: dict[str, Any] = {}
        rationales: list[str] = []
        usage = Usage.zero()
        for key in request.keys:
            try:
                value, spent, state, rationale = await self._curate(request, key)
            except Exception:
                if usage.model_calls:
                    request.log("proposer_usage", usage=usage)
                raise
            usage = usage + spent
            if value is not None:
                updates[key], states[key] = value, state
                rationales.append(rationale if len(request.keys) == 1 else f"{key}: {rationale}")
        if not updates:
            return None
        return Patch(updates=updates, rationale="\n\n".join(rationales), state=states, usage=usage)

    async def _curate(self, request: ProposalRequest, key: str) -> tuple[Value | None, Usage, dict[str, Any], str]:
        """One curation of library `key` over fresh folders (`traces`, `skills`, `work` in one temp folder of their
        own): the evidence, the conversation, then the decisions read back and checked. Returns the new value (None
        when there is nothing to learn from, the agent decided to change nothing, or every edit was dropped), the
        agent's spend, what the patch's state records, and the rationale. A curation whose agent ran and changed
        nothing logs its own spend as `proposer_usage`, with why (see the class), and returns no spend. An agent that
        raises logs its own spend as `proposer_usage` before the error propagates."""
        if (request.iteration, request.parent.id, key) in self._skipped:
            return None, Usage.zero(), {}, ""
        parent = dict(request.parent.values)
        held: dict[str, str] = json.loads(str(parent[key]))
        running: set[subprocess.Popen[bytes]] = set()
        with tempfile.TemporaryDirectory(prefix="skill_curation_") as root, contextlib.ExitStack() as cleanup:

            def kill_running() -> None:
                for process in list(running):
                    _kill_group(process)

            cleanup.callback(kill_running)
            traces, skills, work = (os.path.join(root, name) for name in ("traces", "skills", "work"))
            for folder in (traces, skills, work):
                os.mkdir(folder)
            trials = await asyncio.to_thread(_write_evidence, request, key, self.success_threshold, traces, skills)
            if trials == 0:
                return None, Usage.zero(), {}, ""
            message = task_message(
                traces_folder=traces,
                output_folder=work,
                skill_folder=skills if held else "",
                skill_index=_skill_index(skills, held),
                size_limit=_size_limit(request, key),
                edit_instructions=request.space.param(key).edit_instructions or "",
            )
            refused: list[dict[str, Any]] = []
            agent = _proposer_agent(
                _proposer_model(self.model, self.max_tokens, owner="SkillCuration", warned=self._warned_max_tokens),
                SYSTEM_PROMPT if self.system_prompt is None else self.system_prompt,
                [_confined_shell(work, [traces, skills, work], refused, root, running, shell_env=self._shell_env)],
                request,
                model_attempts=self.model_attempts,
                max_retry_delay=self.max_retry_delay,
            )
            started = time.monotonic()
            cut_offs = [0]
            sent_back: list[dict[str, str]] = []
            try:
                result = await _proposer_send(agent, message, cut_offs, pin=False, owner="SkillCuration")
                rationale = str(result).strip()[:_RATIONALE_CHARS]
                while True:
                    decisions, manifest, unread, stray = _read_decisions(work, held)
                    final = len(sent_back) == self.send_backs
                    value, applied, dropped, screened = await asyncio.to_thread(
                        _apply, request, key, held, decisions, unread, stray, final
                    )
                    if not dropped or final:
                        break
                    sent_back.append(dict(dropped))
                    problems = _problem_lines(dropped, applied["retire"])
                    await _proposer_send(
                        agent, SEND_BACK.format(problems=problems), cut_offs, pin=True, owner="SkillCuration"
                    )
            except Exception:  # a cancellation (not an `Exception`) propagates with no event
                self.refused.extend(refused)
                request.log("proposer_usage", usage=_agent_usage(agent, time.monotonic() - started, self._model_id()))
                raise
            usage = _agent_usage(agent, time.monotonic() - started, self._model_id())
            self.refused.extend(refused)
            for reason in screened:
                request.log("screened", key=key, reason=reason)
        if value is None and not dropped and manifest is not None:  # a deliberate skip: no edit, or none that changes
            self._skipped.add((request.iteration, request.parent.id, key))
        if value is None and not any(decisions.values()) and manifest is None:
            warnings.warn(
                f"SkillCuration's agent for {key} wrote neither decisions nor a manifest.json, so it changed nothing; "
                "a deliberate skip writes a manifest saying why",
                UserWarning,
                stacklevel=2,
            )
        state = {
            "trials": trials,
            "applied": applied,
            "dropped": dropped,
            "sent_back": sent_back,
            "refused": refused[:10],
            "manifest": manifest,
        }
        if value is not None:
            return value, usage, state, rationale or _FALLBACK_RATIONALE
        if dropped:
            reason = "dropped"
        elif manifest is not None:
            reason = "skipped"
        else:
            reason = "unchanged" if any(decisions.values()) else "nothing_written"
        # The agent ran, and no patch carries this library's spend.
        request.log("proposer_usage", usage=usage, reason=reason, rationale=rationale or None, state={key: state})
        return None, Usage.zero(), {}, ""

    def _model_id(self) -> str | None:
        return _proposer_model_id(self.model)

    def observe(self, observation: Observation) -> None:
        """Nothing to keep: each call reads the parent's conversations and library afresh."""

    def config(self) -> dict[str, Any]:
        """Model id, the system prompt as given (None for the default prompt), `success_threshold`, and
        `send_backs`. `shell_env` is left out (its values may be secrets), so a run may resume with a different one."""
        return {
            "model": self._model_id(),
            "system_prompt": self.system_prompt,
            "success_threshold": self.success_threshold,
            "send_backs": self.send_backs,
        }


def _problem_lines(dropped: Mapping[str, str], retiring: Sequence[str] = ()) -> str:
    """One line per refused edit for `SEND_BACK`: the file to fix, and why it was refused. When a revision, a new
    skill, or a misplaced answer (a `file` label, such as a fold written in `optimize/`) is refused while `retiring`
    skills still stand, a last line says so: the agent that answers by deleting the refused edit would otherwise leave
    `retire.txt` retiring a skill whose guidance that edit carried."""
    lines = []
    for label, reason in dropped.items():
        kind, name = label.split(" ", 1)
        if kind == "retire":
            where = f"retire.txt, the line {name!r}"
        elif kind == "file":
            where = name
        else:
            where = f"{kind}/{name}/{_SKILL_FILE}"
        lines.append(f"- {where}: {reason}")
    if retiring and any(label.split(" ", 1)[0] in ("update", "create", "file") for label in dropped):
        lines.append(
            f"- retire.txt still retires {', '.join(retiring)}: if a refused edit above carries the guidance of one, "
            "remove it from retire.txt too"
        )
    return "\n".join(lines)


def _write_evidence(
    request: ProposalRequest, key: str, success_threshold: float | None, traces: str, skills: str
) -> int:
    """Write the parent's train trials (one file each, plus `DIGEST.md`) into `traces`, and the parent's library into
    `skills`: the declared directory with the parent's value applied, its skills' other files (references, scripts)
    included, as a candidate's copy holds it, each skill's file named `SKILL.md` as the prompt reads it. The number
    of trials written, 0 when there is nothing to learn from.

    Train data only: each trace holds the case's input from `request.inputs`, never its expected output or metadata.
    """
    rewards, _, _ = _rewards(request, success_threshold)
    if not rewards:
        return 0
    rows = _write_traces(traces, request, rewards)
    threshold = 0.5 if success_threshold is None else success_threshold
    with open(os.path.join(traces, _DIGEST_FILE), "w", encoding="utf-8") as f:
        f.write(_digest_text(rows, threshold, _DIGEST_CHARS))
    library = request.space._files[key]
    target = Path(skills)
    shutil.copytree(library.path, target, symlinks=True, dirs_exist_ok=True, ignore=_ignore_containing((target,)))
    library.write(str(request.parent.values[key]), target)
    for child in target.iterdir():  # the prompt reads <name>/SKILL.md; a skill stored as skill.md is shown as SKILL.md
        names = set(os.listdir(child)) if child.is_dir() and not child.is_symlink() else set()
        if "skill.md" in names and _SKILL_FILE not in names:
            os.rename(child / "skill.md", child / _SKILL_FILE)
    return len(rewards)


def _size_limit(request: ProposalRequest, key: str) -> str:
    """Each SKILL.md's limit, as the task message says it: the explicit `size_cap`, else the default rule."""
    cap = request.space.param(key).size_cap
    if cap is not None:
        return f"{cap:,} characters"
    return "10,000 characters, or three times a deployed skill's original length when that is more"


def _skill_index(skills: str, held: Mapping[str, str]) -> str:
    """Each skill's name, path, and frontmatter, one block per skill in name order; "(none deployed)" for none."""
    if not held:
        return "(none deployed)"
    blocks = []
    for name, text in sorted(held.items()):
        stripped = text.lstrip()
        frontmatter = ""
        if stripped.startswith("---"):
            body = stripped[3:]
            end = body.find("\n---")
            frontmatter = body if end == -1 else body[:end]
        blocks.append(f"### {name}\n{os.path.join(skills, name)}\n---\n{frontmatter.strip()}\n---")
    return "\n\n".join(blocks)


def _read_decisions(
    work: str, held: Mapping[str, str]
) -> tuple[dict[str, dict[str, str]], Any, dict[str, str], list[str]]:
    """The agent's decisions, its manifest, what it wrote that isn't a decision the prompt describes, and the text
    of each such file that may be a skill's.

    Decisions: `create/<name>/SKILL.md` and `update/<name>/SKILL.md` give name -> text, and `retire.txt` one name per
    line (as text ""). The manifest is its parsed JSON when it parses and the event log can write it (no lone
    surrogate, no nesting too deep to encode), else its text, cut at `_MANIFEST_CHARS`; None when there is none.
    Only files whose real path is inside `work` are read, with their exact line endings: a link out of it is never
    opened, and is sent back only where a decision is read (`create/`, `update/`, `retire.txt`, `manifest.json`), when
    it is named `SKILL.md`, or by a `retire*` name; any other link out (ex. one to the traces) is left alone.

    What isn't read, `file <path relative to work>` -> how to fix it, so it can be sent back: a link out of `work`;
    a file in `create/` or `update/` where a skill's folder belongs, a skill's folder with no `SKILL.md` (or with a
    `skill.md`, or a `SKILL.md` that can't be read: a folder, a dangling symlink); a `create` or `update` that is a
    file; a skill anywhere else, at any depth, `findings/` included (a file named `SKILL.md` in any case, or an `.md`
    file opening with `name:` and `description:` frontmatter), reported by its top-level folder or file; and a
    `retire*` entry other than the `retire.txt` file, but one whose name says it holds notes (`retirement-notes.md`).
    A misplaced skill that carries nothing new is left alone: one identical to the held skill of its own name (an
    unchanged scratch copy of the library), or to an edit written where it is read.

    The texts returned are those of the misplaced skills sent back: `_apply` checks them for a retired skill's text.
    """
    decisions: dict[str, dict[str, str]] = {"retire": {}, "update": {}, "create": {}}
    unread: dict[str, str] = {}
    # A misplaced skill's send-back label -> (its reason, each (path, the skill name its place gives it, or None)).
    misplaced: dict[str, tuple[str, list[tuple[str, str | None]]]] = {}
    root = os.path.realpath(work)
    link = _LINK_OUT

    def inside(path: str) -> bool:
        real = os.path.realpath(path)
        return real == root or real.startswith(root + os.sep)

    def read(path: str) -> str:  # exact line endings, as the library's own texts are read; never blocks
        return _read_file(path, root)

    def unreadable(error: _Unreadable, what: str) -> str:
        return link if error.link else f"{what} can't be read ({error.cause}); {error.hint}"

    def add(label: str, reason: str, path: str, name: str | None) -> None:
        misplaced.setdefault(label, (reason, []))[1].append((path, name))

    for kind in ("create", "update"):
        base = os.path.join(work, kind)
        if not os.path.isdir(base):
            continue
        if not inside(base):
            unread[f"file {kind}"] = link
            continue
        for name in sorted(os.listdir(base)):
            folder, label = os.path.join(base, name), f"file {kind}/{name}"
            if not inside(folder):
                unread[label] = link
            elif not os.path.isdir(folder):
                reason = f"a file; write each skill as {kind}/<skill-name>/{_SKILL_FILE}"
                add(label, reason, folder, os.path.splitext(name)[0])  # update/triage.md is triage's
            elif _SKILL_FILE in (files := set(os.listdir(folder))):
                path = os.path.join(folder, _SKILL_FILE)
                if not inside(path):
                    unread[label] = link
                    continue
                try:
                    decisions[kind][name] = read(path)
                except _Unreadable as error:  # a folder, a FIFO, a dangling link, no permission: sent back, not raised
                    unread[label] = unreadable(error, _SKILL_FILE)
            elif lower := [f for f in files if f.lower() == _SKILL_FILE.lower()]:
                for f in lower:
                    add(label, f"name the skill's file {_SKILL_FILE}, in capitals", os.path.join(folder, f), name)
            else:
                unread[label] = f"no {_SKILL_FILE} in it"
    moved = "move it (remove the original) to create/ for a new skill, update/ for a revised one"
    folder_moved, file_moved = f"not a folder that is read: {moved}", f"not where skills are read: {moved}"
    retire_reason = (
        "write the skills to retire in retire.txt, a file, one name per line; if this file holds notes, rename it so "
        "its name doesn't start with retire (ex. notes.md)"
    )
    for name in sorted(os.listdir(work)):
        path = os.path.join(work, name)
        if name in ("create", "update"):
            if not os.path.isdir(path):  # a file where the folder belongs: read above only as a folder
                add(f"file {name}", f"a file; {name}/ is a folder holding <skill-name>/{_SKILL_FILE}", path, None)
            continue
        if _same_file(path, os.path.join(work, "retire.txt")):
            continue  # retire.txt itself, under any case a case-insensitive file system gives it: read below
        retire_named = name.lower().startswith("retire") and "note" not in name.lower()
        if not inside(path):  # never opened: sent back only where a decision is read, else by a retire name
            if name in ("retire.txt", "manifest.json") or name.lower() == _SKILL_FILE.lower():
                unread[f"file {name}"] = link
            elif retire_named:
                unread[f"file {name}"] = retire_reason
            continue
        if os.path.isdir(path):
            label, found = (f"file {name}", False) if retire_named else (f"file {name}/", False)
            reason = retire_reason if retire_named else folder_moved
            for parent, folders, names in os.walk(path):  # links to folders aren't followed
                folders.sort()
                for f in sorted(names):
                    file = os.path.join(parent, f)
                    if not inside(file):  # never opened: a link named SKILL.md is sent back, any other one ignored
                        if f.lower() == _SKILL_FILE.lower():
                            found = True
                            unread[f"file {os.path.relpath(file, work)}"] = link
                        continue
                    if not _looks_like_skill(file, f, root):
                        continue
                    found = True
                    skill = os.path.basename(parent) if f.lower() == _SKILL_FILE.lower() else os.path.splitext(f)[0]
                    add(label, reason, file, skill)
            if found and not retire_named:  # a retire* folder is sent back as one below, whatever it holds
                continue
        elif name not in ("retire.txt", "manifest.json") and _looks_like_skill(path, name, root):
            add(f"file {name}", retire_reason if retire_named else file_moved, path, os.path.splitext(name)[0])
            if not retire_named:
                continue
        # A retire* entry that isn't the retire.txt file, unless its name says it holds notes (retirement-notes.md).
        if retire_named and not (name == "retire.txt" and os.path.isfile(path)):
            unread[f"file {name}"] = retire_reason
    retire = os.path.join(work, "retire.txt")
    if os.path.isfile(retire):
        try:
            text = read(retire).lstrip("\ufeff")  # a byte-order mark isn't part of the first name
            decisions["retire"] = {line.strip(): "" for line in text.splitlines() if line.strip()}
        except _Unreadable as error:
            unread["file retire.txt"] = unreadable(error, "retire.txt")
    manifest: Any = None
    path = os.path.join(work, "manifest.json")
    if os.path.isfile(path) and inside(path):
        try:  # only the start: a manifest over the cap is kept as text, cut at _MANIFEST_CHARS below
            raw: str | None = _read_file(path, root, whole=False)
        except _Unreadable as error:
            unread["file manifest.json"] = unreadable(error, "manifest.json")
            raw = None
        if raw is not None:
            try:
                manifest = json.loads(raw) if len(raw) <= _MANIFEST_CHARS else raw[:_MANIFEST_CHARS]
                json.dumps(manifest, ensure_ascii=False).encode()  # as the event log writes it
            except (ValueError, RecursionError):  # not JSON, or JSON the event log can't write
                manifest = raw[:_MANIFEST_CHARS]
    written = {text for kind in ("create", "update") for text in decisions[kind].values()}
    stray: list[str] = []
    for label, (reason, paths) in misplaced.items():
        new: list[str] = []
        refused: list[tuple[str, _Unreadable]] = []
        for path, owner in paths:
            try:
                text = read(path)
            except _Unreadable as error:  # a FIFO, a device, a link out, no permission: never read, sent back
                refused.append((path, error))
                continue
            # Nothing new: an unchanged copy of the held skill of its own name, or of an edit written where it's read.
            if text in written or (owner is not None and held.get(owner) == text):
                continue
            new.append(text)
        if new:
            unread[label] = reason
            stray += new
        elif refused:
            first, why = refused[0]
            unread[label] = unreadable(why, os.path.relpath(first, work))
    return decisions, manifest, unread, stray


_READ_BYTES = 1_000_000  # the most of one file the decision reader takes in
_LINK_OUT = "a link out of your working folder; write it as a file in the folder"


class _Unreadable(Exception):
    """A file the decision reader won't read: `cause` says why, `hint` what the agent can do about it, and `link` is
    True when it leads out of the work folder."""

    def __init__(self, cause: str, hint: str, *, link: bool = False) -> None:
        super().__init__(cause)
        self.cause, self.hint, self.link = cause, hint, link


def _read_file(path: str, root: str, *, limit: int = _READ_BYTES, whole: bool = True) -> str:
    """The text of `path` (UTF-8, exact line endings), read safely: only a regular file whose real path is inside
    `root` (the work folder's real path), opened without blocking, so a FIFO or a device is refused instead of
    hanging or flooding the reader, and at most `limit` bytes (`whole=False`: the first `limit` bytes, for a peek).

    Raises:
        _Unreadable: The file is outside `root`, not a regular file, over `limit` bytes (`whole=True`), or can't be
            opened (any `OSError`, a permission error included).
    """
    real = os.path.realpath(path)
    if real != root and not real.startswith(root + os.sep):
        raise _Unreadable("a link out of the working folder", "write it as a file in the folder", link=True)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as error:
        raise _Unreadable(error.strerror or type(error).__name__, "make it readable") from error
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _Unreadable("not a regular file", "make it a regular file")
        data = b""
        while len(data) <= limit:
            chunk = os.read(fd, limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError as error:
        raise _Unreadable(error.strerror or type(error).__name__, "make it readable") from error
    finally:
        os.close(fd)
    if len(data) > limit:
        if whole:
            raise _Unreadable(f"over {limit:,} bytes", f"make it smaller than {limit:,} bytes")
        data = data[:limit]
    return data.decode("utf-8", errors="replace")


def _same_file(path: str, other: str) -> bool:
    """Whether two paths name one file (`RETIRE.TXT` and `retire.txt` on a case-insensitive file system)."""
    try:
        return os.path.isfile(other) and os.path.samefile(path, other)
    except OSError:  # a dangling link
        return False


def _looks_like_skill(path: str, name: str, root: str) -> bool:
    """Whether a file is a skill written somewhere: named `SKILL.md` in any case, or an `.md` file whose text opens
    (after a byte-order mark, if any) with frontmatter holding `name:` and `description:`. Only the first 8,000
    bytes of a regular file inside `root` are read (`_read_file`)."""
    if name.lower() == _SKILL_FILE.lower():
        return True
    if not name.lower().endswith(".md"):
        return False
    try:
        head = _read_file(path, root, limit=8000, whole=False).lstrip("\ufeff").lstrip()
    except _Unreadable:
        return False
    if not head.startswith("---"):
        return False
    block = head[3:].split("\n---", 1)[0]
    keys = {line.split(":", 1)[0].strip() for line in block.splitlines() if ":" in line}
    return {"name", "description"} <= keys


def _apply(
    request: ProposalRequest,
    key: str,
    held: Mapping[str, str],
    decisions: Mapping[str, Mapping[str, str]],
    unread: Mapping[str, str],
    stray: Sequence[str],
    final: bool,
) -> tuple[Value | None, dict[str, list[str]], dict[str, str], list[str]]:
    """The new value of `key` (None when nothing changes), the edits applied and those dropped with why, and the
    leakage screen's reasons (for the caller to log as `screened`; this runs in a worker thread).

    What `_read_decisions` couldn't read is dropped first, as is every edit of a skill the curation both retires and
    revises, or both creates and updates. The rest are applied one by one, retirements first, then updates, then new
    skills, each checked against the value so far with `space.validate` (frontmatter, name, `size_cap`) and the
    leakage screen (text already in any held skill is not a leak, so a skill renamed or folded into another passes);
    one that fails is dropped and the others kept, and so is one whose check raises anything else (`RecursionError`
    on deeply nested frontmatter, say), with the error as its reason and a warning logged, since an edit that can't
    be checked is never proposed. A retirement of a skill the library doesn't hold is dropped; an update of one it
    doesn't hold is a new skill, and a new skill named like one it holds is an update (`applied` records what
    happened).

    On the `final` pass (no send-back follows), a retirement is undone, and recorded in `dropped`, when an edit
    that was dropped carried the retired skill's text: a revision or new skill, or one of the `stray` texts, that
    shares a run of `_VERBATIM_CHARS` characters (compared as the leakage screen compares) with the retired skill
    that no other held skill has. So a fold or rename whose new text was refused doesn't delete the skill, while a
    retirement next to an unrelated dropped edit stands. A paraphrase shares no run, so a fold that rewords the
    skill's text and is also refused still retires it; nothing here can tell. A retirement is not undone when the
    library would then fail `space.validate` (a new skill took its folder on a case-insensitive file system).
    """
    names, sources = _shown_sources(request)
    current = dict(held)
    applied: dict[str, list[str]] = {"retire": [], "update": [], "create": []}
    dropped: dict[str, str] = dict(unread)
    screened: list[str] = []
    parent = dict(request.parent.values)
    retire, update, create = (set(decisions.get(k, {})) for k in ("retire", "update", "create"))
    for name in sorted(retire & (update | create)):
        for kind in ("retire", "update", "create"):
            if name in decisions.get(kind, {}):
                dropped[f"{kind} {name}"] = "retired and revised in this same curation; keep one"
    for name in sorted((update & create) - retire):
        for kind in ("update", "create"):
            dropped[f"{kind} {name}"] = "both created and updated in this curation; keep one"
    for kind in ("retire", "update", "create"):
        for name, text in decisions.get(kind, {}).items():
            label = f"{kind} {name}"
            if label in dropped:
                continue
            if kind == "retire":
                if name not in current:
                    dropped[label] = "the library holds no such skill"
                    continue
                trial = {k: v for k, v in current.items() if k != name}
            else:
                if current.get(name) == text:
                    continue  # nothing to change
                trial = {**current, name: text}
            try:
                # Text already in any held skill is no leak: a rename or fold moves a skill's text to another name.
                leak = None if kind == "retire" else _leak(text, "\n".join(held.values()), names, sources)
                if leak is None:
                    try:
                        request.space.validate({**parent, key: _skills_json(trial)})
                    except ValueError as error:
                        dropped[label] = str(error)
                        continue
            except Exception as error:  # noqa: BLE001 - an edit that can't be checked is dropped, never proposed
                dropped[label] = f"could not be checked: {type(error).__name__}: {error}"[:300]
                logger.warning(
                    "key=<%s>, edit=<%s>, error_type=<%s> | dropped a curator's edit that could not be checked",
                    key,
                    label,
                    type(error).__name__,
                    exc_info=True,
                )
                continue
            if leak is not None:
                dropped[label] = leak
                screened.append(f"{name}: {leak}")
                continue
            applied["retire" if kind == "retire" else "update" if name in current else "create"].append(name)
            current = trial
    if final and applied["retire"]:

        def runs(text: str) -> set[str]:
            normal = " ".join(text.split()).lower()
            return {normal[i : i + _VERBATIM_CHARS] for i in range(len(normal) - _VERBATIM_CHARS + 1)}

        lost: set[str] = set().union(*(runs(text) for text in stray))  # runs of what was written and not applied
        for label in dropped:
            kind, name = label.split(" ", 1)
            if kind in ("update", "create"):
                lost |= runs(decisions.get(kind, {}).get(name, ""))
        held_runs = {name: runs(text) for name, text in held.items()}
        kept = set().union(*(runs(text) for text in current.values()))  # the text the proposed library holds
        for name in list(applied["retire"]):
            own = held_runs[name] - set().union(*(r for other, r in held_runs.items() if other != name))
            if not own & (lost - kept):  # nothing of the skill's own text would be lost
                continue
            restored = {**current, name: held[name]}
            try:
                request.space.validate({**parent, key: _skills_json(restored)})
            except ValueError:
                continue  # a new skill took its folder: the library stays as the applied edits left it
            current = restored
            applied["retire"].remove(name)
            dropped[f"retire {name}"] = "kept: an edit of this curation that was dropped carried this skill's text"
    if current == dict(held):
        return None, applied, dropped, screened
    return _skills_json(current), applied, dropped, screened
