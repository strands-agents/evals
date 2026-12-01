"""The declared space: flat typed keys, which are active, validation, and resolution."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from typing_extensions import TypeAlias

from ...types.optimization import Value, Values
from .files import (
    FileText,
    JsonField,
    SkillLibrary,
    _folder_in_copy,
    _ignore_containing,
    _library_files,
    _library_problems,
    _library_value,
    _location_in_copy,
    _outer_folders,
    _SkillFile,
)
from .markers import (
    _UNSET,
    Choice,
    Component,
    Float,
    Int,
    JsonChoice,
    OneOf,
    TextValue,
    _default_size_cap,
    _is_option,
    choice,
)
from .tools import ToolDescriptions

Marker: TypeAlias = (
    Int | Float | OneOf | TextValue | Component | Choice | FileText | JsonField | SkillLibrary | ToolDescriptions
)

ParamKind = Literal["int", "float", "one_of", "choice", "text", "skill_library"]


@dataclass(frozen=True)
class FileSource:
    """Where a file-backed value lives."""

    path: Path
    pointer: str | None
    as_path: bool


@dataclass(frozen=True)
class ParamInfo:
    """One flat key of the space.

    `active_when` is `(choice key, label)` when the key exists only under one alternative of a
    `choice()`, else None. E.g. `cm=choice(recent=component(keep_recent, preserve_recent=Int(2, 20)),
    summary=component(...))` gives `cm` (always active) and `cm.recent.preserve_recent` with
    `active_when=("cm", "recent")`. When a proposal switches `cm` to `summary`, `Space.complete`
    drops `cm.recent.preserve_recent` (if it were kept, it would change the candidate id without
    changing the agent) and fills the keys `summary` brings in. Validation, TPE, the score model's
    design, and `Nested` read it too. Conditions are one level deep, since
    `component()` takes no nested markers. Text keys can't sit under a `choice()`, so theirs is
    always None.

    `min_value` / `max_value` are the inclusive bounds of an `Int` / `Float`. Fields after `default`
    default to None (`log` to False), so each kind sets only its own.
    """

    key: str
    name: str
    kind: ParamKind
    default: Value
    min_value: float | None = None
    max_value: float | None = None
    log: bool = False
    options: tuple[Value, ...] | None = None
    size_cap: int | None = None
    edit_instructions: str | None = None
    active_when: tuple[str, str] | None = None
    source: FileSource | None = None


class Space:
    """Flattens markers into dotted keys and knows which keys are active under which values.

    `values` is a candidate's values: flat key -> typed value, e.g.
    `{"manager": "Window", "manager.Window.size": 40}`.
    """

    def __init__(self, markers: Mapping[str, Marker]):
        """Flatten the markers; components were already probed by `component()`.

        A bare component counts as a one-alternative choice. Every default must pass `validate`, so
        the baseline always does.

        Raises:
            TypeError: No markers, a name that is empty or contains `.` or `/`, an unknown marker
                type, a marker with no default, a default that fails `validate` (e.g. a text
                default over its size cap), two file markers on the same text (a `FileText`'s
                or a skill's file declared again, or two `JsonField`s on one field or one inside
                the other), or a file marker or another `SkillLibrary` inside a `SkillLibrary(curate=True)`
                (each of its versions replaces the whole directory).
        """
        if not markers:
            raise TypeError("nothing to optimize: declare at least one marker")
        self._markers: dict[str, Marker] = {}
        self._params: dict[str, ParamInfo] = {}
        self._files: dict[str, FileText | JsonField | _SkillFile] = {}  # file-backed key -> its marker
        self._libraries: dict[str, SkillLibrary] = {}  # a curated library's key -> its marker
        self._library_problems: dict[tuple[str, str], str | None] = {}  # (key, version) -> its problem, once
        for name, marker in markers.items():
            if not isinstance(name, str) or not name or "." in name or "/" in name:
                raise TypeError(f"declared name {name!r} must be a non-empty string without '.' or '/'")
            if isinstance(marker, Component):
                marker = choice(marker)
            if not isinstance(marker, Marker):
                raise TypeError(f"{name}: {type(marker).__name__} is not a marker")
            self._markers[name] = marker
            files: dict[str, FileText | JsonField | _SkillFile]
            if isinstance(marker, SkillLibrary):
                files = {f"{name}/{relative}": member for relative, member in marker._members.items()}
                if marker.curate:
                    self._libraries[name] = marker
            else:
                files = {name: marker} if isinstance(marker, (FileText, JsonField)) else {}
            for info in _flatten(name, marker):
                if info.key in files:
                    _check_no_overlap(info.key, files[info.key], self._files)
                    self._files[info.key] = files[info.key]
                problem = self._problem(info, info.default)
                if problem is not None:
                    raise TypeError(f"invalid default: {problem}")
                self._params[info.key] = info
        for key, library in self._libraries.items():
            inside = [k for k, m in self._files.items() if m.path.is_relative_to(library.path)]
            inside += [
                k
                for k, other in self._libraries.items()
                if k != key and (other.path.is_relative_to(library.path) or library.path.is_relative_to(other.path))
            ]
            if inside:
                raise TypeError(
                    f"{key}: {inside[0]} is inside the curated library {library.path}, whose every version "
                    "replaces the whole directory; declare it outside the library, or drop curate=True"
                )
        # Folders a candidate's copy holds (a SkillLibrary's whole directory); fixed by the declaration,
        # so every copy has one layout.
        self._copy_folders = _outer_folders(
            [
                *(m.copied if isinstance(m, _SkillFile) else m.path.parent for m in self._files.values()),
                *(library.path for library in self._libraries.values()),
            ]
        )
        self._copies_files = bool(self._libraries) or any(
            isinstance(m, _SkillFile) or (isinstance(m, FileText) and m.as_path) for m in self._files.values()
        )

    def params(self) -> list[ParamInfo]:
        """Every flat key, in declaration order, a choice before its sub-keys.

        Includes the keys under alternatives that aren't chosen by default.
        """
        return list(self._params.values())

    def param(self, key: str) -> ParamInfo:
        """One flat key's info; an unknown key raises `KeyError` naming the known keys."""
        if key not in self._params:
            raise KeyError(f"{key!r} is not a key of this space; keys: {sorted(self._params)}")
        return self._params[key]

    def is_active(self, key: str, values: Values) -> bool:
        """Whether a key is active.

        A key under an alternative is active only if its choice selects that alternative.

        Args:
            key: A flat key.
            values: The candidate's values; a missing choice counts as its default.

        Returns:
            Whether `key` is active under the alternatives chosen in `values`.
        """
        info = self.param(key)
        while info.active_when is not None:
            condition_key, label = info.active_when
            condition = self._params[condition_key]
            if values.get(condition_key, condition.default) != label:
                return False
            info = condition
        return True

    def complete(
        self, values: Values, *, fill: Callable[[str], tuple[Value, str] | None] | None = None
    ) -> dict[str, Value]:
        """Drop keys inactive under the chosen alternatives and fill missing active keys.

        Keys are taken in declaration order, so a filled choice decides which of its sub-keys are
        active. Unknown keys are kept, so `validate` reports them instead of a typo vanishing. A
        `Float` value of -0.0 becomes 0.0, and a `JsonField` value held as JSON text (an array, an
        object, or null) is rewritten as its JSON text is written to the file ("[1,2]" and "[1, 2]"
        become one text), so one agent gets one candidate id.

        Args:
            values: The candidate's values.
            fill: `fill(key) -> (value, source id)` for a missing active key, or None to use its
                default; a tuple because None is a valid value.
        """
        completed: dict[str, Value] = {}
        for key, info in self._params.items():
            # A choice comes before its sub-keys, so `completed` already holds every condition.
            if not self.is_active(key, completed):
                continue
            if key in values:
                value = values[key]
                if key in self._files:
                    value = self._files[key]._canonical(value)
            else:
                filled = fill(key) if fill is not None else None
                value = info.default if filled is None else filled[0]
            # `+ 0.0` turns a Float's -0.0 into 0.0, whatever its source, so both get the same candidate id.
            completed[key] = value + 0.0 if info.kind == "float" and type(value) is float else value
        completed.update({key: value for key, value in values.items() if key not in self._params})
        return completed

    def validate(self, values: Values) -> None:
        """Check bounds, size caps, formats, active keys, and that nothing is missing.

        Types are strict, so equal candidates hash alike: `Int` takes an int (not a bool), `Float` a
        float (not an int), and `OneOf` compares type and value.

        Raises:
            ValueError: Listing every problem.
        """
        problems: list[str] = []
        unknown = sorted(key for key in values if key not in self._params)
        if unknown:
            problems.append(f"not keys of this space: {unknown}")
        known = [key for key in values if key in self._params]
        inactive = sorted(key for key in known if not self.is_active(key, values))
        if inactive:
            problems.append(f"inactive under the chosen alternatives: {inactive}")
        missing = sorted(key for key in self._params if key not in values and self.is_active(key, values))
        if missing:
            problems.append(f"missing: {missing}")
        for key in known:
            problem = self._problem(self._params[key], values[key])
            if problem is not None:
                problems.append(problem)
        if problems:
            raise ValueError("invalid values: " + "; ".join(problems))

    def resolve(self, name: str, values: Values, workspace: Path | None) -> Any:
        """What the factory receives for one declared name: a fresh component, a value, or a path.

        - A choice: a new instance of the chosen component, e.g. `Summary(ratio=0.5)`, or a deep
          copy of the chosen fixed value.
        - `tool_descriptions`: new copies of the tools with the candidate's descriptions.
        - `FileText(as_path=True)`: the path of the file inside `workspace`, or the original path
          when `workspace` is None (the plain call).
        - `SkillLibrary`: the path of the directory inside `workspace`, or the original directory
          when `workspace` is None. With `curate=True` the copy holds the value's version.
        - `JsonChoice`: the chosen option decoded from its canonical JSON text, e.g. `["read"]`.
        - Any other marker: the value itself, e.g. `0.2` or the prompt text.

        `values` must already pass `validate`; nothing is checked here. A component's fixed kwargs
        and a fixed alternative are deep-copied on every call (see `component()`). Each call copies
        on its own, so an object two declared names both hold becomes one copy per name.

        Args:
            name: A declared name (`"manager"`), not a flat key (`"manager.Summary.ratio"`).
            values: The candidate's values.
            workspace: The candidate's copy, or None when no value reaches the agent as a path.
        """
        if name not in self._markers:
            raise KeyError(f"{name!r} is not a declared name; declared: {list(self._markers)}")
        marker = self._markers[name]
        if isinstance(marker, Choice):
            label = cast(str, values[name])
            alternative = marker.alternatives[label]
            if not isinstance(alternative, Component):
                return copy.deepcopy(alternative)
            return alternative.build({arg: values[f"{name}.{label}.{arg}"] for arg in alternative.tunable})
        if isinstance(marker, ToolDescriptions):
            return marker.build({tool: cast(str, values[f"{name}.{tool}"]) for tool in marker.tools})
        if isinstance(marker, SkillLibrary) or (isinstance(marker, FileText) and marker.as_path):
            return marker.path if workspace is None else workspace / _location_in_copy(self._copy_folders, marker.path)
        if isinstance(marker, JsonChoice):
            return json.loads(cast(str, values[name]))
        return values[name]

    def create_candidate_copy(self, values: Values, directory: Path) -> Path:
        """Copy each file-backed value's folder into `directory`, then write every active file-backed key.

        Each source folder goes to `directory/<short hash of its original path>/<folder name>/`, so it
        keeps its name; a folder inside another is copied once, as part of the outer one. Each active
        key is written by its marker's `write()`, so the copy holds the candidate's values even if a source file changed
        since declaration; a file that already holds its value keeps the original bytes. Built in a
        temp folder and renamed into place, with a marker file holding the sha256 of its file-backed values,
        so a second call with the same values returns at once and one with other values raises. An
        empty `directory` is replaced; concurrent calls for the same values all succeed. Originals are
        never written: files are replaced rather than written through, and a folder containing
        `directory` (e.g. the run directory under the project) is left out of the copy. A symlink
        leads where the original's leads, into the copy when that is copied too.

        Args:
            values: The candidate's values; must already pass `validate`.
            directory: The candidate's copy, `<run>/candidates/<id>/optimization_files/`.

        Returns:
            `directory`.

        Raises:
            FileExistsError: `directory` holds another candidate's copy, or files that aren't a copy.
        """
        key = self._copy_key(values)
        if self._has_copy(directory, key):
            return directory
        directory.parent.mkdir(parents=True, exist_ok=True)
        building = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
        try:
            destinations = (building.resolve(), directory.resolve())
            libraries = {library.path for library in self._libraries.values()}
            for folder in self._copy_folders:
                if folder in libraries:  # written from its version below
                    continue
                shutil.copytree(
                    folder, building / _folder_in_copy(folder), symlinks=True, ignore=_ignore_containing(destinations)
                )
            _make_folders_writable(building)  # a read-only source folder would block the writes below
            for library_key, library in self._libraries.items():
                target = building / _location_in_copy(self._copy_folders, library.path)
                if target.is_symlink() or target.is_file():
                    target.unlink()
                elif target.exists():
                    shutil.rmtree(target)
                target.mkdir(parents=True)
                for relative, file in _library_files(library._version(cast(str, values[library_key]))):
                    (target / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, target / relative)
                    shutil.copymode(file, target / relative)
            for folder in self._copy_folders:
                _relink(building, folder, self._copy_folders)
            for info in self._params.values():
                if info.key not in self._files or not self.is_active(info.key, values):
                    continue
                target = building / _location_in_copy(self._copy_folders, cast(FileSource, info.source).path)
                marker, value = self._files[info.key], values[info.key]
                if isinstance(marker, JsonField):
                    marker.write(value, target)  # a number or boolean is written as one, not as its str()
                else:
                    marker.write(str(value), target)
            (building / _COPY_MARKER).write_bytes(key.encode("ascii"))  # last: only a finished copy has it
        except BaseException:
            shutil.rmtree(building, ignore_errors=True)
            raise
        try:
            os.rename(building, directory)
        except OSError:
            shutil.rmtree(building, ignore_errors=True)
            # Another call finished first: fine if it holds these values, else this raises.
            if not self._has_copy(directory, key):
                raise
        return directory

    def _copy_key(self, values: Values) -> str:
        """sha256 of the canonical JSON of the active file-backed values: what a copy holds."""
        held = {k: values[k] for k in [*self._files, *self._libraries] if k in values and self.is_active(k, values)}
        canonical = json.dumps(held, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _has_copy(self, directory: Path, key: str) -> bool:
        """True when `directory` already holds the copy for `key`; False when the caller should build it.

        Removes an empty `directory`. A copy only arrives by rename with its marker inside, so a folder
        that isn't empty either holds a copy or holds files that aren't one. Raises `FileExistsError`
        when it holds another candidate's copy or files that aren't a copy.
        """
        held = _read_marker(directory)
        if held is None:
            try:
                directory.rmdir()
                return False
            except FileNotFoundError:
                return False  # missing, or another call removed the empty folder
            except OSError:
                if not directory.is_dir():
                    raise FileExistsError(f"{directory} exists and is not a folder") from None
                held = _read_marker(directory)  # not empty: another call's copy may have just landed
                if held is None:
                    raise FileExistsError(
                        f"{directory} exists and is not a candidate copy; pass an empty or new folder"
                    ) from None
        if held != key:
            raise FileExistsError(f"{directory} holds another candidate's copy; use one folder per candidate")
        return True

    def _render_files(self, values: Values) -> dict[Path, str]:
        """Each file-backed file's whole text under `values`, in memory, in declaration order.

        Every key on a file is rendered, changed or not, so two candidates' texts of one JSON file are
        formatted alike and differ only where their values do.
        """
        texts: dict[Path, str] = {}
        for info in self._params.values():
            if info.key not in self._files or not self.is_active(info.key, values):
                continue
            marker, value = self._files[info.key], values[info.key]
            path = cast(FileSource, info.source).path
            text = texts.get(path, marker._original())
            texts[path] = (
                marker._render(value, text) if isinstance(marker, JsonField) else marker._render(str(value), text)
            )
        return texts

    def _render_libraries(self, values: Values) -> dict[Path, bytes]:
        """Each curated library's files under `values`: the file's path in the declared directory -> its bytes."""
        files: dict[Path, bytes] = {}
        for key, library in self._libraries.items():
            for relative, file in _library_files(library._version(cast(str, values[key]))):
                files[library.path / relative] = file.read_bytes()
        return files

    def _use_library_store(self, store: Path) -> None:
        """Keep every curated library's versions under `store / <key>` (`<run>/skill_libraries/<key>`).

        Each library then knows only its baseline and the versions already there (a resumed run's), so
        another run's versions are forgotten; the declared directory is stored as the baseline's version.

        Raises:
            ValueError: `store` is inside a curated library (its files would become part of every version),
                or a declared directory changed since declaration (its version isn't the baseline's value) or
                can't be read.
        """
        for key, library in self._libraries.items():
            self._check_store_outside(key, store)
            try:
                value = _library_value(library.path)
            except (OSError, ValueError) as error:
                raise ValueError(f"{key}: {error}") from error
            if value != library.default:
                raise ValueError(
                    f"{key}: {library.path} changed since it was declared ({library.default} then, {value} now); "
                    "declare it again"
                )
            library._use_store(store / key)
            library._store(library.path, store / key)

    def _check_store_outside(self, key: str, store: Path) -> None:
        """Raise `ValueError` when `store` (a run's folder, or a folder of runs) is inside the curated library `key`."""
        library = self._libraries[key]
        if store.resolve().is_relative_to(library.path):
            raise ValueError(
                f"{key}: the run folder {store} is inside the curated library {library.path}, so the run's own "
                "files would become part of every version; pass a base_dir outside it"
            )

    def library_path(self, key: str, value: str) -> Path:
        """The folder holding version `value` of the curated `SkillLibrary` `key`, e.g. a parent's library.

        Read it, never change it: a version is shared by every candidate holding it. To propose a new
        version, copy it elsewhere, edit the copy, and store it with `ProposalRequest.store_library`.

        Raises:
            KeyError: `key` is not a `SkillLibrary(curate=True)`, or no run has stored `value` here.
        """
        if key not in self._libraries:
            raise KeyError(f"{key!r} is not a SkillLibrary(curate=True); curated: {list(self._libraries)}")
        return self._libraries[key]._version(value)

    def _store_library(self, key: str, folder: Path, store: Path) -> str:
        """Store `folder` as a version of the curated library `key` under `store / <key>` and return its value.

        Raises:
            KeyError: `key` is not a curated library.
            ValueError: `folder` can't be stored (a symlink loop, an unreadable file).
        """
        if key not in self._libraries:
            raise KeyError(f"{key!r} is not a SkillLibrary(curate=True); curated: {list(self._libraries)}")
        return self._libraries[key]._store(folder, store / key)

    def _problem(self, info: ParamInfo, value: Any) -> str | None:
        """A one-line problem with one value, including a file marker's format check, or None.

        A file-backed value is checked as `complete` stores it, so a value that passes here also
        passes once completed (e.g. compact JSON that the stored 2-space indent puts over `size_cap`).
        A curated library's version is checked once per value: versions are never changed.
        """
        if info.kind == "skill_library":
            if not isinstance(value, str):
                return f"{info.key}: expected a skill library version (str), got {type(value).__name__}"
            if (info.key, value) not in self._library_problems:
                try:
                    folder = self._libraries[info.key]._version(value)
                except KeyError as error:  # not cached: a resumed run may register it later
                    return f"{info.key}: {error.args[0]}"
                try:
                    problems = _library_problems(folder, info.size_cap)
                except OSError as error:
                    problems = [f"can't read version {value}: {error}"]
                self._library_problems[(info.key, value)] = f"{info.key}: {'; '.join(problems)}" if problems else None
            return self._library_problems[(info.key, value)]
        if info.key in self._files:
            value = self._files[info.key]._canonical(value)
        problem = _check_value(info, value)
        if problem is None and info.key in self._files:
            format_problem = self._files[info.key]._format_problem(value)
            if format_problem is not None:
                problem = f"{info.key}: {format_problem}"
        return problem


# ---- Private helpers: markers -> ParamInfo, and the per-value check ---------


_NO_DEFAULT = "pass default=, or under tunable give the wrapped parameter a default"


def _flatten(name: str, marker: Marker) -> list[ParamInfo]:
    """The typed keys one declared marker expands into, a choice before its sub-keys."""
    if isinstance(marker, (Int, Float)):
        return [_number(name, name, marker, None)]
    if isinstance(marker, OneOf):
        return [_one_of(name, name, marker, None)]
    if isinstance(marker, TextValue):
        if marker.default is None:
            raise TypeError(f"{name}: TextValue has no default; {_NO_DEFAULT}")
        return [_text(name, name, marker.default, marker.size_cap, marker.edit_instructions)]
    if isinstance(marker, Choice):
        labels = tuple(marker.alternatives)
        infos = [ParamInfo(name, name, "choice", labels[0], options=labels)]
        for label, alternative in marker.alternatives.items():
            if isinstance(alternative, Component):
                for arg, tunable in alternative.tunable.items():
                    key, condition = f"{name}.{label}.{arg}", (name, label)
                    if isinstance(tunable, OneOf):
                        infos.append(_one_of(key, name, tunable, condition))
                    else:
                        infos.append(_number(key, name, tunable, condition))
        return infos
    if isinstance(marker, ToolDescriptions):
        infos = []
        for tool_name, tool in marker.tools.items():
            description = tool.tool_spec["description"]
            cap = max(800, 3 * len(description)) if marker.size_cap is None else marker.size_cap
            infos.append(_text(f"{name}.{tool_name}", name, description, cap, marker.edit_instructions))
        return infos
    if isinstance(marker, FileText):
        source = FileSource(marker.path, None, marker.as_path)
        return [_text(name, name, marker.default, marker.size_cap, marker.edit_instructions, source)]
    if isinstance(marker, JsonField):
        source = FileSource(marker.path, marker.pointer, False)
        if isinstance(marker._typed, OneOf):
            return [_one_of(name, name, marker._typed, None, source)]
        if marker._typed is not None:
            return [_number(name, name, marker._typed, None, source)]
        return [_text(name, name, cast(str, marker.default), marker.size_cap, marker.edit_instructions, source)]
    if isinstance(marker, SkillLibrary) and marker.curate:
        return [
            ParamInfo(
                name,
                name,
                "skill_library",
                marker.default,
                size_cap=marker.size_cap,
                edit_instructions=marker.edit_instructions,
                source=FileSource(marker.path, None, True),
            )
        ]
    if isinstance(marker, SkillLibrary):
        return [
            _text(
                f"{name}/{relative}",
                name,
                member.default,
                member.size_cap,
                member.edit_instructions,
                FileSource(member.path, None, True),
            )
            for relative, member in marker._members.items()
        ]
    raise TypeError(f"{name}: {type(marker).__name__} can't be declared yet")


def _number(
    key: str, name: str, marker: Int | Float, active_when: tuple[str, str] | None, source: FileSource | None = None
) -> ParamInfo:
    if marker.default is None:
        raise TypeError(f"{key}: {type(marker).__name__} has no default; {_NO_DEFAULT}")
    kind: ParamKind = "int" if isinstance(marker, Int) else "float"
    return ParamInfo(
        key,
        name,
        kind,
        marker.default,
        min_value=marker.min_value,
        max_value=marker.max_value,
        log=marker.log,
        active_when=active_when,
        source=source,
    )


def _one_of(
    key: str, name: str, marker: OneOf, active_when: tuple[str, str] | None, source: FileSource | None = None
) -> ParamInfo:
    default = marker.options[0] if marker.default is _UNSET else marker.default
    return ParamInfo(
        key, name, "one_of", default, options=tuple(marker.options), active_when=active_when, source=source
    )


def _text(
    key: str,
    name: str,
    default: str,
    size_cap: int | None,
    edit_instructions: str | None,
    source: FileSource | None = None,
) -> ParamInfo:
    cap = _default_size_cap(default) if size_cap is None else size_cap
    return ParamInfo(key, name, "text", default, size_cap=cap, edit_instructions=edit_instructions, source=source)


def _check_no_overlap(
    key: str,
    marker: FileText | JsonField | _SkillFile,
    declared: Mapping[str, FileText | JsonField | _SkillFile],
) -> None:
    """Raise `TypeError` if `marker` edits text another declared file marker edits too."""
    # Every marker's path is already resolved (FileText and JsonField resolve theirs, and a skill's file and
    # folder are never symlinks), but a case-insensitive file system keeps the casing it was given, so paths
    # that differ are compared as files too.
    for other_key, other in declared.items():
        if other.path != marker.path and not os.path.samefile(other.path, marker.path):
            continue
        if isinstance(marker, JsonField) and isinstance(other, JsonField):
            shorter, longer = sorted((marker._tokens, other._tokens), key=len)
            if longer[: len(shorter)] != shorter:
                continue
            raise TypeError(
                f"{key}: {marker.pointer!r} and {other_key}'s {other.pointer!r} are the same field of {marker.path} "
                "or one is inside the other"
            )
        raise TypeError(f"{key}: {marker.path} is already declared by {other_key}; a whole file's text can't be shared")


def _check_value(info: ParamInfo, value: Any) -> str | None:
    """A one-line problem with one value, or None; text values are described by length only."""
    key = info.key
    if info.kind in ("int", "float"):
        expected = int if info.kind == "int" else float
        if type(value) is not expected:
            return f"{key}: expected {expected.__name__}, got {value!r}"
        if not cast(float, info.min_value) <= value <= cast(float, info.max_value):  # numbers always have bounds
            return f"{key}: {value!r} is outside [{info.min_value!r}, {info.max_value!r}]"
        return None
    if info.kind in ("one_of", "choice"):
        if not _is_option(value, info.options or ()):
            return f"{key}: {value!r} is not one of {list(info.options or ())!r}"
        return None
    if not isinstance(value, str):
        return f"{key}: expected str, got {type(value).__name__}"
    if info.size_cap is not None and len(value) > info.size_cap:
        return f"{key}: {len(value)} characters, over the size_cap of {info.size_cap}"
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate: no candidate id or file could hold it
        return f"{key}: not valid Unicode text (contains a lone surrogate)"
    return None


# ---- Private helpers: the candidate copy -------------------------------------

# Written last into a finished copy: the sha256 of the file-backed values it holds.
_COPY_MARKER = ".candidate-copy"


def _read_marker(directory: Path) -> str | None:
    """The values key a finished copy at `directory` holds, or None when there is no finished copy.

    Windows can refuse to open the marker for a moment while another call's copy is being renamed into
    place (`PermissionError`), so that is retried for up to about a second before it is raised.
    """
    for attempt in range(7):
        try:
            return (directory / _COPY_MARKER).read_bytes().decode("ascii")
        except (FileNotFoundError, NotADirectoryError):
            return None
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.01 * 2**attempt)
    return None


def _relink(building: Path, folder: Path, folders: tuple[Path, ...]) -> None:
    """Point each symlink in `folder`'s copy where the original link leads.

    `copytree(symlinks=True)` copies a link's text, so a relative link out of the folder would lead
    nowhere in the copy, and the candidate would lose a skill or file the baseline reads through it.
    A link leading into a copied folder points at the copy (relative, so the copy can be renamed into
    place), else at the original's real path.
    """
    copy = building / _folder_in_copy(folder)
    for here, dirs, files in os.walk(copy):  # never descends into a symlinked folder
        for name in dirs + files:
            link = Path(here, name)
            if not link.is_symlink():
                continue
            real = Path(os.path.realpath(folder / link.relative_to(copy)))
            try:
                target = os.path.relpath(building / _location_in_copy(folders, real), link.parent)
            except KeyError:  # outside every copied folder
                target = str(real)
            if os.readlink(link) != target:
                link.unlink()
                os.symlink(target, link, target_is_directory=real.is_dir())


def _make_folders_writable(root: Path) -> None:
    """Give the owner write access to every folder under `root`, which `copytree` copied with its mode."""
    for folder, _, _ in os.walk(root):
        mode = os.stat(folder).st_mode
        if not mode & stat.S_IWUSR:
            os.chmod(folder, mode | stat.S_IWUSR)
