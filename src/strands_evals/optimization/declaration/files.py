"""File-backed markers; `Space.create_candidate_copy` calls their `write()`."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

from strands import Skill

from ...types.optimization import Value
from .markers import (
    Float,
    Int,
    JsonChoice,
    OneOf,
    _check_positive_int,
    _check_str,
    _fill_default,
    _is_finite_number,
    _is_int,
    _Marker,
)


class FileText(_Marker):
    """Text whose source of truth is a file; the baseline is the file's content.

    With `as_path=True` the factory receives the path of the candidate's copy instead of the text.
    The file is read once, at declaration, as UTF-8 and kept byte for byte (line endings included).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        size_cap: int | None = None,
        as_path: bool = False,
        edit_instructions: str | None = None,
    ):
        """Declare a file's text as tunable.

        Args:
            path: The file whose text is the baseline; a relative path is taken from the current
                working directory.
            size_cap: Max characters; None means `max(2000, 3 * len(baseline))`.
            as_path: Pass the path of the candidate's copy instead of the text.
            edit_instructions: Shown to the proposer next to this value.

        Raises:
            FileNotFoundError: `path` is not a file.
            TypeError: `size_cap` isn't a positive integer, `edit_instructions` isn't a str,
                `as_path` isn't a bool, or the file isn't UTF-8 text.
        """
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        if not isinstance(as_path, bool):
            raise TypeError(f"FileText as_path must be a bool, got {as_path!r}")
        self.path = _existing_file(path, "FileText")
        self.default = _read_text(self.path, "FileText")
        self.size_cap = size_cap
        self.as_path = as_path
        self.edit_instructions = edit_instructions

    def write(self, value: str, target: Path) -> None:
        """Replace the text of `target`, this value's file inside the copy.

        A `target` that already holds `value` is left untouched, so its bytes stay the original's.

        Args:
            value: The candidate's text.
            target: This value's file inside the copy.
        """
        if target.is_file() and target.read_bytes() == value.encode("utf-8"):
            return
        _write_text_atomically(target, value)

    def _original(self) -> str:
        """The whole file's text at declaration."""
        return self.default

    def _render(self, value: str, text: str) -> str:
        """The whole file's text with `value` applied to `text`."""
        return value

    def _canonical(self, value: Any) -> Any:
        """The value as is: a file's text has no other form."""
        return value

    def _format_problem(self, value: str) -> str | None:
        """A one-line format problem with `value`, or None."""
        return None


class JsonField(_Marker):
    """One field of a JSON file, addressed by JSON pointer (RFC 6901).

    The field's value in the file is the baseline, and its kind decides the key's:

    - a number needs the `Int` or `Float` to search it with, which holds its bounds:
      `JsonField("agent.json", "/temperature", Float(0.0, 1.0))`.
    - a boolean is a `OneOf(False, True)`.
    - a string is a text value, its text.
    - an array, an object, or null is a text value holding its JSON text (2-space indent). A proposed
      value must parse as JSON of the baseline's kind (a null baseline takes any kind);
      `Space.complete` rewrites it in that form, so "[1,2]" and "[1, 2]" are one candidate.

    A `OneOf` may also be given for a string, a number, a boolean, or null, to search it among those
    options. The factory receives the key's value: the number, the boolean, the text, or the JSON
    text. Writing a changed field rewrites the whole file as JSON with a 2-space indent.
    """

    def __init__(
        self,
        path: str | Path,
        pointer: str,
        marker: Int | Float | OneOf | None = None,
        *,
        size_cap: int | None = None,
        edit_instructions: str | None = None,
    ):
        """Declare one JSON field as tunable.

        Args:
            path: The JSON file; a relative path is taken from the current working directory.
            pointer: JSON pointer to the field, e.g. "/agent/system_prompt".
            marker: The `Int`, `Float`, or `OneOf` to search the field with, without `default=` (the
                file's value is the baseline); required for a number. None for a boolean is
                `OneOf(False, True)`, and for any other field a text value.
            size_cap: Max characters of a text value; None means `max(2000, 3 * len(baseline))`.
            edit_instructions: Shown to the proposer next to a text value.

        Raises:
            FileNotFoundError: `path` is not a file.
            TypeError: `size_cap` isn't a positive integer, `edit_instructions` isn't a str, the
                file isn't UTF-8 JSON, `pointer` isn't a JSON pointer to an existing field, a number
                has no marker, `marker` isn't an `Int`, `Float`, or `OneOf` or is a `JsonChoice`, has a
                `default=`, is given for an array or object, or doesn't fit the file's value (a `Float`
                takes an integer only up to 2**53, which it holds exactly), or `size_cap` or
                `edit_instructions` is given for a key that isn't text.
        """
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        self.path = _existing_file(path, "JsonField")
        self.pointer = pointer
        self._tokens = _parse_pointer(pointer)
        self._text = _read_text(self.path, "JsonField")
        try:
            document = _loads(self._text)
        except ValueError as error:
            raise TypeError(f"JsonField: {self.path} is not valid JSON: {error}") from error
        field = _get(document, self._tokens, pointer, self.path)
        self._is_text = isinstance(field, str)
        self._kind = _json_kind(field)
        where = f"JsonField: {pointer!r} in {self.path}"
        if marker is None and self._kind == "number":
            raise TypeError(
                f"{where} is a number ({field!r}); pass the Int or Float to search it with, "
                "e.g. JsonField(path, pointer, Float(0.0, 1.0))"
            )
        if marker is None and self._kind == "boolean":
            marker = OneOf(False, True)
        # The marker the key is checked and searched as; None for a text value.
        self._typed: Int | Float | OneOf | None = None
        if marker is not None:
            if not isinstance(marker, (Int, Float, OneOf)):
                raise TypeError(f"{where}: marker must be an Int, Float, or OneOf, got {type(marker).__name__}")
            if isinstance(marker, JsonChoice):  # its options are JSON text, which would be written as strings
                raise TypeError(f"{where}: marker must be a OneOf of the field's values, not a JsonChoice")
            if marker._has_default():
                raise TypeError(f"{where}: the file's value is the baseline; pass the marker without default=")
            if size_cap is not None or edit_instructions is not None:
                raise TypeError(f"{where}: size_cap and edit_instructions apply only to a text value")
            if self._kind in ("array", "object"):
                raise TypeError(
                    f"{where} is a JSON {self._kind}; a marker applies to a string, number, boolean, or null"
                )
            if field is None and not isinstance(marker, OneOf):
                raise TypeError(f"{where} is null, which only a OneOf listing None can hold")
            if isinstance(marker, Float) and _is_int(field) and abs(field) > 2**53:
                raise TypeError(
                    f"{where} holds {field}, beyond 2**53, where a float stops holding every integer; use an Int"
                )
            self._typed = _fill_default(marker, field, where=where, source="the file's value")
        self.default: Value = (
            self._typed.default if self._typed is not None else field if self._is_text else _dumps(field)
        )
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions

    def write(self, value: Value, target: Path) -> None:
        """Set the field at the pointer to `value`; JSON text is parsed, any other value set as is.

        A `target` whose field already equals `value` is left untouched, so its bytes (formatting
        included) stay the original's.

        Args:
            value: The key's value: a text, number, boolean, or `OneOf` option as is, or the JSON text
                of an array, an object, or null without a marker.
            target: The JSON file inside the copy.

        Raises:
            TypeError: The file changed since declaration: it is gone, is no longer valid JSON, or no
                longer has a field at the pointer. The message names the original file, not the copy.
        """
        if not target.is_file():
            raise TypeError(f"JsonField: {self.path} no longer exists (changed since declaration)")
        try:
            text = target.read_bytes().decode("utf-8")
            _loads(text)
        except ValueError as error:  # UnicodeDecodeError included
            raise TypeError(
                f"JsonField: {self.path} is no longer valid JSON (changed since declaration): {error}"
            ) from error
        if self._holds(value, text):
            return
        _write_text_atomically(target, self._render(value, text))

    def _holds(self, value: Value, text: str) -> bool:
        """Whether the field at the pointer in `text` already equals `value` (same JSON, same type).

        A `float` key also matches an integer in the file, e.g. 1.0 and the 1 of `{"temperature": 1}`.
        """
        try:
            field = _get(_loads(text), self._tokens, self.pointer, self.path)
        except (TypeError, ValueError):
            return False
        # A marker first: a `OneOf` on a string field may also list numbers, booleans, or None.
        if self._typed is not None:
            same_type = type(field) is type(value) or (isinstance(self._typed, Float) and _is_finite_number(field))
            return same_type and field == value
        if self._is_text:
            return isinstance(field, str) and field == value
        new = self._json(value)
        return not isinstance(field, str) and _dumps(field) == _dumps(new)

    def _json(self, value: Value) -> Any:
        """The value to set at the pointer: a JSON-text value parsed, any other value as is.

        Raises:
            ValueError: A JSON-text value that isn't valid JSON.
        """
        if self._is_text or self._typed is not None:
            return value
        return _loads(cast(str, value))

    def _original(self) -> str:
        """The whole file's text at declaration."""
        return self._text

    def _render(self, value: Value, text: str) -> str:
        """The whole file's text with the field at the pointer set to `value`.

        A field already holding `value` is left as it is, so a `float` key equal to the file's integer
        keeps the integer, as `write` keeps it in the copy.
        """
        document = _loads(text)
        # Only to raise when the file lost the field since declaration.
        _get(document, self._tokens, self.pointer, self.path)
        if not self._holds(value, text):
            _set(document, self._tokens, self._json(value))
        return _dumps(document) + "\n"

    def _canonical(self, value: Any) -> Any:
        """A JSON-text value as `_dumps` writes it, so equal JSON gives one candidate id.

        E.g. "[1,2]" and " [1, 2]" become one text. Object key order is kept, as written to the file.
        A text, number, or boolean, and a value that isn't valid JSON (left for `_format_problem`), are
        returned as is.
        """
        if self._is_text or self._typed is not None or not isinstance(value, str):
            return value
        try:
            return _dumps(_loads(value))
        except ValueError:
            return value

    def _format_problem(self, value: Value) -> str | None:
        """A one-line format problem with `value`, or None.

        A JSON-text value must parse as JSON of its baseline's kind (an array for an array, an object
        for an object); a `null` baseline takes any kind. A number or boolean is checked by `Space`
        against its bounds or options instead.
        """
        if self._is_text or self._typed is not None:
            return None
        try:
            parsed = _loads(cast(str, value))
            _dumps(parsed)  # e.g. 1e400 parses as infinity, which no JSON file can hold
        except ValueError as error:
            return f"not valid JSON ({error})"
        kind = _json_kind(parsed)
        if self._kind != "null" and kind != self._kind:
            return f"expected a JSON {self._kind} like the file's {self.default}, got {value} ({kind})"
        return None


class SkillLibrary(_Marker):
    """A directory of skills; each skill's `SKILL.md` text is editable.

    The first argument is the path of the folder the agent loads its skills from, the same path
    passed to `AgentSkills`; the declared name (`skills=` below) is the factory's parameter:

        skills/                    # SkillLibrary("skills")
          triage/SKILL.md          # key skills/triage/SKILL.md
          billing/SKILL.md         # key skills/billing/SKILL.md

        @tunable(skills=SkillLibrary("skills"))
        def create_agent(skills: Path) -> Agent:
            return Agent(plugins=[AgentSkills(skills=skills)])  # the candidate's copy of skills/

    The skills are found as the Strands skills runtime finds them: the directory itself when it holds
    a `SKILL.md` (or `skill.md`), else each subdirectory that does. Each `SKILL.md` is one text value,
    keyed `<declared name>/<path relative to the library>`, e.g. `skills/triage/SKILL.md`. Other files
    (references, scripts) are copied with the library but not edited; a `FileText` or `JsonField` may
    declare one of them.

    To tune only some skills of a library, name them: `SkillLibrary("skills", only=("triage",))`
    tunes `skills/triage/SKILL.md` and copies the other skills as they are, never edited, so the
    factory loads the library from the same path as without `only`.

    A `SKILL.md` must open with a YAML frontmatter block (between `---` lines) holding a non-empty
    `name` and `description`, parsed as the Strands skills runtime parses it, and a proposed text
    must keep the baseline's `name`, so the skill keeps its identity. The factory receives the path of
    this directory in the candidate's copy (the original directory in the plain call); the copy keeps
    the directory's name, which the runtime checks against a skill's `name`.

    With `curate=True` the whole library is one value instead, keyed by the declared name, so a
    proposal can also add skills and remove them. A value names one version of the library,
    `skill_libraries/<16 hex>`, the hash of every file's relative path, bytes, and executable bit (OS
    files such as `.DS_Store`, `__pycache__`, and `.git` left out, symlinks followed; empty folders
    aren't part of it). The baseline is the declared directory; a run stores every version once, under
    `<run>/skill_libraries/<declared name>/<16 hex>/`, and knows only the versions it stored, so its
    folder holds every version it uses. Use one run at a time per factory: a run that starts forgets
    the versions of any other run on the same factory, including one still running. Each skill is
    a subdirectory holding a `SKILL.md` (or `skill.md`) whose frontmatter has a non-empty `name` equal
    to its directory's name and a `description`, and no two skills share a name. The directory may hold
    no skill yet. The factory receives the path of the version's copy, as above.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        only: list[str] | tuple[str, ...] | None = None,
        size_cap: int | None = None,
        edit_instructions: str | None = None,
        curate: bool = False,
    ):
        """Declare every skill's `SKILL.md` text as tunable, or only the named skills', or the whole library.

        Args:
            path: The directory of skills, or one skill's directory; a relative path is taken from the
                current working directory.
            only: The skills to tune, a list or tuple of directory names, e.g. `("triage", "billing")`;
                None tunes every skill. The others are copied but not edited.
            size_cap: Max characters per `SKILL.md`; None means `max(2000, 3 * len(baseline))` for each,
                or no cap with `curate=True`.
            edit_instructions: Shown to the proposer next to every `SKILL.md`, or next to the library.
            curate: Make the whole library one value, so skills can also be added and removed.

        Raises:
            FileNotFoundError: `path` is not a directory.
            TypeError: `size_cap` isn't a positive integer, `edit_instructions` isn't a str, `only`
                isn't a non-empty list or tuple of names of skills in the directory (or `path` is a
                single skill), the directory or a folder in it can't be read (every candidate's copy
                would fail on it), the directory holds no skill, a tuned skill's directory or `SKILL.md`
                is a symlink (its copy would write through to, or keep following, the original), a
                tuned `SKILL.md` isn't UTF-8 or lacks the frontmatter above, or a tuned skill has the
                same `name` as another skill (the runtime keeps only one). With `curate=True`: `curate`
                isn't a bool, `only` is given, `path` is a single skill, a symlink leads to a folder
                containing it, or a skill breaks the rules above (an empty directory is accepted).
        """
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        if not isinstance(path, (str, Path)):
            raise TypeError(f"SkillLibrary path must be a str or Path, got {path!r}")
        if not isinstance(curate, bool):
            raise TypeError(f"SkillLibrary curate must be a bool, got {curate!r}")
        self.curate = curate
        if curate:
            if only is not None:
                raise TypeError(
                    "SkillLibrary: only= picks skills to tune one by one; curate=True tunes the whole library"
                )
            self._init_curated(path, size_cap, edit_instructions)
            return
        if only is not None and not (isinstance(only, (list, tuple)) and all(isinstance(name, str) for name in only)):
            raise TypeError(f"SkillLibrary only must be a list or tuple of skill names, got {only!r}")
        if only is not None and not only:
            raise TypeError("SkillLibrary only names no skill; pass None to tune every skill")
        selected = None if only is None else set(only)
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_dir():
            where = (
                ""
                if Path(path).is_absolute()
                else f" (looked for {self.path}, from the working directory {Path.cwd()})"
            )
            raise FileNotFoundError(f"SkillLibrary: {path} is not a directory{where}")
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions
        root_file = _skill_file_in(self.path)
        untuned_files: list[Path] = []  # the `SKILL.md` of each skill `only` leaves out
        if root_file is not None:
            if selected is not None:
                raise TypeError(f"SkillLibrary: {self.path} is a single skill; only= picks skills of a directory")
            skill_files = [root_file]
        else:
            found = {
                child.name: (child, skill_file)
                for child in sorted(self.path.iterdir())
                if child.is_dir() and (skill_file := _skill_file_in(child)) is not None
            }
            if not found:
                raise TypeError(f"SkillLibrary: {self.path} holds no skill (no SKILL.md in it or in a subdirectory)")
            unknown = sorted((selected or set()) - found.keys())
            if unknown:
                raise TypeError(
                    f"SkillLibrary: no skill named {', '.join(map(repr, unknown))} in {self.path} "
                    f"(it has {', '.join(found)})"
                )
            skill_files = []
            for name, (child, skill_file) in found.items():
                if selected is not None and name not in selected:
                    untuned_files.append(skill_file)
                    continue
                if child.is_symlink():
                    raise TypeError(
                        f"SkillLibrary: {child} is a symlink; its copy would write through to the original, "
                        "so replace it with a directory"
                    )
                skill_files.append(skill_file)
        # Path relative to the library (posix) -> the member, in the runtime's order.
        self._members = {
            file.relative_to(self.path).as_posix(): _SkillFile(file, self.path, size_cap, edit_instructions)
            for file in skill_files
        }
        # The runtime loads one skill per name, so a tuned skill sharing its name with another skill
        # might never reach the agent.
        folders: dict[str, Path] = {}  # a tuned skill's name -> its folder
        for member in self._members.values():
            other = folders.setdefault(member._name, member.path.parent)
            if other != member.path.parent:
                raise TypeError(
                    f"SkillLibrary: {other} and {member.path.parent} both name their skill {member._name!r}; "
                    "the runtime keeps only one, so give each a unique name"
                )
        for file in untuned_files:
            try:
                text = file.read_bytes()
            except OSError as error:  # every candidate's copy would fail on it
                raise TypeError(
                    f"SkillLibrary: can't read {file} ({error.strerror}), which every candidate's copy needs"
                ) from error
            try:
                name = _skill_name(text.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):  # the runtime can't load it either
                continue
            if name in folders:
                raise TypeError(
                    f"SkillLibrary: {folders[name]} and {file.parent} both name their skill {name!r}; "
                    "the runtime keeps only one, so give each a unique name"
                )

    def _init_curated(self, path: str | Path, size_cap: int | None, edit_instructions: str | None) -> None:
        """`curate=True`: the library is one value; the declared directory is its baseline version."""
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_dir():
            where = (
                ""
                if Path(path).is_absolute()
                else f" (looked for {self.path}, from the working directory {Path.cwd()})"
            )
            raise FileNotFoundError(f"SkillLibrary: {path} is not a directory{where}")
        if _skill_file_in(self.path) is not None:
            raise TypeError(
                f"SkillLibrary: {self.path} is a single skill; curate=True needs the directory that holds the skills"
            )
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions
        self._members = {}
        try:
            self.default = _library_value(self.path)
        except (OSError, ValueError) as error:
            raise TypeError(f"SkillLibrary: {error}") from error
        problems = _library_problems(self.path, size_cap)
        if problems:
            raise TypeError(f"SkillLibrary: {self.path}: " + "; ".join(problems))
        # Each version value -> a folder holding it: the declared directory for the baseline, else the store of the
        # run that last used this marker (`_use_store`).
        self._versions: dict[str, Path] = {self.default: self.path}

    def _version(self, value: str) -> Path:
        """The folder holding the version `value`; raises `KeyError` when the current run hasn't stored it.

        The baseline falls back to the declared directory once its run's stored copy is gone (the run
        folder was removed after the run).
        """
        try:
            folder = self._versions[value]
        except KeyError:
            raise KeyError(
                f"skill library version {value!r} is not known here; a version is known only to the run that "
                f"stored it, under <run>/{_LIBRARY_STORE}/"
            ) from None
        return self.path if value == self.default and not folder.is_dir() else folder

    def _use_store(self, store: Path) -> None:
        """Know the baseline and the versions stored under `store` (this library's folder of a run's store) only.

        Forgets every other run's versions, so a run's record holds every version it uses. Folders being
        built (named with a leading `.`) are skipped.
        """
        self._versions = {self.default: self.path}
        if store.is_dir():
            for entry in sorted(store.iterdir()):
                if entry.is_dir() and not entry.name.startswith("."):
                    self._versions[f"{_LIBRARY_STORE}/{entry.name}"] = entry

    def _store(self, folder: Path, store: Path) -> str:
        """Store `folder` as a version under `store` (`<run>/skill_libraries/<key>`) and return its value.

        The same library always lands in the same folder, which is never changed afterwards. Raises
        `ValueError` when `folder` can't be stored (a symlink loop, an unreadable file).
        """
        value, stored = _store_library(folder, store)
        self._versions[value] = stored
        return value


class _SkillFile(_Marker):
    """One `SKILL.md` of a `SkillLibrary`: its text, written into the candidate's copy."""

    def __init__(self, path: Path, copied: Path, size_cap: int | None, edit_instructions: str | None):
        if path.is_symlink():  # the copy would keep the link, so the baseline would follow the original
            raise TypeError(f"SkillLibrary: {path} is a symlink; replace it with the file it links to")
        self.path = path
        self.copied = copied  # the library's directory, which the candidate's copy holds
        self.default = _read_text(path, "SkillLibrary")
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions
        try:
            self._name = _skill_name(self.default)
        except ValueError as error:
            raise TypeError(f"SkillLibrary: {path}: {error}") from error

    def write(self, value: str, target: Path) -> None:
        """Replace the text of `target`; one that already holds `value` keeps the original's bytes."""
        if target.is_file() and target.read_bytes() == value.encode("utf-8"):
            return
        _write_text_atomically(target, value)

    def _original(self) -> str:
        """The whole file's text at declaration."""
        return self.default

    def _render(self, value: str, text: str) -> str:
        """The whole file's text with `value` applied to `text`."""
        return value

    def _canonical(self, value: Any) -> Any:
        """The value as is: a file's text has no other form."""
        return value

    def _format_problem(self, value: str) -> str | None:
        """A one-line problem with the frontmatter of `value`, or None; the `name` must stay the baseline's."""
        if value == self.default:  # parsed in __init__
            return None
        try:
            name = _skill_name(value)
        except ValueError as error:
            return str(error)
        if name != self._name:
            return f"the frontmatter name must stay {self._name!r}, got {name!r}"
        return None


def _skill_file_in(folder: Path) -> Path | None:
    """`folder/SKILL.md`, else `folder/skill.md`, as named on disk; None when it has neither.

    Names are read from the folder, not tested with `is_file()`, which on a case-insensitive file
    system finds `skill.md` as `SKILL.md`.
    """
    try:
        names = {entry.name for entry in folder.iterdir()}
    except OSError as error:  # every candidate's copy would fail on it
        raise TypeError(
            f"SkillLibrary: can't read {folder} ({error.strerror}), which every candidate's copy needs"
        ) from error
    for name in ("SKILL.md", "skill.md"):
        if name in names and (folder / name).is_file():
            return folder / name
    return None


def _skill_name(text: str) -> str:
    """The `name` in a `SKILL.md`'s frontmatter, parsed as the Strands skills runtime parses it.

    Raises `ValueError` saying what is wrong: no frontmatter block, YAML the runtime can't read, or
    no `name` or `description`.
    """
    return Skill.from_content(text).name


# A curated library's versions live under `<run>/<_LIBRARY_STORE>/<16 hex>/`; a value is `<_LIBRARY_STORE>/<16 hex>`.
_LIBRARY_STORE = "skill_libraries"
# Files and folders an OS or a tool leaves in a folder, never part of a library version.
_JUNK = frozenset({".DS_Store", "Thumbs.db", "desktop.ini", "__pycache__", ".git"})


def _library_files(folder: Path) -> list[tuple[str, Path]]:
    """Every file of a library version: (path relative to `folder`, posix; the file to read), sorted.

    Symlinks are followed, and junk (`_JUNK`) left out; a dangling link, socket, or pipe holds no file.
    Raises `ValueError` for a symlink leading to a folder that contains it, and `OSError` for a folder
    that can't be read.
    """

    def fail(error: OSError) -> None:
        raise error

    files: list[tuple[str, Path]] = []
    above: dict[str, frozenset[str]] = {str(folder): frozenset({os.path.realpath(folder)})}
    for here, dirs, names in os.walk(folder, followlinks=True, onerror=fail):
        chain = above.pop(here)
        kept = []
        for name in sorted(dirs):
            if name in _JUNK:
                continue
            sub = os.path.join(here, name)
            real = os.path.realpath(sub)
            if real in chain:
                raise ValueError(f"{sub} is a symlink to a folder containing it")
            above[sub] = chain | {real}
            kept.append(name)
        dirs[:] = kept
        for name in names:
            file = Path(here, name)
            if name not in _JUNK and file.is_file():
                files.append((file.relative_to(folder).as_posix(), file))
    return sorted(files)


def _library_value(folder: Path) -> str:
    """The value naming the library at `folder`: `skill_libraries/<first 16 hex of the sha256 of its files>`."""
    digest = hashlib.sha256()
    for relative, file in _library_files(folder):
        executable = b"x" if file.stat().st_mode & 0o111 else b"-"  # a version copies modes, so they count
        digest.update(relative.encode("utf-8") + b"\0" + executable)
        digest.update(file.read_bytes() + b"\0")
    return f"{_LIBRARY_STORE}/{digest.hexdigest()[:16]}"


def _library_problems(folder: Path, size_cap: int | None) -> list[str]:
    """What keeps the library at `folder` from being one a candidate can hold, one sentence per skill; [] if none.

    Each subdirectory holding a `SKILL.md` (or `skill.md`) is a skill: UTF-8, within `size_cap`, with
    frontmatter the Strands skills runtime reads, whose `name` is the directory's name (so no two
    skills share one). Other files and folders are kept as they are.
    """
    problems: list[str] = []
    for child in sorted(folder.iterdir()):
        if child.name in _JUNK or not child.is_dir():
            continue
        try:
            skill_file = _skill_file_in(child)
        except TypeError as error:
            problems.append(str(error))
            continue
        if skill_file is None:
            continue
        try:
            text = skill_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            problems.append(f"{child.name}: {skill_file.name} is not readable UTF-8 text")
            continue
        if size_cap is not None and len(text) > size_cap:
            problems.append(f"{child.name}: {len(text)} characters, over the size_cap of {size_cap}")
        try:
            name = _skill_name(text)
        except ValueError as error:
            problems.append(f"{child.name}: {error}")
            continue
        if name != child.name:
            problems.append(f"{child.name}: the frontmatter name is {name!r}; it must be the skill's folder name")
    return problems


def _store_library(folder: Path, store: Path) -> tuple[str, Path]:
    """Copy the library at `folder` into `store` as one version; (its value, the stored folder).

    The copy is built in a temp folder and renamed into place, so a stored version is always whole,
    and one already stored is kept as it is. Raises `ValueError` when `folder` can't be read.
    """
    try:
        files = _library_files(folder)
        store.mkdir(parents=True, exist_ok=True)
        building = Path(tempfile.mkdtemp(prefix=".version-", dir=store))
        try:
            for relative, file in files:
                target = building / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
                shutil.copymode(file, target)
            value = _library_value(building)
            stored = store / value.split("/", 1)[1]
            try:
                os.rename(building, stored)
            except OSError:
                if not stored.is_dir():
                    raise
                shutil.rmtree(building, ignore_errors=True)  # stored already, by this run or a concurrent call
        except BaseException:
            shutil.rmtree(building, ignore_errors=True)
            raise
    except OSError as error:
        raise ValueError(f"can't store the skill library at {folder}: {error}") from error
    return value, stored


def _outer_folders(folders: Iterable[Path]) -> tuple[Path, ...]:
    """The folders to copy: each distinct folder not inside another one, shortest path first."""
    outer: list[Path] = []
    for folder in sorted(set(folders), key=lambda f: (len(f.parts), str(f))):
        if not any(folder.is_relative_to(other) for other in outer):
            outer.append(folder)
    return tuple(outer)


def _folder_in_copy(folder: Path) -> Path:
    """`<first 8 hex of the sha256 of its absolute path>/<folder name>`.

    The hash keeps a/prompts and b/prompts apart; the copy keeps the folder's own name, which a
    skills runtime checks against a skill's `name`.
    """
    return Path(hashlib.sha256(str(folder).encode("utf-8")).hexdigest()[:8]) / folder.name


def _location_in_copy(folders: Sequence[Path], file: Path) -> Path:
    """Where `file` lands inside a candidate's copy, relative to it."""
    for folder in folders:
        if file.is_relative_to(folder):
            return _folder_in_copy(folder) / file.relative_to(folder)
    raise KeyError(f"{file} is under none of the copied folders")


def _ignore_containing(destinations: tuple[Path, ...]) -> Any:
    """A `copytree` ignore that skips any entry the copy is being written into."""

    def ignore(folder: str, names: list[str]) -> set[str]:
        # Resolve the folder once; only one on the way to a destination needs its entries checked.
        here = Path(folder).resolve()
        if not any(destination.is_relative_to(here) for destination in destinations):
            return set()
        skipped = set()
        for name in names:
            entry = Path(folder, name).resolve()
            if any(destination.is_relative_to(entry) for destination in destinations):
                skipped.add(name)
        return skipped

    return ignore


def _existing_file(path: str | Path, marker: str) -> Path:
    """`path` as an absolute, resolved path; raises `FileNotFoundError` unless it is a file."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"{marker} path must be a str or Path, got {path!r}")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        where = "" if Path(path).is_absolute() else f" (looked for {resolved}, from the working directory {Path.cwd()})"
        raise FileNotFoundError(f"{marker}: {path} is not a file{where}")
    return resolved


def _read_text(path: Path, marker: str) -> str:
    """The file's exact text as UTF-8 (no newline translation); raises `TypeError` otherwise."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        raise TypeError(f"{marker}: {path} is not UTF-8 text") from error


def _write_text_atomically(target: Path, text: str) -> None:
    """Write `text` to `target` through a temp file and a rename, never through a symlink.

    A reader sees the old file or the whole new one. The new file keeps `target`'s permission bits
    (e.g. a script's executable bit), or gets a plain write's mode when `target` doesn't exist. The
    parent folder is created, and the temp file is removed if the write fails.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as file:
            file.write(text.encode("utf-8"))
        if target.exists():
            shutil.copymode(target, temp)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _loads(text: str) -> Any:
    """`json.loads`, rejecting NaN and Infinity, which aren't JSON."""
    return json.loads(text, parse_constant=_reject_constant)


def _dumps(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def _parse_pointer(pointer: Any) -> tuple[str, ...]:
    """The reference tokens of a JSON pointer, unescaped (`~1` -> `/`, `~0` -> `~`)."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise TypeError(
            f"JsonField pointer must start with '/' (e.g. '/agent/system_prompt'), got {pointer!r}; "
            "use FileText for the whole file"
        )
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/"))


def _get(document: Any, tokens: tuple[str, ...], pointer: str, path: Path) -> Any:
    """The value at `tokens`; raises `TypeError` naming the pointer when there is none."""
    node = document
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and _is_index(token) and int(token) < len(node):
            node = node[int(token)]
        else:
            raise TypeError(f"JsonField: {path} has no field at {pointer!r}")
    return node


def _set(document: Any, tokens: tuple[str, ...], value: Any) -> None:
    """Set the value at `tokens`, which `_get` found at declaration."""
    node = document
    for token in tokens[:-1]:
        node = node[int(token)] if isinstance(node, list) else node[token]
    last = tokens[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _json_kind(value: Any) -> str:
    """The JSON type of a parsed value: string, number, boolean, null, array, or object."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if value is None:
        return "null"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def _is_index(token: str) -> bool:
    """An array index per RFC 6901: digits, no leading zero."""
    return token.isdigit() and token.isascii() and (token == "0" or not token.startswith("0"))
