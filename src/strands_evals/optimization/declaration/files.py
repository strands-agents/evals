"""File-backed markers; `Space.create_candidate_copy` calls their `write()`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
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

# Names Windows reserves for devices: the one kind of spec skill name no folder can have.
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


class FileText(_Marker):
    """Text whose source of truth is a file; the baseline is the file's content.

    With `as_path=True` the factory receives the path of the candidate's copy instead of the text. In
    a run, every candidate with the same file-backed values shares that copy, so the agent must not
    write into it. The file is read once, at declaration, as UTF-8 and kept byte for byte (line
    endings included).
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
    the directory's name, which the runtime checks against a skill's `name`. In a run, every candidate
    with the same file-backed values shares that copy, so the agent must not write into it.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        only: list[str] | tuple[str, ...] | None = None,
        size_cap: int | None = None,
        edit_instructions: str | None = None,
    ):
        """Declare every skill's `SKILL.md` text as tunable, or only the named skills'.

        Args:
            path: The directory of skills, or one skill's directory; a relative path is taken from the
                current working directory.
            only: The skills to tune, a list or tuple of directory names, e.g. `("triage", "billing")`;
                None tunes every skill. The others are copied but not edited.
            size_cap: Max characters per `SKILL.md`; None means `max(2000, 3 * len(baseline))` for each.
            edit_instructions: Shown to the proposer next to every `SKILL.md`.

        Raises:
            FileNotFoundError: `path` is not a directory.
            TypeError: `size_cap` isn't a positive integer, `edit_instructions` isn't a str, `only`
                isn't a non-empty list or tuple of names of skills in the directory (or `path` is a
                single skill), the directory or a folder in it can't be read (every candidate's copy
                would fail on it), the directory holds no skill, a tuned skill's directory or `SKILL.md`
                is a symlink (its copy would write through to, or keep following, the original), a
                tuned `SKILL.md` isn't UTF-8 or lacks the frontmatter above, or a tuned skill has the
                same `name` as another skill (the runtime keeps only one).
        """
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        if not isinstance(path, (str, Path)):
            raise TypeError(f"SkillLibrary path must be a str or Path, got {path!r}")
        if only is not None and not (isinstance(only, (list, tuple)) and all(isinstance(name, str) for name in only)):
            raise TypeError(f"SkillLibrary only must be a list or tuple of skill names, got {only!r}")
        if only is not None and not only:
            raise TypeError("SkillLibrary only names no skill; pass None to tune every skill")
        selected = None if only is None else set(only)
        self.path = _existing_directory(path, "SkillLibrary")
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


class DynamicSkillLibrary(_Marker):
    """A directory of skills tuned as a whole, so a proposal can also add and remove skills.

    The path is the folder the agent loads its skills from; the declared name is the factory's
    parameter, which receives the candidate's copy of that folder (the original in the plain call).
    The factory is the one a `SkillLibrary` takes:

        skills/                    # DynamicSkillLibrary("skills"): one key, skills
          triage/SKILL.md
          billing/SKILL.md

        @tunable(skills=DynamicSkillLibrary("skills"))
        def create_agent(skills: Path) -> Agent:
            return Agent(plugins=[AgentSkills(skills=skills)])

    A skill is a direct subdirectory holding a `SKILL.md` (or `skill.md`) in the Agent Skills format
    (agentskills.io), read as the Strands runtime reads it; a folder nested deeper is one of its files.
    The value is a JSON object of folder name -> `SKILL.md` text: a revised skill keeps its other
    files, a new one holds only its `SKILL.md`, and a skill is renamed by moving its text to the new
    name, which drops its other files. Every name must equal its folder's, and a new skill's must be
    one the Agent Skills spec allows (lowercase letters, digits, and hyphens), as a strict
    `AgentSkills` requires; a baseline skill keeps the name it has. Entries that aren't skills are
    copied as they are, and no `FileText` or `JsonField` may declare a file inside the library, since
    its value decides which skill folders it holds. In a run, every candidate with the same
    file-backed values shares that copy, so the agent must not write into it.
    """

    # To `Space` a file marker on the library's directory (`write`, `_canonical`, `_format_problem`), plus
    # `_files_of` for the diff, since the value spans several files.

    def __init__(self, path: str | Path, *, size_cap: int | None = None, edit_instructions: str | None = None):
        """Declare the whole library, every skill's `SKILL.md` text, as one tunable value.

        Args:
            path: The directory that holds the skills (an empty one is accepted); a relative path is
                taken from the current working directory.
            size_cap: Max characters per `SKILL.md`; None means `max(10000, 3 * len(baseline))` for
                each (10000 for a new skill).
            edit_instructions: Shown to the proposer next to the library.

        Raises:
            FileNotFoundError: `path` is not a directory.
            TypeError: `path` isn't a str or Path or is a single skill's directory, `size_cap` isn't a
                positive integer, `edit_instructions` isn't a str, the directory or a folder in it can't
                be read, a skill's folder or `SKILL.md` is a symlink (its copy would write through to
                the original), or a skill's `SKILL.md` isn't UTF-8, lacks frontmatter with a `name`
                and `description`, names another folder, or is over its size cap.
        """
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        path = _existing_directory(path, "DynamicSkillLibrary")
        if _skill_file_in(path) is not None:
            raise TypeError(f"DynamicSkillLibrary: {path} is a single skill; pass the directory that holds the skills")
        self.path = path  # the library's directory, which the candidate's copy holds
        self.copied = path
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions
        # A baseline skill's folder name -> its SKILL.md's name on disk (SKILL.md or skill.md).
        self._skill_files: dict[str, str] = {}
        skills: dict[str, str] = {}
        others: set[str] = set()
        for child in sorted(path.iterdir()):
            skill_file = _skill_file_in(child) if child.is_dir() else None
            if skill_file is None:
                others.add(child.name.lower())
                continue
            if child.is_symlink() or skill_file.is_symlink():
                raise TypeError(
                    f"DynamicSkillLibrary: {child if child.is_symlink() else skill_file} is a symlink; its copy "
                    "would write through to the original, so replace it with what it links to"
                )
            skills[child.name] = _read_text(skill_file, "DynamicSkillLibrary")
            self._skill_files[child.name] = skill_file.name
        self._baseline_skills = skills
        # Every other entry's name, lowercased like a skill's: a new skill can't take one (one folder on a
        # case-insensitive file system), and checking a value never reads the disk.
        self._other_entries = frozenset(others)
        self.default = _skills_json(skills)
        problems = self._problems(skills)
        if problems:
            raise TypeError(f"DynamicSkillLibrary: {path}: " + "; ".join(problems))

    def _parse(self, value: Any) -> dict[str, str]:
        """The skills a value holds, folder name -> `SKILL.md` text.

        Raises `ValueError` saying what is wrong, for the proposer to fix: JSON that doesn't parse
        (with where), a skill named twice (`json.loads` would keep the last silently), something
        other than an object, or a skill whose text isn't a string.
        """
        if not isinstance(value, str):
            raise ValueError(f"expected JSON text, got {type(value).__name__}")
        try:
            skills = json.loads(value, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError as error:
            raise ValueError(f"not valid JSON ({error})") from None
        if not isinstance(skills, dict):
            raise ValueError(
                "expected a JSON object mapping each skill's folder name to its SKILL.md text, "
                f"got a JSON {_json_kind(skills)}"
            )
        for name, text in skills.items():
            if not isinstance(text, str):
                raise ValueError(
                    f"{name}: expected its SKILL.md text as a string, got a JSON {_json_kind(text)}; "
                    "leave a skill out to remove it"
                )
        return skills

    def _canonical(self, value: Any) -> Any:
        """The value as sorted, compact JSON, so equal libraries get one candidate id; anything else as is."""
        try:
            return _skills_json(self._parse(value))
        except ValueError:
            return value

    def _format_problem(self, value: str) -> str | None:
        """Every problem with the value's skills in one line, or None."""
        try:
            skills = self._parse(value)
        except ValueError as error:
            return str(error)
        # A baseline skill holding its baseline text was checked at declaration.
        changed = {name: text for name, text in skills.items() if text != self._baseline_skills.get(name)}
        kept = {name.lower(): name for name in skills if name in self._skill_files}
        return "; ".join(self._problems(changed, kept)) or None

    def _problems(self, skills: dict[str, str], kept: dict[str, str] | None = None) -> list[str]:
        """What keeps `skills` from being a library a candidate can hold, one sentence per skill; [] if none.

        A new skill's `SKILL.md` must pass the Strands runtime's strict parse, and its whole name the
        spec's rule (1-64 lowercase letters, digits, and hyphens), which also makes it a safe folder
        name; it can't be a Windows device name, nor share a folder, on a case-insensitive file system,
        with an entry that isn't a skill or with a baseline skill in `kept` (lowercased name -> name,
        the baseline skills the value keeps). A baseline skill's folder already exists, so its name is
        held only to the lenient parse the runtime loads it with. Either way the name must be the
        folder's. Reads only the declaration, never the disk, so a value is valid or not for good.
        """
        problems: list[str] = []
        for name, text in sorted(skills.items()):
            new = name not in self._skill_files
            try:
                skill_name = _skill_name(text, strict=new)
            except ValueError as error:
                problems.append(f"{name}: {error}")
                continue
            if skill_name != name:
                problems.append(f"{name}: the frontmatter name is {skill_name!r}; it must be the skill's folder name")
                continue
            # The runtime's pattern ends in `$`, which also matches before a final newline.
            if new and not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name):
                problems.append(f"{name!r}: a skill name is lowercase letters, digits, and hyphens only")
                continue
            if new and kept and name in kept:
                problems.append(
                    f"{name}: one folder with the skill {kept[name]!r} on a case-insensitive file system; "
                    f"keep one, or leave {kept[name]!r} out to rename it"
                )
                continue
            if new and name.upper() in _WINDOWS_DEVICES:
                problems.append(f"{name}: a Windows device name, which no folder can have; rename the skill")
                continue
            if new and name in self._other_entries:
                problems.append(f"{name}: {self.path / name} already exists and isn't a skill")
                continue
            cap = self._cap(name)
            if len(text) > cap:
                problems.append(f"{name}: {len(text)} characters, over the size_cap of {cap}")
        return problems

    def _cap(self, name: str) -> int:
        """The most characters skill `name`'s `SKILL.md` may hold: `size_cap`, else `max(10000, 3 * baseline)`."""
        if self.size_cap is not None:
            return self.size_cap
        return max(10000, 3 * len(self._baseline_skills.get(name, "")))

    def write(self, value: str, target: Path) -> None:
        """Make `target`, the library's folder in a candidate's copy, hold exactly `value`'s skills.

        Other skill folders are removed (a symlink is unlinked, never written through); each skill gets
        its `SKILL.md` written, a revised one keeping its other files, a new one in a fresh folder
        (whatever appeared under its name since declaration is removed: the curator never wrote it).
        """
        skills = self._parse(value)
        for child in sorted(target.iterdir()):
            if child.name in skills or not child.is_dir() or _skill_file_in(child) is None:
                continue
            if child.is_symlink():
                child.unlink()
            else:
                shutil.rmtree(child)
        for name, text in skills.items():
            folder = target / name
            if folder.is_symlink() or folder.is_file():
                folder.unlink()
            elif name not in self._skill_files and folder.is_dir():
                shutil.rmtree(folder)
            file = folder / self._skill_files.get(name, "SKILL.md")
            if file.is_file() and file.read_bytes() == text.encode("utf-8"):
                continue
            _write_text_atomically(file, text)

    def _files_of(self, value: str) -> dict[str, str]:
        """Each `SKILL.md` of `value`'s library: its path relative to the library -> its text."""
        return {f"{name}/{self._skill_files.get(name, 'SKILL.md')}": text for name, text in self._parse(value).items()}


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


def _skill_name(text: str, *, strict: bool = False) -> str:
    """The `name` in a `SKILL.md`'s frontmatter, parsed as the Strands skills runtime parses it.

    Raises `ValueError` saying what is wrong: no frontmatter block, YAML the runtime can't read, no
    `name` or `description`, or with `strict=True` a name the Agent Skills spec refuses (which a strict
    `AgentSkills` would skip).
    """
    return Skill.from_content(text, strict=strict).name


def _skills_json(skills: dict[str, str]) -> str:
    """A `DynamicSkillLibrary`'s value: its skills as sorted, compact JSON (non-ASCII kept)."""
    return json.dumps(skills, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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


def _ignore_on_copy(destinations: tuple[Path, ...], declared: Sequence[Path]) -> Any:
    """A `copytree` ignore for copying the original folders: `_ignore_containing`, plus virtual environments.

    Skips each Python virtual environment (a folder holding a `pyvenv.cfg`) that holds no `declared` folder.
    """
    containing = _ignore_containing(destinations)

    def ignore(folder: str, names: list[str]) -> set[str]:
        skipped = containing(folder, names)
        for name in names:
            entry = Path(folder, name)
            if (
                not entry.is_symlink()
                and (entry / "pyvenv.cfg").is_file()
                and not any(d.is_relative_to(entry) for d in declared)
            ):
                skipped.add(name)
        return skipped

    return ignore


def _existing_directory(path: str | Path, marker: str) -> Path:
    """`path` as an absolute, resolved path; raises `FileNotFoundError` unless it is a directory."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"{marker} path must be a str or Path, got {path!r}")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        where = "" if Path(path).is_absolute() else f" (looked for {resolved}, from the working directory {Path.cwd()})"
        raise FileNotFoundError(f"{marker}: {path} is not a directory{where}")
    return resolved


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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{key} appears twice")
        result[key] = value
    return result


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
