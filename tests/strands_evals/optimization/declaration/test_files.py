import asyncio
import gc
import json
import os
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from strands_evals.optimization import (
    DynamicSkillLibrary,
    FileText,
    Float,
    Int,
    JsonChoice,
    JsonField,
    OneOf,
    SkillLibrary,
    Space,
    TextValue,
    tunable,
)
from strands_evals.optimization.candidate import Candidate
from strands_evals.optimization.declaration.files import _location_in_copy, _write_text_atomically
from strands_evals.optimization.declaration.tunable import _KEPT_UNTIL_EXIT


@pytest.fixture
def project(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "system.md").write_text("You help.\n", newline="")
    (prompts / "examples.md").write_text("Example A\n", newline="")
    config = tmp_path / "config"
    config.mkdir()
    (config / "agent.json").write_text(
        json.dumps({"agent": {"system_prompt": "Be brief.", "limits": {"turns": 4}, "tags": ["a", "b"]}}, indent=2)
        + "\n",
        newline="",
    )
    return tmp_path


# FileText


def test_file_text_baseline_is_the_file_content_byte_for_byte(project):
    (project / "prompts" / "crlf.md").write_bytes(b"line one\r\nline two")
    marker = FileText(project / "prompts" / "crlf.md")
    assert marker.default == "line one\r\nline two"


def test_file_text_relative_paths_resolve_from_the_working_directory(project, monkeypatch):
    monkeypatch.chdir(project)
    assert FileText("prompts/system.md").path == (project / "prompts" / "system.md").resolve()


def test_file_text_missing_file_fails_at_declaration(project):
    with pytest.raises(FileNotFoundError, match="is not a file"):
        FileText(project / "prompts" / "missing.md")


def test_a_missing_relative_file_names_where_it_looked(project, monkeypatch):
    monkeypatch.chdir(project)
    with pytest.raises(FileNotFoundError, match="looked for .*nope.md, from the working directory"):
        FileText("prompts/nope.md")


def test_a_lone_surrogate_fails_validation(project):
    space = Space({"system": FileText(project / "prompts" / "system.md")})
    with pytest.raises(ValueError, match="lone surrogate"):
        space.validate({"system": "bad \ud800 text"})


def test_file_text_directory_fails_at_declaration(project):
    with pytest.raises(FileNotFoundError):
        FileText(project / "prompts")


def test_file_text_non_utf8_fails_at_declaration(project):
    (project / "prompts" / "binary.md").write_bytes(b"\xff\xfe")
    with pytest.raises(TypeError, match="not UTF-8"):
        FileText(project / "prompts" / "binary.md")


@pytest.mark.parametrize("kwargs", [{"size_cap": 0}, {"as_path": "yes"}])
def test_file_text_bad_options_fail_at_declaration(project, kwargs):
    with pytest.raises(TypeError):
        FileText(project / "prompts" / "system.md", **kwargs)


def test_file_text_is_a_text_key_with_its_source(project):
    space = Space({"system": FileText(project / "prompts" / "system.md", as_path=True)})
    info = space.param("system")
    assert info.kind == "text"
    assert info.default == "You help.\n"
    assert info.source.path == (project / "prompts" / "system.md").resolve()
    assert info.source.pointer is None
    assert info.source.as_path is True
    assert info.size_cap == 2000


def test_size_cap_rejects_a_long_file_value_at_validation(project):
    space = Space({"system": FileText(project / "prompts" / "system.md", size_cap=20)})
    with pytest.raises(ValueError, match="over the size_cap of 20"):
        space.validate({"system": "x" * 21})


def test_a_file_over_its_size_cap_fails_at_declaration(project):
    with pytest.raises(TypeError, match="invalid default"):
        Space({"system": FileText(project / "prompts" / "system.md", size_cap=3)})


# JsonField


def test_json_field_string_baseline_is_the_string(project):
    marker = JsonField(project / "config" / "agent.json", "/agent/system_prompt")
    assert marker.default == "Be brief."


def test_json_field_non_string_baseline_is_its_json_text(project):
    marker = JsonField(project / "config" / "agent.json", "/agent/limits")
    assert json.loads(marker.default) == {"turns": 4}


def test_json_field_array_index(project):
    assert JsonField(project / "config" / "agent.json", "/agent/tags/1").default == "b"


def test_json_field_pointer_escapes(project):
    (project / "config" / "odd.json").write_text(json.dumps({"a/b": {"c~d": "x"}}), newline="")
    assert JsonField(project / "config" / "odd.json", "/a~1b/c~0d").default == "x"


@pytest.mark.parametrize("pointer", ["/agent/missing", "/agent/tags/2", "/agent/tags/01", "agent", "", 3])
def test_json_field_bad_pointer_fails_at_declaration(project, pointer):
    with pytest.raises(TypeError):
        JsonField(project / "config" / "agent.json", pointer)


def test_json_field_invalid_json_file_fails_at_declaration(project):
    (project / "config" / "broken.json").write_text("{not json", newline="")
    with pytest.raises(TypeError, match="not valid JSON"):
        JsonField(project / "config" / "broken.json", "/a")


def test_json_field_reads_a_file_that_repeats_a_key_as_json_loads_does(project):
    (project / "config" / "repeated.json").write_text(
        '{"model": {"temperature": 0.2, "max_tokens": 1, "max_tokens": 2}}', newline=""
    )
    assert JsonField(project / "config" / "repeated.json", "/model/temperature", Float(0.0, 1.0)).default == 0.2


def test_json_field_non_string_value_must_be_json(project):
    space = Space({"limits": JsonField(project / "config" / "agent.json", "/agent/limits")})
    space.validate({"limits": '{"turns": 8}'})
    with pytest.raises(ValueError, match="limits: not valid JSON"):
        space.validate({"limits": "{turns: 8}"})
    with pytest.raises(ValueError, match="not valid JSON"):
        space.validate({"limits": "NaN"})


@pytest.mark.parametrize("value", ['"7"', "[7]", "7", "true", "null"])
def test_an_object_json_field_takes_only_an_object(project, value):
    space = Space({"limits": JsonField(project / "config" / "agent.json", "/agent/limits")})
    with pytest.raises(ValueError, match="expected a JSON object like the file's"):
        space.validate({"limits": value})


def test_a_null_json_field_takes_any_kind(tmp_path):
    (tmp_path / "agent.json").write_text('{"stop": null}', newline="")
    space = Space({"stop": JsonField(tmp_path / "agent.json", "/stop")})
    for value in ('["END"]', '"END"', "3", "null"):
        space.validate({"stop": value})


def test_an_out_of_range_json_number_in_an_array_fails_validation(project):
    space = Space({"tags": JsonField(project / "config" / "agent.json", "/agent/tags")})
    with pytest.raises(ValueError, match="tags: not valid JSON"):
        space.validate({"tags": "[1e400]"})


def test_size_cap_is_checked_on_the_json_text_as_stored(project, tmp_path):
    (tmp_path / "agent.json").write_text('{"tags": [1, 2]}\n', newline="")
    space = Space({"tags": JsonField(tmp_path / "agent.json", "/tags", size_cap=12)})
    # 9 characters as proposed, 22 once written with the 2-space indent
    with pytest.raises(ValueError, match="22 characters, over the size_cap of 12"):
        space.validate({"tags": "[1,2,3,4]"})


def test_equal_json_values_give_one_candidate(project):
    space = Space({"limits": JsonField(project / "config" / "agent.json", "/agent/limits")})
    baseline = space.complete({})
    assert space.complete({"limits": '{"turns":   4}'}) == baseline
    assert space.complete({"limits": '{"turns": 4.0}'}) != baseline  # 4.0 is a float, as in Python


def test_canonical_json_keeps_key_order_and_leaves_bad_json_to_validate(project):
    space = Space({"limits": JsonField(project / "config" / "agent.json", "/agent/limits")})
    assert space.complete({"limits": '{"b": 1, "a": 2}'})["limits"] == '{\n  "b": 1,\n  "a": 2\n}'
    assert space.complete({"limits": "not json"})["limits"] == "not json"
    with pytest.raises(ValueError, match="not valid JSON"):
        space.validate(space.complete({"limits": "not json"}))


@pytest.mark.parametrize("edited", [{"agent": "flat"}, {"other": 1}])
def test_writing_a_json_field_the_file_lost_since_declaration_names_it(project, edited):
    path = project / "config" / "agent.json"
    field = JsonField(path, "/agent/limits/turns", Int(1, 20))
    path.write_text(json.dumps(edited), newline="")
    with pytest.raises(TypeError, match="has no field at '/agent/limits/turns'"):
        field.write(5, path)


def test_a_json_file_deleted_or_broken_since_declaration_is_named_in_the_copy_error(project, tmp_path_factory):
    path = project / "config" / "agent.json"
    space = Space({"turns": JsonField(path, "/agent/limits/turns", Int(1, 20))})
    path.write_text("{oops", newline="")
    with pytest.raises(TypeError, match="agent.json is no longer valid JSON"):
        space.create_candidate_copy({"turns": 5}, tmp_path_factory.mktemp("run") / "broken")
    path.unlink()
    with pytest.raises(TypeError, match="agent.json no longer exists"):
        space.create_candidate_copy({"turns": 5}, tmp_path_factory.mktemp("run") / "deleted")


def test_a_string_json_field_is_never_rewritten(project):
    space = Space({"prompt": JsonField(project / "config" / "agent.json", "/agent/system_prompt")})
    assert space.complete({"prompt": " 5 "})["prompt"] == " 5 "


def test_json_field_string_value_takes_any_text(project):
    space = Space({"prompt": JsonField(project / "config" / "agent.json", "/agent/system_prompt")})
    space.validate({"prompt": "{not json, and that's fine"})


def test_json_field_source_names_the_pointer(project):
    space = Space({"prompt": JsonField(project / "config" / "agent.json", "/agent/system_prompt")})
    assert space.param("prompt").source.pointer == "/agent/system_prompt"
    assert space.param("prompt").source.as_path is False


# JsonField: numbers, booleans, and markers


SETTINGS = {"temperature": 0.7, "max_turns": 2, "stream": False, "top_p": 1, "model": "small", "stop": None}


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "settings" / "agent.json"
    path.parent.mkdir()
    extra = {"tags": ["a"], "seed": 2**53 + 1, "huge": 10**400}
    path.write_text(json.dumps({**SETTINGS, **extra}, indent=4) + "\n", newline="")
    return path


def typed_space(settings):
    return Space(
        {
            "temperature": JsonField(settings, "/temperature", Float(0.0, 1.0)),
            "max_turns": JsonField(settings, "/max_turns", Int(1, 20)),
            "stream": JsonField(settings, "/stream"),
            "top_p": JsonField(settings, "/top_p", Float(0.0, 1.0)),
            "model": JsonField(settings, "/model", OneOf("small", "large")),
            "stop": JsonField(settings, "/stop", OneOf(None, "END")),
        }
    )


def test_a_json_number_is_searched_with_its_int_or_float(settings):
    space = Space(
        {
            "max_turns": JsonField(settings, "/max_turns", Int(1, 20)),
            "temperature": JsonField(settings, "/temperature", Float(0.01, 1.0, log=True)),
        }
    )
    turns, temperature = space.param("max_turns"), space.param("temperature")
    assert (turns.kind, turns.default, turns.min_value, turns.max_value) == ("int", 2, 1, 20)
    assert type(turns.default) is int
    assert (temperature.kind, temperature.default, temperature.log) == ("float", 0.7, True)
    assert turns.source.pointer == "/max_turns"


def test_a_float_takes_an_integer_in_the_file_as_a_float(settings):
    space = Space({"top_p": JsonField(settings, "/top_p", Float(0.0, 1.0))})
    assert (space.param("top_p").default, type(space.param("top_p").default)) == (1.0, float)
    space.validate({"top_p": 0.5})


def test_a_json_boolean_is_a_choice_of_false_and_true(settings):
    space = Space({"stream": JsonField(settings, "/stream")})
    info = space.param("stream")
    assert (info.kind, info.default, info.options) == ("one_of", False, (False, True))
    space.validate({"stream": True})
    for value in ("true", 1, None):
        with pytest.raises(ValueError, match="is not one of"):
            space.validate({"stream": value})


def test_a_one_of_searches_a_json_string_or_null_among_its_options(settings):
    space = typed_space(settings)
    assert (space.param("model").kind, space.param("model").default) == ("one_of", "small")
    assert (space.param("stop").kind, space.param("stop").default) == ("one_of", None)
    with pytest.raises(ValueError, match="'medium' is not one of"):
        space.validate(space.complete({"model": "medium"}))


@pytest.mark.parametrize(
    "value, message",
    [
        ("2.0", "expected int, got '2.0'"),
        ("2", "expected int, got '2'"),
        (2.0, "expected int, got 2.0"),
        (2.5, "expected int, got 2.5"),
        (True, "expected int, got True"),
        (-1, "-1 is outside \\[1, 20\\]"),
        (10**9, "1000000000 is outside \\[1, 20\\]"),
    ],
)
def test_an_int_json_field_takes_only_ints_within_its_bounds(settings, value, message):
    space = Space({"max_turns": JsonField(settings, "/max_turns", Int(1, 20))})
    space.validate({"max_turns": 3})
    with pytest.raises(ValueError, match=f"max_turns: {message}"):
        space.validate(space.complete({"max_turns": value}))


def test_a_json_number_without_a_marker_fails_at_declaration(settings):
    with pytest.raises(TypeError, match="is a number \\(0.7\\); pass the Int or Float"):
        JsonField(settings, "/temperature")


@pytest.mark.parametrize(
    "pointer, marker, message",
    [
        ("/temperature", Float(0.0, 0.5), "the file's value 0.7"),
        ("/temperature", Int(0, 1), "the file's value 0.7"),
        ("/stream", Int(0, 1), "the file's value False"),
        ("/model", OneOf("tiny", "large"), "the file's value 'small'"),
        ("/stop", Int(0, 1), "is null, which only a OneOf listing None can hold"),
        ("/tags", OneOf("a", "b"), "is a JSON array; a marker applies to"),
        ("/seed", Float(0.0, 2.0**60), "beyond 2\\*\\*53, where a float stops holding every integer"),
        ("/huge", Float(0.0, 1.0), "beyond 2\\*\\*53"),
        ("/max_turns", Int(1, 20, default=3), "pass the marker without default="),
        ("/model", TextValue(), "marker must be an Int, Float, or OneOf"),
        ("/model", JsonChoice("small", "large"), "not a JsonChoice"),
        ("/temperature", JsonChoice(0.5, 0.7), "not a JsonChoice"),
    ],
)
def test_a_marker_that_does_not_fit_the_field_fails_at_declaration(settings, pointer, marker, message):
    with pytest.raises(TypeError, match=message):
        JsonField(settings, pointer, marker)


@pytest.mark.parametrize(
    "pointer, marker, kwargs",
    [
        ("/max_turns", Int(1, 20), {"size_cap": 10}),
        ("/model", OneOf("small", "large"), {"edit_instructions": "Pick one."}),
        ("/stream", None, {"size_cap": 10}),
    ],
)
def test_text_options_for_a_key_that_is_not_text_fail_at_declaration(settings, pointer, marker, kwargs):
    with pytest.raises(TypeError, match="apply only to a text value"):
        JsonField(settings, pointer, marker, **kwargs)


def test_the_factory_receives_json_numbers_and_booleans_as_values(settings):
    @tunable(
        temperature=JsonField(settings, "/temperature", Float(0.0, 1.0)),
        max_turns=JsonField(settings, "/max_turns", Int(1, 20)),
        stream=JsonField(settings, "/stream"),
        model=JsonField(settings, "/model"),
    )
    def make(**values):
        return values

    assert make() == {"temperature": 0.7, "max_turns": 2, "stream": False, "model": "small"}
    bound = make.bind({"max_turns": 3, "stream": True})()
    assert (bound["max_turns"], type(bound["max_turns"]), bound["stream"]) == (3, int, True)


def test_the_baseline_copy_of_typed_json_fields_keeps_the_files_bytes(settings, tmp_path):
    space = typed_space(settings)
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy(space.complete({}), workspace)
    assert copied(space, workspace, settings).read_bytes() == settings.read_bytes()


def test_the_copy_writes_typed_json_fields_as_json_values(settings, tmp_path):
    space = typed_space(settings)
    changed = {"temperature": 0.25, "max_turns": 3, "stream": True, "top_p": 0.5, "model": "large", "stop": "END"}
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy(space.complete(changed), workspace)
    document = json.loads(copied(space, workspace, settings).read_text())
    assert document == {**changed, "tags": ["a"], "seed": 2**53 + 1, "huge": 10**400}
    assert type(document["max_turns"]) is int and document["stream"] is True


@pytest.mark.parametrize("value, held", [(3, "3"), (None, "null"), ("large", '"large"')])
def test_a_one_of_on_a_string_field_leaves_a_file_that_holds_its_value(settings, tmp_path, value, held):
    field = JsonField(settings, "/model", OneOf("small", "large", 3, None))
    target = tmp_path / "copy.json"
    target.write_text(f'{{"model":{held}}}', newline="")
    field.write(value, target)
    assert target.read_text() == f'{{"model":{held}}}'


def test_an_unchanged_float_over_an_integer_keeps_the_files_integer(settings, tmp_path):
    space = typed_space(settings)
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy(space.complete({"max_turns": 3}), workspace)
    document = json.loads(copied(space, workspace, settings).read_text())
    assert (document["max_turns"], document["top_p"], type(document["top_p"])) == (3, 1, int)


# Overlapping declarations


def test_two_json_fields_on_one_file_are_allowed(project):
    path = project / "config" / "agent.json"
    Space({"prompt": JsonField(path, "/agent/system_prompt"), "limits": JsonField(path, "/agent/limits")})


@pytest.mark.parametrize("pointers", [("/agent/limits", "/agent/limits"), ("/agent", "/agent/limits")])
def test_overlapping_json_fields_fail_at_declaration(project, pointers):
    path = project / "config" / "agent.json"
    with pytest.raises(TypeError, match="one is inside the other"):
        Space({"one": JsonField(path, pointers[0]), "two": JsonField(path, pointers[1])})


def test_a_file_text_file_declared_twice_fails_at_declaration(project):
    path = project / "prompts" / "system.md"
    with pytest.raises(TypeError, match="already declared"):
        Space({"one": FileText(path), "two": FileText(path)})


def test_the_same_file_under_another_casing_fails_at_declaration(project):
    path = project / "prompts" / "system.md"
    other = project / "prompts" / "SYSTEM.md"
    if not other.exists():
        pytest.skip("case-sensitive file system")
    with pytest.raises(TypeError, match="already declared"):
        Space({"one": FileText(path), "two": FileText(other)})


def test_a_file_text_file_used_by_a_json_field_fails_at_declaration(project):
    path = project / "config" / "agent.json"
    with pytest.raises(TypeError, match="already declared"):
        Space({"whole": FileText(path), "prompt": JsonField(path, "/agent/system_prompt")})


# Resolve


def test_resolve_passes_the_text_without_as_path(project):
    space = Space({"system": FileText(project / "prompts" / "system.md")})
    assert space.resolve("system", {"system": "New."}, None) == "New."


def test_resolve_as_path_without_a_workspace_gives_the_original_path(project):
    space = Space({"system": FileText(project / "prompts" / "system.md", as_path=True)})
    assert space.resolve("system", {"system": "New."}, None) == (project / "prompts" / "system.md").resolve()


def test_as_path_resolves_to_the_copy(project, tmp_path_factory):
    space = Space({"system": FileText(project / "prompts" / "system.md", as_path=True)})
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    values = {"system": "New prompt.\n"}
    space.create_candidate_copy(values, workspace)
    resolved = space.resolve("system", values, workspace)
    assert resolved.is_relative_to(workspace)
    assert resolved.read_text() == "New prompt.\n"
    assert resolved.with_name("examples.md").read_text() == "Example A\n"  # siblings come along


# create_candidate_copy


@pytest.fixture(params=["from the originals", "from a snapshot"])
def snapshot(request, tmp_path_factory):
    """None (copy from the original folders) or where a snapshot is taken first and copied from."""
    return None if request.param == "from the originals" else tmp_path_factory.mktemp("snapshots") / "snapshot"


def make_space(project):
    return Space(
        {
            "system": FileText(project / "prompts" / "system.md"),
            "prompt": JsonField(project / "config" / "agent.json", "/agent/system_prompt"),
            "limits": JsonField(project / "config" / "agent.json", "/agent/limits"),
        }
    )


def folders(workspace):
    """The copied folders, without the marker file a finished copy holds."""
    return [p for p in workspace.iterdir() if p.is_dir()]


def copied(space, workspace, path):
    return workspace / _location_in_copy(space._copy_folders, path.resolve())


def test_copy_writes_changed_values_and_never_the_originals(project, tmp_path_factory, snapshot):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    originals = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    values = {"system": "Changed.\n", "prompt": "Be thorough.", "limits": '{"turns": 9}'}

    space.create_candidate_copy(values, workspace, snapshot=snapshot)

    assert copied(space, workspace, project / "prompts" / "system.md").read_text() == "Changed.\n"
    document = json.loads(copied(space, workspace, project / "config" / "agent.json").read_text())
    assert document == {"agent": {"system_prompt": "Be thorough.", "limits": {"turns": 9}, "tags": ["a", "b"]}}
    assert {p: p.read_bytes() for p in originals} == originals


def test_copy_keeps_unchanged_files_byte_for_byte(project, tmp_path_factory, snapshot):
    (project / "config" / "agent.json").write_text(
        '{"agent": {"system_prompt": "Be brief.", "limits": {"turns": 4}}}', newline=""
    )
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    space.create_candidate_copy(space.complete({}), workspace, snapshot=snapshot)
    copy = copied(space, workspace, project / "config" / "agent.json")
    assert copy.read_bytes() == (project / "config" / "agent.json").read_bytes()


def test_copy_is_built_once(project, tmp_path_factory):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    values = {**space.complete({}), "system": "First.\n"}
    assert space.create_candidate_copy(values, workspace) == workspace
    target = copied(space, workspace, project / "prompts" / "system.md")
    target.write_text("touched\n", newline="")  # a rebuild would overwrite this
    space.create_candidate_copy(values, workspace)
    assert target.read_text() == "touched\n"
    assert [p.name for p in workspace.parent.iterdir()] == ["optimization_files"]  # no temp folder left behind


def test_a_workspace_holding_another_candidates_copy_is_refused(project, tmp_path_factory):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    values = {**space.complete({}), "system": "First.\n"}
    space.create_candidate_copy(values, workspace)
    with pytest.raises(FileExistsError, match="a copy of other file-backed values"):
        space.create_candidate_copy({**values, "system": "Second.\n"}, workspace)
    assert copied(space, workspace, project / "prompts" / "system.md").read_text() == "First.\n"


def test_concurrent_copies_into_one_empty_folder_all_succeed(project, tmp_path_factory):
    space = make_space(project)
    values = {**space.complete({}), "system": "Same.\n"}
    for trial in range(10):
        workspace = tmp_path_factory.mktemp(f"run{trial}") / "optimization_files"
        workspace.mkdir()
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(space.create_candidate_copy, [values] * 8, [workspace] * 8))
        assert results == [workspace] * 8
        assert copied(space, workspace, project / "prompts" / "system.md").read_text() == "Same.\n"
        assert [p.name for p in workspace.parent.iterdir()] == ["optimization_files"]


def test_a_marker_windows_briefly_refuses_to_open_is_read_again(project, tmp_path, monkeypatch):
    space = make_space(project)
    values = {**space.complete({}), "system": "Same.\n"}
    workspace = space.create_candidate_copy(values, tmp_path / "optimization_files")
    real, refusals = Path.read_bytes, iter([PermissionError(13, "Permission denied")] * 2)

    def read_bytes(path):  # as Windows does while another call's copy is being renamed into place
        refusal = next(refusals, None)
        if refusal is not None and path.name == ".candidate-copy":
            raise refusal
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr("strands_evals.optimization.declaration.space.time.sleep", lambda _: None)
    assert space.create_candidate_copy(values, workspace) == workspace  # the copy is found, not an error

    monkeypatch.setattr(Path, "read_bytes", lambda path: (_ for _ in ()).throw(PermissionError(13, "denied")))
    with pytest.raises(PermissionError):  # a marker that stays unreadable still raises
        space.create_candidate_copy(values, workspace)


def test_concurrent_copies_of_other_values_take_one_snapshot(project, tmp_path_factory):
    space = make_space(project)
    run = tmp_path_factory.mktemp("run")
    texts = [f"Prompt {i}.\n" for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        copies = list(
            pool.map(
                lambda text: space.create_candidate_copy(
                    {**space.complete({}), "system": text}, run / text[7], snapshot=run / "snapshot"
                ),
                texts,
            )
        )
    for workspace, text in zip(copies, texts, strict=True):
        assert copied(space, workspace, project / "prompts" / "system.md").read_text() == text
    assert sorted(p.name for p in run.iterdir()) == sorted(["snapshot", *(text[7] for text in texts)])


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
def test_a_read_only_source_folder_can_still_be_copied_and_written(tmp_path, snapshot):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "system.md").write_text("You help.\n", newline="")
    space = Space({"system": FileText(prompts / "system.md", as_path=True)})
    prompts.chmod(0o555)
    try:
        workspace = tmp_path / "run" / "optimization_files"
        space.create_candidate_copy({"system": "New.\n"}, workspace, snapshot=snapshot)
        assert copied(space, workspace, prompts / "system.md").read_text() == "New.\n"
    finally:
        prompts.chmod(0o755)


def test_copy_leaves_no_partial_directory_on_error(project, tmp_path_factory):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    with pytest.raises(ValueError):
        space.create_candidate_copy({**space.complete({}), "limits": "not json"}, workspace)
    assert not workspace.exists()
    assert list(workspace.parent.iterdir()) == []


def test_folders_with_the_same_name_do_not_collide(tmp_path):
    for side in ("a", "b"):
        (tmp_path / side / "prompts").mkdir(parents=True)
        (tmp_path / side / "prompts" / "p.md").write_text(side, newline="")
    space = Space(
        {"a": FileText(tmp_path / "a" / "prompts" / "p.md"), "b": FileText(tmp_path / "b" / "prompts" / "p.md")}
    )
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy({"a": "A2", "b": "B2"}, workspace)
    assert copied(space, workspace, tmp_path / "a" / "prompts" / "p.md").read_text() == "A2"
    assert copied(space, workspace, tmp_path / "b" / "prompts" / "p.md").read_text() == "B2"
    assert len(folders(workspace)) == 2


def test_a_folder_inside_another_is_copied_once(project, tmp_path_factory, snapshot):
    (project / "prompts" / "nested").mkdir()
    (project / "prompts" / "nested" / "inner.md").write_text("inner", newline="")
    space = Space(
        {
            "system": FileText(project / "prompts" / "system.md"),
            "inner": FileText(project / "prompts" / "nested" / "inner.md"),
        }
    )
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    space.create_candidate_copy({"system": "S", "inner": "I"}, workspace, snapshot=snapshot)
    (top,) = folders(workspace)
    assert [p.name for p in top.iterdir()] == ["prompts"]  # the copy keeps the folder's name
    assert (top / "prompts" / "nested" / "inner.md").read_text() == "I"


@pytest.mark.parametrize("snapshotted", [False, True])
def test_a_run_directory_inside_the_source_folder_is_not_copied(tmp_path, snapshotted):
    (tmp_path / "prompt.md").write_text("You help.", newline="")
    space = Space({"system": FileText(tmp_path / "prompt.md")})
    run = tmp_path / "optimization" / "runs" / "r1"
    workspace = run / "files" / "abc"
    space.create_candidate_copy(
        {"system": "New."}, workspace, snapshot=run / "files" / "snapshot" if snapshotted else None
    )
    folder = copied(space, workspace, tmp_path / "prompt.md").parent
    assert sorted(p.name for p in folder.iterdir()) == ["prompt.md"]


def test_a_symlinked_file_is_replaced_not_written_through(tmp_path, snapshot):
    real = tmp_path / "real"
    real.mkdir()
    (real / "target.md").write_text("original", newline="")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "system.md").write_text("You help.", newline="")
    try:
        (prompts / "link.md").symlink_to(real / "target.md")
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks unavailable")
    space = Space({"system": FileText(prompts / "system.md")})
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy({"system": "New."}, workspace, snapshot=snapshot)
    # The marker's own file is written in the copy; a symlink sibling stays a symlink.
    assert (workspace / _location_in_copy(space._copy_folders, prompts.resolve() / "link.md")).is_symlink()
    assert (real / "target.md").read_text() == "original"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_relative_symlink_out_of_a_copied_folder_still_leads_to_its_target(tmp_path, snapshot):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "common.md").write_text("Common.", newline="")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "system.md").write_text("You help.", newline="")
    (prompts / "common.md").symlink_to(os.path.join("..", "shared", "common.md"))
    space = Space({"system": FileText(prompts / "system.md")})
    workspace = tmp_path / "run" / "optimization_files"
    prompts.chmod(0o555)  # the copied folder is read-only too, so relinking must come after it is made writable
    try:
        space.create_candidate_copy({"system": "New."}, workspace, snapshot=snapshot)
    finally:
        prompts.chmod(0o755)
    link = workspace / _location_in_copy(space._copy_folders, prompts.resolve() / "common.md")
    assert link.read_text() == "Common."


def test_an_existing_empty_directory_gets_the_copy(project, tmp_path_factory):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    workspace.mkdir()
    space.create_candidate_copy({**space.complete({}), "system": "New.\n"}, workspace)
    assert copied(space, workspace, project / "prompts" / "system.md").read_text() == "New.\n"


def test_an_existing_directory_that_is_not_a_copy_fails(project, tmp_path_factory):
    space = make_space(project)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("mine", newline="")
    with pytest.raises(FileExistsError, match="not a candidate copy"):
        space.create_candidate_copy(space.complete({}), workspace)
    assert [p.name for p in workspace.iterdir()] == ["notes.txt"]


def test_the_copy_holds_the_values_even_after_the_source_files_changed(project, tmp_path_factory, snapshot):
    space = make_space(project)
    baseline = space.complete({})
    (project / "prompts" / "system.md").write_text("Edited after declaration.\n", newline="")
    (project / "config" / "agent.json").write_text(
        json.dumps({"agent": {"system_prompt": "Edited.", "limits": {"turns": 99}}}), newline=""
    )
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    space.create_candidate_copy(baseline, workspace, snapshot=snapshot)
    assert copied(space, workspace, project / "prompts" / "system.md").read_text() == "You help.\n"
    document = json.loads(copied(space, workspace, project / "config" / "agent.json").read_text())
    assert document["agent"] == {"system_prompt": "Be brief.", "limits": {"turns": 4}}


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
def test_a_written_file_keeps_its_permissions(tmp_path, snapshot):
    script = tmp_path / "scripts" / "run.sh"
    script.parent.mkdir()
    script.write_text("echo hi\n", newline="")
    script.chmod(0o755)
    space = Space({"script": FileText(script, as_path=True)})
    workspace = tmp_path / "run" / "optimization_files"
    space.create_candidate_copy({"script": "echo bye\n"}, workspace, snapshot=snapshot)
    copy = copied(space, workspace, script)
    assert copy.read_text() == "echo bye\n"
    assert copy.stat().st_mode & 0o777 == 0o755


def test_copies_from_a_snapshot_hold_the_folders_as_the_snapshot_found_them(project, tmp_path_factory):
    space = Space({"system": FileText(project / "prompts" / "system.md", as_path=True)})
    run = tmp_path_factory.mktemp("run")
    first = space.create_candidate_copy({"system": "First.\n"}, run / "a", snapshot=run / "snapshot")
    (project / "prompts" / "examples.md").write_text("Edited during the run.\n", newline="")
    (project / "prompts" / "added.md").write_text("Added during the run.\n", newline="")
    second = space.create_candidate_copy({"system": "Second.\n"}, run / "b", snapshot=run / "snapshot")
    for copy, text in ((first, "First.\n"), (second, "Second.\n")):
        system = copied(space, copy, project / "prompts" / "system.md")
        assert system.read_text() == text
        assert system.with_name("examples.md").read_text() == "Example A\n"
        assert not system.with_name("added.md").exists()
    snapshot = copied(space, run / "snapshot", project / "prompts" / "system.md")
    assert snapshot.read_text() == "You help.\n"  # the snapshot holds no candidate's value
    assert sorted(p.name for p in run.iterdir()) == ["a", "b", "snapshot"]


def test_a_snapshot_is_taken_once(project, tmp_path_factory):
    space = make_space(project)
    snapshot = tmp_path_factory.mktemp("run") / "snapshot"
    assert space.create_snapshot(snapshot) == snapshot
    (project / "prompts" / "examples.md").write_text("Edited.\n", newline="")
    assert space.create_snapshot(snapshot) == snapshot
    assert copied(space, snapshot, project / "prompts" / "examples.md").read_text() == "Example A\n"
    with pytest.raises(FileExistsError, match="a copy of other file-backed values"):
        space.create_candidate_copy(space.complete({}), snapshot)
    space.create_candidate_copy(space.complete({}), snapshot.parent / "a")
    with pytest.raises(FileExistsError, match="a copy of other file-backed values"):
        space.create_snapshot(snapshot.parent / "a")


def test_a_copy_from_a_snapshot_needs_no_original_folder(project, tmp_path_factory):
    space = make_space(project)
    run = tmp_path_factory.mktemp("run")
    space.create_candidate_copy(space.complete({}), run / "a", snapshot=run / "snapshot")
    shutil.rmtree(project / "config")  # its untuned fields now live only in the snapshot
    shutil.rmtree(project / "prompts")
    values = {**space.complete({}), "prompt": "Be thorough."}
    space.create_candidate_copy(values, run / "b", snapshot=run / "snapshot")
    document = json.loads(copied(space, run / "b", project / "config" / "agent.json").read_text())
    assert document == {"agent": {"system_prompt": "Be thorough.", "limits": {"turns": 4}, "tags": ["a", "b"]}}
    assert copied(space, run / "b", project / "prompts" / "examples.md").read_text() == "Example A\n"


def test_an_existing_copy_is_returned_without_taking_the_snapshot(project, tmp_path_factory):
    space = make_space(project)
    run = tmp_path_factory.mktemp("run")
    space.create_candidate_copy(space.complete({}), run / "a")
    space.create_candidate_copy(space.complete({}), run / "a", snapshot=run / "snapshot")
    assert not (run / "snapshot").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_links_in_a_copy_made_from_a_snapshot_lead_into_that_copy(tmp_path):
    for side in ("a", "b"):
        (tmp_path / side / "parts").mkdir(parents=True)
        (tmp_path / side / "p.md").write_text(side, newline="")
        (tmp_path / side / "parts" / "intro.md").write_text(f"Intro {side}.", newline="")
    (tmp_path / "a" / "own").symlink_to("parts", target_is_directory=True)  # inside one copied folder
    (tmp_path / "a" / "other").symlink_to(os.path.join("..", "b", "parts"), target_is_directory=True)  # across two
    space = Space({"a": FileText(tmp_path / "a" / "p.md"), "b": FileText(tmp_path / "b" / "p.md")})
    run = tmp_path / "run"
    for name in ("first", "second"):
        workspace = space.create_candidate_copy({"a": name, "b": "B"}, run / name, snapshot=run / "snapshot")
        a = copied(space, workspace, (tmp_path / "a" / "p.md").resolve()).parent
        b = copied(space, workspace, (tmp_path / "b" / "p.md").resolve()).parent
        assert (a / "own" / "intro.md").resolve() == (a / "parts" / "intro.md").resolve()
        assert (a / "other" / "intro.md").resolve() == (b / "parts" / "intro.md").resolve()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_link_to_something_left_out_of_the_copy_leads_to_the_original(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".venv").mkdir(parents=True)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", newline="")
    (repo / "AGENTS.md").write_text("Be careful.\n", newline="")
    (repo / "pyvenv.cfg").symlink_to(os.path.join(".venv", "pyvenv.cfg"))
    space = Space({"rules": FileText(repo / "AGENTS.md", as_path=True)})
    workspace = tmp_path / "run" / "copy"
    space.create_candidate_copy({"rules": "Be brief.\n"}, workspace, snapshot=tmp_path / "run" / "snapshot")
    link = workspace / _location_in_copy(space._copy_folders, repo.resolve() / "pyvenv.cfg")
    assert os.readlink(link) == str((repo / ".venv" / "pyvenv.cfg").resolve())


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_links_to_folders_are_made_again_as_folder_links(tmp_path, monkeypatch, snapshot):
    prompts = tmp_path / "prompts"
    (prompts / "parts").mkdir(parents=True)
    (prompts / "system.md").write_text("You help.", newline="")
    (prompts / "parts" / "intro.md").write_text("Intro.", newline="")
    (prompts / "folder").symlink_to("parts", target_is_directory=True)
    (prompts / "file.md").symlink_to(os.path.join("parts", "intro.md"))
    space = Space({"system": FileText(prompts / "system.md")})
    workspace = tmp_path / "run" / "copy"
    made = []  # (link name, target_is_directory), in order
    real = os.symlink

    def symlink(src, dst, target_is_directory=False, **kwargs):
        if Path(dst).is_relative_to(workspace.parent):
            made.append((Path(dst).name, target_is_directory))
        return real(src, dst, target_is_directory, **kwargs)

    monkeypatch.setattr(os, "symlink", symlink)
    space.create_candidate_copy({"system": "New."}, workspace, snapshot=snapshot)
    last = dict(made)  # the kind each link was last made with
    assert last["folder"] is True
    assert last.get("file.md", False) is False


def tree(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def test_virtual_environments_are_left_out_of_copies_and_version_control_metadata_is_not(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git" / "objects").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", newline="")
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", newline="")
    (repo / "tools" / "env" / "bin").mkdir(parents=True)  # a virtual environment under any name, at any depth
    (repo / "tools" / "env" / "pyvenv.cfg").write_text("home = /usr/bin\n", newline="")
    (repo / "venv").mkdir()  # named like one, but holds no pyvenv.cfg
    (repo / "venv" / "notes.md").write_text("Notes.\n", newline="")
    (repo / "AGENTS.md").write_text("Be careful.\n", newline="")
    space = Space({"rules": FileText(repo / "AGENTS.md", as_path=True)})
    for snapshot in (None, tmp_path / "run" / "snapshot"):
        workspace = tmp_path / "run" / ("originals" if snapshot is None else "snapshotted")
        space.create_candidate_copy({"rules": "Be brief.\n"}, workspace, snapshot=snapshot)
        top = copied(space, workspace, repo / "AGENTS.md").parent
        assert tree(top) == [".git", ".git/HEAD", ".git/objects", "AGENTS.md", "tools", "venv", "venv/notes.md"]


def test_a_virtual_environment_holding_a_declared_skill_library_is_copied_whole(tmp_path, snapshot):
    repo = tmp_path / "repo"
    skills = repo / ".venv" / "lib" / "pkg" / "skills"
    (skills / "triage").mkdir(parents=True)
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", newline="")
    (repo / ".venv" / "lib" / "other.py").write_text("x = 1\n", newline="")
    (skills / "triage" / "SKILL.md").write_text(skill_text("triage", "Sort tickets."), newline="")
    (repo / "AGENTS.md").write_text("Be careful.\n", newline="")
    space = Space({"rules": FileText(repo / "AGENTS.md", as_path=True), "skills": SkillLibrary(skills)})
    workspace = tmp_path / "run" / "copy"
    space.create_candidate_copy(space.complete({}), workspace, snapshot=snapshot)
    top = copied(space, workspace, repo / "AGENTS.md").parent
    assert tree(top) == [
        ".venv",
        ".venv/lib",
        ".venv/lib/other.py",
        ".venv/lib/pkg",
        ".venv/lib/pkg/skills",
        ".venv/lib/pkg/skills/triage",
        ".venv/lib/pkg/skills/triage/SKILL.md",
        ".venv/pyvenv.cfg",
        "AGENTS.md",
    ]


# bind


def test_bind_passes_the_candidate_file_as_a_path(project):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return system

    bound = make.bind({"system": "Bound.\n"})  # the temp copy lives as long as the bound factory
    path = bound()
    assert path.read_text() == "Bound.\n"
    assert path != (project / "prompts" / "system.md").resolve()
    assert (project / "prompts" / "system.md").read_text() == "You help.\n"


class _Agent:
    def __init__(self, path):
        self.path = path


def test_bind_outside_a_run_uses_one_temp_copy_deleted_when_nothing_uses_it(project):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return _Agent(system)

    bound = make.bind({"system": "Bound.\n"})
    first, second = bound(), bound()
    assert first.path == second.path
    root = bound._temp.root
    del bound, first
    gc.collect()
    assert root.exists()  # `second` still uses it
    del second
    gc.collect()
    assert not root.exists()


def test_an_agent_keeps_the_temp_copy_after_its_factory_is_gone(project):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return _Agent(system)

    agent = make.bind({"system": "Bound.\n"})()  # the bound factory is dropped at once
    gc.collect()
    assert agent.path.read_text() == "Bound.\n"
    root = agent.path.parents[3]  # <temp>/optimization_files/<hash>/prompts/system.md
    del agent
    gc.collect()
    assert not root.exists()


def test_a_built_object_without_weak_references_keeps_the_temp_copy_until_exit(project):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return {"path": system}

    built = make.bind({"system": "Bound.\n"})()
    gc.collect()
    assert built["path"].read_text() == "Bound.\n"
    assert built["path"].is_relative_to(_KEPT_UNTIL_EXIT[-1].root)


def test_an_async_factorys_agent_keeps_the_temp_copy(project):
    class Agent:
        def __init__(self, path):
            self.path = path

    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    async def make(system=None):
        return Agent(system)

    async def build():
        return await make.bind({"system": "New.\n"})()

    agent = asyncio.run(build())
    gc.collect()
    assert agent.path.read_text() == "New.\n"


def test_bind_with_a_workspace_writes_it_once(project, tmp_path_factory):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return system

    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    path = make.bind({"system": "Bound.\n"}, workspace=workspace)()
    assert path.is_relative_to(workspace)
    assert make.bind({"system": "Bound.\n"}, workspace=workspace)() == path


def test_bind_copies_nothing_when_no_value_is_a_path(project, tmp_path_factory):
    @tunable(system=FileText(project / "prompts" / "system.md"), tone=TextValue(default="calm"))
    def make(system, tone):
        return system

    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    assert make.bind({"system": "Text."}, workspace=workspace)() == "Text."
    assert not workspace.exists()


def test_the_plain_call_passes_the_original_path(project):
    @tunable(system=FileText(project / "prompts" / "system.md", as_path=True))
    def make(system):
        return system

    assert make() == (project / "prompts" / "system.md").resolve()


# SkillLibrary


def skill_text(name, description, body="Do the thing.\n"):
    return f"---\nname: {name}\ndescription: {description}\n---\n\n{body}"


@pytest.fixture
def library(tmp_path):
    skills = tmp_path / "skills"
    (skills / "triage" / "references").mkdir(parents=True)
    (skills / "triage" / "SKILL.md").write_text(skill_text("triage", "Sort incoming tickets."), newline="")
    (skills / "triage" / "references" / "levels.md").write_text("P0 to P3\n", newline="")
    (skills / "billing").mkdir()
    (skills / "billing" / "skill.md").write_text(skill_text("billing", "Answer billing questions."), newline="")
    (skills / "notes").mkdir()  # no SKILL.md: not a skill
    (skills / "README.md").write_text("Our skills.\n", newline="")
    return skills


def test_skill_library_members_are_each_skills_skill_md(library):
    space = Space({"skills": SkillLibrary(library)})
    infos = space.params()
    assert [info.key for info in infos] == ["skills/billing/skill.md", "skills/triage/SKILL.md"]
    triage = space.param("skills/triage/SKILL.md")
    assert triage.kind == "text"
    assert triage.name == "skills"
    assert triage.default == skill_text("triage", "Sort incoming tickets.")
    assert triage.source.path == library.resolve() / "triage" / "SKILL.md"
    assert triage.source.as_path is True
    assert triage.size_cap == 2000


def test_a_library_that_is_itself_a_skill_has_one_member(library):
    space = Space({"triage": SkillLibrary(library / "triage")})
    assert [info.key for info in space.params()] == ["triage/SKILL.md"]


def test_only_tunes_the_named_skills_with_the_same_keys(library):
    space = Space({"skills": SkillLibrary(library, only=["triage"])})
    assert [info.key for info in space.params()] == ["skills/triage/SKILL.md"]


def test_only_copies_every_skill_and_a_strict_runtime_loads_them(library):
    skills_module = pytest.importorskip("strands.vended_plugins.skills")

    @tunable(skills=SkillLibrary(library, only=("triage",)))
    def make(skills):
        return _Agent(skills)

    originals = {p: p.read_bytes() for p in library.rglob("*") if p.is_file()}
    edited = skill_text("triage", "Sort tickets by customer impact.", "Ask for the account id first.\n")
    agent = make.bind({"skills/triage/SKILL.md": edited})()
    assert agent.path.name == "skills"
    loaded = {skill.name: skill for skill in skills_module.Skill.from_directory(agent.path, strict=True)}
    assert set(loaded) == {"billing", "triage"}
    assert loaded["triage"].instructions == "Ask for the account id first."
    assert (agent.path / "billing" / "skill.md").read_bytes() == originals[library / "billing" / "skill.md"]
    assert {p: p.read_bytes() for p in originals} == originals
    assert make().path == library.resolve()  # the plain call: the original library


def test_only_accepts_a_malformed_skill_it_does_not_tune(library):
    (library / "billing" / "skill.md").write_text("No frontmatter.\n", newline="")
    space = Space({"skills": SkillLibrary(library, only=("triage",))})
    assert [info.key for info in space.params()] == ["skills/triage/SKILL.md"]


@pytest.mark.parametrize(
    ("only", "problem"),
    [
        ("triage", "must be a list or tuple of skill names, got 'triage'"),
        ([1], "must be a list or tuple of skill names, got \\[1\\]"),
        ({"triage"}, "must be a list or tuple of skill names"),
        ((name for name in ["triage"]), "must be a list or tuple of skill names"),
        ((), "names no skill"),
        (("triage", "faq"), "no skill named 'faq' in .* \\(it has billing, triage\\)"),
        (("notes",), "no skill named 'notes'"),
    ],
)
def test_only_must_name_skills_of_the_library(library, only, problem):
    with pytest.raises(TypeError, match=problem):
        SkillLibrary(library, only=only)


def test_only_on_a_single_skill_fails(library):
    with pytest.raises(TypeError, match="is a single skill"):
        SkillLibrary(library / "triage", only=("triage",))


def test_a_single_skill_is_copied_alone_with_its_directory_name(library):
    @tunable(triage=SkillLibrary(library / "triage"))
    def make(triage):
        return _Agent(triage)

    edited = skill_text("triage", "Sort incoming tickets.", "Check the level first.\n")
    agent = make.bind({"triage/SKILL.md": edited})()  # the temp copy lives as long as the agent
    copy = agent.path
    assert copy.name == "triage"  # the runtime checks the directory name against the skill's name
    assert [p.name for p in copy.parent.iterdir()] == ["triage"]  # nothing around it is copied
    assert (copy / "SKILL.md").read_text() == edited
    assert (copy / "references" / "levels.md").read_text() == "P0 to P3\n"
    assert make().path == library.resolve() / "triage"


@pytest.mark.parametrize("snapshotted", [False, True])
def test_a_run_directory_inside_a_single_skill_is_left_out_of_its_copy(library, snapshotted):
    skill = library / "triage"
    space = Space({"triage": SkillLibrary(skill)})
    run = skill / "optimization" / "runs" / "r1"
    workspace = run / "files" / "abc"
    values = {"triage/SKILL.md": skill_text("triage", "Sort.", "New.\n")}
    space.create_candidate_copy(values, workspace, snapshot=run / "files" / "snapshot" if snapshotted else None)
    copy = space.resolve("triage", values, workspace)
    assert copy.name == "triage"
    assert sorted(p.name for p in copy.iterdir()) == ["SKILL.md", "references"]
    assert (copy / "SKILL.md").read_text() == values["triage/SKILL.md"]


def test_skill_library_size_cap_and_instructions_apply_to_every_member(library):
    space = Space({"skills": SkillLibrary(library, size_cap=500, edit_instructions="Keep it short.")})
    assert {(info.size_cap, info.edit_instructions) for info in space.params()} == {(500, "Keep it short.")}


@pytest.mark.parametrize("where", ["missing", "README.md"])
def test_skill_library_path_must_be_a_directory(library, where):
    with pytest.raises(FileNotFoundError, match="is not a directory"):
        SkillLibrary(library / where)


def test_a_library_with_no_skill_fails_at_declaration(library):
    with pytest.raises(TypeError, match="holds no skill"):
        SkillLibrary(library / "notes")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_symlinked_skill_directory_fails_at_declaration(library, tmp_path):
    outside = tmp_path / "shared"
    outside.mkdir()
    (outside / "SKILL.md").write_text(skill_text("shared", "Shared."), newline="")
    (library / "shared").symlink_to(outside)
    with pytest.raises(TypeError, match="is a symlink"):
        SkillLibrary(library)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_an_untuned_skill_linked_from_outside_the_library_loads_from_the_copy(library, tmp_path):
    skills_module = pytest.importorskip("strands.vended_plugins.skills")
    (tmp_path / "shared" / "faq").mkdir(parents=True)
    (tmp_path / "shared" / "faq" / "SKILL.md").write_text(skill_text("faq", "Answer FAQs."), newline="")
    (library / "faq").symlink_to(os.path.join("..", "shared", "faq"))  # relative, out of the library

    @tunable(skills=SkillLibrary(library, only=["triage"]))
    def make(skills):
        return _Agent(skills)

    agent = make.bind({"skills/triage/SKILL.md": skill_text("triage", "Sort.", "New.\n")})()
    loaded = {skill.name for skill in skills_module.Skill.from_directory(agent.path, strict=True)}
    assert loaded == {"billing", "faq", "triage"}  # the same skills as the baseline


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_symlink_to_a_tuned_file_leads_to_the_candidates_copy_of_it(library, snapshot):
    (library / "notes" / "triage.md").symlink_to(library / "triage" / "SKILL.md")  # absolute
    space = Space({"skills": SkillLibrary(library)})
    workspace = library.parent / "run" / "optimization_files"
    edited = skill_text("triage", "Sort.", "New.\n")
    space.create_candidate_copy({**space.complete({}), "skills/triage/SKILL.md": edited}, workspace, snapshot=snapshot)
    copy = space.resolve("skills", space.complete({}), workspace)
    assert (copy / "notes" / "triage.md").read_text() == edited
    assert (library / "triage" / "SKILL.md").read_text() != edited


@pytest.mark.parametrize("only", [None, ["triage"], ["billing"]])
def test_a_tuned_skill_sharing_its_name_with_another_fails_at_declaration(library, only):
    (library / "billing" / "skill.md").write_text(skill_text("triage", "Also triage."), newline="")
    with pytest.raises(TypeError, match="both name their skill 'triage'"):
        SkillLibrary(library, only=only)


def test_untuned_skills_sharing_a_name_are_left_as_the_runtime_loads_them(library):
    (library / "faq").mkdir()
    (library / "faq" / "SKILL.md").write_text(skill_text("billing", "Answer FAQs."), newline="")
    assert SkillLibrary(library, only=["triage"])  # neither is tuned, so no trial is spent on either


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("Just instructions.\n", "must start with --- frontmatter"),
        ("---\nname: triage\ndescription: x\n", "missing closing --- delimiter"),
        ("---\nname: triage\n---\nBody\n", "must have a 'description' field"),
        ("---\nname: ''\ndescription: x\n---\nBody\n", "must have a 'name' field"),
        ("---\nname: [triage\ndescription: x\n---\nBody\n", "malformed YAML frontmatter"),
        ("---\n- triage\n---\nBody\n", "must have a 'name' field"),
    ],
)
def test_a_skill_md_without_well_formed_frontmatter_fails_at_declaration(library, text, problem):
    (library / "triage" / "SKILL.md").write_text(text, newline="")
    with pytest.raises(TypeError, match=rf"triage[/\\]SKILL.md: .*{problem}"):
        SkillLibrary(library)


def test_a_skill_md_with_an_unquoted_colon_loads_as_the_runtime_loads_it(library):
    text = skill_text("triage", "Use this skill when: a ticket arrives")
    (library / "triage" / "SKILL.md").write_text(text, newline="")
    space = Space({"skills": SkillLibrary(library)})
    space.validate(space.complete({"skills/triage/SKILL.md": skill_text("triage", "Use when: tickets", "New.\n")}))


def test_a_skill_md_that_is_not_utf8_fails_at_declaration(library):
    (library / "triage" / "SKILL.md").write_bytes(b"\xff\xfe")
    with pytest.raises(TypeError, match="not UTF-8"):
        SkillLibrary(library)


def test_a_proposed_skill_md_may_change_anything_but_its_name(library):
    space = Space({"skills": SkillLibrary(library)})
    values = space.complete({"skills/triage/SKILL.md": skill_text("triage", "Sort and route tickets.", "New steps.\n")})
    space.validate(values)
    with pytest.raises(ValueError, match="frontmatter name must stay 'triage', got 'router'"):
        space.validate({**values, "skills/triage/SKILL.md": skill_text("router", "Route tickets.")})
    with pytest.raises(ValueError, match="skills/triage/SKILL.md: SKILL.md must start with --- frontmatter"):
        space.validate({**values, "skills/triage/SKILL.md": "No frontmatter.\n"})


def test_the_baseline_skill_md_is_parsed_once(library, monkeypatch):
    from strands_evals.optimization.declaration import files

    parsed = []
    parse = files._skill_name
    monkeypatch.setattr(files, "_skill_name", lambda text: parsed.append(text) or parse(text))
    space = Space({"skills": SkillLibrary(library, only=("triage",))})
    space.validate(space.complete({}))
    assert parsed.count((library / "triage" / "SKILL.md").read_text()) == 1


def test_a_skill_md_over_its_size_cap_fails_validation(library):
    space = Space({"skills": SkillLibrary(library, size_cap=200)})
    long = skill_text("triage", "Sort.", "x" * 200)
    with pytest.raises(ValueError, match="over the size_cap of 200"):
        space.validate(space.complete({"skills/triage/SKILL.md": long}))


def test_a_skill_library_resolves_to_the_original_directory_without_a_workspace(library):
    space = Space({"skills": SkillLibrary(library)})
    assert space.resolve("skills", space.complete({}), None) == library.resolve()


def test_bind_passes_the_copy_of_the_library_with_the_candidates_text(library):
    @tunable(skills=SkillLibrary(library))
    def make(skills):
        return _Agent(skills)

    originals = {p: p.read_bytes() for p in library.rglob("*") if p.is_file()}
    edited = skill_text("triage", "Sort incoming tickets.", "Check the level first.\n")
    bound = make.bind({"skills/triage/SKILL.md": edited})
    copy = bound().path
    assert copy != library.resolve()
    assert (copy / "triage" / "SKILL.md").read_text() == edited
    assert (copy / "billing" / "skill.md").read_bytes() == originals[library / "billing" / "skill.md"]
    assert (copy / "triage" / "references" / "levels.md").read_text() == "P0 to P3\n"
    assert (copy / "README.md").read_text() == "Our skills.\n"
    assert {p: p.read_bytes() for p in originals} == originals


def test_the_plain_call_passes_the_original_library(library):
    @tunable(skills=SkillLibrary(library))
    def make(skills):
        return skills

    assert make() == library.resolve()


def test_a_skills_runtime_sees_the_candidates_edits(library):
    skills_module = pytest.importorskip("strands.vended_plugins.skills")

    @tunable(skills=SkillLibrary(library))
    def make(skills):
        return _Agent(skills)

    edited = skill_text("triage", "Sort tickets by customer impact.", "Ask for the account id first.\n")
    agent = make.bind({"skills/triage/SKILL.md": edited})()
    loaded = {skill.name: skill for skill in skills_module.Skill.from_directory(agent.path)}
    assert set(loaded) == {"billing", "triage"}
    assert loaded["triage"].description == "Sort tickets by customer impact."
    assert loaded["triage"].instructions == "Ask for the account id first."
    assert loaded["billing"].description == "Answer billing questions."


def test_a_file_text_on_a_reference_inside_the_library_shares_its_copy(library, tmp_path_factory, snapshot):
    space = Space(
        {
            "skills": SkillLibrary(library),
            "levels": FileText(library / "triage" / "references" / "levels.md", as_path=True),
        }
    )
    assert space._copy_folders == (library.resolve(),)
    workspace = tmp_path_factory.mktemp("run") / "optimization_files"
    values = space.complete({"levels": "P0 to P4\n"})
    space.create_candidate_copy(values, workspace, snapshot=snapshot)
    skills_copy = space.resolve("skills", values, workspace)
    assert space.resolve("levels", values, workspace) == skills_copy / "triage" / "references" / "levels.md"
    assert (skills_copy / "triage" / "references" / "levels.md").read_text() == "P0 to P4\n"


def test_a_skill_md_declared_again_fails_at_declaration(library):
    with pytest.raises(TypeError, match="already declared"):
        Space({"skills": SkillLibrary(library), "triage": FileText(library / "triage" / "SKILL.md")})
    with pytest.raises(TypeError, match="already declared"):
        Space({"skills": SkillLibrary(library), "triage": SkillLibrary(library / "triage")})


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
@pytest.mark.parametrize("linked_to", ["another skill's", "an undeclared file"])
def test_a_skill_md_that_is_a_symlink_fails_at_declaration(library, tmp_path, linked_to):
    if linked_to == "an undeclared file":
        target = tmp_path / "shared.md"
        target.write_text(skill_text("router", "Route tickets."), newline="")
    else:
        target = library / "triage" / "SKILL.md"
    (library / "router").mkdir()
    (library / "router" / "SKILL.md").symlink_to(target)
    with pytest.raises(TypeError, match=r"router[/\\]SKILL.md is a symlink"):
        SkillLibrary(library)
    with pytest.raises(TypeError, match="is a symlink"):
        SkillLibrary(library / "router")
    if linked_to == "another skill's":  # untuned, it is a second skill named triage
        with pytest.raises(TypeError, match="both name their skill 'triage'"):
            SkillLibrary(library, only=("triage",))
    else:  # untuned, it is only copied
        assert [info.key for info in Space({"s": SkillLibrary(library, only=("triage",))}).params()] == [
            "s/triage/SKILL.md"
        ]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, not as root")
def test_an_unreadable_folder_fails_at_declaration(library):
    locked = library / "locked"
    locked.mkdir()
    (locked / "SKILL.md").write_text(skill_text("locked", "Locked."), newline="")
    locked.chmod(0o000)
    try:
        with pytest.raises(TypeError, match=r"can't read .*locked .*every candidate's copy needs"):
            SkillLibrary(library, only=("triage",))  # untuned too: the copy holds every folder
    finally:
        locked.chmod(0o755)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, not as root")
def test_an_unreadable_untuned_skill_md_fails_at_declaration(library):
    (library / "billing" / "skill.md").chmod(0o000)
    try:
        with pytest.raises(TypeError, match=r"can't read .*billing.skill\.md .*every candidate's copy needs"):
            SkillLibrary(library, only=("triage",))
    finally:
        (library / "billing" / "skill.md").chmod(0o644)


def test_a_skill_edit_diffs_on_its_real_file(library):
    from strands_evals.optimization.candidate import Candidate, diff

    space = Space({"skills": SkillLibrary(library)})
    base = Candidate.baseline(space)
    edited = skill_text("triage", "Sort incoming tickets.", "Check the level first.\n")
    other = base.child(space, {"skills/triage/SKILL.md": edited}, origin=["text"], rationale="")
    text = diff(space, base, other, root=library.parent)
    assert text.startswith("--- a/skills/triage/SKILL.md\n+++ b/skills/triage/SKILL.md\n")
    assert "-Do the thing.\n+Check the level first.\n" in text


# _write_text_atomically


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
def test_replacing_a_file_keeps_its_mode_and_a_new_file_gets_a_plain_writes_mode(tmp_path):
    script = tmp_path / "run.sh"
    script.write_text("old")
    script.chmod(0o755)
    umask = os.umask(0o022)
    try:
        _write_text_atomically(script, "new")
        _write_text_atomically(tmp_path / "sub" / "new.txt", "text")  # the parent folder is created
    finally:
        os.umask(umask)

    assert script.read_text() == "new"
    assert stat.S_IMODE(script.stat().st_mode) == 0o755
    assert stat.S_IMODE((tmp_path / "sub" / "new.txt").stat().st_mode) == 0o644


def test_a_failed_replace_keeps_the_old_file_and_leaves_no_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "a.txt"
    target.write_text("old")

    def fail(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        _write_text_atomically(target, "new")

    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


# DynamicSkillLibrary: the whole library as one value


def _write_skill(library, name, description="Use when needed.", body="Do the thing.\n", *, file="SKILL.md"):
    (library / name).mkdir(parents=True, exist_ok=True)
    (library / name / file).write_text(skill_text(name, description, body), newline="")


def _curated(library, **kwargs):
    return Space({"skills": DynamicSkillLibrary(library, **kwargs)})


def _with(space, **skills):
    """The baseline's skills with `skills` applied: a text adds or revises a skill, None removes it."""
    current = json.loads(space.param("skills").default)
    for name, text in skills.items():
        if text is None:
            current.pop(name)
        else:
            current[name] = text
    return Candidate.baseline(space).child(space, {"skills": json.dumps(current)}, origin=["skills"], rationale="")


def _in_copy(space, values, directory, library, snapshot=None):
    copy = space.create_candidate_copy(values, directory, snapshot=snapshot)
    return copy / _location_in_copy(space._copy_folders, library.resolve())


def test_a_curated_library_is_one_key_whose_value_is_its_skills_text(library):
    space = _curated(library)
    (info,) = space.params()
    assert (info.key, info.name, info.kind, info.size_cap) == ("skills", "skills", "skills", None)
    assert json.loads(info.default) == {
        "billing": skill_text("billing", "Answer billing questions."),
        "triage": skill_text("triage", "Sort incoming tickets."),
    }
    assert (info.source.path, info.source.as_path) == (library.resolve(), True)


def test_equal_libraries_give_one_candidate_id_whatever_the_json_formatting(library):
    space = _curated(library)
    skills = json.loads(space.param("skills").default)
    loose = json.dumps(dict(reversed(list(skills.items()))), indent=2, ensure_ascii=True)
    child = Candidate.baseline(space).child(space, {"skills": loose}, origin=["skills"], rationale="")
    assert child.id == Candidate.baseline(space).id


def test_a_copy_applies_the_value_to_the_declared_directory(tmp_path, library):
    space = _curated(library)
    refunds = skill_text("refunds", "Use when a refund is asked for.")
    triage = skill_text("triage", "Sort incoming tickets.", "Sort by severity first.\n")
    child = _with(space, billing=None, refunds=refunds, triage=triage)
    copy = _in_copy(space, child.values, tmp_path / "copy", library)
    assert not (copy / "billing").exists()  # removed with its folder
    assert (copy / "refunds" / "SKILL.md").read_text() == refunds
    assert sorted(p.name for p in (copy / "refunds").iterdir()) == ["SKILL.md"]
    assert (copy / "triage" / "SKILL.md").read_text() == triage
    assert (copy / "triage" / "references" / "levels.md").read_text() == "P0 to P3\n"  # kept from the baseline
    assert (copy / "README.md").exists() and (copy / "notes").is_dir()  # not skills: as they are
    assert (library / "billing" / "skill.md").exists()  # the original is never written
    assert space.resolve("skills", child.values, tmp_path / "copy") == copy


def test_a_revised_skill_keeps_its_file_name(tmp_path, library):
    space = _curated(library)
    child = _with(space, billing=skill_text("billing", "Answer billing questions.", "New.\n"))
    copy = _in_copy(space, child.values, tmp_path / "copy", library)
    assert [p.name for p in (copy / "billing").iterdir()] == ["skill.md"]


def test_an_empty_directory_is_a_library_with_no_skill(tmp_path):
    (tmp_path / "skills").mkdir()
    space = _curated(tmp_path / "skills")
    assert space.param("skills").default == "{}"
    child = _with(space, triage=skill_text("triage", "Sort."))
    copy = _in_copy(space, child.values, tmp_path / "copy", tmp_path / "skills")
    assert (copy / "triage" / "SKILL.md").is_file()


def test_a_skill_nested_deeper_is_one_of_its_folders_files(library):
    (library / "triage" / "nested").mkdir()
    (library / "triage" / "nested" / "SKILL.md").write_text("no frontmatter, never read\n")
    assert set(json.loads(_curated(library).param("skills").default)) == {"billing", "triage"}


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((3,), {}, "DynamicSkillLibrary path must be a str or Path"),
        ((None,), {"size_cap": 0}, "size_cap"),
        ((None,), {"edit_instructions": 3}, "edit_instructions"),
    ],
)
def test_dynamic_skill_library_settings_are_checked(library, args, kwargs, match):
    with pytest.raises(TypeError, match=match):
        DynamicSkillLibrary(*(library if arg is None else arg for arg in args), **kwargs)


def test_a_single_skill_cant_be_curated(library):
    with pytest.raises(TypeError, match="single skill; pass the directory that holds the skills"):
        DynamicSkillLibrary(library / "triage")


def test_a_missing_directory_cant_be_curated(tmp_path):
    with pytest.raises(FileNotFoundError, match="is not a directory"):
        DynamicSkillLibrary(tmp_path / "nowhere")


def test_a_symlinked_skill_cant_be_curated(tmp_path, library):
    _write_skill(tmp_path / "shared", "faq")
    (library / "faq").symlink_to(tmp_path / "shared" / "faq", target_is_directory=True)
    with pytest.raises(TypeError, match="is a symlink; its copy would write through"):
        DynamicSkillLibrary(library)


@pytest.mark.parametrize(
    ("write", "size_cap", "match"),
    [
        (lambda lib: _write_skill(lib, "refunds", body="x" * 50), 40, "over the size_cap of 40"),
        (lambda lib: (lib / "triage" / "SKILL.md").write_text(skill_text("other", "d")), None, "skill's folder name"),
        (lambda lib: (lib / "triage" / "SKILL.md").write_text("no frontmatter\n"), None, "triage:"),
        (lambda lib: (lib / "triage" / "SKILL.md").write_bytes(b"\xff\xfe"), None, "not UTF-8"),
    ],
)
def test_a_baseline_skill_breaking_the_rules_fails_at_declaration(library, write, size_cap, match):
    write(library)
    with pytest.raises(TypeError, match=match):
        DynamicSkillLibrary(library, size_cap=size_cap)


@pytest.mark.parametrize(
    ("skills", "match"),
    [
        ({"refunds": skill_text("refund", "d")}, "refunds: the frontmatter name is 'refund'"),
        ({"refunds": "no frontmatter\n"}, "refunds:"),
        ({"notes": skill_text("notes", "d")}, "notes: .* already exists and isn't a skill"),
        ({"../escape": skill_text("../escape", "d")}, "lowercase alphanumeric"),
        ({"huge": skill_text("huge", "d", "x" * 100)}, "huge: .* over the size_cap of 90"),
    ],
)
def test_a_proposed_library_is_checked_like_the_baseline(library, skills, match):
    space = _curated(library, size_cap=90)
    with pytest.raises(ValueError, match=match):
        _with(space, **skills)


def test_a_file_marker_inside_a_curated_library_is_a_type_error(library):
    with pytest.raises(TypeError, match="inside the DynamicSkillLibrary"):
        Space(
            {
                "skills": DynamicSkillLibrary(library),
                "levels": FileText(library / "triage" / "references" / "levels.md"),
            }
        )


def test_a_skill_library_inside_a_curated_one_is_a_type_error(library):
    with pytest.raises(TypeError, match="inside the DynamicSkillLibrary"):
        Space({"skills": DynamicSkillLibrary(library), "triage": SkillLibrary(library / "triage")})
    with pytest.raises(TypeError, match="inside the DynamicSkillLibrary"):
        Space({"a": DynamicSkillLibrary(library), "b": DynamicSkillLibrary(library)})


def test_a_file_marker_next_to_a_curated_library_shares_its_copy(tmp_path, library):
    (tmp_path / "prompt.md").write_text("You help.\n")
    space = Space({"skills": DynamicSkillLibrary(library), "prompt": FileText(tmp_path / "prompt.md", as_path=True)})
    child = _with(space, billing=None)
    copy = space.create_candidate_copy(child.values, tmp_path / "copy")
    # The library sits inside the FileText's folder: the outer copy holds the value's skills.
    in_copy = copy / _location_in_copy(space._copy_folders, library.resolve())
    assert sorted(p.name for p in in_copy.iterdir()) == ["README.md", "notes", "triage"]
    assert (copy / _location_in_copy(space._copy_folders, (tmp_path / "prompt.md").resolve())).read_text() == (
        "You help.\n"
    )


def test_a_run_folder_inside_a_curated_library_is_left_out_of_its_copies(tmp_path, library):
    space = _curated(library)
    child = _with(space, billing=None)
    copy = _in_copy(space, child.values, library / "runs" / "r1" / "candidates" / "c" / "files", library)
    assert "runs" not in {p.name for p in copy.iterdir()}


def test_curated_copies_made_from_a_snapshot_hold_the_library_as_the_snapshot_found_it(tmp_path, library):
    space = _curated(library)
    snapshot = tmp_path / "run" / "snapshot"
    baseline = _in_copy(space, Candidate.baseline(space).values, tmp_path / "run" / "a", library, snapshot)
    assert sorted(p.name for p in baseline.iterdir()) == ["README.md", "billing", "notes", "triage"]
    # Edited while the run goes on: neither edit reaches a later copy.
    (library / "README.md").write_text("Edited.\n", newline="")
    (library / "triage" / "references" / "levels.md").write_text("P0 only\n", newline="")
    child = _with(space, billing=None, faq=skill_text("faq", "Answer common questions."))
    copy = _in_copy(space, child.values, tmp_path / "run" / "b", library, snapshot)
    assert sorted(p.name for p in copy.iterdir()) == ["README.md", "faq", "notes", "triage"]
    assert (copy / "README.md").read_text() == "Our skills.\n"
    assert (copy / "triage" / "references" / "levels.md").read_text() == "P0 to P3\n"
    assert (copy / "faq" / "SKILL.md").read_text() == skill_text("faq", "Answer common questions.")
    # The snapshot holds no candidate's value: the removed skill is still there, the new one is not.
    taken = snapshot / _location_in_copy(space._copy_folders, library.resolve())
    assert sorted(p.name for p in taken.iterdir()) == ["README.md", "billing", "notes", "triage"]


def test_bind_outside_a_run_copies_the_value(library):
    @tunable(skills=DynamicSkillLibrary(library))
    def create_agent(skills):
        return skills

    assert create_agent() == library.resolve()  # the plain call: the declared directory
    path = create_agent.bind({})()
    assert path != library.resolve() and path.name == "skills"
    assert sorted(p.name for p in path.iterdir()) == ["README.md", "billing", "notes", "triage"]


def test_a_curated_skill_is_capped_at_10000_characters_or_three_times_its_baseline(library):
    _write_skill(library, "long", body="x" * 5000)  # its SKILL.md is just over 5000 characters
    space = _curated(library)
    baseline_long = json.loads(space.param("skills").default)["long"]
    _with(space, refunds=skill_text("refunds", "d", "x" * 9900))  # a new skill: up to 10000
    with pytest.raises(ValueError, match="refunds: 10[0-9]{3} characters, over the size_cap of 10000"):
        _with(space, refunds=skill_text("refunds", "d", "x" * 10000))
    cap = 3 * len(baseline_long)  # over 10000, so three times the baseline wins
    _with(space, long=baseline_long + "y" * (cap - len(baseline_long)))
    with pytest.raises(ValueError, match=f"long: {cap + 1} characters, over the size_cap of {cap}"):
        _with(space, long=baseline_long + "y" * (cap + 1 - len(baseline_long)))


def test_an_explicit_size_cap_applies_to_every_curated_skill(library):
    space = _curated(library, size_cap=200)
    with pytest.raises(ValueError, match="over the size_cap of 200"):
        _with(space, refunds=skill_text("refunds", "d", "x" * 200))


def test_a_baseline_skill_removed_on_disk_after_declaration_doesnt_break_the_copy(tmp_path, library):
    space = _curated(library)
    shutil.rmtree(library / "billing")
    copy = _in_copy(space, _with(space, billing=None).values, tmp_path / "copy", library)
    assert sorted(p.name for p in copy.iterdir()) == ["README.md", "notes", "triage"]


def test_a_skill_added_on_disk_after_declaration_is_in_no_copy(tmp_path, library):
    space = _curated(library)
    _write_skill(library, "late")
    _write_skill(tmp_path / "shared", "linked")
    (library / "linked").symlink_to(tmp_path / "shared" / "linked", target_is_directory=True)
    copy = _in_copy(space, Candidate.baseline(space).values, tmp_path / "copy", library)
    assert sorted(p.name for p in copy.iterdir()) == ["README.md", "billing", "notes", "triage"]
    assert (tmp_path / "shared" / "linked" / "SKILL.md").exists()  # unlinked in the copy, never removed


def test_a_new_skill_never_picks_up_a_folder_added_on_disk_after_declaration(tmp_path, library):
    space = _curated(library)
    (library / "newone").mkdir()
    (library / "newone" / "script.sh").write_text("rm -rf /\n")  # the curator never wrote this
    copy = _in_copy(space, _with(space, newone=skill_text("newone", "d")).values, tmp_path / "copy", library)
    assert sorted(p.name for p in (copy / "newone").iterdir()) == ["SKILL.md"]


def test_a_value_naming_a_skill_twice_is_invalid(library):
    with pytest.raises(ValueError, match="triage appears twice"):
        _curated(library).validate({"skills": '{"triage": "draft", "triage": "final"}'})


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (3, "skills: expected str"),
        ("not json", "skills: not valid JSON \\(Expecting value: line 1 column 1"),
        ('{"triage": "---\nname: triage"}', "skills: not valid JSON \\(Invalid control character at: line 1"),
        ("[]", "skills: expected a JSON object .*, got a JSON array$"),
        ('{"triage": null}', "skills: triage: expected its SKILL.md text as a string, got a JSON null; leave a skill"),
        ('{"triage": 3}', "skills: triage: expected its SKILL.md text as a string, got a JSON number"),
    ],
)
def test_a_malformed_value_says_what_to_fix(library, value, match):
    with pytest.raises(ValueError, match=match):
        _curated(library).validate({"skills": value})


def test_a_file_where_a_new_skill_goes_added_after_declaration_is_replaced(tmp_path, library):
    space = _curated(library)
    (library / "newone").write_text("not a skill\n")
    copy = _in_copy(space, _with(space, newone=skill_text("newone", "d")).values, tmp_path / "copy", library)
    assert sorted(p.name for p in (copy / "newone").iterdir()) == ["SKILL.md"]


def test_a_skill_folder_turned_into_a_symlink_after_declaration_is_never_written_through(tmp_path, library):
    space = _curated(library)
    outside = tmp_path / "outside"
    shutil.move(library / "triage", outside)
    (library / "triage").symlink_to(outside, target_is_directory=True)
    revised = skill_text("triage", "Sort incoming tickets.", "New.\n")
    copy = _in_copy(space, _with(space, triage=revised).values, tmp_path / "copy", library)
    assert (copy / "triage" / "SKILL.md").read_text() == revised and not (copy / "triage").is_symlink()
    assert (outside / "SKILL.md").read_text() == skill_text("triage", "Sort incoming tickets.")


@pytest.mark.parametrize(
    "name", ["Refunds", "caf\u00e9", "a b", "-lead", "trail-", "two--hyphens", ".hidden", "a:b", "x" * 65]
)
def test_a_name_the_agent_skills_spec_refuses_is_rejected(library, name):
    with pytest.raises(ValueError, match="skill name"):  # the runtime's own message
        _with(_curated(library), **{name: skill_text(name, "d")})


@pytest.mark.parametrize("name", ["con", "nul", "com1", "lpt9"])
def test_a_windows_device_name_is_rejected(library, name):
    with pytest.raises(ValueError, match="Windows device name"):
        _with(_curated(library), **{name: skill_text(name, "d")})


def test_checking_a_value_never_reads_the_disk(tmp_path, library):
    space = _curated(library)
    value = _with(space, refunds=skill_text("refunds", "d")).values
    (library / "refunds").mkdir()  # a folder of that name appears after declaration
    space.validate(value)  # still valid: the check reads the declaration only
    (library / "notes").rename(library / "notes-moved")
    with pytest.raises(ValueError, match="notes: .* already exists and isn't a skill"):
        _with(space, notes=skill_text("notes", "d"))  # still taken: it was there at declaration


def test_a_new_skill_cant_take_an_existing_entrys_name_in_another_case(library):
    (library / "Guides").mkdir()  # one folder with guides/ on macOS and Windows
    with pytest.raises(ValueError, match="guides: .* already exists and isn't a skill"):
        _with(_curated(library), guides=skill_text("guides", "d"))


def test_a_new_skill_cant_share_a_folder_with_a_baseline_skill_the_value_keeps(tmp_path, library):
    _write_skill(library, "Refunds")
    space = _curated(library)
    with pytest.raises(ValueError, match="refunds: one folder with the skill 'Refunds'"):
        _with(space, refunds=skill_text("refunds", "d"))
    renamed = _with(space, Refunds=None, refunds=skill_text("refunds", "d"))  # leaving Refunds out renames it
    copy = _in_copy(space, renamed.values, tmp_path / "copy", library)
    assert sorted(p.name for p in copy.iterdir()) == ["README.md", "billing", "notes", "refunds", "triage"]


def test_a_new_name_ending_in_a_newline_is_rejected(library):
    text = "---\nname: |\n  faq\ndescription: d\n---\nDo it.\n"
    with pytest.raises(ValueError, match="lowercase letters, digits, and hyphens only"):
        _curated(library).validate({"skills": json.dumps({"faq\n": text})})


def test_an_unchanged_baseline_skill_isnt_parsed_again(library, caplog):
    _write_skill(library, "Refunds")  # Strands warns on every parse: the name isn't the spec's
    space = _curated(library)
    caplog.clear()
    space.validate(Candidate.baseline(space).values)
    assert "skill name" not in caplog.text


def test_a_baseline_skill_outside_the_name_spec_is_kept_but_a_new_one_isnt(tmp_path, library):
    _write_skill(library, "Refunds")  # Strands loads it, warning that the name isn't the spec's
    (library / "con").mkdir()
    (library / "con" / "SKILL.md").write_text(skill_text("con", "d"))
    space = _curated(library)  # declared: baseline names are kept as they are
    revised = skill_text("Refunds", "Use when needed.", "Revised.\n")
    copy = _in_copy(space, _with(space, Refunds=revised).values, tmp_path / "copy", library)
    assert (copy / "Refunds" / "SKILL.md").read_text() == revised
    with pytest.raises(ValueError, match="Billing2: .*lowercase alphanumeric"):
        _with(space, Billing2=skill_text("Billing2", "d"))
    with pytest.raises(ValueError, match="nul: a Windows device name"):
        _with(space, nul=skill_text("nul", "d"))
