"""Tests for `Reflection`'s tools (the confined shell, the submit tool, the output cap) and its case-name screen."""

import json
import logging
import os
import select
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from strands_evals.optimization.search import reflection
from strands_evals.optimization.search.reflection import (
    Reflection,
    _cap_tool_output,
    _confined_shell,
    _leak,
    _outside,
    _submit_tool,
    _text_files,
)
from tests.strands_evals.optimization.scripted_model import ScriptedModel

posix_only = pytest.mark.skipif(os.name == "nt", reason="Reflection needs Linux or macOS")


@pytest.fixture
def folders(tmp_path):
    """A work folder and a traces folder, the agent's two roots, plus a folder outside both."""
    work, traces, other = tmp_path / "work", tmp_path / "traces", tmp_path / "other"
    for folder in (work, traces, other):
        folder.mkdir()
    return SimpleNamespace(work=str(work), traces=str(traces), other=str(other), roots=[str(traces), str(work)])


async def test_propose_raises_on_windows(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    with pytest.raises(RuntimeError, match="needs Linux or macOS.*WSL"):
        await Reflection().propose(SimpleNamespace(n=1))


@posix_only
def test_outside_lists_private_paths_outside_the_roots(folders):
    secret = os.path.join(folders.other, "secret.txt")
    command = f"cat {folders.traces}/a.json {secret} && ls /tmp/shared"
    assert _outside(command, folders.roots, folders.work) == sorted([secret, "/tmp/shared"])


@posix_only
def test_outside_lists_parent_references_and_allows_relative_paths(folders):
    assert _outside("cat ../other/a.json && ls ..", folders.roots, folders.work) == ["..", "../other/a.json"]
    assert _outside("cat ../traces/a.json", folders.roots, folders.work) == []  # lands in a root
    assert _outside("cat notes.txt && grep -r x .", folders.roots, folders.work) == []


@posix_only
def test_outside_lets_the_folder_holding_the_roots_be_named_but_never_reached_by_dots(folders, tmp_path):
    """`home` may be named by its absolute path; a `..` path must land in a root, so `..` can't climb from it."""
    home = str(tmp_path)
    roots, work = folders.roots, folders.work
    assert _outside(f"cd {home} && cat traces/a.json && ls {home}/work", roots, work, home) == []
    assert _outside("cat ../traces/a.json; ls ../work", roots, work, home) == []
    assert _outside("ls .. && cd ../.. && cat ../../x", roots, work, home) == ["..", "../..", "../../x"]
    assert _outside(f"ls {home}/..", roots, work, home) == [f"{home}/.."]


@posix_only
def test_outside_accepts_a_roots_real_path(tmp_path):
    """A root reached through a symlink (macOS: `/var` -> `/private/var`) is inside by either path, as `pwd` prints
    the real one."""
    real = tmp_path / "real"
    (real / "work").mkdir(parents=True)
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    work = str(linked / "work")
    for root in (work, str(real / "work")):
        assert _outside(f"cat {real}/work/a.txt {linked}/work/b.txt", [root], work) == []


@posix_only
def test_outside_is_not_a_sandbox(folders):
    """Paths outside the private directories are not checked, and a built path is not seen."""
    assert _outside("cat /etc/hosts", folders.roots, folders.work) == []
    assert _outside('cat "$(printf /tm)p/x"', folders.roots, folders.work) == []


@posix_only
def test_shell_runs_in_the_work_folder(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    out = shell(command='pwd; echo "$HOME" "$TMPDIR"; echo oops >&2; exit 3')
    lines = out.splitlines()
    assert os.path.realpath(lines[0]) == os.path.realpath(folders.work)
    assert lines[1] == f"{folders.work} {folders.work}"
    assert "[stderr]\noops" in out
    assert out.endswith("[exit code 3]")


@posix_only
def test_shell_gets_only_path_and_the_locale_from_the_process_environment(folders, monkeypatch):
    locale = ["LANG", "LC_ALL", "LC_COLLATE", "LC_CTYPE", "LC_MESSAGES", "LC_MONETARY", "LC_NUMERIC", "LC_TIME"]
    for name in locale:
        monkeypatch.setenv(name, "C")
    for name in ("AWS_SECRET_ACCESS_KEY", "REFLECTION_TEST_VAR", "LC_SMUGGLED"):
        monkeypatch.setenv(name, "fake-secret")
    monkeypatch.setenv("OLDPWD", folders.other)
    shell = _confined_shell(folders.work, folders.roots, [])
    out = shell(command="env | cut -d= -f1")
    names = set(out.removesuffix("\n[exit code 0]").split()) - {"PWD", "SHLVL", "_"}  # set by bash itself
    assert names == {"PATH", "HOME", "TMPDIR", *locale}


@posix_only
def test_shell_runs_grep_cat_and_python_with_that_environment(folders, monkeypatch):
    monkeypatch.setenv("PATH", os.pathsep.join([os.path.dirname(sys.executable), os.environ.get("PATH", os.defpath)]))
    shell = _confined_shell(folders.work, folders.roots, [])
    python = os.path.basename(sys.executable)
    out = shell(command=f"printf 'a\\nb\\n' > f.txt; grep b f.txt; cat f.txt | wc -l; {python} -c 'print(\"ok\")'")
    assert out.split() == ["b", "2", "ok", "[exit", "code", "0]"]


@posix_only
def test_shell_env_adds_and_replaces_variables_but_never_home_tmpdir_or_oldpwd(folders, monkeypatch):
    monkeypatch.setenv("LANG", "C")
    given = {"GIVEN": "given", "LANG": "en_US.UTF-8", "HOME": "/x", "TMPDIR": "/x", "OLDPWD": folders.other}
    shell = _confined_shell(folders.work, folders.roots, [], shell_env=given)
    out = shell(command='echo "$GIVEN $LANG $HOME $TMPDIR ${OLDPWD-unset}"')
    assert out.startswith(f"given en_US.UTF-8 {folders.work} {folders.work} unset\n")


@posix_only
def test_shell_refuses_and_records_a_command_outside_its_folders(folders):
    refused = []
    shell = _confined_shell(folders.work, folders.roots, refused)
    target = os.path.join(folders.other, "written.txt")
    out = shell(command=f"echo x > {target}")
    assert out.startswith(f"Refused: {target} is outside your folders")
    assert not os.path.exists(target)
    assert refused == [{"command": f"echo x > {target}", "paths": [target]}]
    assert "shared folder" not in out  # none given


@posix_only
def test_a_refusal_names_the_shared_folder_when_there_is_one(folders, tmp_path):
    shell = _confined_shell(folders.work, folders.roots, [], str(tmp_path))
    assert shell(command="ls ..").endswith(
        f"Their shared folder, {tmp_path}, may be named by its absolute path, never reached by `..`."
    )


@posix_only
def test_shell_timeout_is_kept_between_1_and_3600_seconds(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command="sleep 0.2; echo done", timeout=0) == "done\n\n[exit code 0]"
    assert shell(command="sleep 5", timeout=-3).endswith(
        "[stopped after 1 seconds: the command and what it started were killed]"
    )


@posix_only
def test_shell_reads_its_roots(folders):
    with open(os.path.join(folders.traces, "a.json"), "w") as f:
        f.write("trace")
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command=f"cat {folders.traces}/a.json").startswith("trace")


@posix_only
def test_shell_stops_a_command_at_its_timeout(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command="sleep 5", timeout=1) == (
        "\n[stopped after 1 seconds: the command and what it started were killed]"
    )


@posix_only
def test_shell_cuts_a_commands_timeout_to_the_seconds_left_before_its_deadline(folders):
    shell = _confined_shell(folders.work, folders.roots, [], deadline=time.monotonic() + 1.9)
    assert shell(command="sleep 5", timeout=300) == (
        "\n[stopped after 2 seconds: the command and what it started were killed]"  # 1.9 rounded up
    )
    late = _confined_shell(folders.work, folders.roots, [], deadline=time.monotonic() - 10)
    assert late(command="sleep 5", timeout=300).endswith(
        "[stopped after 1 seconds: the command and what it started were killed]"
    )


@posix_only
def test_shell_keeps_what_a_timed_out_command_printed(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command="echo hello; echo err >&2; sleep 5", timeout=1) == (
        "hello\n\n[stderr]\nerr\n\n[stopped after 1 seconds: the command and what it started were killed]"
    )


@posix_only
def test_shell_kills_what_a_timed_out_command_started(folders):
    """A child of `bash` (not exec'd: `cd . &&`) dies with it, so its file is never written."""
    shell = _confined_shell(folders.work, folders.roots, [])
    assert "[stopped after 1 seconds" in shell(command="cd . && (sleep 2; touch late.txt)", timeout=1)
    time.sleep(2.5)
    assert not os.path.exists(os.path.join(folders.work, "late.txt"))


@posix_only
def test_shell_returns_when_bash_exits_and_kills_a_background_process(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    started = time.monotonic()
    out = shell(command="(sleep 2; touch late.txt) & echo started", timeout=30)
    assert time.monotonic() - started < 1.5
    assert out == "started\n\n[exit code 0]"
    time.sleep(2.5)
    assert not os.path.exists(os.path.join(folders.work, "late.txt"))


@posix_only
def test_shell_replaces_output_that_is_not_utf8(folders):
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command=r"printf 'ok \xe2\x82'; printf '\xff' >&2") == "ok �\n[stderr]\n�\n[exit code 0]"


def test_submit_reads_files_in_the_work_folder(folders):
    with open(os.path.join(folders.work, "prompt.txt"), "w") as f:
        f.write("  New prompt.\n")
    submitted = {}
    submit = _submit_tool(folders.work, submitted, ["system_prompt"], {}, [])
    out = submit(file_path_dict={"system_prompt": "prompt.txt"})
    assert out == "Parameters submitted successfully: system_prompt (11 chars)"
    assert submitted == {"system_prompt": "New prompt."}


@pytest.mark.parametrize(
    ("parent", "written", "expected"),
    [
        ("Old line.\n", "New line.", "New line.\n"),  # a file's final newline survives
        ("Old.\n\n", "  New.  \n", "New.\n\n"),  # the parent's trailing whitespace, whatever it is
        ("Old.", "New.\n", "New."),  # no trailing whitespace in the parent: none added
        ("Same text.\n", "Same text.\n", "Same text.\n"),  # an unchanged rewrite equals the parent's value
        ("\n  Indented.\n", "Indented, again.", "\n  Indented, again.\n"),  # leading whitespace too
        ("\n  Indented.\n", "\n  Indented.\n", "\n  Indented.\n"),  # unchanged, whatever its edges
        ("\n", "", "\n"),  # a parent of whitespace alone: an empty rewrite is unchanged
        ("", "", ""),  # an empty parent too
        ("\n", "Text.", "Text.\n"),
    ],
)
def test_submit_takes_the_parents_trailing_whitespace(folders, parent, written, expected):
    with open(os.path.join(folders.work, "value.txt"), "w") as f:
        f.write(written)
    submitted = {}
    _submit_tool(folders.work, submitted, ["prompt"], {"prompt": parent}, [])(file_path_dict={"prompt": "value.txt"})
    assert submitted == {"prompt": expected}


@pytest.mark.parametrize("where", ["absolute", "parent", "symlink"])
def test_submit_rejects_a_file_outside_the_work_folder(folders, where):
    outside_file = os.path.join(folders.other, "prompt.txt")
    with open(outside_file, "w") as f:
        f.write("outside")
    path = {"absolute": outside_file, "parent": "../other/prompt.txt", "symlink": "link.txt"}[where]
    if where == "symlink":
        os.symlink(outside_file, os.path.join(folders.work, "link.txt"))
    submitted = {}
    out = _submit_tool(folders.work, submitted, ["system_prompt"], {}, [])(file_path_dict={"system_prompt": path})
    assert out.startswith(f"Errors:\nsystem_prompt: {path} is not in your working folder")
    assert submitted == {}


def test_submit_is_all_or_nothing(folders):
    with open(os.path.join(folders.work, "a.txt"), "w") as f:
        f.write("a")
    submitted = {"earlier": "kept"}
    out = _submit_tool(folders.work, submitted, ["a", "b"], {}, [])(file_path_dict={"a": "a.txt", "b": "missing.txt"})
    assert out.startswith("Errors:\nb: file not found:")
    assert submitted == {"earlier": "kept"}


def test_submit_reports_an_empty_mapping_instead_of_success(folders):
    submitted, rejected = {"earlier": "kept"}, []
    out = _submit_tool(folders.work, submitted, ["prompt", "tone"], {}, rejected)(file_path_dict={})
    assert out == (
        "Errors:\nfile_path_dict is empty, so nothing was submitted. Name each value to change, mapped to its file in "
        "your working folder (the parameters are `prompt`, `tone`); to change nothing, don't submit."
    )
    assert submitted == {"earlier": "kept"} and rejected == []  # reported like a bad file, not a refused value


@pytest.mark.parametrize(
    "header",
    ["# Version 26\nrank: 1\n", "# Version 0 (the baseline)\r\nbuilt from: nothing (the start)\n"],
)
def test_submit_refuses_a_value_with_a_versions_header(folders, header):
    with open(os.path.join(folders.work, "a.txt"), "w", newline="") as f:  # the header's own line endings, as written
        f.write(f"{header}conversations: 8\n\nBe helpful.")
    with open(os.path.join(folders.work, "b.txt"), "w") as f:
        f.write("Searches.")
    submitted, rejected = {"earlier": "kept"}, []
    out = _submit_tool(folders.work, submitted, ["a", "b"], {}, rejected)(file_path_dict={"a": "a.txt", "b": "b.txt"})
    first = header.splitlines()[0]
    reason = (
        f"it holds a version's header from the versions folder (`{first}` and the results below it), which is not "
        "part of the text. Write the text alone to the file (a version's text is alone in its `.txt` file, never in "
        "version.md) and submit it again"
    )
    assert out == f"Refused, nothing was submitted:\na: {reason}"
    assert submitted == {"earlier": "kept"}
    assert rejected == [{"a": reason}]


@pytest.mark.parametrize("text", ["# Version 2 of the prompt\nBe brief.", "Intro.\n# Version 3\nmore", "rank: 1"])
def test_submit_takes_a_value_that_only_looks_like_a_header(folders, text):
    with open(os.path.join(folders.work, "a.txt"), "w") as f:
        f.write(text)
    submitted, rejected = {}, []
    _submit_tool(folders.work, submitted, ["a"], {}, rejected)(file_path_dict={"a": "a.txt"})
    assert submitted == {"a": text}
    assert rejected == []


@pytest.mark.parametrize("name", ["system_prompt", "skills_triage_SKILL.md"])
def test_submit_refuses_a_name_that_is_not_a_parameter(folders, name):
    """Names are checked before files: the wrong name's missing file isn't reported, and the good value isn't taken."""
    with open(os.path.join(folders.work, "p.txt"), "w") as f:
        f.write("New prompt.")
    submitted, rejected = {"earlier": "kept"}, []
    submit = _submit_tool(folders.work, submitted, ["prompt", "skills/triage/SKILL.md"], {}, rejected)
    out = submit(file_path_dict={"prompt": "p.txt", name: "missing.txt"})
    reason = (
        "not one of the parameters to rewrite. Submit each value under its exact name, as your task message gives it, "
        "and leave any other name out"
    )
    assert (
        out
        == f"Refused, nothing was submitted:\n{name}: {reason}\nThe parameters are `prompt`, `skills/triage/SKILL.md`."
    )
    assert submitted == {"earlier": "kept"}
    assert rejected == [{name: reason}]  # the list is said once to the agent, not recorded per name


def test_submit_lists_the_parameters_once_however_many_names_are_wrong(folders):
    keys = [f"skills/skill-{i:02d}/SKILL.md" for i in range(20)]
    rejected = []
    submit = _submit_tool(folders.work, {}, keys, {}, rejected)
    out = submit(file_path_dict={f"skills_skill-{i:02d}_SKILL.md": "x.txt" for i in range(20)})
    assert out.count("`skills/skill-00/SKILL.md`") == 1 and len(out) < 4000  # was 14,251 with the list per name
    (reasons,) = rejected
    assert len(reasons) == 20 and all(len(r) < 300 for r in reasons.values())  # each fits state["rejected"]'s cap


@pytest.mark.parametrize(("parent", "written"), [({"prompt": "Old.\n"}, ""), ({"prompt": "Old."}, "  \n\n"), ({}, "")])
def test_submit_refuses_an_empty_file(folders, parent, written):
    for name, text in {"p.txt": written, "t.txt": "warm"}.items():
        with open(os.path.join(folders.work, name), "w") as f:
            f.write(text)
    submitted, rejected = {}, []
    submit = _submit_tool(folders.work, submitted, ["prompt", "tone"], parent, rejected)
    out = submit(file_path_dict={"prompt": "p.txt", "tone": "t.txt"})
    reason = (
        "the file is empty or holds only whitespace. Write the complete new value to it and submit again, or leave "
        "this name out to keep the current value"
    )
    assert out == f"Refused, nothing was submitted:\nprompt: {reason}"
    assert submitted == {}
    assert rejected == [{"prompt": reason}]


def test_cap_tool_output_cuts_long_text(monkeypatch):
    monkeypatch.setattr(reflection, "_MAX_TOOL_OUTPUT", 10)
    event = SimpleNamespace(result={"content": [{"text": "x" * 25}, {"text": "short"}, {"json": {"a": 1}}]})
    _cap_tool_output(event)
    long, short, other = event.result["content"]
    assert long["text"].startswith("x" * 10 + "\n\n[TRUNCATED: Output exceeded 10 characters. Original length: 25")
    assert short == {"text": "short"}
    assert other == {"json": {"a": 1}}


def test_cap_tool_output_limit_is_100000():
    assert reflection._MAX_TOOL_OUTPUT == 100_000


def test_over_limit_retries_in_config():
    assert Reflection().config()["over_limit_retries"] == 2
    assert Reflection(over_limit_retries=0).config()["over_limit_retries"] == 0


@pytest.mark.parametrize("retries", [1.5, True, "2"])
def test_over_limit_retries_must_be_an_integer(retries):
    with pytest.raises(TypeError, match="over_limit_retries"):
        Reflection(over_limit_retries=retries)


def test_over_limit_retries_must_be_at_least_0():
    with pytest.raises(ValueError, match="over_limit_retries"):
        Reflection(over_limit_retries=-1)


def test_the_built_model_caps_a_known_output_limit_at_32000_by_default():
    """Strands gives the default model 128,000 output tokens, which Bedrock counts against the account's quota."""
    assert Reflection()._model().get_config()["max_tokens"] == 32_000
    assert Reflection("global.anthropic.claude-sonnet-5-5")._model().get_config()["max_tokens"] == 32_000


def test_the_built_model_sends_no_limit_for_a_model_strands_knows_none_for():
    """Bedrock's default applies, as before: a fixed 32,000 is refused by a model with a lower limit (Bedrock refuses
    it for Nova Micro, whose limit is 10,000, as "exceeds the model limit of 10000")."""
    assert Reflection("unknown.model-v1")._model().get_config().get("max_tokens") is None


def test_the_built_model_keeps_a_lower_output_limit_strands_knows():
    """Strands' model data gives Claude 3.5 Haiku 8,192 output tokens, which `get_config()` reports when no limit is
    set; 32,000 would be rejected."""
    assert Reflection("us.anthropic.claude-3-5-haiku-20241022-v1:0")._model().get_config()["max_tokens"] == 8_192


def test_max_tokens_sets_the_built_models_limit(caplog):
    with caplog.at_level(logging.WARNING, logger="strands_evals.optimization.search.reflection"):
        assert Reflection(max_tokens=8_000)._model().get_config()["max_tokens"] == 8_000
        assert not caplog.records
        haiku = Reflection("us.anthropic.claude-3-5-haiku-20241022-v1:0", max_tokens=16_000)  # above its known limit
        assert haiku._model().get_config()["max_tokens"] == 16_000  # sent as given: Strands' limits can be behind
        assert haiku._model().get_config()["max_tokens"] == 16_000
    (record,) = caplog.records  # once per Reflection
    assert record.getMessage().startswith("max_tokens=<16000>, known_limit=<8192>, model_id=<us.anthropic.claude-3-5")


def test_max_tokens_is_not_in_config():
    """It changes only whether a long reply is cut, so a run may resume with another limit."""
    assert "max_tokens" not in Reflection(max_tokens=8_000).config()


def test_max_tokens_with_a_model_is_refused():
    with pytest.raises(ValueError, match="set it on the Model"):
        Reflection(ScriptedModel(["unused"]), max_tokens=8_000)


@pytest.mark.parametrize("max_tokens", [1.5, True, "8000"])
def test_max_tokens_must_be_an_integer(max_tokens):
    with pytest.raises(TypeError, match="max_tokens.*must be an integer or None"):
        Reflection(max_tokens=max_tokens)


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_max_tokens_must_be_at_least_1(max_tokens):
    with pytest.raises(ValueError, match="max_tokens"):
        Reflection(max_tokens=max_tokens)


@pytest.mark.parametrize(
    ("setting", "value", "error", "message"),
    [
        ("model_attempts", 0, ValueError, "must be 1 or more"),
        ("model_attempts", 2.0, TypeError, "must be an integer"),
        ("model_attempts", True, TypeError, "must be an integer"),
        ("max_retry_delay", -1, ValueError, "must be 0 or more"),
        ("max_retry_delay", "240", TypeError, "must be an integer"),
    ],
)
def test_retry_settings_are_checked(setting, value, error, message):
    with pytest.raises(error, match=rf"Reflection\({setting}=\.\.\.\) {message}"):
        Reflection(**{setting: value})


def test_retry_settings_are_not_in_config():
    """They change only whether a call fails, so a run may resume with other values."""
    assert Reflection(model_attempts=2, max_retry_delay=10).config() == Reflection().config()


@pytest.mark.parametrize("threshold", [True, "0.5"])
def test_success_threshold_must_be_a_number_or_none(threshold):
    with pytest.raises(TypeError, match="success_threshold"):
        Reflection(success_threshold=threshold)


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan"), float("inf")])
def test_success_threshold_must_be_in_0_1(threshold):
    with pytest.raises(ValueError, match="success_threshold"):
        Reflection(success_threshold=threshold)


@pytest.mark.parametrize(
    "shell_env",
    [["TOKEN=fake-secret"], {"TOKEN": b"fake-secret"}, {b"TOKEN=fake-secret": "x"}, {"TOKEN=fake-secret": b"x"}],
)
def test_shell_env_must_map_strings_to_strings(shell_env):
    with pytest.raises(TypeError, match="shell_env") as error:
        Reflection(shell_env=shell_env)
    assert "fake-secret" not in str(error.value)


@pytest.mark.parametrize(
    "shell_env",
    [
        {"TOKEN=fake-secret": ""},
        {"TOKEN\0fake-secret": ""},
        {"TOKEN=X": "fake-secret"},
        {"TOKEN\0": "fake-secret"},
        {"T": "fake-secret\0"},
    ],
)
def test_shell_env_must_be_an_environment_a_process_can_take(shell_env):
    with pytest.raises(ValueError, match="shell_env") as error:
        Reflection(shell_env=shell_env)
    assert "fake-secret" not in str(error.value)


def test_shell_env_path_must_have_bash_on_it(tmp_path):
    with pytest.raises(ValueError, match="no bash"):
        Reflection(shell_env={"PATH": str(tmp_path)})


def test_shell_env_is_copied_and_left_out_of_config():
    given = {"TOKEN": "fake-secret"}
    proposer = Reflection(shell_env=given)
    given["TOKEN"] = "changed"
    assert proposer._shell_env == {"TOKEN": "fake-secret"}
    assert "TOKEN" not in json.dumps(proposer.config()) and "fake-secret" not in json.dumps(proposer.config())


@posix_only
def test_shell_env_takes_the_whole_process_environment():
    assert Reflection(shell_env=os.environ)._shell_env == dict(os.environ)


def test_observe_keeps_nothing():
    proposer = Reflection()
    assert proposer.observe(SimpleNamespace()) is None
    assert proposer.refused == []


@pytest.mark.parametrize("name", ["order-123", "case_7", "RefundFlow", "getUser", "HTTPServer"])
def test_leak_screens_an_identifier_like_case_name(name):
    assert _leak(f"Handle {name} first.", "", [name], []) == f"adds the name of a shown case, {name!r}"


@pytest.mark.parametrize("name", ["refund", "Refund", "API", "FAQ", "OK"])
def test_leak_skips_plain_words_and_acronyms(name):
    assert _leak(f"Handle {name} first.", "", [name], []) is None


@posix_only
@pytest.mark.parametrize(
    "command",
    ["cd ..;ls", "ls ..|head", "echo $(ls ..)", "cd ..;cd ..;ls", "ls ~/../..", "cat a/../../x", "cd .. &&ls"],
)
def test_outside_sees_dots_before_shell_punctuation_and_under_home(folders, tmp_path, command):
    assert _outside(command, folders.roots, folders.work, str(tmp_path)) != []


@posix_only
def test_outside_sees_a_quoted_path_followed_by_dots_and_a_leading_double_slash(folders, tmp_path):
    home = str(tmp_path)
    for command in [f"ls '{home}'/..", f'cat "{home}"/../other/x', "cat '../traces'/../../x", "cat //tmp/x"]:
        assert _outside(command, folders.roots, folders.work, home) != [], command
    assert _outside("cat '../traces/a.json'", folders.roots, folders.work, home) == []


@posix_only
@pytest.mark.parametrize("command", ["cat 'a /'../../x", "PATH=a:'/tmp'", "sh -c 'cat /tmp/x'"])
def test_outside_reads_a_command_both_as_written_and_without_quotes(folders, tmp_path, command):
    """Removing quotes splits `'a /'..` at the space; as written, `'/tmp` is still seen after the quote."""
    assert _outside(command, folders.roots, folders.work, str(tmp_path)) != []


@posix_only
def test_outside_sees_a_path_joined_to_a_short_option(folders):
    assert _outside("tar -C/tmp -xf a.tar", folders.roots, folders.work) == ["/tmp"]
    assert _outside("cc -I/usr/include x.c && ls -la", folders.roots, folders.work) == []
    assert _outside("grep -rn x --include=*.json .", folders.roots, folders.work) == []


@posix_only
def test_outside_sees_a_path_joined_to_clustered_short_options(folders):
    """`tar -xf/tmp/x` is how clustered options are written, so the check reads a run of option letters."""
    assert _outside("tar -xf/tmp/other/a.tar", folders.roots, folders.work) == ["/tmp/other/a.tar"]
    assert _outside("grep -rn/tmp/x pattern", folders.roots, folders.work) == ["/tmp/x"]
    assert _outside("tar -xf../other/a.tar", folders.roots, folders.work) == ["../other/a.tar"]
    assert _outside("cut -d/ -f1 notes.txt && sed s/a/b/ notes.txt", folders.roots, folders.work) == []


@posix_only
def test_outside_refuses_dots_in_a_command_that_names_the_shared_folder(folders, tmp_path):
    """After `cd <shared folder>`, `../traces` starts from above it, not from the work folder."""
    home = str(tmp_path)
    assert _outside(f"cd {home} && cat ../traces/a.json", folders.roots, folders.work, home) == ["../traces/a.json"]
    assert _outside(f"cd {folders.traces} && cat ../traces/a.json", folders.roots, folders.work, home) == []


@posix_only
def test_outside_allows_home_and_an_assignment_into_a_root(folders):
    assert _outside("cat ~/notes.txt; T=../traces/a.json; cat $T", folders.roots, folders.work) == []


@posix_only
def test_outside_expands_another_users_home(folders):
    """Bash expands `~root` to root's home, so it is checked as that path; an unknown user stays a name in `cwd`."""
    root_home = os.path.expanduser("~root")
    if root_home == "~root" or not root_home.startswith(reflection._PRIVATE_DIRS):
        pytest.skip("root's home isn't in a private directory here")
    assert _outside("cat ~root/.ssh/id_rsa", folders.roots, folders.work) == ["~root/.ssh/id_rsa"]
    assert _outside("ls ~root", folders.roots, folders.work) == ["~root"]
    assert _outside("cat ~no-such-user-x/notes.txt", folders.roots, folders.work) == []
    assert _outside("cat ~no-such-user-x/../../x", folders.roots, folders.work) == ["~no-such-user-x/../../x"]


@posix_only
def test_outside_reads_the_current_and_previous_directory_from_the_work_folder(folders):
    """`~+` and `~-` are where `cd`s left the shell, which the text can't tell: read from `cwd`, as `..` is."""
    assert _outside("cat ~+/notes.txt ~-/notes.txt", folders.roots, folders.work) == []
    assert _outside("ls ~+/.. ~-/../..", folders.roots, folders.work) == ["~+/..", "~-/../.."]
    assert _outside("git log HEAD~1", folders.roots, folders.work) == []


@pytest.mark.skipif(not hasattr(select, "kqueue"), reason="kqueue is macOS / BSD only")
def test_shell_waits_with_kqueue_where_python_has_no_waitid(folders, monkeypatch):
    """macOS on Python 3.10-3.12 has no `os.waitid`: the shell waits on a kqueue exit event instead."""
    monkeypatch.delattr(os, "waitid", raising=False)
    shell = _confined_shell(folders.work, folders.roots, [])
    assert shell(command="echo hi; exit 3") == "hi\n\n[exit code 3]"
    assert shell(command="echo hi; sleep 5", timeout=1).endswith(
        "[stopped after 1 seconds: the command and what it started were killed]"
    )
    started = time.monotonic()
    assert shell(command="(sleep 2; touch late.txt) & echo started", timeout=30) == "started\n\n[exit code 0]"
    assert time.monotonic() - started < 1.5
    time.sleep(2.5)
    assert not os.path.exists(os.path.join(folders.work, "late.txt"))


@posix_only
def test_shell_gives_a_command_no_standard_input(folders):
    """With the optimizer's stdin an open pipe, a bare `cat` still ends at once instead of reading it or waiting for
    its timeout."""
    read, write = os.pipe()
    saved = os.dup(0)
    os.dup2(read, 0)
    try:
        os.write(write, b"the optimizer's input\n")
        shell = _confined_shell(folders.work, folders.roots, [])
        started = time.monotonic()
        assert shell(command="cat; echo done", timeout=5) == "done\n\n[exit code 0]"
        assert time.monotonic() - started < 2
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read, write):
            os.close(fd)


@posix_only
def test_a_running_command_is_in_running_until_it_ends_and_can_be_killed(folders):
    """The caller kills what `running` holds when its call ends early (cancelled)."""
    running = set()
    shell = _confined_shell(folders.work, folders.roots, [], running=running)
    out = []
    thread = threading.Thread(target=lambda: out.append(shell(command="sleep 30", timeout=60)))
    thread.start()
    while not running:
        time.sleep(0.01)
    started = time.monotonic()
    for process in list(running):
        reflection._kill_group(process)
    thread.join(5)
    assert time.monotonic() - started < 2 and out == ["\n[exit code -9]"] and running == set()


def test_submit_merges_a_second_submission_in_the_same_turn(folders):
    """A submission replaces only the values it names; the turn's earlier ones are kept."""
    for name, text in {"p.txt": "New prompt.", "t1.txt": "warm", "t2.txt": "warmer"}.items():
        with open(os.path.join(folders.work, name), "w") as f:
            f.write(text)
    submitted = {}
    submit = _submit_tool(folders.work, submitted, ["prompt", "tone"], {}, [])
    submit(file_path_dict={"prompt": "p.txt", "tone": "t1.txt"})
    submit(file_path_dict={"tone": "t2.txt"})
    assert submitted == {"prompt": "New prompt.", "tone": "warmer"}


def test_submit_restores_the_parents_whitespace_only_when_it_fits(folders):
    with open(os.path.join(folders.work, "p.txt"), "w") as f:
        f.write("x" * 10)
    submitted = {}
    _submit_tool(folders.work, submitted, ["p"], {"p": "old\n"}, [], {"p": 10})(file_path_dict={"p": "p.txt"})
    assert submitted == {"p": "x" * 10}  # "x" * 10 + "\n" would be 11, over the cap of 10
    _submit_tool(folders.work, submitted, ["p"], {"p": "old\n"}, [], {"p": 11})(file_path_dict={"p": "p.txt"})
    assert submitted == {"p": "x" * 10 + "\n"}


@pytest.mark.parametrize("name", ["order-1042", "case_7", "RefundFlow", "q12a"])
def test_leak_screens_a_long_identifier_like_name(name):
    assert _leak(f"Handle {name} first.", "", [name], []) is not None


@pytest.mark.parametrize("name", ["3", "v2", "a_1", "1234"])
def test_leak_skips_short_or_letterless_names(name):
    assert _leak(f"Answer in at most {name} sentences.", "", [name], []) is None


def test_text_files_never_differ_only_by_case():
    files = _text_files(["Prompt", "prompt", "VERSION.md"])
    assert len({f.casefold() for f in files.values()}) == 3
    assert files["prompt"] == "prompt-2.txt"


def test_turn_and_time_limits_default_to_100_turns_and_an_hour():
    default = Reflection()
    assert (default.max_turns, default.max_seconds) == (100, 3600)
    unlimited = Reflection(max_turns=None, max_seconds=None)
    assert (unlimited.max_turns, unlimited.max_seconds) == (None, None)


def test_turn_and_time_limits_are_not_in_config():
    """So a run started before the limits existed, or with other limits, resumes: `run.json` holds neither."""
    assert Reflection(max_turns=5, max_seconds=None).config() == Reflection().config()
    assert not {"max_turns", "max_seconds"} & set(Reflection().config())


@pytest.mark.parametrize("turns", [1.5, True, "2"])
def test_max_turns_must_be_an_integer_or_none(turns):
    with pytest.raises(TypeError, match="max_turns"):
        Reflection(max_turns=turns)


@pytest.mark.parametrize("turns", [0, -1])
def test_max_turns_must_be_at_least_1(turns):
    with pytest.raises(ValueError, match="max_turns"):
        Reflection(max_turns=turns)


@pytest.mark.parametrize("seconds", [True, "60"])
def test_max_seconds_must_be_a_number_or_none(seconds):
    with pytest.raises(TypeError, match="max_seconds"):
        Reflection(max_seconds=seconds)


@pytest.mark.parametrize("seconds", [0, -1.5, float("nan"), float("inf")])
def test_max_seconds_must_be_finite_and_above_0(seconds):
    with pytest.raises(ValueError, match="max_seconds"):
        Reflection(max_seconds=seconds)
