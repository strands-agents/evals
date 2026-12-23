"""Tests for `SkillCuration`: a scripted model drives the real agent and shell, writing the curator's decisions."""

import json
import logging
import os
import tempfile
import threading
import time
import warnings

import pytest
from botocore.exceptions import EventStreamError
from strands import Agent
from strands.types.exceptions import MaxTokensReachedException, ModelThrottledException

from strands_evals.optimization import Criteria, DynamicSkillLibrary, Maximize, SkillCuration, Space
from strands_evals.optimization.candidate import Candidate
from strands_evals.optimization.prompt_templates.skill_curation.skill_curation_v0 import SYSTEM_PROMPT
from strands_evals.optimization.search import skill_curation as skill_curation_module
from strands_evals.optimization.search.proposer import ProposalRequest
from strands_evals.optimization.search.reflection import _proposer_model
from strands_evals.optimization.search.skill_curation import _read_decisions
from tests.strands_evals.optimization.scripted_model import CutOff, ScriptedModel, ToolUse
from tests.strands_evals.optimization.search.test_reflection_evidence import REGISTRY, scores_of, summary, trial
from tests.strands_evals.optimization.search.test_reflection_propose import Recording, empty_call

pytestmark = pytest.mark.skipif(os.name == "nt", reason="SkillCuration needs Linux or macOS")


def skill_text(name, body="Do the thing.\n"):
    return f"---\nname: {name}\ndescription: Use when needed.\n---\n{body}"


@pytest.fixture
def space(tmp_path):
    library = tmp_path / "skills"
    for name in ("billing", "triage"):
        (library / name).mkdir(parents=True)
        (library / name / "SKILL.md").write_text(skill_text(name))
    (library / "triage" / "levels.md").write_text("P0 to P3\n")
    return Space({"skills": DynamicSkillLibrary(library)})


@pytest.fixture(autouse=True)
def temp_root(tmp_path, monkeypatch):
    """Every temp folder in `tmp_path/tmp`, so a test can see none is left behind."""
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def request(space, *, events=None, trials=None):
    criteria = Criteria(Maximize("Score"), [], REGISTRY)
    trials = trials or [
        trial("order-123", score=0.2, output="I could not find the order you asked about, sorry."),
        trial("b", score=0.9),
    ]
    parent = Candidate.baseline(space)
    return ProposalRequest(
        space=space,
        keys=["skills"],
        parent=parent,
        trials=trials,
        scores=scores_of(trials, criteria),
        inputs={t.case_name: f"Where is my order {t.case_name}?" for t in trials},
        fit=None,
        candidates=[summary(parent, number=0, rank=1)],
        n=1,
        iteration=1,
        seed=0,
        redraw=0,
        criteria=criteria,
        log=(lambda event, **fields: events.append((event, fields))) if events is not None else (lambda *a, **k: None),
    )


def write(path, text):
    """A turn that writes `text` to `path`, relative to the work folder (the shell's working directory)."""
    return ToolUse("shell", {"command": f"mkdir -p \"$(dirname {path})\" && cat > {path} << 'EOF'\n{text}EOF"})


def manifest(**fields):
    return write("manifest.json", json.dumps({"clusters": [], "edits": [], **fields}) + "\n")


async def curate(space, turns, *, model=None, **kwargs):
    curation = SkillCuration(model or ScriptedModel(turns), **kwargs)
    curation._warned = True
    events = []
    patches = await curation.propose(request(space, events=events))
    return patches, events


async def test_created_revised_and_retired_skills_become_one_new_value(space, temp_root):
    revised = skill_text("triage", "Sort by severity first.\n")
    turns = [
        write("create/refunds/SKILL.md", skill_text("refunds")),
        write("create/refunds/run.sh", "echo never copied\n"),  # only SKILL.md is read back
        write("update/triage/SKILL.md", revised),
        write("retire.txt", "billing\n"),
        manifest(why="refunds kept failing"),
        "Created refunds, revised triage, retired billing.",
    ]
    (patch,), events = await curate(space, turns)
    assert json.loads(patch.updates["skills"]) == {"refunds": skill_text("refunds"), "triage": revised}
    assert patch.state["skills"] == {
        "trials": 2,
        "applied": {"retire": ["billing"], "update": ["triage"], "create": ["refunds"]},
        "dropped": {},
        "sent_back": [],
        "refused": [],
        "manifest": {"clusters": [], "edits": [], "why": "refunds kept failing"},
    }
    assert patch.rationale == "Created refunds, revised triage, retired billing."
    assert patch.usage.models == ["scripted-model"] and events == []
    assert os.listdir(temp_root) == []
    # The new value builds: triage keeps its other file, billing is gone, refunds holds only SKILL.md.
    values = Candidate.baseline(space).child(space, patch.updates, origin=["skills"], rationale="").values
    copy = space.create_candidate_copy(values, temp_root.parent / "copy")
    library = next(copy.glob("*/skills"))
    assert sorted(p.name for p in library.iterdir()) == ["refunds", "triage"]
    assert sorted(p.name for p in (library / "triage").iterdir()) == ["SKILL.md", "levels.md"]
    assert [p.name for p in (library / "refunds").iterdir()] == ["SKILL.md"]


async def test_the_curator_is_shown_the_parents_skills_and_traces(space):
    model = Recording([manifest(), "Nothing to change."])
    await curate(space, [], model=model)
    message = model.sent[0][0]["content"][0]["text"]
    assert "### billing" in message and "### triage" in message and "name: triage" in message
    skills = message.split("**Deployed library** — `", 1)[1].split("`", 1)[0]
    assert skills.endswith("/skills") and "there is no retire" not in message.lower()


async def test_a_deliberate_skip_proposes_nothing_and_logs_the_spend(space):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a skip with a manifest warns of nothing
        patches, events = await curate(space, [manifest(), "The library already covers it."])
    assert patches == [] and [e for e, _ in events] == ["proposer_usage"]


async def test_no_decision_and_no_manifest_warns_and_proposes_nothing(space):
    with pytest.warns(UserWarning, match="neither decisions nor a manifest"):
        patches, events = await curate(space, ["I looked at the traces."])
    assert patches == [] and [e for e, _ in events] == ["proposer_usage"]


SAME = write("update/triage/SKILL.md", skill_text("triage"))  # an edit that changes nothing


@pytest.mark.parametrize(
    ("turns", "reason", "rationale"),
    [
        ([manifest(), "The library already covers it."], "skipped", "The library already covers it."),
        ([SAME, manifest(), "Same."], "skipped", "Same."),
        ([manifest(), ""], "skipped", None),
        ([SAME, "Same."], "unchanged", "Same."),
        (["I looked at the traces."], "nothing_written", "I looked at the traces."),
        ([write("create/Bad_Name/SKILL.md", skill_text("Bad_Name")), manifest(), "Done."], "dropped", "Done."),
        ([write("optimize/triage/SKILL.md", "notes\n"), "Done."], "dropped", "Done."),
    ],
    ids=["skip", "no-op edit with a manifest", "no reply", "no-op edit", "nothing written", "bad edit", "misplaced"],
)
async def test_a_curation_that_changes_nothing_records_why(space, turns, reason, rationale):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # no decision and no manifest warns
        patches, events = await curate(space, turns, send_backs=0)
    fields = empty_call(events)
    assert patches == [] and (fields["reason"], fields["rationale"]) == (reason, rationale)


async def test_a_curation_that_changes_nothing_records_the_state_a_patch_would_hold(space):
    renamed = write("update/triage/SKILL.md", skill_text("other"))  # its name must stay its folder's
    _, events = await curate(space, [renamed, manifest(why="a clearer name"), "Done.", "Kept."], send_backs=1)
    fields = empty_call(events)
    assert set(fields) == {"usage", "reason", "rationale", "state"} and fields["usage"].model_calls == 4
    why = "invalid values: skills: triage: the frontmatter name is 'other'; it must be the skill's folder name"
    assert fields["state"] == {
        "skills": {
            "trials": 2,
            "applied": {"retire": [], "update": [], "create": []},
            "dropped": {"update triage": why},
            "sent_back": [{"update triage": why}],
            "refused": [],
            "manifest": {"clusters": [], "edits": [], "why": "a clearer name"},
        }
    }


async def test_a_library_that_changes_nothing_logs_its_own_spend_beside_the_patch(tmp_path):
    for folder in ("skills", "more"):
        (tmp_path / folder / "triage").mkdir(parents=True)
        (tmp_path / folder / "triage" / "SKILL.md").write_text(skill_text("triage"))
    space = Space({"skills": DynamicSkillLibrary(tmp_path / "skills"), "more": DynamicSkillLibrary(tmp_path / "more")})
    model = Recording([write("create/refunds/SKILL.md", FIXED), manifest(), "A.", manifest(), "Nothing for this one."])
    curation = SkillCuration(model)
    curation._warned = True
    events = []
    both = request(space, events=events)
    object.__setattr__(both, "keys", ["skills", "more"])
    (patch,) = await curation.propose(both)
    assert list(patch.updates) == ["skills"] and patch.rationale == "skills: A."
    fields = empty_call(events)
    assert (fields["reason"], fields["rationale"], list(fields["state"])) == (
        "skipped",
        "Nothing for this one.",
        ["more"],
    )
    # Each model call is reported once: on the patch, or in the event of the library that changed nothing.
    assert (patch.usage.model_calls, fields["usage"].model_calls) == (3, 2) and model.calls == 5


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ('{"why": "covered"}\n', {"why": "covered"}),
        ("covered, nothing to add\n", "covered, nothing to add\n"),  # not JSON
        ('{"why": "\\ud800"}\n', '{"why": "\\ud800"}\n'),  # parses to a lone surrogate, which UTF-8 can't encode
    ],
    ids=["json", "not json", "lone surrogate"],
)
async def test_a_manifest_the_event_log_cant_write_is_kept_as_text(space, text, kept):
    _, events = await curate(space, [write("manifest.json", text), "Nothing to change."])
    state = empty_call(events)["state"]
    assert state["skills"]["manifest"] == kept
    json.dumps(state, ensure_ascii=False).encode()  # as the event log writes it


async def test_a_bad_edit_is_dropped_and_the_others_kept(space):
    turns = [
        write("create/refunds/SKILL.md", skill_text("refunds")),
        write("create/Bad_Name/SKILL.md", skill_text("Bad_Name")),
        write("update/triage/SKILL.md", skill_text("other")),  # its name must stay its folder's
        write("retire.txt", "nowhere\n"),
        manifest(),
        "Done.",
    ]
    (patch,), _ = await curate(space, turns)
    assert set(json.loads(patch.updates["skills"])) == {"billing", "refunds", "triage"}
    dropped = patch.state["skills"]["dropped"]
    assert set(dropped) == {"create Bad_Name", "update triage", "retire nowhere"}
    assert "lowercase" in dropped["create Bad_Name"] and "folder name" in dropped["update triage"]
    assert dropped["retire nowhere"] == "the library holds no such skill"


def test_settings_are_checked_and_config_holds_the_model_and_threshold():
    with pytest.raises(TypeError, match="takes a Model"):
        SkillCuration(3)
    with pytest.raises(ValueError, match="must be in"):
        SkillCuration(success_threshold=2)
    with pytest.raises(TypeError, match="SkillCuration\\(shell_env"):
        SkillCuration(shell_env={"A": 1})
    with pytest.raises(TypeError, match="send_backs"):
        SkillCuration(send_backs=1.5)
    with pytest.raises(ValueError, match="send_backs"):
        SkillCuration(send_backs=-1)
    with pytest.raises(TypeError, match="system_prompt"):
        SkillCuration(system_prompt=3)
    assert SkillCuration().config() == {
        "model": "global.anthropic.claude-sonnet-5-5",
        "system_prompt": None,
        "success_threshold": 0.5,
        "send_backs": 2,
    }
    assert SkillCuration(system_prompt="Curate.").config()["system_prompt"] == "Curate."


async def test_a_given_system_prompt_replaces_the_default(space):
    class Prompts(ScriptedModel):
        def __init__(self, turns):
            super().__init__(turns)
            self.prompts = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.prompts.append(system_prompt)
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    model = Prompts([manifest(), "Nothing to change."])
    await curate(space, [], model=model, system_prompt="Curate briefly.")
    assert model.prompts and set(model.prompts) == {"Curate briefly."}
    default = Prompts([manifest(), "Nothing to change."])
    await curate(space, [], model=default)
    assert set(default.prompts) == {SYSTEM_PROMPT}


async def test_the_first_proposal_warns_that_the_shell_is_not_a_sandbox(space):
    curation = SkillCuration(ScriptedModel([manifest(), "Done."]))
    with pytest.warns(UserWarning, match="not a sandbox"):
        await curation.propose(request(space))


async def test_the_curator_sees_the_whole_parent_library_and_its_limits(tmp_path):
    library = tmp_path / "skills"
    (library / "triage").mkdir(parents=True)
    (library / "triage" / "SKILL.md").write_text(skill_text("triage"))
    (library / "triage" / "levels.md").write_text("P0 to P3\n")
    space = Space({"skills": DynamicSkillLibrary(library, edit_instructions="Keep skills short.")})
    model = Recording([ToolUse("shell", {"command": "cat ../skills/triage/levels.md"}), manifest(), "Done."])
    await curate(space, [], model=model)
    message = model.sent[0][0]["content"][0]["text"]
    assert "- **Instructions** — Keep skills short.\n" in message
    assert "at most 10,000 characters, or three times a deployed skill's original length" in message
    assert "lowercase letters, digits, and hyphens" in message
    results = [b["toolResult"] for m in model.sent[1] for b in m["content"] if "toolResult" in b]
    assert "P0 to P3" in json.dumps(results)  # a skill's other files are in the curator's view


async def test_an_explicit_size_cap_is_the_limit_the_curator_is_told(tmp_path):
    library = tmp_path / "skills"
    (library / "triage").mkdir(parents=True)
    (library / "triage" / "SKILL.md").write_text(skill_text("triage"))
    space = Space({"skills": DynamicSkillLibrary(library, size_cap=3000)})
    model = Recording([manifest(), "Done."])
    await curate(space, [], model=model)
    assert "holds at most 3,000 characters;" in model.sent[0][0]["content"][0]["text"]


COPIED = skill_text("refunds", "Say: I could not find the order you asked about, sorry.\n")
FIXED = skill_text("refunds", "Say the order was not found, and ask for its number.\n")


def sent(model):
    """The user messages the agent was sent after the task message: the send-backs."""
    texts = [m["content"][0].get("text", "") for m in model.sent[-1] if m["role"] == "user" and m["content"]]
    return [t for t in texts if t.startswith("Some of your edits")]


async def test_a_screened_edit_is_sent_back_and_its_fix_kept(space):
    model = Recording(
        [
            write("create/refunds/SKILL.md", COPIED),
            manifest(),
            "Done.",
            write("create/refunds/SKILL.md", FIXED),
            "Fixed.",
        ]
    )
    (patch,), events = await curate(space, [], model=model)
    assert json.loads(patch.updates["skills"])["refunds"] == FIXED
    state = patch.state["skills"]
    assert state["dropped"] == {} and len(state["sent_back"]) == 1
    assert "verbatim" in state["sent_back"][0]["create refunds"]
    (message,) = sent(model)
    assert "- create/refunds/SKILL.md: copies 40 characters from a shown trial verbatim" in message
    assert patch.rationale == "Done." and [e for e, _ in events] == []  # nothing screened in the end


async def test_a_case_name_is_sent_back_too(space):
    named = skill_text("refunds", "As in order-123, ask for the order number.\n")
    model = Recording(
        [write("create/refunds/SKILL.md", named), manifest(), "Done.", write("create/refunds/SKILL.md", FIXED), "Ok."]
    )
    (patch,), _ = await curate(space, [], model=model)
    assert json.loads(patch.updates["skills"])["refunds"] == FIXED
    assert "adds the name of a shown case, 'order-123'" in patch.state["skills"]["sent_back"][0]["create refunds"]


async def test_an_edit_still_failing_after_the_send_backs_is_dropped(space):
    model = Recording([write("create/refunds/SKILL.md", COPIED), manifest(), "Done.", "I kept it."])
    patches, events = await curate(space, [], model=model)
    assert patches == [] and len(sent(model)) == 2
    assert [e for e, _ in events] == ["screened", "proposer_usage"]  # screened once, when finally dropped
    assert "verbatim" in events[0][1]["reason"]


async def test_send_backs_0_drops_at_once(space):
    model = Recording([write("create/refunds/SKILL.md", COPIED), manifest(), "Done."])
    patches, _ = await curate(space, [], model=model, send_backs=0)
    assert patches == [] and sent(model) == [] and model.calls == 3


async def test_only_the_failing_edit_is_named_and_the_good_one_kept(space):
    model = Recording(
        [
            write("update/triage/SKILL.md", skill_text("triage", "Sort by severity first.\n")),
            write("create/Bad_Name/SKILL.md", skill_text("Bad_Name")),
            manifest(),
            "Done.",
            "Still done.",
        ]
    )
    (patch,), _ = await curate(space, [], model=model)
    assert set(json.loads(patch.updates["skills"])) == {"billing", "triage"}
    assert all(set(r) == {"create Bad_Name"} for r in patch.state["skills"]["sent_back"])
    assert all("create/Bad_Name/SKILL.md" in m and "triage" not in m for m in sent(model))


async def test_a_deliberate_skip_is_not_asked_again_on_a_redraw(space):
    model = Recording([manifest(), "The library already covers it."])
    curation = SkillCuration(model)
    curation._warned = True
    first = request(space)
    assert await curation.propose(first) == [] and model.calls == 2
    assert await curation.propose(first) == [] and model.calls == 2  # the redraw: no model call
    later = request(space)
    object.__setattr__(later, "iteration", 2)
    with pytest.warns(UserWarning):  # the script's last turn writes no manifest this time
        await curation.propose(later)
    assert model.calls == 3  # a new step asks the model again


async def test_a_call_whose_edits_were_all_dropped_is_asked_again(space):
    model = Recording([write("create/refunds/SKILL.md", COPIED), manifest(), "Done."])
    curation = SkillCuration(model, send_backs=0)
    curation._warned = True
    first = request(space)
    assert await curation.propose(first) == [] and model.calls == 3
    await curation.propose(first)
    assert model.calls > 3  # not a deliberate skip, so a redraw tries again


async def test_send_backs_are_pinned_and_the_task_message_is_not(space, monkeypatch):
    sent_prompts = []
    invoke = Agent.invoke_async

    async def recording(self, prompt=None, **kwargs):
        sent_prompts.append(prompt)
        return await invoke(self, prompt, **kwargs)

    monkeypatch.setattr(Agent, "invoke_async", recording)
    await curate(space, [write("create/refunds/SKILL.md", COPIED), manifest(), "Done.", "Kept it."])
    task, *backs = sent_prompts
    assert isinstance(task, str) and len(backs) == 2  # the task message as text, unpinned
    for prompt in backs:
        (message,) = prompt
        assert message["metadata"]["custom"]["pinned"] is True
        assert message["content"][0]["text"].startswith("Some of your edits")


async def test_an_edit_that_changes_nothing_with_a_manifest_is_a_deliberate_skip(space):
    model = Recording([write("update/triage/SKILL.md", skill_text("triage")), manifest(), "Nothing to change."])
    curation = SkillCuration(model)
    curation._warned = True
    first = request(space)
    assert await curation.propose(first) == []
    calls = model.calls
    assert await curation.propose(first) == [] and model.calls == calls  # the redraw: no model call


@pytest.mark.parametrize(
    ("path", "text", "where", "fix"),
    [
        ("create/refunds/README.md", "notes\n", "create/refunds", "no SKILL.md in it"),
        (
            "create/refunds.md",
            "notes\n",
            "create/refunds.md",
            "a file; write each skill as create/<skill-name>/SKILL.md",
        ),
        ("update/triage/skill.md", "notes\n", "update/triage", "name the skill's file SKILL.md, in capitals"),
        ("optimize/triage/SKILL.md", "notes\n", "optimize/", "not a folder that is read: move it (remove the original"),
        ("retire.json", '["billing"]\n', "retire.json", "write the skills to retire in retire.txt"),
        # A skill deeper down, in a top-level file, or in findings/: each used to pass for a skip.
        ("drafts/v1/triage/SKILL.md", "notes\n", "drafts/", "not a folder that is read: move it (remove the original"),
        ("triage.md", skill_text("triage", "Sort first.\n"), "triage.md", "not where skills are read: move it"),
        ("findings/triage/SKILL.md", "notes\n", "findings/", "not a folder that is read: move it (remove the original"),
        # A retire file by another name, or a markdown one naming a held skill.
        ("retired.txt", "billing\n", "retired.txt", "write the skills to retire in retire.txt"),
        ("retire.md", "- billing\n", "retire.md", "write the skills to retire in retire.txt"),
        # A skill moved into a retire* folder, an unchanged copy: retiring it there used to pass for a skip.
        ("retired/billing/SKILL.md", skill_text("billing"), "retired", "write the skills to retire in retire.txt"),
        ("retire/billing.md", skill_text("billing"), "retire", "write the skills to retire in retire.txt"),
        ("retire.md", "1. billing\n", "retire.md", "write the skills to retire in retire.txt"),
        (
            "retire.md",
            "- `billing`: its refund rule is wrong\n",
            "retire.md",
            "write the skills to retire in retire.txt",
        ),
        ("retire.md", "- billing (wrong rule)\n", "retire.md", "write the skills to retire in retire.txt"),
        # A misplaced skill whose frontmatter follows a byte-order mark.
        (
            "triage.md",
            "\ufeff" + skill_text("triage", "Sort first.\n"),
            "triage.md",
            "not where skills are read: move it",
        ),
        # a decision at the right name but the wrong file type: read as nothing, so it used to pass for a skip
        ("create", "notes\n", "create", "a file; create/ is a folder holding <skill-name>/SKILL.md"),
        ("update", "notes\n", "update", "a file; update/ is a folder holding <skill-name>/SKILL.md"),
        ("retire.txt/names", "billing\n", "retire.txt", "write the skills to retire in retire.txt, a file"),
        ("retire/names.txt", "billing\n", "retire", "write the skills to retire in retire.txt, a file"),
        (  # a SKILL.md that is a folder can't be opened: sent back, where it used to stop the run
            "create/refunds/SKILL.md/notes.md",
            "notes\n",
            "create/refunds",
            "SKILL.md can't be read (not a regular file); make it a regular file",
        ),
    ],
)
async def test_what_isnt_read_is_sent_back_not_taken_for_a_skip(space, path, text, where, fix):
    model = Recording([write(path, text), manifest(), "Done.", "Fixed?"])
    patches, events = await curate(space, [], model=model)
    assert patches == []
    (back, _) = sent(model)  # sent back twice, then dropped
    assert f"- {where}: {fix}" in back
    assert [e for e, _ in events] == ["proposer_usage"]  # not a deliberate skip: a redraw would ask again


async def test_a_misplaced_skill_fixed_on_the_send_back_is_kept(space):
    revised = skill_text("triage", "Sort by severity first.\n")
    model = Recording(
        [
            write("optimize/triage/SKILL.md", revised),
            manifest(),
            "Done.",
            write("update/triage/SKILL.md", revised),
            "Moved.",
        ]
    )
    (patch,), _ = await curate(space, [], model=model)
    assert json.loads(patch.updates["skills"])["triage"] == revised
    assert list(patch.state["skills"]["sent_back"][0]) == ["file optimize/"]


async def test_an_update_of_a_skill_the_library_doesnt_hold_creates_it(space):
    (patch,), _ = await curate(space, [write("update/refunds/SKILL.md", skill_text("refunds")), manifest(), "Done."])
    assert "refunds" in json.loads(patch.updates["skills"])
    assert patch.state["skills"]["applied"] == {"retire": [], "update": [], "create": ["refunds"]}


async def test_a_new_skill_named_like_a_held_one_is_an_update(space):
    revised = skill_text("triage", "Sort by severity first.\n")
    (patch,), _ = await curate(space, [write("create/triage/SKILL.md", revised), manifest(), "Done."])
    assert patch.state["skills"]["applied"] == {"retire": [], "update": ["triage"], "create": []}


async def test_a_skill_retired_and_revised_in_one_curation_is_sent_back(space):
    revised = skill_text("triage", "Sort by severity first.\n")
    model = Recording(
        [write("retire.txt", "triage\n"), write("update/triage/SKILL.md", revised), manifest(), "Done.", "?"]
    )
    patches, _ = await curate(space, [], model=model)
    assert patches == []
    (back, _) = sent(model)
    assert "- retire.txt, the line 'triage': retired and revised in this same curation; keep one" in back
    assert "- update/triage/SKILL.md: retired and revised in this same curation; keep one" in back


BILLING = "Always quote the invoice total and the due date.\n"


@pytest.fixture
def billing_space(tmp_path):
    """The library of `space`, with a rule of its own in `billing`: text no other skill holds."""
    library = tmp_path / "skills"
    for name, body in (("billing", BILLING), ("triage", "Do the thing.\n")):
        (library / name).mkdir(parents=True)
        (library / name / "SKILL.md").write_text(skill_text(name, body))
    return Space({"skills": DynamicSkillLibrary(library)})


@pytest.mark.parametrize(
    ("edit", "names"),
    [
        (write("create/invoices/SKILL.md", skill_text("invoices", BILLING)), ["invoices", "triage"]),
        (write("update/triage/SKILL.md", skill_text("triage", "Do the thing.\n" + BILLING)), ["triage"]),
    ],
    ids=["rename", "fold"],
)
async def test_a_skill_the_agent_loaded_can_be_renamed_or_folded(billing_space, edit, names):
    space = billing_space
    # The target agent loaded `billing` in a train trial, so its text is among those the leakage screen checks.
    result = {"toolUseId": "t1", "status": "success", "content": [{"text": skill_text("billing", BILLING)}]}
    trials = [trial("a", score=0.2, trajectory=[{"role": "user", "content": [{"toolResult": result}]}]), trial("b")]
    curation = SkillCuration(ScriptedModel([edit, write("retire.txt", "billing\n"), manifest(), "Done."]))
    curation._warned = True
    (patch,) = await curation.propose(request(space, trials=trials))
    assert sorted(json.loads(patch.updates["skills"])) == names
    assert patch.state["skills"]["dropped"] == {}


@pytest.mark.parametrize(
    ("edit", "retired", "dropped"),
    [
        # A rename refused for its name, and a fold written where it isn't read: billing's rule would be lost.
        (write("create/Bad_Name/SKILL.md", skill_text("Bad_Name", BILLING)), [], {"create Bad_Name", "retire billing"}),
        (
            write("optimize/triage/SKILL.md", skill_text("triage", "Do the thing.\n" + BILLING)),
            [],
            {"file optimize/", "retire billing"},
        ),
        (  # a fold written as a file where the update/ folder belongs
            write("update", skill_text("triage", "Do the thing.\n" + BILLING)),
            [],
            {"file update", "retire billing"},
        ),
        # A refused edit that holds nothing of billing's: the retirement stands.
        (write("create/refunds/SKILL.md", COPIED), ["billing"], {"create refunds"}),
    ],
    ids=["carried", "misplaced", "a-file-for-update", "unrelated"],
)
async def test_a_retirement_is_undone_only_when_a_dropped_edit_carried_the_skills_text(
    billing_space, edit, retired, dropped
):
    turns = [
        edit,
        write("create/returns/SKILL.md", skill_text("returns")),
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    (patch,), _ = await curate(billing_space, turns, send_backs=0)
    state = patch.state["skills"]
    assert state["applied"] == {"retire": retired, "update": [], "create": ["returns"]}
    assert set(state["dropped"]) == dropped
    assert sorted(json.loads(patch.updates["skills"])) == sorted({"billing", "returns", "triage"} - set(retired))


async def test_a_retirement_is_not_undone_into_a_library_that_would_be_invalid(tmp_path):
    library = tmp_path / "skills"
    for name, body in (("Triage", BILLING), ("billing", "Do the thing.\n")):  # `Triage`: a baseline keeps its name
        (library / name).mkdir(parents=True)
        (library / name / "SKILL.md").write_text(skill_text(name, body))
    space = Space({"skills": DynamicSkillLibrary(library)})
    turns = [
        write("retire.txt", "Triage\n"),
        write("create/triage/SKILL.md", skill_text("triage")),  # Triage's folder, on a case-insensitive file system
        write("create/Bad_Name/SKILL.md", skill_text("Bad_Name", BILLING)),  # refused, and it carried Triage's rule
        manifest(),
        "Done.",
    ]
    (patch,), _ = await curate(space, turns, send_backs=0)
    assert sorted(json.loads(patch.updates["skills"])) == ["billing", "triage"]
    assert set(patch.state["skills"]["dropped"]) == {"create Bad_Name"}
    space.validate({"skills": patch.updates["skills"]})


async def test_a_retirement_that_stands_is_not_refused_but_the_send_back_says_it_stands(space):
    model = Recording(
        [
            write("create/refunds/SKILL.md", COPIED),
            write("retire.txt", "billing\n"),
            manifest(),
            "Done.",
            write("create/refunds/SKILL.md", FIXED),
            "Fixed.",
        ]
    )
    (patch,), _ = await curate(space, [], model=model)
    assert sorted(json.loads(patch.updates["skills"])) == ["refunds", "triage"]  # the fix landed, so billing is retired
    (back,) = sent(model)
    assert "- retire.txt, the line" not in back  # the retirement itself is not refused
    assert "- retire.txt still retires billing: if a refused edit above carries the guidance of one" in back


async def test_a_send_back_without_a_retirement_says_nothing_of_one(space):
    model = Recording([write("create/refunds/SKILL.md", COPIED), manifest(), "Done.", "Kept it."])
    await curate(space, [], model=model)
    assert all("retire.txt" not in back for back in sent(model))


async def test_a_refused_retirement_alone_is_not_followed_by_the_standing_line(space):
    model = Recording([write("retire.txt", "nowhere\n"), manifest(), "Done.", "Kept it."])
    await curate(space, [], model=model)
    (back, _) = sent(model)
    assert "- retire.txt, the line 'nowhere'" in back and "still retires" not in back


@pytest.mark.parametrize("also_remove_retirement", [False, True])
async def test_an_agent_that_gives_up_a_refused_fold_is_told_the_retirement_stands(
    billing_space, also_remove_retirement
):
    fold = skill_text(
        "triage", "Do the thing.\n" + BILLING + "Say: I could not find the order you asked about, sorry.\n"
    )
    remove = "rm -rf update retire.txt" if also_remove_retirement else "rm -rf update"
    model = Recording(
        [
            write("update/triage/SKILL.md", fold),  # refused: it copies a trial's output
            write("retire.txt", "billing\n"),
            manifest(),
            "Folded billing into triage.",
            ToolUse("shell", {"command": remove}),
            "Dropped the update.",
        ]
    )
    patches, _ = await curate(billing_space, [], model=model)
    (back,) = sent(model)
    assert "- retire.txt still retires billing: if a refused edit above carries the guidance of one" in back
    # What the agent does with it decides: told, it may drop the retirement too; if it doesn't, billing is retired.
    assert [sorted(json.loads(patch.updates["skills"])) for patch in patches] == (
        [] if also_remove_retirement else [["triage"]]
    )


async def test_a_misplaced_fold_is_followed_by_the_standing_line_too(billing_space):
    fold = skill_text("triage", "Do the thing.\n" + BILLING)
    model = Recording(
        [
            write("optimize/triage/SKILL.md", fold),  # a fold written where it isn't read
            write("retire.txt", "billing\n"),
            manifest(),
            "Folded billing into triage.",
            ToolUse("shell", {"command": "rm -rf optimize"}),
            "Removed it.",
        ]
    )
    await curate(billing_space, [], model=model)
    (back,) = sent(model)
    assert "- optimize/: not a folder that is read" in back
    assert "- retire.txt still retires billing: if a refused edit above carries the guidance of one" in back


async def test_n_patches_come_from_n_curations(space):
    model = Recording(
        [
            write("create/refunds/SKILL.md", FIXED),
            manifest(),
            "First.",
            write("create/returns/SKILL.md", skill_text("returns")),
            manifest(),
            "Second.",
        ]
    )
    curation = SkillCuration(model)
    curation._warned = True
    twice = request(space)
    object.__setattr__(twice, "n", 2)
    first, second = await curation.propose(twice)
    assert sorted(json.loads(first.updates["skills"])) == ["billing", "refunds", "triage"]
    assert sorted(json.loads(second.updates["skills"])) == ["billing", "returns", "triage"]


async def test_every_library_of_the_block_is_curated(tmp_path):
    for folder in ("skills", "more"):
        (tmp_path / folder / "triage").mkdir(parents=True)
        (tmp_path / folder / "triage" / "SKILL.md").write_text(skill_text("triage"))
    space = Space({"skills": DynamicSkillLibrary(tmp_path / "skills"), "more": DynamicSkillLibrary(tmp_path / "more")})
    model = Recording(
        [
            write("create/refunds/SKILL.md", FIXED),
            manifest(),
            "A.",
            write("create/returns/SKILL.md", skill_text("returns")),
            manifest(),
            "B.",
        ]
    )
    curation = SkillCuration(model)
    curation._warned = True
    both = request(space)
    object.__setattr__(both, "keys", ["skills", "more"])
    (patch,) = await curation.propose(both)
    assert sorted(json.loads(patch.updates["skills"])) == ["refunds", "triage"]
    assert sorted(json.loads(patch.updates["more"])) == ["returns", "triage"]
    assert patch.rationale == "skills: A.\n\nmore: B."


async def test_a_skill_stored_as_skill_md_is_shown_as_skill_md_in_capitals(tmp_path):
    library = tmp_path / "skills"
    (library / "billing").mkdir(parents=True)
    (library / "billing" / "skill.md").write_text(skill_text("billing"))
    space = Space({"skills": DynamicSkillLibrary(library)})
    model = Recording([ToolUse("shell", {"command": "ls ../skills/billing"}), manifest(), "Done."])
    await curate(space, [], model=model)
    results = json.dumps([b["toolResult"] for m in model.sent[1] for b in m["content"] if "toolResult" in b])
    assert "SKILL.md" in results and "skill.md" not in results


DEEP = "---\nname: refunds\ndescription: " + "[" * 3000 + "]" * 3000 + "\n---\nBody.\n"  # 6,042 chars: under the cap


async def test_an_edit_that_cannot_be_checked_is_dropped_and_sent_back_and_the_others_kept(space, caplog):
    """A `SKILL.md` whose frontmatter nests 3,000 levels deep makes the YAML parser raise `RecursionError` from
    `space.validate`; the edit is dropped with the reason instead of stopping the run, and the other edit is kept."""
    revised = skill_text("triage", "Sort by severity first.\n")
    model = Recording(
        [write("create/refunds/SKILL.md", DEEP), write("update/triage/SKILL.md", revised), manifest(), "Done.", "Kept."]
    )
    (patch,), events = await curate(space, [], model=model)
    assert json.loads(patch.updates["skills"]) == {"billing": skill_text("billing"), "triage": revised}
    state = patch.state["skills"]
    assert state["applied"] == {"retire": [], "update": ["triage"], "create": []}
    assert state["dropped"] == {
        "create refunds": "could not be checked: RecursionError: maximum recursion depth exceeded"
    }
    assert all("- create/refunds/SKILL.md: could not be checked: RecursionError" in m for m in sent(model))
    assert events == []  # not a leak: nothing screened
    records = [r for r in caplog.records if r.name == "strands_evals.optimization.search.skill_curation"]
    assert len(records) == 3  # checked on the first turn and again after each of the two send-backs
    for record in records:
        assert record.levelname == "WARNING" and record.exc_info is not None and record.exc_info[0] is RecursionError
        assert record.getMessage() == (
            "key=<skills>, edit=<create refunds>, error_type=<RecursionError> | dropped a curator's edit that could "
            "not be checked"
        )


@pytest.mark.parametrize(
    ("setting", "value", "error", "message"),
    [
        ("max_tokens", 1.5, TypeError, "must be an integer or None"),
        ("max_tokens", 0, ValueError, "must be 1 or more"),
        ("model_attempts", 0, ValueError, "must be 1 or more"),
        ("model_attempts", True, TypeError, "must be an integer"),
        ("max_retry_delay", -1, ValueError, "must be 0 or more"),
        ("max_retry_delay", "240", TypeError, "must be an integer"),
    ],
)
def test_model_settings_are_checked(setting, value, error, message):
    with pytest.raises(error, match=rf"SkillCuration\({setting}=\.\.\.\) {message}"):
        SkillCuration(**{setting: value})


def test_max_tokens_with_a_model_is_refused():
    with pytest.raises(ValueError, match="SkillCuration.max_tokens=...*set it on the Model"):
        SkillCuration(ScriptedModel(["unused"]), max_tokens=8_000)


def test_model_settings_are_not_in_config():
    """They change only whether a call fails or a reply is cut, so a run may resume with other values."""
    assert SkillCuration(max_tokens=8_000, model_attempts=2, max_retry_delay=10).config() == SkillCuration().config()


async def test_max_tokens_reaches_the_built_model(space, monkeypatch):
    seen = []

    def built(model, max_tokens, *, owner, warned):
        seen.append((model, max_tokens, owner))
        return ScriptedModel([manifest(), "Nothing to change."])

    monkeypatch.setattr(skill_curation_module, "_proposer_model", built)
    curation = SkillCuration("some-model", max_tokens=8_000)
    curation._warned = True
    await curation.propose(request(space))
    assert seen == [("some-model", 8_000, "SkillCuration")]


def test_a_max_tokens_above_the_known_limit_warns_once_and_names_skillcuration(caplog):
    warned = [False]
    haiku = "us.anthropic.claude-3-5-haiku-20241022-v1:0"  # Strands knows its limit: 8,192
    with caplog.at_level(logging.WARNING, logger="strands_evals.optimization.search.reflection"):
        for _ in range(2):
            model = _proposer_model(haiku, 16_000, owner="SkillCuration", warned=warned)
    assert model.get_config()["max_tokens"] == 16_000
    (record,) = caplog.records
    assert "SkillCuration's max_tokens is above the output limit" in record.getMessage()


@pytest.mark.parametrize("attempts", [1, 3])
async def test_model_attempts_sets_how_many_times_a_failing_call_is_tried(space, attempts):
    error = EventStreamError({"Error": {"Code": "internalServerException", "Message": "Oops."}}, "ConverseStream")
    model = ScriptedModel([error])
    curation = SkillCuration(model, model_attempts=attempts)
    curation._warned = True
    with pytest.raises(EventStreamError):
        await curation.propose(request(space))
    assert model.calls == attempts


async def test_max_retry_delay_caps_the_wait_before_a_call_is_tried_again(space, monkeypatch):
    monkeypatch.setattr("strands_evals.optimization.search.reflection._RETRY_DELAY", 4)  # the real first wait
    turns = [ModelThrottledException("slow down")] * 2 + [manifest(), "Nothing to change."]
    curation = SkillCuration(ScriptedModel(turns), max_retry_delay=0)
    curation._warned = True
    started = time.monotonic()
    assert await curation.propose(request(space)) == []
    assert time.monotonic() - started < 3  # uncapped, the two waits would be 4 s and 8 s


async def test_a_cut_off_error_names_skillcuration(space):
    curation = SkillCuration(ScriptedModel([CutOff()]))
    curation._warned = True
    with pytest.raises(MaxTokensReachedException, match=r"raise it with SkillCuration\(max_tokens=\.\.\.\)"):
        await curation.propose(request(space))


async def test_notes_next_to_an_edit_are_not_sent_back(space):
    notes = "Retiring billing was considered, but it still helps.\n"
    revised = skill_text("triage", "Sort first.\n")
    turns = [
        write("notes.md", "# Notes\nTriage needs sorting.\n"),
        write("retirement-notes.md", notes),
        write("retirement-notes.txt", notes),
    ]
    model = Recording([*turns, write("update/triage/SKILL.md", revised), manifest(), "Done."])
    (patch,), _ = await curate(space, [], model=model)
    assert json.loads(patch.updates["skills"])["triage"] == revised
    assert patch.state["skills"]["sent_back"] == [] and sent(model) == []


@pytest.mark.parametrize("draft_triage", ["Do the thing.\n", "Sort first.\n"], ids=["untouched", "the-update"])
async def test_a_scratch_copy_of_the_library_keeps_a_deliberate_retirement(billing_space, draft_triage):
    turns = [
        write("draft/billing/SKILL.md", skill_text("billing", BILLING)),  # as `cp -r ../skills draft` leaves it
        write("draft/triage/SKILL.md", skill_text("triage", draft_triage)),
        write("update/triage/SKILL.md", skill_text("triage", "Sort first.\n")),
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    model = Recording(turns)
    (patch,), _ = await curate(billing_space, [], model=model)
    state = patch.state["skills"]
    assert sorted(json.loads(patch.updates["skills"])) == ["triage"]
    assert state["applied"]["retire"] == ["billing"] and state["dropped"] == {} and state["sent_back"] == []
    assert sent(model) == []


async def test_an_edited_draft_never_moved_is_still_sent_back(space):
    model = Recording([write("draft/triage/SKILL.md", skill_text("triage", "Changed.\n")), manifest(), "Done.", "Ok."])
    patches, _ = await curate(space, [], model=model)
    assert patches == []
    assert "- draft/: not a folder that is read: move it" in sent(model)[0]


async def test_a_misplaced_rename_with_the_skills_text_unchanged_keeps_the_skill(billing_space):
    turns = [
        write("optimize/invoices/SKILL.md", skill_text("billing", BILLING)),  # billing's text, under a new name
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    patches, _ = await curate(billing_space, turns, send_backs=0)
    assert patches == []  # the retirement is undone, so nothing changes
    model = Recording([*turns, "Kept it."])
    await curate(billing_space, [], model=model)
    assert "- optimize/: not a folder that is read" in sent(model)[0]


def test_a_link_out_of_the_work_folder_is_sent_back_and_never_read(tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text(skill_text("x", "The secret.\n"))
    outside = tmp_path / "outside"
    (outside / "y").mkdir(parents=True)
    (outside / "y" / "SKILL.md").write_text(skill_text("y", "Also secret.\n"))
    work = tmp_path / "work"
    (work / "create" / "x").mkdir(parents=True)
    (work / "create" / "x" / "SKILL.md").symlink_to(secret)
    (work / "retire.txt").symlink_to(secret)
    (work / "drafts").symlink_to(outside, target_is_directory=True)
    inner = work / "draft.txt"  # a link that stays in the folder is read
    inner.write_text(skill_text("triage", "Sort first.\n"))
    (work / "update" / "triage").mkdir(parents=True)
    (work / "update" / "triage" / "SKILL.md").symlink_to(inner)

    decisions, _, unread, stray = _read_decisions(str(work), {"triage": skill_text("triage")})

    assert decisions["create"] == {} and decisions["retire"] == {}
    assert decisions["update"] == {"triage": skill_text("triage", "Sort first.\n")}
    for label in ("file create/x", "file retire.txt"):
        assert unread[label].startswith("a link out of your working folder"), label
    assert "file drafts" not in unread  # a linked folder is where no decision is read: left alone, never walked
    assert not any("secret" in text for text in stray)


async def test_an_untouched_scratch_copy_of_a_crlf_library_keeps_a_deliberate_retirement(tmp_path):
    library = tmp_path / "skills"
    for name, body in (("billing", BILLING), ("triage", "Do the thing.\n")):
        (library / name).mkdir(parents=True)
        (library / name / "SKILL.md").write_bytes(skill_text(name, body).replace("\n", "\r\n").encode())
    space = Space({"skills": DynamicSkillLibrary(library)})
    turns = [
        ToolUse("shell", {"command": "cp -r ../skills draft"}),  # an exact copy: CRLF line endings kept
        write("update/triage/SKILL.md", skill_text("triage", "Sort first.\n")),
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    model = Recording(turns)
    (patch,), _ = await curate(space, [], model=model)
    state = patch.state["skills"]
    assert sorted(json.loads(patch.updates["skills"])) == ["triage"]
    assert state["applied"]["retire"] == ["billing"] and state["dropped"] == {} and sent(model) == []


def test_a_link_out_of_a_walked_folder_is_never_opened(tmp_path, monkeypatch):
    outside = tmp_path / "outside.md"
    outside.write_text(skill_text("x", "Secret.\n"))
    work = tmp_path / "work"
    (work / "drafts" / "x").mkdir(parents=True)
    (work / "drafts" / "notes.md").symlink_to(outside)
    (work / "drafts" / "x" / "SKILL.md").symlink_to(outside)
    (work / "drafts" / "y").mkdir()
    (work / "drafts" / "y" / "SKILL.md").write_text(skill_text("y", "A misplaced skill.\n"))
    opened = []
    real_open = open

    def recording_open(file, *args, **kwargs):
        opened.append(os.path.realpath(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", recording_open)
    _, _, unread, stray = _read_decisions(str(work), {})

    assert os.path.realpath(outside) not in opened
    # Both reasons reach the agent: the link by its own path, the misplaced skill by its folder.
    assert unread["file drafts/x/SKILL.md"].startswith("a link out of your working folder")
    assert unread["file drafts/"].startswith("not a folder that is read: move it")
    assert stray == [skill_text("y", "A misplaced skill.\n")]


async def test_a_top_level_link_to_the_traces_is_left_alone_and_a_skip_still_counts(space):
    model = Recording([ToolUse("shell", {"command": "ln -s ../traces t"}), manifest(), "Nothing to change."])
    curation = SkillCuration(model)
    curation._warned = True
    first = request(space)
    assert await curation.propose(first) == [] and sent(model) == []
    calls = model.calls
    assert await curation.propose(first) == [] and model.calls == calls  # remembered as a skip: no model call


def test_a_retire_file_that_isnt_notes_is_sent_back_with_how_to_rename_notes(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "retire-thoughts.md").write_text("Maybe billing.\n")
    (work / "retirement-notes.md").write_text("Maybe billing.\n")
    _, _, unread, _ = _read_decisions(str(work), {})
    assert "rename it so its name doesn't start with retire (ex. notes.md)" in unread["file retire-thoughts.md"]
    assert "file retirement-notes.md" not in unread


async def test_an_unchanged_copy_written_as_a_file_in_update_keeps_a_deliberate_retirement(billing_space):
    turns = [
        write("update/triage.md", skill_text("triage", "Do the thing.\n")),  # the held triage, as a file
        write("create/returns/SKILL.md", skill_text("returns")),
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    model = Recording(turns)
    (patch,), _ = await curate(billing_space, [], model=model)
    state = patch.state["skills"]
    assert sorted(json.loads(patch.updates["skills"])) == ["returns", "triage"]
    assert state["applied"]["retire"] == ["billing"] and state["dropped"] == {} and sent(model) == []


def test_retire_txt_in_another_case_is_read_or_sent_back_never_both(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "RETIRE.TXT").write_text("billing\n")
    decisions, _, unread, _ = _read_decisions(str(work), {"billing": skill_text("billing")})
    read_as_retire_txt = (work / "retire.txt").is_file()  # a case-insensitive file system (macOS by default)
    assert ("billing" in decisions["retire"]) == read_as_retire_txt
    assert ("file RETIRE.TXT" in unread) == (not read_as_retire_txt)


def _read_in_time(work, held):
    """`_read_decisions`, failing the test instead of hanging it when a read blocks."""
    out = {}
    thread = threading.Thread(target=lambda: out.update(result=_read_decisions(str(work), held)), daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive(), "the reader blocked"
    return out["result"]


def test_a_fifo_or_a_device_is_sent_back_never_read(tmp_path):
    held = {"triage": skill_text("triage"), "maps": skill_text("maps")}
    work = tmp_path / "work"
    (work / "drafts" / "x").mkdir(parents=True)
    os.mkfifo(work / "drafts" / "x" / "SKILL.md")  # a misplaced skill that is a FIFO
    (work / "create" / "y").mkdir(parents=True)
    os.mkfifo(work / "create" / "y" / "SKILL.md")
    (work / "update" / "maps").mkdir(parents=True)
    os.mkfifo(work / "update" / "triage.md")
    (work / "update" / "maps" / "skill.md").symlink_to("/dev/zero")  # a lowercase skill.md linked to a device

    decisions, _, unread, stray = _read_in_time(work, held)

    assert decisions["create"] == {} and decisions["update"] == {} and stray == []
    assert unread["file drafts/"] == "drafts/x/SKILL.md can't be read (not a regular file); make it a regular file"
    for label in ("file create/y", "file update/triage.md"):
        assert "can't be read (not a regular file); make it a regular file" in unread[label], label
    assert unread["file update/maps"].startswith("a link out of your working folder")


def test_a_create_folder_linked_to_a_device_is_sent_back_never_read(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "create").symlink_to("/dev/zero")
    _, _, unread, _ = _read_in_time(work, {})
    assert unread["file create"].startswith("a link out of your working folder")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file with no permissions")
def test_an_unreadable_decision_file_is_sent_back_not_raised(tmp_path):
    work = tmp_path / "work"
    (work / "update" / "triage").mkdir(parents=True)
    for path in (work / "retire.txt", work / "manifest.json", work / "update" / "triage" / "SKILL.md"):
        path.write_text("billing\n")
        path.chmod(0)
    try:
        decisions, manifest, unread, _ = _read_in_time(work, {})
    finally:
        for path in (work / "retire.txt", work / "manifest.json", work / "update" / "triage" / "SKILL.md"):
            path.chmod(0o600)
    assert decisions["retire"] == {} and decisions["update"] == {} and manifest is None
    for label in ("file retire.txt", "file manifest.json", "file update/triage"):
        assert "can't be read (Permission denied); make it readable" in unread[label], label


async def test_a_leftover_draft_of_an_applied_fold_keeps_the_retirement(billing_space):
    turns = [
        write("drafts/triage/SKILL.md", skill_text("triage", "Do the thing.\n" + BILLING + "A first try.\n")),
        write("update/triage/SKILL.md", skill_text("triage", "Do the thing.\n" + BILLING)),  # the fold, applied
        write("retire.txt", "billing\n"),
        manifest(),
        "Done.",
    ]
    (patch,), _ = await curate(billing_space, turns, send_backs=0)
    state = patch.state["skills"]
    assert sorted(json.loads(patch.updates["skills"])) == ["triage"]  # billing's rule lives on in triage
    assert state["applied"]["retire"] == ["billing"] and "retire billing" not in state["dropped"]


async def test_a_byte_order_mark_in_retire_txt_doesnt_lose_the_retirement(space):
    turns = [write("retire.txt", "\ufeffbilling\n"), manifest(), "Done."]
    (patch,), _ = await curate(space, turns)
    assert sorted(json.loads(patch.updates["skills"])) == ["triage"]
    assert patch.state["skills"]["applied"]["retire"] == ["billing"]


def test_a_file_over_the_read_cap_is_sent_back_with_how_to_fix_it_but_a_long_manifest_is_kept(tmp_path):
    work = tmp_path / "work"
    (work / "update" / "triage").mkdir(parents=True)
    (work / "update" / "triage" / "SKILL.md").write_text("x" * 1_000_001)
    (work / "manifest.json").write_text('{"why": "' + "y" * 1_100_000 + '"}')
    decisions, manifest, unread, _ = _read_in_time(work, {})
    assert decisions["update"] == {}
    assert unread["file update/triage"] == (
        "SKILL.md can't be read (over 1,000,000 bytes); make it smaller than 1,000,000 bytes"
    )
    assert isinstance(manifest, str) and len(manifest) == 20_000  # kept, cut as before: a skip still counts
    assert "file manifest.json" not in unread
