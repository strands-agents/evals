import copy
import hashlib

import pytest

from strands_evals.optimization.record.events import EventLog
from strands_evals.optimization.record.resume import DrawReplay, FitReplay, load_state
from strands_evals.optimization.record.run_directory import RunDirectory
from strands_evals.types.optimization import Patch, Usage

SPACE = [
    {"key": "cm", "kind": "choice", "options": ["window", "summary"]},
    {"key": "cm.window.window_size", "kind": "int", "min_value": 4, "max_value": 40},
    # A file-backed text: run.json keeps its baseline as sha256 + length, never the text.
    {
        "key": "rules",
        "kind": "text",
        "default": {"sha256": "a" * 64, "length": 53},
        "source": {"path": "/project/agent_files/rules.md", "pointer": None, "as_path": True},
    },
]
CONFIG = {
    "cases": ["a", "b"],
    "space": SPACE,
    "objective": "Maximize('Helpfulness')",
    "constraints": [],
    "search": {"blocks": [{"name": "structure"}, {"name": "numbers"}], "redraws": 3},
    "selection": {"name": "top_ranked", "config": {}},
    "score_model": {"name": "BayesBenchModel", "config": {}},
    "budget": {"max_rollouts": 500},
    "max_workers": 4,
}


def _usage(tokens):
    return Usage(
        tokens=tokens,
        input_tokens=tokens,
        output_tokens=0,
        cache_read_tokens=None,
        cache_write_tokens=None,
        model_calls=1,
        seconds=1.0,
        models=[],
    )


def _patch(x, tokens=None):
    return Patch(updates={"x": x}, rationale="r", usage=None if tokens is None else _usage(tokens))


def _observation(candidate_id, patch, *, source_id=None):
    return {
        "patch": patch,
        "candidate_id": candidate_id,
        "values": {"x": 1},
        "source_id": source_id,
        "objective": 0.5,
        "term_values": None,
        "outcome": "feasible",
        "reason": "",
        "violations": None,
    }


def _trial(candidate_id, case_name, *, rollouts=1, previous=0):
    attempt = {"rollouts": 1}
    return {
        "candidate_id": candidate_id,
        "case_name": case_name,
        "run_index": 0,
        "rollouts": rollouts,
        "previous_attempts": [attempt] * previous,
    }


def _iteration_end(log, iteration, parent, blocks, *, exhausted=(), round=None, role="inner"):
    record = {
        "iteration": iteration,
        "parent_id": parent,
        "round": round,
        "role": role,
        "blocks": blocks,
        "n_candidates": 1,
        "proposals": [],
        "rollouts_spent": 0,
    }
    log.append("iteration_end", iteration=iteration, record=record, exhausted=list(exhausted), best_after=[])


def _propose(log, candidate_id, parent, origin, *, rescore=False, **fields):
    log.append(
        "propose",
        candidate_id=candidate_id,
        number=0,
        parent_id=parent,
        origin=[origin],
        values={"x": 1},
        rationale="",
        inherited={},
        defaulted=[],
        rescore=rescore,
        **fields,
    )


@pytest.fixture
def run(tmp_path):
    """A run killed in iteration 3, with two nested rounds open and a fit that raised."""
    run = RunDirectory.create(tmp_path, CONFIG)
    log = run.events
    # Setup: the baseline.
    _propose(log, "base", None, "baseline", iteration=0)
    log.append("trial", record=_trial("base", "a"))
    log.append("trial", record=_trial("base", "b", previous=1))
    log.append("fit", candidates=["base"], is_fitted=False, error=None, flagged=[], diagnostics={})
    # Iteration 1: the outer Nested's opener, observed at its round's end.
    outer = _patch("outer", tokens=5)
    log.append("select", iteration=1, parent_id="base", strategy="top_ranked")
    _propose(log, "c1", "base", "structure", round=[0], role="opener", deferred_patches={"structure": outer})
    log.append("proposer_usage", block="structure", redraw=0, usage=_usage(5))  # the opener's patch
    log.append("trial", record=_trial("c1", "a"))
    log.append("fit", candidates=["base", "c1"], is_fitted=False, error="ValueError: boom", flagged=[], diagnostics={})
    log.append("evidence", block="numbers", evidence=_evidence("c1"))
    _iteration_end(log, 1, "base", ["structure"], round=(0,), role="opener")
    # Iteration 2: the inner Nested's opener repeats a measured candidate (a duplicate), and is still open.
    inner = _patch("inner")
    log.append("select", iteration=2, parent_id="c1", strategy="top_ranked")
    log.append("duplicate", block="numbers", redraw=0, candidate_id="base", patch=inner, round=[0, 0])
    _propose(log, "base", "base", "numbers", rescore=True)
    log.append("proposer_usage", block="numbers", redraw=0, usage=_usage(7))  # the invalid patch's
    log.append("observe", block="numbers", candidate_id=None, observation=_observation(None, _patch(9, tokens=7)))
    log.append("proposer_usage", block="numbers", redraw=0, usage=_usage(3))  # a call that returned no patch
    log.append("fit", candidates=["base", "c1"], is_fitted=True, error=None, flagged=[], diagnostics={})
    _iteration_end(log, 2, "c1", ["numbers"], exhausted=["numbers"], round=(0, 0), role="opener")
    # Iteration 3, killed: its search events are dropped, its trials stay.
    log.append("select", iteration=3, parent_id="c1", strategy="top_ranked")
    _propose(log, "c3", "c1", "numbers")
    log.append("observe", block="structure", candidate_id="c1", observation=_observation("c1", outer, source_id="c1"))
    log.append("trial", record=_trial("c3", "a"))
    log.append("proposer_usage", block="numbers", redraw=0, usage=_usage(100))
    return run


def _evidence(candidate_id):
    return {
        "candidate_id": candidate_id,
        "values": {"x": 1},
        "origin": ["structure"],
        "objective": 0.4,
        "term_values": None,
        "violations": None,
        "outcome": "feasible",
    }


def test_load_state_rebuilds_the_search_up_to_the_last_closed_iteration(run):
    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert state.iteration == 2
    assert state.candidates == ["base", "c1"]
    assert state.parents == {"base": None, "c1": "base"}
    assert state.history == ["base", "c1"]
    assert [r.iteration for r in state.iterations] == [1, 2]
    assert state.exhausted == {"numbers"}
    assert state.fits == [
        FitReplay(["base"], False, None),
        FitReplay(["base", "c1"], False, "ValueError: boom"),
        FitReplay(["base", "c1"], True, None),
    ]
    assert [type(f).__name__ for f in state.feedback["numbers"]] == ["Evidence", "Observation"]
    assert "structure" not in state.feedback  # the outer opener's observe was in the killed iteration
    assert state.stop_reason is None
    assert state.finalists is None
    assert state.is_test_done is False


def test_load_state_counts_every_trial_in_spent(run):
    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    # base a + base b (and its earlier attempt) + c1 a + the killed iteration's c3 a.
    assert state.spent == 5


def test_resume_parses_the_log_once_until_the_next_append(run, monkeypatch):
    parses = []
    parse = EventLog._parse
    monkeypatch.setattr(EventLog, "_parse", lambda self: parses.append(1) or parse(self))

    reopened = RunDirectory.open(run.root)
    load_state(reopened, config=CONFIG)
    assert len(parses) == 1

    reopened.events.append("resume", spent=5, budget={}, code={})
    assert reopened.events.read()[-1]["event"] == "resume"  # an append makes the next read parse again
    assert len(parses) == 2


def test_two_nested_rounds_stay_open_outermost_first(run):
    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert [(r.round, r.opener_id, r.block) for r in state.open_rounds] == [
        ((0,), "c1", "structure"),
        ((0, 0), "base", "numbers"),
    ]
    assert state.open_rounds[0].patch == _patch("outer", tokens=5)


def test_an_opener_deferring_several_blocks_reopens_one_round_per_block(tmp_path):
    # A custom schedule's opener: two contributing blocks, both deferred, and the first in `origin` isn't one.
    run = RunDirectory.create(tmp_path, CONFIG)
    log = run.events
    _propose(log, "base", None, "baseline", iteration=0)
    log.append("select", iteration=1, parent_id="base", strategy="top_ranked")
    outer, other = _patch("outer"), _patch("other")
    log.append(
        "propose",
        candidate_id="c1",
        number=1,
        parent_id="base",
        origin=["numbers", "structure", "extra"],
        values={"x": 1},
        rationale="",
        inherited={},
        defaulted=[],
        rescore=False,
        round=[0],
        role="opener",
        deferred_patches={"structure": outer, "extra": other},
    )
    _iteration_end(log, 1, "base", ["numbers", "structure", "extra"], round=(0,), role="opener")
    # The first deferred block's round closes; the other's stays open.
    log.append("select", iteration=2, parent_id="c1", strategy="top_ranked")
    log.append("observe", block="structure", candidate_id="c1", observation=_observation("c1", outer, source_id="c1"))
    _iteration_end(log, 2, "c1", ["numbers"], round=(0,))

    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert [(r.round, r.opener_id, r.block, r.patch) for r in state.open_rounds] == [((0,), "c1", "extra", other)]


def test_an_openers_observe_closes_its_round(run):
    _iteration_end(run.events, 3, "c1", ["numbers"])

    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert [r.round for r in state.open_rounds] == [(0, 0)]
    assert state.candidates == ["base", "c1", "c3"]
    assert state.feedback["structure"][0].source_id == "c1"


def test_a_second_resume_does_not_replay_the_first_kills_iteration(run):
    log = run.events
    log.append("resume", spent=5, budget={}, code={})
    log.append("select", iteration=3, parent_id="base", strategy="top_ranked")
    _iteration_end(log, 3, "base", ["structure"])

    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert state.history == ["base", "c1", "base"]
    assert state.candidates == ["base", "c1"]
    assert state.iteration == 3


def _draw(log, iteration, parent, *draws):
    """A `draw` event of the `numbers` block: one list of patches per redraw."""
    log.append(
        "draw",
        iteration=iteration,
        parent_id=parent,
        blocks=["numbers"],
        n_candidates=2,
        draws=[[{"numbers": patch} for patch in redraw] for redraw in draws],
    )


def test_the_killed_iterations_draw_is_read_back_with_its_patches_as_written(run):
    one, real, flag = (
        Patch(updates={"x": 1}, rationale="int"),
        Patch(updates={"x": 1.0}, rationale="float", state={"seen": [1, 2]}, usage=_usage(4)),
        Patch(updates={"x": True}, rationale="bool"),
    )
    _draw(run.events, 3, "c1", [one, real], [flag])

    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert state.draw == DrawReplay(
        3, "c1", ["numbers"], 2, [[{"numbers": one}, {"numbers": real}], [{"numbers": flag}]]
    )
    # Equal values of different types make different candidates, so the types must come back too.
    assert [type(d["numbers"].updates["x"]) for redraw in state.draw.draws for d in redraw] == [int, float, bool]


def test_the_last_draw_of_the_killed_iteration_is_read_across_resumes(run):
    first, second = _patch(1), _patch(2)
    _draw(run.events, 3, "c1", [first])
    run.events.append("resume", spent=5, budget={}, code={})

    # Killed again before the iteration drew: the first attempt's draw.
    assert load_state(RunDirectory.open(run.root), config=CONFIG).draw.draws == [[{"numbers": first}]]

    run.events.append("select", iteration=3, parent_id="base", strategy="top_ranked")
    _draw(run.events, 3, "base", [second])
    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert state.draw.parent_id == "base" and state.draw.draws == [[{"numbers": second}]]


@pytest.mark.parametrize("closing", ["iteration_end", "stop"])
def test_a_draw_is_not_replayed_once_its_iteration_closed_or_the_search_stopped(run, closing):
    _draw(run.events, 3, "c1", [_patch(1)])
    if closing == "iteration_end":
        _iteration_end(run.events, 3, "c1", ["numbers"])
    else:
        run.events.append("stop", reason="budget", message="")

    assert load_state(RunDirectory.open(run.root), config=CONFIG).draw is None


def test_a_stop_keeps_its_partial_iteration_and_the_end_phase_progress(run):
    log = run.events
    log.append("stop", reason="budget", message="")
    log.append("finalists", candidate_ids=["c3", "base"])
    log.append("picked", report=_validation("c3"))

    state = load_state(RunDirectory.open(run.root), config=CONFIG)

    assert state.stop_reason == "budget"
    assert state.candidates == ["base", "c1", "c3"]
    assert state.history[-1] == "c1"
    assert state.finalists == ["c3", "base"]
    assert state.validation.champion_id == "c3"
    assert state.is_test_done is False

    log.append("test", report=None, reason="no test cases", front={})
    state = load_state(RunDirectory.open(run.root), config=CONFIG)
    assert state.is_test_done is True
    assert state.test is None
    assert state.test_reason == "no test cases"
    assert state.front_test == {}
    assert state.test_failed_ids == []

    log.append("test", report=None, reason="every test trial of the champion failed", front={}, failed=["c3"])
    state = load_state(RunDirectory.open(run.root), config=CONFIG)
    assert state.test_failed_ids == ["c3"]


def _validation(champion):
    return {
        "champion_id": champion,
        "front": [],
        "objectives": {champion: 0.9},
        "estimates": {},
        "infeasible": {},
        "measured": {},
        "problem": None,
        "reason": "highest estimate",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda c: c.update(objective="Minimize('tokens')"),
            r"^objective changed: \"Maximize\('Helpfulness'\)\" -> \"Minimize",
        ),
        (
            lambda c: c["space"][1].update(max_value=50),
            r"^space\['cm\.window\.window_size'\]\.max_value changed: 40 -> 50; pass the run's space",
        ),
        (lambda c: c["space"].pop(1), r"^space\['cm\.window\.window_size'\] changed: \{.* -> None"),
        (
            lambda c: c["space"][2]["default"].update(sha256="b" * 64),
            r"^space\['rules'\]\.default\.sha256 changed: 'a{64}' -> 'b{64}'; pass the run's space",
        ),
        (
            lambda c: c["selection"].update(name="random_top_k"),
            r"^selection\.name changed: 'top_ranked' -> 'random_top_k'",
        ),
        (lambda c: c["search"]["blocks"].reverse(), r"^search\.blocks\[0\]\.name changed: 'structure' -> 'numbers'"),
        (lambda c: c.update(cases=["a", "b", "c"]), r"^cases changed: \['a', 'b'\] -> \['a', 'b', 'c'\]"),
    ],
)
def test_a_changed_field_fails_resume_naming_it(run, change, message):
    config = copy.deepcopy(CONFIG)
    change(config)

    with pytest.raises(ValueError, match=message):
        load_state(RunDirectory.open(run.root), config=config)


def test_two_long_texts_that_differ_late_are_shown_from_where_they_differ(tmp_path):
    shared = "Keep the answer to one paragraph. " * 8  # 272 characters, past what a message shows
    config = copy.deepcopy(CONFIG)
    config["space"][2]["edit_instructions"] = shared + "Cite the policy."
    run = RunDirectory.create(tmp_path, config)
    config["space"][2]["edit_instructions"] = shared + "Cite the manual."

    with pytest.raises(ValueError) as raised:
        load_state(RunDirectory.open(run.root), config=config)
    assert str(raised.value).startswith(
        "space['rules'].edit_instructions changed at index 281: "
        "...'paragraph. Cite the policy.' -> ...'paragraph. Cite the manual.'; pass the run's space"
    )
    # A sentence added at the end: they differ where the shorter one ends.
    config["space"][2]["edit_instructions"] = shared + "Cite the policy. Be brief."
    with pytest.raises(ValueError) as raised:
        load_state(RunDirectory.open(run.root), config=config)
    assert str(raised.value).startswith(
        "space['rules'].edit_instructions changed at index 288: "
        "...'ph. Cite the policy.' -> ...'ph. Cite the policy. Be brief.'; pass the run's space"
    )
    # An apostrophe added late switches the repr's quotes, so the two cut reprs differ from their first character.
    config["space"][2]["edit_instructions"] = shared + "Don't cite the policy."
    with pytest.raises(ValueError) as raised:
        load_state(RunDirectory.open(run.root), config=config)
    assert str(raised.value).startswith(
        "space['rules'].edit_instructions changed at index 272: "
        "...'r to one paragraph. Cite the policy.' -> ...\"r to one paragraph. Don't cite the policy.\"; pass"
    )


def test_a_late_difference_that_escaped_quotes_hide_is_shown_from_where_it_is(tmp_path):
    # 195 characters fit what a message shows, but each text holds ' and ", so its repr escapes every apostrophe.
    shared = "Don't guess. " * 15
    config = copy.deepcopy(CONFIG)
    config["space"][2]["edit_instructions"] = shared + 'Answer "yes".'
    run = RunDirectory.create(tmp_path, config)
    config["space"][2]["edit_instructions"] = shared + 'Reply "yes".'

    with pytest.raises(ValueError) as raised:
        load_state(RunDirectory.open(run.root), config=config)
    assert str(raised.value).startswith(
        "space['rules'].edit_instructions changed at index 195: "
        r"""...'guess. Don\'t guess. Answer "yes".' -> ...'guess. Don\'t guess. Reply "yes".'; pass"""
    )


def _older_run(tmp_path, instructions, prompt):
    """A run.json as runs written by 1.13.2 and earlier stored them: both texts as hashes only."""
    config = copy.deepcopy(CONFIG)
    config["space"][2]["edit_instructions"] = {
        "sha256": hashlib.sha256(instructions.encode()).hexdigest(),
        "length": len(instructions),
    }
    prompt_sha256 = None if prompt is None else hashlib.sha256(prompt.encode()).hexdigest()
    config["search"]["blocks"][0]["config"] = {"model": "m", "system_prompt_sha256": prompt_sha256}
    return RunDirectory.open(RunDirectory.create(tmp_path, config).root)


def _current(instructions, prompt):
    config = copy.deepcopy(CONFIG)
    config["space"][2]["edit_instructions"] = instructions
    config["search"]["blocks"][0]["config"] = {"model": "m", "system_prompt": prompt}
    return config


@pytest.mark.parametrize("prompt", ["Rewrite the rules.", None])
def test_a_run_that_stored_its_texts_as_hashes_resumes_with_the_same_texts(tmp_path, prompt):
    run = _older_run(tmp_path, "Cite the policy.", prompt)
    load_state(run, config=_current("Cite the policy.", prompt))  # same texts: nothing differs
    assert run.config["space"][2]["edit_instructions"]["length"] == 16  # run.json itself is left as it was


def test_a_run_that_stored_its_texts_as_hashes_still_fails_on_a_changed_text(tmp_path):
    run = _older_run(tmp_path, "Cite the policy.", "Rewrite the rules.")
    with pytest.raises(ValueError, match=r"^space\['rules'\]\.edit_instructions changed: \{'sha256'"):
        load_state(run, config=_current("Cite the manual.", "Rewrite the rules."))
    with pytest.raises(ValueError, match=r"^search\.blocks\[0\]\.config\.system_prompt changed: \{'sha256'.*-> None"):
        load_state(run, config=_current("Cite the policy.", None))
    with pytest.raises(
        ValueError, match=r"^search\.blocks\[0\]\.config\.system_prompt changed: \{'sha256'.*-> 'Rewrite"
    ):
        load_state(run, config=_current("Cite the policy.", "Rewrite the rules!"))


def test_a_proposer_whose_config_still_has_system_prompt_sha256_resumes_unchanged(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["search"]["blocks"][0]["config"] = {"system_prompt_sha256": "deadbeef" * 8}
    run = RunDirectory.open(RunDirectory.create(tmp_path, config).root)
    load_state(run, config=copy.deepcopy(config))  # its own key, compared as it is
    changed = copy.deepcopy(config)
    changed["search"]["blocks"][0]["config"]["system_prompt_sha256"] = "cafef00d" * 8
    with pytest.raises(ValueError, match=r"^search\.blocks\[0\]\.config\.system_prompt_sha256 changed"):
        load_state(run, config=changed)


def test_budget_and_max_workers_may_change(run):
    config = {**CONFIG, "budget": {"max_rollouts": 900}, "max_workers": 16}

    assert load_state(RunDirectory.open(run.root), config=config).iteration == 2


def test_tuples_in_the_given_config_compare_equal_to_the_saved_lists(run):
    config = {**CONFIG, "cases": ("a", "b")}

    assert load_state(RunDirectory.open(run.root), config=config).iteration == 2
