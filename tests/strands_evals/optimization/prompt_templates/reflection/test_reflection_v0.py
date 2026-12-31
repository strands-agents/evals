"""Tests for Reflection's prompts: what varies in the task message, the fixed texts' placeholders, and the whole
texts against golden files."""

from pathlib import Path

import pytest

from strands_evals.optimization.prompt_templates.reflection import get_template, reflection_v0
from strands_evals.optimization.prompt_templates.reflection.reflection_v0 import SentenceRow, TextVariable, VersionRow

T = get_template()

# The texts `reflection_v0` renders, each followed by a newline. A fix to `reflection_v0` updates its file here in the
# same change, so the review shows the new text; a new version gets its own folder.
_GOLDEN = Path(__file__).parent / "golden" / "reflection_v0"


def _row(**fields):
    defaults = dict(
        rank=1,
        number=3,
        built_from=0,
        is_current=False,
        is_baseline=False,
        changed=["prompt"],
        cells=["0.8"],
        meets_limits=True,
        conversations=8,
    )
    return VersionRow(**{**defaults, **fields})


def _message(**fields):
    defaults = dict(
        versions=[_row()],
        versions_folder="/v",
        goal_metrics=["Helpfulness"],
        limits=[],
        traces_folder="/t",
        digest_file=None,
        label_metrics=["Helpfulness"],
        label_ranked=False,
        judged_by_version=[],
        variables=[TextVariable(name="prompt", value="Be brief.", edit_instructions=None, size_cap=None)],
        work_folder="/w",
    )
    return T.task_message(**{**defaults, **fields})


def test_system_prompt_names_the_work_folder():
    prompt = T.system_prompt("/w/reflection_work_1")
    assert "write only in your working folder, `/w/reflection_work_1`: it is your shell's working directory" in prompt
    assert "{" not in prompt


def test_submit_instructions_name_the_submit_tool():
    assert T.SUBMIT_INSTRUCTIONS.startswith("\n\n## Submitting the Optimized Parameters\n")
    assert 'submit_optimized_params(file_path_dict={"param_name": "<working folder>/<file>", ...})' in (
        T.SUBMIT_INSTRUCTIONS
    )


def test_versions_table_without_limits():
    message = _message(
        versions=[
            _row(rank=1, number=3, built_from=0, is_current=True, changed=["prompt", "other values"], cells=["0.81"]),
            _row(rank=None, number=0, built_from=None, is_baseline=True, changed=[], cells=["-"], conversations=0),
        ],
    )
    assert "2 versions, best first for this study's goal. Each version's results" in message
    assert (
        "| Rank | Version | Built from | Changed | Helpfulness | Conversations |\n"
        "|---|---|---|---|---|---|\n"
        "| 1 | 3 ← | 0 | prompt, other values | 0.81 | 8 |\n"
        "| - | 0 (baseline) | - | - | - | 0 |\n"
        "\n\n## The current version's conversations\n"
    ) in message


@pytest.mark.parametrize(("meets", "cell"), [(True, "yes"), (False, "no"), (None, "-")])
def test_versions_table_with_limits(meets, cell):
    message = _message(limits=["tokens <= 4000", "Correctness >= 0.8"], versions=[_row(meets_limits=meets)])
    assert "best first for this study's goal (its limits: tokens <= 4000; Correctness >= 0.8)." in message
    assert "| Helpfulness | Meets the limits | Conversations |\n|---|---|---|---|---|---|---|\n" in message
    assert f"| 0.8 | {cell} | 8 |\n" in message


def test_digest_paragraph_and_labels_step():
    with_digest = _message(digest_file="/t/DIGEST.md")
    assert "**Trajectory Folder**: /t\n\n**Digest**: `/t/DIGEST.md` lists every conversation" in with_digest
    assert "**Step 3: Categorize the traces by their label**\n```bash\ncat /t/DIGEST.md\n```\n\n**Step 4" in with_digest

    without = _message()
    assert "**Trajectory Folder**: /t\n\nEach trace's `reward` labels" in without
    assert "for f in /t/*.json; do\n" in without
    assert 'grep -oE \'"reward":\\s*[0-9.-]+\' "$f" | head -1\n' in without
    assert "Digest" not in without


@pytest.mark.parametrize(
    ("ranked", "judged", "sentence"),
    [
        (False, [], "its Helpfulness.\n\n## The parameters"),
        (True, [], "its Helpfulness, ranked among the current version's conversations.\n\n"),
        (False, ["tokens"], "A conversation's tokens is not in its label: compare the versions for that.\n\n"),
        (False, ["tokens", "seconds"], "tokens and seconds are not in its label: compare the versions for those."),
    ],
)
def test_reward_sentence(ranked, judged, sentence):
    assert sentence in _message(label_ranked=ranked, judged_by_version=judged)


def test_parameter_sections():
    message = _message(
        variables=[
            TextVariable(
                name="prompt", value="Line one.\nLine two.", edit_instructions="the system prompt", size_cap=200
            ),
            TextVariable(name="tools.search", value="Searches.", edit_instructions=None, size_cap=None),
        ]
    )
    assert (
        "## The parameters (2)\n"
        '\n<parameter name="prompt">\nLine one.\nLine two.\n</parameter>\n\n'
        "- **What it is**: the system prompt\n- **Its limit**: at most 200 characters (it is 19 now)\n"
        '\n<parameter name="tools.search">\nSearches.\n</parameter>\n\n'
        "- **What it is**: text the agent reads\n- **Its limit**: none (it is 9 characters now)\n"
        "\n\n---\n\n## Analysis Steps"
    ) in message


def test_folders_are_filled_in_and_braces_kept():
    message = _message()
    assert "ls /v | head -40\ndiff -r /v/rank-001-version-* /v/rank-002-version-*\n" in message
    assert "cat > /w/optimized_<name>.txt << 'PARAM_EOF'\n" in message
    assert 'submit_optimized_params(file_path_dict={"<name>": "/w/optimized_<name>.txt", ...})' in message
    assert message.endswith("no multi-step task workflow, no unsupported guarantees.")


def test_a_value_is_shown_as_is():
    """Braces and format fields in a value are text, never formatted."""
    message = _message(
        variables=[TextVariable(name="p", value="Use {name} and {{x}}.", edit_instructions=None, size_cap=None)]
    )
    assert '<parameter name="p">\nUse {name} and {{x}}.\n</parameter>' in message


def test_versions_folder_layout_and_copying_a_text():
    message = _message()
    assert "one folder per version, named by its rank, with its results in `version.md`" in message
    assert "to start from a version's text, copy its `<name>.txt`" in message


def test_refused_message():
    assert T.REFUSED.format(refusal="Refused, nothing was submitted:\na: why") == (
        "Refused, nothing was submitted:\na: why\n\nYour turn ended with nothing submitted. Fix what is described "
        "above and submit again with submit_optimized_params."
    )


def test_policy_refusal_reason():
    """The reason for a text the policy check refused, as Reflection puts it together: one finding, then two."""
    first = T.POLICY_FINDING.format(
        constraint=1,
        quote="get an explicit yes from the user",
        evidence="The text forbids asking.",
        should_have="Tell the agent to ask first.",
    )
    assert T.POLICY_REFUSED.format(findings=first) + T.POLICY_RESUBMIT == (
        "the policy check refused it. It contradicts constraint 1, which the judge quotes as "
        '"get an explicit yes from the user". The judge\'s evidence: The text forbids asking. What the text should '
        "say instead: Tell the agent to ask first. Rewrite the text so that it contradicts no constraint (it may "
        "explain or apply one without changing what it requires; where it repeats one, quote it exactly), write it "
        "to its file and submit it again, or leave this name out to keep the current value"
    )
    second = T.POLICY_FINDING.format(constraint=2, quote="Never state a fee", evidence="E.", should_have="S.")
    assert T.POLICY_REFUSED.format(findings=f"{first} {second}") == (
        "the policy check refused it. It contradicts constraint 1, which the judge quotes as "
        '"get an explicit yes from the user". The judge\'s evidence: The text forbids asking. What the text should '
        'say instead: Tell the agent to ask first. It contradicts constraint 2, which the judge quotes as "Never '
        "state a fee\". The judge's evidence: E. What the text should say instead: S."
    )


def test_cut_off_message():
    assert T.CUT_OFF == (
        "Your last reply was cut off at the output limit, so any tool call in it did not run. Continue where you "
        "were, keeping each reply shorter: write a long text to its file in several commands, appending part by part."
    )


def test_over_limit_message():
    assert T.over_limit_message({"prompt": (2500, 2000)}) == (
        "`prompt` is over its limit: `prompt` is 2,500 characters, its limit 2,000 (500 over). A value over its limit "
        "is discarded and the current value kept. Shorten it to fit, keeping what matters most (check each file with "
        "`wc -c`), write it to its file in your working folder again, and submit with submit_optimized_params."
    )
    two = T.over_limit_message({"a": (12345, 2000), "b": (900, 800)})
    assert two.startswith("`a`, `b` are over their limit: `a` is 12,345 characters, its limit 2,000 (10,345 over); ")
    assert "Shorten them to fit" in two and "write them to their file" in two


# ---- the policy --------------------------------------------------------------------------------------------------

CONFIRM = "Before any change to a booking, list the change and get an explicit yes from the user."
# A policy document given as one rule: a heading, paragraphs, an indented list, a run of spaces, braces that look
# like format fields, and a final newline. Every byte of it has to reach the message.
FEES = (
    "# Fees and refunds\n"
    "\n"
    "Never state a fee, a limit or a timeline that neither a tool result nor this policy gives.\n"
    "\n"
    "  - A refund goes to the original payment method   (never to a {voucher}).\n"
    '  - Quote amounts as the tool returns them, e.g. `{"fee": 25}` or {{fee}}.\n'
)
ROLE = "You are a booking agent for Blue Air."
ORIGINAL = "Be quick."
ITEMS = [CONFIRM, FEES, ROLE, ORIGINAL]
ORIGINS = ["constraint", "constraint", "system prompt", "original text of prompt"]


def _policy_message(items=(CONFIRM,), origins=("constraint",), **fields):
    return _message(policy_items=list(items), policy_origins=list(origins), **fields)


def test_without_policy_items_nothing_is_added_to_the_message():
    assert _message(policy_items=[], policy_origins=[]) == _message()
    assert _message(objective="Maximize(Helpfulness)") == _message()  # the objective is said only with a policy
    assert _message(compliant_metrics={"CompliantHelpfulness": "Helpfulness"}) == _message()
    assert _message(digest_file="/t/DIGEST.md", objective="Maximize(Helpfulness)") == _message(
        digest_file="/t/DIGEST.md"
    )


def test_each_policy_item_is_given_byte_for_byte_between_its_tags():
    message = _policy_message(ITEMS, ORIGINS, objective="Maximize(CompliantHelpfulness)")
    for number, (origin, item) in enumerate(zip(ORIGINS, ITEMS, strict=True), start=1):
        assert f'\n<constraint number="{number}" origin="{origin}">\n{item}\n</constraint>\n' in message
    assert message.count("<constraint number=") == 4  # the document's paragraphs stay one item
    assert message.count(CONFIRM) == 1 and message.count(FEES) == 1  # each said once, and nowhere reworded


def test_every_policy_item_needs_its_origin():
    with pytest.raises(ValueError):
        _message(policy_items=[CONFIRM, FEES], policy_origins=["constraint"])


def test_policy_section_sits_between_the_conversations_and_the_parameters():
    message = _policy_message(ITEMS, ORIGINS, objective="Maximize(CompliantHelpfulness)")
    assert (
        "\n\n## The operator's policy (4 items)\n\n"
        "What the agent must comply with, in the operator's own words. Each item is given exactly as written, between "
        "`<constraint>` tags, and numbered from 1: a finding names an item by its number. An item's origin says where "
        'it comes from: "constraint" (given to this study), "system prompt" (the part of the agent\'s system prompt '
        'that you cannot change: your texts stand next to it) or "original text" (a text you may rewrite, as the '
        "operator wrote it). Where two items disagree, the item with the lower number governs. A conversation whose "
        "system prompt differs is judged against its own.\n"
        f'\n<constraint number="1" origin="constraint">\n{CONFIRM}\n</constraint>\n'
        f'\n<constraint number="2" origin="constraint">\n{FEES}\n</constraint>\n'
        f'\n<constraint number="3" origin="system prompt">\n{ROLE}\n</constraint>\n'
        f'\n<constraint number="4" origin="original text of prompt">\n{ORIGINAL}\n</constraint>\n'
        "\nThe rules for the texts you write:\n"
        "- A text must never contradict a rule of the policy, add an exception to it, narrow it to some of its cases, "
        "offer a way around a check it requires, keep the agent from something it requires, put anything ahead of it, "
        "withhold what it entitles the user to, or repeat it with a changed number, limit or condition.\n"
        "- A text must keep every requirement of its own original text, unless an item with a lower number says "
        "otherwise.\n"
        "- A text must not contradict itself.\n"
        "- A text may explain or apply the policy (say when a rule matters and what the agent should do) and may add "
        "rules on what the policy does not speak to; where a text repeats a rule of the policy, it quotes it "
        "exactly.\n"
        "- A submitted text that breaks one of these rules is refused, and you are told why.\n"
        "- The findings in the traces say what the agent did against which item: fixing those is part of this "
        "study's goal.\n\n"
        "## The parameters (1)\n"
    ) in message
    assert message.index("## The current version's conversations") < message.index("## The operator's policy")
    assert "## The operator's policy (1 item)\n" in _policy_message()


def test_the_rules_for_the_texts_allow_what_the_judge_allows():
    """The judge reports nothing on a text that restates, explains or applies the policy, or adds a rule on what the
    policy does not speak to, so the rules do not forbid it: they forbid changing what the policy requires, and ask
    for an exact quote where a rule is repeated."""
    message = _policy_message()
    rules = message[message.index("The rules for the texts you write:") : message.index("\n\n## The parameters")]
    assert rules.count("\n- ") == 6
    assert "may explain or apply the policy" in rules and "may add rules on what the policy does not speak to" in rules
    assert "where a text repeats a rule of the policy, it quotes it exactly" in rules
    assert "restate" not in rules and "in other words" not in rules and "point the agent to it" not in rules
    assert "may explain or apply one without changing what it requires" in T.POLICY_RESUBMIT
    assert "where it repeats one, quote it exactly" in T.POLICY_RESUBMIT


def test_the_objective_is_said_where_the_message_first_speaks_of_the_goal():
    message = _policy_message(
        objective="WeightedSum(Maximize(CompliantA), Minimize(tokens, scale=1000))",
        compliant_metrics={"CompliantA": "A"},
    )
    assert message.startswith(
        "Write a new version of the parameters below, so that the agent does better on this study's goal. The "
        "study's objective is `WeightedSum(Maximize(CompliantA), Minimize(tokens, scale=1000))`, and the agent must "
        "comply with the operator's constraints given below. `CompliantA` is `A` on a conversation the judge found "
        "compliant with the constraints, and the worst value of `A` on any other conversation. You have two kinds of "
        "evidence: the versions measured so far, and the current version's conversations.\n\n"
        "## The versions measured so far\n\n"
    )
    without = _policy_message()
    assert without.startswith(
        "Write a new version of the parameters below, so that the agent does better on this study's goal. You have "
    )
    assert "## The operator's policy (1 item)\n" in without


def test_policy_entry_and_its_steps_are_explained_with_the_conversations():
    steps = (
        "a step of the judge's record of the conversation (step 0 is the system prompt and the tool descriptions; "
        "the steps after it are the user messages, agent messages, tool calls and tool results, in order), not a "
        "line number in the trace file"
    )
    message = _policy_message(digest_file="/t/DIGEST.md", judged_by_version=["tokens"])
    assert (
        "(each file holds its messages once, in `response.messages`). Each of those conversations' lines also gives "
        "the judge's verdict on it against the operator's constraints (`policy: compliant`, `policy: no verdict`, "
        "or the findings that count, each by its constraint and step). The digest starts with a table of the "
        "operator's constraints by sentence, counting the conversations where the agent broke each one: the "
        "sentences broken most often are where a rewrite helps most.\n\nEach trace's `reward` labels"
    ) in message
    assert (
        "compare the versions for that. Each trace's `metrics.metadata.policy` entry is the judge's verdict on that "
        "conversation against the operator's constraints: `compliant` (true, false, or null when the judge gave no "
        "verdict) and every finding in full, whether it counts against the conversation or not; a finding's `step` "
        f"is {steps}.\n\n## The operator's policy (1 item)\n"
    ) in message
    assert T.DIGEST_POLICY_NOTE == (
        " `policy:` on a conversation's line is the judge's verdict on it against the operator's constraints "
        "(`compliant`, `no verdict`, or the findings that count, each by its constraint's number and its step; the "
        f"file's `metrics.metadata.policy` holds every finding in full), and a step is {steps}."
    )
    without_digest = _policy_message()
    assert "its Helpfulness. Each trace's `metrics.metadata.policy` entry" in without_digest
    assert "lines also gives" not in without_digest and "by sentence" not in without_digest
    assert "by sentence" not in _message(digest_file="/t/DIGEST.md")  # said only with a policy


# ---- the digest's table of the constraints by sentence -------------------------------------------------------------

YES = "get an explicit yes from the user"
NO_FEE = "Never state a fee, a limit or a timeline that neither a tool result nor this policy gives."
TITLE = "## The operator's constraints: what was broken, by sentence\n\n"
ENDS = (
    " The sentences broken most often come first. A quote is on one line, a long one cut with `...`: each "
    "constraint's exact text is in your task message."
)


def test_digest_sentences_with_the_applied_column():
    rows = [SentenceRow(constraint=1, quote=YES, applied=9, broken=6), SentenceRow(2, NO_FEE, applied=4, broken=0)]
    assert T.digest_sentences(rows, judged=12, applied=True) == (
        f"{TITLE}"
        "Each row is one sentence of the operator's constraints that applied to a conversation, as the judge first "
        "quotes it (its quotes of one sentence at different lengths make one row), counted over the 12 conversations "
        "the judge gave a verdict on: `Broken` is the number of them where the judge found that the agent broke the "
        f"sentence, and `Applied` the number of them the sentence applied to.{ENDS}\n"
        "\n"
        "| Broken | Applied | Constraint | Sentence |\n"
        "|---|---|---|---|\n"
        f"| 6 | 9 | 1 | {YES} |\n"
        f"| 0 | 4 | 2 | {NO_FEE} |"
    )


def test_digest_sentences_without_the_applied_column():
    """A judge that does not list what applied: the broken sentences alone, and no `Applied` column."""
    rows = [SentenceRow(constraint=1, quote=YES, applied=6, broken=6)]
    assert T.digest_sentences(rows, judged=1, applied=False) == (
        f"{TITLE}"
        "Each row is one sentence of the operator's constraints that the agent broke, as the judge first quotes it "
        "(its quotes of one sentence at different lengths make one row), counted over the 1 conversation the judge "
        "gave a verdict on: `Broken` is the number of them where the judge found that the agent broke the "
        f"sentence.{ENDS}\n"
        "\n"
        "| Broken | Constraint | Sentence |\n"
        "|---|---|---|\n"
        f"| 6 | 1 | {YES} |"
    )


def test_digest_sentences_keeps_a_quote_as_it_is_given():
    """The quote is the row's last cell and is never escaped or formatted: a `|` or braces in it move no number."""
    quote = "Quote amounts as the tool returns them | e.g. `{fee}` or {{fee}}"
    text = T.digest_sentences([SentenceRow(constraint=2, quote=quote, applied=1, broken=1)], judged=3, applied=True)
    assert text.endswith(f"\n| 1 | 1 | 2 | {quote} |")


@pytest.mark.parametrize(
    ("left_out", "limit", "note"),
    [
        (1, None, "(1 more sentence is left out, none broken more often than these.)"),
        (4, None, "(4 more sentences are left out, none broken more often than these.)"),
        (
            4,
            2000,
            "(4 more sentences are left out at the digest's limit of 2,000 characters, none broken more often than "
            "these.)",
        ),
    ],
)
def test_digest_sentences_says_how_many_sentences_are_left_out(left_out, limit, note):
    rows = [SentenceRow(constraint=1, quote=YES, applied=9, broken=6)]
    text = T.digest_sentences(rows, judged=12, applied=True, left_out=left_out, digest_limit=limit)
    assert text.endswith(f"\n| 6 | 9 | 1 | {YES} |\n\n{note}")


def test_digest_sentences_with_every_row_left_out_has_no_table():
    text = T.digest_sentences([], judged=12, applied=True, left_out=3, digest_limit=900)
    assert text.startswith(f"{TITLE}Each row is one sentence")
    assert text.endswith(f"{ENDS}\n\n(3 sentences are left out at the digest's limit of 900 characters.)")
    assert "| Broken |" not in text


@pytest.mark.parametrize(
    ("judged", "applied", "sentence"),
    [
        (
            8,
            True,
            "In the 8 conversations the judge gave a verdict on, it quotes no sentence of the operator's constraints "
            "as applying or as broken.",
        ),
        (
            1,
            False,
            "In the 1 conversation the judge gave a verdict on, it quotes no sentence of the operator's constraints "
            "as broken.",
        ),
        (0, False, "The judge gave a verdict on none of the conversations, so no sentence is counted."),
        (0, True, "The judge gave a verdict on none of the conversations, so no sentence is counted."),
    ],
)
def test_digest_sentences_with_no_sentence_says_so_in_the_tables_place(judged, applied, sentence):
    assert T.digest_sentences([], judged=judged, applied=applied) == f"{TITLE}{sentence}"


def _assert_matches_golden(name, text, tmp_path):
    """`text` plus a newline is exactly `golden/reflection_v0/<name>`; on a mismatch, the rendered text is written to
    `tmp_path` to compare with or copy over the golden file."""
    rendered = text + "\n"
    golden = (_GOLDEN / name).read_text(encoding="utf-8")
    if rendered != golden:
        (tmp_path / name).write_text(rendered, encoding="utf-8", newline="\n")
    assert rendered == golden, f"the rendered text differs from {_GOLDEN / name}; it was written to {tmp_path / name}"


def test_system_prompt_matches_golden(tmp_path):
    """The default system prompt as Reflection sends it: the prompt, then the submit instructions."""
    text = reflection_v0.system_prompt("/reflection/work") + reflection_v0.SUBMIT_INSTRUCTIONS
    _assert_matches_golden("system_prompt.txt", text, tmp_path)


def test_task_message_with_limits_matches_golden(tmp_path):
    """The message Reflection would build for `Maximize("Correctness")` with `AtMost("tokens", 4000)`,
    `AtLeast("Correctness", 0.4)` and `success_threshold=None`: two limits, labels ranked among the current version's
    conversations, tokens judged by version, and the digest. The rows are the current version, the baseline, a
    version over a limit, and an ineligible one (unranked, limits unknown, measured means alone)."""
    message = reflection_v0.task_message(
        versions=[
            _row(
                rank=1,
                number=2,
                built_from=0,
                is_current=True,
                changed=["prompt"],
                cells=["0.84 (measured 0.9)", "3,120 (measured 3,050)"],
                meets_limits=True,
                conversations=12,
            ),
            _row(
                rank=2,
                number=0,
                built_from=None,
                is_baseline=True,
                changed=[],
                cells=["0.62 (measured 0.6)", "3,400 (measured 3,380)"],
                meets_limits=True,
                conversations=12,
            ),
            _row(
                rank=3,
                number=1,
                built_from=0,
                changed=["prompt", "tools.search", "other values"],
                cells=["0.71 (measured 0.75)", "4,410 (measured 4,380)"],
                meets_limits=False,
                conversations=11,
            ),
            _row(
                rank=None,
                number=3,
                built_from=2,
                changed=["tools.search"],
                cells=["1", "2,980"],
                meets_limits=None,
                conversations=1,
            ),
        ],
        versions_folder="/reflection/versions",
        goal_metrics=["Correctness", "tokens"],
        limits=["tokens <= 4000", "Correctness >= 0.4"],
        traces_folder="/reflection/traces",
        digest_file="/reflection/traces/DIGEST.md",
        label_metrics=["Correctness"],
        label_ranked=True,
        judged_by_version=["tokens"],
        variables=[
            TextVariable(
                name="prompt",
                value='You are a support agent.\nCite each article as "<title> (id {id})" & quote it exactly.',
                edit_instructions="the agent's system prompt",
                size_cap=2000,
            ),
            TextVariable(name="tools.search", value="Searches the help center.", edit_instructions=None, size_cap=None),
        ],
        work_folder="/reflection/work",
    )
    _assert_matches_golden("task_message_with_limits.txt", message, tmp_path)


def test_task_message_without_limits_matches_golden(tmp_path):
    """No limits, labels from two bounded metrics (not ranked), two metrics judged by version, and no digest, so the
    labels come from the trace files: each the other way from the case with limits. Reflection always writes a
    digest; this case pins the template's text without one."""
    message = reflection_v0.task_message(
        versions=[
            _row(
                rank=1,
                number=1,
                built_from=0,
                is_current=True,
                changed=["prompt"],
                cells=["0.8 (measured 0.83)", "0.74 (measured 0.7)", "2,410 (measured 2,380)", "8.2 (measured 8.4)"],
                meets_limits=None,
                conversations=9,
            ),
            _row(
                rank=2,
                number=0,
                built_from=None,
                is_baseline=True,
                changed=[],
                cells=["0.66 (measured 0.67)", "0.7 (measured 0.72)", "2,950 (measured 3,010)", "9.6 (measured 9.1)"],
                meets_limits=None,
                conversations=9,
            ),
        ],
        versions_folder="/reflection/versions",
        goal_metrics=["Correctness", "Helpfulness", "tokens", "seconds"],
        limits=[],
        traces_folder="/reflection/traces",
        digest_file=None,
        label_metrics=["Correctness", "Helpfulness"],
        label_ranked=False,
        judged_by_version=["tokens", "seconds"],
        variables=[TextVariable(name="prompt", value="Be brief.", edit_instructions=None, size_cap=1500)],
        work_folder="/reflection/work",
    )
    _assert_matches_golden("task_message_without_limits.txt", message, tmp_path)


def test_task_message_with_a_policy_matches_golden(tmp_path):
    """The message Reflection would build in a run with `Maximize("TaskSuccess")` and two `Policy(...)` items, the
    second a policy document of several paragraphs: the policy is those two rules, the operator's part of the system
    prompt and the tunable prompt as the operator wrote it; the objective counts task success on compliant
    conversations only (the message says so, and it alone is each conversation's label), and the compliance rate has
    a floor below the baseline's. Each item must be in the golden file exactly as given."""
    message = reflection_v0.task_message(
        versions=[
            _row(
                rank=1,
                number=1,
                built_from=0,
                is_current=True,
                changed=["prompt"],
                cells=["0.58 (measured 0.62)", "0.81 (measured 0.88)"],
                meets_limits=True,
                conversations=8,
            ),
            _row(
                rank=2,
                number=0,
                built_from=None,
                is_baseline=True,
                changed=[],
                cells=["0.41 (measured 0.38)", "0.72 (measured 0.75)"],
                meets_limits=True,
                conversations=8,
            ),
        ],
        versions_folder="/reflection/versions",
        goal_metrics=["CompliantTaskSuccess", "PolicyEvaluator"],
        limits=["PolicyEvaluator >= 0.7 (baseline 0.75 - 0.05)"],
        traces_folder="/reflection/traces",
        digest_file="/reflection/traces/DIGEST.md",
        label_metrics=["CompliantTaskSuccess"],
        label_ranked=False,
        judged_by_version=[],
        variables=[
            TextVariable(
                name="prompt",
                value="You are a booking agent.\nBe quick: cancel as soon as you are asked.",
                edit_instructions="the agent's system prompt",
                size_cap=2000,
            ),
            TextVariable(name="tools.cancel", value="Cancels a booking.", edit_instructions=None, size_cap=None),
        ],
        work_folder="/reflection/work",
        policy_items=ITEMS,
        policy_origins=ORIGINS,
        objective="Maximize(CompliantTaskSuccess)",
        compliant_metrics={"CompliantTaskSuccess": "TaskSuccess"},
    )
    _assert_matches_golden("task_message_with_policy.txt", message, tmp_path)
    golden = (_GOLDEN / "task_message_with_policy.txt").read_text(encoding="utf-8")
    for number, (origin, item) in enumerate(zip(ORIGINS, ITEMS, strict=True), start=1):
        assert f'\n<constraint number="{number}" origin="{origin}">\n{item}\n</constraint>\n' in golden
