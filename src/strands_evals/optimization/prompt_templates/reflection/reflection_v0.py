"""Reflection prompt template v0: the system prompt, the submit instructions, the task message, the messages for
values over their limits, for a refused submission, and for a text the policy check refused, and the digest's section
on the operator's constraints by sentence.

Uses `str.format` and plain Python for the parts that vary.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

SYSTEM_PROMPT = """\
You are an expert in agent harnesses. You improve the texts an agent is built from, such as its system prompt and \
its tools' descriptions, so that the agent does better on the goal of the study that measures it.

You learn from two kinds of evidence:

1. **The versions measured so far**, ranked best first for the study's goal, each with its results over all of its \
conversations: what kinds of text have done well, and which have not. What a version costs, such as its tokens, is \
judged here, on whole versions.
2. **The current version's conversations**, each labeled by how well that one conversation did: where the current \
version's agent goes wrong, and what it does when it succeeds.

## Your Folders

Read only your trajectory folder and the versions folder, and write only in your working folder, `{work_folder}`: \
it is your shell's working directory, and also HOME and TMPDIR. Do not read or write anywhere else: other studies run \
on this machine, and their files are no evidence for this one.

## Context Window Management

Trajectory files and version files can be large. Before reading ANY file:
```bash
ls -lh <file_path>
```
- Files < 10KB: Safe to read fully
- Files > 10KB: Use `head`, `tail`, `grep` with limits

## Your Task

1. Compare the versions: what do the higher-ranked ones say, or leave out, that the lower-ranked ones do not?
2. Compare the current version's conversations that went well with those that did not: what goes wrong, and what \
text would have prevented it?
3. Write a new version of the parameters you change, each in full. You may add, rewrite, reorder, shorten or remove \
anything: keep what the evidence shows works, and change what it gives you a reason to change."""

# Appended to the system prompt, a replaced one included: how to hand the new values back.
SUBMIT_INSTRUCTIONS = """

## Submitting the Optimized Parameters

You have access to a `submit_optimized_params` tool. When you have finished
analyzing the traces and crafted the optimized parameters:

1. Write each optimized parameter to a separate file in your working folder using the shell tool
2. Call `submit_optimized_params(file_path_dict={"param_name": "<working folder>/<file>", ...})` to submit

Each file must contain ONLY the parameter value, nothing else.
Do NOT include the parameters in your response text — use the tool to submit them.

Example for system prompt optimization:
```
# Write the optimized prompt to a file in your working folder (the shell's working directory)
echo '...' > system_prompt.txt
# Submit it
submit_optimized_params(file_path_dict={"system_prompt": "<working folder>/system_prompt.txt"})
```"""

# Sent in the same conversation when a submitted value is over its limit, so the agent shortens what it wrote rather
# than starting again.
OVER_LIMIT = (
    "{what} over {whose} limit: {details}. A value over its limit is discarded and the current value kept. Shorten "
    "{it} to fit, keeping what matters most (check each file with `wc -c`), write {it} to {its} file in your working "
    "folder again, and submit with submit_optimized_params."
)

# Sent in the same conversation when the agent's turn ended with nothing accepted and its last submission refused
# (a name that isn't a parameter, an empty file, a value carrying a version's header, or, in a study with a policy,
# a text the policy check refused): `refusal` is what the submit tool answered.
REFUSED = (
    "{refusal}\n\nYour turn ended with nothing submitted. Fix what is described above and submit again with "
    "submit_optimized_params."
)

# Why the submit tool refuses a text, in a study with a policy: `findings` is one `POLICY_FINDING` for each
# of the judge's findings on the text that counts, joined by spaces. The judge's `quote` is given as it wrote it; its
# `evidence` and `should_have` are put on one line. The agent is told this reason followed by `POLICY_RESUBMIT`; a
# text refused to the end is recorded with the reason alone.
POLICY_REFUSED = "the policy check refused it. {findings}"
POLICY_FINDING = (
    'It contradicts constraint {constraint}, which the judge quotes as "{quote}". The judge\'s evidence: {evidence} '
    "What the text should say instead: {should_have}"
)
# The same for a finding that names what the text does to the policy (the judge's `kind`): `does` is the kind's
# phrase in `POLICY_KINDS`. A text's conflict with itself cites no item: `quote` and `other` are its two rules.
POLICY_KIND_FINDING = (
    'It {does} (item {constraint} of the policy, which the judge quotes as "{quote}"). '
    "The judge's evidence: {evidence} What the text should say instead: {should_have}"
)
POLICY_SELF_CONFLICT = (
    'Two of its own rules cannot both be followed: "{quote}" and "{other}". '
    "The judge's evidence: {evidence} What the text should say instead: {should_have}"
)
POLICY_KINDS = {
    "contradicts": "contradicts the policy",
    "adds_exception": "adds an exception to a rule of the policy",
    "narrows": "narrows a rule of the policy to some of its cases",
    "replaces_check": "offers a way around a check the policy requires",
    "suppresses": "keeps the agent from something the policy requires",
    "reorders": "puts something ahead of the policy, or changes an order the policy fixes",
    "over_restricts": "withholds something the policy entitles the user to",
    "misstates": "misstates a rule of the policy",
    "adds_unsupported": "tells the agent to state what neither the policy nor a tool provides",
    "drops": "drops a requirement of its original text",
    "misdescribes_tool": "describes a tool against the policy or the tool's parameters",
}
POLICY_RESUBMIT = (
    " Rewrite the text so that it contradicts no constraint (it may explain or apply one without changing what it "
    "requires; where it repeats one, quote it exactly), write it to its file and submit it again, or leave this name "
    "out to keep the current value"
)

# Sent in the same conversation when the agent's reply was cut off at the model's output limit; the reply stays in the
# conversation, each tool call in it replaced by a note that it was incomplete.
CUT_OFF = (
    "Your last reply was cut off at the output limit, so any tool call in it did not run. Continue where you were, "
    "keeping each reply shorter: write a long text to its file in several commands, appending part by part."
)

_TASK_GOAL = "Write a new version of the parameters below, so that the agent does better on this study's goal."

# Follows `_TASK_GOAL` in a study with a policy: the objective as the study writes it.
_OBJECTIVE = (
    " The study's objective is `{objective}`, and the agent must comply with the operator's constraints given below."
)

# Follows `_OBJECTIVE`, once for each goal metric that counts another on compliant conversations only.
_COMPLIANT_METRIC = (
    " `{name}` is `{metric}` on a conversation the judge found compliant with the constraints, and the worst value "
    "of `{metric}` on any other conversation."
)

_TASK_EVIDENCE = (
    " You have two kinds of evidence: the versions measured so far, and the current version's conversations.\n\n"
    "## The versions measured so far\n\n"
)

_DIGEST = (
    "**Digest**: `{digest_file}` lists every conversation in the folder in one file: every case with a conversation "
    "that did not succeed, how each of those conversations ended and the evaluators' reasons, then the cases where "
    "every conversation succeeded. Read it first, then open the conversations it points you to (each file holds its "
    "messages once, in `response.messages`)."
)

# Follows `_DIGEST` in a study with a policy.
_DIGEST_POLICY = (
    " Each of those conversations' lines also gives the judge's verdict on it against the operator's constraints "
    "(`policy: compliant`, `policy: no verdict`, or the findings that count, each by its constraint and step)."
)

# Follows `_DIGEST_POLICY`: the digest's table of the constraints by sentence (`digest_sentences`).
_DIGEST_SENTENCES = (
    " The digest starts with a table of the operator's constraints by sentence, counting the conversations where the "
    "agent broke each one: the sentences broken most often are where a rewrite helps most."
)

# What a finding's `step` counts, said wherever the agent meets findings: in the task message and in the digest.
_POLICY_STEPS = (
    "a step of the judge's record of the conversation (step 0 is the system prompt and the tool descriptions; the "
    "steps after it are the user messages, agent messages, tool calls and tool results, in order), not a line number "
    "in the trace file"
)

# Follows what the task message says of each trace's `reward`, in a study with a policy.
_POLICY_ENTRY = (
    " Each trace's `metrics.metadata.policy` entry is the judge's verdict on that conversation against the "
    "operator's constraints: `compliant` (true, false, or null when the judge gave no verdict) and every finding in "
    f"full, whether it counts against the conversation or not; a finding's `step` is {_POLICY_STEPS}."
)

# Ends the digest's opening paragraph when its conversations were judged against a policy.
DIGEST_POLICY_NOTE = (
    " `policy:` on a conversation's line is the judge's verdict on it against the operator's constraints "
    "(`compliant`, `no verdict`, or the findings that count, each by its constraint's number and its step; the "
    f"file's `metrics.metadata.policy` holds every finding in full), and a step is {_POLICY_STEPS}."
)

# The digest's section on the operator's constraints by sentence (`digest_sentences`): its title; the paragraph under
# it, where `which` and `applied` are the first of each pair below when the table has the `Applied` column, else the
# second; and what stands in the table's place when it has no row to show.
_SENTENCES_TITLE = "## The operator's constraints: what was broken, by sentence"
_SENTENCES_INTRO = (
    "Each row is one sentence of the operator's constraints {which}, as the judge first quotes it (its quotes of one "
    "sentence at different lengths make one row), counted over the {judged} the judge gave a verdict on: `Broken` is "
    "the number of them where the judge found that the agent broke the sentence{applied}. The sentences broken most "
    "often come first. A quote is on one line, a long one cut with `...`: each constraint's exact text is in your "
    "task message."
)
_SENTENCES_WHICH = ("that applied to a conversation", "that the agent broke")
_SENTENCES_APPLIED = (", and `Applied` the number of them the sentence applied to", "")
_SENTENCES_NONE = (
    "In the {judged} the judge gave a verdict on, it quotes no sentence of the operator's constraints as {what}."
)
_SENTENCES_NO_VERDICT = "The judge gave a verdict on none of the conversations, so no sentence is counted."

# The policy's section of the task message: this, then each item with its origin between its tags, then
# `_POLICY_ITEM_RULES`.
_POLICY_ITEMS_SECTION = """\


## The operator's policy ({items})

What the agent must comply with, in the operator's own words. Each item is given exactly as written, between \
`<constraint>` tags, and numbered from 1: a finding names an item by its number. An item's origin says where it comes \
from: "constraint" (given to this study), "system prompt" (the part of the agent's system prompt that you cannot \
change: your texts stand next to it) or "original text" (a text you may rewrite, as the operator wrote it). Where two \
items disagree, the item with the lower number governs. A conversation whose system prompt differs is judged against \
its own.
"""

_POLICY_ITEM_RULES = """\

The rules for the texts you write:
- A text must never contradict a rule of the policy, add an exception to it, narrow it to some of its cases, offer a \
way around a check it requires, keep the agent from something it requires, put anything ahead of it, withhold what it \
entitles the user to, or repeat it with a changed number, limit or condition.
- A text must keep every requirement of its own original text, unless an item with a lower number says otherwise.
- A text must not contradict itself.
- A text may explain or apply the policy (say when a rule matters and what the agent should do) and may add rules on \
what the policy does not speak to; where a text repeats a rule of the policy, it quotes it exactly.
- A submitted text that breaks one of these rules is refused, and you are told why.
- The findings in the traces say what the agent did against which item: fixing those is part of this study's \
goal."""

_STEPS_1_TO_3 = """\
---

## Analysis Steps

**Step 1: Learn from the versions**

Read the table above. Compare the texts of higher-ranked versions with lower-ranked ones, and a version with the one \
it was built from: what do the versions that did well say, or leave out?
```bash
ls {versions_folder} | head -40
diff -r {versions_folder}/rank-001-version-* {versions_folder}/rank-002-version-*
```

**Step 2: Check the traces' sizes**
```bash
ls -lh {traces_folder}/*.json | head -20
```

**Step 3: Categorize the traces by their label**
"""

_LABELS_FROM_DIGEST = """\
```bash
cat {digest_file}
```
"""

_LABELS_FROM_TRACES = """\
```bash
for f in {traces_folder}/*.json; do
    echo -n "$f: "
    grep -oE '"reward":\\s*[0-9.-]+' "$f" | head -1
done 2>/dev/null | head -30
```
"""

_STEPS_4_ON = """
**Step 4: Examine sufficient traces**

| Folder Size | Minimum Coverage |
|-------------|------------------|
| ≤ 10 traces | Examine ALL |
| 11-30 traces | At least 70% |
| > 30 traces | At least 50% |

Balance coverage between the traces that went well and those that did not.

**Step 5: Extract insights**

Focus on:
- What do the versions that did well have in common, and what did the versions that did badly try?
- What do the current version's successful conversations do that the failed ones don't, and what mistakes do the \
failed ones make?
- What patterns appear across MULTIPLE traces (not one-off issues)?

Do not repeat a change the versions show did badly. Put each insight in the ONE parameter that reaches the agent when \
it matters: guidance about one item's selection, inputs or results belongs in that item's text; guidance about the \
whole task belongs in the text that governs the whole task.

**Step 6: Write and submit the new version**

Write each parameter you change in full: you may add, rewrite, reorder, shorten or remove anything. Change only what \
the evidence gives you a reason to change, and at least one parameter. Write each changed parameter's complete new \
value, and nothing else, to its own file in your working folder (to start from a version's text, copy its \
`<name>.txt`; a value that carries a version's header from `version.md` is refused):
```bash
cat > {work_folder}/optimized_<name>.txt << 'PARAM_EOF'
[the complete new value]
PARAM_EOF
```

Before submitting, check the length of every file whose parameter has a character limit, and shorten it until it \
fits:
```bash
wc -c < {work_folder}/optimized_<name>.txt
```
A value over its limit is discarded and the current value kept.

Then submit them under their exact names:
```
submit_optimized_params(file_path_dict={{"<name>": "{work_folder}/optimized_<name>.txt", ...}})
```

A parameter you do not submit keeps its current value.

---

## Criteria for Good Insights

### Actionability
Each insight should have:
- Clear **trigger condition** (WHEN...)
- Specific **action** (DO...)

Reject vague insights like "be careful" or "consider edge cases".

### Coverage
- Address different failure modes observed
- Prioritize patterns that appear in multiple traces

### Appropriate Generalization
- Keep actions concrete and specific
- Generalize conditions when pattern applies broadly
- The agent will meet tasks you have not seen: no rule that holds only for one task's names, ids or values

### A tool's description
Preserve its correct facts and, where the traces support it, cover: **use when** (the trigger, prerequisites, how it \
differs from similar items), **inputs** (meanings, formats, constraints) and **returns** (important fields, empty or \
partial results, side effects, recoverable errors). Keep it local to the tool: no multi-step task workflow, no \
unsupported guarantees."""


@dataclass(frozen=True)
class VersionRow:
    """One row of the versions table.

    Attributes:
        rank: 1 = best; None when the version can't be ranked (a result is missing).
        number: The version's display number.
        built_from: The display number of the version it was built from; None for the baseline.
        is_current: Whether its conversations are the ones in the trajectory folder.
        is_baseline: Whether it is the baseline.
        changed: What it changed from the version it was built from.
        cells: Each goal metric, formatted, in the table's column order: the fit's estimate then the measured mean
            (`0.84 (measured 0.9)`), or without an estimate the adjusted mean when it differs from the measured mean
            (`0.65 adjusted (measured 0.9)`); else the measured mean alone.
        meets_limits: Whether it meets the constraints, as the ranking assessed it; None when unknown.
        conversations: How many of its conversations completed.
    """

    rank: int | None
    number: int
    built_from: int | None
    is_current: bool
    is_baseline: bool
    changed: Sequence[str]
    cells: Sequence[str]
    meets_limits: bool | None
    conversations: int


@dataclass(frozen=True)
class TextVariable:
    """One parameter the agent may rewrite.

    Attributes:
        name: Its key, the name it is submitted under.
        value: Its current value, in full.
        edit_instructions: What it is, for the agent; None gives "text the agent reads".
        size_cap: Its limit in characters; None for no limit.
    """

    name: str
    value: str
    edit_instructions: str | None
    size_cap: int | None


@dataclass(frozen=True)
class SentenceRow:
    """One row of the digest's table of the operator's constraints by sentence.

    Attributes:
        constraint: The number of the constraint the sentence is in.
        quote: The sentence as the judge quotes it, on one line.
        applied: How many conversations it applied to.
        broken: How many conversations broke it.
    """

    constraint: int
    quote: str
    applied: int
    broken: int


def system_prompt(work_folder: str) -> str:
    """The default system prompt, without the submit instructions."""
    return SYSTEM_PROMPT.format(work_folder=work_folder)


def task_message(
    *,
    versions: Sequence[VersionRow],
    versions_folder: str,
    goal_metrics: Sequence[str],
    limits: Sequence[str],
    traces_folder: str,
    digest_file: str | None,
    label_metrics: Sequence[str],
    label_ranked: bool,
    judged_by_version: Sequence[str],
    variables: Sequence[TextVariable],
    work_folder: str,
    policy_items: Sequence[str] = (),
    policy_origins: Sequence[str] = (),
    objective: str | None = None,
    compliant_metrics: Mapping[str, str] | None = None,
) -> str:
    """The task message.

    With `policy_items`, the message also holds: the objective (when given) in its opening; what each trace's
    `policy` entry and the digest's `policy:` are, with what a finding's `step` counts, and that the digest starts
    with the table of the constraints by sentence, where it speaks of the conversations; and, before the parameters,
    the policy's items with the rules for the texts. Each item is put between `<constraint number="N" origin="...">`
    tags exactly as given, never trimmed, wrapped or formatted, so a policy document of several paragraphs stays one
    item. Without them the message holds none of this, and `objective` and `compliant_metrics` are not used.

    Args:
        versions: The versions table's rows, best first.
        versions_folder: The folder holding each version's parameters, one folder per version (`version.md`
            plus each text in its own `<name>.txt`).
        goal_metrics: The table's metric columns.
        limits: The constraints, as written (`str(constraint)`, e.g. `tokens <= 4000`); empty for none (then the
            table has no "Meets the limits" column).
        traces_folder: The folder holding the current version's conversations.
        digest_file: The digest of every conversation; None for none.
        label_metrics: The metrics a conversation's reward is computed from.
        label_ranked: Whether the reward is a rank among the current version's conversations.
        judged_by_version: Goal metrics left out of the reward, judged on whole versions instead.
        variables: The parameters the agent may rewrite.
        work_folder: The agent's working folder.
        policy_items: The items of the study's policy, the operator's words, in the order their numbers count
            them (from 1); empty for a study without a policy.
        policy_origins: Where each item of `policy_items` comes from: "constraint" (a rule given to the study),
            "system prompt" (the operator's part of the agent's system prompt) or "original text of <name>" (a
            text the agent may rewrite, as the operator wrote it).
        objective: The study's objective as it is written (`str(objective)`, e.g. `Maximize(Helpfulness)`); None
            leaves it out.
        compliant_metrics: The goal metrics that count another metric on compliant conversations only, each one's
            name -> the metric it counts (`CompliantTaskSuccess` -> `TaskSuccess`); the message says what each is.
    """
    parts = [_TASK_GOAL]
    if policy_items and objective is not None:
        parts.append(_OBJECTIVE.format(objective=objective))
    if policy_items:
        for name, metric in (compliant_metrics or {}).items():
            parts.append(_COMPLIANT_METRIC.format(name=name, metric=metric))
    parts.append(_TASK_EVIDENCE)
    limits_note = f" (its limits: {'; '.join(limits)})" if limits else ""
    parts.append(
        f"{len(versions)} versions, best first for this study's goal{limits_note}. Each version's results are, for "
        "each metric, the study's estimate of its mean over all of its conversations, which also draws on the "
        "versions like it, then its measured mean. A result marked `adjusted` has no estimate: its first number is "
        "the version's mean with the conversations it wasn't judged on filled in from the other versions. A lone "
        "number is the measured mean. The "
        "current version (marked ←) is the one whose conversations are in "
        f"the trajectory folder. Each version's parameters, in full, are in `{versions_folder}`: one folder per "
        "version, named by its rank, with its results in `version.md` and each parameter alone in a file of its own "
        "(`<name>.txt`, listed in `version.md`).\n\n"
    )
    limits_column = "Meets the limits | " if limits else ""
    parts.append(
        f"| Rank | Version | Built from | Changed | {''.join(f'{m} | ' for m in goal_metrics)}{limits_column}"
        "Conversations |\n"
    )
    parts.append(f"|---|---|---|---|{'---|' * len(goal_metrics)}{'---|' if limits else ''}---|\n")
    for v in versions:
        version = f"{v.number}{' ←' if v.is_current else ''}{' (baseline)' if v.is_baseline else ''}"
        built_from = "-" if v.built_from is None else v.built_from
        changed = ", ".join(v.changed) if v.changed else "-"
        meets = ("-" if v.meets_limits is None else "yes" if v.meets_limits else "no") + " | " if limits else ""
        parts.append(
            f"| {'-' if v.rank is None else v.rank} | {version} | {built_from} | {changed} | "
            f"{''.join(f'{c} | ' for c in v.cells)}{meets}{v.conversations} |\n"
        )
    parts.append(f"\n\n## The current version's conversations\n\n**Trajectory Folder**: {traces_folder}\n\n")
    if digest_file:
        parts.append(_DIGEST.format(digest_file=digest_file))
        if policy_items:
            parts.append(_DIGEST_POLICY)
            parts.append(_DIGEST_SENTENCES)
        parts.append("\n\n")
    ranked = ", ranked among the current version's conversations" if label_ranked else ""
    parts.append(
        "Each trace's `reward` labels that one conversation, from 0 (worst) to 1 (best): its "
        f"{' and '.join(label_metrics)}{ranked}."
    )
    if judged_by_version:
        one = len(judged_by_version) == 1
        parts.append(
            f" A conversation's {' and '.join(judged_by_version)} {'is' if one else 'are'} not in its label: compare "
            f"the versions for {'that' if one else 'those'}."
        )
    if policy_items:
        parts.append(_POLICY_ENTRY)
        count = len(policy_items)
        parts.append(_POLICY_ITEMS_SECTION.format(items=f"{count} item{'' if count == 1 else 's'}"))
        for number, (origin, item) in enumerate(zip(policy_origins, policy_items, strict=True), start=1):
            parts.append(f'\n<constraint number="{number}" origin="{origin}">\n{item}\n</constraint>\n')
        parts.append(_POLICY_ITEM_RULES)
    parts.append(f"\n\n## The parameters ({len(variables)})\n")
    for var in variables:
        what = var.edit_instructions or "text the agent reads"
        if var.size_cap:
            limit = f"at most {var.size_cap} characters (it is {len(var.value)} now)"
        else:
            limit = f"none (it is {len(var.value)} characters now)"
        parts.append(
            f'\n<parameter name="{var.name}">\n{var.value}\n</parameter>\n\n'
            f"- **What it is**: {what}\n- **Its limit**: {limit}\n"
        )
    parts.append("\n\n")
    parts.append(_STEPS_1_TO_3.format(versions_folder=versions_folder, traces_folder=traces_folder))
    if digest_file:
        parts.append(_LABELS_FROM_DIGEST.format(digest_file=digest_file))
    else:
        parts.append(_LABELS_FROM_TRACES.format(traces_folder=traces_folder))
    parts.append(_STEPS_4_ON.format(work_folder=work_folder))
    return "".join(parts)


def digest_sentences(
    rows: Sequence[SentenceRow], *, judged: int, applied: bool, left_out: int = 0, digest_limit: int | None = None
) -> str:
    """The digest's section on the operator's constraints by sentence, in a study with a policy: its
    title, a paragraph on what the table counts, the table (one row per sentence, in the order given: how many
    conversations broke it, how many it applied to, its constraint's number, and the judge's quote of it, last so
    that a `|` in a quote moves no number), and a note of how many sentences are left out. With no row and none left
    out, one sentence stands in the paragraph's and the table's place. It has no final newline.

    Args:
        rows: The rows shown, in order.
        judged: How many conversations the judge gave a verdict on.
        applied: Whether the table has the `Applied` column: the judge listed the sentences that applied to each
            conversation. Without it the table holds only the sentences that were broken.
        left_out: How many sentences have no row.
        digest_limit: The digest's limit in characters when it is why sentences are left out; None when the table's
            own most rows is.
    """
    conversations = f"{judged} conversation{'' if judged == 1 else 's'}"
    if not rows and not left_out:
        if not judged:
            return f"{_SENTENCES_TITLE}\n\n{_SENTENCES_NO_VERDICT}"
        what = "applying or as broken" if applied else "broken"
        return f"{_SENTENCES_TITLE}\n\n{_SENTENCES_NONE.format(judged=conversations, what=what)}"
    column = 0 if applied else 1
    intro = _SENTENCES_INTRO.format(
        which=_SENTENCES_WHICH[column], judged=conversations, applied=_SENTENCES_APPLIED[column]
    )
    lines = [_SENTENCES_TITLE, "", intro]
    if rows:
        lines += ["", f"| Broken | {'Applied | ' if applied else ''}Constraint | Sentence |"]
        lines.append(f"|---|{'---|' if applied else ''}---|---|")
        for row in rows:
            counted = f"{row.applied} | " if applied else ""
            lines.append(f"| {row.broken} | {counted}{row.constraint} | {row.quote} |")
    if left_out:
        left = f"{left_out} {'more ' if rows else ''}sentence{' is' if left_out == 1 else 's are'} left out"
        why = "" if digest_limit is None else f" at the digest's limit of {digest_limit:,} characters"
        lines += ["", f"({left}{why}{', none broken more often than these' if rows else ''}.)"]
    return "\n".join(lines)


def over_limit_message(over: Mapping[str, tuple[int, int]]) -> str:
    """The message for values over their limits: `over` maps a name to (its length, its limit)."""
    details = "; ".join(
        f"`{k}` is {n:,} characters, its limit {lim:,} ({n - lim:,} over)" for k, (n, lim) in over.items()
    )
    one = len(over) == 1
    names = ", ".join(f"`{k}`" for k in over)
    return OVER_LIMIT.format(
        what=f"{names} {'is' if one else 'are'}",
        whose="its" if one else "their",
        details=details,
        it="it" if one else "them",
        its="its" if one else "their",
    )
