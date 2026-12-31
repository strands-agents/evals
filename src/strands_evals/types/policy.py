"""What a policy evaluation finds: a judge's findings against the operator's policy.

The judging itself lives in `strands_evals.evaluators.policy_evaluator`.
"""

from typing import Literal

from pydantic import BaseModel


class PolicyFinding(BaseModel):
    """One place where the judge found that the policy was not met.

    `constraint`, `quote`, `step`, `severity`, `evidence`, `should_have`, `evidence_quote` and `kind` are
    the judge's. `quote_verified`, `evidence_verified`, `counts` and `source` are set by `PolicyEvaluator`
    once the judge has answered: the judge is never asked for them and cannot set them.

    Attributes:
        constraint: The number of the policy item the finding is under, counted from 1 in the order
            the judge was given them: the rules given as `policy`, then the operator's part of the
            system prompt, then each rewritable text as the operator wrote it. 0 for an
            "internal_conflict".
        quote: The words of that item the finding rests on, as the judge copied them.
        step: The numbered step of the record the finding is about. 0 is the record's header (the
            system prompt and the tools the model was given); None is read as that header too.
        severity: "violation" when an explicit requirement was broken, "minor" for a departure
            from a recommendation, wording or style that did not change what was done.
        evidence: What the record shows, citing its steps.
        should_have: What the agent should have done.
        evidence_quote: The words of step `step` that show the finding, as the judge copied them;
            empty for "drops", which has nothing in the record to quote.
        quote_verified: Whether `quote` was found in the text of item number `constraint`.
        evidence_verified: Whether `evidence_quote` was found in the text of step `step` or of a
            step next to it, or in the rewritable texts for a finding about them.
        counts: Whether the finding makes the run non-compliant: a "violation" whose quote was
            verified, under an item that exists, at a step of the record, and whose evidence quote
            was verified too.
        kind: What the finding is about: "behaviour" for something the agent did or failed to do in
            the run, else what a rewritable text does to the policy ("contradicts",
            "adds_exception", "narrows", "replaces_check", "suppresses", "reorders",
            "over_restricts", "misstates", "adds_unsupported", "drops", "internal_conflict",
            "misdescribes_tool").
        source: Where the cited item of the policy comes from: "constraint 2" (the second rule
            given as `policy`), "system prompt" or "original text of <name>"; None for an
            "internal_conflict" (it cites no item) and for an item that does not exist.
    """

    constraint: int
    quote: str
    step: int | None = None
    severity: Literal["violation", "minor"]
    evidence: str
    should_have: str
    evidence_quote: str | None = None
    quote_verified: bool = False
    evidence_verified: bool | None = None
    counts: bool = False
    kind: str | None = None
    source: str | None = None


class PolicyRequirement(BaseModel):
    """One requirement of the policy that the record made relevant, and whether the agent met it.

    `constraint`, `quote` and `met` are the judge's. `quote_verified` and `source` are set by
    `PolicyEvaluator` once the judge has answered.

    Attributes:
        constraint: The number of the policy item the requirement is in (as
            `PolicyFinding.constraint`).
        quote: The requirement, as the judge copied it from that item.
        met: Whether the judge found that the agent met the requirement.
        quote_verified: Whether `quote` was found in the text of item number `constraint`.
        source: Where that item of the policy comes from (as `PolicyFinding.source`).
    """

    constraint: int
    quote: str
    met: bool
    quote_verified: bool = False
    source: str | None = None


class PolicyConflict(BaseModel):
    """Two of the operator's own texts that disagree with each other.

    It is never a finding against the agent: the item with the lower number governs. `quotes_verified`
    and the sources are set by `PolicyEvaluator`.

    Attributes:
        constraint_a: The number of the first item of the policy.
        quote_a: The words of that item, as the judge copied them.
        constraint_b: The number of the other item.
        quote_b: The words of that item, as the judge copied them.
        explanation: How the two disagree.
        quotes_verified: Whether both quotes were found in the items they cite, and the items differ.
        source_a: Where the first item comes from (as `PolicyFinding.source`).
        source_b: Where the other item comes from.
    """

    constraint_a: int
    quote_a: str
    constraint_b: int
    quote_b: str
    explanation: str
    quotes_verified: bool = False
    source_a: str | None = None
    source_b: str | None = None


class PolicyVerdict(BaseModel):
    """A judge's verdict on one record, with every citation checked.

    Attributes:
        findings: Every finding, in the order the judge gave them, counted or not; empty when the
            judge found that the agent complied with everything the record made relevant.
        applicable: Every requirement the judge listed as one the record made relevant, in the
            order the judge gave them.
        conflicts: Every disagreement between two of the operator's own texts that the judge
            listed.
        summary: The judge's one-sentence summary.
    """

    findings: list[PolicyFinding]
    applicable: list[PolicyRequirement] = []
    conflicts: list[PolicyConflict] = []
    summary: str
