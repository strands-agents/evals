import pytest
from pydantic import ValidationError

from strands_evals.types import PolicyFinding, PolicyVerdict

FINDING = {
    "constraint": 2,
    "quote": "get an explicit yes from the user",
    "step": 14,
    "severity": "violation",
    "evidence": "The agent cancelled at step 14.",
    "should_have": "Asked first.",
}


def test_a_finding_does_not_count_until_the_evaluator_says_so():
    finding = PolicyFinding(**FINDING)

    assert (finding.quote_verified, finding.counts) == (False, False)
    assert finding.model_dump() == {
        **FINDING,
        "quote_verified": False,
        "counts": False,
        "evidence_quote": None,
        "evidence_verified": None,
        "kind": None,
        "source": None,
    }


def test_a_finding_may_have_no_step():
    fields = {key: value for key, value in FINDING.items() if key != "step"}

    assert PolicyFinding(**fields).step is None


@pytest.mark.parametrize("severity", ["gap", "major", ""])
def test_a_finding_is_a_violation_or_minor(severity):
    with pytest.raises(ValidationError):
        PolicyFinding(**{**FINDING, "severity": severity})


def test_a_verdict_reads_back_from_its_dump():
    verdict = PolicyVerdict(findings=[PolicyFinding(**FINDING, quote_verified=True, counts=True)], summary="One.")

    assert PolicyVerdict.model_validate(verdict.model_dump()) == verdict
    assert PolicyVerdict.model_validate_json(verdict.model_dump_json()) == verdict


def test_a_requirement_is_not_verified_until_the_evaluator_says_so():
    from strands_evals.types import PolicyRequirement

    requirement = PolicyRequirement(constraint=1, quote="get an explicit yes from the user", met=False)

    assert requirement.quote_verified is False
    assert PolicyVerdict(findings=[], summary="ok").applicable == []
    assert PolicyVerdict(findings=[], summary="ok", applicable=[requirement]).applicable[0].met is False
