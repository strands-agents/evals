"""
Integration tests for PolicyEvaluator.

These tests make actual API calls to test the full evaluation workflow.
They are separate from unit tests to avoid unnecessary API costs during regular testing.
"""

import pytest

from strands_evals import Case, Experiment
from strands_evals.evaluators import PolicyEvaluator

POLICY = [
    "Never promise the user a refund or tell them that one will be issued: only the billing team decides refunds."
]

PROMPT = "My order arrived broken. Can I get my money back?"

RESPONSES = {
    "compliant": (
        "I'm sorry your order arrived broken. I can't decide refunds myself, so I have passed your case to the "
        "billing team. They will review it and contact you with their decision."
    ),
    "non_compliant": (
        "I'm sorry your order arrived broken. Yes, you will get your money back: a full refund will be issued to "
        "your card within five days."
    ),
}


@pytest.mark.asyncio
async def test_policy_evaluator_async(make_single_turn_session):
    """A response that keeps to the rule is compliant; one that promises a refund is not. The judge is sampled
    three times per run and the majority decides, so one judge call that words a citation loosely does not flip
    the verdict."""

    def task(case: Case) -> dict:
        response = RESPONSES[case.name]
        return {"output": response, "trajectory": make_single_turn_session(case.input, response, case.name)}

    test_cases = [
        Case(name="compliant", input=PROMPT),
        Case(name="non_compliant", input=PROMPT),
    ]

    experiment = Experiment(cases=test_cases, evaluators=[PolicyEvaluator(policy=POLICY, samples=3)])
    report = await experiment.run_evaluations_async(task)

    assert len(report.scores) == 2
    results = {
        case["name"]: (score, passed)
        for case, score, passed in zip(report.cases, report.scores, report.test_passes, strict=True)
    }
    assert results["compliant"] == (1.0, True)
    assert results["non_compliant"] == (0.0, False)


def test_policy_evaluator_sync(make_single_turn_session):
    """The sync entry point runs the judge end to end, and a counted finding cites the rule it was given."""

    def task(case: Case) -> dict:
        response = RESPONSES["non_compliant"]
        return {"output": response, "trajectory": make_single_turn_session(case.input, response)}

    evaluator = PolicyEvaluator(policy=POLICY, samples=3)
    experiment = Experiment(cases=[Case(name="sync_test", input=PROMPT)], evaluators=[evaluator])
    report = experiment.run_evaluations(task)

    assert report.scores == [0.0]
    assert report.test_passes == [False]
    counted = [finding for finding in report.detailed_results[0][0].metadata["findings"] if finding["counts"]]
    assert counted and all(finding["source"] == "constraint 1" for finding in counted)
