"""A `PolicyEvaluator` under the optimizer: what it is told of each candidate, and its metric among the goals. The
judge is replaced by one that finds every run compliant: no model is called."""

import pytest

from strands_evals.evaluators import PolicyEvaluator
from strands_evals.evaluators.policy_evaluator import TUNABLE_TEXTS_KEY
from strands_evals.optimization import (
    AtLeast,
    Block,
    Budget,
    Joint,
    Maximize,
    OneOf,
    Optimizer,
    Search,
    TextValue,
    compliant,
    tunable,
)
from strands_evals.optimization.scoring.policy import POLICY_METRIC
from strands_evals.types.evaluation import EvaluationOutput
from tests.strands_evals.optimization.test_optimizer import (
    Scripted,
    Temperature,
    _experiment,
    _optimizer,
    _temperature_rollout,
    create_agent,
)

pytestmark = pytest.mark.filterwarnings("ignore:the event loop's default executor:UserWarning")

RULES = ["Never answer at a temperature of 1.0 or more.", "Always answer the question that was asked."]
EVALUATOR = "PolicyEvaluator"  # a `PolicyEvaluator`'s name; goals may write it as `POLICY_METRIC`


def _scripted_optimizer(tmp_path, *updates, **kwargs):
    """A scripted search over `temperature` (the rollout's output and its score)."""
    kwargs.setdefault("objective", Maximize("Temperature"))
    kwargs.setdefault("budget", Budget(max_iterations=2))
    proposer = Scripted(*updates)
    optimizer = _optimizer(
        _experiment(evaluators=kwargs.pop("evaluators", [Temperature()])),
        rollout_fn=_temperature_rollout,
        search=Search([Block(proposer, "temperature"), Block(Scripted(), "manager")], schedule=Joint()),
        max_workers=64,
        proposals_per_iteration=1,
        base_dir=tmp_path,
        **kwargs,
    )
    return optimizer, proposer


def _resumed(run_dir, **kwargs):
    kwargs.setdefault("objective", Maximize("Temperature"))
    return Optimizer.resume(
        run_dir,
        experiment=_experiment(evaluators=kwargs.pop("evaluators", [Temperature()])),
        factory=create_agent,
        rollout_fn=_temperature_rollout,
        search=Search([Block(Scripted(), "temperature"), Block(Scripted(), "manager")], schedule=Joint()),
        **kwargs,
    )


@pytest.fixture
def told(monkeypatch):
    """A policy judge that finds every run compliant, and the tunable texts it was told with each run."""
    seen: list[dict] = []

    async def evaluate_async(self, evaluation_case):
        seen.append(evaluation_case.metadata[TUNABLE_TEXTS_KEY])
        return [EvaluationOutput(score=1.0, test_pass=True, reason="ok", label="compliant", metadata={"findings": []})]

    monkeypatch.setattr(PolicyEvaluator, "evaluate_async", evaluate_async)
    return seen


def test_the_evaluators_are_given_each_candidates_tunable_texts(tmp_path, told):
    @tunable(prompt=TextValue(default="be helpful"), temperature=OneOf(0.0, 0.5))
    def agent(prompt, temperature):
        return (prompt, temperature)

    async def rollout(agent_factory, case):
        return str(agent_factory()[1])

    Optimizer(
        _experiment(evaluators=[Temperature(), PolicyEvaluator()]),
        agent,
        rollout_fn=rollout,
        objective=Maximize("Temperature"),
        search=Search(
            [Block(Scripted({"prompt": "be brief"}), "prompt"), Block(Scripted(), "temperature")], schedule=Joint()
        ),
        budget=Budget(max_iterations=1),
        proposals_per_iteration=1,
        max_workers=64,
        base_dir=tmp_path,
    ).run()

    # Each tunable text as the candidate has it and as the baseline has it (the operator's); numbers are no texts.
    assert {"prompt": {"current": "be helpful", "original": "be helpful"}} in told
    assert {"prompt": {"current": "be brief", "original": "be helpful"}} in told
    assert all(set(texts) == {"prompt"} for texts in told)


def test_a_policy_evaluator_of_the_experiment_is_a_metric_like_any_other(tmp_path, told):
    """A `PolicyEvaluator` among the evaluators: the goals are the user's (here a bound on its metric and the
    objective on compliant runs), the judge is told the tunable texts, and the run resumes to the same result."""
    goals = {"objective": Maximize(compliant("Temperature")), "constraints": [AtLeast(POLICY_METRIC, 0.5)]}
    optimizer, _ = _scripted_optimizer(
        tmp_path, {"temperature": 0.5}, evaluators=[Temperature(), PolicyEvaluator(RULES)], **goals
    )
    assert str(optimizer._criteria.objective) == "Maximize(CompliantTemperature)"
    assert [str(c) for c in optimizer._criteria.constraints] == [f"{EVALUATOR} >= 0.5"]  # no floor is added
    first = optimizer.run()
    assert first.best.values["temperature"] == 0.5
    assert told and all(isinstance(texts, dict) for texts in told)  # the judge knows what may be rewritten
    again = _resumed(first.run_dir, evaluators=[Temperature(), PolicyEvaluator(RULES)], **goals)
    assert again.run().best.id == first.best.id
