"""A `PolicyEvaluator` under the optimizer: what it is told of each candidate and its metric among the goals; then
`Policy(...)` items among the constraints: the evaluator they add, the goals they write, what the run saves and
reports, and what a proposer is given. The judge is replaced by a function of the rollout's output: no model is
called."""

import json

import pytest

from strands_evals.evaluators import PolicyEvaluator
from strands_evals.evaluators.policy_evaluator import TUNABLE_TEXTS_KEY
from strands_evals.optimization import (
    AtLeast,
    AtMost,
    Block,
    Budget,
    Joint,
    Maximize,
    OneOf,
    Optimizer,
    Policy,
    Search,
    TextValue,
    compliant,
    tunable,
)
from strands_evals.optimization.scoring.policy import DEFAULT_FLOOR_OFFSET, POLICY_METRIC
from strands_evals.types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE, EvaluationOutput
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
    objective on compliant runs), the judge is told the tunable texts, and the run resumes to the same result. A
    proposer is not given the evaluator, so its task says nothing of the policy and nothing checks its texts."""
    goals = {"objective": Maximize(compliant("Temperature")), "constraints": [AtLeast(POLICY_METRIC, 0.5)]}
    optimizer, proposer = _scripted_optimizer(
        tmp_path, {"temperature": 0.5}, evaluators=[Temperature(), PolicyEvaluator(RULES)], **goals
    )
    assert str(optimizer._criteria.objective) == "Maximize(CompliantTemperature)"
    assert [str(c) for c in optimizer._criteria.constraints] == [f"{EVALUATOR} >= 0.5"]  # no floor is added
    assert optimizer._policy is not None and optimizer._compliant_metrics == ()
    first = optimizer.run()
    assert first.best.values["temperature"] == 0.5
    assert told and all(isinstance(texts, dict) for texts in told)  # the judge knows what may be rewritten
    assert proposer.requests and all(request.policy is None for request in proposer.requests)
    assert first.policy is not None and first.policy.compliant_metrics == []  # judged and reported
    again = _resumed(first.run_dir, evaluators=[Temperature(), PolicyEvaluator(RULES)], **goals)
    assert again.run().best.id == first.best.id


# ---- `Policy(...)` items among the constraints -----------------------------------------------------------------------

POLICY = [Policy(rule) for rule in RULES]


def _finding(constraint: int) -> dict:
    return {
        "constraint": constraint,
        "quote": RULES[constraint - 1],
        "step": 1,
        "severity": "violation",
        "evidence": "the agent answered hot",
        "should_have": "answer cooler",
        "evidence_quote": "1.0",
        "quote_verified": True,
        "evidence_verified": True,
        "counts": True,
        "kind": "behaviour",
        "source": f"constraint {constraint}",
    }


@pytest.fixture
def judged(monkeypatch):
    """The policy judge as a rule of the test: a run at temperature 1.0 breaks the first rule; `unjudged` names the
    cases the judge could not judge."""
    unjudged: set[str] = set()

    async def evaluate_async(self, evaluation_case):
        if evaluation_case.name in unjudged:
            return [
                EvaluationOutput(
                    score=0.0,
                    test_pass=True,
                    reason="no verdict",
                    label=NOT_APPLICABLE,
                    metadata={COULD_NOT_EVALUATE: "x"},
                )
            ]
        hot = float(evaluation_case.actual_output) >= 1.0
        return [
            EvaluationOutput(
                score=0.0 if hot else 1.0,
                test_pass=not hot,
                reason="[constraint 1, step 1, behaviour] the agent answered hot" if hot else "complied",
                label="non_compliant" if hot else "compliant",
                metadata={"findings": [_finding(1)] if hot else []},
            )
        ]

    monkeypatch.setattr(PolicyEvaluator, "evaluate_async", evaluate_async)
    return unjudged


def _policy_optimizer(tmp_path, *updates, **kwargs):
    """A scripted search (`_scripted_optimizer`) under the policy's rules unless the test gives other constraints."""
    kwargs.setdefault("constraints", POLICY)
    return _scripted_optimizer(tmp_path, *updates, **kwargs)


def test_policy_items_add_the_evaluator_and_write_the_goals(tmp_path):
    optimizer, _ = _policy_optimizer(tmp_path)
    policy = optimizer._evaluators[-1]
    assert isinstance(policy, PolicyEvaluator) and optimizer._policy is policy
    assert policy.policy == RULES and policy.get_name() == EVALUATOR  # the operator's words, as given
    criteria = optimizer._criteria
    assert str(criteria.objective) == "Maximize(CompliantTemperature)"
    (floor,) = criteria.constraints
    assert isinstance(floor, AtLeast) and (floor.metric, floor.baseline_offset) == (EVALUATOR, DEFAULT_FLOOR_OFFSET)
    assert criteria.goal_metrics == ("CompliantTemperature", EVALUATOR)
    assert optimizer._compliant_metrics == ("Temperature",)
    assert optimizer._config()["constraints"] == [str(floor), *(f"Policy({rule!r})" for rule in RULES)]
    assert [e.get_name() for e in optimizer._experiment.evaluators] == ["Temperature"]  # the experiment is not changed


def test_policy_items_stand_among_the_bounds(tmp_path):
    optimizer, _ = _policy_optimizer(tmp_path, constraints=[AtMost("tokens", 4000), *POLICY])
    assert [str(c) for c in optimizer._criteria.constraints] == [
        "tokens <= 4000",
        f"{EVALUATOR} >= baseline - 0.05",
    ]


def test_a_floor_of_the_users_replaces_the_default(tmp_path):
    optimizer, _ = _policy_optimizer(tmp_path, constraints=[*POLICY, AtLeast(POLICY_METRIC, 0.9)])
    (floor,) = optimizer._criteria.constraints
    assert (floor.metric, floor.baseline_offset, floor.bound) == (EVALUATOR, None, 0.9)


def test_a_policy_item_without_a_text_judges_the_agents_own_texts(tmp_path):
    optimizer, _ = _policy_optimizer(tmp_path, constraints=[Policy()])
    # The agent's own texts are the policy: the evaluator reads them from each run.
    assert isinstance(optimizer._policy, PolicyEvaluator) and optimizer._policy.policy == []
    assert str(optimizer._criteria.objective) == "Maximize(CompliantTemperature)"
    assert optimizer._config()["constraints"] == [f"{EVALUATOR} >= baseline - 0.05", "Policy()"]


def test_policy_items_take_the_evaluator_the_experiment_brings(tmp_path, judged):
    """`Policy()` beside a `PolicyEvaluator` of the experiment: that evaluator judges, with its own rules and model,
    and the run is otherwise the one the items ask for."""
    own = PolicyEvaluator(RULES, model="some-model", name="Rules")
    optimizer, proposer = _policy_optimizer(
        tmp_path, {"temperature": 0.5}, evaluators=[Temperature(), own], constraints=[Policy()]
    )
    assert optimizer._policy is own and optimizer._evaluators == [optimizer._evaluators[0], own]  # not added twice
    assert str(optimizer._criteria.objective) == "Maximize(CompliantTemperature)"
    assert [str(c) for c in optimizer._criteria.constraints] == ["Rules >= baseline - 0.05"]
    result = optimizer.run()
    assert {request.policy for request in proposer.requests} == {own}
    assert (result.policy.evaluator, result.policy.constraints) == ("Rules", RULES)


def test_policy_items_that_do_not_fit_the_experiment_are_refused(tmp_path):
    with pytest.raises(ValueError, match="already has a PolicyEvaluator.*give the rules once"):
        _policy_optimizer(tmp_path, evaluators=[Temperature(), PolicyEvaluator(RULES)])
    two = [Temperature(), PolicyEvaluator(RULES[:1], name="First"), PolicyEvaluator(RULES[1:], name="Second")]
    with pytest.raises(ValueError, match="has 2 PolicyEvaluators.*keep one"):
        _policy_optimizer(tmp_path, evaluators=two, constraints=[Policy()])


def test_without_policy_items_nothing_is_judged(tmp_path):
    optimizer, proposer = _policy_optimizer(tmp_path, {"temperature": 0.5}, constraints=[])
    assert optimizer._policy is None and optimizer._compliant_metrics == ()
    assert [e.get_name() for e in optimizer._evaluators] == ["Temperature"]
    assert str(optimizer._criteria.objective) == "Maximize(Temperature)" and optimizer._criteria.constraints == ()
    assert optimizer._config()["constraints"] == []
    result = optimizer.run()
    assert result.policy is None and all(request.policy is None for request in proposer.requests)


def test_a_run_selects_on_compliant_success_and_reports_the_policy(tmp_path, judged):
    # Temperature is the score: 1.0 scores highest and breaks the policy, 0.5 is the best compliant value.
    optimizer, proposer = _policy_optimizer(tmp_path, {"temperature": 0.5}, {"temperature": 1.0})
    result = optimizer.run()
    assert result.best.values["temperature"] == 0.5
    assert {request.policy for request in proposer.requests} == {optimizer._policy}  # proposers get the evaluator
    policy = result.policy
    assert (policy.evaluator, policy.constraints, policy.compliant_metrics) == (EVALUATOR, RULES, ["Temperature"])
    assert set(policy.candidates) == {result.baseline_id, result.best.id}
    for split in ("train", "validation", "test"):
        counts = policy.candidates[result.best.id][split]
        assert counts.compliant == counts.judged > 0 and counts.findings == [0, 0]
        assert (counts.sources, counts.kinds) == ({}, {})
    hot = next(c for c, view in result.candidates.items() if view.values["temperature"] == 1.0)
    records = [r for r in optimizer._records[hot].values() if r.split == "train"]
    assert records and all(r.evaluations[EVALUATOR].score == 0.0 for r in records)
    assert all(r.details[EVALUATOR][0].metadata["findings"][0]["constraint"] == 1 for r in records)
    summary = result.summary()
    assert f"2 rules and the agent's own texts, judged by {EVALUATOR}" in summary
    assert "Compliant runs, validation" in summary
    # The test report shows the metric as scored next to its compliant form and the compliance rate.
    assert {"CompliantTemperature", "Temperature", EVALUATOR} <= set(result.test.difference)
    saved = json.loads((result.run_dir / "result.json").read_text())
    assert saved["policy"]["constraints"] == RULES
    assert json.loads((result.run_dir / "run.json").read_text())["constraints"][1:] == [str(item) for item in POLICY]


def test_a_test_run_the_judge_could_not_judge_is_left_out_not_counted_against_the_candidate(tmp_path, judged):
    optimizer, _ = _policy_optimizer(tmp_path, {"temperature": 0.5})
    unjudged = list(optimizer._case_split.test[:2])
    judged.update(unjudged)
    result = optimizer.run()
    for candidate in (result.baseline_id, result.best.id):
        on_test = result.policy.candidates[candidate]["test"]
        assert on_test.judged == len(optimizer._case_split.test) - 2 and on_test.compliant == on_test.judged
        records = [r for r in optimizer._records[candidate].values() if r.case_name in unjudged]
        assert records and all(r.details[EVALUATOR][0].label == NOT_APPLICABLE for r in records)
    # The compliant metric has no value on those cases, so the paired comparison is over the others.
    assert result.test.difference["CompliantTemperature"].n_cases == len(optimizer._case_split.test) - 2


def test_a_baseline_train_run_without_a_verdict_stops_the_run_with_the_reason(tmp_path, judged):
    optimizer, _ = _policy_optimizer(tmp_path, {"temperature": 0.5})
    judged.add(optimizer._case_split.train[0])
    with pytest.raises(RuntimeError, match=f"unmeasured for the baseline.*CompliantTemperature needs '{EVALUATOR}'"):
        optimizer.run()


def test_resume_takes_the_policy_items_again(tmp_path, judged):
    optimizer, _ = _policy_optimizer(tmp_path, {"temperature": 0.5})
    first = optimizer.run()
    again = _resumed(first.run_dir, constraints=POLICY)
    assert again._policy is not None and again._policy.policy == RULES
    assert str(again._criteria.objective) == "Maximize(CompliantTemperature)"
    assert again.run().policy == first.policy


def test_resume_refuses_a_policy_that_changed(tmp_path, judged):
    optimizer, _ = _policy_optimizer(tmp_path, {"temperature": 0.5})
    first = optimizer.run()
    with pytest.raises(ValueError, match=r"constraints\[2\] changed.*Always answer in French"):
        _resumed(first.run_dir, constraints=[Policy(RULES[0]), Policy("Always answer in French.")])
    with pytest.raises(ValueError, match="objective changed"):
        _resumed(first.run_dir)  # without the items the goals are not the run's
