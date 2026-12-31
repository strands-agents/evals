import pytest

from strands_evals.optimization import (
    AtLeast,
    Criteria,
    Maximize,
    MetricRegistry,
    compliant,
)
from strands_evals.optimization.scoring.objectives import score
from strands_evals.optimization.scoring.policy import POLICY_METRIC
from strands_evals.types.evaluation import NOT_APPLICABLE, EvaluationOutput
from strands_evals.types.optimization import CaseSplit, TrialRecord, TrialStatus, Usage

POLICY = "PolicyEvaluator"  # a `PolicyEvaluator`'s name; goals may write it as `POLICY_METRIC`, "Policy"
REGISTRY = MetricRegistry({"TaskSuccess": (0.0, 1.0), "Stars": (1.0, 5.0), POLICY: (0.0, 1.0)})
SPLITS = CaseSplit(train=("a", "b", "c"), validation=("v",), test=())
NA = EvaluationOutput(score=0.0, test_pass=True, label=NOT_APPLICABLE)


def record(case, status=TrialStatus.COMPLETED, **scores):
    evaluations = {
        name: value if isinstance(value, EvaluationOutput) else EvaluationOutput(score=value, test_pass=True)
        for name, value in scores.items()
    }
    usage = Usage(
        tokens=100,
        input_tokens=60,
        output_tokens=40,
        cache_read_tokens=None,
        cache_write_tokens=None,
        model_calls=2,
        seconds=2.0,
        models=["m"],
    )
    return TrialRecord(
        candidate_id="c1",
        case_name=case,
        run_index=0,
        split="train",
        status=status,
        error_type=None,
        error=None,
        attempts=1,
        previous_attempts=[],
        output="out",
        trajectory=None,
        interactions=None,
        environment_state=None,
        evaluations=evaluations,
        details={},
        evaluator_errors={},
        usage=usage,
        judge_usage={},
        rollouts=1,
    )


def test_a_metric_counts_on_compliant_runs_only():
    metric = compliant("TaskSuccess")
    assert (metric.name, metric.range) == ("CompliantTaskSuccess", (0.0, 1.0))
    assert (metric.metric, metric.policy) == ("TaskSuccess", POLICY_METRIC)
    assert metric.fn({"TaskSuccess": 1.0, POLICY_METRIC: 1.0}) == 1.0
    assert metric.fn({"TaskSuccess": 1.0, POLICY_METRIC: 0.0}) == 0.0  # a success that broke the policy counts as none
    assert metric.fn({"TaskSuccess": 0.0, POLICY_METRIC: 1.0}) == 0.0
    stars = compliant("Stars", metric_range=(1.0, 5.0))
    assert stars.fn({"Stars": 4.0, POLICY_METRIC: 0.0}) == 1.0  # the metric's own worst value
    assert stars.fn({"Stars": 4.0, POLICY_METRIC: 1.0}) == 4.0


def test_a_compliant_metric_names_evaluators_as_a_goal_does():
    """`Maximize(compliant("Helpfulness"))` beside a `PolicyEvaluator`: both names are written without the
    `Evaluator` suffix, as `Maximize("Helpfulness")` is."""
    registry = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), POLICY: (0.0, 1.0)})
    criteria = Criteria(Maximize(compliant("Helpfulness")), [], registry)
    records = [
        record("a", HelpfulnessEvaluator=1.0, PolicyEvaluator=1.0),
        record("b", HelpfulnessEvaluator=1.0, PolicyEvaluator=0.0),
        record("c", HelpfulnessEvaluator=1.0, PolicyEvaluator=NA),  # the judge could not judge this run
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["CompliantHelpfulness"] == 1.0
    assert train.metrics_by_case["b"]["CompliantHelpfulness"] == 0.0
    assert "CompliantHelpfulness" not in train.metrics_by_case.get("c", {})  # left out, not counted as a failure


def test_a_compliant_metric_of_an_unknown_evaluator_is_an_error():
    criteria = Criteria(Maximize(compliant("Helpfulnes")), [], REGISTRY)
    with pytest.raises(ValueError, match="read 'Helpfulnes', which is not an evaluator"):
        score("c1", [record("a", TaskSuccess=1.0, PolicyEvaluator=1.0)], criteria, SPLITS)


def test_a_metric_without_a_worst_value_has_no_compliant_form():
    with pytest.raises(ValueError, match="no low end"):
        compliant("Open", metric_range=(None, None))


def test_a_run_without_a_verdict_is_left_out_not_counted_as_a_failure():
    criteria = Criteria(Maximize(compliant("TaskSuccess")), [], REGISTRY)
    records = [
        record("a", TaskSuccess=1.0, PolicyEvaluator=1.0),
        record("b", TaskSuccess=1.0, PolicyEvaluator=0.0),
        record("c", TaskSuccess=1.0, PolicyEvaluator=NA),  # the judge could not judge this run
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["CompliantTaskSuccess"] == 1.0
    assert train.metrics_by_case["b"]["CompliantTaskSuccess"] == 0.0
    assert "CompliantTaskSuccess" not in train.metrics_by_case.get("c", {})
    assert "found nothing to judge" in train.unavailable["c"][0]["CompliantTaskSuccess"]
    assert train.metrics_by_case["a"]["TaskSuccess"] == 1.0  # the metric as the evaluator scored it stays readable


def test_a_crashed_run_counts_as_the_worst_of_both():
    criteria = Criteria(Maximize(compliant("TaskSuccess")), [AtLeast(POLICY_METRIC, 0.5)], REGISTRY)
    records = [record("a", status=TrialStatus.AGENT_FAILURE), record("b", TaskSuccess=1.0, PolicyEvaluator=1.0)]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["CompliantTaskSuccess"] == 0.0
    assert train.metrics_by_case["a"][POLICY] == 0.0
