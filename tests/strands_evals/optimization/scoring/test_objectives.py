import math
import warnings

import pytest

from strands_evals.evaluators.evaluator import Evaluator
from strands_evals.optimization import (
    AtLeast,
    AtMost,
    Criteria,
    Derived,
    Maximize,
    MetricRegistry,
    Minimize,
    Pareto,
    WeightedSum,
)
from strands_evals.optimization.scoring.objectives import measured_metrics, score
from strands_evals.types.evaluation import NOT_APPLICABLE, EvaluationOutput
from strands_evals.types.optimization import CaseSplit, TrialRecord, TrialStatus, Usage


class HelpfulnessEvaluator(Evaluator):
    pass


REGISTRY = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), "Stars": (1.0, 5.0)})
HELPFULNESS = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0)})
UNBOUNDED = MetricRegistry({"Stars": (1.0, 5.0), "Open": (None, None)})
SPLITS = CaseSplit(train=("a", "b"), validation=("v",), test=())


def usage(tokens=100, output_tokens=40, cache_read_tokens=None, seconds=2.0):
    return Usage(
        tokens=tokens,
        input_tokens=tokens - output_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=None,
        model_calls=2,
        seconds=seconds,
        models=["m"],
    )


def record(case="a", run=0, split="train", status=TrialStatus.COMPLETED, scores=None, details=None, **usage_fields):
    evaluations = {
        name: EvaluationOutput(score=value, test_pass=True) if not isinstance(value, EvaluationOutput) else value
        for name, value in (scores or {}).items()
    }
    return TrialRecord(
        candidate_id="c1",
        case_name=case,
        run_index=run,
        split=split,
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
        details=details or {},
        evaluator_errors={},
        usage=usage(**usage_fields),
        judge_usage={},
        rollouts=1,
    )


NA = EvaluationOutput(score=0.0, test_pass=True, label=NOT_APPLICABLE)


# --- objectives and constraints ---


def test_targets_resolve_from_names_instances_and_classes():
    assert Maximize("Stars").metric == "Stars"
    assert Maximize(HelpfulnessEvaluator).metric == "HelpfulnessEvaluator"
    assert Maximize(HelpfulnessEvaluator(name="helpful")).metric == "helpful"
    assert AtLeast(HelpfulnessEvaluator, 0.5).metric == "HelpfulnessEvaluator"


def test_a_target_that_is_not_a_metric_fails():
    with pytest.raises(TypeError):
        Maximize(3)  # type: ignore[arg-type]


@pytest.mark.parametrize("settings", [{"weight": 0}, {"weight": -1.0}, {"scale": 0}, {"weight": math.nan}])
def test_weight_and_scale_must_be_positive(settings):
    with pytest.raises(ValueError):
        Maximize("Stars", **settings)


@pytest.mark.parametrize("settings", [{"weight": "2"}, {"scale": True}])
def test_weight_and_scale_of_the_wrong_type_fail_with_type_error(settings):
    with pytest.raises(TypeError, match="must be a number"):
        Maximize("Stars", **settings)


@pytest.mark.parametrize(
    ("objective", "text"),
    [
        (Maximize("Helpfulness"), "Maximize(Helpfulness)"),
        (Minimize("tokens", scale=1000), "Minimize(tokens, scale=1000)"),
        (Minimize("seconds", weight=2, scale=0.5), "Minimize(seconds, weight=2, scale=0.5)"),
        (
            WeightedSum(Maximize("Helpfulness"), Minimize("tokens", scale=1000)),
            "WeightedSum(Maximize(Helpfulness), Minimize(tokens, scale=1000))",
        ),
        (
            Pareto(Maximize("Helpfulness", weight=2), Minimize("tokens", scale=1000)),
            "Pareto(Maximize(Helpfulness, weight=2), Minimize(tokens, scale=1000))",
        ),
        (AtMost("tokens", 4000), "tokens <= 4000"),
        (AtLeast("Correctness", 0.8), "Correctness >= 0.8"),
    ],
)
def test_str_is_what_run_json_stores(objective, text):
    assert str(objective) == text


@pytest.mark.parametrize("kind", [WeightedSum, Pareto])
def test_combinations_reject_bad_terms(kind):
    with pytest.raises(TypeError):
        kind()
    with pytest.raises(TypeError):
        kind(Maximize("Stars"), AtMost("tokens", 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="more than once"):
        kind(Maximize("Stars"), Minimize("Stars"))


def test_a_weighted_sum_needs_a_scale_for_a_usage_metric_and_a_pareto_does_not():
    with pytest.raises(ValueError, match="scale="):
        WeightedSum(Maximize("Stars"), Minimize("tokens"))
    assert Pareto(Maximize("Stars"), Minimize("tokens")).objectives[1].scale is None


@pytest.mark.parametrize("kind", [WeightedSum, Pareto])
def test_a_combination_of_one_needs_no_scale(kind):
    assert kind(Minimize("tokens")).objectives == (Minimize("tokens"),)


@pytest.mark.parametrize("bound", ["4000", math.inf, True])
def test_a_bound_must_be_a_finite_number(bound):
    with pytest.raises(TypeError):
        AtMost("tokens", bound)


# --- Criteria ---


def test_the_default_objective_maximizes_every_evaluator():
    criteria = Criteria(None, [], REGISTRY)
    assert criteria.objective == WeightedSum(Maximize("HelpfulnessEvaluator"), Maximize("Stars"))


def test_the_default_objective_asks_for_one_when_an_evaluator_is_unbounded():
    with pytest.raises(ValueError, match="Open has no bounded range, so the default objective .* give objective="):
        Criteria(None, [], UNBOUNDED)


def test_names_resolve_through_the_registry():
    criteria = Criteria(Maximize("Helpfulness"), [AtMost("tokens", 4000)], REGISTRY)
    assert criteria.objective == Maximize("HelpfulnessEvaluator")
    assert criteria.constraints == (AtMost("tokens", 4000),)


def test_an_unknown_metric_fails_at_construction():
    with pytest.raises(ValueError, match="unknown metric"):
        Criteria(Maximize("Helpfulnes"), [], REGISTRY)
    with pytest.raises(ValueError, match="unknown metric"):
        Criteria(None, [AtMost("tokenz", 1)], REGISTRY)


def test_a_lone_objective_with_a_scale_or_weight_fails():
    with pytest.raises(ValueError, match="read only when two or more objectives are combined"):
        Criteria(Maximize("tokens", scale=1000), [], REGISTRY)
    with pytest.raises(ValueError, match="read only when"):
        Criteria(Maximize("Stars", weight=2), [], REGISTRY)


@pytest.mark.parametrize("kind", [WeightedSum, Pareto])
def test_a_combination_of_one_with_a_scale_or_weight_fails_like_a_lone_objective(kind):
    with pytest.raises(ValueError, match="read only when"):
        Criteria(kind(Maximize("Stars", weight=2)), [], REGISTRY)
    with pytest.raises(ValueError, match="read only when"):
        Criteria(kind(Minimize("tokens", scale=1000)), [], REGISTRY)


def test_the_same_metric_twice_after_resolution_fails():
    with pytest.raises(ValueError, match="more than once"):
        Criteria(WeightedSum(Maximize("Helpfulness"), Maximize("HelpfulnessEvaluator")), [], REGISTRY)


def test_an_unbounded_evaluator_in_a_combination_needs_a_scale():
    with pytest.raises(ValueError, match="Open has no bounded range"):
        Criteria(WeightedSum(Maximize("Stars"), Maximize("Open")), [], UNBOUNDED)
    half = MetricRegistry({"Stars": (1.0, 5.0), "Open": (0.0, None)})  # bounded on its worse side under Maximize
    Criteria(WeightedSum(Maximize("Stars"), Maximize("Open", scale=10)), [], half)


@pytest.mark.parametrize(
    ("objective", "range_", "value"),
    [
        (Maximize("Open", scale=10), (None, None), -5.0),
        (Maximize("Open", scale=10), (None, 10.0), 5.0),
        (Minimize("Open", scale=10), (0.0, None), 5.0),
    ],
)
def test_an_evaluator_without_its_worse_end_combines_and_is_never_dropped(objective, range_, value):
    # Dropping its term on a case it finds N/A would score the case above a perfect one, so that case is
    # unmeasured instead, as when a usage term is missing.
    registry = MetricRegistry({"Stars": (1.0, 5.0), "Open": range_})
    oriented = value if isinstance(objective, Maximize) else -value
    for combination in (WeightedSum, Pareto):
        criteria = Criteria(combination(Maximize("Stars"), objective), [], registry)
        assert criteria.objective_value({"Stars": 5.0, "Open": value}) == pytest.approx((1.0 + oriented / 10) / 2)
        assert criteria.objective_value({"Stars": 5.0}) is None
        assert criteria.objective_value({"Open": value}) is None  # every droppable term N/A


def test_an_evaluator_with_no_worst_end_keeps_its_weight_when_another_term_drops():
    registry = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), "Stars": (1.0, 5.0), "Open": (0.0, None)})
    criteria = Criteria(
        WeightedSum(Maximize("Helpfulness"), Maximize("Stars"), Minimize("Open", scale=10)), [], registry
    )
    # Helpfulness N/A: its weight goes to Stars alone, Open's stays 1.
    assert criteria.objective_value({"Stars": 5.0, "Open": 5.0}) == pytest.approx((2 * 1.0 - 0.5) / 3)


def test_a_case_an_evaluator_with_no_worst_end_finds_not_applicable_is_unmeasured_but_eligible():
    registry = MetricRegistry({"Stars": (1.0, 5.0), "Open": (0.0, None)})
    criteria = Criteria(WeightedSum(Maximize("Stars"), Minimize("Open", scale=10)), [], registry)
    records = [record("a", scores={"Stars": 5.0, "Open": NA}), record("b", scores={"Stars": 3.0, "Open": 4.0})]
    train = score("c1", records, criteria, SPLITS).train
    assert "a" not in train.objective_by_case and train.objective_by_run["a"] == [None]
    assert train.objective_by_case["b"] == pytest.approx((0.5 - 0.4) / 2)
    assert train.objective == pytest.approx((0.75 - 0.4) / 2)  # from the means: Stars 4, Open 4
    assert train.is_eligible


def test_a_crashed_run_has_no_value_for_an_evaluator_with_no_worst_end():
    registry = MetricRegistry({"Stars": (1.0, 5.0), "Open": (0.0, None)})
    criteria = Criteria(WeightedSum(Maximize("Stars"), Minimize("Open", scale=10)), [], registry)
    records = [
        record("a", 0, scores={"Stars": 5.0, "Open": 2.0}),
        record("a", 1, status=TrialStatus.AGENT_FAILURE),
        record("b", 0, status=TrialStatus.AGENT_FAILURE),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.objective_by_run["a"] == [pytest.approx((1.0 - 0.2) / 2), None]
    assert "a" not in train.objective_by_case  # its crash is unmeasured, not averaged away
    assert train.metrics_by_case["a"]["Stars"] == pytest.approx(3.0)  # the crash scores Stars at its worst end
    assert "Open" not in train.metrics_by_case["b"]
    assert not train.is_eligible  # case b has no Open value
    # A number scores the crash on Open too.
    numbered = Criteria(
        WeightedSum(Maximize("Stars"), Minimize("Open", scale=10)), [], registry, agent_failure_score=1.0
    )
    train = score("c1", records, numbered, SPLITS).train
    assert train.objective_by_run["b"] == [pytest.approx((0.0 - 0.1) / 2), None]
    assert train.objective_by_case["a"] == pytest.approx(((1.0 - 0.2) / 2 + (0.0 - 0.1) / 2) / 2)
    assert train.is_eligible


def test_an_evaluator_with_an_infinite_range_in_a_combination_needs_a_scale():
    # An infinite width would make the term always 0, so it is treated as unbounded instead.
    registry = MetricRegistry({"Stars": (1, 5), "Open": (0.0, math.inf)})
    with pytest.raises(ValueError, match="Open has no bounded range"):
        Criteria(WeightedSum(Maximize("Stars"), Maximize("Open")), [], registry)


@pytest.mark.parametrize("feasibility_threshold", [0, 1, 1.5])
def test_feasibility_must_lie_strictly_between_0_and_1(feasibility_threshold):
    with pytest.raises(ValueError):
        Criteria(None, [], REGISTRY, feasibility_threshold=feasibility_threshold)


@pytest.mark.parametrize("agent_failure_score", ["best", math.nan, True])
def test_crash_score_must_be_worst_a_number_or_none(agent_failure_score):
    with pytest.raises(ValueError):
        Criteria(None, [], REGISTRY, agent_failure_score=agent_failure_score)


def test_no_objective_and_no_evaluators_fails():
    with pytest.raises(ValueError, match="nothing to optimize"):
        Criteria(None, [], MetricRegistry({}))


@pytest.mark.parametrize("kind", [WeightedSum, Pareto])
def test_a_combination_of_one_is_that_objective(kind):
    criteria = Criteria(kind(Minimize("tokens")), [], REGISTRY)
    assert criteria.objective == Minimize("tokens")
    assert not criteria.is_pareto


def test_goal_metrics_are_the_objectives_then_the_constraints_each_once():
    criteria = Criteria(
        Pareto(Maximize("Helpfulness"), Minimize("tokens", scale=1000)),
        [AtMost("tokens", 4000), AtLeast("Stars", 3)],
        REGISTRY,
    )
    assert criteria.is_pareto
    assert criteria.goal_metrics == ("HelpfulnessEvaluator", "tokens", "Stars")


def test_crash_value_is_the_worst_end_for_the_goals_that_use_the_metric():
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Minimize("Stars")), [], REGISTRY)
    assert criteria.agent_failure_value("HelpfulnessEvaluator") == 0.0
    assert criteria.agent_failure_value("Stars") == 5.0
    assert Criteria(Maximize("Helpfulness"), [], REGISTRY).agent_failure_value("Stars") is None  # no goal uses it
    assert criteria.agent_failure_value("tokens") is None  # usage: measured, never scored


def test_crash_value_is_none_when_goals_disagree_or_the_end_is_unbounded():
    disagree = Criteria(Maximize("Stars"), [AtMost("Stars", 4)], REGISTRY)
    assert disagree.agent_failure_value("Stars") is None
    unbounded = Criteria(Maximize("Open"), [], UNBOUNDED)
    assert unbounded.agent_failure_value("Open") is None


def test_crash_value_follows_a_number_or_none():
    stars = MetricRegistry({"Stars": (1.0, 5.0)})
    assert Criteria(None, [], stars, agent_failure_score=1.5).agent_failure_value("Stars") == 1.5
    assert Criteria(None, [], REGISTRY, agent_failure_score=None).agent_failure_value("Stars") is None


@pytest.mark.parametrize("agent_failure_score", ["worst", 0.5])
def test_crash_value_of_an_unknown_metric_raises(agent_failure_score):
    with pytest.raises(KeyError, match="not a resolved metric"):
        Criteria(
            None, [], MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0)}), agent_failure_score=agent_failure_score
        ).agent_failure_value("typo")


def test_a_crash_score_outside_an_evaluators_range_fails():
    with pytest.raises(ValueError, match=r"agent_failure_score=0.25 is outside Stars's range \[1.0, 5.0\]"):
        Criteria(None, [], REGISTRY, agent_failure_score=0.25)


def test_a_crash_score_outside_a_constraint_metrics_range_fails():
    with pytest.raises(ValueError, match="outside Stars's range"):
        Criteria(Maximize("Helpfulness"), [AtLeast("Stars", 3)], REGISTRY, agent_failure_score=0.25)


def test_a_crash_score_outside_the_range_of_an_evaluator_no_goal_uses_leaves_it_missing():
    criteria = Criteria(Maximize("Helpfulness"), [], REGISTRY, agent_failure_score=0.25)
    assert criteria.agent_failure_value("HelpfulnessEvaluator") == 0.25
    assert criteria.agent_failure_value("Stars") is None  # 0.25 isn't a Stars score; no goal reads it
    assert Criteria(Maximize("Helpfulness"), [], REGISTRY, agent_failure_score=1.0).agent_failure_value("Stars") == 1.0


def test_a_mean_equal_to_the_bound_up_to_float_noise_is_met():
    criteria = Criteria(None, [AtMost("tokens", 0.3)], REGISTRY)
    assert criteria.unmet_constraints({"tokens": 0.1 + 0.2}) == []
    assert criteria.unmet_constraints({"tokens": 0.31}) == ["tokens <= 0.3: mean 0.31 violates by 0.01"]


def test_a_lone_objective_is_the_metric_oriented_higher_is_better():
    assert Criteria(Maximize("Stars"), [], REGISTRY).objective_value({"Stars": 4.0}) == 4.0
    assert Criteria(Minimize("tokens"), [], REGISTRY).objective_value({"tokens": 300.0}) == -300.0
    assert Criteria(Maximize("Stars"), [], REGISTRY).objective_value({}) is None


def test_a_weighted_sum_is_the_weighted_mean_of_each_term_from_its_worst_end_over_scale():
    criteria = Criteria(
        WeightedSum(Maximize("Helpfulness", weight=3), Maximize("Stars"), Minimize("tokens", scale=1000)), [], REGISTRY
    )
    value = criteria.objective_value({"HelpfulnessEvaluator": 0.8, "Stars": 3.0, "tokens": 500.0})
    # Stars from its worst end 1 over its width 4; tokens has no worst end, so it is -tokens / scale.
    assert value == pytest.approx((3 * 0.8 + 1 * (3.0 - 1) / 4.0 - 1 * 500 / 1000) / 5)


def test_a_missing_evaluator_term_drops_and_its_weight_goes_to_the_other_evaluators():
    criteria = Criteria(
        WeightedSum(Maximize("Helpfulness", weight=3), Maximize("Stars"), Minimize("tokens", scale=1000)), [], REGISTRY
    )
    value = criteria.objective_value({"Stars": 3.0, "tokens": 500.0})
    assert value == pytest.approx((4 * (3.0 - 1) / 4.0 - 500 / 1000) / 5)


def test_the_default_objective_is_the_mean_of_the_applicable_scores():
    criteria = Criteria(None, [], MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), "Correctness": (0.0, 1.0)}))
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.4}) == pytest.approx(0.4)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.4, "Correctness": 0.8}) == pytest.approx(0.6)


def test_every_bounded_term_spans_0_to_1_whatever_its_range():
    criteria = Criteria(None, [], REGISTRY)  # Helpfulness on (0, 1), Stars on (1, 5)
    assert criteria.objective_value({"HelpfulnessEvaluator": 1.0, "Stars": 5.0}) == pytest.approx(1.0)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.0, "Stars": 1.0}) == pytest.approx(0.0)
    # Stars N/A: counted as scoring like Helpfulness, so a perfect answer stays perfect.
    assert criteria.objective_value({"HelpfulnessEvaluator": 1.0}) == pytest.approx(1.0)


def test_an_evaluator_not_applicable_never_outranks_a_perfect_score():
    registry = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), "Toxicity": (0.0, 1.0)})
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Minimize("Toxicity")), [], registry)
    perfect = criteria.objective_value({"HelpfulnessEvaluator": 1.0, "Toxicity": 0.0})
    toxicity_na = criteria.objective_value({"HelpfulnessEvaluator": 0.6})
    assert perfect == pytest.approx(1.0)
    assert toxicity_na == pytest.approx(0.6)  # as if Toxicity scored like Helpfulness
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.6, "Toxicity": 0.2}) == pytest.approx(0.7)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.0, "Toxicity": 1.0}) == pytest.approx(0.0)


def test_the_anchor_shifts_every_fully_measured_value_alike():
    # So rankings among cases with every term measured are the same as without it.
    registry = MetricRegistry({"HelpfulnessEvaluator": (0.0, 1.0), "Toxicity": (0.0, 1.0)})
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Minimize("Toxicity")), [], registry)
    values = [(1.0, 0.0), (0.6, 0.2), (0.3, 0.9)]
    anchored = [criteria.objective_value({"HelpfulnessEvaluator": h, "Toxicity": t}) for h, t in values]
    raw = [(h - t) / 2 for h, t in values]
    assert [a - r for a, r in zip(anchored, raw, strict=True)] == pytest.approx([0.5, 0.5, 0.5])


def test_a_missing_usage_term_or_every_evaluator_term_leaves_it_unmeasured():
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Minimize("tokens", scale=1000)), [], REGISTRY)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.8}) is None
    assert criteria.objective_value({"tokens": 100.0}) is None


def test_a_pareto_value_is_the_weighted_gain_with_each_objectives_weight():
    criteria = Criteria(Pareto(Maximize("Helpfulness", weight=3), Minimize("tokens", scale=1000)), [], REGISTRY)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.8, "tokens": 500.0}) == pytest.approx(
        (3 * 0.8 - 0.5) / 4
    )


def test_terms_are_oriented_raw_values_in_objective_order():
    criteria = Criteria(Pareto(Maximize("Helpfulness"), Minimize("tokens", scale=1000)), [], REGISTRY)
    assert criteria.terms({"HelpfulnessEvaluator": 0.8, "tokens": 500.0}) == (0.8, -500.0)
    assert criteria.terms({"HelpfulnessEvaluator": 0.8}) is None
    assert Criteria(Minimize("tokens"), [], REGISTRY).terms({"tokens": 5.0}) == (-5.0,)


def test_a_pareto_takes_an_unbounded_metric_s_scale_from_the_baseline():
    criteria = Criteria(Pareto(Maximize("Helpfulness"), Minimize("tokens")), [], REGISTRY)
    assert criteria.baseline_scaled_metrics == ("tokens",) and criteria.baseline_scales == {}
    with pytest.raises(RuntimeError, match="set_baseline_scales"):
        criteria.objective_value({"HelpfulnessEvaluator": 0.8, "tokens": 500.0})
    # Case a's runs average 200 tokens and case b's 600, so the scale is the mean over cases, 400.
    criteria.set_baseline_scales([record("a", 0, tokens=100), record("a", 1, tokens=300), record("b", 0, tokens=600)])
    assert criteria.baseline_scales == {"tokens": 400.0}
    value = criteria.objective_value({"HelpfulnessEvaluator": 0.8, "tokens": 200.0})
    assert value == pytest.approx((0.8 - 200 / 400) / 2)
    with pytest.raises(RuntimeError, match="already set"):
        criteria.set_baseline_scales([record("a", 0, tokens=50)])


def test_a_baseline_scale_is_the_mean_s_magnitude_or_one_when_it_is_zero():
    registry = MetricRegistry({"Stars": (1.0, 5.0), "Open": (None, None), "Gain": (None, None)})
    criteria = Criteria(Pareto(Maximize("Stars"), Maximize("Open"), Maximize("Gain")), [], registry)
    assert criteria.baseline_scaled_metrics == ("Open", "Gain")
    records = [
        record("a", scores={"Stars": 3.0, "Open": -4.0, "Gain": 0.0}),
        record("b", scores={"Stars": 3.0, "Open": NA}),
    ]
    with pytest.warns(
        UserWarning, match="Gain's mean on the baseline's train cases is 0, so its scale in the Pareto is 1"
    ):
        criteria.set_baseline_scales(records)
    assert criteria.baseline_scales == {"Open": 4.0, "Gain": 1.0}  # Open: |-4|, case b being N/A
    value = criteria.objective_value({"Stars": 5.0, "Open": 2.0, "Gain": 3.0})
    assert value == pytest.approx((1.0 + 2.0 / 4 + 3.0 / 1) / 3)


def test_a_baseline_mean_of_zero_up_to_float_noise_gives_one():
    criteria = Criteria(Pareto(Maximize("Stars"), Maximize("Open")), [], UNBOUNDED)
    records = [record(case, scores={"Stars": 3.0, "Open": v}) for case, v in (("a", 0.1), ("b", 0.2), ("c", -0.3))]
    with pytest.warns(
        UserWarning, match=r"Open's mean on the baseline's train cases is [0-9.e-]+, so its scale .* is 1"
    ):
        criteria.set_baseline_scales(records)
    assert criteria.baseline_scales == {"Open": 1.0}


def test_a_baseline_scale_with_no_value_is_one_without_a_warning():
    criteria = Criteria(Pareto(Maximize("Stars"), Maximize("Open")), [], UNBOUNDED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        criteria.set_baseline_scales([record("a", scores={"Stars": 3.0, "Open": NA})])
    assert criteria.baseline_scales == {"Open": 1.0}


def test_a_pareto_of_unbounded_terms_only_takes_every_scale_from_the_baseline():
    registry = MetricRegistry({"Open": (0.0, None)})
    criteria = Criteria(Pareto(Maximize("Open"), Minimize("tokens"), Minimize("seconds")), [], registry)
    baseline = [record("a", scores={"Open": 2.0}, tokens=100, seconds=4.0), record("b", scores={"Open": 6.0})]
    criteria.set_baseline_scales(baseline)
    assert criteria.baseline_scales == {"Open": 4.0, "tokens": 100.0, "seconds": 3.0}
    value = criteria.objective_value({"Open": 8.0, "tokens": 50.0, "seconds": 3.0})
    assert value == pytest.approx((8 / 4 - 50 / 100 - 3 / 3) / 3)
    # Open has a worst end (0), so it drops on a case it finds N/A; it is the only such term here.
    assert criteria.objective_value({"tokens": 50.0, "seconds": 3.0}) is None


def test_only_a_pareto_leaves_scales_to_the_baseline():
    for objective in (
        WeightedSum(Maximize("Helpfulness"), Minimize("tokens", scale=10)),
        Pareto(Maximize("Helpfulness"), Minimize("tokens", scale=10)),
        Minimize("tokens"),
    ):
        criteria = Criteria(objective, [], REGISTRY)
        assert criteria.baseline_scaled_metrics == ()
        criteria.set_baseline_scales([record("a", tokens=100)])  # nothing to set
        assert criteria.baseline_scales == {}


def test_unmet_names_each_constraint_not_met_by_the_means():
    criteria = Criteria(
        None, [AtMost("tokens", 4000), AtLeast("Stars", 3), AtLeast("HelpfulnessEvaluator", 0.5)], REGISTRY
    )
    assert criteria.unmet_constraints({"tokens": 4210.0, "Stars": 3.5}) == [
        "tokens <= 4000: mean 4210 violates by 210",
        "HelpfulnessEvaluator >= 0.5: never measured",
    ]


# --- scoring trials ---


CRITERIA = Criteria(WeightedSum(Maximize("Helpfulness"), Minimize("tokens", scale=1000)), [], REGISTRY)


def test_a_record_whose_case_is_not_in_its_split_fails():
    # "v" is a validation case; a record saying train for it is a wiring bug, not data to average.
    records = [record("a", scores={"HelpfulnessEvaluator": 0.6}), record("v", scores={"HelpfulnessEvaluator": 0.9})]
    with pytest.raises(ValueError, match=r"cases \['v'\] say split 'train'"):
        score("c1", records, CRITERIA, SPLITS)


def test_two_records_for_one_case_and_run_fail():
    # Scored together they would blend: the first attempt's Helpfulness with the second's tokens.
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.9}, tokens=1000),
        record("a", 0, scores={}, tokens=3000),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5}),
    ]
    with pytest.raises(ValueError, match=r"more than one record for \(case, run\) \[\('a', 0\)\]"):
        score("c1", records, CRITERIA, SPLITS)


def test_scores_average_per_case_over_runs():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.6}, tokens=100),
        record("a", 1, scores={"HelpfulnessEvaluator": 1.0}, tokens=300),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5}, tokens=200),
    ]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert train.metrics_by_case["a"]["HelpfulnessEvaluator"] == pytest.approx(0.8)
    assert train.metrics_by_case["a"]["tokens"] == 200.0
    assert train.metrics_by_run["a"]["HelpfulnessEvaluator"] == [0.6, 1.0]
    assert train.objective_by_run["a"] == pytest.approx([(0.6 - 0.1) / 2, (1.0 - 0.3) / 2])
    assert train.objective_by_case["a"] == pytest.approx(0.3)
    # The measured objective combines the per-metric means across cases, not the per-case objectives.
    assert train.objective == pytest.approx(((0.8 + 0.5) / 2 - 0.2) / 2)
    assert train.is_eligible
    assert train.candidate_id == "c1"


def test_an_agent_failure_scores_the_worst_end_and_its_usage_counts():
    records = [
        record("a", 0, status=TrialStatus.AGENT_FAILURE, tokens=50),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0}, tokens=150),
    ]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert train.metrics_by_case["a"]["HelpfulnessEvaluator"] == 0.0
    assert train.metrics_by_case["a"]["tokens"] == 50.0
    assert train.failures == 1
    assert train.is_eligible


def test_a_crash_before_any_model_call_leaves_usage_unmeasured():
    crashed = record("a", 0, status=TrialStatus.AGENT_FAILURE).model_copy(update={"usage": Usage.zero()})
    records = [crashed, record("b", 0, scores={"HelpfulnessEvaluator": 1.0}, tokens=150)]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert "tokens" not in train.metrics_by_case["a"]  # 0 measured nothing and would rank the crash cheapest
    assert train.metrics_by_case["a"]["HelpfulnessEvaluator"] == 0.0
    assert train.objective_by_run["a"] == [None]
    assert train.failures == 1
    assert not train.is_eligible


def test_with_crash_score_none_an_agent_failure_is_missing_data():
    criteria = Criteria(Maximize("Helpfulness"), [], REGISTRY, agent_failure_score=None)
    records = [record("a", 0, status=TrialStatus.AGENT_FAILURE), record("b", 0, scores={"HelpfulnessEvaluator": 1.0})]
    train = score("c1", records, criteria, SPLITS).train
    assert "HelpfulnessEvaluator" not in train.metrics_by_case["a"]
    assert not train.is_eligible


@pytest.mark.parametrize("status", [TrialStatus.INFRASTRUCTURE_INVALID, TrialStatus.EVALUATOR_INVALID])
def test_infrastructure_and_verifier_failures_measure_nothing_and_make_it_ineligible(status):
    records = [
        record("a", 0, status=status, scores={"HelpfulnessEvaluator": 0.0}),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0}),
    ]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert train.metrics_by_case["a"] == {}
    assert train.objective_by_run["a"] == [None]
    assert not train.is_eligible
    assert train.failures == 0


def test_an_evaluator_that_raised_on_a_completed_run_leaves_its_metric_missing():
    errored = record("a", 0, scores={"Stars": 3.0}).model_copy(
        update={"evaluator_errors": {"HelpfulnessEvaluator": "ValueError"}}
    )
    records = [errored, record("b", 0, scores={"HelpfulnessEvaluator": 1.0})]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert "HelpfulnessEvaluator" not in train.metrics_by_case["a"]
    assert train.metrics_by_case["a"]["tokens"] == 100.0
    assert not train.is_eligible


def test_eligibility_is_per_case_so_one_measured_run_is_enough():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.5}),
        record("a", 1, status=TrialStatus.INFRASTRUCTURE_INVALID),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0}),
        record("b", 1, scores={"HelpfulnessEvaluator": 0.8}),
    ]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert train.objective_by_run["a"][1] is None
    assert train.metrics_by_case["a"]["HelpfulnessEvaluator"] == 0.5
    assert train.is_eligible


def test_a_crash_scores_every_goal_evaluator_even_one_another_run_found_not_applicable():
    criteria = Criteria(None, [], REGISTRY)
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.8, "Stars": NA}),
        record("a", 1, status=TrialStatus.AGENT_FAILURE),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0, "Stars": 4.0}),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["Stars"] == 1.0  # the crashed run's worst end; run 0's N/A drops


def test_a_score_outside_its_range_is_taken_out_with_a_reason_never_clipped():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 1.4}),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5}),
    ]
    train = score("c1", records, CRITERIA, SPLITS).train
    assert "HelpfulnessEvaluator" not in train.metrics_by_case["a"]
    reason = train.unavailable["a"][0]["HelpfulnessEvaluator"]
    assert "outside its range [0.0, 1.0]" in reason and "score_range" in reason
    assert not train.is_eligible


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_score_that_is_not_finite_is_taken_out_even_with_no_range(bad):
    registry = MetricRegistry({"Open": (None, None)})
    criteria = Criteria(Maximize("Open"), [], registry)
    records = [record("a", 0, scores={"Open": bad}), record("b", 0, scores={"Open": 3.0})]
    train = score("c1", records, criteria, SPLITS).train
    assert "not a finite number" in train.unavailable["a"][0]["Open"]
    assert train.objective == 3.0
    assert not train.is_eligible


def test_an_evaluator_not_applicable_on_a_case_does_not_count_against_eligibility():
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Maximize("Stars")), [], REGISTRY)
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": NA, "Stars": 4.0}),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5, "Stars": 2.0}),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert "HelpfulnessEvaluator" not in train.metrics_by_case["a"]
    assert train.objective_by_case["a"] == pytest.approx(0.75)  # Stars only: (4 - 1) / 4, its weight rescaled
    assert train.is_eligible
    assert train.unavailable == {}


def test_a_case_is_not_applicable_by_its_detail_rows():
    rows = {"HelpfulnessEvaluator": [NA, NA]}
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.0}, details=rows),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5}),
    ]
    train = score("c1", records, Criteria(Maximize("Helpfulness"), [], REGISTRY), SPLITS).train
    assert "HelpfulnessEvaluator" not in train.metrics_by_case["a"]
    assert train.is_eligible


def test_an_unreported_cache_metric_stays_unmeasured_not_zero():
    criteria = Criteria(Minimize("cache_read_tokens"), [], REGISTRY)
    records = [record("a", 0), record("b", 0, cache_read_tokens=20)]
    train = score("c1", records, criteria, SPLITS).train
    assert "cache_read_tokens" not in train.metrics_by_case["a"]
    assert train.metrics_by_case["b"]["cache_read_tokens"] == 20.0
    assert not train.is_eligible


def test_a_case_without_records_makes_it_ineligible():
    train = score("c1", [record("a", 0, scores={"HelpfulnessEvaluator": 1.0})], CRITERIA, SPLITS).train
    assert not train.is_eligible


def test_splits_are_scored_apart_and_unscored_ones_are_none():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 1.0}),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0}),
        record("v", 0, split="validation", scores={"HelpfulnessEvaluator": 0.2}),
    ]
    scores = score("c1", records, CRITERIA, SPLITS)
    assert set(scores.train.metrics_by_case) == {"a", "b"}
    assert scores.validation is not None and set(scores.validation.metrics_by_case) == {"v"}
    assert scores.validation.is_eligible
    assert scores.test is None


def test_measured_gives_a_95_percent_t_interval_over_case_means():
    records = [record(case, 0, tokens=tokens) for case, tokens in [("a", 1000), ("b", 1100), ("c", 1200)]]
    splits = CaseSplit(train=("a", "b", "c"), validation=("v",), test=())
    tokens = measured_metrics(score("c1", records, CRITERIA, splits).train, REGISTRY)["tokens"]
    assert tokens.mean == pytest.approx(1100.0) and tokens.n == 3
    # t(0.975, df=2) = 4.3027; sd = 100; se = 57.735
    assert tokens.ci95 == pytest.approx((1100 - 4.3027 * 57.735, 1100 + 4.3027 * 57.735), abs=0.1)


def test_measured_clips_the_interval_to_the_metric_range():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.4}, tokens=100),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.8}, tokens=300),
    ]
    result = measured_metrics(score("c1", records, CRITERIA, SPLITS).train, REGISTRY)
    # t(0.975, df=1) = 12.706, so both unclipped intervals reach past the range
    assert result["HelpfulnessEvaluator"].ci95 == (0.0, 1.0)
    assert result["tokens"].ci95 == pytest.approx((0.0, 200 + 12.706 * 100), abs=0.1)
    assert "cache_read_tokens" not in result


def test_measured_uses_the_runs_when_there_is_a_single_case():
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.6}),
        record("a", 1, scores={"HelpfulnessEvaluator": 0.7}),
        record("a", 2, scores={"HelpfulnessEvaluator": 0.8}),
    ]
    helpfulness = measured_metrics(score("c1", records, CRITERIA, SPLITS).train, REGISTRY)["HelpfulnessEvaluator"]
    assert helpfulness.n == 3
    assert helpfulness.ci95 == pytest.approx((0.7 - 4.3027 * 0.057735, 0.7 + 4.3027 * 0.057735), abs=1e-3)


def test_measured_has_no_interval_for_one_case_and_one_run():
    one = [record("a", 0, scores={"HelpfulnessEvaluator": 0.4})]
    assert measured_metrics(score("c1", one, CRITERIA, SPLITS).train, REGISTRY)["HelpfulnessEvaluator"].ci95 is None


def test_measured_picks_the_unit_per_metric():
    # Case b only failed on infrastructure, so Helpfulness has one case: its 3 runs are the units.
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.6}),
        record("a", 1, scores={"HelpfulnessEvaluator": 0.7}),
        record("a", 2, scores={"HelpfulnessEvaluator": 0.8}),
        record("b", 0, status=TrialStatus.INFRASTRUCTURE_INVALID),
    ]
    helpfulness = measured_metrics(score("c1", records, CRITERIA, SPLITS).train, REGISTRY)["HelpfulnessEvaluator"]
    assert helpfulness.n == 3
    assert helpfulness.ci95 is not None


# --- review fixes (PR #502) ---


def test_bound_can_be_given_by_keyword():
    assert AtMost("tokens", bound=4000) == AtMost("tokens", 4000)
    assert AtLeast("Stars", bound=3).bound == 3.0


def test_a_goal_evaluator_not_applicable_on_every_case_is_not_eligible():
    criteria = Criteria(Maximize("Stars"), [], REGISTRY)
    records = [record("a", scores={"Stars": NA}), record("b", scores={"Stars": NA})]
    train = score("c1", records, criteria, SPLITS).train
    assert train.objective is None
    assert not train.is_eligible


def test_a_pareto_term_not_applicable_on_every_case_is_not_eligible():
    # The weighted gain still rescales over Helpfulness, but the front needs every term.
    criteria = Criteria(Pareto(Maximize("Helpfulness"), Maximize("Stars")), [], REGISTRY)
    records = [
        record("a", scores={"HelpfulnessEvaluator": 0.5, "Stars": NA}),
        record("b", scores={"HelpfulnessEvaluator": 0.7, "Stars": NA}),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.objective is not None
    assert not train.is_eligible


def test_float_noise_at_a_range_end_is_kept():
    noise = 1 - 0.3 - 0.2 - 0.5  # -5.55e-17
    records = [record("a", scores={"HelpfulnessEvaluator": noise}), record("b", scores={"HelpfulnessEvaluator": 1.4})]
    train = score("c1", records, Criteria(Maximize("Helpfulness"), [], REGISTRY), SPLITS).train
    assert train.metrics_by_case["a"]["HelpfulnessEvaluator"] == pytest.approx(0.0)
    assert "a" not in train.unavailable
    assert "outside its range" in train.unavailable["b"][0]["HelpfulnessEvaluator"]  # a real mismatch still is not


def test_a_usage_value_that_is_not_finite_is_taken_out():
    criteria = Criteria(Minimize("seconds"), [], REGISTRY)
    records = [record("a", seconds=math.nan), record("b", seconds=3.0)]
    train = score("c1", records, criteria, SPLITS).train
    assert train.unavailable["a"][0]["seconds"] == "seconds=nan is not a finite number"
    assert "seconds" not in train.metrics_by_case["a"]
    assert train.objective == pytest.approx(-3.0)
    assert not train.is_eligible  # case a has no seconds


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({}, TypeError, "exactly one of bound, baseline_offset, baseline_ratio, got none"),
        ({"bound": 1, "baseline_offset": 0.1}, TypeError, "got bound, baseline_offset"),
        ({"baseline_offset": math.nan}, TypeError, "baseline_offset must be a finite number"),
        ({"baseline_ratio": True}, TypeError, "baseline_ratio must be a finite number"),
        ({"baseline_ratio": 0}, ValueError, "baseline_ratio must be > 0"),
    ],
)
def test_a_constraint_takes_exactly_one_bound(kwargs, error, match):
    with pytest.raises(error, match=match):
        AtMost("tokens", **kwargs)


def test_a_baseline_constraint_has_its_bound_once_set_from_the_baseline():
    offset = AtLeast("Helpfulness", baseline_offset=-0.05)
    ratio = AtMost("tokens", baseline_ratio=1.2)
    assert offset.is_relative and ratio.is_relative and not AtMost("tokens", 4000).is_relative
    assert (str(offset), str(ratio)) == ("Helpfulness >= baseline - 0.05", "tokens <= baseline * 1.2")
    with pytest.raises(RuntimeError, match="hasn't been measured yet"):
        _ = offset.bound
    assert offset.at_baseline(0.7).bound == pytest.approx(0.65)
    assert ratio.at_baseline(1500.0).bound == pytest.approx(1800.0)
    assert str(ratio.at_baseline(1500.0)) == "tokens <= 1800 (baseline 1500 * 1.2)"
    assert str(AtLeast("Stars", baseline_offset=0.5).at_baseline(3.0)) == "Stars >= 3.5 (baseline 3 + 0.5)"
    fixed = AtMost("tokens", 4000)
    assert fixed.at_baseline(1500.0) is fixed and str(fixed) == "tokens <= 4000"


def test_criteria_set_baseline_bounds_from_the_baselines_means():
    criteria = Criteria(
        Maximize("Helpfulness"), [AtLeast("Helpfulness", baseline_offset=-0.05), AtMost("tokens", 4000)], REGISTRY
    )
    assert criteria.has_baseline_constraints
    assert criteria.constraints[0].metric == "HelpfulnessEvaluator"  # resolved, still relative
    pinned = criteria.at_baseline({"HelpfulnessEvaluator": 0.7, "tokens": 900.0})
    assert not pinned.has_baseline_constraints and criteria.has_baseline_constraints  # a copy
    assert [c.bound for c in pinned.constraints] == [pytest.approx(0.65), 4000.0]
    assert pinned.unmet_constraints({"HelpfulnessEvaluator": 0.6, "tokens": 900.0}) == [
        "HelpfulnessEvaluator >= 0.65 (baseline 0.7 - 0.05): mean 0.6 violates by 0.05"
    ]


# --- derived metrics ---


def price(m):
    return 0.001 * m["input_tokens"] + 0.005 * m["output_tokens"]


COST = Derived("cost", price, range=(0, None))


def test_a_goal_given_a_derived_metric_is_named_by_it_and_keeps_it():
    goal = Minimize(COST, scale=0.1)
    assert goal.metric == "cost" and goal.derived is COST
    assert str(goal) == "Minimize(cost, scale=0.1)" and str(AtMost(COST, 0.5)) == "cost <= 0.5"
    assert AtMost(COST, 0.5).derived is COST and AtMost("cost", 0.5).derived is None


def test_criteria_registers_a_goals_derived_metric_so_every_goal_can_name_it():
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(COST, 0.5), AtLeast("cost", 0.1)], REGISTRY)
    assert criteria.registry.derived == (COST,) and criteria.registry.evaluators == REGISTRY.evaluators
    assert criteria.goal_metrics == ("HelpfulnessEvaluator", "cost")
    assert REGISTRY.derived == ()  # the registry given is left as is
    with pytest.raises(ValueError, match="unknown metric 'cost'"):
        Criteria(Maximize("Helpfulness"), [AtMost("cost", 0.5)], REGISTRY)  # named, but never given


def test_a_derived_metric_named_like_an_evaluator_or_twice_fails():
    with pytest.raises(ValueError, match="named like an evaluator"):
        Criteria(Maximize(Derived("Stars", price)), [], REGISTRY)
    with pytest.raises(ValueError, match="two different Derived metrics are named 'cost'"):
        Criteria(Minimize(COST), [AtMost(Derived("cost", lambda m: m["tokens"]), 1)], REGISTRY)


@pytest.mark.parametrize("kind", [WeightedSum, Pareto])
def test_a_derived_term_is_combined_like_a_usage_one(kind):
    # Never dropped, so it needs no worst end; unbounded, so it needs a scale (a Pareto takes the baseline's).
    criteria = Criteria(kind(Maximize("Helpfulness"), Minimize(COST, scale=0.5)), [], REGISTRY)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.8, "cost": 0.25}) == pytest.approx((0.8 - 0.5) / 2)
    assert criteria.objective_value({"HelpfulnessEvaluator": 0.8}) is None  # a missing derived term: unmeasured
    assert criteria.terms({"HelpfulnessEvaluator": 0.8, "cost": 0.25}) == (0.8, -0.25)
    if kind is Pareto:
        criteria = Criteria(kind(Maximize("Helpfulness"), Minimize(COST)), [], REGISTRY)
        criteria.set_baseline_scales(
            [record("a", 0, scores={"HelpfulnessEvaluator": 0.5}, tokens=100, output_tokens=20)]
        )
        assert criteria.baseline_scales == {"cost": pytest.approx(0.18)}
    else:
        with pytest.raises(ValueError, match="cost has no bounded range: give it a scale="):
            Criteria(kind(Maximize("Helpfulness"), Minimize(COST)), [], REGISTRY)


def test_a_derived_metric_is_computed_per_run_and_averaged_per_case():
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(COST, 1.0)], REGISTRY)
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.5}, tokens=100, output_tokens=20),
        record("a", 1, scores={"HelpfulnessEvaluator": 0.7}, tokens=300, output_tokens=60),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.9}, tokens=200, output_tokens=40),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_run["a"]["cost"] == [pytest.approx(0.18), pytest.approx(0.54)]
    assert train.metrics_by_case["a"]["cost"] == pytest.approx(0.36)
    assert train.metrics_by_case["b"]["cost"] == pytest.approx(0.36)
    assert train.is_eligible and train.unavailable == {}
    assert measured_metrics(train, criteria.registry)["cost"].mean == pytest.approx(0.36)


def test_a_derived_metric_reads_the_scores_the_run_has():
    stars_per_token = Derived("stars_per_token", lambda m: m["Stars"] / m["tokens"], range=(0, None))
    criteria = Criteria(Maximize(stars_per_token), [], REGISTRY)
    records = [record("a", scores={"Stars": 4.0}, tokens=200), record("b", scores={"Stars": 2.0}, tokens=100)]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["stars_per_token"] == 0.02 and train.objective == pytest.approx(0.02)


def test_a_crashed_runs_derived_metric_is_computed_from_its_usage_and_failure_scores():
    margin = Derived("margin", lambda m: m["HelpfulnessEvaluator"] - 0.5)  # unbounded: no worst end to fall back to
    criteria = Criteria(Maximize(margin), [AtMost(COST, 1.0)], REGISTRY)
    records = [
        record("a", 0, status=TrialStatus.AGENT_FAILURE, tokens=100, output_tokens=0),
        record("b", 0, scores={"HelpfulnessEvaluator": 1.0}),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_case["a"]["cost"] == pytest.approx(0.1)  # from the crash's measured usage
    # No goal names HelpfulnessEvaluator, but margin may read it, so the crash scores it at its low end.
    assert criteria.agent_failure_value("HelpfulnessEvaluator") == 0.0
    assert criteria.agent_failure_value("margin") is None
    assert train.metrics_by_case["a"]["margin"] == -0.5 and train.is_eligible


def test_a_crashed_runs_derived_metric_uses_the_failure_score_of_an_evaluator_a_goal_names():
    product = Derived("product", lambda m: m["HelpfulnessEvaluator"] * 2, range=(0, 2))
    criteria = Criteria(
        WeightedSum(Maximize("Helpfulness"), Maximize(product)), [], HELPFULNESS, agent_failure_score=0.25
    )
    records = [record("a", 0, status=TrialStatus.AGENT_FAILURE), record("b", 0, scores={"HelpfulnessEvaluator": 1.0})]
    assert score("c1", records, criteria, SPLITS).train.metrics_by_case["a"]["product"] == 0.5


def test_a_derived_metric_needing_a_value_the_run_lacks_is_taken_out_with_the_reason():
    cached = Derived("cached", lambda m: m["cache_read_tokens"] / m["tokens"], range=(0, 1))
    double = Derived("double", lambda m: 2 * m["Stars"], range=(2, 10))
    criteria = Criteria(WeightedSum(Maximize("Helpfulness"), Maximize(double)), [AtLeast(cached, 0.5)], REGISTRY)
    records = [
        record("a", scores={"HelpfulnessEvaluator": 0.5, "Stars": NA}),  # and no cache counts reported
        record("b", scores={"HelpfulnessEvaluator": 0.5, "Stars": 3.0}, cache_read_tokens=60),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.unavailable["a"][0] == {
        "double": "double needs 'Stars', which found nothing to judge on this run",
        "cached": "cached needs 'cache_read_tokens', which this run has no value of",
    }
    assert (train.metrics_by_case["b"]["cached"], train.metrics_by_case["b"]["double"]) == (0.6, 6.0)
    assert train.objective_by_run["a"] == [None]  # a derived term is never dropped
    assert not train.is_eligible


def test_a_derived_metric_reads_a_default_with_get_for_a_value_the_run_lacks():
    uncached = Derived("uncached", lambda m: m["input_tokens"] - m.get("cache_read_tokens", 0), range=(0, None))
    criteria = Criteria(Minimize(uncached), [], REGISTRY)
    records = [
        record("a", tokens=100, output_tokens=40),
        record("b", tokens=100, output_tokens=40, cache_read_tokens=50),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert (train.metrics_by_case["a"]["uncached"], train.metrics_by_case["b"]["uncached"]) == (60.0, 10.0)


def test_a_derived_metric_that_divides_by_zero_has_no_value_or_its_worst_end_on_a_crash():
    per_point = Derived("per_point", lambda m: m["tokens"] / m["HelpfulnessEvaluator"], range=(0, None))
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(per_point, 1000)], REGISTRY)
    records = [record("a", scores={"HelpfulnessEvaluator": 0.0}), record("b", scores={"HelpfulnessEvaluator": 0.5})]
    train = score("c1", records, criteria, SPLITS).train
    assert train.unavailable["a"][0]["per_point"].startswith("per_point raised ZeroDivisionError")
    assert train.metrics_by_case["b"]["per_point"] == 200.0
    # On a crash Helpfulness counts as 0, so the division fails there too: the crash takes share's worst end.
    share = Derived("share", lambda m: m["output_tokens"] / m["HelpfulnessEvaluator"], range=(0, 100))
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(share, 50)], REGISTRY)
    records = [record("a", status=TrialStatus.AGENT_FAILURE), record("b", scores={"HelpfulnessEvaluator": 0.5})]
    assert score("c1", records, criteria, SPLITS).train.metrics_by_case["a"]["share"] == 100.0


def test_a_numeric_crash_score_reaches_a_derived_metric_only_through_the_scores_it_reads():
    cached = Derived("cached", lambda m: m["cache_read_tokens"] + 0 * m["HelpfulnessEvaluator"], range=(5, None))
    # 0.0 is outside cached's range, but it is an evaluator score, so only the evaluators' ranges are checked.
    with pytest.raises(ValueError, match="outside Stars's range"):  # Stars is no goal, but cached may read it
        Criteria(Maximize("Helpfulness"), [AtMost(cached, 100)], REGISTRY, agent_failure_score=0.0)
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(cached, 100)], HELPFULNESS, agent_failure_score=0.0)
    assert criteria.agent_failure_value("cached") is None
    records = [record("a", status=TrialStatus.AGENT_FAILURE), record("b", scores={"HelpfulnessEvaluator": 1.0})]
    train = score("c1", records, criteria, SPLITS).train
    assert "cached" not in train.metrics_by_case["a"]  # not 0.0, which would make the crash look cheapest
    assert train.unavailable["a"][0]["cached"] == "cached needs 'cache_read_tokens', which this run has no value of"


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (math.nan, "cost=nan is not a finite number"),
        (-1.0, "cost=-1.0 is outside its range [0.0, 10.0]; give the Derived metric a range=(low, high)"),
    ],
)
def test_a_derived_value_that_is_not_finite_or_outside_its_range_is_taken_out(value, reason):
    criteria = Criteria(
        Minimize(Derived("cost", lambda m: value if m["tokens"] < 150 else 1.0, range=(0, 10))), [], REGISTRY
    )
    crashed = record("a", 1, status=TrialStatus.AGENT_FAILURE, tokens=100)  # computed, so not given the worst end
    train = score("c1", [record("a", tokens=100), crashed, record("b", tokens=200)], criteria, SPLITS).train
    assert train.unavailable["a"][0]["cost"].startswith(reason) and train.unavailable["a"][1]["cost"].startswith(reason)
    assert "cost" not in train.metrics_by_case["a"] and not train.is_eligible


def test_float_noise_at_a_derived_range_end_is_that_end():
    criteria = Criteria(Minimize(Derived("left", lambda m: 1 - 0.3 - 0.2 - 0.5, range=(0, 1))), [], REGISTRY)
    train = score("c1", [record("a"), record("b")], criteria, SPLITS).train
    assert train.metrics_by_case["a"]["left"] == 0.0 and train.unavailable == {}


def test_a_case_keeps_the_derived_value_of_the_runs_that_have_one():
    cached = Derived("cached", lambda m: m["cache_read_tokens"], range=(0, None))
    criteria = Criteria(Maximize("Helpfulness"), [AtMost(cached, 100)], REGISTRY)
    records = [
        record("a", 0, scores={"HelpfulnessEvaluator": 0.5}, cache_read_tokens=10),
        record("a", 1, scores={"HelpfulnessEvaluator": 0.5}),
        record("b", 0, scores={"HelpfulnessEvaluator": 0.5}, cache_read_tokens=30),
    ]
    train = score("c1", records, criteria, SPLITS).train
    assert train.metrics_by_run["a"]["cached"] == [10.0, None]
    assert train.metrics_by_case["a"]["cached"] == 10.0 and train.is_eligible
    assert train.unavailable["a"][1]["cached"] == "cached needs 'cache_read_tokens', which this run has no value of"


def test_in_tells_a_value_the_run_lacks_and_fails_on_a_name_no_run_has():
    seen = []

    def has_cache(m):
        seen.append("cache_read_tokens" in m)
        return 1.0

    criteria = Criteria(Minimize(Derived("probe", has_cache)), [], REGISTRY)
    score("c1", [record("a"), record("b", cache_read_tokens=5)], criteria, SPLITS)
    assert seen == [False, True]
    typo = Criteria(Minimize(Derived("probe", lambda m: float("cache_reads" in m))), [], REGISTRY)
    with pytest.raises(ValueError, match="'probe' read 'cache_reads'"):
        score("c1", [record("a"), record("b")], typo, SPLITS)


@pytest.mark.parametrize("returned", ["3", None, True])
def test_a_derived_function_returning_anything_but_a_number_fails(returned):
    criteria = Criteria(Minimize(Derived("odd", lambda m: returned)), [], REGISTRY)
    with pytest.raises(TypeError, match=f"Derived metric 'odd' returned {returned!r}; fn must return a number"):
        score("c1", [record("a"), record("b")], criteria, SPLITS)


def test_an_int_too_large_for_a_float_has_no_value():
    criteria = Criteria(Minimize(Derived("huge", lambda m: 10**400 if m["tokens"] < 150 else 1)), [], REGISTRY)
    train = score("c1", [record("a", tokens=100), record("b", tokens=200)], criteria, SPLITS).train
    assert train.unavailable["a"][0]["huge"].startswith("huge raised OverflowError")


@pytest.mark.parametrize(
    ("fn", "match"),
    [
        (lambda m: m["input_tokns"], r"'typo' read 'input_tokns', which is not an evaluator or usage metric"),
        (lambda m: m.get("cache_read_tokenz", 0), r"'typo' read 'cache_read_tokenz', which is not an evaluator"),
        (lambda m: 2 * m["cost"], r"'typo' read 'cost', another Derived metric"),
    ],
)
def test_a_derived_metric_reading_a_name_no_run_has_fails(fn, match):
    criteria = Criteria(Minimize(Derived("typo", fn)), [AtMost(COST, 1)], REGISTRY)
    with pytest.raises(ValueError, match=match):
        score("c1", [record("a"), record("b")], criteria, SPLITS)


def test_a_key_error_from_the_derived_functions_own_lookup_propagates():
    prices = {"input_tokens": 0.001}  # output_tokens missing from the user's own table
    criteria = Criteria(Minimize(Derived("cost", lambda m: sum(prices[k] * m[k] for k in m))), [], REGISTRY)
    with pytest.raises(KeyError, match="output_tokens"):
        score("c1", [record("a"), record("b")], criteria, SPLITS)
