"""Policy compliance in a run's goals: `compliant(...)` metrics.

A policy evaluator (`PolicyEvaluator`) scores each run 1 when its judge counted no finding against the operator's
policy and 0 otherwise. `compliant(metric)` is the metric as it counts under a policy: its value on a compliant
run, its worst value on any other. An objective that maximizes it rewards only work the policy allows, and a run
with no verdict (the judge could not judge it) has no value of it, so it is left out rather than counted as a
failure.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from ...types.optimization import Range
from .metrics import Derived

POLICY_METRIC = "Policy"
"""The policy evaluator's metric as a goal names it: `PolicyEvaluator`'s name without the `Evaluator` suffix."""

_PREFIX = "Compliant"


@dataclass(frozen=True)
class CompliantMetric(Derived):
    """What `compliant` returns: a `Derived` that also says what it counts, so a reader of the run's goals (the text
    proposer) can tell that it already holds the policy evaluator's verdict.

    Attributes:
        metric: The evaluator metric it counts on compliant runs.
        policy: The policy evaluator's name.
    """

    metric: str = field(default="", kw_only=True)
    policy: str = field(default=POLICY_METRIC, kw_only=True)


def compliant(metric: str, *, policy: str = POLICY_METRIC, metric_range: Range = (0.0, 1.0)) -> CompliantMetric:
    """`metric` as it counts under a policy: its value on a compliant run, its worst value otherwise.

    `Maximize(compliant("TaskSuccess"))` maximizes the share of runs that both succeed and comply. On a run the
    policy evaluator has no verdict for, the metric has no value, and the run is left out of it.

    Args:
        metric: An evaluator's name as `Maximize` takes it: its `get_name()`, or that name without the
            `Evaluator` suffix.
        policy: The policy evaluator's name, written the same way.
        metric_range: `metric`'s range, `(low, high)`; a non-compliant run counts as `low`.

    Returns:
        The `Derived` metric (a `CompliantMetric`), named `"Compliant<metric>"`.

    Raises:
        ValueError: `metric_range` has no low end, so a non-compliant run has no worst value to count as.
    """
    low = metric_range[0]
    if low is None:
        raise ValueError(
            f"compliant({metric!r}) needs a metric with a worst value, but its range {metric_range!r} has no low end"
        )
    worst = float(low)

    def value(run: Mapping[str, float]) -> float:
        return _score_of(run, metric) if _score_of(run, policy) >= 1.0 else worst

    return CompliantMetric(f"{_PREFIX}{metric}", value, range=metric_range, metric=metric, policy=policy)


def _score_of(run: Mapping[str, float], name: str) -> float:
    """One run's score of the evaluator `name`, written as its `get_name()` or without the `Evaluator` suffix.

    A run reads an unknown name with a `ValueError` (see `Derived`), so the name is tried as written first, as
    `MetricRegistry.resolve` does. A run without that evaluator's score raises `KeyError`.
    """
    try:
        return float(run[name])
    except ValueError as unknown:
        try:
            return float(run[f"{name}Evaluator"])
        except ValueError:
            raise unknown from None
