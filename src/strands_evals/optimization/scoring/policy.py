"""Policy compliance in a run's goals: `compliant(...)` metrics and the `Policy(...)` items of `constraints`.

A policy evaluator (`PolicyEvaluator`) scores each run 1 when its judge counted no finding against the operator's
policy and 0 otherwise. Two things follow from that score:

- `compliant(metric)` is the metric as it counts under a policy: its value on a compliant run, its worst value on
  any other. An objective that maximizes it rewards only work the policy allows, and a run with no verdict (the
  judge could not judge it) has no value of it, so it is left out rather than counted as a failure.
- A floor keeps the compliance rate itself from falling: `AtLeast(policy, baseline_offset=DEFAULT_FLOOR_OFFSET)`.

`Policy(...)` items among an optimizer's `constraints` ask for both (`with_policy`): `compliant(...)` takes the
place of each evaluator metric the objective maximizes, and the floor is added unless the user wrote their own
constraint on the policy metric.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ...types.optimization import Range
from .metrics import Derived, MetricRegistry
from .objectives import AtLeast, Constraint, Maximize, Minimize, Objective, Pareto, WeightedSum

POLICY_METRIC = "Policy"
"""The policy evaluator's metric as a goal names it: `PolicyEvaluator`'s name without the `Evaluator` suffix."""

# How far below the baseline's compliance rate the pick may fall. A constraint counts as met only at
# P(met) >= feasibility_threshold, so a floor at the baseline itself would reject a candidate that merely equals it.
DEFAULT_FLOOR_OFFSET = -0.05
_PREFIX = "Compliant"


@dataclass(frozen=True)
class Policy:
    """A rule of the operator's policy, among an optimizer's `constraints`.

    E.g. `constraints=[AtMost("tokens", 4000), Policy("Never state a fee that no tool result gives.")]`. It is
    not a bound on a metric's mean, as `AtMost` and `AtLeast` are. `Policy` items turn policy evaluation on for
    the run:

    - A `PolicyEvaluator` judges every run against the items' texts and the agent's own texts: its system prompt,
      and each tunable text as the baseline has it. When the experiment has a `PolicyEvaluator`, that one judges,
      with its own rules, and the items carry no text.
    - Each evaluator metric the objective maximizes counts only on runs found compliant (`compliant`), and the
      compliance rate may not fall more than 0.05 below the baseline's, unless a constraint bounds the policy
      metric itself.
    - A text proposer (`Reflection`) is given the policy and each run's findings, and a text it submits that
      breaks the policy is refused before any run uses it.

    `Policy()`, with no text, does the same for an agent whose own texts are the whole policy.

    A `Policy` item is for a rule that takes judgment to check, such as "get an explicit yes before any change".
    A rule that code can verify belongs in a numeric constraint or a deterministic evaluator, e.g.
    `AtMost("model_calls", 8)`.

    Attributes:
        text: The rule in the operator's words, a sentence or a whole policy document, used verbatim; empty for
            no rule beyond the agent's own texts.
    """

    text: str = ""

    def __post_init__(self) -> None:
        """Check the text.

        Raises:
            TypeError: `text` is not a string.
            ValueError: `text` is given and blank.
        """
        if not isinstance(self.text, str):
            raise TypeError(f"Policy takes the rule as a text, got {type(self.text).__name__}")
        if self.text and not self.text.strip():
            raise ValueError("Policy text is blank; leave it out for no rule beyond the agent's own texts")

    def __str__(self) -> str:
        """E.g. `"Policy('Never state a fee that no tool result gives.')"`, or `"Policy()"`; stored in `run.json`."""
        return f"Policy({self.text!r})" if self.text else "Policy()"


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


def with_policy(
    objective: Objective | None,
    constraints: Sequence[Constraint],
    registry: MetricRegistry,
    *,
    policy: str = POLICY_METRIC,
    floor_offset: float = DEFAULT_FLOOR_OFFSET,
) -> tuple[Objective, tuple[Constraint, ...], tuple[str, ...]]:
    """The objective and constraints of a run with `Policy(...)` items.

    Each `Maximize` of an evaluator metric (other than the policy's own) becomes a `Maximize` of its `compliant`
    form, with the same weight and scale. `Minimize` terms, `Derived` targets, usage metrics and the user's
    constraints stay as written. With no objective, every evaluator but the policy's is maximized in its compliant
    form (the policy's own score when it is the only evaluator). A floor on the policy metric is added unless a
    constraint already names it.

    Args:
        objective: The objective as the user gave it; None for the default.
        constraints: The constraints as the user gave them.
        registry: The run's evaluators and their ranges, the policy evaluator included.
        policy: The policy evaluator's name, as a goal names it.
        floor_offset: The default floor, relative to the baseline's compliance rate.

    Returns:
        The objective, the constraints, and the names of the evaluator metrics now counted in their compliant form.
    """
    policy = registry.resolve(policy)
    wrapped: list[str] = []

    def under_policy(term: Maximize | Minimize) -> Maximize | Minimize:
        if not isinstance(term, Maximize) or term.derived is not None or registry.is_usage(term.metric):
            return term
        name = registry.resolve(term.metric)
        if name == policy or registry.range(name)[0] is None:
            return term
        wrapped.append(name)
        return Maximize(
            compliant(name, policy=policy, metric_range=registry.range(name)), weight=term.weight, scale=term.scale
        )

    if objective is None:
        others = [name for name in registry.evaluators if name != policy]
        terms = [Maximize(name) for name in others] or [Maximize(policy)]
        objective = terms[0] if len(terms) == 1 else WeightedSum(*terms)
    if isinstance(objective, (WeightedSum, Pareto)):
        objective = type(objective)(*(under_policy(term) for term in objective.objectives))
    else:
        objective = under_policy(objective)

    bounded = [c for c in constraints if c.derived is None and not registry.is_usage(c.metric)]
    if any(_resolves_to(registry, c.metric, policy) for c in bounded):
        return objective, tuple(constraints), tuple(wrapped)
    return objective, (*constraints, AtLeast(policy, baseline_offset=floor_offset)), tuple(wrapped)


def _resolves_to(registry: MetricRegistry, name: str, target: str) -> bool:
    """Whether `name` is `target` in the registry; an unknown name is not (`Criteria` reports it)."""
    try:
        return registry.resolve(name) == target
    except ValueError:
        return False
