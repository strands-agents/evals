"""Objectives, constraints, and turning trials into scores."""

from __future__ import annotations

import copy
import math
import numbers
import statistics
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, TypeVar

from scipy import stats

from ...evaluators.evaluator import Evaluator
from ...types.evaluation_report import EvaluationReport
from ...types.optimization import (
    CandidateScores,
    CaseSplit,
    Measured,
    Range,
    SplitName,
    SplitScores,
    TrialRecord,
    TrialStatus,
    Usage,
    near,
)
from .metrics import USAGE_METRICS, Derived, MetricRegistry

MetricTarget = str | Evaluator | type[Evaluator] | Derived
_BoundT = TypeVar("_BoundT", bound="_Bound")


@dataclass(frozen=True, init=False)
class _Direction:
    """One metric to maximize or minimize; `weight` and `scale` are read only inside `WeightedSum` or `Pareto`."""

    metric: str
    weight: float
    scale: float | None
    derived: Derived | None = field(default=None, compare=False, repr=False)

    def __init__(self, target: MetricTarget, /, *, weight: float = 1.0, scale: float | None = None):
        """Name the metric; an evaluator instance resolves via `get_name()`, a class via `get_type_name()`.

        Names are checked against the run's evaluators when the `Optimizer` is built. A `Derived` target is
        named by its `name` and kept as `derived`, so `Criteria` registers it.

        Args:
            target: A metric name, an evaluator class, an evaluator instance, or a `Derived` metric.
            weight: Relative importance inside `WeightedSum` or `Pareto`.
            scale: The size of a meaningful change, so metrics in different units combine; None means the
                metric's range width (1.0 for a 0-1 evaluator). For an unbounded metric (every usage metric),
                None inside `Pareto` means the baseline's train mean (its absolute value); inside `WeightedSum`
                such a metric needs `scale=`.

        Raises:
            TypeError: `weight` or `scale` is not a number.
            ValueError: `weight` or `scale` is not a finite number > 0.
        """
        object.__setattr__(self, "metric", _metric_name(target))
        object.__setattr__(self, "derived", target if isinstance(target, Derived) else None)
        object.__setattr__(self, "weight", _positive("weight", weight))
        object.__setattr__(self, "scale", None if scale is None else _positive("scale", scale))

    def __str__(self) -> str:
        """E.g. `"Minimize(tokens, scale=1000)"`; stored in `run.json`."""
        settings = [self.metric]
        if self.weight != 1.0:
            settings.append(f"weight={_number(self.weight)}")
        if self.scale is not None:
            settings.append(f"scale={_number(self.scale)}")
        return f"{type(self).__name__}({', '.join(settings)})"


class Maximize(_Direction):
    """Maximize a metric, e.g. `Maximize("Helpfulness")`."""


class Minimize(_Direction):
    """Minimize a metric, e.g. `Minimize("tokens")`."""


@dataclass(frozen=True, init=False)
class _Combination:
    """Two or more objectives combined; `WeightedSum` and `Pareto` differ in how search ties, the proposers, and
    the end phase treat them."""

    objectives: tuple[Maximize | Minimize, ...]

    def __init__(self, *objectives: Maximize | Minimize):
        """Combine objectives; each objective's `weight` sets its share.

        Args:
            *objectives: At least one `Maximize` or `Minimize`.

        Raises:
            TypeError: No objectives, or one that isn't a `Maximize` / `Minimize`.
            ValueError: The same target string twice, or, in a `WeightedSum` of two or more objectives, a usage
                metric name without `scale=`. `Criteria`
                repeats both checks on resolved names and ranges (an evaluator with an unbounded
                `score_range`, `"Helpfulness"` next to `HelpfulnessEvaluator`).
        """
        # A combination of one objective is that objective, so it needs no scale to combine with others; a Pareto
        # takes an unbounded metric's scale from the baseline.
        _check_terms(type(self).__name__, objectives, need_scale=len(objectives) > 1 and not isinstance(self, Pareto))
        object.__setattr__(self, "objectives", tuple(objectives))

    def __str__(self) -> str:
        """E.g. `"WeightedSum(Maximize(Helpfulness), Minimize(tokens, scale=1000))"`; stored in `run.json` and
        compared on resume."""
        return f"{type(self).__name__}({', '.join(str(o) for o in self.objectives)})"


class WeightedSum(_Combination):
    """Several objectives as one number: per case, the weighted mean of each term's distance from its worst end.

    Each term is (oriented value - worst end) / scale: a bounded term goes from 0 at its worst end to 1 at
    its best with the default scale, whatever its range or direction; a term with no worst end (e.g.
    `Minimize("tokens")`) is its oriented value / scale.
    `WeightedSum(Maximize("Helpfulness"), Minimize("tokens", scale=1000))` makes 1,000 tokens worth
    as much as the whole 0-1 Helpfulness range. Per case, N/A evaluator terms drop and the remaining
    evaluator weights are rescaled to the same total; usage terms, `Derived` terms, and evaluator terms with
    no worst end (a `score_range` open on the worse side) are never rescaled. All the other evaluator terms
    N/A, or any usage, `Derived`, or no-worst-end term unmeasured, leaves the case unmeasured. A crashed run
    has no value for an evaluator with no worst end (unless `agent_failure_score` is a number), so it leaves
    that run and its case's objective unmeasured, and a case whose every run crashed leaves the candidate
    ineligible. An unbounded metric needs `scale=`, the exchange rate between the terms. A `WeightedSum` of
    one objective is that objective.
    """


class Pareto(_Combination):
    """Several objectives optimized jointly; one champion ships, and the front is reported.

    `Pareto(Maximize("Helpfulness", weight=2), Minimize("tokens", scale=1000))`. The front is the candidates
    no other one beats on every objective. Candidates are ranked by the weighted gain, `WeightedSum`'s value
    with each objective's own `weight` and `scale`, and the champion is the validated front's highest-gain
    member (the baseline when nothing feasible beats it); every front member is tested against the
    baseline. Constraints only filter candidates; they are never front dimensions. An unbounded metric
    given without `scale=` (`Minimize("tokens")`) takes as its scale the absolute value of the baseline's
    mean on train, set once when the baseline is scored (1 when that mean is 0). The front doesn't depend
    on scales, but the ranking and the champion do: with equal weights, using 10% more tokens than the
    baseline counts as much as 0.1 of a 0-1 score. Give `scale=` to set that exchange rate yourself, and
    always for a metric that can be negative or positive (a `score_range` reaching below and above 0),
    whose baseline mean can be near 0 and make its term outweigh the others. A `Pareto` of one objective is
    that objective.
    """


Objective = Maximize | Minimize | WeightedSum | Pareto


@dataclass(frozen=True, init=False)
class _Bound:
    """A bound on one metric's mean; during the search it only ranks, at the final pick it decides.

    The bound is a number, or is set from the baseline's measured mean: on train once the baseline is scored, for
    the search, and again on validation for the final pick; plus `baseline_offset`, or times `baseline_ratio` (for
    metrics that are > 0). A constraint counts as met only at P(met) >= `feasibility_threshold`, so leave room for
    noise between the baseline and its bound.

    Attributes:
        metric: The metric's name.
        baseline_offset: Added to the baseline's mean; None for a fixed bound or a ratio.
        baseline_ratio: Multiplies the baseline's mean; None for a fixed bound or an offset.
        baseline: The baseline's mean the bound was set from; None for a fixed bound, or before it is set.
    """

    metric: str
    baseline_offset: float | None
    baseline_ratio: float | None
    baseline: float | None
    _bound: float | None
    derived: Derived | None = field(default=None, compare=False, repr=False)

    def __init__(
        self,
        target: MetricTarget,
        /,
        bound: float | None = None,
        *,
        baseline_offset: float | None = None,
        baseline_ratio: float | None = None,
    ):
        """Name the metric as in `Maximize`, and give exactly one of `bound`, `baseline_offset`, `baseline_ratio`.

        Args:
            target: A metric name, an evaluator class, an evaluator instance, or a `Derived` metric.
            bound: The limit on the mean; by position or keyword (`AtMost("tokens", bound=4000)`).
            baseline_offset: The limit is the baseline's mean plus this (negative for below it).
            baseline_ratio: The limit is the baseline's mean times this, > 0.

        Raises:
            TypeError: Not exactly one of the three is given, or the one given is not a finite number.
            ValueError: `baseline_ratio` is not > 0.
        """
        name = type(self).__name__
        given = {
            k: v
            for k, v in (("bound", bound), ("baseline_offset", baseline_offset), ("baseline_ratio", baseline_ratio))
            if v is not None
        }
        if len(given) != 1:
            raise TypeError(
                f"{name} takes exactly one of bound, baseline_offset, baseline_ratio, got "
                f"{', '.join(given) if given else 'none'}"
            )
        ((kind, value),) = given.items()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TypeError(f"{name} {kind} must be a finite number, got {value!r}")
        if kind == "baseline_ratio" and value <= 0:
            raise ValueError(f"{name} baseline_ratio must be > 0, got {value!r}")
        object.__setattr__(self, "metric", _metric_name(target))
        object.__setattr__(self, "derived", target if isinstance(target, Derived) else None)
        object.__setattr__(self, "baseline_offset", float(value) if kind == "baseline_offset" else None)
        object.__setattr__(self, "baseline_ratio", float(value) if kind == "baseline_ratio" else None)
        object.__setattr__(self, "baseline", None)
        object.__setattr__(self, "_bound", float(value) if kind == "bound" else None)

    @property
    def bound(self) -> float:
        """The limit on the mean.

        Raises:
            RuntimeError: The bound is set from the baseline, which hasn't been scored yet.
        """
        if self._bound is None:
            raise RuntimeError(f"{self}: the bound is set from the baseline's mean, which hasn't been measured yet")
        return self._bound

    @property
    def is_relative(self) -> bool:
        """The bound is set from the baseline (`baseline_offset` or `baseline_ratio`)."""
        return self.baseline_offset is not None or self.baseline_ratio is not None

    def at_baseline(self: _BoundT, mean: float) -> _BoundT:
        """This constraint with its bound set from the baseline's mean; a fixed bound is returned as is."""
        if not self.is_relative:
            return self
        if self.baseline_offset is not None:
            bound = mean + self.baseline_offset
        else:
            assert self.baseline_ratio is not None
            bound = mean * self.baseline_ratio
        return self._copy(baseline=float(mean), _bound=float(bound))

    def _copy(self: _BoundT, **fields: object) -> _BoundT:
        clone = object.__new__(type(self))
        for name in ("metric", "baseline_offset", "baseline_ratio", "baseline", "_bound", "derived"):
            object.__setattr__(clone, name, fields.get(name, getattr(self, name)))
        return clone

    def __str__(self) -> str:
        """E.g. `"tokens <= 4000"`, `"tokens <= baseline * 1.2"`, or once set `"tokens <= 1800 (baseline 1500 * 1.2)"`.

        The unset form is stored in `run.json`.
        """
        operator = "<=" if isinstance(self, AtMost) else ">="
        if not self.is_relative:
            return f"{self.metric} {operator} {_number(self.bound)}"
        if self.baseline_ratio is not None:
            relation = f"* {_number(self.baseline_ratio)}"
        else:
            offset = self.baseline_offset
            assert offset is not None
            relation = f"{'-' if offset < 0 else '+'} {_number(abs(offset))}"
        if self._bound is None:
            return f"{self.metric} {operator} baseline {relation}"
        return f"{self.metric} {operator} {self._bound:.6g} (baseline {self.baseline:.6g} {relation})"


class AtMost(_Bound):
    """The metric's mean must not exceed the bound.

    E.g. `AtMost("tokens", 4000)`, or set from the baseline: `AtMost("tokens", baseline_ratio=1.2)`.
    """


class AtLeast(_Bound):
    """The metric's mean must not fall below the bound.

    E.g. `AtLeast("Correctness", 0.8)`, or set from the baseline: `AtLeast("Correctness", baseline_offset=-0.1)`.
    """


Constraint = AtMost | AtLeast


@dataclass(frozen=True)
class _Term:
    """One objective term, resolved: its metric, direction, weight in the combination, scale, and offset.

    `is_required` marks a term a case can't be valued without: a usage metric (tokens, seconds, ...), a
    `Derived` metric, or an evaluator whose range has no end on its worse side. When another term is missing
    on a case, its weight is never rescaled, and when it is missing itself, the case is left unmeasured. Only
    the other evaluator terms are dropped on a case.

    `offset` is the term's oriented worst end (the range's low end under `Maximize`, minus its high end
    under `Minimize`), subtracted before dividing by `scale`, so every bounded term of a combination
    spans 0 at worst to 1 at best (with the default scale). 0 for a lone objective and for a term whose
    worst end is unbounded (usage metrics under `Minimize`, evaluators open on their worse side).

    `scale` is None for a term that takes the baseline's mean, until `Criteria.set_baseline_scales` sets it.
    """

    metric: str
    maximize: bool
    weight: float
    scale: float | None
    is_required: bool
    offset: float = 0.0


class Criteria:
    """The objective plus the constraints; names resolve through the registry at construction.

    Attributes:
        objective: What to optimize, the default filled in, every metric name resolved (a `Derived` metric to
            its name; `registry` holds it).
        constraints: The constraints, metric names resolved.
        registry: The run's metric registry, with the goals' `Derived` metrics added.
        agent_failure_score: What an `agent_failure` run's evaluator metrics count as.
        feasibility_threshold: The P(met) threshold a constraint needs to count as met (not a fraction of cases);
            read by the ranking, the candidate label, and the final pick.
        goal_metrics: The metrics the score model fits, one model each: the objective's metrics, then the
            constraints' metrics, each once, in that order.
        is_pareto: The objective is a `Pareto` of two or more objectives, so the end phase works from the front.
        baseline_scaled_metrics: Under a `Pareto`, its unbounded metrics given without `scale=`, whose scales
            `set_baseline_scales` sets from the baseline; empty otherwise.
    """

    objective: Objective
    constraints: tuple[Constraint, ...]
    registry: MetricRegistry
    agent_failure_score: Literal["worst"] | float | None
    feasibility_threshold: float
    goal_metrics: tuple[str, ...]
    is_pareto: bool
    baseline_scaled_metrics: tuple[str, ...]

    def __init__(
        self,
        objective: Objective | None,
        constraints: Sequence[Constraint],
        registry: MetricRegistry,
        *,
        agent_failure_score: Literal["worst"] | float | None = "worst",
        feasibility_threshold: float = 0.9,
    ):
        """`objective=None` means maximize the mean of every evaluator's score.

        `agent_failure_score` is what an `agent_failure` run's evaluator metrics count
        as: "worst" = each evaluator metric's worst end for the goals that use it (0 for a 0-1 score
        maximized), a number = that score, None = missing data. Infrastructure and evaluator failures are
        always missing. Usage metrics have no worst end, so a crashed run's usage counts as measured.

        Args:
            objective: What to optimize; None means the mean of every evaluator's score.
            constraints: Bounds every shipped candidate must meet.
            registry: Resolves the metric names and gives their ranges. A goal given a `Derived` metric adds
                it (`Criteria.registry` is then a copy with it), so every goal can name it.
            agent_failure_score: What an `agent_failure` run's evaluator metrics count as.
            feasibility_threshold: The P(met) threshold a constraint needs
                (`Optimizer(feasibility_threshold=)`), 0 < x < 1.

        Raises:
            ValueError: A metric name is unknown or ambiguous; a `Derived` metric named like an evaluator, a
                usage metric, or a different `Derived` metric; inside a `WeightedSum` or `Pareto`, the same
                metric twice after resolution; inside a `WeightedSum`, a metric with an unbounded range and no
                `scale=` (a `Pareto` takes the baseline's mean); a lone
                `Maximize` / `Minimize` with a non-default `weight` or `scale` (read only inside a
                `WeightedSum` or `Pareto`, so it would be silently ignored); `feasibility_threshold` outside (0, 1);
                no objective and no evaluators to default to; `agent_failure_score` that isn't "worst", a finite
                number, or None, or a number outside the range of an evaluator a goal uses.
            TypeError: `objective` or a constraint of an unknown type.

        A `WeightedSum` or `Pareto` of one objective is unwrapped to that objective, so it follows the lone
        objective's rule (no `weight=` / `scale=`).
        """
        if not 0 < feasibility_threshold < 1:
            raise ValueError(f"feasibility_threshold must lie in (0, 1), got {feasibility_threshold!r}")
        if not (
            agent_failure_score is None
            or agent_failure_score == "worst"
            or (
                isinstance(agent_failure_score, (int, float))
                and not isinstance(agent_failure_score, bool)
                and math.isfinite(agent_failure_score)
            )
        ):
            raise ValueError(
                f'agent_failure_score must be "worst", a finite number, or None, got {agent_failure_score!r}'
            )
        derived = _derived_metrics(objective, constraints)
        if derived:
            registry = MetricRegistry(
                {name: registry.range(name) for name in registry.evaluators}, [*registry.derived, *derived]
            )
        self.registry = registry
        self.agent_failure_score = agent_failure_score
        self.feasibility_threshold = feasibility_threshold
        self.objective = self._resolve_objective(objective)
        self.constraints = tuple(self._resolve_constraint(c) for c in constraints)
        self.is_pareto = isinstance(self.objective, Pareto)
        self._terms = self._build_terms(self.objective)
        # Fixed by the objective (rebuilt once by set_baseline_scales); computed ahead, since objective_value runs
        # for every run, case, and fit estimate.
        self._droppable_terms = tuple(t for t in self._terms if not t.is_required)
        self._required_terms = tuple(t for t in self._terms if t.is_required)
        self._total_weight = sum(t.weight for t in self._terms)
        self._droppable_weight = sum(t.weight for t in self._droppable_terms)
        self.baseline_scaled_metrics = tuple(t.metric for t in self._terms if t.scale is None)
        self._baseline_scales: dict[str, float] = {}
        self.goal_metrics = tuple(dict.fromkeys([t.metric for t in self._terms] + [c.metric for c in self.constraints]))
        if isinstance(agent_failure_score, (int, float)):
            # A Derived metric may read any evaluator, so a crash must give each one a value.
            for name in registry.evaluators if registry.derived else self.goal_metrics:
                if name in registry.evaluators and not _in_range(agent_failure_score, registry.range(name)):
                    low, high = registry.range(name)
                    raise ValueError(
                        f"agent_failure_score={agent_failure_score!r} is outside {name}'s range [{low}, {high}]; "
                        'use agent_failure_score="worst" to score each evaluator at its own worst end'
                    )
        # Computed once: read for every evaluator of every crashed run.
        self._agent_failure_values = {
            name: self._compute_agent_failure_value(name)
            for name in (*registry.evaluators, *(d.name for d in registry.derived))
        }

    def agent_failure_value(self, metric: str) -> float | None:
        """What an `agent_failure` run counts as for one evaluator or `Derived` metric.

        Under `agent_failure_score="worst"`: the range's low end when every goal on the metric is a `Maximize` or
        `AtLeast`, the high end when every one is a `Minimize` or `AtMost`; None when that end is unbounded,
        the goals disagree, or no goal uses the metric (an evaluator no goal uses takes its low end once a
        `Derived` metric is registered, since `fn` may read it). A number gives that number, or None for a metric
        no goal uses whose range doesn't contain it (outside a goal metric's range, or any evaluator's once a
        `Derived` metric is registered, `Criteria` raises); None
        gives None. Usage metrics always give None (a crash's usage is measured, not scored). A crashed run
        can't tell which evaluators would have found nothing to judge, so it scores an evaluator that
        another run of the case found N/A too. A `Derived` metric is computed from the crashed run's values
        when it can be; this value stands in only when it can't, and only under "worst" (a number is an
        evaluator score, which reaches a derived metric through the scores it reads, so it gives None).

        Raises:
            KeyError: `metric` is not a resolved metric.
        """
        self.registry.range(metric)  # raises KeyError for an unknown metric
        return self._agent_failure_values.get(metric)  # usage metrics aren't in it: None

    def _compute_agent_failure_value(self, metric: str) -> float | None:
        """`agent_failure_value` for one evaluator or derived metric, computed once in `__init__`."""
        low, high = self.registry.range(metric)
        if self.agent_failure_score is None:
            return None
        if self.agent_failure_score != "worst":
            if self.registry.is_derived(metric):
                return None
            score = float(self.agent_failure_score)
            return score if _in_range(score, (low, high)) else None
        wants = {"max" if t.maximize else "min" for t in self._terms if t.metric == metric}
        wants |= {"max" if isinstance(c, AtLeast) else "min" for c in self.constraints if c.metric == metric}
        # An evaluator only a Derived reads has no goal direction; scores are higher-is-better, so its worst is low.
        if wants == {"max"} or (not wants and self.registry.derived and not self.registry.is_derived(metric)):
            return low
        if wants == {"min"}:
            return high
        return None

    @property
    def baseline_scales(self) -> dict[str, float]:
        """The scales `set_baseline_scales` set, metric -> scale (a copy); empty until then."""
        return dict(self._baseline_scales)

    def set_baseline_scales(self, records: Sequence[TrialRecord]) -> None:
        """Set the scales in `baseline_scaled_metrics` from the baseline's train records.

        The optimizer calls it once, after the baseline's train runs and before any `objective_value` (which
        raises until then).

        Each is the absolute value of the baseline's mean (over cases, of each case's mean over its runs, as
        `score` measures them), set once so every case, run, and split is valued on one scale. A mean of 0 (up
        to float noise) gives 1, with a warning; a metric with no value gives 1. Does nothing when
        `baseline_scaled_metrics` is empty.

        Args:
            records: The baseline's train trial records.

        Raises:
            RuntimeError: The scales were already set.
        """
        if not self.baseline_scaled_metrics:
            return
        if self._baseline_scales:
            raise RuntimeError(f"the baseline's scales are already set: {self._baseline_scales}")
        runs_by_case, _, _ = _case_metrics(records, self)
        scales = {}
        for metric in self.baseline_scaled_metrics:
            case_means = [
                statistics.fmean(values)
                for runs in runs_by_case.values()
                if (values := [v for v in runs[metric] if v is not None])
            ]
            mean = statistics.fmean(case_means) if case_means else None
            if mean is not None and near(mean, 0.0):
                warnings.warn(
                    f"{metric}'s mean on the baseline's train cases is {mean:.3g}, so its scale in the Pareto is 1; "
                    "give it a scale= (the size of a meaningful change)",
                    UserWarning,
                    stacklevel=2,
                )
            scales[metric] = 1.0 if mean is None or near(mean, 0.0) else abs(mean)
        self._baseline_scales = scales
        self._terms = tuple(replace(t, scale=scales[t.metric]) if t.scale is None else t for t in self._terms)
        self._droppable_terms = tuple(t for t in self._terms if not t.is_required)
        self._required_terms = tuple(t for t in self._terms if t.is_required)

    def objective_value(self, metrics: Mapping[str, float]) -> float | None:
        """The objective from per-metric values, always higher-is-better (`Minimize` negates).

        A lone `Maximize` / `Minimize` gives the metric's value. `WeightedSum` and `Pareto` give the weighted
        mean (each objective's `weight`) of each term's oriented value minus its worst end, over its scale:
        0 to 1 for a bounded term with the default scale, whatever its range or direction, so an N/A term
        dropped on a case counts as scoring like the measured ones instead of moving the level. The worst end
        is fixed by the range, and every scale is fixed before the first value (a scale taken from the
        baseline by `set_baseline_scales`), so every case, run, and split is on one scale. Applied to
        measured values (per case or per run, measured means, the test report) and, by the ranking, to each
        goal metric's estimate from a fit, never to a fitted scalar.
        None when the values leave it unmeasured.

        Raises:
            RuntimeError: A scale taken from the baseline isn't set yet.
        """
        if self.baseline_scaled_metrics and not self._baseline_scales:
            raise RuntimeError(
                f"the scales of {list(self.baseline_scaled_metrics)} come from the baseline and aren't set yet; call "
                "set_baseline_scales with the baseline's train records first"
            )
        # A missing droppable term (an evaluator with a worst end) drops, its weight spread over the measured
        # droppable terms; a missing required term (usage, `Derived`, or no worst end) leaves the value
        # unmeasured: rescaling a cost up would swamp the scores, and an evaluator with no worst end has no level
        # the others could stand in for.
        if any(t.metric not in metrics for t in self._required_terms):
            return None
        # Weights are > 0, so 0 means no droppable term is measured.
        measured_weight = sum(t.weight for t in self._droppable_terms if t.metric in metrics)
        if self._droppable_terms and measured_weight == 0:
            return None
        rescale = self._droppable_weight / measured_weight if measured_weight else 1.0
        total = 0.0
        for term in self._terms:
            if term.metric not in metrics:
                continue
            assert term.scale is not None  # checked above
            weight = term.weight if term.is_required else term.weight * rescale
            total += weight * (_oriented(term, metrics[term.metric]) - term.offset) / term.scale
        return total / self._total_weight

    def terms(self, metrics: Mapping[str, float]) -> tuple[float, ...] | None:
        """Each objective term's value, oriented higher-is-better, in objective order; None when one is unmeasured.

        What Pareto dominance compares; one value for a lone objective.
        """
        if any(t.metric not in metrics for t in self._terms):
            return None
        return tuple(_oriented(t, metrics[t.metric]) for t in self._terms)

    def unmet_constraints(self, metrics: Mapping[str, float]) -> list[str]:
        """One sentence per constraint not met by `metrics`; a constraint whose metric is missing is never measured.

        `metrics` maps metric name -> mean, as `objective_value` and `terms` take it. Worded as
        `CandidateLabel.unmet_constraints`, which is this called on `Assessment.adjusted_means` when the
        ranking assessed by measured means.
        """
        sentences = []
        for constraint in self.constraints:
            if constraint.metric not in metrics:
                sentences.append(f"{constraint}: never measured")
                continue
            mean = metrics[constraint.metric]
            excess = mean - constraint.bound if isinstance(constraint, AtMost) else constraint.bound - mean
            # A mean equal to the bound up to float noise (0.1 + 0.2 against 0.3) is met.
            if excess > 0 and not near(mean, constraint.bound):
                sentences.append(f"{constraint}: mean {mean:.4g} violates by {excess:.4g}")
        return sentences

    @property
    def has_baseline_constraints(self) -> bool:
        """Some constraint's bound is set from the baseline and isn't set yet (`at_baseline` sets it)."""
        return any(c.is_relative and c.baseline is None for c in self.constraints)

    def at_baseline(self, means: Mapping[str, float]) -> Criteria:
        """These criteria with each baseline constraint's bound set from the baseline's mean of its metric.

        Args:
            means: Metric name -> the baseline's measured mean (on train for the search, on validation for the
                final pick).

        Raises:
            KeyError: A baseline constraint's metric has no mean.
        """
        pinned = copy.copy(self)
        pinned.constraints = tuple(c.at_baseline(means[c.metric]) if c.is_relative else c for c in self.constraints)
        return pinned

    def _resolve_objective(self, objective: Objective | None) -> Objective:
        """The objective as the run uses it: the default filled in, metric names resolved, and checked.

        None becomes the mean of every evaluator's score; a `WeightedSum` or `Pareto` of one objective becomes that
        objective; each name becomes the registry's (`"Helpfulness"` -> `"HelpfulnessEvaluator"`). Raises
        the `ValueError`s listed in `__init__` (a lone objective with `weight=` / `scale=`, a metric twice
        after resolution, an unbounded metric without `scale=` in a `WeightedSum`).
        """
        defaulted = objective is None
        if objective is None:
            if not self.registry.evaluators:
                raise ValueError("nothing to optimize: give an objective, or evaluators to maximize")
            objective = WeightedSum(*(Maximize(name) for name in self.registry.evaluators))
        if isinstance(objective, _Combination) and len(objective.objectives) == 1:
            objective = objective.objectives[0]
        if isinstance(objective, (Maximize, Minimize)):
            if objective.weight != 1.0 or objective.scale is not None:
                raise ValueError(
                    f"{objective}: weight= and scale= are read only when two or more objectives are combined in a "
                    "WeightedSum or Pareto, so a single objective would ignore them; drop them"
                )
            return type(objective)(self.registry.resolve(objective.metric))
        if isinstance(objective, _Combination):
            resolved = [
                type(o)(self.registry.resolve(o.metric), weight=o.weight, scale=o.scale) for o in objective.objectives
            ]
            combined = type(objective)(*resolved)  # repeats the same-metric check on resolved names
            if isinstance(combined, Pareto):
                return combined  # an unbounded metric without scale= takes the baseline's mean
            for o in resolved:
                if o.scale is None and _width(self.registry.range(o.metric)) is None:
                    if defaulted:
                        raise ValueError(
                            f"{o.metric} has no bounded range, so the default objective (the mean of every "
                            "evaluator's score) can't include it; give objective=, e.g. WeightedSum(..., "
                            f"Maximize({o.metric!r}, scale=...))"
                        )
                    raise ValueError(
                        f"{o.metric} has no bounded range: give it a scale= (the size of a meaningful "
                        "change) so it can be combined in the WeightedSum"
                    )
            return combined
        raise TypeError(f"objective must be Maximize, Minimize, WeightedSum, or Pareto, got {type(objective).__name__}")

    def _resolve_constraint(self, constraint: Constraint) -> Constraint:
        if not isinstance(constraint, (AtMost, AtLeast)):
            raise TypeError(f"constraints must be AtMost or AtLeast, got {type(constraint).__name__}")
        return constraint._copy(metric=self.registry.resolve(constraint.metric))

    def _build_terms(self, objective: Objective) -> tuple[_Term, ...]:
        if isinstance(objective, (Maximize, Minimize)):
            # A lone term isn't combined, so its weight and scale never matter.
            return (
                _Term(
                    objective.metric,
                    isinstance(objective, Maximize),
                    1.0,
                    1.0,
                    _is_required(self.registry, objective.metric),
                ),
            )
        terms = []
        for o in objective.objectives:
            low, high = self.registry.range(o.metric)
            # None (an unbounded metric under Pareto) until the baseline's mean sets it; a WeightedSum rejected it.
            scale = o.scale if o.scale is not None else _width((low, high))
            maximize = isinstance(o, Maximize)
            # Anchored at the worst end, so dropping an N/A term and rescaling the others keeps the level; a term
            # with no worst end is never dropped.
            worst = low if maximize else (None if high is None else -high)
            offset = 0.0 if worst is None else worst
            required = _is_required(self.registry, o.metric) or worst is None
            terms.append(_Term(o.metric, maximize, o.weight, scale, required, offset))
        return tuple(terms)


def _case_metrics(
    records: Sequence[TrialRecord], criteria: Criteria
) -> tuple[dict[str, dict[str, list[float | None]]], dict[str, dict[int, dict[str, str]]], dict[str, set[str]]]:
    """Each case's metric values, one per run (None when the run has none), the scores taken out and why, and
    the evaluators each case found not applicable.

    Evaluator metrics: completed runs as measured, `agent_failure` runs as `criteria.agent_failure_value(metric)`
    (left out when None, and applied even to an evaluator another run of the case found N/A), N/A rows
    dropped, an evaluator that raised left out. Usage metrics: completed and `agent_failure` runs as measured
    (a crash's tokens are real cost), except an `agent_failure` run whose candidate made no model call, which
    is left out: it measured nothing, and counting 0 would rank a crashing candidate as the cheapest.
    `infrastructure_invalid` and `evaluator_invalid` runs are left out.
    An evaluator value outside its range (beyond float noise at an end) is taken out with the reason "give
    the evaluator a score_range = (low, high)", never clipped, and a NaN or infinite evaluator or usage value
    with "is not a finite number"; the trial's saved status is left as is. `Derived` metrics: computed per
    run from that run's evaluator and usage values (`_derive`).

    Args:
        records: One candidate's trial records on one split.
        criteria: Supplies each metric's range, kind, and agent-failure value.

    Returns:
        Case -> metric -> per-run values; what was taken out: case -> run index -> metric -> reason (kept as
        `CandidateScores.unavailable`); and case -> the evaluators a completed run of it found N/A (these don't
        count against eligibility).
    """
    registry = criteria.registry
    runs = 1 + max((record.run_index for record in records), default=-1)
    by_case: dict[str, dict[str, list[float | None]]] = {}
    unavailable: dict[str, dict[int, dict[str, str]]] = {}
    not_applicable: dict[str, set[str]] = defaultdict(set)
    derived = registry.derived
    for record in records:
        values = by_case.setdefault(
            record.case_name,
            {metric: [None] * runs for metric in (*registry.evaluators, *USAGE_METRICS, *(d.name for d in derived))},
        )
        if record.status not in (TrialStatus.COMPLETED, TrialStatus.AGENT_FAILURE):
            continue
        run_not_applicable: set[str] = set()
        # A crash before the candidate's first model call measured no cost; counting 0 would rank it cheapest.
        usage_measured = record.status is TrialStatus.COMPLETED or record.usage.model_calls > 0
        if usage_measured:
            for metric in USAGE_METRICS:
                usage = _usage_value(record.usage, metric)
                if usage is not None and not math.isfinite(usage):
                    not_finite = f"{metric}={usage!r} is not a finite number"
                    unavailable.setdefault(record.case_name, {}).setdefault(record.run_index, {})[metric] = not_finite
                    continue
                values[metric][record.run_index] = usage
        for metric in registry.evaluators:
            if record.status is TrialStatus.AGENT_FAILURE:
                values[metric][record.run_index] = criteria.agent_failure_value(metric)
                continue
            output = record.evaluations.get(metric)
            if output is None:
                continue
            if _not_applicable(record, metric):
                not_applicable[record.case_name].add(metric)
                run_not_applicable.add(metric)
                continue
            low, high = registry.range(metric)
            reason = None
            if not math.isfinite(output.score):
                # NaN passes every range comparison and would poison the means and the ranking.
                reason = f"{metric}={output.score!r} is not a finite number"
            elif not _in_range(output.score, (low, high)):
                reason = (
                    f"{metric}={output.score!r} is outside its range [{low}, {high}]; give the evaluator a "
                    "score_range = (low, high) (None for unbounded)"
                )
            if reason is not None:
                unavailable.setdefault(record.case_name, {}).setdefault(record.run_index, {})[metric] = reason
                continue
            values[metric][record.run_index] = float(output.score)
        if derived:
            _derive(record, values, criteria, run_not_applicable, unavailable)
    return by_case, unavailable, not_applicable


class _Absent(KeyError):
    """Raised by `_RunValues` for an evaluator or usage metric the run has no value of."""


class _RunValues(Mapping[str, float]):
    """One run's evaluator and usage values by name, read-only, as one `Derived.fn` reads them.

    A name the run has no value of raises `_Absent` (a `KeyError`, so `get` returns its default); a name that
    is not an evaluator or usage metric raises `ValueError`, since no run could have it.
    """

    def __init__(self, values: Mapping[str, float], registry: MetricRegistry, reader: str) -> None:
        self._values, self._registry, self._reader = values, registry, reader

    def __getitem__(self, name: str) -> float:
        if name in self._values:
            return self._values[name]
        if name in self._registry.evaluators or name in USAGE_METRICS:
            raise _Absent(name)
        if self._registry.is_derived(name):
            raise ValueError(
                f"Derived metric {self._reader!r} read {name!r}, another Derived metric; a Derived metric reads "
                "only evaluator scores and usage, so compute that part in its fn too"
            )
        raise ValueError(
            f"Derived metric {self._reader!r} read {name!r}, which is not an evaluator or usage metric; "
            f"it can read {[*self._registry.evaluators, *USAGE_METRICS]}"
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def _derive(
    record: TrialRecord,
    values: dict[str, list[float | None]],
    criteria: Criteria,
    run_not_applicable: set[str],
    unavailable: dict[str, dict[int, dict[str, str]]],
) -> None:
    """Fill in each `Derived` metric of one run from the run's evaluator and usage values in `values`.

    When `fn` can't give a value (it reads a metric the run has no value of, or raises an `ArithmeticError`
    such as a division by zero), an `agent_failure` run takes the derived metric's `agent_failure_value`; a run
    without one has no value of it, and the reason is kept in `unavailable`. A value that is not finite or lies
    outside the derived metric's range (beyond float noise at an end, which is set to the end) is taken out with
    the reason, on a crashed run too, never clipped. Any other exception from `fn` propagates.

    Raises:
        ValueError: `fn` read a name that is not an evaluator or usage metric (a typo, or another derived
            metric), so no run could have it.
        TypeError: `fn` returned something other than a number.
    """
    registry, run = criteria.registry, record.run_index
    inputs = {name: v for name in (*registry.evaluators, *USAGE_METRICS) if (v := values[name][run]) is not None}
    taken_out: dict[str, str] = {}
    for metric in registry.derived:
        try:
            result = metric.fn(_RunValues(inputs, registry, metric.name))
            if isinstance(result, bool) or not isinstance(result, numbers.Real):
                raise TypeError(f"Derived metric {metric.name!r} returned {result!r}; fn must return a number")
            value = float(result)  # an int too large for a float raises OverflowError, an ArithmeticError
        except _Absent as error:
            missing = error.args[0]
            lacks = (
                "found nothing to judge on this run" if missing in run_not_applicable else "this run has no value of"
            )
            reason = f"{metric.name} needs {missing!r}, which {lacks}"
        except ArithmeticError as error:
            reason = f"{metric.name} raised {type(error).__name__}: {error}"
        else:
            low, high = metric.range
            if not math.isfinite(value):
                taken_out[metric.name] = f"{metric.name}={value!r} is not a finite number"
            elif not _in_range(value, metric.range):
                taken_out[metric.name] = (
                    f"{metric.name}={value!r} is outside its range [{low}, {high}]; give the Derived metric a "
                    "range=(low, high) (None for unbounded)"
                )
            else:
                # Float noise past an end (1 - 0.3 - 0.2 - 0.5 is -5.55e-17) is that end, so a mean of 0 stays 0.
                if low is not None:
                    value = max(value, low)
                if high is not None:
                    value = min(value, high)
                values[metric.name][run] = value
            continue
        fallback = criteria.agent_failure_value(metric.name) if record.status is TrialStatus.AGENT_FAILURE else None
        if fallback is not None:
            values[metric.name][run] = fallback
        else:
            taken_out[metric.name] = reason
    if taken_out:
        unavailable.setdefault(record.case_name, {}).setdefault(run, {}).update(taken_out)


def score(candidate_id: str, records: Sequence[TrialRecord], criteria: Criteria, splits: CaseSplit) -> SplitScores:
    """Group records by split and average per case.

    An `agent_failure` run is measured with `criteria`'s `agent_failure_score`; infrastructure and evaluator
    failures are missing. Consumers take one split: the search (fit, selection, labels, observe,
    Reflection) `.train`, the end phase's pick `.validation`, the test report `.test`.

    Args:
        candidate_id: The candidate.
        records: Its trial records on any splits.
        criteria: Computes each run's objective and supplies `agent_failure_score`.
        splits: The run's split.

    Returns:
        One `CandidateScores` per split scored; validation and test are None when it wasn't scored on them.

    Raises:
        ValueError: A record's case isn't in `splits` under its own `split`.
    """
    by_split: dict[SplitName, list[TrialRecord]] = defaultdict(list)
    for record in records:
        by_split[record.split].append(record)
    return SplitScores(
        train=_split_scores(candidate_id, by_split["train"], criteria, splits.train),
        validation=(
            _split_scores(candidate_id, by_split["validation"], criteria, splits.validation)
            if by_split["validation"]
            else None
        ),
        test=_split_scores(candidate_id, by_split["test"], criteria, splits.test) if by_split["test"] else None,
    )


def measured_metrics(scores: CandidateScores, registry: MetricRegistry) -> dict[str, Measured]:
    """Every metric scored, with its mean and a 95% t-interval clipped to the metric's range.

    The unit is the case (its mean over runs, `scores.metrics_by_case`); for a metric only one case has a
    value for (a single-case split, or the other cases unmeasured), the unit is that case's runs, so it still
    gets an interval. Chosen per metric. A metric with no value is left out. For reporting only
    (`CandidateLabel`, `ValidationReport`, `TestReport`, `CandidateSummary`); the ranking uses the fit, or
    measured means adjusted for the cases a candidate has no value on.

    Args:
        scores: One candidate's scores on one split.
        registry: Gives each metric's range, which the interval is clipped to.
    """
    metrics = dict.fromkeys(metric for runs in scores.metrics_by_run.values() for metric in runs)
    by_metric: dict[str, list[float]] = {}
    for metric in metrics:
        case_means = [case[metric] for case in scores.metrics_by_case.values() if metric in case]
        if len(case_means) >= 2:
            by_metric[metric] = case_means
        else:  # at most one case has a value: its runs (the other cases' slots are all None)
            by_metric[metric] = [
                v for runs in scores.metrics_by_run.values() for v in runs.get(metric, []) if v is not None
            ]
    result = {}
    for metric, values in by_metric.items():
        if not values:
            continue
        mean = statistics.fmean(values)
        ci95 = None
        if len(values) >= 2:
            half = float(stats.t.ppf(0.975, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
            low, high = registry.range(metric)
            ci95 = (
                mean - half if low is None else max(low, mean - half),
                mean + half if high is None else min(high, mean + half),
            )
        result[metric] = Measured(mean=mean, ci95=ci95, n=len(values))
    return result


def _split_scores(
    candidate_id: str, records: Sequence[TrialRecord], criteria: Criteria, cases: Sequence[str]
) -> CandidateScores:
    """One split's `CandidateScores`; `cases` are the split's cases, so an unscored one makes it ineligible.

    Raises:
        ValueError: A record's case isn't one of `cases` (its `split` disagrees with the run's `CaseSplit`), or
            two records share a (case, run): `_case_metrics` would blend them field by field, e.g. one
            attempt's score with another's tokens. The record layer keeps the last per key (the replaced one
            in `previous_attempts`), so a duplicate here is a caller's bug.
    """
    strays = sorted({record.case_name for record in records} - set(cases))
    if strays:
        raise ValueError(
            f"{candidate_id}: records for cases {strays} say split {records[0].split!r}, "
            "but the split doesn't hold them"
        )
    counts = Counter((record.case_name, record.run_index) for record in records)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            f"{candidate_id}: more than one record for (case, run) {duplicates}; pass only the last record per key"
        )
    metrics_by_run, unavailable, not_applicable = _case_metrics(records, criteria)
    crashed = {(r.case_name, r.run_index) for r in records if r.status is TrialStatus.AGENT_FAILURE}
    objective_by_run: dict[str, list[float | None]] = {}
    objective_by_case: dict[str, float] = {}
    metrics_by_case: dict[str, dict[str, float]] = {}
    for case, values in metrics_by_run.items():
        runs = len(values[USAGE_METRICS[0]])  # every metric's list has one slot per run
        per_run = [
            criteria.objective_value({m: value for m, v in values.items() if (value := v[run]) is not None})
            for run in range(runs)
        ]
        objective_by_run[case] = per_run
        counted = [v for v in per_run if v is not None]
        # A crash that counts toward a goal metric's mean but has no objective (a term with no worst end, or usage
        # it didn't measure) leaves its case unmeasured, as the run is, instead of averaged away.
        unmeasured_crash = any(
            v is None and (case, run) in crashed and any(values[m][run] is not None for m in criteria.goal_metrics)
            for run, v in enumerate(per_run)
        )
        if counted and not unmeasured_crash:
            objective_by_case[case] = statistics.fmean(counted)
        metrics_by_case[case] = {
            metric: statistics.fmean(counted_values)
            for metric, run_values in values.items()
            if (counted_values := [v for v in run_values if v is not None])
        }
    goal_means = {
        metric: statistics.fmean(case_values)
        for metric in criteria.goal_metrics
        if (case_values := [case[metric] for case in metrics_by_case.values() if metric in case])
    }
    objective = criteria.objective_value(goal_means)
    # Eligible candidates are fitted and ranked on these goal means (and under Pareto on every term), so `objective`
    # must be measured: a goal evaluator N/A on every case passes the per-case check below but can leave it unmeasured.
    eligible = (
        objective is not None
        and (not criteria.is_pareto or criteria.terms(goal_means) is not None)
        and bool(cases)
        and all(
            metric in metrics_by_case.get(case, {}) or metric in not_applicable.get(case, set())
            for case in cases
            for metric in criteria.goal_metrics
        )
    )
    return CandidateScores(
        candidate_id=candidate_id,
        objective_by_case=objective_by_case,
        metrics_by_case=metrics_by_case,
        unavailable=unavailable,
        objective_by_run=objective_by_run,
        metrics_by_run=metrics_by_run,
        objective=objective,
        is_eligible=eligible,
        failures=sum(1 for record in records if record.status is TrialStatus.AGENT_FAILURE),
    )


def _not_applicable(record: TrialRecord, evaluator: str) -> bool:
    """Whether the evaluator found nothing to judge in this trial, by the report's own N/A rule."""
    rows = record.details.get(evaluator) or [record.evaluations[evaluator]]
    return not EvaluationReport.is_applicable(rows)


def _usage_value(usage: Usage, metric: str) -> float | None:
    value = getattr(usage, metric)
    return None if value is None else float(value)


def _in_range(value: float, range_: Range) -> bool:
    """Whether `value` lies in the inclusive range, up to float noise at an end; a None end is unbounded.

    `1 - 0.3 - 0.2 - 0.5` (-5.55e-17) is in (0, 1), as `unmet_constraints` treats a mean at its bound.
    """
    low, high = range_
    return (low is None or value >= low or near(value, low)) and (high is None or value <= high or near(value, high))


def _width(range_: Range) -> float | None:
    """A bounded range's width, the default scale; None when unbounded (`MetricRegistry` rejects empty ones)."""
    low, high = range_
    return None if low is None or high is None else high - low


def _is_required(registry: MetricRegistry, metric: str) -> bool:
    """Whether an objective term on `metric` is `_Term.is_required` whatever its range: a usage or `Derived`
    metric, never dropped with its weight rescaled as an evaluator's term is on a case the evaluator finds N/A."""
    return registry.is_usage(metric) or registry.is_derived(metric)


def _derived_metrics(objective: Objective | None, constraints: Sequence[Constraint]) -> list[Derived]:
    """The `Derived` metrics the goals were given, in goal order: the objective's, then the constraints'."""
    directions = objective.objectives if isinstance(objective, _Combination) else (objective,)
    return [d for goal in (*directions, *constraints) if isinstance(d := getattr(goal, "derived", None), Derived)]


def _oriented(term: _Term, value: float) -> float:
    return value if term.maximize else -value


def _metric_name(target: MetricTarget) -> str:
    """A metric name from a name, an evaluator (`get_name()`), its class (`get_type_name()`), or a `Derived`."""
    if isinstance(target, str):
        return target
    if isinstance(target, Derived):
        return target.name
    if isinstance(target, Evaluator):
        return target.get_name()
    if isinstance(target, type) and issubclass(target, Evaluator):
        return target.get_type_name()
    raise TypeError(f"a metric is a name, an evaluator, an evaluator class, or a Derived metric, got {target!r}")


def _check_terms(kind: str, objectives: Sequence[Maximize | Minimize], *, need_scale: bool = True) -> None:
    """The checks a combination can make alone; `Criteria` repeats them on resolved names and ranges."""
    if not objectives:
        raise TypeError(f"{kind} needs at least one objective")
    for o in objectives:
        if not isinstance(o, (Maximize, Minimize)):
            raise TypeError(f"{kind} takes Maximize and Minimize objectives, got {type(o).__name__}")
    names = [o.metric for o in objectives]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{kind} names {repeated} more than once")
    if need_scale:
        unscaled = [o.metric for o in objectives if o.scale is None and o.metric in USAGE_METRICS]
        if unscaled:
            raise ValueError(
                f"{kind}: usage metrics {unscaled} have no bounded range; give each a scale= (the size of a "
                "meaningful change, e.g. Minimize('tokens', scale=1000))"
            )


def _positive(name: str, value: float) -> float:
    """`value` as a float when it is a finite number > 0 (a `weight=` or `scale=`), else raises.

    Raises:
        TypeError: `value` is not a number (a bool counts as not a number).
        ValueError: `value` is NaN, infinite, or <= 0.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


def _number(value: float) -> str:
    """`1000.0` -> `"1000"`, `0.5` -> `"0.5"`: the shortest form that reads back as the same float."""
    return str(int(value)) if value.is_integer() else repr(value)
