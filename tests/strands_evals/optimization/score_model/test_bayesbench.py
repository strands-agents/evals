import json
import random

import numpy as np
import pytest

from strands_evals.optimization import (
    AtMost,
    Candidate,
    Criteria,
    DynamicSkillLibrary,
    Float,
    Int,
    Maximize,
    MetricRegistry,
    OneOf,
    TextValue,
    choice,
    component,
)
from strands_evals.optimization.declaration.space import Space
from strands_evals.optimization.score_model.bayesbench import BayesBenchMetric, BayesBenchModel
from strands_evals.optimization.score_model.design import design
from strands_evals.optimization.score_model.effects import effects, effects_json
from strands_evals.optimization.score_model.protocols import FitData
from strands_evals.types.optimization import CandidateScores

# ---- a world with known effects -------------------------------------------------------------------------------------
SPACE = Space(
    {"option": OneOf("a", "b", "c", default="a"), "level": Int(1, 10, default=5), "text": TextValue(default="default")}
)
OPTION = {"a": 0.0, "b": 0.08, "c": -0.06}


def _truth(values, text_effects):
    return 0.5 + OPTION[values["option"]] + 0.005 * values["level"] + text_effects.get(values["text"], 0.0)


def _world(seed, *, n=40, cases=20, runs=3, noise=0.15, text_spread=0.0, options=True):
    """Candidates at random configurations measured on the same cases, and each one's true mean over them."""
    rng = random.Random(seed)
    case_effects = {f"case{k}": rng.gauss(0, 0.1) for k in range(cases)}
    text_effects: dict[str, float] = {}
    candidates, observations, truths = {}, {}, {}
    for i in range(n):
        if i == 0:
            values = {"option": "a", "level": 5, "text": "default"}
        else:
            values = {
                "option": rng.choice("abc") if options else "a",
                "level": rng.randint(1, 10),
                "text": f"rewrite {i}",
            }
            text_effects[values["text"]] = rng.gauss(0, text_spread) if text_spread else 0.0
        cid = f"c{i}"
        candidates[cid] = values
        observations[cid] = {
            case: [_truth(values, text_effects) + offset + rng.gauss(0, noise) for _ in range(runs)]
            for case, offset in case_effects.items()
        }
        truths[cid] = _truth(values, text_effects) + sum(case_effects.values()) / cases
    return candidates, observations, truths, list(case_effects)


def _scores(by_metric, *, ineligible=()):
    """`CandidateScores` per candidate from goal metric -> candidate id -> case -> runs; eligible unless named."""
    ids = dict.fromkeys(cid for by_candidate in by_metric.values() for cid in by_candidate)
    out = {}
    for cid in ids:
        runs: dict = {}
        for metric, by_candidate in by_metric.items():
            for case, values in by_candidate.get(cid, {}).items():
                runs.setdefault(case, {})[metric] = list(values)
        out[cid] = CandidateScores(
            candidate_id=cid,
            objective_by_case={},
            metrics_by_case={},
            unavailable={},
            objective_by_run={},
            metrics_by_run=runs,
            objective=None,
            is_eligible=cid not in ineligible,
            failures=0,
        )
    return out


def _data(candidates, observations, cases, *, space=SPACE, text_blocks=None, ranges=None, ineligible=()):
    return FitData(
        space=space,
        text_blocks={"text": ["text"]} if text_blocks is None else text_blocks,
        candidates=candidates,
        cases=cases,
        scores=_scores({"score": observations}, ineligible=ineligible),
        ranges=ranges or {"score": (None, None)},
    )


def _fit(candidates, observations, cases, **kwargs):
    return BayesBenchModel().fit(_data(candidates, observations, cases, **kwargs))


def _measured(observations, cid):
    return float(np.mean([v for runs in observations[cid].values() for v in runs]))


def _not_applicable(observations, cases, *, but=()):
    """`observations` with no value on `cases` (an evaluator N/A there: each run None), except for the candidates
    `but`."""
    return {
        cid: {case: [None] * len(runs) if case in cases and cid not in but else runs for case, runs in by_case.items()}
        for cid, by_case in observations.items()
    }


def test_estimate_intervals_cover_the_truth():
    covered = total = 0
    for seed in range(12):
        candidates, observations, truths, cases = _world(seed, text_spread=0.03)
        fit = _fit(candidates, observations, cases)
        for cid, values in candidates.items():
            low, high = fit.metrics["score"].at(values, cid).ci90
            covered += low <= truths[cid] <= high
            total += 1
    assert 0.8 <= covered / total <= 0.98  # 90% intervals


def test_a_candidate_measured_lucky_is_shrunk_toward_what_the_others_say():
    # No rewrite does anything: the best measured rewrite is only the luckiest.
    closer = 0
    for seed in range(12):
        candidates, observations, truths, cases = _world(seed, options=False)
        fit = _fit(candidates, observations, cases)
        luckiest = max(list(candidates)[1:], key=lambda cid: _measured(observations, cid))
        estimate = fit.metrics["score"].at(candidates[luckiest], luckiest).mean
        closer += abs(estimate - truths[luckiest]) < abs(_measured(observations, luckiest) - truths[luckiest])
    assert closer >= 10


def test_a_deterministic_metric_is_estimated_as_measured():
    candidates, observations, _, cases = _world(3, runs=2, noise=0.0, text_spread=0.03)
    fit = _fit(candidates, observations, cases)
    for cid, values in candidates.items():
        assert fit.metrics["score"].at(values, cid).mean == pytest.approx(_measured(observations, cid), abs=1e-3)


@pytest.mark.parametrize("never", [[0], [2, 4]], ids=["the reference case", "two other cases"])
def test_a_deterministic_metric_is_estimated_as_measured_over_the_cases_it_has_a_value_on(never):
    candidates, observations, _, cases = _world(3, cases=6, runs=2, noise=0.0, text_spread=0.03)
    na = [cases[k] for k in never]
    fit = _fit(candidates, _not_applicable(observations, na), cases)
    for cid, values in candidates.items():
        measured = np.mean([v for case, runs in observations[cid].items() if case not in na for v in runs])
        estimate = fit.metrics["score"].at(values, cid)
        assert estimate.mean == pytest.approx(measured, abs=1e-3)
        assert estimate.sd < 0.005  # no case without an observation averaged in


def test_effects_recover_an_option_effect():
    candidates, observations, _, cases = _world(5, n=60)
    fit = _fit(candidates, observations, cases)
    rows = {row["level"]: row for row in effects(fit) if row["key"] == "option"}
    for level in ("b", "c"):
        low, high = rows[level]["ci90"]
        assert low <= OPTION[level] <= high
    assert rows["b"]["p_positive"] > 0.95 and rows["c"]["p_positive"] < 0.05
    assert rows["b"]["reference"] == "a" and rows["b"]["metric"] == "score"


def test_a_configuration_not_fitted_is_predicted_with_its_own_effect_unknown():
    candidates, observations, _, cases = _world(2, text_spread=0.05)
    model = _fit(candidates, observations, cases).metrics["score"]
    assert model.candidate_sd > 0
    assert model.at(candidates["c5"]).sd > model.at(candidates["c5"], "c5").sd
    assert model.at(candidates["c0"], "c0").sd < model.at(candidates["c0"]).sd


def test_a_number_is_predicted_along_its_trend_within_its_bin():
    rng = random.Random(7)
    space = Space({"level": Int(1, 100, default=5)})
    cases = [f"case{k}" for k in range(6)]
    levels = [5, *rng.sample(range(1, 101), 30)]
    candidates = {f"c{i}": {"level": level} for i, level in enumerate(levels)}
    observations = {f"c{i}": {case: [0.2 + 0.005 * level] for case in cases} for i, level in enumerate(levels)}
    fit = _fit(candidates, observations, cases, space=space, text_blocks={})
    for level in (3, 50, 97):  # values never measured
        assert fit.metrics["score"].at({"level": level}).mean == pytest.approx(0.2 + 0.005 * level, abs=0.02)


# ---- the fit's contract ---------------------------------------------------------------------------------------------
def test_fewer_than_two_eligible_candidates_give_no_fit():
    candidates, observations, _, cases = _world(1, n=3)
    # c1 and c2 are not eligible: not in the observations.
    assert _fit(candidates, {"c0": observations["c0"]}, cases) is None


def test_only_eligible_candidates_are_fitted():
    candidates, observations, _, cases = _world(1, n=6)
    del observations["c3"]  # no scores at all
    fit = BayesBenchModel().fit(_data(candidates, observations, cases, ineligible={"c4"}))
    assert fit.candidates == frozenset(candidates) - {"c3", "c4"}
    assert fit.metrics["score"].posterior.n == 4 * len(cases)  # c4's observations are left out too


def test_each_goal_metric_is_fitted_from_the_runs_with_a_value():
    candidates, observations, _, cases = _world(1, n=5)
    tokens = {cid: {case: [100.0 + i, None] for case in cases} for i, cid in enumerate(candidates)}
    data = FitData(
        space=SPACE,
        text_blocks={"text": ["text"]},
        candidates=candidates,
        cases=cases,
        scores=_scores({"score": observations, "tokens": tokens}),
        ranges={"score": (None, None), "tokens": (0.0, None)},
    )
    fit = BayesBenchModel().fit(data)
    assert set(fit.metrics) == {"score", "tokens"}
    assert fit.metrics["tokens"].unit == pytest.approx(200.0)  # twice the baseline's 100, the None run dropped


def test_an_eligible_candidate_with_no_value_of_one_metric_is_left_out_of_that_metric_only():
    candidates, observations, _, cases = _world(1, n=5)
    tokens = {cid: {case: [100.0 + i] for case in cases} for i, cid in enumerate(candidates)}
    tokens["c3"] = {case: [None] for case in cases}  # e.g. an evaluator N/A on every case for it
    data = FitData(
        space=SPACE,
        text_blocks={"text": ["text"]},
        candidates=candidates,
        cases=cases,
        scores=_scores({"score": observations, "tokens": tokens}),
        ranges={"score": (None, None), "tokens": (0.0, None)},
    )
    fit = BayesBenchModel().fit(data)
    assert "c3" in fit.candidates
    assert fit.metrics["score"].posterior.n == 5 * len(cases)
    assert fit.metrics["tokens"].posterior.n == 4 * len(cases)


def test_a_case_no_candidate_has_a_value_on_is_left_out_of_every_value():
    # Its case effect has no observation and stays at the prior: averaged in, it would shift every value and widen
    # every sd. Left out, the fit gives what a fit without that case gives.
    candidates, observations, _, cases = _world(2, n=12, cases=6)
    na = cases[2:4]
    rest = [case for case in cases if case not in na]
    model = _fit(candidates, _not_applicable(observations, na), cases).metrics["score"]
    expected = _fit(
        candidates, {cid: {case: by_case[case] for case in rest} for cid, by_case in observations.items()}, rest
    ).metrics["score"]
    for cid, values in candidates.items():
        for candidate in (cid, None):
            got, want = model.at(values, candidate), expected.at(values, candidate)
            assert (got.mean, got.sd) == pytest.approx((want.mean, want.sd), rel=1e-8)
    pair = (candidates["c1"], candidates["c0"])
    got = model.ratio(*pair, candidate="c1", reference_candidate="c0")
    want = expected.ratio(*pair, candidate="c1", reference_candidate="c0")
    assert (got.mean, got.sd) == pytest.approx((want.mean, want.sd), rel=1e-8)
    draws = model.sample_effects(5, np.random.default_rng(0))
    moved = draws.copy()
    for case in na:  # the first case is the reference, so case k's column is the (k - 1)-th after `case_start`
        moved[:, model.design.case_start + cases.index(case) - 1] += 10.0
    assert np.array_equal(model.value_under(moved, candidates["c5"]), model.value_under(draws, candidates["c5"]))
    assert model.observed_cases == tuple(rest)


def test_each_metric_averages_over_the_cases_it_has_a_value_on():
    candidates, observations, _, cases = _world(1, n=5, cases=6)
    tokens = {cid: {case: [100.0 + i] for case in cases} for i, cid in enumerate(candidates)}

    def fit(score):
        data = FitData(
            space=SPACE,
            text_blocks={"text": ["text"]},
            candidates=candidates,
            cases=cases,
            scores=_scores({"score": score, "tokens": tokens}, ineligible={"c0"}),
            ranges={"score": (None, None), "tokens": (0.0, None)},
        )
        return BayesBenchModel().fit(data)

    # The score is N/A on cases[2] for every candidate but the baseline, which isn't eligible (as in the end phase's
    # validation fit), and on cases[3] for every one but c3.
    partial = fit(_not_applicable(_not_applicable(observations, [cases[2]], but={"c0"}), [cases[3]], but={"c3"}))
    assert partial.metrics["score"].observed_cases == tuple(c for c in cases if c != cases[2])
    assert partial.metrics["tokens"].observed_cases == tuple(cases)
    every = fit(observations)
    for cid, values in candidates.items():
        assert partial.metrics["tokens"].at(values, cid) == every.metrics["tokens"].at(values, cid)


def test_a_goal_metric_no_eligible_candidate_has_raises():
    candidates, observations, _, cases = _world(1, n=4)
    data = FitData(
        space=SPACE,
        text_blocks={"text": ["text"]},
        candidates=candidates,
        cases=cases,
        scores=_scores({"score": observations}),
        ranges={"score": (None, None), "tokens": (0.0, None)},
    )
    with pytest.raises(ValueError, match="no eligible candidate has a value of tokens"):
        BayesBenchModel().fit(data)


def test_fewer_than_two_eligible_candidates_give_no_fit_whatever_their_scores():
    candidates, observations, _, cases = _world(1, n=4)
    assert BayesBenchModel().fit(_data(candidates, observations, cases, ineligible={"c1", "c2", "c3"})) is None


def test_the_fit_is_deterministic():
    candidates, observations, _, cases = _world(4, n=12, text_spread=0.03)
    first, second = _fit(candidates, observations, cases), _fit(candidates, observations, cases)
    for cid, values in candidates.items():
        assert first.estimates(values, cid) == second.estimates(values, cid)
    assert first.diagnostics == second.diagnostics
    assert effects(first) == effects(second)


def _chain_data(candidates, observations, cases, n):
    ids = list(candidates)[:n]
    return _data({c: candidates[c] for c in ids}, {c: observations[c] for c in ids}, cases)


def test_the_held_out_checks_carry_forward_without_changing_the_previous_fit():
    candidates, observations, _, cases = _world(6, n=18)
    model = BayesBenchModel()
    first = model.fit(_chain_data(candidates, observations, cases, 6))
    second = model.fit(_chain_data(candidates, observations, cases, 12), previous=first)
    assert first.diagnostics["score"]["n_holdout"] == 0
    assert second.checks["score"].n_holdout == 6  # the candidates new since the first fit
    third = model.fit(_chain_data(candidates, observations, cases, 18), previous=second)
    third_again = model.fit(_chain_data(candidates, observations, cases, 18), previous=second)
    assert second.checks["score"].n_holdout == 6  # refitting from `second` twice never changes its checks
    assert third.checks["score"].n_holdout == third_again.checks["score"].n_holdout == 12
    assert third.diagnostics == third_again.diagnostics


def test_the_held_out_check_flags_a_model_whose_predictions_keep_missing():
    # Later candidates do systematically better than any option explains, so the checks fill a window and flag.
    rng = random.Random(4)
    space = Space({"mode": OneOf("a", "b", default="a"), "k": Int(1, 10, default=3)})
    candidates = {"c0": {"mode": "a", "k": 3}}
    candidates.update({f"c{i}": {"mode": rng.choice("ab"), "k": rng.randint(1, 10)} for i in range(1, 28)})
    cases = ["x", "y", "z"]
    observations = {}
    for i, (cid, v) in enumerate(candidates.items()):
        drift = 0.012 * i + rng.gauss(0, 0.08)
        observations[cid] = {c: [0.3 + 0.05 * (v["mode"] == "b") + drift + rng.gauss(0, 0.02)] for c in cases}
    model, fit = BayesBenchModel(), None
    for n in (2, 4, 8, 12, 16, 20):
        ids = list(candidates)[:n]
        data = _data(
            {c: candidates[c] for c in ids},
            {c: observations[c] for c in ids},
            cases,
            space=space,
            text_blocks={},
            ranges={"score": (0.0, 1.0)},
        )
        fit = model.fit(data, previous=fit)
    assert fit.diagnostics["score"]["n_holdout"] == 18
    assert fit.flagged == ["score"]
    out = effects_json(fit, CRITERIA)
    assert out["reason"] is None and out["effects"] == effects(fit)
    assert out["effects"] and all(row["flagged"] for row in out["effects"])


def test_the_held_out_check_of_an_unbounded_metric_ignores_a_change_of_scale():
    # Only the baseline's runs differ, which moves this fit's unit (twice the baseline's mean): the new candidates'
    # z-scores, against the earlier fit's prediction, must not move with it.
    candidates, observations, _, cases = _world(3, n=12)
    model = BayesBenchModel()
    first = model.fit(_chain_data(candidates, observations, cases, 6))
    shifted = {**observations, "c0": {case: [*runs, 2 * runs[0]] for case, runs in observations["c0"].items()}}
    same_scale = model.fit(_data(candidates, observations, cases), previous=first)
    new_scale = model.fit(_data(candidates, shifted, cases), previous=first)
    assert new_scale.metrics["score"].unit != pytest.approx(same_scale.metrics["score"].unit)
    for key in ("n_holdout", "z_mean", "z_sq_sum"):
        assert new_scale.diagnostics["score"][key] == pytest.approx(same_scale.diagnostics["score"][key])


def test_the_held_out_check_predicts_over_the_cases_a_candidate_was_measured_on():
    # The new candidates have no value on the 5 easiest cases (an evaluator N/A there): their means cover only the
    # harder cases, so a prediction averaged over every case would miss them by the case difficulty left out.
    candidates, observations, _, cases = _world(1, n=12, noise=0.02)
    model = BayesBenchModel()
    first = model.fit(_chain_data(candidates, observations, cases, 6))
    difficulty = {case: np.mean([np.mean(observations[cid][case]) for cid in candidates]) for case in cases}
    easiest = sorted(cases, key=difficulty.get, reverse=True)[:5]
    partial = {
        cid: {case: runs for case, runs in by_case.items() if i < 6 or case not in easiest}
        for i, (cid, by_case) in enumerate(observations.items())
    }
    every_case = model.fit(_data(candidates, observations, cases), previous=first).diagnostics["score"]
    some_cases = model.fit(_data(candidates, partial, cases), previous=first).diagnostics["score"]
    assert some_cases["n_holdout"] == every_case["n_holdout"] == 6
    assert some_cases["z_mean"] == pytest.approx(every_case["z_mean"], abs=0.1)  # about 1.9 apart without the subset


def test_the_held_out_check_skips_a_candidate_measured_on_a_case_the_earlier_metric_never_observed():
    # The earlier fit's design has the N/A cases, but the metric has no observation on them: their case effects are
    # only the prior, so a new candidate measured there can't be predicted and is left out of the check.
    candidates, observations, _, cases = _world(1, n=12)
    na = cases[2:6]  # not the first case, the reference: both designs then code the case effects the same way
    rest = [case for case in cases if case not in na]
    model = BayesBenchModel()
    first = model.fit(_chain_data(candidates, _not_applicable(observations, na), cases, 6))
    assert set(na) <= set(first.design.cases)
    assert set(na).isdisjoint(first.metrics["score"].observed_cases)
    full = model.fit(_data(candidates, observations, cases), previous=first)
    assert full.diagnostics["score"]["n_holdout"] == 0
    # measured only where the earlier metric has observations, the new candidates are checked as if `na` never existed
    partial = model.fit(_data(candidates, _not_applicable(observations, na), cases), previous=first)
    other = BayesBenchModel()
    on_rest = {cid: {case: by_case[case] for case in rest} for cid, by_case in observations.items()}
    first_rest = other.fit(_chain_data(candidates, on_rest, rest, 6))
    expected = other.fit(_data(candidates, on_rest, rest), previous=first_rest)
    assert partial.diagnostics["score"]["n_holdout"] == expected.diagnostics["score"]["n_holdout"] == 6
    for key in ("z_mean", "z_sq_sum"):
        assert partial.diagnostics["score"][key] == pytest.approx(expected.diagnostics["score"][key])


def test_a_previous_fit_on_other_cases_checks_nothing():
    candidates, observations, _, cases = _world(1, n=12)

    def on(case_names, n):
        ids = list(candidates)[:n]
        return _data(
            {c: candidates[c] for c in ids},
            {c: {k: observations[c][k] for k in case_names} for c in ids},
            case_names,
        )

    model = BayesBenchModel()
    first = model.fit(on(cases[:10], 6))
    second = model.fit(on(cases[10:], 12), previous=first)
    assert second.diagnostics["score"]["n_holdout"] == 0


def test_a_value_on_a_case_outside_the_split_raises():
    candidates, observations, _, cases = _world(1, n=5)
    with pytest.raises(ValueError, match="unknown case 'case0'"):
        _fit(candidates, observations, cases[1:])


def test_a_row_at_a_case_the_fit_doesnt_have_raises():
    candidates, observations, _, cases = _world(1, n=5)
    layout = _fit(candidates, observations, cases).metrics["score"].design
    assert layout.row(candidates["c0"], cases[0]).shape == (layout.p,)  # the reference case
    with pytest.raises(ValueError, match="unknown case 'nope'"):
        layout.row(candidates["c0"], "nope")


def test_a_row_averaged_over_some_cases_weights_each_of_them_equally():
    candidates, observations, _, cases = _world(1, n=5, cases=6)
    layout = _fit(candidates, observations, cases).metrics["score"].design
    values = candidates["c1"]
    assert np.array_equal(layout.row(values, over=cases), layout.row(values))
    some = layout.row(values, over=[cases[1], cases[4], cases[1]])[layout.case_start :]  # duplicates count once
    assert list(some) == [0.5, 0, 0, 0.5, 0]  # the first case is the reference, with no column
    with_reference = layout.row(values, over=cases[:2])[layout.case_start :]
    assert list(with_reference) == [0.5, 0, 0, 0, 0]
    assert not layout.row(values, over=cases[:1])[layout.case_start :].any()
    with pytest.raises(ValueError, match="unknown case 'nope'"):
        layout.row(values, over=[cases[1], "nope"])
    with pytest.raises(ValueError, match="no cases to average over"):
        layout.row(values, over=[])
    with pytest.raises(ValueError, match="not both"):
        layout.row(values, cases[1], over=cases)


def test_an_unbounded_metric_is_scaled_by_twice_the_baselines_mean():
    candidates, observations, _, cases = _world(1, n=5)
    fit = _fit(candidates, observations, cases)
    baseline = np.mean([np.mean(runs) for runs in observations["c0"].values()])
    assert fit.metrics["score"].offset == 0.0
    assert fit.metrics["score"].unit == pytest.approx(2 * baseline)
    ineligible = _fit(candidates, observations, cases, ineligible={"c0"})  # e.g. the end phase's validation fit
    assert "c0" not in ineligible.candidates
    assert ineligible.metrics["score"].unit == pytest.approx(2 * baseline)
    bounded = _fit(candidates, observations, cases, ranges={"score": (-1.0, 3.0)})
    assert (bounded.metrics["score"].offset, bounded.metrics["score"].unit) == (-1.0, 4.0)
    assert bounded.diagnostics["score"]["scale"] == {"unit": 4.0, "offset": -1.0}


def test_a_ratio_against_a_reference_whose_mean_is_zero_is_none():
    candidates, observations, _, cases = _world(1, n=4)
    model = _fit(candidates, observations, cases).metrics["score"]

    class Posterior:  # the reference's mean is exactly 0
        def predictive(self, rows):
            return np.array([1.0, 0.0]), np.array([0.01, 0.01])

        def covariance(self, a, b):
            return 0.0

    zero = BayesBenchMetric(model.design, Posterior(), 0.0, 1.0, model.noise, model.candidate_sd)
    assert zero.observed_cases == tuple(cases)  # every case of the design unless given
    assert zero.ratio(candidates["c1"], candidates["c0"], candidate="c1", reference_candidate="c0") is None
    ratio = model.ratio(candidates["c1"], candidates["c0"], candidate="c1", reference_candidate="c0")
    at = model.at(candidates["c1"], "c1").mean / model.at(candidates["c0"], "c0").mean
    assert ratio.mean == pytest.approx(at)


def test_sampled_effects_center_on_the_posterior():
    candidates, observations, _, cases = _world(8, n=15)
    model = _fit(candidates, observations, cases).metrics["score"]
    draws = model.sample_effects(4000, np.random.default_rng(0))
    assert draws.shape == (4000, model.design.p)
    under = model.value_under(draws, candidates["c3"])
    assert np.mean(under) == pytest.approx(model.at(candidates["c3"]).mean, abs=0.01)


# ---- the design -----------------------------------------------------------------------------------------------------
class Window:
    def __init__(self, size: int = 10):
        self.size = size


class Summary:
    def __init__(self, ratio: float = 0.5):
        self.ratio = ratio


def test_the_design_lists_factors_inactive_levels_and_omitted_keys():
    space = Space(
        {
            "cm": choice(window=component(Window, size=Int(2, 40)), off=None),
            "fixed": component(Summary),
            "k": Int(1, 9, default=3),
            "prompt": TextValue(default="Be helpful."),
        }
    )
    candidates = {
        "c0": {"cm": "window", "cm.window.size": 10, "fixed": "Summary", "k": 3, "prompt": "Be helpful."},
        "c1": {"cm": "off", "fixed": "Summary", "k": 3, "prompt": "Be brief."},
        "c2": {"cm": "window", "cm.window.size": 30, "fixed": "Summary", "k": 3, "prompt": "Be helpful."},
    }
    observations = {cid: {"x": [0.5], "y": [0.6]} for cid in candidates}
    fit = _fit(
        candidates, observations, ["x", "y"], space=space, text_blocks={"text": ["prompt"]}, ranges={"score": (0, 1)}
    )
    described = design(fit)
    factors = {f["key"]: f for f in described["factors"]}
    assert factors["cm"] == {"key": "cm", "kind": "choice", "levels": ["window", "off"], "reference": "window"}
    assert factors["cm.window.size"]["kind"] == "range"
    assert factors["cm.window.size"]["levels"][-1] == "inactive"
    assert factors["rewritten:text"] == {
        "key": "rewritten:text",
        "kind": "text",
        "levels": ["default", "rewritten"],
        "reference": "default",
    }
    assert "fixed" not in factors  # a bare component can never change
    assert described["omitted"] == [{"key": "k", "why": "one value"}]
    assert {row["level"] for row in effects(fit)} == {"off", "rewritten", *factors["cm.window.size"]["levels"][1:-1]}


def test_a_curated_skill_library_is_a_rewritten_factor_like_text(tmp_path):
    (tmp_path / "skills" / "triage").mkdir(parents=True)
    (tmp_path / "skills" / "triage" / "SKILL.md").write_text("---\nname: triage\ndescription: Use when.\n---\n")
    space = Space({"skills": DynamicSkillLibrary(tmp_path / "skills"), "k": Int(1, 9, default=3)})
    baseline = space.param("skills").default
    candidates = {
        "c0": {"skills": baseline, "k": 3},
        "c1": {"skills": "{}", "k": 3},
        "c2": {"skills": baseline, "k": 7},
    }
    observations = {cid: {"x": [0.5], "y": [0.6]} for cid in candidates}
    fit = _fit(candidates, observations, ["x", "y"], space=space, text_blocks={"skills": ["skills"]})
    factors = {f["key"]: f for f in design(fit)["factors"]}
    assert set(factors) == {"k", "rewritten:skills"}
    assert factors["rewritten:skills"]["levels"] == ["default", "rewritten"]


def test_a_stepped_number_proposed_near_a_grid_point_is_fitted_at_that_points_level():
    space = Space({"x": Float(0.0, 1.0, default=0.3, step=0.1), "k": Int(1, 9, default=5)})
    baseline = Candidate.baseline(space)
    # 3 * 0.1 is 0.30000000000000004: as a value of its own it would be a bin "(0.3, 0.3]" beside the default's.
    proposed = [{"x": 3 * 0.1, "k": 2}, {"x": 0.7, "k": 8}]
    candidates = {"c0": baseline.values}
    candidates.update(
        {
            f"c{i}": baseline.child(space, update, origin=["numbers"], rationale="").values
            for i, update in enumerate(proposed, 1)
        }
    )
    observations = {cid: {"a": [0.5], "b": [0.6]} for cid in candidates}
    fit = _fit(candidates, observations, ["a", "b"], space=space, text_blocks={}, ranges={"score": (0, 1)})
    factors = {f["key"]: f for f in design(fit)["factors"]}
    assert factors["x"]["levels"] == ["(-inf, 0.3]", "(0.3, 0.7]"]


class Moded:
    def __init__(self, mode: str = "active"):
        self.mode = mode


def test_options_that_print_alike_and_an_option_named_inactive_are_levels_apart():
    space = Space(
        {
            "n": OneOf(1, "1", default=1),
            "b": OneOf(True, "True", default=True),
            "z": OneOf(None, "None", default=None),
            "cm": choice(moded=component(Moded, mode=OneOf("active", "inactive")), off=None),
        }
    )
    base = {"n": 1, "b": True, "z": None, "cm": "moded", "cm.moded.mode": "active"}
    candidates = {
        "c0": base,
        "c1": {"n": "1", "b": "True", "z": "None", "cm": "moded", "cm.moded.mode": "inactive"},
        "c2": {"n": 1, "b": True, "z": None, "cm": "off"},
    }
    observations = {cid: {"x": [0.5], "y": [0.6]} for cid in candidates}
    fit = _fit(candidates, observations, ["x", "y"], space=space, text_blocks={}, ranges={"score": (0, 1)})
    layout = fit.design
    by_key = {f.key: f for f in layout.factors}
    for key in ("n", "b", "z"):
        assert len(by_key[key].levels) == 2
    assert len(by_key["cm.moded.mode"].levels) == 3  # "active", the option "inactive", and the key inactive
    for key, other in (("n", "1"), ("b", "True"), ("z", "None")):
        assert not np.array_equal(layout.row(base), layout.row({**base, key: other}))
    named = {**base, "cm.moded.mode": "inactive"}
    off = {k: v for k, v in base.items() if k != "cm.moded.mode"} | {"cm": "off"}
    assert not np.array_equal(layout.row(named), layout.row(off))
    factors = {f["key"]: f for f in design(fit)["factors"]}
    assert factors["n"]["levels"] == ["1", "1"]  # display only
    assert factors["cm.moded.mode"]["levels"] == ["active", "inactive", "inactive"]
    assert {row["level"] for row in effects(fit) if row["key"] == "n"} == {"1"}


def test_another_models_fit_has_no_design_or_effects():
    class Other:
        metrics, candidates, flagged, diagnostics = {}, frozenset(), [], {}

        def estimates(self, values, candidate=None):
            return {}

    assert design(Other()) == {"factors": [], "omitted": []}
    assert effects(Other()) == []


# ---- effects.json ---------------------------------------------------------------------------------------------------
CRITERIA = Criteria(
    Maximize("score"), [AtMost("score", 2.0)], MetricRegistry({"score": (None, None)}), agent_failure_score=None
)


def test_effects_json_holds_effects_design_goals_and_metrics():
    candidates, observations, _, cases = _world(5, n=20)
    fit = _fit(candidates, observations, cases)
    out = effects_json(fit, CRITERIA)
    json.dumps(out)  # serializable
    assert out["reason"] is None
    assert out["effects"] == effects(fit)
    assert out["effects"] and not any(row["flagged"] for row in out["effects"])
    assert out["factors"] == design(fit)["factors"]
    assert out["goals"] == [
        {"role": "objective", "index": 0, "metric": "score", "better": "higher"},
        {"role": "constraint", "index": 0, "metric": "score", "better": "lower"},
    ]
    assert out["metrics"]["score"]["observations"] == 20 * len(cases)
    assert set(out["metrics"]["score"]) == {
        "scale",
        "noise",
        "observations",
        "diagnostics",
        "prior_scales",
        "prior_scale_weights",
    }


def test_effects_json_says_why_it_has_no_effects():
    assert effects_json(None, CRITERIA)["reason"] == "no fit: fewer than 2 eligible candidates"
    raised = effects_json(None, CRITERIA, error="LinAlgError: singular")
    assert raised["reason"] == "the model raised: LinAlgError: singular"
    assert raised["effects"] == raised["factors"] == raised["omitted"] == []

    class Other:
        metrics, candidates, flagged, diagnostics = {}, frozenset(), [], {}

    assert effects_json(Other(), CRITERIA)["reason"] == "effects need a BayesBenchModel fit"


def test_a_flagged_metric_keeps_every_metrics_effects_each_marked_for_its_own_metric():
    candidates, observations, _, cases = _world(5, n=8)
    tokens = {cid: {case: [1000.0 + 100.0 * (v["option"] == "b")] for case in cases} for cid, v in candidates.items()}
    data = FitData(
        space=SPACE,
        text_blocks={"text": ["text"]},
        candidates=candidates,
        cases=cases,
        scores=_scores({"score": observations, "tokens": tokens}),
        ranges={"score": (None, None), "tokens": (None, None)},
    )
    fit = BayesBenchModel().fit(data)
    unflagged = effects_json(fit, CRITERIA)
    fit.diagnostics["tokens"]["flagged"] = True
    out = effects_json(fit, CRITERIA)
    json.dumps(out, allow_nan=False)  # as `save_effects` writes it
    assert out["reason"] is None
    assert {row["metric"] for row in out["effects"]} == {"score", "tokens"}
    assert all(row["flagged"] is (row["metric"] == "tokens") for row in out["effects"])
    # The same effects as before the flag, with only the marker changed.
    assert [{**row, "flagged": False} for row in out["effects"]] == unflagged["effects"]
    assert out["factors"] == design(fit)["factors"] and out["omitted"] == design(fit)["omitted"]
    assert out["metrics"]["tokens"]["diagnostics"]["flagged"] is True
    assert out["metrics"]["score"]["diagnostics"]["flagged"] is False


def test_config_is_empty():
    assert BayesBenchModel().config() == {}
    assert BayesBenchModel.name == "bayesbench"
