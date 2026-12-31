import pytest

from strands_evals.tools.evaluation_tools import (
    any_order_match_scorer,
    exact_match_scorer,
    in_order_match_scorer,
)


def test_exact_match_scorer_perfect_match():
    """Test exact match with perfect match"""
    actual = ["step1", "step2", "step3"]
    expected = ["step1", "step2", "step3"]
    assert exact_match_scorer(actual, expected) == 1.0


def test_exact_match_scorer_no_match():
    """Test exact match with no match"""
    actual = ["step1", "step2", "step3"]
    expected = ["step4", "step5", "step6"]
    assert exact_match_scorer(actual, expected) == 0.0


def test_exact_match_scorer_partial_match():
    """Test exact match with partial match"""
    actual = ["step1", "step2", "wrong"]
    expected = ["step1", "step2", "step3"]
    assert exact_match_scorer(actual, expected) == 2 / 3


def test_exact_match_scorer_uneven_match_1():
    """Test exact match with uneven match"""
    actual = ["step2", "wrong"]
    expected = ["step1", "step2", "step3"]
    assert exact_match_scorer(actual, expected) == 0.0


def test_exact_match_scorer_uneven_match_2():
    """Test exact match with uneven match"""
    actual = ["step2", "step1", "step3", "step4"]
    expected = ["step1", "step2", "step3"]
    assert exact_match_scorer(actual, expected) == 1 / 3


def test_exact_match_scorer_empty_actual():
    """Test exact match with empty actual"""
    actual = []
    expected = ["step1", "step2", "step3"]
    assert exact_match_scorer(actual, expected) == 0


def test_exact_match_scorer_empty_expected():
    """Test exact match with empty expected"""
    actual = ["step1", "step2", "step3"]
    expected = []
    assert exact_match_scorer(actual, expected) == 1


def test_exact_match_scorer_both_empty() -> None:
    assert exact_match_scorer([], []) == 1.0


def test_in_order_match_scorer_perfect_order():
    """Test in-order match with perfect order"""
    actual = ["step1", "step2", "step3"]
    expected = ["step1", "step2", "step3"]
    assert in_order_match_scorer(actual, expected) == 1.0


def test_in_order_match_scorer_with_extras():
    """Test in-order match with extra actions"""
    actual = ["step1", "extra", "step2", "step3"]
    expected = ["step1", "step2", "step3"]
    assert in_order_match_scorer(actual, expected) == 1.0


def test_in_order_match_scorer_partial_order():
    """Test in-order match with partial order"""
    actual = ["step1", "step2"]
    expected = ["step1", "step2", "step3"]
    assert in_order_match_scorer(actual, expected) == 2 / 3


def test_in_order_match_scorer_wrong_order():
    """Test in-order match with wrong order"""
    actual = ["step2", "step1", "step3"]
    expected = ["step1", "step2", "step3"]
    assert in_order_match_scorer(actual, expected) == 1 / 3  # Only step3 matches in order


def test_in_order_match_scorer_empty_actual():
    """Test in-order match with empty actual"""
    actual = []
    expected = ["step1", "step2", "step3"]
    assert in_order_match_scorer(actual, expected) == 0


def test_in_order_match_scorer_empty_expected():
    """Test in-order match with empty expected"""
    actual = ["step1", "step2", "step3"]
    expected = []
    assert in_order_match_scorer(actual, expected) == 1


def test_any_order_match_scorer_perfect_match():
    """Test any-order match with all actions present"""
    actual = ["step3", "step1", "step2"]
    expected = ["step1", "step2", "step3"]
    assert any_order_match_scorer(actual, expected) == 1.0


def test_any_order_match_scorer_with_extras():
    """Test any-order match with extra actions"""
    actual = ["step3", "extra", "step1", "step2"]
    expected = ["step1", "step2", "step3"]
    assert any_order_match_scorer(actual, expected) == 1.0


def test_any_order_match_scorer_partial_match():
    """Test any-order match with partial match"""
    actual = ["step1", "step2"]
    expected = ["step1", "step2", "step3"]
    assert any_order_match_scorer(actual, expected) == 2 / 3


def test_any_order_match_scorer_empty_actual():
    """Test any-order match with empty actual"""
    actual = []
    expected = ["step1", "step2", "step3"]
    assert any_order_match_scorer(actual, expected) == 0


def test_any_order_match_scorer_empty_expected():
    """Test any-order match with empty expected"""
    actual = ["step1", "step2", "step3"]
    expected = []
    assert any_order_match_scorer(actual, expected) == 1


@pytest.mark.parametrize(
    ("actual", "expected_score"),
    [
        (["search", "search", "read"], 1.0),
        (["read", "search", "search"], 1.0),
        (["search", "read"], 2 / 3),
        (["read", "extra", "search", "search", "search"], 1.0),
        (["read", "read", "read", "search"], 2 / 3),
        (["search"], 1 / 3),
    ],
)
def test_any_order_match_scorer_repeated_actions(actual: list[str], expected_score: float) -> None:
    """Each expected occurrence requires a distinct actual occurrence."""
    expected = ["search", "search", "read"]
    assert any_order_match_scorer(actual, expected) == expected_score


def test_any_order_match_scorer_non_string_actions() -> None:
    """Hashable non-string actions retain occurrence-based matching."""
    assert any_order_match_scorer([2, 1, 1], [1, 1, 2]) == 1.0


@pytest.mark.parametrize("action", [{"name": "search"}, ["search"]])
def test_any_order_match_scorer_unhashable_actions(action: object) -> None:
    """Unhashable actions remain unsupported."""
    with pytest.raises(TypeError, match="unhashable type"):
        any_order_match_scorer([action], [action])


def test_any_order_match_scorer_both_empty() -> None:
    assert any_order_match_scorer([], []) == 1.0
