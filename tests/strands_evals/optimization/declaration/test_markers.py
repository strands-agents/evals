import functools
import threading

import pytest
from strands import tool
from strands.context_manager import ContextManager

from strands_evals.optimization import Float, Int, JsonChoice, OneOf, TextValue, choice, component, tool_descriptions
from strands_evals.optimization.declaration.markers import _default_size_cap, _ValueMarker


class Manager:
    def __init__(self, window_size: int = 40, ratio: float = 0.5, factory: str = "x"):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self.ratio = ratio
        self.factory = factory


class OtherManager:
    def __init__(self, depth: int = 2):
        self.depth = depth


def make_manager(window_size: int = 8) -> Manager:
    return Manager(window_size=window_size)


# --- Int / Float ---


def test_int_keeps_bounds_and_default():
    marker = Int(1, 10, default=3, log=True)
    assert (marker.min_value, marker.max_value, marker.default, marker.log) == (1, 10, 3, True)


def test_int_default_is_optional():
    assert Int(1, 10).default is None


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: Int(1, 10, default=11), "default must lie in"),
        (lambda: Int(1, 10, default=0), "default must lie in"),
        (lambda: Int(10, 1), "bounds are empty"),
        (lambda: Int(0, 10, log=True), "needs min_value > 0"),
        (lambda: Int(1.5, 10), "bounds must be integers"),  # type: ignore[arg-type]
        (lambda: Int(1, 10, default=True), "default must lie in"),
        (lambda: Int(1, 10, default=2.0), "default must lie in"),  # type: ignore[arg-type]
    ],
)
def test_int_rejects_bad_declarations(make, match):
    with pytest.raises(TypeError, match=match):
        make()


def test_float_stores_floats_so_an_integer_default_hashes_like_a_proposed_float():
    marker = Float(0, 2, default=1)
    assert marker.default == 1.0 and type(marker.default) is float
    assert type(marker.min_value) is float and type(marker.max_value) is float


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: Float(0.0, 1.0, default=1.5), "default must lie in"),
        (lambda: Float(1.0, 0.0), "bounds are empty"),
        (lambda: Float(-1.0, 1.0, log=True), "needs min_value > 0"),
        (lambda: Float(0.0, 1.0, default=False), "default must lie in"),
        (lambda: Float("0", 1.0), "bounds must be finite numbers"),  # type: ignore[arg-type]
        # NaN compares False, so min_value > max_value alone wouldn't catch it.
        (lambda: Float(float("nan"), 1.0), "bounds must be finite numbers"),
        (lambda: Float(0.0, float("inf")), "bounds must be finite numbers"),
        (lambda: Float(0.0, 1.0, default=float("nan")), "default must lie in"),
    ],
)
def test_float_rejects_bad_declarations(make, match):
    with pytest.raises(TypeError, match=match):
        make()


def test_int_and_float_keep_their_step():
    assert Int(256, 4096, default=512, step=256).step == 256
    stepped = Float(0, 1, default=0.5, step=0.1)
    assert stepped.step == 0.1 and type(stepped.step) is float
    assert Float(0.05, 0.95, default=0.5, step=0.15).default == 0.5  # 0.05 + 3 * 0.15, as decimals
    from_ints = Float(0, 10, default=4, step=2)
    assert (from_ints.min_value, from_ints.max_value, from_ints.default, from_ints.step) == (0.0, 10.0, 4.0, 2.0)
    assert all(type(v) is float for v in (from_ints.min_value, from_ints.max_value, from_ints.default, from_ints.step))
    assert Int(1, 10).step is None and Float(0.0, 1.0).step is None


def test_an_int_step_of_one_is_no_step():
    assert Int(1, 9, step=1).step is None
    assert Int(1, 64, step=1, log=True).log


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: Int(0, 10, step=0), "step must be positive"),
        (lambda: Int(0, 10, step=True), "step must be positive"),
        (lambda: Int(0, 10, step=2.0), "step must be positive"),  # type: ignore[arg-type]
        (lambda: Int(1, 64, step=2, log=True), "step= or log=True, not both"),
        (lambda: Int(0, 10, step=3), "max_value 10 is not min_value=0 plus a multiple of step=3"),
        (lambda: Int(0, 9, default=4, step=3), "default 4 is not"),
        (lambda: Float(0.0, 1.0, step=-0.1), "step must be positive"),
        (lambda: Float(0.0, 1.0, step=float("nan")), "step must be positive"),
        (lambda: Float(0.1, 1.0, step=0.1, log=True), "step= or log=True, not both"),
        (lambda: Float(0.0, 1.0, step=0.3), "max_value 1.0 is not"),
        (lambda: Float(0.0, 1.0, default=0.25, step=0.1), "default 0.25 is not"),
        # Declared values must be grid points themselves; a value near one names it.
        (
            lambda: Float(0.0, 1.0, default=3 * 0.1, step=0.1),
            "default 0.30000000000000004 is not .* nearest point is 0.3$",
        ),
        (lambda: Float(0.0, 3 * 0.1, step=0.1), "max_value 0.30000000000000004 is not"),
        (lambda: Float(0.0, 1.0, step=1 / 3), "max_value 1.0 is not .* nearest point is 0.9999999999999999$"),
        # On the grid as ints, but 2**53 + 1 is stored as the float 2**53, which isn't.
        (lambda: Float(0, 2**53 + 1, default=0, step=3), "max_value 9007199254740992.0 is not"),
    ],
)
def test_a_bad_step_fails_at_declaration(make, match):
    with pytest.raises(TypeError, match=match):
        make()


@pytest.mark.parametrize(
    "make",
    [
        lambda: Int(0, 10, step=-2),
        lambda: Float(0.0, 1.0, step=0.0),
        lambda: Float(0.0, 1.0, step=float("inf")),
        lambda: Float(0.0, 1.0, step=True),
        lambda: Float(0.0, 1.0, step="0.1"),  # type: ignore[arg-type]
    ],
)
def test_a_step_that_is_negative_zero_or_not_a_finite_number_fails_at_declaration(make):
    with pytest.raises(TypeError, match="step must be positive"):
        make()


def test_filling_a_default_keeps_the_step_and_checks_the_grid():
    assert Int(0, 100, step=10)._with_default(40).step == 10
    assert Float(0.0, 1.0, step=0.1)._with_default(0.7).step == 0.1
    with pytest.raises(TypeError, match="default 45 is not"):
        Int(0, 100, step=10)._with_default(45)


def test_component_checks_a_constructor_default_against_the_step():
    assert component(Manager, window_size=Int(0, 96, step=8)).tunable["window_size"].default == 40
    with pytest.raises(TypeError, match="doesn't fit its marker"):
        component(Manager, window_size=Int(0, 100, step=25))


# --- OneOf ---


def test_one_of_default_is_unset_until_filled():
    marker = OneOf("low", "high")
    assert marker.options == ("low", "high")
    assert marker._with_default("high").default == "high"


def test_one_of_accepts_none_as_an_option_and_default():
    assert OneOf(None, "x", default=None).default is None


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: OneOf(), "at least one option"),
        (lambda: OneOf("a", "a"), "must be distinct"),
        (lambda: OneOf("a", ["b"]), "must be str, int"),  # type: ignore[arg-type]
        (lambda: OneOf("a", "b", default="c"), "is not one of"),
        (lambda: OneOf(1, 2, default=True), "is not one of"),  # True == 1, but it is not the option 1
        (lambda: OneOf(0.5, float("nan")), "must be finite"),  # NaN never equals itself, so it could never be chosen
        (lambda: OneOf(0.5, float("inf")), "must be finite"),
    ],
)
def test_one_of_rejects_bad_declarations(make, match):
    with pytest.raises(TypeError, match=match):
        make()


def test_one_of_without_a_default_reads_as_unset():
    assert repr(OneOf("a", "b").default) == "<unset>"


def test_one_of_tells_true_from_one():
    marker = OneOf(1, True)
    assert marker.options == (1, True)


# --- TextValue ---


def test_text_value_keeps_its_settings():
    marker = TextValue(default="hi", size_cap=10, edit_instructions="be brief")
    assert (marker.default, marker.size_cap, marker.edit_instructions) == ("hi", 10, "be brief")


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: TextValue(default=3), "default must be a str"),  # type: ignore[arg-type]
        (lambda: TextValue(default="x", size_cap=0), "size_cap must be a positive integer"),
        (lambda: TextValue(default="x", size_cap=True), "size_cap must be a positive integer"),
        (lambda: TextValue(default="x", edit_instructions=123), "edit_instructions must be a str"),  # type: ignore[arg-type]
    ],
)
def test_text_value_rejects_bad_declarations(make, match):
    with pytest.raises(TypeError, match=match):
        make()


def test_default_size_cap_is_at_least_2000_and_three_times_the_baseline():
    assert _default_size_cap("x" * 10) == 2000
    assert _default_size_cap("x" * 1000) == 3000


# --- component ---


def test_component_splits_tunable_and_fixed_kwargs():
    declared = component(Manager, window_size=Int(1, 100, default=20), factory="kept")
    assert declared.label == "Manager"
    assert set(declared.tunable) == {"window_size"}
    assert declared.fixed == {"factory": "kept"}


def test_component_takes_a_missing_default_from_the_constructor():
    declared = component(Manager, window_size=Int(1, 100), ratio=Float(0.0, 1.0))
    assert declared.tunable["window_size"].default == 40
    assert declared.tunable["ratio"].default == 0.5


def test_component_accepts_a_plain_function():
    declared = component(make_manager, window_size=Int(1, 100))
    assert declared.label == "make_manager"
    assert declared.tunable["window_size"].default == 8


def test_component_builds_fresh_instances():
    declared = component(Manager, window_size=Int(1, 100, default=20))
    first, second = declared.build({"window_size": 5}), declared.build({"window_size": 5})
    assert first is not second
    assert first.window_size == 5


class Keeper:
    def __init__(self, size: int = 4, history=None, also=None):
        self.size = size
        self.history = history
        self.also = also


def test_component_gives_every_build_its_own_copy_of_the_fixed_kwargs():
    history = [["declared"]]
    declared = component(Keeper, size=Int(1, 10), history=history, also=history)
    first, second = declared.build({"size": 2}), declared.build({"size": 3})
    assert first.history == second.history == [["declared"]]
    assert first.history is not history and first.history is not second.history
    assert first.history[0] is not history[0]
    assert first.also is first.history  # two kwargs naming one object still name one object in a build
    first.history[0].append("first trial")
    assert second.history == [["declared"]] and history == [["declared"]]


def test_component_probe_build_leaves_the_declared_fixed_kwargs_unchanged():
    class Appends:
        def __init__(self, seen):
            seen.append("built")

    seen = []
    declared = component(Appends, seen=seen)
    declared.build({})
    assert seen == []


class Locked:
    def __init__(self, lock=None):
        self.lock = lock


def test_component_with_a_fixed_kwarg_that_cant_be_copied_fails_at_declaration():
    with pytest.raises(TypeError, match=r"component\(Locked\): lock= can't be deep-copied") as raised:
        component(Locked, lock=threading.Lock())
    assert "pass component() a function that builds the object and its lock on each call" in str(raised.value)
    assert "rejects its own defaults" not in str(raised.value)
    assert raised.value.__cause__ is not None


class Recursive:
    def __deepcopy__(self, memo):
        raise RecursionError("maximum recursion depth exceeded")


def test_component_reports_any_copy_error_as_a_type_error():
    with pytest.raises(TypeError, match=r"lock= can't be deep-copied \(RecursionError: maximum") as raised:
        component(Locked, lock=Recursive())
    assert isinstance(raised.value.__cause__, RecursionError)


def test_component_whose_constructor_rejects_its_defaults_fails_at_declaration():
    with pytest.raises(TypeError, match="rejects its own defaults") as raised:
        component(Manager, window_size=Int(0, 100, default=0))
    assert isinstance(raised.value.__cause__, ValueError)


def test_component_with_an_unknown_kwarg_fails_at_declaration_naming_it():
    with pytest.raises(TypeError, match=r"no keyword arguments named \['no_such_arg'\]"):
        component(Manager, no_such_arg=1)
    with pytest.raises(TypeError, match=r"no keyword arguments named \['missing'\]"):
        component(Manager, missing=Int(1, 5))


def test_component_rejects_a_kwarg_named_like_a_star_args_parameter():
    class Takes:
        def __init__(self, *args, size=1):
            self.size = size

    with pytest.raises(TypeError, match=r"no keyword arguments named \['args'\]"):
        component(Takes, args=1)


def test_component_without_a_default_anywhere_fails():
    def build(**kwargs):
        return kwargs

    with pytest.raises(TypeError, match="has no default"):
        component(build, missing=Int(1, 5))


def test_component_constructor_default_outside_the_bounds_fails():
    with pytest.raises(TypeError, match="doesn't fit"):
        component(Manager, window_size=Int(1, 10))


@tool
def lookup(query: str) -> str:
    """Look up a record."""
    return query


def test_component_takes_a_one_of_kwarg_as_tunable():
    declared = component(Manager, factory=OneOf("x", "y"), ratio=0.2)
    assert declared.tunable["factory"].options == ("x", "y")
    assert declared.fixed == {"ratio": 0.2}
    assert declared.build({"factory": "y"}).factory == "y"


def test_component_one_of_without_default_takes_the_constructor_default():
    assert component(Manager, factory=OneOf("y", "x")).tunable["factory"].default == "x"


class Pinned:
    def __init__(self, pin_first):  # no default: a OneOf falls back to its first option
        self.pin_first = pin_first


def test_component_one_of_without_any_default_takes_its_first_option():
    declared = component(Pinned, pin_first=OneOf(0, 1))
    assert declared.tunable["pin_first"].default == 0


class Optional:
    def __init__(self, temperature: float | None = None, pin_first: int | None = None):
        self.temperature = temperature
        self.pin_first = pin_first


@pytest.mark.parametrize("marker", [Int(0, 5), Float(0.0, 1.0)])
def test_component_number_whose_constructor_default_is_none_fails_at_component(marker):
    with pytest.raises(TypeError, match="default for temperature= is None; pass default="):
        component(Optional, temperature=marker)


def test_component_number_with_its_own_default_ignores_a_none_constructor_default():
    assert component(Optional, temperature=Float(0.0, 1.0, default=0.3)).tunable["temperature"].default == 0.3


def test_component_one_of_may_take_a_none_constructor_default_as_an_option():
    assert component(Optional, pin_first=OneOf(None, 1)).tunable["pin_first"].default is None
    with pytest.raises(TypeError, match="doesn't fit"):
        component(Optional, pin_first=OneOf(0, 1))  # None is not an option: pass default=


def test_component_one_of_on_a_real_context_manager():
    # strands' ContextManager declares archive: ArchiveConfig | bool | None = None.
    assert component(ContextManager, archive=OneOf(None, False)).tunable["archive"].default is None
    with pytest.raises(TypeError, match="doesn't fit"):
        component(ContextManager, archive=OneOf(True, False))  # None is not an option: pass default=
    assert component(ContextManager, archive=OneOf(True, False, default=True)).tunable["archive"].default is True


def test_component_one_of_whose_constructor_default_is_not_an_option_fails():
    with pytest.raises(TypeError, match="doesn't fit"):
        component(Manager, factory=OneOf("y", "z"))


@pytest.mark.parametrize(
    "marker",
    [
        TextValue(default="x"),
        tool_descriptions(lookup),
        choice(component(OtherManager)),
        component(OtherManager),
    ],
)
def test_component_rejects_markers_other_than_int_float_and_one_of(marker):
    with pytest.raises(TypeError, match="only Int, Float, and OneOf"):
        component(Manager, factory=marker)


def test_component_rejects_a_non_callable():
    with pytest.raises(TypeError, match="needs a class or callable"):
        component("Manager")  # type: ignore[arg-type]


def test_component_accepts_any_kwarg_when_the_constructor_takes_kwargs():
    def build(**kwargs):
        return kwargs

    assert component(build, anything=1).fixed == {"anything": 1}


# --- choice ---


def test_choice_labels_default_to_class_names_in_order():
    declared = choice(component(Manager), component(OtherManager))
    assert list(declared.alternatives) == ["Manager", "OtherManager"]
    assert [c.label for c in declared.alternatives.values()] == ["Manager", "OtherManager"]


def test_choice_keyword_labels_keep_their_order_and_reach_the_components():
    declared = choice(summary=component(OtherManager), window=component(Manager))
    assert list(declared.alternatives) == ["summary", "window"]  # the first keyword is the baseline
    assert [c.label for c in declared.alternatives.values()] == ["summary", "window"]


def test_choice_with_the_same_class_twice_needs_keyword_labels():
    with pytest.raises(TypeError, match="keyword"):
        choice(component(Manager, ratio=0.1), component(Manager, ratio=0.9))
    declared = choice(low=component(Manager, ratio=0.1), high=component(Manager, ratio=0.9))
    assert list(declared.alternatives) == ["low", "high"]


def test_one_component_can_sit_in_two_choices_under_different_labels():
    shared = component(Manager)
    first = choice(window=shared, other=component(OtherManager))
    second = choice(sliding=shared, other=component(OtherManager))
    assert first.alternatives["window"].label == "window"
    assert second.alternatives["sliding"].label == "sliding"
    assert shared.label == "Manager"


def test_choice_rejects_mixed_positional_and_keyword_alternatives():
    with pytest.raises(TypeError, match="not both"):
        choice(component(Manager), other=component(OtherManager))


@pytest.mark.parametrize("label", ["b.c", "b/c", ""])
def test_choice_rejects_bad_labels(label):
    with pytest.raises(TypeError, match="labels must be non-empty"):
        choice(**{"a": component(Manager), label: component(OtherManager)})


def test_choice_rejects_non_components():
    with pytest.raises(TypeError, match="at least one alternative"):
        choice()
    with pytest.raises(TypeError, match="positional component"):
        choice(Manager)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "factory", [lambda size=1: size, functools.partial(Manager, ratio=0.2)], ids=["lambda", "partial"]
)
def test_choice_needs_a_keyword_label_for_a_lambda_or_partial(factory):
    with pytest.raises(TypeError, match="label it by keyword"):
        choice(component(factory))
    assert list(choice(small=component(factory)).alternatives) == ["small"]


def test_choice_takes_fixed_values_by_keyword_as_is():
    marker = {"mode": "dense"}
    declared = choice(on=component(Manager), off=None, preset=marker)
    assert list(declared.alternatives) == ["on", "off", "preset"]
    assert declared.alternatives["on"].label == "on"
    assert declared.alternatives["off"] is None
    assert declared.alternatives["preset"] is marker


def test_choice_with_a_fixed_value_that_cant_be_copied_fails_at_declaration():
    with pytest.raises(TypeError, match=r"choice\(held=...\) can't be deep-copied") as raised:
        choice(on=component(Manager), held=Locked(threading.Lock()))
    assert "declare it with component() so each build constructs one" in str(raised.value)
    assert raised.value.__cause__ is not None


def test_choice_rejects_a_positional_fixed_value():
    with pytest.raises(TypeError, match="by keyword"):
        choice(component(Manager), None)  # type: ignore[arg-type]


def test_choice_rejects_a_class_as_a_fixed_value():
    with pytest.raises(TypeError, match=r"wrap it: component\(Manager, ...\)"):
        choice(on=Manager, off=None)


@pytest.mark.parametrize("marker", [Int(1, 5, default=2), OneOf("a", "b"), choice(component(OtherManager))])
def test_choice_rejects_a_marker_as_a_fixed_value(marker):
    with pytest.raises(TypeError, match="component\\(...\\) or a fixed value"):
        choice(on=component(Manager), off=marker)


# --- value markers ---


@pytest.mark.parametrize(
    ("marker", "default"), [(Int(1, 5), 2), (Float(0.0, 1.0), 0.5), (OneOf("a", "b"), "b"), (TextValue(), "x")]
)
def test_value_markers_fill_a_default_into_a_copy(marker, default):
    assert isinstance(marker, _ValueMarker)
    filled = marker._with_default(default)
    assert type(filled) is type(marker) and filled.default == default
    assert marker.default is not default  # the declared marker is left unfilled


# --- JsonChoice ---


def test_json_choice_carries_options_as_canonical_json():
    marker = JsonChoice({"b": 2, "a": 1}, ["read"], "auto", default={"a": 1, "b": 2})
    assert marker.options == ('{"a":1,"b":2}', '["read"]', '"auto"')
    assert marker.default == '{"a":1,"b":2}'  # key order never splits one value into two options


def test_json_choice_fills_a_parameter_default_as_canonical_json():
    assert JsonChoice([], ["read"])._with_default(["read"]).default == '["read"]'
    assert JsonChoice((), ("read",))._with_default(()).default == "[]"  # a tuple reads as its JSON array


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: JsonChoice([], object()), "must be JSON values"),
        (lambda: JsonChoice([float("nan")]), "must be JSON values"),
        (lambda: JsonChoice({"a": 1, "b": 2}, {"b": 2, "a": 1}), "distinct"),
        (lambda: JsonChoice([], ["read"], default=["write"]), "not one of"),
        (lambda: JsonChoice([], ["read"], default=object()), "must be JSON values"),
    ],
)
def test_json_choice_rejects_bad_declarations(make, match):
    with pytest.raises(TypeError, match=match):
        make()


def test_component_rejects_a_json_choice_kwarg():
    with pytest.raises(TypeError, match="JsonChoice.*own marker"):
        component(Manager, window_size=JsonChoice([1], [2]))
