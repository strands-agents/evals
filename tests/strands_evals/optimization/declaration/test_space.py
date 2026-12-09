import enum
import threading

import pytest
from strands import tool
from strands.tools.tools import PythonAgentTool

from strands_evals.optimization import (
    Float,
    Int,
    JsonChoice,
    OneOf,
    Space,
    TextValue,
    choice,
    component,
    tool_descriptions,
)


class Window:
    def __init__(self, size: int = 40):
        self.size = size


class Summary:
    def __init__(self, ratio: float = 0.3, keep: int = 10):
        self.ratio = ratio
        self.keep = keep


@tool
def lookup(query: str) -> str:
    """Look up a record."""
    return query


def make_space(**extra):
    return Space(
        {
            "manager": choice(component(Window, size=Int(1, 100)), component(Summary, ratio=Float(0.1, 0.9))),
            "temperature": Float(0.0, 1.0, default=0.7),
            "effort": OneOf("low", "high"),
            "prompt": TextValue(default="You help.", size_cap=50),
            **extra,
        }
    )


BASELINE = {
    "manager": "Window",
    "manager.Window.size": 40,
    "temperature": 0.7,
    "effort": "low",
    "prompt": "You help.",
}


# --- flattening ---


def test_params_flatten_in_declaration_order_with_a_choice_before_its_sub_keys():
    space = make_space()
    assert [p.key for p in space.params()] == [
        "manager",
        "manager.Window.size",
        "manager.Summary.ratio",
        "temperature",
        "effort",
        "prompt",
    ]


def test_param_infos_carry_type_bounds_and_activation():
    space = make_space()
    manager = space.param("manager")
    assert (manager.kind, manager.default, manager.options) == ("choice", "Window", ("Window", "Summary"))
    ratio = space.param("manager.Summary.ratio")
    assert (ratio.kind, ratio.name, ratio.default, ratio.min_value, ratio.max_value) == (
        "float",
        "manager",
        0.3,
        0.1,
        0.9,
    )
    assert ratio.active_when == ("manager", "Summary")
    assert space.param("effort").options == ("low", "high")
    assert space.param("prompt").size_cap == 50
    assert space.param("prompt").source is None


def test_param_infos_carry_log_and_edit_instructions():
    space = Space(
        {
            "steps": Int(1, 100, default=10, log=True),
            "rate": Float(0.001, 1.0, default=0.01, log=True),
            "manager": component(Window, size=Int(1, 100, log=True)),
            "prompt": TextValue(default="You help.", edit_instructions="be brief"),
            "tools": tool_descriptions(lookup, edit_instructions="keep it short"),
        }
    )
    assert space.param("steps").log and space.param("rate").log and space.param("manager.Window.size").log
    assert not make_space().param("temperature").log
    assert space.param("prompt").edit_instructions == "be brief"
    assert space.param("tools.lookup").edit_instructions == "keep it short"


def test_param_infos_carry_the_step():
    space = Space(
        {
            "temperature": Float(0.0, 1.0, default=0.3, step=0.1),
            "manager": component(Window, size=Int(8, 96, step=8)),
            "plain": Int(1, 9, default=3),
        }
    )
    assert space.param("temperature").step == 0.1
    assert space.param("manager.Window.size").step == 8
    assert space.param("plain").step is None


def test_text_without_size_cap_gets_the_derived_cap():
    space = Space({"prompt": TextValue(default="x" * 1000)})
    assert space.param("prompt").size_cap == 3000


def test_a_bare_component_is_a_choice_with_one_alternative():
    space = Space({"manager": component(Window, size=Int(1, 100))})
    assert space.param("manager").options == ("Window",)
    assert space.complete({}) == {"manager": "Window", "manager.Window.size": 40}


def test_tool_descriptions_flatten_to_one_text_key_per_tool():
    space = Space({"tools": tool_descriptions(lookup)})
    info = space.param("tools.lookup")
    assert (info.kind, info.name, info.default, info.size_cap) == ("text", "tools", "Look up a record.", 800)


def test_a_long_tool_description_gets_a_cap_above_its_baseline():
    spec = {"name": "lookup", "description": "x" * 1200, "inputSchema": {"json": {}}}
    long_tool = PythonAgentTool("lookup", spec, lambda tool_use, **kwargs: None)
    assert Space({"tools": tool_descriptions(long_tool)}).param("tools.lookup").size_cap == 3600
    with pytest.raises(TypeError, match="over the size_cap of 1000"):
        Space({"tools": tool_descriptions(long_tool, size_cap=1000)})  # an explicit cap still wins


def test_param_names_the_known_keys_on_a_typo():
    with pytest.raises(KeyError, match="temperature"):
        make_space().param("temprature")


# --- declaration errors ---


@pytest.mark.parametrize(
    ("markers", "match"),
    [
        ({}, "nothing to optimize"),
        ({"a.b": Int(1, 2, default=1)}, "without '.' or '/'"),
        ({"a/b": Int(1, 2, default=1)}, "without '.' or '/'"),
        ({"": Int(1, 2, default=1)}, "without '.' or '/'"),
        ({"x": 3}, "int is not a marker"),
        ({"x": Window()}, "Window is not a marker"),
    ],
)
def test_bad_declarations_fail_at_construction(markers, match):
    with pytest.raises(TypeError, match=match):
        Space(markers)


@pytest.mark.parametrize("marker", [Int(1, 5), Float(0.0, 1.0), TextValue()])
def test_a_marker_without_a_default_fails_outside_tunable(marker):
    with pytest.raises(TypeError, match="no default"):
        Space({"x": marker})


def test_one_of_without_a_default_takes_the_first_option():
    assert Space({"x": OneOf("a", "b")}).param("x").default == "a"


def test_a_default_longer_than_its_size_cap_fails_at_declaration():
    with pytest.raises(TypeError, match="invalid default: prompt: 11 characters, over the size_cap of 10"):
        Space({"prompt": TextValue(default="x" * 11, size_cap=10)})


# --- activity and completion ---


def test_sub_keys_are_active_only_under_their_alternative():
    space = make_space()
    assert space.is_active("manager.Window.size", {})
    assert not space.is_active("manager.Summary.ratio", {})
    assert space.is_active("manager.Summary.ratio", {"manager": "Summary"})
    assert not space.is_active("manager.Window.size", {"manager": "Summary"})


def test_complete_fills_defaults_for_the_baseline():
    assert make_space().complete({}) == BASELINE


def test_complete_follows_a_changed_choice():
    completed = make_space().complete({**BASELINE, "manager": "Summary"})
    assert "manager.Window.size" not in completed
    assert completed["manager.Summary.ratio"] == 0.3


def test_complete_fills_missing_active_keys_from_fill():
    asked = []

    def fill(key):
        asked.append(key)
        return (0.5, "abc123") if key == "manager.Summary.ratio" else None

    completed = make_space().complete({**BASELINE, "manager": "Summary"}, fill=fill)
    assert completed["manager.Summary.ratio"] == 0.5
    assert asked == ["manager.Summary.ratio"]  # never asked for a given key or an inactive one


def test_complete_falls_back_to_the_default_when_fill_returns_none():
    assert make_space().complete({}, fill=lambda key: None) == BASELINE


def test_complete_keeps_a_filled_none():
    space = Space({"mode": OneOf("a", None)})
    assert space.complete({}, fill=lambda key: (None, "abc123")) == {"mode": None}


def test_a_filled_choice_decides_which_sub_keys_are_active():
    def fill(key):
        return ("Summary", "abc123") if key == "manager" else None

    completed = make_space().complete({}, fill=fill)
    assert completed["manager"] == "Summary"
    assert "manager.Window.size" not in completed
    assert completed["manager.Summary.ratio"] == 0.3


def test_complete_turns_a_negative_zero_float_into_zero():
    space = Space({"temperature": Float(-1.0, 1.0, default=0.5)})
    completed = space.complete({"temperature": -0.0})["temperature"]
    assert str(completed) == "0.0"  # -0.0 == 0.0, so compare the text a candidate id hashes
    baseline = Space({"temperature": Float(-1.0, 1.0, default=-0.0)}).complete({})["temperature"]
    assert str(baseline) == "0.0"
    filled = space.complete({}, fill=lambda key: (-0.0, "abc123"))["temperature"]
    assert str(filled) == "0.0"


def test_complete_puts_a_stepped_float_on_its_grid_point():
    space = Space(
        {"temperature": Float(0.0, 1.0, default=0.3, step=0.1), "ratio": Float(0.05, 0.95, step=0.15, default=0.5)}
    )
    # 0.3 and 0.5 as float arithmetic can give them: the same agents as the defaults, so the same values.
    assert space.complete({"temperature": 0.30000000000000004, "ratio": 0.49999999999999994}) == space.complete({})
    assert str(space.complete({"temperature": 0.7000000000000001})["temperature"]) == "0.7"
    filled = space.complete({}, fill=lambda key: (0.6000000000000001, "abc123"))
    assert str(filled["temperature"]) == "0.6"
    assert space.complete({"temperature": 0.25})["temperature"] == 0.25  # off the grid: kept for validate to report
    signed = Space({"x": Float(-1.0, 1.0, default=0.5, step=0.5)})
    assert str(signed.complete({"x": -0.0})["x"]) == "0.0"
    assert str(signed.complete({"x": -1e-12})["x"]) == "0.0"


def test_a_value_just_past_a_bound_is_outside_until_complete_stores_the_bound():
    space = Space({"x": Float(0.0, 0.3, default=0.0, step=0.1)})
    with pytest.raises(ValueError, match="outside"):
        space.validate({"x": 3 * 0.1})  # 0.30000000000000004 > 0.3, as given
    completed = space.complete({"x": 3 * 0.1})
    assert completed == {"x": 0.3}
    space.validate(completed)


@pytest.mark.parametrize(
    ("low", "high", "step", "points"),
    [
        (0.1, 0.7, 0.2, [0.1, 0.3, 0.5, 0.7]),  # 0.1 + 3 * 0.2 is 0.7000000000000001, past the bound
        (0.05, 0.95, 0.15, [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]),  # 0.05 + 3 * 0.15 is 0.49999999999999994
        (-1.0, 1.0, 0.4, [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]),  # -1.0 + 2 * 0.4 is -0.19999999999999996
    ],
)
def test_every_float_sum_on_a_stepped_grid_completes_to_its_decimal_point_within_the_bounds(low, high, step, points):
    space = Space({"x": Float(low, high, default=low, step=step)})
    completed = [space.complete({"x": low + k * step})["x"] for k in range(len(points))]
    assert [repr(value) for value in completed] == [repr(point) for point in points]
    for value in completed:
        space.validate({"x": value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0.3", 1])
def test_complete_leaves_a_non_number_at_a_stepped_key_for_validate(value):
    space = Space({"temperature": Float(0.0, 1.0, default=0.3, step=0.1)})
    completed = space.complete({"temperature": value})
    assert repr(completed["temperature"]) == repr(value)
    with pytest.raises(ValueError, match="temperature"):
        space.validate(completed)


def test_complete_keeps_unknown_keys_so_validate_reports_them():
    completed = make_space().complete({"temprature": 0.2})
    assert completed["temprature"] == 0.2


# --- validation ---


def test_the_baseline_is_valid():
    make_space().validate(BASELINE)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"temperature": 1.5}, "outside"),
        ({"temperature": 1}, "expected float"),
        ({"manager.Window.size": 40.0}, "expected int"),
        ({"manager.Window.size": True}, "expected int"),
        ({"manager.Window.size": 0}, "outside"),
        ({"effort": "medium"}, "not one of"),
        ({"manager": "Missing"}, "not one of"),
        ({"prompt": "x" * 51}, "over the size_cap"),
        ({"prompt": 3}, "expected str"),
        ({"typo": 1}, "not keys of this space"),
        ({"manager.Summary.ratio": 0.5}, "inactive"),
    ],
)
def test_invalid_values_fail_validation(change, message):
    with pytest.raises(ValueError, match=message):
        make_space().validate({**BASELINE, **change})


def test_a_missing_active_key_fails_validation():
    values = {key: value for key, value in BASELINE.items() if key != "manager.Window.size"}
    with pytest.raises(ValueError, match=r"missing: \['manager.Window.size'\]"):
        make_space().validate(values)


def test_validation_reports_every_problem_at_once():
    with pytest.raises(ValueError) as raised:
        make_space().validate({**BASELINE, "temperature": 2.0, "effort": "medium", "typo": 1})
    message = str(raised.value)
    assert "temperature" in message and "effort" in message and "typo" in message


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"temperature": 0.25}, "temperature: 0.25 is not min_value=0.0 plus a multiple of step=0.1"),
        ({"temperature": 0.3000001}, "temperature: 0.3000001 is not"),
        ({"tokens": 300}, "tokens: 300 is not min_value=256 plus a multiple of step=256"),
        ({"tokens": 5120}, "outside"),
    ],
)
def test_values_off_the_step_grid_fail_validation(change, message):
    space = Space(
        {"temperature": Float(0.0, 1.0, default=0.3, step=0.1), "tokens": Int(256, 4096, step=256, default=512)}
    )
    space.validate({"temperature": 0.3, "tokens": 4096})
    space.validate({"temperature": 0.30000000000000004, "tokens": 512})  # on the grid, to Optuna's tolerance
    with pytest.raises(ValueError, match=message):
        space.validate({"temperature": 0.3, "tokens": 512, **change})


def test_an_int_grid_may_be_negative_or_huge():
    space = Space({"n": Int(-10, 10, default=-5, step=5), "big": Int(0, 10**20, default=10**19, step=10**10)})
    space.validate({"n": -10, "big": 10**20 - 10**10})
    with pytest.raises(ValueError, match=r"n: -3 is not .*; big: 99999999999999999999 is not"):
        space.validate({"n": -3, "big": 10**20 - 1})


def test_one_of_validation_compares_types():
    space = Space({"x": OneOf(1, 2)})
    space.validate({"x": 1})
    with pytest.raises(ValueError):
        space.validate({"x": True})


# --- resolution ---


def test_resolve_builds_a_fresh_component_every_call():
    space = make_space()
    values = {**BASELINE, "manager": "Summary", "manager.Summary.ratio": 0.5}
    first = space.resolve("manager", values, None)
    second = space.resolve("manager", values, None)
    assert isinstance(first, Summary) and first.ratio == 0.5
    assert first is not second


def test_resolve_gives_every_build_its_own_copy_of_a_components_fixed_arguments():
    history = [["declared"]]
    space = Space({"manager": component(Summary, ratio=Float(0.1, 0.9), keep=history)})
    baseline = space.complete({})
    first = space.resolve("manager", baseline, None)
    second = space.resolve("manager", baseline, None)
    assert first.keep == second.keep == [["declared"]]
    assert first.keep is not second.keep and first.keep is not history
    assert first.keep[0] is not history[0]  # deep: nested objects are copied too
    first.keep[0].append("first trial")
    assert second.keep == [["declared"]] and history == [["declared"]]


def test_resolve_passes_plain_values_through():
    space = make_space()
    assert space.resolve("temperature", {**BASELINE, "temperature": 0.2}, None) == 0.2
    assert space.resolve("effort", BASELINE, None) == "low"
    assert space.resolve("manager", BASELINE, None).size == 40


def test_resolve_returns_tool_copies_with_the_candidates_descriptions():
    space = Space({"tools": tool_descriptions(lookup)})
    built = space.resolve("tools", {"tools.lookup": "Find it."}, None)
    assert built[0].tool_spec["description"] == "Find it."
    assert lookup.tool_spec["description"] == "Look up a record."


def test_a_choice_with_a_fixed_value_flattens_only_the_components_keys():
    space = Space({"plugin": choice(on=component(Window, size=Int(1, 100)), off=None)})
    assert [p.key for p in space.params()] == ["plugin", "plugin.on.size"]
    assert space.param("plugin").options == ("on", "off")
    assert space.complete({"plugin": "off"}) == {"plugin": "off"}


def test_resolve_builds_a_fresh_component_or_copies_the_fixed_value():
    marker = {"mode": "dense", "seen": []}
    space = Space({"plugin": choice(on=component(Window, size=Int(1, 100)), off=None, preset=marker)})
    on = space.complete({})
    first, second = space.resolve("plugin", on, None), space.resolve("plugin", on, None)
    assert isinstance(first, Window) and first is not second
    assert space.resolve("plugin", {"plugin": "off"}, None) is None
    chosen = {"plugin": "preset"}
    preset, other = space.resolve("plugin", chosen, None), space.resolve("plugin", chosen, None)
    assert preset == other == marker
    assert preset is not marker and preset is not other
    preset["seen"].append("first trial")
    assert other["seen"] == [] and marker["seen"] == []


class Mode(enum.Enum):
    DENSE = "dense"


def summarize(text: str) -> str:
    return text


def test_resolve_returns_fixed_values_that_copying_leaves_as_they_are():
    space = Space({"plugin": choice(off=None, mode=Mode.DENSE, hook=summarize)})
    assert space.resolve("plugin", {"plugin": "off"}, None) is None
    assert space.resolve("plugin", {"plugin": "mode"}, None) is Mode.DENSE
    assert space.resolve("plugin", {"plugin": "hook"}, None) is summarize


def test_resolve_shares_an_object_the_components_factory_refers_to():
    lock = threading.Lock()  # can't be deep-copied, so only a factory can pass it on
    space = Space({"guard": choice(shared=component(lambda: lock))})
    assert space.resolve("guard", {"guard": "shared"}, None) is lock
    assert space.resolve("guard", {"guard": "shared"}, None) is lock


class Pinned:
    def __init__(self, size: int = 6, pin_first: int = 0):
        self.size = size
        self.pin_first = pin_first


def test_a_components_one_of_kwarg_is_a_one_of_key_under_its_alternative():
    space = Space({"manager": choice(window=component(Pinned, size=Int(4, 40), pin_first=OneOf(0, 1)), off=None)})
    info = space.param("manager.window.pin_first")
    assert (info.kind, info.options, info.default, info.active_when) == ("one_of", (0, 1), 0, ("manager", "window"))
    assert space.complete({}) == {"manager": "window", "manager.window.size": 6, "manager.window.pin_first": 0}
    assert space.complete({"manager": "off"}) == {"manager": "off"}
    with pytest.raises(ValueError, match="not one of"):
        space.validate({**space.complete({}), "manager.window.pin_first": True})  # True is not the option 1
    built = space.resolve("manager", {**space.complete({}), "manager.window.pin_first": 1}, None)
    assert isinstance(built, Pinned) and built.pin_first == 1


def test_resolve_takes_declared_names_not_flat_keys():
    with pytest.raises(KeyError):
        make_space().resolve("manager.Window.size", BASELINE, None)


# --- JsonChoice keys ---


def test_a_json_choice_key_reads_as_a_one_of_over_canonical_json():
    space = Space({"tools": JsonChoice([], ["read"], default=[])})
    info = space.param("tools")
    assert (info.kind, info.options, info.default) == ("one_of", ("[]", '["read"]'), "[]")
    assert space.complete({}) == {"tools": "[]"}
    with pytest.raises(ValueError, match="is not one of"):
        space.validate({"tools": '["write"]'})


def test_a_json_choice_resolves_to_the_decoded_value():
    space = Space({"tools": JsonChoice([], ["read"], default=[]), "mode": OneOf("a", "b", default="a")})
    assert space.resolve("tools", {"tools": '["read"]', "mode": "a"}, None) == ["read"]
    assert space.resolve("tools", {"tools": "[]", "mode": "a"}, None) == []
    # A plain OneOf still resolves to the value itself, not through a JSON decode.
    assert space.resolve("mode", {"tools": "[]", "mode": "b"}, None) == "b"
