"""Markers for plain values and components: what may change about an agent."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import math
from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any, TypeVar, cast

from ...types.optimization import Value


class _Unset:
    """The type of `_UNSET`; named in reprs, so `OneOf("a", "b").default` reads as unset."""

    def __repr__(self) -> str:
        return "<unset>"


# `OneOf(default=)` not given: `None` can be an option, so `OneOf` needs its own sentinel.
_UNSET: Any = _Unset()


class _Marker:
    """Base of every marker, so `component()` and `choice()` can reject the ones they can't take."""


class _ValueMarker(_Marker):
    """Base of the markers for one plain value: `Int`, `Float`, `OneOf`, `TextValue`.

    Without `default=`, `tunable` fills in the wrapped function's parameter default, so `fn()` and the
    baseline build the same agent (`component()` likewise takes the constructor parameter's default
    for an `Int` / `Float` / `OneOf` kwarg). With neither, `tunable`, `component()`, or `Space` raises
    `TypeError`, which is always the case under `build_task`'s `space=` (no function). Only `OneOf`
    falls back further, to its first option.

    Attributes:
        default: The baseline value; None (`OneOf`: unset, since None can be an option) until filled in.
    """

    default: Any

    def _has_default(self) -> bool:
        """Whether `default=` was given or filled in; None means unset."""
        return self.default is not None

    def _with_default(self, default: Any) -> _ValueMarker:
        """A copy with `default` filled in, re-running the declaration checks on it; raises `TypeError`."""
        raise NotImplementedError


class Int(_ValueMarker):
    """An integer argument with inclusive bounds; without `default=`, the parameter's (see `_ValueMarker`)."""

    def __init__(
        self, min_value: int, max_value: int, *, default: int | None = None, log: bool = False, step: int | None = None
    ):
        """Declare a tunable integer.

        Args:
            min_value: Smallest allowed value.
            max_value: Largest allowed value.
            default: The baseline value; omit to use the wrapped parameter's default.
            log: Search on a log scale.
            step: Allow only `min_value + k * step`, e.g. `Int(256, 4096, step=256)`; can't be combined
                with `log=True`. `step=1` is the same as no step.

        Raises:
            TypeError: Bounds that aren't integers or are empty, `log=True` with `min_value <= 0`, a
                default that isn't an integer in `[min_value, max_value]`, a `step` that isn't a positive
                integer or is above 1 with `log=True`, or a `max_value` or default off the step's grid.
        """
        if _is_int(step) and step == 1:
            step = None  # step=1 allows every integer, which is no step, so `log=True` may take it
        _check_number("Int", min_value, max_value, default, log, step, valid=_is_int, expected="integers")
        _check_grid("Int", min_value, max_value, default, step)
        self.min_value = min_value
        self.max_value = max_value
        self.default = default
        self.log = log
        self.step = step

    def _with_default(self, default: Any) -> Int:
        return Int(self.min_value, self.max_value, default=default, log=self.log, step=self.step)


class Float(_ValueMarker):
    """A float argument with inclusive bounds; without `default=`, the parameter's (see `_ValueMarker`)."""

    def __init__(
        self,
        min_value: float,
        max_value: float,
        *,
        default: float | None = None,
        log: bool = False,
        step: float | None = None,
    ):
        """Declare a tunable float.

        Args:
            min_value: Smallest allowed value.
            max_value: Largest allowed value.
            default: The baseline value; omit to use the wrapped parameter's default.
            log: Search on a log scale.
            step: Allow only `min_value + k * step`, e.g. `Float(0.0, 1.0, step=0.1)`; can't be combined
                with `log=True`. The points are the decimals written (0.3, not `3 * 0.1`). A proposed
                value within 1e-8 steps of a point, such as 0.30000000000000004, is on the grid:
                `Space.complete` stores the point instead, and `Space.validate` accepts it if it lies
                within the bounds.

        Raises:
            TypeError: Bounds that aren't finite numbers or are empty, `log=True` with `min_value <= 0`, a
                default that isn't a finite number in `[min_value, max_value]`, a `step` that isn't a positive
                finite number or is combined with `log=True`, or a `max_value` or default that isn't a grid
                point itself (0.30000000000000004 isn't; the message names the nearest point).
        """
        _check_number(
            "Float", min_value, max_value, default, log, step, valid=_is_finite_number, expected="finite numbers"
        )
        # Stored as floats, so an integer default (`temperature=1`) hashes like the 1.0 a search proposes;
        # `+ 0.0` turns -0.0 into 0.0, so both get the same candidate id.
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.default = None if default is None else float(default) + 0.0
        self.log = log
        self.step = None if step is None else float(step)
        _check_grid("Float", self.min_value, self.max_value, self.default, self.step)  # on the stored floats

    def _with_default(self, default: Any) -> Float:
        return Float(self.min_value, self.max_value, default=default, log=self.log, step=self.step)


class OneOf(_ValueMarker):
    """A choice among plain values; without `default=`, the parameter's, else the first option."""

    def __init__(self, *options: Value, default: Value = _UNSET):
        """Declare a choice among plain values.

        Args:
            *options: The plain values to choose from.
            default: The baseline value; omit to use the wrapped parameter's default, or the first option.

        Raises:
            TypeError: No options, an option that isn't a plain value (NaN and infinity included),
                duplicate options, or a default that isn't one of the options.
        """
        if not options:
            raise TypeError("OneOf needs at least one option")
        for option in options:
            if not isinstance(option, Value):
                raise TypeError(
                    f"OneOf options must be str, int, float, bool, or None, got {option!r}; "
                    "use choice(component(...)) for objects"
                )
            if isinstance(option, float) and not math.isfinite(option):
                # NaN never equals itself, so it could never be chosen or validated, and neither
                # NaN nor infinity is valid JSON in a candidate's values.
                raise TypeError(f"OneOf options must be finite, got {option!r}")
        if len({(type(option), option) for option in options}) != len(options):
            raise TypeError(f"OneOf options must be distinct, got {list(options)!r}")
        if default is not _UNSET and not _is_option(default, options):
            raise TypeError(f"OneOf default {default!r} is not one of {list(options)!r}")
        self.options = options
        self.default = default

    def _has_default(self) -> bool:
        return self.default is not _UNSET  # None can be an option, so unset is _UNSET

    def _with_default(self, default: Any) -> OneOf:
        return OneOf(*self.options, default=default)


class JsonChoice(OneOf):
    """A choice among JSON values (lists and objects included), carried as canonical JSON text.

    Each option is stored as its canonical JSON (sorted keys, no spaces), so a candidate's value is
    plain text and searches, records, and the score model treat the key as any other choice.
    `Space.resolve` decodes the chosen text back to its JSON value for the factory. `--tune
    PATH=JSON_LIST` declares one when a list or object is among the options, e.g.
    `--tune 'builtinTools=[[],["read"]]'` for the tool sets an agent may run with.
    """

    def __init__(self, *options: Any, default: Any = _UNSET):
        """Declare a choice among JSON values.

        Args:
            *options: The JSON values to choose from; scalars, lists, and objects may be mixed.
            default: The baseline value; omit to use the wrapped parameter's default, or the first option.

        Raises:
            TypeError: No options, an option that isn't a JSON value (NaN and infinity included),
                options whose canonical JSON repeats, or a default that isn't one of the options.
        """
        canonical = tuple(_canonical_json("JsonChoice options", option) for option in options)
        super().__init__(
            *canonical, default=_UNSET if default is _UNSET else _canonical_json("JsonChoice default", default)
        )

    def _with_default(self, default: Any) -> JsonChoice:
        # The stored options are already canonical text; only the new default still needs encoding.
        marker = JsonChoice.__new__(JsonChoice)
        OneOf.__init__(marker, *self.options, default=_canonical_json("JsonChoice default", default))
        return marker


class TextValue(_ValueMarker):
    """A text knob; `size_cap` rejects prompt bloat. Without `default=`, the parameter's (see `_ValueMarker`)."""

    def __init__(
        self, *, default: str | None = None, size_cap: int | None = None, edit_instructions: str | None = None
    ):
        """Declare a tunable text.

        Args:
            default: The baseline text; omit to use the wrapped parameter's default.
            size_cap: Max characters; None means `max(2000, 3 * len(default))`.
            edit_instructions: Shown to the proposer next to this value.

        Raises:
            TypeError: A default or `edit_instructions` that isn't a str, or a `size_cap` that isn't a
                positive integer.
        """
        _check_str("TextValue default", default)
        _check_positive_int("size_cap", size_cap)
        _check_str("edit_instructions", edit_instructions)
        self.default = default
        self.size_cap = size_cap
        self.edit_instructions = edit_instructions

    def _with_default(self, default: Any) -> TextValue:
        return TextValue(default=default, size_cap=self.size_cap, edit_instructions=self.edit_instructions)


class Component(_Marker):
    """One constructible alternative, returned by `component()`.

    Create it with `component()`, which fills defaults and probes the constructor; constructing it
    directly skips those checks.

    Attributes:
        factory: The class or callable to construct.
        fixed: Constructor kwargs that aren't tunable; every build gets its own deep copy of them.
        tunable: Constructor kwargs declared as `Int` / `Float` / `OneOf`, each with a default.
        label: The alternative's label inside a `choice()`; the class name by default.
    """

    def __init__(
        self,
        factory: Callable[..., Any],
        fixed: dict[str, Any],
        tunable: dict[str, Int | Float | OneOf],
        label: str | None = None,
    ):
        self.factory = factory
        self.fixed = fixed
        self.tunable = tunable
        self.label: str = label if label is not None else getattr(factory, "__name__", type(factory).__name__)

    def build(self, values: dict[str, Any]) -> Any:
        """A fresh instance through the real constructor, with `values` for the tunable kwargs.

        The fixed kwargs are deep-copied together on every call (see `component()`), so two kwargs
        that name one object still name one (new) object in the build.
        """
        return self.factory(**copy.deepcopy(self.fixed), **values)

    def _labeled(self, label: str) -> Component:
        """A copy carrying `label`; a copy, because one component may sit in several choices."""
        return Component(self.factory, self.fixed, self.tunable, label)


class Choice(_Marker):
    """A swap between alternatives, returned by `choice()`.

    Create it with `choice()`, which checks the labels; constructing it directly skips that.

    Attributes:
        alternatives: Label -> a `Component` or a fixed value (deep-copied for every build),
            baseline first; each component's `label` is its key.
    """

    def __init__(self, alternatives: dict[str, Component | Any]):
        self.alternatives = alternatives


def component(factory: Callable[..., Any], /, **kwargs: Any) -> Component:
    """Declare one constructible alternative; `Int`/`Float`/`OneOf` kwargs are tunable, others are fixed.

    `factory` is positional-only, so a constructor kwarg named `factory` can still be passed. An
    `Int` / `Float` / `OneOf` kwarg without `default=` takes the constructor parameter's default
    (a `OneOf` without one, its first option), e.g.
    `component(SlidingWindowConversationManager, window_size=Int(4, 40), pin_first=OneOf(None, 1))`
    (the constructor's defaults, 40 and None, are the baseline). A constructor default of None
    doesn't count for an `Int` / `Float`: pass `default=`.

    The constructor is probed once, here, with its defaults, so its side effects (a client it
    creates) run at declaration and the probed instance is discarded. A positional label comes from
    the factory's `__name__`, so a lambda or a `functools.partial` must be labeled by keyword in
    `choice()`.

    Other kwargs are fixed and copied fresh on every build (`fn()` included): each build gets one
    deep copy of them all, so builds don't share them, and two kwargs naming one object still name
    one object. What they refer to is copied too, e.g. the object behind a bound method, and an
    `object()` sentinel becomes a new object that `is` no longer matches. Functions, classes, and
    enum members, which `deepcopy` returns as they are, stay shared. A fixed kwarg that can't be
    deep-copied (such as an `Agent`, which holds a lock) raises here: construct it in the factory
    instead, e.g. `component(make_summarizing, summary_ratio=Float(0.1, 0.8))` with a function
    `make_summarizing(summary_ratio=0.3)` that builds the manager and its summarization `Agent`.
    The factory is never copied, so an object it refers to is shared: that is how to share one on
    purpose (a thread-safe client), or to avoid copying a large one for every build.

    Args:
        factory: The class or callable to construct.
        **kwargs: Constructor arguments; `Int` / `Float` / `OneOf` markers among them are tunable.

    Raises:
        TypeError: A kwarg the constructor doesn't take (when its signature can be read), the
            constructor rejects its own defaults (the exception is chained), an `Int` / `Float` kwarg
            has no default anywhere (a constructor default of None counts as none), a default that
            doesn't fit its marker, another marker (`TextValue`, a nested component or choice) is
            passed as a kwarg, or a fixed kwarg can't be deep-copied (the exception is chained).
    """
    if not callable(factory):
        raise TypeError(f"component() needs a class or callable, got {factory!r}")
    result = Component(factory, {}, {})
    name = result.label
    parameters = _parameters(factory)
    if parameters is not None and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        unknown = sorted(
            key
            for key in kwargs
            if key not in parameters
            or parameters[key].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL)
        )
        if unknown:
            raise TypeError(f"component({name}): no keyword arguments named {unknown}")
    for key, value in kwargs.items():
        if isinstance(value, JsonChoice):
            # `Component.build` passes values straight to the constructor, which would get the canonical
            # text rather than the decoded JSON value; only `Space.resolve` decodes, for a top-level name.
            raise TypeError(
                f"component({name}): {key}= is a JsonChoice; declare it as its own marker, not in a component"
            )
        if isinstance(value, (Int, Float, OneOf)):
            result.tunable[key] = _with_constructor_default(name, key, value, parameters)
        elif isinstance(value, _Marker):
            raise TypeError(
                f"component({name}): {key}= is a {type(value).__name__}; "
                "only Int, Float, and OneOf arguments are tunable"
            )
        else:
            _check_copyable(
                value,
                f"component({name}): {key}=",
                f"construct it inside the factory instead: pass component() a function that builds the object "
                f"and its {key} on each call (or that refers to one {key} object, to share it on purpose)",
            )
            result.fixed[key] = value
    try:
        result.build({key: marker.default for key, marker in result.tunable.items()})
    except Exception as error:
        raise TypeError(f"component({name}): the constructor rejects its own defaults: {error}") from error
    return result


def choice(*alternatives: Component, **labeled: Component | Any) -> Choice:
    """Declare a swap between alternatives; the first is the baseline.

    Pass components positionally, labeled by class name, or by keyword, labeled by the keyword:
    `choice(window=component(...), summary=component(...))`. The keyword form is needed when the same
    class appears twice. A keyword alternative may also be a fixed value:
    `choice(on=component(ToolCallLimiter, max_calls=Int(1, 20)), off=None)`. Like a fixed
    `component()` kwarg, it is deep-copied for every build (`fn()` included), and one that can't be
    deep-copied raises; declare it with `component()` instead. Labels become key
    segments, so they contain no `.` or `/`. Each component in the result is a copy carrying its
    label, so one component can sit in several choices.

    Under `tunable`, the first alternative replaces the wrapped parameter's default, so the plain
    call `fn()` builds it too (unlike `Int` / `Float` / `OneOf` / `TextValue`, which take the
    parameter's default). To keep what production builds as the baseline, list it first, e.g.
    `choice(off=None, window=component(...))` for a parameter that defaults to None.

    Args:
        *alternatives: From `component()`, labeled by class name.
        **labeled: From `component()` or a fixed value, labeled by keyword.

    Raises:
        TypeError: No alternatives, positional and keyword alternatives mixed, a positional fixed
            value, a positional lambda or `functools.partial` (label it by keyword), a class as a
            fixed value (wrap it in `component()`), a marker other than a component, a fixed value
            that can't be deep-copied (the exception is chained), the same class twice positionally,
            or a label with `.` or `/`.
    """
    if alternatives and labeled:
        raise TypeError("choice() takes alternatives either positionally or by keyword, not both")
    if not alternatives and not labeled:
        raise TypeError("choice() needs at least one alternative")
    for alternative in alternatives:
        if not isinstance(alternative, Component):
            raise TypeError(
                f"choice() takes positional component(...) alternatives, got {type(alternative).__name__}; "
                "pass a fixed value by keyword, e.g. choice(on=component(...), off=None)"
            )
        label = alternative.label
        if not label.isidentifier() or (label == "partial" and isinstance(alternative.factory, functools.partial)):
            # "<lambda>" or "partial" would become a key segment, e.g. "manager.<lambda>.size".
            raise TypeError(
                f"choice(): a component of {alternative.factory!r} has no usable class name to label it; "
                "label it by keyword, e.g. choice(window=component(...))"
            )
    for label, alternative in labeled.items():
        if inspect.isclass(alternative):
            # Almost always a forgotten component(...); it would fail later, on every trial.
            raise TypeError(
                f"choice({label}=...) is the class {alternative.__name__}; wrap it: "
                f"component({alternative.__name__}, ...)"
            )
        if isinstance(alternative, _Marker) and not isinstance(alternative, Component):
            raise TypeError(
                f"choice({label}=...) is a {type(alternative).__name__}; an alternative is a component(...) "
                "or a fixed value"
            )
        if not isinstance(alternative, Component):
            _check_copyable(
                alternative,
                f"choice({label}=...)",
                f"declare it with component() so each build constructs one, or as {label}=component(lambda: ...) "
                "to share one object on purpose",
            )
    pairs = list(labeled.items()) if labeled else [(alternative.label, alternative) for alternative in alternatives]
    names = [label for label, _ in pairs]
    if len(set(names)) != len(names):
        raise TypeError(
            f"choice() has the same class twice ({names}); label them by keyword, e.g. choice(low=..., high=...)"
        )
    for label in names:
        if not label or "." in label or "/" in label:
            raise TypeError(f"choice() labels must be non-empty and contain no '.' or '/', got {label!r}")
    return Choice(
        {
            label: alternative._labeled(label) if isinstance(alternative, Component) else alternative
            for label, alternative in pairs
        }
    )


# ---- Private helpers (shared with files.py, space.py, tools.py, tunable.py, search/tpe.py) ------------


def _is_option(value: Any, options: Sequence[Any]) -> bool:
    """Whether `value` is one of `options`, comparing types too (so `True` is not the option `1`)."""
    return any(type(option) is type(value) and option == value for option in options)


def _canonical_json(what: str, value: Any) -> str:
    """`value` as canonical JSON text (sorted keys, no spaces); `what` names the value in the error.

    Raises:
        TypeError: `value` isn't a JSON value (an object, NaN, or infinity).
    """
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise TypeError(
            f"{what} must be JSON values (str, number, bool, None, list, or object), got {value!r}"
        ) from None


def _default_size_cap(baseline: str) -> int:
    """`max(2000, 3 * len(baseline))`; shared with `space.py`."""
    return max(2000, 3 * len(baseline))


def _is_int(value: Any) -> bool:
    """Whether `value` is an int; `bool` is a subclass of int but doesn't count."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Whether `value` is a finite int or float, excluding `bool`; NaN would slip past every range check."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_number(
    kind: str,
    min_value: Any,
    max_value: Any,
    default: Any,
    log: bool,
    step: Any,
    *,
    valid: Callable[[Any], bool],
    expected: str,
) -> None:
    """The `Int` / `Float` declaration checks before `_check_grid`; `valid` says what a bound, default, or step may be.

    Raises:
        TypeError: The first check that fails.
    """
    if not (valid(min_value) and valid(max_value)):
        raise TypeError(f"{kind} bounds must be {expected}, got min_value={min_value!r}, max_value={max_value!r}")
    if min_value > max_value:
        raise TypeError(f"{kind} bounds are empty: min_value={min_value!r} > max_value={max_value!r}")
    if log and min_value <= 0:
        raise TypeError(f"{kind}(log=True) needs min_value > 0, got min_value={min_value!r}")
    if default is not None and not (valid(default) and min_value <= default <= max_value):
        raise TypeError(f"{kind} default must lie in [{min_value!r}, {max_value!r}] ({expected} only), got {default!r}")
    if step is None:
        return
    if not (valid(step) and step > 0):
        raise TypeError(f"{kind} step must be positive ({expected} only), got {step!r}")
    if log:
        raise TypeError(f"{kind} takes step= or log=True, not both")


def _check_grid(kind: str, min_value: float, max_value: float, default: float | None, step: float | None) -> None:
    """Raise `TypeError` unless `max_value` and the default are grid points themselves, not just near one."""
    if step is None:
        return
    for name, value in (("max_value", max_value), ("default", default)):
        if value is None:
            continue
        index = _grid_index(value, min_value, step)
        point = None if index is None else _grid_value(index, min_value, step)
        if point != value:
            nearest = "" if point is None else f"; the nearest point is {point!r}"
            raise TypeError(
                f"{kind} {name} {value!r} is not min_value={min_value!r} plus a multiple of step={step!r}{nearest}"
            )


# Grid arithmetic in decimal, from each number's shortest repr: 50 digits, whatever the caller's context.
_GRID_CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN)
_GRID_TOLERANCE = Decimal("1e-8")  # in steps, as Optuna's `FloatDistribution` checks a stepped value


def _grid_index(value: float, min_value: float, step: float) -> int | None:
    """The `k` of the point `min_value + k * step` that `value` lies on, or None when it lies on none.

    Integers are compared exactly. A float is on a point within 1e-8 steps of it, so the
    0.30000000000000004 that `3 * 0.1` gives is on `Float(0.0, 1.0, step=0.1)`'s point 0.3. NaN and
    infinity lie on none.
    """
    if _is_int(value) and _is_int(min_value) and _is_int(step):
        steps, rest = divmod(int(value) - int(min_value), int(step))
        return steps if rest == 0 else None
    if not math.isfinite(value):
        return None
    with localcontext(_GRID_CONTEXT):
        k = (_decimal(value) - _decimal(min_value)) / _decimal(step)
        nearest = k.to_integral_value()
        return int(nearest) if abs(k - nearest) < _GRID_TOLERANCE else None


def _grid_value(index: int, min_value: float, step: float) -> float:
    """The point `min_value + index * step`: exact for integers, else the decimal written (0.3, not `3 * 0.1`)."""
    if _is_int(min_value) and _is_int(step):
        return min_value + index * step
    with localcontext(_GRID_CONTEXT):
        return float(_decimal(min_value) + index * _decimal(step)) + 0.0  # `+ 0.0`: the point -0.0 is 0.0


def _decimal(number: float) -> Decimal:
    """`number` as the decimal its shortest repr writes, e.g. 0.1 as `Decimal("0.1")`."""
    return Decimal(repr(float(number)))


def _check_positive_int(name: str, value: int | None) -> None:
    """Raise `TypeError` unless `value` is None or a positive integer; `name` is for the message."""
    if value is not None and (not _is_int(value) or value < 1):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")


def _check_str(name: str, value: str | None) -> None:
    """Raise `TypeError` unless `value` is None or a str; `name` is for the message."""
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def _check_copyable(value: Any, where: str, fix: str) -> None:
    """Raise `TypeError` unless `value` can be deep-copied, as every build gets its own copy of a fixed value.

    Checked at declaration, so an alternative that can't be copied fails here rather than making every
    candidate that chooses it unbuildable.

    Args:
        value: A fixed `component()` kwarg or a fixed `choice()` alternative.
        where: Error prefix, e.g. `"component(Manager): summarizer="` or `"choice(off=...)"`.
        fix: What to do instead, appended to the message.
    """
    try:
        copy.deepcopy(value)
    except Exception as error:  # deepcopy runs the value's code: a lock raises TypeError, a boto3 client RecursionError
        raise TypeError(
            f"{where} can't be deep-copied ({type(error).__name__}: {error}), and every build gets its own copy; {fix}"
        ) from error


def _parameters(factory: Callable[..., Any]) -> dict[str, inspect.Parameter] | None:
    """The factory's parameters, or None when its signature can't be read (some builtins)."""
    try:
        return dict(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        return None


def _with_constructor_default(
    name: str, key: str, marker: Int | Float | OneOf, parameters: dict[str, inspect.Parameter] | None
) -> Int | Float | OneOf:
    """`marker` with a missing default taken from the constructor parameter `key`; raises `TypeError`.

    A `OneOf` with neither takes its first option, so every returned marker has a default.
    """
    if marker._has_default():
        return marker
    parameter = (parameters or {}).get(key)
    if parameter is None or parameter.default is inspect.Parameter.empty:
        if isinstance(marker, OneOf):
            return marker._with_default(marker.options[0])
        raise TypeError(f"component({name}): {key}= has no default; pass default= or give the parameter one")
    return _fill_default(
        marker, parameter.default, where=f"component({name})", source=f"the constructor's default for {key}="
    )


_ValueMarkerT = TypeVar("_ValueMarkerT", bound=_ValueMarker)


def _fill_default(marker: _ValueMarkerT, default: Any, *, where: str, source: str) -> _ValueMarkerT:
    """`marker` with `default` (a constructor's or a wrapped function's) filled in, if it has none.

    Shared by `component()` and `tunable`. None is never an `Int` / `Float` / `TextValue` value, so it
    raises asking for `default=` instead of building with a value the space rejects; a `OneOf` may
    list None as an option, so it goes through the option check.

    Args:
        marker: The marker to fill.
        default: The source's default.
        where: Error prefix, e.g. `"component(Window)"` or the declared name.
        source: What `default` is, e.g. `"the parameter's default"`.

    Raises:
        TypeError: `default` is None for a marker that can't take it, or doesn't fit the marker.
    """
    if marker._has_default():
        return marker
    if default is None and not isinstance(marker, OneOf):
        raise TypeError(f"{where}: {source} is None; pass default= to {type(marker).__name__}")
    try:
        return cast(_ValueMarkerT, marker._with_default(default))
    except TypeError as error:
        raise TypeError(f"{where}: {source} {default!r} doesn't fit its marker: {error}") from error
