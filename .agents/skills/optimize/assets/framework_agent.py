"""A temporary tunable factory and rollout over AGENT_FILE, written by the optimize skill; the agent file isn't changed.

AGENT_FILE builds its agent with a call other than strands-harness's `create_harness` (a plain Strands `Agent` too).
`python framework_agent.py "<input>"` runs it once and prints what the optimizer would read from its spans (the probe).
"""

import asyncio
import inspect
import json
import os
import runpy
import sys
import threading
import typing
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from strands_evals.optimization import Float, InfrastructureError, Int, OneOf, TextValue, tunable  # noqa: F401

# The usage and trajectory a run reads from its spans, for the probe
from strands_evals.optimization.execution.traces import _session, _usage
from strands_evals.types.trace import AgentInvocationSpan, InferenceSpan, ToolExecutionSpan

# Edit: the agent file, its instrumentors, its setup, and its knobs (SKILL.md steps 1 and 2). The OpenAI Agents SDK's
# values are the example.
AGENT_FILE = "/absolute/path/agent.py"
INSTRUMENTORS = ["opentelemetry.instrumentation.openai_agents:OpenAIAgentsInstrumentor"]  # [] when none is needed
import_module("agents").set_trace_processors([])  # setup the framework needs once; remove when it needs none
KNOBS = {  # knob: (callable as the file imports it, which of its calls from 0, argument, its current value)
    "instructions": ("agents:Agent", 0, "instructions", "You answer questions."),
    "max_tokens": ("agents:ModelSettings", 0, "max_tokens", 1024),
}
MARKERS = {  # one per knob of KNOBS, by name
    "instructions": TextValue(default=KNOBS["instructions"][3]),
    "max_tokens": Int(256, 4096, default=KNOBS["max_tokens"][3]),
}


async def run(agent, prompt):
    """Edit: run `agent` on one input and return its answer as text (SKILL.md step 1). Examples:

    OpenAI Agents SDK:  return (await import_module("agents").Runner.run(agent, prompt)).final_output
    LangGraph:          return _text((await agent.ainvoke({"messages": [("user", prompt)]}))["messages"][-1].content)
    an async method:    return str(await agent.invoke_async(prompt))
    a sync method:      return str(await asyncio.to_thread(agent.run, prompt))
    """
    return (await import_module("agents").Runner.run(agent, prompt)).final_output


if str(Path(AGENT_FILE).parent) not in sys.path:  # so the agent file's own imports of its sibling modules work
    sys.path.insert(0, str(Path(AGENT_FILE).parent))
for _instrumentor in INSTRUMENTORS:
    _module, _name = _instrumentor.split(":")
    getattr(import_module(_module), _name)().instrument()

_LOCK = threading.Lock()  # the callables are swapped while the file runs
_AGENT_PATH = os.path.realpath(AGENT_FILE)
_RUN = ContextVar("framework_agent_run", default=None)  # (calls made so far per callable, changes) while it runs
# A model client's error a re-run can fix: an HTTP status of a timeout, a conflict, throttling, or the service's own
# failure (the ones OpenAI's clients retry), or, for an error with no status, a lost connection or a timeout by class
# name (OpenAI's and Anthropic's clients, LiteLLM, httpx)
_TRANSIENT_STATUS = {408, 409, 429}
_TRANSIENT_NAMES = {"APIConnectionError", "APITimeoutError", "NetworkError", "TimeoutException"}


class _Swapped:
    """Stands in for `real` while the file runs: a call to it is `real` with each knob's argument changed on that call.

    Only calls the agent file makes itself are counted and changed: a module it imports runs only on the first build
    (then it's cached), so counting its calls would shift the indexes between builds.

    Otherwise it acts as `real`, which a plain function at the class's name wouldn't: a generic class's alias (ex.
    `Agent[Context](...)`, a call counted the same), a base class (`class MyAgent(Agent)` subclasses the real class;
    MyAgent's own calls aren't counted), a union (`Agent | None`), a pydantic field, `isinstance`, and its attributes.
    """

    def __init__(self, target, real):
        self._target, self._real = target, real

    def __call__(self, *args, **kwargs):
        run_state = _RUN.get()
        if run_state is not None and os.path.realpath(sys._getframe(1).f_code.co_filename) == _AGENT_PATH:
            counts, changes = run_state
            index = counts.get(self._target, 0)
            counts[self._target] = index + 1
            for name, (of, at, _, _) in KNOBS.items():
                if of == self._target and at == index:
                    args, kwargs = _with(self._real, args, kwargs, name, changes.get(name, _KEEP))
        return self._real(*args, **kwargs)

    def __getitem__(self, item):
        return _Swapped(self._target, self._real[item])

    def __or__(self, other):  # ex. an annotation `Settings | None`
        return self._real | other

    def __ror__(self, other):
        return other | self._real

    def __get_pydantic_core_schema__(self, source, handler):  # a pydantic model's field typed with the class
        return handler.generate_schema(self._real)

    def __mro_entries__(self, bases):
        return (self._real,)

    def __instancecheck__(self, instance):
        return isinstance(instance, self._real)

    def __subclasscheck__(self, subclass):
        return issubclass(subclass, self._real)

    def __getattr__(self, name):
        return getattr(self._real, name)


_KEEP = object()  # a knob left at its current value
_UNKNOWN = object()  # an argument the call doesn't pass and whose default isn't known


def _with(real, args, kwargs, knob, value):
    """The call's arguments with the knob's argument set to `value`, or unchanged for `_KEEP`.

    The argument may be passed by position, by keyword, or not at all. Raises when the call passes another value than
    KNOBS says it does.
    """
    _, at, argument, current = KNOBS[knob]
    try:  # a generic class's alias (ex. `Agent[Context]`) takes its class's arguments
        signature = inspect.signature(typing.get_origin(real) or real)
        bound = signature.bind_partial(*args, **kwargs)
    except (TypeError, ValueError):  # no signature, or one without the names the call uses (ex. pydantic's by name)
        signature = None
    if signature is None:
        found = kwargs.get(argument, _UNKNOWN)
    else:
        parameter = signature.parameters.get(argument)
        named = parameter is not None and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        var_keyword = next((p.name for p in signature.parameters.values() if p.kind is p.VAR_KEYWORD), None)
        if named:
            default = _UNKNOWN if parameter.default is parameter.empty else parameter.default
            found = bound.arguments.get(argument, default)
        elif var_keyword is not None:  # it goes in **kwargs (ex. `init_chat_model(model, **kwargs)`)
            found = bound.arguments.get(var_keyword, {}).get(argument, _UNKNOWN)
        else:
            raise TypeError(f"{real!r} takes no argument {argument!r}; check KNOBS[{knob!r}]")
    if found is not _UNKNOWN and found != current:
        raise ValueError(
            f"KNOBS[{knob!r}] says call {at} of {KNOBS[knob][0]} passes {argument}={current!r}, but it passes "
            f"{found!r}; calls are counted in the order Python makes them (a call inside another call's arguments "
            "comes first), so check the call number and the value"
        )
    if value is _KEEP:
        return args, kwargs
    if signature is None:
        return args, {**kwargs, argument: value}
    if named:
        bound.arguments[argument] = value
    else:
        bound.arguments[var_keyword] = {**bound.arguments.get(var_keyword, {}), argument: value}
    return bound.args, bound.kwargs


def _build(changes):
    """Run the agent file again with `changes`; return its `agent`.

    In a running event loop (a trial's rollout, the optimizer's check that a candidate builds) the file runs in a
    thread of its own, so a file that calls `asyncio.run` itself (ex. to load an MCP client's tools) still works.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_file(changes)
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(_run_file, changes).result()


def _run_file(changes):
    """`_build`'s work, in the thread that runs the file."""
    targets = {of for of, _, _, _ in KNOBS.values()}
    modules = {target: import_module(target.split(":")[0]) for target in targets}
    reals = {target: getattr(modules[target], target.split(":")[1]) for target in targets}
    counts = {}
    with _LOCK:
        token = _RUN.set((counts, changes))
        for target in targets:
            setattr(modules[target], target.split(":")[1], _Swapped(target, reals[target]))
        try:
            module = runpy.run_path(AGENT_FILE, run_name="_framework_agent_source")
        finally:
            for target in targets:
                setattr(modules[target], target.split(":")[1], reals[target])
            _RUN.reset(token)
    missed = [name for name, (of, at, _, _) in KNOBS.items() if counts.get(of, 0) <= at]
    if missed or "agent" not in module:
        raise RuntimeError(f"{AGENT_FILE} didn't build agent with the calls KNOBS names (not reached: {missed})")
    return module["agent"]


if MARKERS:  # none when only `rollout` is used, with the user's own tunable factory

    @tunable(**MARKERS)
    def create_agent(**values):
        return _build({name: values[name] for name in KNOBS if values[name] != KNOBS[name][3]})


def _text(content):
    """A message's text: LangChain content is a string or a list of blocks (read the same on every langchain-core)."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content or [])


async def rollout(agent_factory, case):
    """Run one case with a fresh agent and return its answer; a model service's transient failure is re-run."""
    _printing_to_stderr(+1)
    try:
        output = await run(agent_factory(), case.input)
    except Exception as err:
        if _transient(err):
            raise InfrastructureError(f"{type(err).__name__}: {err}") from err
        raise
    finally:
        _printing_to_stderr(-1)
    return {"output": str(output)}


_PRINTING = {"trials": 0, "stdout": None}  # trials running, and the stdout put aside while any is
_PRINTING_LOCK = threading.Lock()


def _printing_to_stderr(change):
    """Send what the process prints to stderr while any trial runs, so stdout holds only the optimizer's summary.

    A framework may print each answer (ex. a Strands `Agent`'s default callback handler) or log to stdout (ex.
    LiteLLM). The descriptor itself is moved, so a logging handler holding stdout is covered too.
    """
    with _PRINTING_LOCK:
        sys.stdout.flush()
        _PRINTING["trials"] += change
        if change > 0 and _PRINTING["trials"] == 1:
            _PRINTING["stdout"] = os.dup(1)
            os.dup2(2, 1)
        elif change < 0 and _PRINTING["trials"] == 0:
            os.dup2(_PRINTING["stdout"], 1)
            os.close(_PRINTING["stdout"])


def _transient(err):
    """Whether a model client's error is one a re-run can fix (`_TRANSIENT_STATUS`, `_TRANSIENT_NAMES`)."""
    # The HTTP status: `status_code` on the error or its response, or `code` (Google's clients)
    candidates = (getattr(err, "status_code", None), getattr(getattr(err, "response", None), "status_code", None))
    status = next((s for s in candidates if isinstance(s, int) and not isinstance(s, bool)), None)
    if status is None:
        code = getattr(err, "code", None)
        status = code if isinstance(code, int) and not isinstance(code, bool) and 400 <= code < 600 else None
    if status is not None:
        return status in _TRANSIENT_STATUS or status >= 500
    return any(cls.__name__ in _TRANSIENT_NAMES for cls in type(err).__mro__)


def _probe(prompt):
    """Run the file's agent once on `prompt`; what the optimizer would read from its spans."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    report = {}
    try:
        with trace.get_tracer("framework_agent_probe").start_as_current_span("probe"):
            report["answer"] = str(asyncio.run(run(_build({}), prompt)))[:300]
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"
    spans = [span for span in exporter.get_finished_spans() if span.name != "probe"]
    chats = [span for span in spans if (span.attributes or {}).get("gen_ai.operation.name") == "chat"]
    token_keys = ("gen_ai.usage.total_tokens", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens")
    usage = _usage(spans, 0.0)
    report |= {
        "spans": len(spans),
        "chat_spans": usage.model_calls,  # model calls, as the optimizer counts them
        # the ones it reads tokens from (a call without them counts as 0 tokens)
        "chat_spans_with_usage": sum(any(key in (span.attributes or {}) for key in token_keys) for span in chats),
        "tokens": usage.tokens,
        "models": usage.models,
        "operations": sorted({str((span.attributes or {}).get("gen_ai.operation.name")) for span in spans}),
    }
    session = _session("probe", spans, None)
    mapped = [] if session is None else [s for t in session.traces for s in t.spans]
    report["trajectory"] = {  # what trajectory-reading evaluators and the proposer would see
        "model_calls_with_messages": sum(isinstance(s, InferenceSpan) and bool(s.messages) for s in mapped),
        "agent_response": next(
            (s.agent_response for s in mapped if isinstance(s, AgentInvocationSpan) and s.agent_response), ""
        ),
        "tool_calls": sum(isinstance(s, ToolExecutionSpan) for s in mapped),
        "tool_results": sum(isinstance(s, ToolExecutionSpan) and bool(s.tool_result.content) for s in mapped),
    }
    return report


if __name__ == "__main__":
    _printing_to_stderr(+1)  # the agent's own prints go to stderr, so stdout holds only the report
    try:
        report = _probe(sys.argv[1])
    finally:
        _printing_to_stderr(-1)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


# Edit: append the hooks of SKILL.md step 7 here for 0 steps or a cautious pick.
