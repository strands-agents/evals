"""A temporary tunable factory and rollout over AGENT_FILE, an agent built with another framework than strands-harness,
written by the optimize skill; the agent file isn't changed.

Each candidate runs the agent file again, with each tuned argument changed in the call that passes it, so every trial
gets a fresh agent. The optimizer reads tokens and model calls from the OpenTelemetry spans the framework emits, itself
or through the instrumentors in INSTRUMENTORS.

`python framework_agent.py "<input>"` runs the agent once on that input and prints, as JSON, what the optimizer would
read from its spans (the skill's probe, SKILL.md step 2).
"""

import inspect
import runpy
import sys
import threading
import typing
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path

from strands_evals.optimization import Float, InfrastructureError, Int, OneOf, TextValue, tunable  # noqa: F401

# Edit: the agent file (SKILL.md step 1).
AGENT_FILE = "/absolute/path/agent.py"
# Edit: the OpenTelemetry instrumentors to turn on, as "module:Class" (SKILL.md step 1); [] when the framework emits
# GenAI spans itself.
INSTRUMENTORS = ["opentelemetry.instrumentation.openai_agents:OpenAIAgentsInstrumentor"]
# Edit: anything the framework needs once before its agent runs (SKILL.md step 1); nothing when it needs nothing. For
# the OpenAI Agents SDK, the line below keeps its tracing on for the instrumentor without exporting traces to OpenAI.
import_module("agents").set_trace_processors([])
# Edit: one entry per knob (SKILL.md step 2, Build): the callable the file calls, as "module:name" from the file's own
# import (ex. `from agents import Agent` is "agents:Agent"), which of its calls (from 0, in the order the file makes
# them), the argument the knob changes, and that argument's current value in that call.
KNOBS = {
    "instructions": ("agents:Agent", 0, "instructions", "You answer questions."),
    "temperature": ("agents:ModelSettings", 0, "temperature", 0.8),
}
# Edit: one marker per knob of KNOBS, by the same name (SKILL.md step 2, Build).
MARKERS = {
    "instructions": TextValue(default=KNOBS["instructions"][3]),
    "temperature": Float(0.0, 1.0, default=KNOBS["temperature"][3]),
}


async def run(agent, prompt):
    """Edit: run `agent` on one input and return its answer as text (SKILL.md step 1). Examples:

    OpenAI Agents SDK:  return (await import_module("agents").Runner.run(agent, prompt)).final_output
    LangGraph:          return _text((await agent.ainvoke({"messages": [("user", prompt)]}))["messages"][-1].content)
    an async method:    return str(await agent.invoke_async(prompt))
    a sync method:      return str(await asyncio.to_thread(agent.run, prompt))   (import asyncio)
    """
    return (await import_module("agents").Runner.run(agent, prompt)).final_output


if str(Path(AGENT_FILE).parent) not in sys.path:  # so the agent file's own imports of its sibling modules work
    sys.path.insert(0, str(Path(AGENT_FILE).parent))
for _instrumentor in INSTRUMENTORS:
    _module, _name = _instrumentor.split(":")
    getattr(import_module(_module), _name)().instrument()

_LOCK = threading.Lock()  # the callables are swapped while the file runs
_RUN = ContextVar("framework_agent_run", default=None)  # (calls made so far per callable, changes) while it runs
# Errors from model clients that a re-run can fix (throttling, outages, lost connections), by class name: the names
# OpenAI's, Anthropic's, LiteLLM's, and Google's clients and httpx use
_TRANSIENT = {
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "ServiceUnavailableError",
    "ResourceExhausted",
    "ServiceUnavailable",
    "ConnectError",
    "ConnectTimeout",
}


class _Swapped:
    """Stands in for `real` while the file runs: a call to it is `real` with each knob's argument changed on that call.

    Otherwise it acts as `real`: a generic class's alias (ex. `Agent[Context](...)`, a call counted the same), a base
    class (`class MyAgent(Agent)` subclasses the real class; MyAgent's own calls aren't counted), `isinstance`, and its
    attributes.
    """

    def __init__(self, target, real):
        self._target, self._real = target, real

    def __call__(self, *args, **kwargs):
        run_state = _RUN.get()
        if run_state is not None:
            counts, changes = run_state
            index = counts.get(self._target, 0)
            counts[self._target] = index + 1
            for name, (of, at, argument, _) in KNOBS.items():
                if of == self._target and at == index and name in changes:
                    args, kwargs = _with(self._real, args, kwargs, argument, changes[name])
        return self._real(*args, **kwargs)

    def __getitem__(self, item):
        return _Swapped(self._target, self._real[item])

    def __mro_entries__(self, bases):
        return (self._real,)

    def __instancecheck__(self, instance):
        return isinstance(instance, self._real)

    def __subclasscheck__(self, subclass):
        return issubclass(subclass, self._real)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _with(real, args, kwargs, argument, value):
    """The call's arguments with `argument` set to `value`, whether the file passed it by position, keyword, or not."""
    try:  # a generic class's alias (ex. `Agent[Context]`) takes its class's arguments
        signature = inspect.signature(typing.get_origin(real) or real)
    except (TypeError, ValueError):  # no signature to bind to: set it by keyword
        return args, {**kwargs, argument: value}
    bound = signature.bind_partial(*args, **kwargs)
    parameter = signature.parameters.get(argument)
    if parameter is not None and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
        bound.arguments[argument] = value
        return bound.args, bound.kwargs
    # Not a named parameter: it goes in **kwargs (ex. `init_chat_model(model, **kwargs)`), or the call can't take it.
    var_keyword = next((p.name for p in signature.parameters.values() if p.kind is p.VAR_KEYWORD), None)
    if var_keyword is None:
        raise TypeError(f"{real!r} takes no argument {argument!r}; check KNOBS")
    bound.arguments[var_keyword] = {**bound.arguments.get(var_keyword, {}), argument: value}
    return bound.args, bound.kwargs


def _build(changes):
    """Run the agent file again with `changes`; return its `agent`."""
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
    """A message's text: LangChain content is a string or a list of blocks."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content or [])


async def rollout(agent_factory, case):
    """Run one case with a fresh agent and return its answer; a model service's transient failure is re-run."""
    try:
        output = await run(agent_factory(), case.input)
    except Exception as err:
        if any(cls.__name__ in _TRANSIENT for cls in type(err).__mro__):
            raise InfrastructureError(f"{type(err).__name__}: {err}") from err
        raise
    return {"output": str(output)}


def _probe(prompt):
    """Run the file's agent once on `prompt`; what the optimizer would read from its spans."""
    import asyncio

    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from strands_evals.optimization.execution.traces import _session  # the trajectory a run builds from its spans
    from strands_evals.types.trace import AgentInvocationSpan, InferenceSpan, ToolExecutionSpan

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
    usage = [span for span in chats if any(key in (span.attributes or {}) for key in token_keys)]
    report |= {
        "spans": len(spans),
        "chat_spans": len(chats),  # model calls, as the optimizer counts them
        "chat_spans_with_usage": len(usage),  # the ones it reads tokens from (total, else input plus output)
        "tokens": sum(
            int(span.attributes.get("gen_ai.usage.total_tokens") or 0)
            or int(span.attributes.get("gen_ai.usage.input_tokens") or 0)
            + int(span.attributes.get("gen_ai.usage.output_tokens") or 0)
            for span in usage
        ),
        "models": sorted(
            {
                str(span.attributes["gen_ai.request.model"])
                for span in chats
                if "gen_ai.request.model" in span.attributes
            }
        ),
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
    import json
    import os

    # Whatever the agent prints (ex. a model client's log lines) goes to stderr, so stdout holds only the report.
    sys.stdout.flush()
    stdout = os.dup(1)
    os.dup2(2, 1)
    try:
        report = _probe(sys.argv[1])
    finally:
        sys.stdout.flush()
        os.dup2(stdout, 1)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


# Edit: append the hooks of SKILL.md step 7 here for 0 steps or a cautious pick.
