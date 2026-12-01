"""A temporary tunable factory and rollout over AGENT_FILE, an agent built with another framework than strands-harness,
written by the optimize skill; the agent file isn't changed.

Each candidate runs the agent file again, with each tuned argument changed in the call that passes it, so every trial
gets a fresh agent. The framework's OpenTelemetry instrumentor turns its traces into the spans the optimizer reads
tokens and model calls from.
"""

import inspect
import runpy
import sys
import threading
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path

from strands_evals.optimization import Float, InfrastructureError, Int, OneOf, TextValue, tunable  # noqa: F401

# Edit: the agent file, and its framework: "openai-agents" or "langgraph" (SKILL.md step 1).
AGENT_FILE = "/absolute/path/agent.py"
FRAMEWORK = "openai-agents"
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

if str(Path(AGENT_FILE).parent) not in sys.path:  # so the agent file's own imports of its sibling modules work
    sys.path.insert(0, str(Path(AGENT_FILE).parent))

if FRAMEWORK == "openai-agents":
    from agents import Runner, set_trace_processors
    from opentelemetry.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    set_trace_processors([])  # keeps the SDK's tracing on for the instrumentor, without its export to OpenAI
    OpenAIAgentsInstrumentor().instrument()
elif FRAMEWORK == "langgraph":
    from opentelemetry.instrumentation.langchain import LangchainInstrumentor

    LangchainInstrumentor().instrument()
else:
    raise ValueError(f"FRAMEWORK is {FRAMEWORK!r}; use 'openai-agents' or 'langgraph'")

_LOCK = threading.Lock()  # the callables are swapped while the file runs
_RUN = ContextVar("framework_agent_run", default=None)  # (calls made so far per callable, changes) while it runs
# Errors from model clients that a re-run can fix (throttling, outages), by class name (LiteLLM's, OpenAI's)
_TRANSIENT = {
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "ServiceUnavailableError",
}


def _swapped(target, real):
    """`real` while the file isn't running; while it is, `real` with each knob's argument changed on its call."""

    def call(*args, **kwargs):
        run = _RUN.get()
        if run is None:
            return real(*args, **kwargs)
        counts, changes = run
        index = counts.get(target, 0)
        counts[target] = index + 1
        for name, (of, at, argument, _) in KNOBS.items():
            if of == target and at == index and name in changes:
                args, kwargs = _with(real, args, kwargs, argument, changes[name])
        return real(*args, **kwargs)

    return call


def _with(real, args, kwargs, argument, value):
    """The call's arguments with `argument` set to `value`, whether the file passed it by position, keyword, or not."""
    try:
        bound = inspect.signature(real).bind_partial(*args, **kwargs)
    except (TypeError, ValueError):  # no signature to bind to: set it by keyword
        return args, {**kwargs, argument: value}
    bound.arguments[argument] = value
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
            setattr(modules[target], target.split(":")[1], _swapped(target, reals[target]))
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
    agent = agent_factory()
    try:
        if FRAMEWORK == "openai-agents":
            output = (await Runner.run(agent, case.input)).final_output
        else:
            output = _text((await agent.ainvoke({"messages": [("user", case.input)]}))["messages"][-1].content)
    except Exception as err:
        if any(cls.__name__ in _TRANSIENT for cls in type(err).__mro__):
            raise InfrastructureError(f"{type(err).__name__}: {err}") from err
        raise
    return {"output": str(output)}


# Edit: append the hooks of SKILL.md step 7 here for 0 steps or a cautious pick.
