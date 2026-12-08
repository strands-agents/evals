"""The optimize skill's `framework_agent.py` asset, copied and filled in as the skill does (SKILL.md step 7), over a
small fake framework: a generic agent class, a model factory taking `**kwargs`, and agents that emit OpenTelemetry
spans."""

import asyncio
import importlib.util
import json
import re
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from strands_evals import Case

ASSET = Path(__file__).parents[2] / ".agents" / "skills" / "optimize" / "assets" / "framework_agent.py"

FRAMEWORK = """
import json
from typing import Generic, TypeVar

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")
BUILT = []


class Agent(Generic[T]):
    def __init__(self, name, instructions="", model=None):
        self.name, self.instructions, self.model = name, instructions, model
        BUILT.append(self)

    async def invoke_async(self, prompt):
        print("a log line a model client writes to stdout")
        tracer = trace.get_tracer("fake_framework")
        common = {"gen_ai.provider.name": "fake", "gen_ai.conversation.id": "conversation-1"}
        details = "gen_ai.client.inference.operation.details"
        user = {"role": "user", "parts": [{"type": "text", "content": prompt}]}
        invoke = {**common, "gen_ai.operation.name": "invoke_agent"}
        with tracer.start_as_current_span("invoke_agent", attributes=invoke) as run:
            for number in (1, 2):
                answer = {"role": "assistant", "parts": [{"type": "text", "content": f"answer {number}"}]}
                attributes = {
                    **common,
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "fake-model",
                    "gen_ai.usage.total_tokens": 10 * number,
                }
                with tracer.start_as_current_span("chat", attributes=attributes) as chat:
                    chat.add_event(details, {"gen_ai.input.messages": json.dumps([user]),
                                             "gen_ai.output.messages": json.dumps([answer])})
            run.add_event(details, {"gen_ai.input.messages": json.dumps([user]),
                                    "gen_ai.output.messages": json.dumps([answer])})
        return "answer 2"


def init_chat_model(model, **kwargs):
    return {"model": model, **kwargs}


def plain(model):
    return {"model": model}


class ByName(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    model_id: str = Field(alias="model")


class Settings(BaseModel):
    temperature: float = 0.5
"""


@pytest.fixture(scope="module")
def framework(tmp_path_factory):
    """A fake framework module in its own folder, importable once the asset puts that folder on sys.path."""
    folder = tmp_path_factory.mktemp("framework")
    name = f"fakefw_{uuid.uuid4().hex[:8]}"
    (folder / f"{name}.py").write_text(FRAMEWORK)
    return folder, name


def _copy(folder, name, agent_code, knobs, markers, run="str(await agent.invoke_async(prompt))"):
    """The asset filled in as the skill does: the agent file, no instrumentor or setup, KNOBS, MARKERS, and run."""
    # The module-scoped folder's listing is already cached, and a file a test just wrote (ex. a helper module) can be
    # missed when written in the same timestamp tick.
    importlib.invalidate_caches()
    agent_file = folder / f"agent_{uuid.uuid4().hex[:8]}.py"
    agent_file.write_text(agent_code.replace("FW", name))
    source = ASSET.read_text()
    source = source.replace('AGENT_FILE = "/absolute/path/agent.py"', f"AGENT_FILE = {str(agent_file)!r}")
    source = re.sub(r"^INSTRUMENTORS = \[.*$", "INSTRUMENTORS = []", source, flags=re.M)
    source = re.sub(r'^import_module\("agents"\)\.set_trace_processors\(\[\]\).*\n', "", source, flags=re.M)
    source = re.sub(r"^KNOBS = \{.*?^\}", f"KNOBS = {knobs.replace('FW', name)}", source, flags=re.M | re.S)
    source = re.sub(r"^MARKERS = \{.*?^\}", f"MARKERS = {markers}", source, flags=re.M | re.S)
    source = source.replace(
        '    return (await import_module("agents").Runner.run(agent, prompt)).final_output', f"    return {run}"
    )
    copy = folder / f"framework_agent_{uuid.uuid4().hex[:8]}.py"
    copy.write_text(source)
    return copy


def _load(copy):
    spec = importlib.util.spec_from_file_location(copy.stem, copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


INSTRUCTIONS = '{"instructions": ("FW:Agent", 0, "instructions", "Be brief.")}'
INSTRUCTIONS_MARKER = '{"instructions": TextValue(default=KNOBS["instructions"][3])}'


@pytest.mark.parametrize(
    "agent_code",
    [
        'from FW import Agent\nagent = Agent("support", instructions="Be brief.")\n',
        'from FW import Agent\nagent = Agent("support", "Be brief.")\n',  # passed by position
        'from FW import Agent\nagent = Agent("support")\n',  # left out: its default
        'from FW import Agent\nagent = Agent[dict]("support", "Be brief.")\n',  # by position, through a generic alias
    ],
)
def test_a_knob_reaches_its_call_however_the_file_passes_it(framework, agent_code):
    knobs = INSTRUCTIONS if "Be brief" in agent_code else '{"instructions": ("FW:Agent", 0, "instructions", "")}'
    module = _load(_copy(*framework, agent_code, knobs, INSTRUCTIONS_MARKER))

    assert module.create_agent.bind({"instructions": "Quote the code."})().instructions == "Quote the code."


def test_the_baseline_changes_nothing_and_every_build_is_fresh(framework):
    module = _load(
        _copy(*framework, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', INSTRUCTIONS, INSTRUCTIONS_MARKER)
    )

    first, second = module.create_agent(), module.create_agent()

    assert first is not second
    assert first.instructions == second.instructions == "Be brief."


def test_a_knob_on_a_keyword_arguments_parameter_reaches_the_call(framework):
    agent_code = (
        'from FW import Agent, init_chat_model\nagent = Agent("s", model=init_chat_model("m", temperature=0.8))\n'
    )
    knobs = '{"temperature": ("FW:init_chat_model", 0, "temperature", 0.8)}'
    module = _load(_copy(*framework, agent_code, knobs, '{"temperature": Float(0.0, 1.0, default=0.8)}'))

    assert module.create_agent.bind({"temperature": 0.2})().model == {"model": "m", "temperature": 0.2}


def test_a_knob_the_call_cant_take_raises_instead_of_being_dropped(framework):
    agent_code = 'from FW import Agent, plain\nagent = Agent("s", model=plain("m"))\n'
    knobs = '{"temperature": ("FW:plain", 0, "temperature", 0.8)}'
    module = _load(_copy(*framework, agent_code, knobs, '{"temperature": Float(0.0, 1.0, default=0.8)}'))

    with pytest.raises(TypeError, match="takes no argument 'temperature'"):
        module.create_agent.bind({"temperature": 0.2})()


def test_a_generic_alias_a_subclass_and_isinstance_work_while_the_class_is_swapped(framework):
    agent_code = (
        "from typing import Generic\n"
        "from FW import Agent\n"
        "class Mine(Agent):\n    pass\n"
        "class Typed(Agent[dict]):\n    pass\n"  # the OpenAI Agents SDK's typed-context pattern
        'agent = Agent[dict]("s", instructions="Be brief.")\n'
        "assert isinstance(agent, Agent) and issubclass(Mine, Agent) and issubclass(Typed, Agent)\n"
        "assert Generic in Typed.__mro__ and Agent.__name__ == 'Agent'\n"
    )
    module = _load(_copy(*framework, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))

    assert module.create_agent.bind({"instructions": "Quote the code."})().instructions == "Quote the code."


def test_a_call_made_while_a_module_is_imported_is_not_counted(framework):
    # A module the agent file imports builds an agent too, but runs only on the first build (then it's cached), so its
    # call must not take an index: the knob lands on the file's own call on every build.
    folder, name = framework
    helper = f"helper_{uuid.uuid4().hex[:8]}"
    (folder / f"{helper}.py").write_text(f'from {name} import Agent\ntriage = Agent("triage", "Route.")\n')
    agent_code = f'import {helper}\nfrom FW import Agent\nagent = Agent("support", "Be brief.")\n'
    module = _load(_copy(folder, name, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))

    first = module.create_agent.bind({"instructions": "First."})()
    second = module.create_agent.bind({"instructions": "Second."})()

    assert (first.instructions, second.instructions) == ("First.", "Second.")
    assert importlib.import_module(helper).triage.instructions == "Route."


def test_a_call_in_a_helper_function_the_file_calls_is_counted(framework):
    # The function runs on every build, so its call keeps its index: a builder in a sibling module is tunable.
    folder, name = framework
    helper = f"helper_{uuid.uuid4().hex[:8]}"
    (folder / f"{helper}.py").write_text(
        f'from {name} import Agent\ndef make_agent():\n    return Agent("support", "Be brief.")\n'
    )
    agent_code = f"from {helper} import make_agent\nagent = make_agent()\n"
    module = _load(_copy(folder, name, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))

    first = module.create_agent.bind({"instructions": "First."})()
    second = module.create_agent.bind({"instructions": "Second."})()

    assert (first.instructions, second.instructions) == ("First.", "Second.")


def test_the_real_callables_are_back_after_each_build(framework):
    folder, name = framework
    module = _load(
        _copy(
            folder, name, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', INSTRUCTIONS, INSTRUCTIONS_MARKER
        )
    )
    module.create_agent()

    assert isinstance(sys.modules[name].Agent, type)


def test_concurrent_builds_each_tune_their_own_agent_and_put_the_real_callable_back(framework):
    # The rollout builds each trial's agent in its own thread; a build that waited for the lock must not take the
    # previous build's proxy for the real callable (the knob would apply twice, and the proxy would stay).
    folder, name = framework
    agent_code = 'import time\nfrom FW import Agent\ntime.sleep(0.1)\nagent = Agent("s", "Be brief.")\n'
    module = _load(_copy(folder, name, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))
    real = importlib.import_module(name).Agent  # importable once the copy put the framework's folder on sys.path

    with ThreadPoolExecutor(4) as pool:
        built = list(pool.map(lambda i: module.create_agent.bind({"instructions": f"New {i}."})(), range(4)))

    assert [agent.instructions for agent in built] == [f"New {i}." for i in range(4)]
    assert sys.modules[name].Agent is real


def test_a_build_made_while_a_module_is_being_imported_is_still_tuned(framework):
    # Only an import the agent file makes is skipped; a module that builds the agent while it is imported itself
    # still gets the knob.
    folder, name = framework
    copy = _copy(
        folder, name, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', INSTRUCTIONS, INSTRUCTIONS_MARKER
    )
    importer = f"importer_{uuid.uuid4().hex[:8]}"
    (folder / f"{importer}.py").write_text(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('copied', {str(copy)!r})\n"
        "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\n"
        "built = module.create_agent.bind({'instructions': 'New.'})()\n"
    )

    assert _load(folder / f"{importer}.py").built.instructions == "New."  # exec_module: an import, as the CLI does


def test_a_knob_whose_call_the_file_never_makes_stops_the_build(framework):
    knobs = '{"instructions": ("FW:Agent", 1, "instructions", "Be brief.")}'  # a second call that never comes
    module = _load(
        _copy(*framework, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', knobs, INSTRUCTIONS_MARKER)
    )

    with pytest.raises(RuntimeError, match="not reached"):
        module.create_agent()


@pytest.mark.parametrize(
    "agent_code",
    [
        'from FW import Agent\nbot = Agent("s", "Be brief.")\n',  # the knob's call is made; `agent` isn't set
        'from FW import Agent\nif __name__ == "__main__":\n    agent = Agent("s", "Be brief.")\n',  # neither is
    ],
)
def test_a_file_without_a_module_level_agent_says_so(framework, agent_code):
    # The KNOBS entry isn't the problem, so the message must not point at it, even when its call wasn't reached either.
    module = _load(_copy(*framework, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))

    with pytest.raises(RuntimeError, match="no module-level agent"):
        module.create_agent()


async def test_the_rollout_builds_the_agent_off_the_event_loop(framework):
    # A slow build (ex. a file that connects to an MCP server) must not stall the other trials' streaming.
    folder, name = framework
    agent_code = 'import time\nfrom FW import Agent\ntime.sleep(0.3)\nagent = Agent("s", "Be brief.")\n'
    module = _load(_copy(folder, name, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    ticking = asyncio.ensure_future(tick())
    try:
        result = await module.rollout(module.create_agent, Case(name="c", input="hi"))
    finally:
        ticking.cancel()

    assert result == {"output": "answer 2"}
    assert ticks >= 5


def test_a_knob_on_a_call_inside_another_calls_arguments_is_counted_first(framework):
    # The inner call runs first, so call 0 is the billing agent: a KNOBS entry written for the outer one stops the
    # build, the baseline's included, instead of changing the wrong agent.
    agent_code = 'from FW import Agent\nagent = Agent("triage", "Route.", model=Agent("billing", "Bill."))\n'
    wrong = _load(
        _copy(
            *framework, agent_code, '{"instructions": ("FW:Agent", 0, "instructions", "Route.")}', INSTRUCTIONS_MARKER
        )
    )
    right = _load(
        _copy(
            *framework, agent_code, '{"instructions": ("FW:Agent", 1, "instructions", "Route.")}', INSTRUCTIONS_MARKER
        )
    )

    with pytest.raises(ValueError, match="passes 'Bill.'"):
        wrong.create_agent()
    agent = right.create_agent.bind({"instructions": "NEW"})()
    assert (agent.instructions, agent.model.instructions) == ("NEW", "Bill.")


def test_a_knob_the_call_cant_take_stops_the_baseline_too(framework):
    # So the probe, which builds the baseline, finds a misspelled argument before the run.
    knobs = '{"instructions": ("FW:Agent", 0, "instrucions", "Be brief.")}'
    module = _load(
        _copy(*framework, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', knobs, INSTRUCTIONS_MARKER)
    )

    with pytest.raises(TypeError, match="takes no argument 'instrucions'"):
        module._build({})


def test_a_knob_passed_by_a_pydantic_fields_name_reaches_the_call(framework):
    knobs = '{"model": ("FW:ByName", 0, "model_id", "a")}'  # the signature only knows the alias `model`
    module = _load(
        _copy(
            *framework,
            'from FW import ByName\nagent = ByName(model_id="a")\n',
            knobs,
            '{"model": OneOf("a", "b", default="a")}',
        )
    )

    assert module.create_agent().model_id == "a"
    assert module.create_agent.bind({"model": "b"})().model_id == "b"


async def test_a_file_that_calls_asyncio_run_builds_inside_a_running_loop(framework):
    agent_code = (
        "import asyncio\nfrom FW import Agent\n"
        'async def load():\n    return "Be brief."\n'
        'agent = Agent("s", asyncio.run(load()))\n'
    )
    module = _load(_copy(*framework, agent_code, INSTRUCTIONS, INSTRUCTIONS_MARKER))

    assert module.create_agent.bind({"instructions": "NEW"})().instructions == "NEW"


def test_a_tuned_class_works_in_a_union_and_as_a_pydantic_field(framework):
    agent_code = (
        "from FW import Settings\nfrom pydantic import BaseModel\n"
        "Optional = Settings | None\n"
        "class Config(BaseModel):\n    settings: Settings\n"
        "agent = Config(settings=Settings(temperature=0.5)).settings\n"
    )
    knobs = '{"temperature": ("FW:Settings", 0, "temperature", 0.5)}'
    module = _load(_copy(*framework, agent_code, knobs, '{"temperature": Float(0.0, 1.0, default=0.5)}'))

    assert module.create_agent.bind({"temperature": 0.9})().temperature == 0.9


def test_what_trials_print_goes_to_stderr_and_stdout_keeps_only_the_summary(framework):
    # A framework may print each answer while trials run (ex. a Strands Agent's default callback handler); the summary
    # the optimizer prints on stdout afterwards must come alone.
    copy = _copy(
        *framework,
        'from FW import Agent\nagent = Agent("s", "Be brief.")\n',
        INSTRUCTIONS,
        INSTRUCTIONS_MARKER,
        run='print("streamed answer", flush=True) or str(await agent.invoke_async(prompt))',
    )
    script = (
        "import asyncio, importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('fa', {str(copy)!r})\n"
        "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
        "from strands_evals import Case\n"
        "async def main():\n"
        "    cases = [Case(name=str(i), input='hi') for i in range(3)]\n"
        "    await asyncio.gather(*(module.rollout(module.create_agent, case) for case in cases))\n"
        "asyncio.run(main())\n"
        "print('SUMMARY')\n"
    )

    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert run.stdout == "SUMMARY\n"
    assert run.stderr.count("streamed answer") == 3


def test_a_langchain_messages_text_is_read_from_its_content(framework):
    # LangChain content is a string or a list of blocks; `.text` is a method before langchain-core 1.0, so `run`'s
    # LangGraph example reads `.content` through `_text`.
    module = _load(
        _copy(*framework, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', INSTRUCTIONS, INSTRUCTIONS_MARKER)
    )

    assert module._text("Paris") == "Paris"
    assert module._text([{"type": "text", "text": "Par"}, {"type": "tool_use", "id": "1"}, {"text": "is"}]) == "Paris"
    assert module._text([]) == module._text(None) == ""


def test_the_probe_reports_what_the_optimizer_reads(framework):
    copy = _copy(
        *framework, 'from FW import Agent\nagent = Agent("s", "Be brief.")\n', INSTRUCTIONS, INSTRUCTIONS_MARKER
    )

    run = subprocess.run([sys.executable, str(copy), "Where is my order?"], capture_output=True, text=True, check=True)
    report = json.loads(run.stdout)

    assert report == {
        "answer": "answer 2",
        "spans": 3,
        "chat_spans": 2,
        "chat_spans_with_usage": 2,  # usage from total_tokens alone counts
        "tokens": 30,
        "models": ["fake-model"],
        "operations": ["chat", "invoke_agent"],
        "trajectory": {  # each model call once, though the spans carry a conversation id of their own
            "model_calls_with_messages": 2,
            "agent_response": "answer 2",
            "tool_calls": 0,
            "tool_results": 0,
        },
    }
