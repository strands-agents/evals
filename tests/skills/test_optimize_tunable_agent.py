"""The optimize skill's `tunable_agent.py` asset, copied and filled in as the skill does (SKILL.md step 7), over agent
files that build their agent with strands-harness's `create_harness`; building makes no model call."""

import asyncio
import importlib.util
import json
import re
import uuid
from pathlib import Path

import pytest

from tests.strands_evals.optimization.scripted_model import ScriptedModel

ASSET = Path(__file__).parents[2] / ".agents" / "skills" / "optimize" / "assets" / "tunable_agent.py"
MODEL = 'model="us.anthropic.claude-haiku-4-5-20251001-v1:0"'


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the harness reads its default skills and memory folders from here
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def _load(folder, agent_code, described="()", markers='{"instructions": TextValue(default=CURRENT["instructions"])}'):
    """The asset filled in as the skill does: the agent file, `markers` (an instructions knob by default), the tools
    in `described`, no switches."""
    agent_file = folder / f"agent_{uuid.uuid4().hex[:8]}.py"
    agent_file.write_text(agent_code.replace("MODEL", MODEL))
    source = ASSET.read_text()
    source = source.replace('AGENT_FILE = "/absolute/path/agent.py"', f"AGENT_FILE = {str(agent_file)!r}")
    source = re.sub(r"^CURRENT = .*$", 'CURRENT = {"instructions": "Be brief."}', source, flags=re.M)
    source = re.sub(
        r"^MARKERS = \{.*?^\}",
        f"MARKERS = {markers}",
        source,
        flags=re.M | re.S,
    )
    source = re.sub(r"^DESCRIBED = .*$", f"DESCRIBED = {described}", source, flags=re.M)
    source = re.sub(r"^SWITCHES = .*$", "SWITCHES = {}", source, flags=re.M)
    copy = folder / f"tunable_agent_{uuid.uuid4().hex[:8]}.py"
    copy.write_text(source)
    spec = importlib.util.spec_from_file_location(copy.stem, copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_knob_reaches_the_agent_and_every_build_is_fresh(folder):
    module = _load(
        folder, 'from strands_harness import create_harness\nagent = create_harness(MODEL, instructions="Be brief.")\n'
    )

    first, second = module.create_agent(), module.create_agent()
    changed = module.create_agent.bind({"instructions": "Quote the code."})()

    assert first is not second
    assert "Be brief." in first.system_prompt
    assert "Quote the code." in changed.system_prompt and "Be brief." not in changed.system_prompt


def test_tool_descriptions_are_read_from_a_build_made_while_the_copy_is_imported(folder):
    # `_described` builds the agent once while the copy itself is imported: that import isn't the agent file's, so
    # its create_harness call is still counted.
    module = _load(
        folder,
        "from strands import tool\nfrom strands_harness import create_harness\n"
        '@tool\ndef lookup(country: str) -> str:\n    """Look a country up."""\n    return "x"\n'
        'agent = create_harness(MODEL, instructions="Be brief.", tools=[lookup])\n',
        described='("lookup",)',
    )

    agent = module.create_agent.bind({"instructions": "New."})()

    assert "New." in agent.system_prompt
    assert "Look a country up." in agent.tool_registry.registry["lookup"].tool_spec["description"]


def test_a_call_in_a_helper_function_the_file_calls_is_counted(folder):
    # The function runs on every build, so its call keeps its index: a builder in a sibling module is tunable.
    helper = f"helper_{uuid.uuid4().hex[:8]}"
    (folder / f"{helper}.py").write_text(
        "from strands_harness import create_harness\n"
        f'def make_agent():\n    return create_harness({MODEL}, instructions="Be brief.")\n'
    )
    module = _load(folder, f"from {helper} import make_agent\nagent = make_agent()\n")

    first = module.create_agent.bind({"instructions": "First."})()
    second = module.create_agent.bind({"instructions": "Second."})()

    assert "First." in first.system_prompt and "Second." in second.system_prompt


def test_a_call_made_while_a_module_is_imported_is_not_counted(folder):
    # A module the agent file imports builds a harness agent too, but runs only on the first build (then it's
    # cached), so its call must not take CALL 0: the knob lands on the file's own agent on every build.
    helper = f"helper_{uuid.uuid4().hex[:8]}"
    (folder / f"{helper}.py").write_text(
        f'from strands_harness import create_harness\ntriage = create_harness({MODEL}, instructions="Route.")\n'
    )
    module = _load(
        folder,
        f"import {helper}\nfrom strands_harness import create_harness\n"
        'agent = create_harness(MODEL, instructions="Be brief.")\n',
    )

    first = module.create_agent.bind({"instructions": "First."})()
    second = module.create_agent.bind({"instructions": "Second."})()

    assert "First." in first.system_prompt and "Second." in second.system_prompt
    assert "Route." in importlib.import_module(helper).triage.system_prompt


async def test_a_file_that_calls_asyncio_run_builds_inside_a_running_loop(folder):
    module = _load(
        folder,
        "import asyncio\nfrom strands_harness import create_harness\n"
        'async def load():\n    return "Be brief."\n'
        "agent = create_harness(MODEL, instructions=asyncio.run(load()))\n",
    )
    asyncio.get_running_loop()  # the rollout and the optimizer's build check call the factory inside one

    assert "NEW" in module.create_agent.bind({"instructions": "NEW"})().system_prompt


def _skill(name, description):
    return f"---\nname: {name}\ndescription: {description}\n---\nBody of {name}.\n"


def test_a_curated_skills_folder_reaches_the_agent_with_its_new_and_retired_skills(folder):
    skills = folder / "skills"
    for name in ("geo", "maps"):
        (skills / name).mkdir(parents=True)
        (skills / name / "SKILL.md").write_text(_skill(name, f"Use for {name} questions."))
    module = _load(
        folder,
        "from strands_harness import create_harness\n"
        f'agent = create_harness(MODEL, instructions="Be brief.", skills=[{str(skills)!r}])\n',
        markers=f'{{"skills": DynamicSkillLibrary({str(skills)!r})}}',
    )
    # The curator revised geo, retired maps, and added routes.
    value = {
        "geo": _skill("geo", "Use for capitals and borders."),
        "routes": _skill("routes", "Use for travel routes."),
    }
    agent = module.create_agent.bind({"skills": json.dumps(value)})()
    seen = []

    class Recording(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            seen.append(system_prompt)
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    agent.model = Recording(["Done."])
    agent("Hi.")

    (prompt,) = seen
    assert "<name>geo</name>" in prompt and "Use for capitals and borders." in prompt
    assert "<name>routes</name>" in prompt and "<name>maps</name>" not in prompt
    baseline = module.create_agent()
    baseline.model = Recording(["Done."])
    baseline("Hi.")
    assert "<name>maps</name>" in seen[-1] and "<name>routes</name>" not in seen[-1]
