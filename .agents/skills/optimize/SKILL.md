---
name: optimize
description: Use when the user wants to tune an agent against an experiment with `strands-evals optimize`, such as its instructions, model, effort, caching, or context manager. The agent is a strands-harness agent (agent.py built with create_harness, or agent.ts built with createHarness), or a Python agent built with another framework (ex. the OpenAI Agents SDK, LangGraph) that reports its model calls to OpenTelemetry. Sets up the run from the user's prompt (step by step when there is none), confirms a review (unless the user asks to run it, or the run is headless), runs it with progress, and reports the result.
version: 0.1.0
---

# optimize

Sets up and runs `strands-evals optimize run` on an agent built with strands-harness, a Python `agent.py` (`create_harness`) or a TypeScript `agent.ts` (`createHarness`), or on a Python agent built with another framework. Unless the file has its own tunable factory, every trial runs the agent's file again, with a fresh session and a copy of the memory folder (strands-harness), and only the chosen knobs change in the calls that build `agent`:

- **Python**: the skill writes a temporary tunable factory, `$F/tunable_agent.py` (step 7), and passes it to `--agent`. The user's file is never edited.
- **Python with its own tunable factory** (a function marked `@tunable(...)`, or `tunable(fn, inject=...)`): the skill passes that factory.
- **Python, another framework**: the skill writes `$F/framework_agent.py` (step 2), a tunable factory and the rollout that runs the framework's agent, runs it once to see what the optimizer can measure (its probe), and passes both (`--agent`, `--rollout`).
- **TypeScript**: the skill passes the file with one `--tune` flag per knob; it runs in a Node.js worker.

`<skill_dir>` below is the folder holding this file. The skill uses the Python of the installed `strands-evals` command (step 1).

## Steps

Ask in plain chat, one step at a time unless a step says to ask its questions together. Every list has at most three numbered options before a short "Your own" option, the default first and marked `(Default)`, except the knobs question (every tunable knob, step 2) and the budget's settings (step 5); always accept a free-form answer (ex. "2 steps", "drop effort", "tokens at most 4000"). When an answer breaks a rule of its step, say which and ask again.

**Setting up from the request.** When the message that started the skill says how to optimize (ex. "make the support agent shorter without losing helpfulness, about 100 rollouts"), ask no setup question: take every value it gives (the experiment, steps 2 to 5, and the review rows), infer the rest from it and the files, give the others their defaults, and go to the review (step 6). Only a skill started without such a prompt (ex. `/optimize` alone, or "optimize my agent") goes step by step, skipping a question the user already answered. A value that breaks a rule becomes the closest valid one and is flagged in the review.

**Running without questions.** When the user explicitly asks to run, in any message (ex. "just run it", "2 steps, then start it", "no need to confirm"; "optimize my agent" isn't one), or you can't wait for a reply (a headless run, ex. `claude -p` or a scheduled job; Claude Code sets `CLAUDE_CODE_SESSION_ATTENDED=0`, so check `printenv CLAUDE_CODE_SESSION_ATTENDED` before asking anything), stop asking: give every value still missing its default and skip only the review's wait (step 6). Still stop at exit code 2 (step 7).

In every setup, what has no default (the agent or experiment file when none is found, the model ids for a model choice, the numbers a derived metric needs and its size in a balance, an install step) is asked for, or in a headless run named as missing before stopping.

Questions and their options are plain language: they name what changes and what it costs, never a flag, an option name in code, or a file path. Flags live in each step's **Build** notes, which are for you, and appear to the user only in the review's command (step 6).

The case split, how sure each constraint must be, how crashes count, and how the winner is picked aren't asked: they take their defaults and show as review rows the user can change (step 6).

### 1. Find the inputs and the experiment

Look only in these places, with these commands from the current folder; don't search the tree or open other files. When something isn't there, ask for it instead of looking further.

```bash
ls strands-dev/.config strands-workspace/strands-dev/.config agent.py agent.ts strands-workspace/agent.py strands-workspace/agent.ts 2>/dev/null
E=$(find strands-dev/experiments strands-workspace/strands-dev/experiments -mindepth 2 -maxdepth 2 \
  -name '*.json' ! -name '*.report.json' 2>/dev/null)
[ -n "$E" ] && echo "$E" || find . strands-workspace -maxdepth 1 -name '*.json' 2>/dev/null | xargs grep -l '"evaluators"' 2>/dev/null
```

The first line lists the agent files; the rest lists the workspace's experiments, or else the JSON files with evaluators in the current folder and `strands-workspace/`.

- **Agent.** With a `.config`, the agent is its `agent.entrypoint`, relative to its `agent.path` (itself relative to the `.config`'s folder). Otherwise it is the `agent.py` or `agent.ts` listed. Its `agent` must be built by a call in the file: `agent = create_harness(...)` in Python, or an exported `agent` from `createHarness(...)` in TypeScript (also `.mts`, `.js`, `.mjs`). With no agent, or several, ask for the path of "the file that builds your agent".
- **Another framework**, Python only: a module-level `agent` built by a call other than `create_harness` (ex. the OpenAI Agents SDK's `Agent`, a plain Strands `Agent`), run through `framework_agent.py` (step 2). Work out three things from the file, the framework's imports, and its documentation, and ask the user for what you can't tell:
  - **How to run it**: the call that runs `agent` on one input and returns its answer (ex. `Runner.run(agent, prompt)`, `agent.ainvoke({"messages": [...]})`, `agent.invoke_async(prompt)`), for `run` in `framework_agent.py`.
  - **Its OpenTelemetry spans.** The optimizer counts model calls and reads tokens and model ids from OpenTelemetry GenAI spans: one `chat` span per model call (`gen_ai.operation.name`) with `gen_ai.usage.*`. A framework that emits them itself (ex. Strands) needs no instrumentor; otherwise look up its GenAI instrumentor (ex. `opentelemetry.instrumentation.openai_agents:OpenAIAgentsInstrumentor`, package `opentelemetry-instrumentation-openai-agents-v2`, for the OpenAI Agents SDK). OpenInference instrumentors (`openinference-instrumentation-*`) name their attributes differently, so they give the optimizer no usage. With no instrumentor known, say tokens and model calls may go unmeasured; the probe (step 2) tells.
  - **Setup the framework needs** once before it runs, if any (ex. for the OpenAI Agents SDK, `set_trace_processors([])`, so its traces aren't also sent to OpenAI).

  A file that builds `agent` only under `if __name__ == "__main__":` can't be loaded: ask the user to build it at module level.

  When a host tool runs the optimizer for you and sets `--agent` itself (ex. strands dev), this path doesn't apply: such a host tunes only strands-harness agents. For an agent built another way there, say the host can't tune it and that `strands-evals optimize run` from a terminal can; stop.
- **TypeScript** only: Node.js 22.18 or later must be on `PATH`, and the agent file must be able to import `@strands-agents/harness`. Check from the project with `node --version` and `node --input-type=module -e "import('@strands-agents/harness')"`; when either fails, give the user the fix (install a newer Node.js, or `npm install @strands-agents/harness`) and wait, without installing anything yourself.
- **Project.** The `.config`'s agent path, else the agent file's folder. Commands run from there.
- **Python.** The interpreter of the `strands-evals` command on `PATH`, for both languages. The optimizer imports a Python agent in that strands-evals process, so it must also have the agent's packages. `strands-harness` comes with the optimizer's `[optimization]` extra, as it did under the Strands CLI, so the agent's code must work with the version that extra pins; the check below catches an install without the extra:

  ```bash
  SE=$(command -v strands-evals) && SE=$(realpath "$SE") && PY="$(dirname "$SE")/python" \
    && { [ -x "$PY" ] || PY=$(head -1 "$SE" | sed 's/^#!//; s/ .*//'); } \
    && "$PY" -c "import strands_evals.optimization, strands_harness" && strands-evals optimize run --help > /dev/null
  ```

  When there is no `strands-evals`, the import fails, or the command doesn't start (ex. a moved environment left a dead interpreter path in it), don't install anything yourself: give the user this command for the Python their agent runs with (ex. their activated environment's `python`), say that its `optimization` extra pins `strands-harness` to 0.4.x, and wait until they have run it:

  ```bash
  python -m pip install -U 'strands-agents-evals[optimization]'
  ```

  For another framework, that Python must also import the framework and its instrumentor, if any: `"$PY" -c "import <framework>, <instrumentor module>"` (ex. `import agents, opentelemetry.instrumentation.openai_agents`). When the instrumentor is missing, give the user its `python -m pip install <package>` for that Python, and wait. When the framework itself is missing, the agent's packages aren't in that Python: ask the user to install them there.

  Once `strands-evals` works, also check that it takes limits relative to the current agent (step 4): `strands-evals optimize run --help | grep -q 'baseline\*'`. When it doesn't, the installed release predates them: step 4 offers only fixed limits, a goal that only cuts usage gets no default guard, and the review warns that nothing then keeps a version that answers badly from winning. Also check that it takes derived metrics (step 3): `strands-evals optimize run --help | grep -q -- '--derived'`; when it doesn't, or a host runs the optimizer for you (ex. strands dev) without saying it takes `--derived`, offer none, and for a request that needs one (ex. "lower cost in dollars") say so and, outside a host, give the install command above, which upgrades to the latest release; then wait for the upgrade, or offer a usage metric instead (ex. tokens) and use it only if the user agrees.
- **Tunable factory**, Python only. Read the agent file and list its tunable factories: module-level names bound to a function decorated with `@tunable(...)` (under any import alias or module prefix, ex. `@tn(...)` or `@opt.tunable(...)`), or assigned the result of `tunable(fn, inject=...)` (with or without a type annotation), including one defined inside a module-level `if` block. Don't count a `@tunable` in a comment or docstring, a name rebound later to something else, or a function with another decorator above `@tunable` (it no longer returns the factory). A factory the file imports from another module counts too when the file's own code or comments say it is tunable; when you can't tell, ask the user.

  With one name, the run uses that factory; with several, ask which, up to three, the first as the default. With none, the agent is the file's `agent` above. A factory that builds another framework's agent needs that framework's rollout and instrumentor too (step 7). Read the markers in the factory's `@tunable(...)` (or `inject=`) for the review's tune row: one per name, ex. `OneOf("auto", "low")` is a choice and `TextValue()` a text the proposer rewrites. A `JsonField(path, pointer)` is a field of a JSON file whose baseline is the file's value: with an `Int` or `Float`, a number in that range (ex. `JsonField("agent.json", "/temperature", Float(0.0, 1.0))`); with a `OneOf`, a choice among its options; on a boolean, a choice of true or false; otherwise a text the proposer rewrites.
- **Experiments.** The files the second line lists. For each, read only its counts: `jq '{cases: (.cases | length), evaluators: [.evaluators[].evaluator_type]}' <file>` (each `evaluator_type` is a metric name); skip a file `jq` can't read that way.

Then, in a step-by-step setup, ask which experiment to use: up to three, by name with their cases and evaluators (ex. `capitals: 6 cases, scored by OutputEvaluator`), the most cases first as the default, then "Your own: another experiment's name or path", naming any others found in one line under the list. With none found, ask for the path of an experiment file (the JSON file with cases and evaluators that `strands-evals run` reads), and stop if there is none.

**Few cases.** Once the experiment is known, check its case count. With fewer than 20 cases in a step-by-step setup, say why, as the review's cases row does (step 6), and ask:

```text
This experiment has N cases; 20 or more give the optimizer enough to compare versions.
1. Continue with N cases (Default)
2. Add cases first: write more like the current ones
3. Add cases from past conversations with the agent
```

Option 2 uses the `strands-evals` skill (its experiment generator, or cases written from the existing ones), option 3 the `session-converter` skill; either writes a new experiment file, then come back here with it. In a setup from the request, or running without questions, don't ask: continue, and the review's cases row warns (step 6).

### 2. Knobs: what may change

Skip this step with a tunable factory (step 1): its markers already say what may change. Still give the shell warning under **Rules** when one of them is a text marker (`TextValue`, `FileText`, `SkillLibrary`, `tool_descriptions`, or a `JsonField` with no `Int`, `Float`, or `OneOf` on a string, array, object, or null field) or a `DynamicSkillLibrary`.

**Another framework** (step 1): offer as knobs the plain values (a string or number literal) that the calls building `agent` pass and that shape its answers. Find each argument's name from the call and the callable's signature (`"$PY" -c "import inspect, <module>; print(inspect.signature(<module>.<name>))"`), or the framework's documentation, not from memory. The common ones:

- the instructions or system prompt: a text knob (see **Rules**), ex. OpenAI Agents SDK `Agent(instructions=...)`.
- the model id: a choice; ask for the ids to try.
- the max tokens: a whole number, up to the model's output limit.

A sampling setting (ex. the temperature or top p) is offered only when the file passes one, since many models refuse it (ex. GPT-5): a number, in the range the model's provider documents (ex. Anthropic 0 to 1, OpenAI 0 to 2). When the model is a choice too, the ids to try must accept it, else every trial of those candidates fails and spends its rollouts; say so.

Another literal argument the user asks for can be tuned the same way, with the marker its kind takes.

A knob needs a call that passes it: a model whose temperature the file never sets, or a value held in a variable, can't be tuned; name it in the not-tunable line. For a value built by a call, tune the plain value passed to that call instead. The `create_harness` knobs listed below aren't offered as such; a framework's equivalent can be tuned when the file passes it as a plain value in a call (ex. OpenAI Agents SDK `Reasoning(effort="low")`), but switching list entries and rewriting tool descriptions can't be. Every trial runs the file again, so it gets a fresh agent; a memory or checkpointer the file connects to outside the process (a database, a server) is shared between trials, so say so.

**Probe.** Once the knobs are known, create `F` and write `$F/framework_agent.py` (both step 7), and run it once on the first case's input as text, from the project: `"$PY" "$F/framework_agent.py" "<input>"`. Say first that this calls the agent's model once. It prints JSON with what the optimizer would read from that run's spans; the review's warnings come from it (step 6):

- `error`: the agent didn't run. Show it; fix `run`, the setup line, or `KNOBS` (an error naming `KNOBS`: a wrong call number, argument, or current value) when the mistake is yours, else ask the user, and probe again.
- `chat_spans` 0: the optimizer sees no model calls, so tokens, model calls, and models go unmeasured. When an instrumentor would help (step 1), name it; otherwise usage metrics can't be goals (step 3) or constraints (step 4).
- `chat_spans_with_usage` 0 with `chat_spans` above 0: model calls are counted, tokens aren't.
- `trajectory` with `model_calls_with_messages` 0 and an empty `agent_response`: the spans hold no messages the optimizer reads.

Otherwise, read the agent's `create_harness(...)` or `createHarness(...)` call and offer the knobs below with their current values. An option the call doesn't pass has the harness default as its current value (effort and context manager auto; caching on; skills from the project's `.agent/skills` folder when it exists; background tasks off; the model the harness's own). In TypeScript, background tasks can be tuned only when the call writes them. The system prompt is a text knob only when the call passes one, and then replaces the instructions. Name in one not-tunable line a knob set in code (a variable, a call, a model instance). Memory and session aren't offered.

**Switch each on or off.** For a list the agent loads, offer to switch its entries on or off one by one, never the whole list at once. That covers the skills (each skill folder), the tools, the built-in tools (unset: shell, read, write, edit, web_fetch, web_search, programmatic_tool_caller, subagent), the built-in plugins (unset: environment in Python; todos and environment in TypeScript), the plugins, and the MCP servers when the call writes them by name. Name the entries in the knob's line. An entry set in code that can't be named (ex. a tool without a name) can't be switched; with many entries, say that each switch is one more setting to search, so a larger budget helps.

**Skills and tools** can also have their text rewritten by the proposer model, and a skills folder can be curated (the optimizer may add and retire skills in its copies); never write a new skill or tool yourself, create a skills folder, or add skills to the call:

- **Skill wording** (each skill's `SKILL.md`) needs one local skills folder holding at least one skill: `skills` written as a folder path, or a list of one. In Python, an unset `skills` (or `True`) also counts when `<project>/.agent/skills` holds a skill; in TypeScript it doesn't.
- **Skill curation** (the skill curator may also write new skills and retire ones whose advice is wrong) needs the same local skills folder as skill wording, which may hold no skill yet when the call already points at it. Only `SKILL.md` files are written: a revised skill keeps its other files, and a new one holds only its `SKILL.md`. It can't be combined with switching skills or with rewriting only some of them.
- **Switching skills** needs skills the agent actually loads: a folder as above, other sources (ex. URLs), or an unset `skills` (or `True`) with skills in `<project>/.agent/skills`. With none, say "skills: none attached" in the not-tunable line.
- **Tool descriptions**, Python only: the built-in tools the agent loads and tools in the call's `tools` written as `@tool` functions (or other tools whose description can be set); not MCP servers' tools.

When the user picks skills, or tools or built-in tools, and their text can be rewritten, ask this follow-up before step 3, once for skills and once for tools (for skills in TypeScript, without option 3: one run can't do both there; for tools, without option 4):

```text
How may the optimizer change the skills?
1. Rewrite their wording (Default): the proposer model rewrites each skill's instructions; the skills stay on
2. Switch each one on or off: try the agent with some of its skills left out
3. Both: rewrite their wording, and also try leaving some out
4. Curate the library: rewrite them, and also let the optimizer add new skills and retire ones that hurt
5. Your own: for example, "rewrite only the geo skill"
```

For tools, it reads "descriptions" and "what each tool says it does" (ex. "rewrite only the lookup tool's description"). With only switching possible, the knob reads ex. "skills: switch each on or off (geo, maps); now all on" and the follow-up isn't asked. Rewriting, alone or with switching, is a text knob, and curation needs the same warning (see **Rules**).

**Effort levels** depend on the model: offer auto, low, medium, and high, which most models accept, and take others through "Your own". Say that a level the model doesn't offer makes its trials fail and spends their rollouts. Effort isn't tunable when the model is a model instance rather than an id string: the harness ignores effort for those.

List every tunable knob, then "Your own", then the not-tunable line. The user may pick several: use the host's multi-select question UI when it has one, with the defaults pre-selected; otherwise accept several numbers in one reply.

```text
What may the optimizer change? Pick any (ex. "1, 3").
1. instructions (Default): rewritten by the proposer model; now "Answer geography questions in one short sentence."
2. model: try other models next to bedrock/global.anthropic.claude-sonnet-4-5...; name the models to try
3. effort: auto, low, medium, or high; now auto
4. prompt caching: auto, on, or off; now on
5. context manager: auto, agentic, or off; now auto
6. background tasks: on or off; now off
7. skills: rewrite their wording, switch each on or off, or curate the library (geo, maps); now all on
8. tools: rewrite their descriptions, or switch each on or off (lookup, search); now all on
9. built-in tools: rewrite their descriptions, or switch each on or off (shell, read, write, edit, web_fetch, web_search, programmatic_tool_caller, subagent); now all on
10. Your own: for example, "only the instructions and effort low or medium"
Every trial starts with a fresh session and a copy of the memory folder, so trials don't share state.
```

A choice the user narrows (ex. "effort low or medium") always keeps the current value. With model picked, ask for the model ids to try.

**Defaults**: the instructions, or the system prompt when the agent passes one. When the request is about cost, length, or speed, effort, prompt caching, and the context manager are defaults too. A model choice is a default only with model ids the user named.

**Rules.** At least one knob is tuned. When a text knob is tuned or the skills are curated, warn: Reflection (and the skill curator, when curating), the proposer, writes shell commands and runs them on this machine with the user's environment, credentials, and network. It is not a sandbox, and text in the cases can carry prompt injection. Run it in a container or VM that has only the credentials the run needs.

**Build, Python.** Each knob is one entry of `MARKERS` in `$F/tunable_agent.py` (step 7), named as the call names the argument, and each switch one entry of `SWITCHES`; `CURRENT` holds each plain knob's value in the call:

- Instructions: `"instructions": TextValue(default=CURRENT["instructions"])`, with `""` when the call sets none (the harness treats both alike). The system prompt: `"system_prompt": TextValue(default=CURRENT["system_prompt"])`.
- A choice: `OneOf(...)` over its options, the current value among them, ex. `"effort": OneOf("auto", "low", "high", default=CURRENT["effort"])`, for `model`, `effort`, `caching`, `context_manager` (its off is `False`), or `background_tasks`. For an argument the call leaves out, use `None` for the model and background tasks.
- Skill wording: `"skills": SkillLibrary("<absolute skills folder>")` (a relative folder in the call is taken from the project folder), with `only=("geo",)` for named skills.
- Skill curation: `"skills": DynamicSkillLibrary("<absolute skills folder>")` instead, with no `only=` and no skill switches.
- Each switch: `"<parameter>": ("<argument>", "<entry name>")` in `SWITCHES`, ex. `"skill_geo": ("skills", "geo")` or `"builtin_shell": ("builtin_tools", "shell")`, with a parameter name that is a Python identifier. An entry's name is a skill's folder name, a built-in's name, a tool's name, a plugin's `name` (else its class name), or an MCP server's key.
- Tool descriptions: the tools' names in `DESCRIBED`, built-in (ex. `"read"`) or the agent's own, ex. `DESCRIBED = ("lookup", "search")`, or `()` when none.

**Build, another framework.** Each knob is one entry of `KNOBS` in `$F/framework_agent.py` (step 7) and one marker of the same name in `MARKERS`, in the shape the asset's `Edit:` comments show; the callable is named as the file imports it (ex. `from agents import Agent` is `agents:Agent`). `<call>` counts from 0 in the order Python makes them: a call written inside another call's arguments comes first (ex. in `Agent(name="triage", handoffs=[Agent(name="billing")])` the billing agent is call 0), and a call made while a module is imported (not in a function the file calls) doesn't count. `<current value>` is what that call passes, or the argument's default when it passes nothing; every build checks it, so a wrong call number fails the probe. Markers: `TextValue` for a text, `OneOf(<current>, <ids to try>..., default=...)` for a choice, `Int` or `Float(<low>, <high>, default=...)` for a number with the current value inside, each with `default=KNOBS["<knob>"][3]`. The callable must be one the file imports from a module: a class the file defines itself (ex. `class SupportAgent(Agent)`) can't be swapped, so a value it passes on can't be tuned; name it in the not-tunable line.

**Build, TypeScript.** Each knob is a `--tune` over an argument of the call, named as the call names it (ex. `--tune systemPrompt`, `contextManager`, `backgroundTasks`). The instructions are tuned unless `--no-tune-instructions` is passed. A choice is `--tune 'OPTION=JSON_LIST'` with a list that includes the current value, for `model`, `effort`, `caching`, `contextManager` (its off is `false`), or `backgroundTasks`, ex. `--tune 'effort=["auto","low","high"]'`. For a model the call leaves out, use the harness's default model id (ex. `bedrock/global.anthropic.claude-opus-5`). Skill wording is `--tune skills` (the call's folder, read from the project folder), and skill curation `--tune skills=dynamic` instead (not with `--tune skills` or a choice of skill sets). TypeScript has no separate switch per entry: switching is one choice among sets of entries, `--tune 'OPTION=JSON_LIST'` whose options are lists, the call's own list first, for `builtinTools`, `builtinPlugins`, or `skills` (a skills folder as the list of its skill subfolders, ex. `--tune 'skills=[["./skills/geo","./skills/maps"],["./skills/geo"],["./skills/maps"],[]]'`). With at most 4 entries, offer every set; with more, the full set and each set with one entry left out. Say that in TypeScript the search picks among these sets rather than switching each entry freely. Tools and plugins written in code can't be switched there.

A tunable factory, the user's or the skill's, takes no `--tune` and no `--no-tune-instructions` (the optimizer refuses both).

### 3. Objective: what to improve

**Metrics** are the experiment's evaluator names (`Helpfulness` resolves to `HelpfulnessEvaluator`) and the usage metrics tokens, input tokens, output tokens, cache read tokens, cache write tokens, seconds, and model calls. When the CLI takes them (step 1), a metric can also be **derived** from those for each run of a case (ex. a cost in dollars from the tokens and their prices, or uncached input tokens); ask for any number it needs that the request doesn't give (ex. the prices per million tokens). Input tokens include the cache reads and writes, so a cost prices them apart: ask for the cache read and write prices too when the agent may cache (prompt caching is on by default, or tuned).

Ask what to improve; limits come in step 4. For options 1 to 3, ask the follow-up in one short message.

```text
What should the optimizer improve?
1. Maximize a metric: an evaluator's score, or the mean of every evaluator (Default)
2. Minimize a metric: ex. tokens, output tokens, seconds, or model calls
3. Balance several metrics: weigh them together, or find the best trade-offs without weighing
4. Your own: for example, "fewer output tokens"
```

Follow-ups, in plain words:

- **Maximize**: which metric; default the mean of every evaluator, or the one evaluator the request names.
- **Minimize**: which metric; default tokens, output tokens when the request is about answer length, or seconds when it's about speed.
- **Balance**: which metrics, at least two (ex. "OutputEvaluator and tokens"); whether to weigh them (default), with how much each counts (ex. "OutputEvaluator twice as much as tokens"), or find the best trade-offs; for tokens, time, or a derived metric, how big a change matters (default 1000 tokens, 10 seconds; for a derived metric, ask), said as the trade it makes: with 1000 tokens, 100 more tokens per case cost as much as 0.1 of an evaluator's 0 to 1 score. When a text knob is tuned, add that a rewritten text often adds a few hundred tokens to every case, so at 1000 a rewrite must gain about as many tenths of a score to win; suggest a larger size (ex. 5000) unless cost matters most.

**Default**: the mean of every evaluator. When the request is about length or cost, balancing the evaluators and tokens (output tokens when it's about answer length; a derived cost in dollars when it asks for dollars or gives prices and the CLI takes derived metrics); about speed, the evaluators and seconds. When such a request also names a score to keep (ex. "shorter without losing helpfulness"), minimize the usage or derived metric alone instead, and step 4 guards that evaluator; without relative limits (step 1), keep the balance.

**Rules.** Every metric is one listed above, except a usage metric the probe found unmeasured (step 2); a metric appears once; an experiment with no evaluator needs a usage goal (option 2); balancing needs two metrics or more; a metric name with `:` can't be used; a derived metric reads no usage metric the probe found unmeasured, and its name (ex. `cost`) is a Python identifier that differs from every evaluator name (with or without `Evaluator`) and usage metric.

**Build.** Each goal is one `--objective {maximize,minimize}:METRIC[:weight=X][:scale=X]` (maximize an evaluator, minimize a usage metric, and a derived metric as its meaning asks). Each derived metric is one `Derived` in the hooks file's `DERIVED` (step 7), passed once as `--derived "<hooks file>:DERIVED"` and named by its goal like any metric (ex. `--objective minimize:cost`). The mean of every evaluator passes no `--objective`. Several goals form a weighted sum, with `weight=` from how much each counts, or, with `--pareto`, a front of the best trade-offs (also for a "Your own" asking for trade-offs without weighing). A limit in a "Your own" answer (ex. "scoring >= 0.8") becomes a constraint of step 4, not a goal. With several goals, each usage or derived metric needs `scale=`, the size from the follow-up (ex. `scale=1000` for tokens).

### 4. Constraints: limits on top of the objective

Ask which constraints the winner must also meet, with what can be constrained listed under the options, the experiment's own evaluators first. Only a candidate meeting every constraint on validation ships.

```text
Which constraints should the winner also meet?
1. None (Default)
2. No evaluator more than D below your agent today: OutputEvaluator at least its current score minus D
3. Your own, for example "tokens at most 20% more than today" or "tokens at most 4000"

A constraint is "at least" or "at most" a number, or a number relative to your agent today (measured on the same cases each version is judged on), on the average per run of one case:
- OutputEvaluator: its score, from 0 (worst) to 1 (best)
- tokens: all tokens the agent's model used to answer one case (input plus output)
- input tokens, output tokens: the tokens it read (cached ones included) and the tokens it wrote
- cache read tokens, cache write tokens: input tokens read from or written to the prompt cache
- seconds: how long the agent took to answer one case
- model calls: how many times the agent called its model for one case
The judge's own calls don't count toward tokens, seconds, or model calls.
```

An evaluator with its own score range shows that range instead of 0 to 1. A derived metric of step 3 is listed with what it computes (ex. `cost: dollars per case, from its tokens`), and the user may define one here as there (ex. "cost at most $0.05 per case"). When a text knob is tuned and the objective doesn't minimize tokens, also offer "tokens at most 20% more than today" under option 3.

Fill in D from the case count: 0.1 with fewer than 20 cases, else 0.05 (an evaluator with its own score range: a tenth or a twentieth of that range). A limit counts as met only when it holds as sure as the review asks (step 6, default 90%), so a limit at today's score (or within the judge's noise of it) is met by today's agent only about half the time, and a new version must be clearly better to count; never offer "at least today's score" itself.

**Default**: none, or option 2 when the objective only minimizes usage metrics or derived metrics that read only usage, no constraint names an evaluator, and the CLI takes relative limits (step 1), on the evaluator the request names to keep, else every evaluator; then say why (ex. "I'll also keep Helpfulness no more than 0.1 below your agent today: with only tokens to improve, an agent that answers badly, or not at all, can look best"). Leave it out only when the user says so.

**Guards, not targets.** A constraint keeps the winner from getting worse; it doesn't make the search raise a score. A limit relative to today is usually met by today's agent, so the search goes for the objective from the start. A fixed limit can sit above what the agent scores today; then, until a version meets it, the search ranks versions by how close they come and ignores the objective (ex. minimizing tokens is ignored while the search chases a score), and the current agent ships when none meets it on validation, though it misses it too. So:

- When the user names a fixed limit on an evaluator, suggest the relative one (no more than D below today) and say why.
- When the user's own relative limit on an evaluator is less than D below today (ex. "at least today's score", or `baseline-0.02` with D 0.05), warn in the review that today's agent meets it only about half the time and a new version must be clearly better to count, and suggest D below.
- A relative limit today's agent misses (ex. "at least 0.1 above today", "tokens at most 20% fewer than today") is a target the same way: flag it in the review.
- A limit the user wants to reach rather than keep (ex. "get it to 0.9") fits the objective better: maximize it (step 3).
- Keep the objective as the user gave it: don't add a constrained evaluator to it. Once a version meets the limit, that would let the search buy score with tokens.

**Rules.** Each constraint is one metric from the list (not a usage metric the probe found unmeasured, step 2), "at least" or "at most", and a number or a number relative to today: D above or below today, or P% more or fewer than today (fewer by less than 100%); a metric name with `<`, `>`, or `=` can't be used.

**Build.** Each constraint is `--constraint 'METRIC>=X'` or `--constraint 'METRIC<=X'`, with X a number, or relative to the current agent's mean (on the train cases during the search, on the validation cases at the final pick): `baseline-D` / `baseline+D`, or `baseline*R` with R = 1 + P/100 for P% more (1 - P/100 for fewer); option 2 is one `--constraint 'E>=baseline-D'` per evaluator E, since a constraint is on one metric (ex. `--constraint 'OutputEvaluator>=baseline-0.1'`, `--constraint 'tokens<=baseline*1.2'`). The summary shows the limit it set (ex. `OutputEvaluator >= 0.65 (baseline 0.7 - 0.05)`), and the one the final pick used on validation when it differs (`On validation:`); say so in the report (step 8).

### 5. Budget

Ask all six settings in one message. A setting the reply leaves out keeps its default.

```text
Budget: change any of these in one reply (ex. "200 rollouts, 2 runs"); the rest keep their default.
1. Max rollouts: the most rollouts (one run of the agent on one case) the whole optimization may spend. Default 500.
2. Steps: rounds of proposing and testing new versions of the agent. Default no limit: steps go on until the rollouts run out.
3. Candidates per step: new versions tried in each round. Default 4.
4. Runs of each case: how often each case is repeated per version, to average out noise. Default 1.
5. Finalists: the best versions re-checked on the validation cases to pick the winner. Default 3.
6. Trials at once: how many runs go in parallel; changes speed, not cost. Default 4.
```

When the experiment has fewer than 20 cases and an evaluator is an LLM judge (any but the deterministic `Equals`, `Contains`, `StartsWith`, `ToolCalled`, `SkillInvoked`, `StateEquals`, `StructuredOutputSimilarity`), add under the list: "With N cases and an LLM judge, 2 runs of each case average out the judge's noise, at twice the rollouts." The default stays 1.

Don't show a rollout estimate. When the user asks how a setting relates to the max rollouts, use these, from the case counts of the split (step 6): a run spends `runs × (train × (1 + steps × candidates) + validation × (finalists + 1) + test × tested)` rollouts (one run of the agent on one case), with `tested` 2 (the winner and the current agent), and never more than the max rollouts. The least a run needs is that for 0 steps plus room to re-run failed trials: `2 × ceil(runs × validation ÷ 20)` for each of the finalists + 1, and `2 × ceil(runs × test ÷ 20)` for each of the `tested`. The steps that fit are `ceil(floor((max rollouts − the least a run needs) ÷ (runs × train)) ÷ candidates)`: the search stops when what's left can't pay for one more candidate, and the last step may try fewer. With a tunable factory whose markers hold a `choice(...)` of 2 or more components, each round's first step tries one candidate, so more steps fit than that. Judge calls are about rollouts × evaluators. Neither the judge's nor Reflection's own calls count against the budget. Under best trade-offs (step 3, balancing without weighing), at least 5 finalists are re-checked, so the finalists default is 5 and `tested` is the finalists plus 1; say so in step 3's follow-up.

**Rules**, stated only when an answer breaks one: every setting is a whole number; steps are 0 or more, and 0 measures only the current agent (no new versions, no proposer model); the others are at least 1, and finalists at least 5 under best trade-offs. The max rollouts must at least cover the least a run needs (the optimizer refuses less). When a step limit is more than the steps that fit, say that the rollouts run out first, after about the steps that fit. When one step's trials (candidates × train cases × runs) are more than 10 times the trials at once, with more than 1 candidate and fewer than 32 trials at once, say that steps take longer, and that the trials at once can be raised as far as the model provider's rate limits allow, for example to 32 (or to the step's trials, if fewer).

**Build.** The max rollouts are `--max-rollouts N` (always passed), steps `--max-iterations N` (only with a step limit), candidates `--proposals-per-iteration N`, runs `--runs-per-candidate N`, finalists `--n-finalists N` (only when it isn't 3, and never with a cautious pick, step 6), and trials at once `--max-workers N`. 0 steps passes no `--max-iterations` and no `--reflection-*` flag, but `--search "<hooks file>:baseline_only"` (step 7).

### 6. Review

**Skipping the confirmation.** When the run goes without questions (**Running without questions**, under **Steps**), don't wait for a reply here, but don't skip the review: write it as below (the summary, its warnings, and the command) in a message, say the run is starting, and only then go to step 7. A warning given only in the final report comes too late to act on.

Otherwise, show the setup as one summary, then the command, and ask the user to start or to name a row to change. For a row of steps 2 to 5, go back to that step (a tunable factory's tune row changes only in its markers: propose the code edit, and make it only when the user agrees); for a default row, take the new value here and check it against its rules below. Then show the review again.

For example (fill every row from this run's values; mark a row `(default)` only when it kept its default):

```text
optimize · capitals · 6 cases · 3 train / 2 validation / 1 test
  agent        strands-workspace/agent.py
  tune         instructions
  models       bedrock/global.anthropic.claude-sonnet-4-5…
  goal         the mean of every evaluator
  constraints  none
  cases        3 train / 2 validation / 1 test (default split)
  budget       ≤500 rollouts, no step limit, 4 candidates per step, 1 run, 3 finalists (default)
  parallel     4 trials at once (default)
  crashes      a crashed run scores the worst value (default)
  pick         the best average score of the 3 finalists (default)
You can change any row, including cases, crashes, and pick, before I start.
```

With constraints, their row also says how sure each must be (ex. `tokens at most 4000, 90% sure each holds (default)`). A row naming a derived metric says what it computes, with its numbers (ex. `goal  lower cost per case: $3 / $0.30 / $3.75 / $15 per million uncached input / cache read / cache write / output tokens`). When the model is tuned too, warn that a derived metric sees only scores and token counts, not which model ran, so one set of prices applies to every model (ex. a Sonnet candidate priced at Haiku's rates looks cheaper). Under the summary, list every warning from steps 2 to 5 and from the rows below, and say that the model, judge, and proposer calls are paid and use the user's credentials; with no step limit, add that the run usually spends nearly all of the max rollouts, with a proposer call per step.

For another framework (step 1), also warn, from the probe (step 2):

- When the spans hold no messages the optimizer reads: evaluators that read the trajectory (every evaluator but `OutputEvaluator` and the deterministic checks on the output alone; ex. Helpfulness, GoalSuccessRate, the tool evaluators) score empty prompts and answers, so their scores are wrong without an error. With one of them in the experiment, suggest an experiment scored by `OutputEvaluator` (the `strands-evals` skill writes one), and in a setup from the request or a headless run, flag it as the review's first warning. The proposer, when a text knob is tuned, sees only the answers and the judges' reasons.
- When model calls or tokens go unmeasured, say which, and that the run reports them as 0.
- When they are measured: they count every model call the rollout makes, not only the agent's (unless the agent is a Strands `Agent`). The run log says so once ("the factory returned no strands agent"); that is expected.

The default rows:

- **Cases**: train guides the search, validation picks the winner, and test checks it on cases nothing else saw. Default: half train, and half of the rest test; when that leaves fewer than 2 validation cases or, with test cases, fewer than 2 test cases, the nearest of: train 30%, 40%, 50%, 60%, 70%, or 80%, with the rest split half test, a third test, or no test, that doesn't. Show case counts: each share times the case count, rounded down, with the leftover cases going to the largest remainders. The user's own split may be shares or counts (ex. "4 train, 1 validation, 1 test"). Rules: at least 1 train and 1 validation case; with fewer than 2 validation or test cases, warn that the scores can be luck and say how many cases to add to reach 2 of each. With fewer than 10 train or 5 validation cases, warn that differences smaller than about a tenth of a score can be noise, so the winner may be luck; with constraints, add that a constraint is hard to confirm 90% sure on so few cases, so the current agent often ships. Say how many cases to add to reach 10 train and 5 validation (ex. 20 cases with the default split).
- **How sure each constraint must be**, only with constraints: default 90%; the user's own is above 0% and below 100%.
- **Crashes**: default, a crashed run scores each evaluator's worst value. The user may instead leave crashed runs out of the scores, or give them a score (ex. 0.5).
- **Pick**: how the winner is chosen from the finalists on validation. Default, the best average score. The user may instead pick cautiously, by a low estimate of each score that it reaches with a sureness above 50% and below 100% (ex. 75% or 90% sure).

**Build.**

- Cases: always `--split TRAIN,VALIDATION,TEST` with the shares the row shows, the default included (the optimizer's own default, 0.4 / 0.3 / 0.3, differs from this row's); validation `(1 - TRAIN) × (1 - test part)` and test `(1 - TRAIN) × test part`, summing to 1 within 1e-9, so write enough digits (ex. `0.6,0.266666666667,0.133333333333`); counts become shares by dividing by the case count.
- Sureness: `--feasibility-threshold X`, only when it isn't 0.9.
- Crashes: nothing by default, `--agent-failure-score none` to leave crashed runs out, `--agent-failure-score X` for a score.
- Pick: nothing by default; X% sure writes `final_pick` into the hooks file (step 7) with `q = 1 - X` (ex. 75% is 0.25) and N the finalists, and passes `--final-pick "<hooks file>:final_pick"`.
- Proposer model: `--reflection-model MODEL_ID` (default Bedrock `global.anthropic.claude-sonnet-5-5`), and its limits `--reflection-max-tokens N` (default the model's known limit, at most 32000), `--reflection-model-attempts N` (8) and `--reflection-max-retry-delay SECONDS` (240), each only when the user asks and a text knob is tuned (or the factory has a text marker). The skill curator's model: `--curation-model MODEL_ID` (same default), only when the user asks and the skills are curated (or the factory has a `DynamicSkillLibrary`); the `--reflection-*` limits don't reach it.

The command is step 7's **Start**, with the flags of the **Build** notes of steps 2 to 6 and `--seed 0` after `--rich`.

### 7. Run

**Folders.** Two folders per run: the optimizer's run folder `<RUN_DIR>` (`run.json`, `events.jsonl`, the result), which the optimizer creates and names under `<runs>`, and the skill's folder `F` (`summary.txt`, `run.log`, `run.exit`, `tunable_agent.py` or `framework_agent.py`, the hooks file, the path of `<RUN_DIR>` in `run_dir`), with `<stamp>` the UTC time as `YYYYMMDD-HHMMSS`:

- For an experiment of a strands-dev workspace, where the Strands CLI keeps its runs: `F` is `strands-dev/experiments/<name>/optimizations/<stamp>/` and `<runs>` is `$F/record`.
- Otherwise: `<runs>` is the optimizer's default, `<project>/optimization/runs/` (the run passes no `--base-dir`), so a run sits where `strands-evals optimize` and `strands-evals ui` put and look for runs; `F` is `<project>/optimization/skill/<stamp>/`.

Suggest adding `/optimization/runs/` and `/optimization/skill/` to the `.gitignore` in the project folder when it's a git repository that doesn't ignore them (the leading `/` keeps them from matching a folder of that name deeper in the tree, ex. a source package called `optimization`). Create `F` first (`mkdir -p "$F"`), before writing anything in it. Every case needs a unique `name`: when one doesn't have it, write a copy with every case named (keep existing names, add `case-<n>` to the rest, `-2`, `-3` to repeats) as `$F/experiment.json`, and run the copy.

**tunable_agent.py**, Python without its own tunable factory: copy [assets/tunable_agent.py](assets/tunable_agent.py) to `$F/tunable_agent.py` (`cp <skill_dir>/assets/tunable_agent.py "$F/tunable_agent.py"`) and edit the lines under its `Edit:` comments with the knobs of step 2's **Build**: `CALL` counts the `create_harness` calls made while the file runs, not those made while a module it imports is imported, and `SWITCHES = {}` when nothing is switched.

**framework_agent.py**, another framework (step 1), written in step 2 before the probe: copy [assets/framework_agent.py](assets/framework_agent.py) to `$F/framework_agent.py` (`cp <skill_dir>/assets/framework_agent.py "$F/framework_agent.py"`) and edit the lines under its `Edit:` comments with what steps 1 and 2 worked out; the copy holds the OpenAI Agents SDK's values as an example, so replace each of them. With the user's own tunable factory for such an agent, copy it too for its rollout, with `KNOBS = {}` and `MARKERS = {}`; its probe needs the file to build `agent` at module level, else skip the probe and say tokens and messages weren't checked.

In either copy, never edit the asset itself; write `AGENT_FILE` and every other path as a raw string (ex. `r"C:\project\agent.py"`) or with forward slashes, so a Windows path's backslashes aren't read as escapes; and keep the file with the run folder: a resumed run loads it again.

The run passes `--agent "$F/tunable_agent.py:create_agent"`. A file with its own tunable factory passes `--agent <agent file>:<factory name>` instead, and a TypeScript file `--agent <agent file>` with its `--tune` flags. Another framework passes `--agent "$F/framework_agent.py:create_agent" --rollout "$F/framework_agent.py:rollout"`, or with the user's own factory `--agent <agent file>:<factory name> --rollout "$F/framework_agent.py:rollout"`.

**Hooks file**, only for 0 steps, a cautious pick, or derived metrics: with the skill's `tunable_agent.py` or `framework_agent.py`, append the part each needs to it; otherwise write it as `$F/hooks.py`. `<hooks file>` in the flags is that file:

```python
from strands_evals.optimization import FinalPick, LowerBound, Schedule, Search


class BaselineOnly(Schedule):  # 0 steps: measure only the current agent
    name = "baseline_only"

    def next(self, ctx):
        return None


baseline_only = Search([], schedule=BaselineOnly())
final_pick = FinalPick(n_finalists=N, rule=LowerBound(q=Q))  # a cautious pick
from strands_evals.optimization import Derived  # only with DERIVED

DERIVED = [  # derived metrics, ex. the input tokens no cache served
    Derived("uncached_input", lambda m: m["input_tokens"] - m.get("cache_read_tokens", 0) - m.get("cache_write_tokens", 0), range=(0, None)),
]
```

`DERIVED` holds only metrics a goal or constraint names (the optimizer refuses others). Each function reads one run's evaluator scores (by `evaluator_type`, ex. `m["HelpfulnessEvaluator"]` or `m["Equals"]`) and usage metrics as step 4 lists them, not other derived metrics: `input_tokens` includes `cache_read_tokens` and `cache_write_tokens`, `tokens` is `input_tokens` plus `output_tokens`, and `seconds` and `model_calls` are per run of one case. A usage metric the run doesn't report is missing from `m`, so read the cache counts with `m.get(name, 0)`. A cost in dollars is `((input_tokens - cache reads - cache writes) × input price + cache reads × cache read price + cache writes × cache write price + output_tokens × output price) / 1e6`, with prices per million tokens. Give `range=(0, None)` to a metric that can't go below 0. Keep it pure: a resumed run computes it again.

**Start.** Only after the review (step 6) is written to the user, in a message of its own, also when running without questions. Run in the background from the project, with stdout, stderr, and the exit code in their own files:

```bash
cd <project> && touch "$F/run.started" && (strands-evals optimize run <experiment> \
  --agent <agent, as above> [--rollout <rollout, as above>] [--base-dir "$F/record"] --rich <flags of steps 2 to 6> \
  > "$F/summary.txt" 2> "$F/run.log"; echo $? > "$F/run.exit") &
```

`--base-dir "$F/record"` only in a strands-dev workspace. If you can't run a background process, run it in the foreground with a long timeout and show the output when it ends. `<RUN_DIR>` is the folder the optimizer creates under `<runs>` once the run starts, before it measures anything: within a few seconds of starting, before any other progress check, take it from `run.log`'s `strands-evals optimize: run folder <RUN_DIR>` line, else the folder `find <runs> -mindepth 1 -maxdepth 1 -type d -newer "$F/run.started"` lists (with several, the one whose `cli.json` `agent` is this run's). Write its absolute path to `$F/run_dir` right away (a run killed later is resumed through it) and tell the user.

**Progress**: until `$F/run.exit` exists, about once a minute, relay each new `run.log` line that starts with `strands-evals optimize:` (ex. `iteration N (<blocks>): P proposals, R rollouts`, with R that step's rollouts, so keep a running total from the baseline's train cases) and any warning or error, in plain words (ex. "step 2 done: 4 new versions tried, 27 of 500 rollouts so far"). Read new lines with `tail -n +<next line> "$F/run.log"`.

**Exit codes**, from `$F/run.exit`:

- **0**: the run finished. Go to step 8.
- **3 with a `strands-evals optimize: continue with ... resume <RUN_DIR>` line in `run.log`**: the search stopped on a proposer error (ex. Reflection's model failed) before picking a winner; the rollouts spent are kept. Show the error, and tell the user they can ask to resume it once the cause is fixed (ex. fresh credentials for the proposer's model; see "Resuming a run"). When it says a reply was cut off at its output limit, the resume can pass a higher `--reflection-max-tokens`; when the model kept throttling, a higher `--reflection-model-attempts` or `--reflection-max-retry-delay`. Don't start a new run.
- **3 without that line**: a setup or runtime failure. Show the error line. When it says the baseline's train cases are unmeasured or every baseline trial failed, the agent or a model service failed (ex. `NoCredentialsError`): ask the user to check that the agent answers a case and that the credentials are fresh. When the first error is `tunable_agent.py`'s `didn't build agent from create_harness call`, check `CALL` against the file, and that the file builds `agent` when imported (not only under `if __name__ == "__main__":`); fix `CALL` or ask the user. When it is `framework_agent.py`'s and names `KNOBS` (a call not reached, or one passing another value), fix the entry as step 2's probe bullet says; when it says the file has no module-level `agent`, ask the user to build `agent` at import time (not only under `if __name__ == "__main__":`). When it says `Derived metric '<name>' read '<key>', which is not an evaluator or usage metric`, fix that key in `DERIVED` from the names the error lists. When it says `goal metric(s) [...] have no value on any train case`, the derived metric reads with `m[...]` a usage metric no run reports (ex. `m["cache_read_tokens"]` on an agent that reports no cache): read it with `m.get(name, 0)`, or drop it if the probe found it unmeasured. Either way, run again in a new run folder.
- **2**: bad input (a flag, the experiment, a TypeScript `--tune` the agent's call can't take, or an agent the optimizer can't load: a `tunable_agent.py` whose markers fail, ex. a choice without its current value or a skills folder without a skill, the user's tunable factory whose markers fail, ex. a `JsonField` on a number without its `Int` or `Float`, or given a `JsonChoice`, a file whose `agent` no `createHarness` call built, or a TypeScript agent without Node.js 22.18 or `@strands-agents/harness`). Show the error, fix the value in its step or review row (or the marker in `tunable_agent.py`; in the user's factory, propose the marker fix and make it only when the user agrees), and show the review again.
- **130**, or the process is gone without writing `run.exit` (killed): tell the user the run stopped early, give its folder, and say they can ask to resume it.

**The UI.** To browse a run, its progress included, start `strands-evals ui` from the project. It scans 3 folders deep by default, which finds `optimization/runs/<run>/`; when `<RUN_DIR>` sits deeper below the project (a strands-dev workspace: `strands-dev/experiments/<name>/optimizations/<stamp>/record/<run>/`, 7 deep), pass `--depth N` with N its number of folders below the project, or the run isn't listed.

### 8. Report

The report is `$F/summary.txt`, the optimizer's own summary: why the search stopped, what ships, every finalist on validation, the test check (the winner against the current agent on the test cases, with its 90% interval), the effects of each option, and the costs. In a headless run, the report's first block is a **Warnings** list, before any result, since nobody read the review (step 6): the review's warnings about this setup and any change the skill made to the request (ex. a guard added: Helpfulness no more than 0.1 below today's score, step 4). When the current agent misses a fixed constraint on validation, say the limit is above what it scores today and suggest the relative limit of step 4 instead. Then give the user its path and the headline in plain words: the version that ships, or that none beat the current agent; whether the test gain is likely real (the whole interval above 0), likely worse (below 0), or may be luck (it includes 0; more test cases narrow it).

A run can exit 0 before its test check ran: skipped because the budget couldn't afford it, or waiting to re-run trials that hit infrastructure failures (ex. throttling). `jq -r '.test_reason // "done"' "<RUN_DIR>/result.json"` prints `done`, or why the test check didn't fully run. When it isn't `done`, tell the user in plain words: what ships is final; when the reason is the budget or trials waiting to re-run, resuming the run can still run the test check, with more rollouts allowed when the budget was the reason.

Nothing in the user's project changes. `<RUN_DIR>/best.diff` holds each changed text (ex. `instructions`) as a diff under its option name, and `<RUN_DIR>/best.values.json` each changed choice as `{"old": ..., "new": ...}`. A skill's rewritten wording is under its `SKILL.md` path in the skills folder (with curation, a new skill is an added `SKILL.md` and a retired one a deleted `SKILL.md`, so applying it adds or removes that skill's folder), a factory's changed `JsonField` (a number or choice included) is a hunk on its JSON file's path in `best.diff` and under its key in `best.values.json`, and a switch turned off (ex. `skill_maps` false) means leaving that entry out of the call's list. Apply them to the agent's `create_harness` or `createHarness` call (and its skill and JSON files), or for another framework to the calls `KNOBS` names, only when the user asks, and suggest evaluating the agent again after.

## Resuming a run

Resume only when the user explicitly asks; never on your own. A run can be resumed when it was killed (130, or no `run.exit`), stopped on a proposer error (3 with the `continue` line), or finished before its test check ran (step 8); any other failed run starts over as a new run. Skip steps 1 to 6: take the folder the user names (the skill's `F`, or the run folder `<RUN_DIR>`), else the newest resumable run of the experiment's `optimizations/` (or `<project>/optimization/skill/`, or an older run's `<project>/optimization/runs/<stamp>/` holding a `record/` folder), and confirm it with the user. `<RUN_DIR>` is the path in `$F/run_dir`, else the one folder under `$F/record` (a strands-dev workspace, or a run from before the skill wrote `run_dir`), else the folder step 7 would have found: `run.log`'s `run folder` line, then the folder under `<runs>` newer than `$F/run.started` whose `cli.json` `agent` is this run's; without one the run never started, so there is nothing to resume. Given a `<RUN_DIR>`, `F` is the skill folder whose `run_dir` names it; a run started without the skill has none, so write its logs to a new `<project>/optimization/skill/<stamp>/`. With `<project>` as in step 1, run:

```bash
cd <project> && (strands-evals optimize resume "<RUN_DIR>" --rich \
  [--max-rollouts N] [--max-iterations N] [--max-workers N] \
  [--reflection-max-tokens N] [--reflection-model-attempts N] [--reflection-max-retry-delay SECONDS] \
  > "$F/summary.txt" 2>> "$F/run.log"; echo $? > "$F/run.exit") &
```

These are the only settings that may change on resume (a larger `--max-rollouts` lets a skipped test check run); the `--reflection-*` ones only on a run without `--search`. Finished trials aren't run again. Follow it as in step 7 and report as in step 8.
