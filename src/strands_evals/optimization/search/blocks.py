"""Blocks (a proposer owning some variables), schedules (what each iteration does), and the search that holds them.

One module, so `Schedule.next`'s hints resolve without an import cycle.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from ...types.optimization import IterationRecord, Values
from ..declaration.space import ParamInfo, Space
from .proposer import Proposer
from .reflection import Reflection
from .tpe import TPE

logger = logging.getLogger(__name__)


class Block:
    """One proposer owns some variables; a top-level name expands to every key under it that its proposer can
    propose.

    Attributes:
        proposer: Proposes values for these variables.
        variables: The declared names or keys as given.
        name: The name given, else None: `Search.resolve` returns a copy named after the kind of keys it
            holds ("structure", "numbers", "text", "skills", else "block"), made unique among the search's blocks
            ("numbers 2"), and leaves this block unchanged. It keys `observe` events and the resume state,
            so it must be stable across resume: the same search over the same space always gets the same
            names.
    """

    proposer: Proposer
    variables: tuple[str, ...]
    name: str | None

    def __init__(self, proposer: Proposer, *variables: str, name: str | None = None):
        """Give `proposer` ownership of `variables`.

        Args:
            proposer: Proposes values for these variables.
            *variables: Declared names or flat keys.
            name: Stable block name; None lets `Search.resolve` name it after its kind.

        Raises:
            TypeError: `proposer` is not a `Proposer`, or a variable or `name` is not a string.
            ValueError: No variables, or an empty `name`.
        """
        if not isinstance(proposer, Proposer):
            raise TypeError(
                f"Block(proposer, *variables): the proposer comes first, as in Block(TPE(), 'temperature'); "
                f"got {proposer!r}"
            )
        if not variables:
            raise ValueError("a block needs at least one variable: a declared name or a flat key")
        not_names = [v for v in variables if not isinstance(v, str)]
        if not_names:
            raise TypeError(f"Block variables are declared names or flat keys (strings), not {not_names!r}")
        if name is not None and not isinstance(name, str):
            raise TypeError(f"Block(name=...) must be a string, not {name!r}")
        if name == "":
            raise ValueError("Block(name=...) must not be empty")
        self.proposer = proposer
        self.variables = tuple(variables)
        self.name = name

    def __repr__(self) -> str:
        """`Block(TPE(), 'temperature', name='numbers')`: the proposer's class, the variables, the name."""
        return f"Block({type(self.proposer).__name__}(), {', '.join(map(repr, self.variables))}, name={self.name!r})"


@dataclass(frozen=True)
class Step:
    """What the next iteration does; planned by the schedule, run by the optimizer.

    Attributes:
        blocks: Who proposes. With several blocks, candidate i merges patch i of every block.
        n_candidates: Candidates in the step: `proposals_per_iteration` (the full width), or fewer (a round's
            opener: 1; inside a `Nested` round, at most the room the round has left). The optimizer may ask
            each proposer for fewer still (`ProposalRequest.n`).
        parents: The step's pool, the candidates selection may choose from; None = every eligible candidate.
        round: The round path, outermost `Nested` first: `(2,)` = round 2 of the only `Nested`, `(2, 0)` =
            round 0 of the inner `Nested` within the outer's round 2. None outside any `Nested`.
        role: `opener` (a round's first step) or `inner` (every other step, including steps outside any
            `Nested`).
        observe_at_round_end: Blocks whose `observe` waits for the round's end (the opener's outer block).
    """

    blocks: tuple[Block, ...]
    n_candidates: int
    parents: tuple[str, ...] | None
    round: tuple[int, ...] | None
    role: Literal["opener", "inner"]
    observe_at_round_end: tuple[str, ...]


@dataclass(frozen=True)
class ScheduleContext:
    """What a schedule plans from. A dataclass (it holds the `Space`), never saved.

    Attributes:
        past: Completed iterations, oldest first; one per planned step, a step that saved nothing included.
        blocks: The resolved blocks, the default ones included.
        keys: Block name -> its expanded keys (from `Search.resolve`), so `Nested` can narrow to blocks
            with an active key under the opener's values (`Block.variables` holds names as declared).
        space: Narrows blocks to those active under an opener's values.
        values: Candidate id -> values, every saved candidate.
        eligible: Ids eligible now (a re-scored candidate can become eligible later).
        ranking: Eligible ids in ranking order (the incumbent first); inside a `Nested` round, only the
            round's own candidates. Never empty: the baseline is eligible (else the run stops at setup), an
            eligible candidate stays eligible, and a round holds its opener.
        run_ranking: Every eligible id in ranking order, inside a `Nested` round too; equal to `ranking`
            outside any round. A round orders its candidates by it, since its opener can repeat a candidate
            from an earlier round, which the enclosing round's `ranking` doesn't hold.
        proposals_per_iteration: A step's candidates (an opener's: 1).
        redraws: `Search.redraws`; `Nested` stops after `redraws + 1` rounds in a row measure nothing new.
    """

    past: Sequence[IterationRecord]
    blocks: Sequence[Block]
    keys: Mapping[str, Sequence[str]]
    space: Space
    values: Mapping[str, Values]
    eligible: frozenset[str]
    ranking: Sequence[str]
    run_ranking: Sequence[str]
    proposals_per_iteration: int
    redraws: int


class Schedule(ABC):
    """Plans each iteration from the run's history.

    `next` must be a pure function of its context (no state kept between calls), so a resumed run, given the
    same history, plans the same steps.

    Attributes:
        name: Stored in `run.json` with `config()`, compared on resume.
    """

    name: ClassVar[str]

    @abstractmethod
    def next(self, ctx: ScheduleContext) -> Step | None:
        """The next step; None means nothing is left to try (`stop_reason="exhausted"`), or, inside a
        `Nested` round, that the round is over.

        Should return None once its steps stop saving candidates (e.g. after a step, or a full cycle of steps,
        that saved none): a step that saves nothing spends no rollouts and, apart from a round's opener whose
        draws were all invalid, uses no `max_iterations` slot. A schedule of your own that keeps planning steps is
        treated as returning None (with a `UserWarning`) once the last `(ctx.redraws + 2) * len(ctx.blocks)` steps
        of `ctx.past` saved no candidate: at the top level the search stops with `exhausted`, inside a `Nested`
        round the round ends. `Joint`, `Alternate`, and `Nested` stop by their own rules and are never cut short
        when they are the search's schedule or a `Nested`'s inner schedule. Called from a schedule of your own
        they get its allowance: that is enough for a `Nested` over `Alternate()`, but a `Nested` inside a `Nested`
        can plan more such steps in a row, and is then cut short with the warning.
        """

    def config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments, stored in `run.json`; default `{}`."""
        return {}


class Joint(Schedule):
    """Every block, every iteration: candidate i of a step merges patch i of every block.

    Ends after a step that saved no candidate.
    """

    name: ClassVar[str] = "joint"

    def next(self, ctx: ScheduleContext) -> Step | None:
        """Every block of `ctx.blocks`, `ctx.proposals_per_iteration` candidates.

        None when there are no blocks (a round that narrowed them all out) or when the last step saved no
        candidate (every proposal invalid or a duplicate), since the next one would ask the same proposers
        the same question.
        """
        if not ctx.blocks or (ctx.past and not _saved(ctx.past[-1])):
            return None
        return Step(tuple(ctx.blocks), ctx.proposals_per_iteration, None, None, "inner", ())


class Alternate(Schedule):
    """One block per iteration, in block order, so each candidate changes one block. No arguments.

    Ends after a full cycle of steps (one per block) that saved no candidate.
    """

    name: ClassVar[str] = "alternate"

    def next(self, ctx: ScheduleContext) -> Step | None:
        """The next block in turn: block `len(ctx.past) % len(ctx.blocks)`.

        Steps that saved nothing still advance the turn, so one stuck block doesn't hold up the others.
        None when there are no blocks, or when the last `len(ctx.blocks)` steps (a full cycle, every block
        asked once) saved no candidate.
        """
        if not ctx.blocks or _misses(ctx.past) >= len(ctx.blocks):
            return None
        block = ctx.blocks[len(ctx.past) % len(ctx.blocks)]
        return Step((block,), ctx.proposals_per_iteration, None, None, "inner", ())


class Nested(Schedule):
    """Rounds over a structural block, with an inner schedule inside each round.

    Each round opens with one candidate that changes only `outer`, from the incumbent (`ctx.ranking[0]`);
    then inner steps (the inner schedule's blocks, narrowed to those with an active key in `ctx.keys` under
    the opener's values) whose parents are the round's own eligible candidates.
    A round holds `1 + inner_iterations * ctx.proposals_per_iteration` candidates: its opener uses 1, an
    inner `Nested`'s opener 1 when it proposed something other than a repeat (a repeat of a measured
    candidate costs only its own round), and a step that saved a candidate the `n_candidates` it was given
    (`IterationRecord.n_candidates`). A step's `n_candidates` is cut to the room left in every round around it, so the
    last one can be narrower, and the round ends when the room is used up; an inner step that saved nothing uses none,
    while an opener that saved nothing (every draw invalid) still uses its 1. An opener repeating a measured candidate
    opens the round on it at no cost. At the round's end the outer proposer observes the round's best candidate
    (`Observation.source_id` when it isn't the opener; the round's candidates in `round_candidate_ids` either way); an
    opener that isn't eligible is observed as None with outcome `ineligible`, and the round's inner steps are skipped,
    as they are when the opener saved nothing (every draw invalid). A round also ends when the inner schedule returns
    None. Rounds stop after `ctx.redraws + 1` in a row measure nothing new (an opener that saved nothing counts as one);
    then `next()` returns None. When `outer` is not among `ctx.blocks` (an enclosing round narrowed it out), the inner
    schedule runs alone. Nested inner schedules add one entry to `Step.round` per level.

    Attributes:
        outer: The outer block's name (for a `Block` given unnamed, the schedule `Search.resolve` returns
            holds the name it gave the block).
        inner: The schedule inside a round.
        inner_iterations: A round's room, in full steps after its opener.
    """

    name: ClassVar[str] = "nested"

    def __init__(self, outer: Block | str, inner: Schedule | None = None, *, inner_iterations: int = 4):
        """Configure the rounds.

        Args:
            outer: The structural block (or its name) each round opens on. An unnamed `Block` is named by
                `Search.resolve`, which reaches a `Nested` given as the schedule, in `within=`, or inside
                another `Nested`, but not one inside your own `Schedule` subclass: there, give the block
                `name=` (or pass the name).
            inner: The schedule inside a round; None means `Joint()`. (The default search's rounds run
                `Alternate()` instead: `Search(within=)`.)
            inner_iterations: A round's room, in full steps after its opener: the round holds
                `1 + inner_iterations * proposals_per_iteration` candidates.

        Raises:
            TypeError: `outer` is not a `Block` or a block name, `inner` is not a `Schedule`, or
                `inner_iterations` is not an int.
            ValueError: `outer` is an empty name, or `inner_iterations` is negative.
        """
        if not isinstance(outer, (Block, str)):
            raise TypeError(f"Nested(outer=...) takes a Block or a block name, not {outer!r}")
        if outer == "":
            raise ValueError("Nested(outer=...) must not be an empty name")
        if inner is not None and not isinstance(inner, Schedule):
            raise TypeError(f"Nested(inner=...) takes a Schedule, not {inner!r}")
        if not isinstance(inner_iterations, int) or isinstance(inner_iterations, bool):
            raise TypeError(f"Nested(inner_iterations=...) must be an int, not {inner_iterations!r}")
        if inner_iterations < 0:
            raise ValueError(f"Nested(inner_iterations=...) must be >= 0, not {inner_iterations}")
        self._outer = outer
        self.inner = inner if inner is not None else Joint()
        self.inner_iterations = inner_iterations

    @property
    def outer(self) -> str:
        """The outer block's name."""
        name = self._outer if isinstance(self._outer, str) else self._outer.name
        if name is None:
            raise ValueError("Nested's outer block has no name; use the schedule Search.resolve returns")
        return name

    def next(self, ctx: ScheduleContext) -> Step | None:
        """The current round's next step, or the next round's opener, rebuilt from `ctx.past`.

        1. `outer` not among `ctx.blocks`: hand the whole context to the inner schedule.
        2. Group `ctx.past` by the first entry of each record's round path; the highest is the current
           round, and its first record is its opener. No rounds yet: open round 0.
        3. The opener's candidate is its last proposal that isn't `invalid` (a duplicate opens the round
           on the measured candidate). When it is eligible and the round has room left (`_room_left`),
           ask the inner schedule for a step on the round's own context (`_round_context`) and return it
           with its `n_candidates` cut to the room left, this round's index prepended to its path and, when it names
           no parents, the round's ranking as its parents.
        4. Otherwise the round is over: count the rounds, newest first, that saved nothing (an opener
           that opened on a duplicate or saved nothing counts as nothing new). More than `ctx.redraws`
           of them in a row: None. Else open the next round.

        Raises:
            ValueError: A round whose first record isn't its opener (a record out of order), or an empty
                `ctx.ranking` when a round opens.
        """
        blocks = {block.name: block for block in ctx.blocks}
        if self.outer not in blocks:
            return _plan(self.inner, ctx)
        rounds: dict[int, list[IterationRecord]] = {}
        for record in ctx.past:
            if record.round:
                rounds.setdefault(record.round[0], []).append(record)
        if not rounds:
            return self._opener(ctx, 0, blocks[self.outer])
        current = max(rounds)
        records = rounds[current]
        opener = records[0]
        if opener.role != "opener" or opener.round != (current,):
            raise ValueError(f"round {current} of Nested({self.outer!r}) has no opener as its first iteration")
        opener_id = next((p.candidate_id for p in reversed(opener.proposals) if p.outcome != "invalid"), None)
        if opener_id is not None and opener_id in ctx.eligible:
            room = self._room_left(ctx, records)
            if room > 0:
                sub = self._round_context(ctx, records, opener_id)
                step = _plan(self.inner, sub)
                if step is not None:
                    return dataclasses.replace(
                        step,
                        n_candidates=min(step.n_candidates, room),
                        parents=step.parents if step.parents is not None else tuple(sub.ranking),
                        round=(current, *(step.round or ())),
                    )
        empty = 0
        for r in sorted(rounds, reverse=True):
            if any(_saved(record) for record in rounds[r]):
                break
            empty += 1
        if empty > ctx.redraws:
            return None
        return self._opener(ctx, current + 1, blocks[self.outer])

    def config(self) -> dict[str, Any]:
        """The outer block's name, the inner schedule's name and config, and `inner_iterations`."""
        return {
            "outer": self.outer,
            "inner": {"name": self.inner.name, "config": self.inner.config()},
            "inner_iterations": self.inner_iterations,
        }

    def _room_left(self, ctx: ScheduleContext, records: Sequence[IterationRecord]) -> int:
        """Candidates the round can still make: `1 + inner_iterations * proposals_per_iteration`, less 1 for
        its own opener (whatever it proposed), 1 for each inner `Nested`'s opener that proposed something other
        than a repeat (a repeated opener opens its round on the measured candidate and costs only that round),
        and, for each step that saved a candidate, the `n_candidates` it was given
        (`IterationRecord.n_candidates`: a round deeper in may have cut it below what this round had room
        for)."""
        room = self.inner_iterations * ctx.proposals_per_iteration  # after the round's own opener
        for record in records[1:]:
            if record.role == "opener":
                room -= record.n_candidates if record.proposals and record.proposals[-1].outcome != "duplicate" else 0
            elif _saved(record):
                room -= record.n_candidates
        return room

    def _opener(self, ctx: ScheduleContext, round_index: int, outer: Block) -> Step:
        """Round `round_index`'s opener: one candidate from the incumbent (`ctx.ranking[0]`) changing only
        `outer`, whose `observe` waits for the round's end."""
        if not ctx.ranking:
            raise ValueError(
                f"Nested({self.outer!r}) can't open a round: no eligible candidate to open it from (the baseline "
                f"must be eligible before the search starts)"
            )
        return Step((outer,), 1, (ctx.ranking[0],), (round_index,), "opener", (self.outer,))

    def _round_context(
        self, ctx: ScheduleContext, records: Sequence[IterationRecord], opener_id: str
    ) -> ScheduleContext:
        """The inner schedule's view of the round: its own steps, the blocks active under the opener, and
        the round's eligible candidates (the opener among them, since only an eligible opener gets here),
        ordered by `ctx.run_ranking`: an opener that repeats a candidate from an earlier round belongs to this
        round only, so the enclosing round's `ctx.ranking` doesn't hold it."""
        opened = ctx.values[opener_id]
        blocks = [
            block
            for block in ctx.blocks
            if block.name != self.outer and any(ctx.space.is_active(key, opened) for key in ctx.keys[_name(block)])
        ]
        ids = {opener_id} | {
            p.candidate_id
            for record in records[1:]
            for p in record.proposals
            if p.candidate_id is not None and p.outcome not in ("invalid", "duplicate")
        }
        ranking = [i for i in ctx.run_ranking if i in ids]
        past = [record.model_copy(update={"round": (record.round or ())[1:] or None}) for record in records[1:]]
        return dataclasses.replace(ctx, past=past, blocks=blocks, ranking=ranking)


class Search:
    """Which proposer changes which variables, and the schedule the blocks propose in.

    Not to be confused with `Selection`, which picks the parent each iteration.

    Attributes:
        blocks: The user's blocks, in order.
        schedule: Plans each iteration; None means the default schedule (one `Nested` per structural block
            around `within`, or `Joint()` with no structural block).
        within: The default schedule's inner schedule; None means `Alternate()`. Unused when the default
            has nothing to nest (no structural block, or one structural block and nothing else): then it is
            `Joint()`.
        redraws: Caps re-asks per block per iteration after a duplicate (of an eligible candidate, or an
            ineligible one a re-score can't change), an invalid patch, a patch touching keys outside its block, or no
            patches at all. A round's opener is never re-asked on a duplicate: the round opens on that candidate.
    """

    blocks: tuple[Block, ...]
    schedule: Schedule | None
    within: Schedule | None
    redraws: int

    def __init__(
        self,
        blocks: Sequence[Block] = (),
        *,
        schedule: Schedule | None = None,
        within: Schedule | None = None,
        redraws: int = 3,
    ):
        """Two blocks given the same name, or the same proposer instance, raise `ValueError`; unnamed blocks
        are named by `resolve`.

        Args:
            blocks: The user's blocks, in order.
            schedule: Plans each iteration; None means the default schedule.
            within: What the default schedule runs inside its rounds, e.g. `Joint()` to change every
                block on every inner step; None means `Alternate()`. Unused when the default has nothing to
                nest (no structural block, or one structural block and nothing else): then it is `Joint()`.
            redraws: Re-asks per block per iteration after an unusable proposal.

        Raises:
            TypeError: A block is not a `Block`, `schedule` or `within` is not a `Schedule`, or `redraws`
                is not an int.
            ValueError: Two named blocks share a name, two blocks share a proposer instance (a block listed
                twice included), `redraws` is negative, or both `schedule` and
                `within` are given (`within` shapes only the default schedule).
        """
        blocks = tuple(blocks)
        not_blocks = [b for b in blocks if not isinstance(b, Block)]
        if not_blocks:
            raise TypeError(f"Search(blocks=...) takes Block objects, not {not_blocks!r}")
        seen: set[str] = set()
        for block in blocks:
            if block.name is None:
                continue
            if block.name in seen:
                raise ValueError(f"two blocks are named {block.name!r}; give one of them Block(..., name=...)")
            seen.add(block.name)
        by_proposer: dict[int, Block] = {}
        for block in blocks:
            other = by_proposer.get(id(block.proposer))
            if other is not None:
                raise ValueError(
                    f"{other!r} and {block!r} share one proposer; a proposer keeps its block's history, so give "
                    f"each block its own (e.g. {type(block.proposer).__name__}() in each)"
                )
            by_proposer[id(block.proposer)] = block
        if schedule is not None and not isinstance(schedule, Schedule):
            raise TypeError(f"Search(schedule=...) takes a Schedule, not {schedule!r}")
        if within is not None and not isinstance(within, Schedule):
            raise TypeError(f"Search(within=...) takes a Schedule, not {within!r}")
        if schedule is not None and within is not None:
            raise ValueError(
                "Search(within=...) shapes only the default schedule; with schedule=... given, put the inner "
                "schedule inside it"
            )
        if not isinstance(redraws, int) or isinstance(redraws, bool):
            raise TypeError(f"Search(redraws=...) must be an int, not {redraws!r}")
        if redraws < 0:
            raise ValueError(f"Search(redraws=...) must be >= 0, not {redraws}")
        self.blocks = blocks
        self.schedule = schedule
        self.within = within
        self.redraws = redraws

    def resolve(self, space: Space) -> tuple[list[tuple[Block, list[str]]], Schedule]:
        """Each block with its expanded keys, and the schedule to run them with.

        A variable that is a declared name expands to every key under it that the block's proposer can
        propose; the others are left to other blocks or their kind's default block, so
        `Block(Thompson(), "manager")` takes the choice and leaves `manager.window.window_size` to "numbers",
        and a block whose proposer proposes numbers but not choices takes `manager.window.window_size` and
        leaves the choice to "structure". A variable that isn't a declared name must be a flat key. A
        variable names a key directly when it is that key and reaches no other: a key under a declared name,
        such as `manager.window.window_size`, or a declared name whose only key is itself, such as
        `temperature`. A key named directly goes to that block even when another block's declared name
        reaches it, so `Block(TPE(), "manager")` next to `Block(TPE(), "manager.window.window_size")` gives
        the first block the rest of `manager`.
        Keys in no block go to their kind's default block, key by key: text keys ->
        `Reflection()` ("text"); a `choice()`'s selector key -> `TPE(n_startup_trials=2)` ("structure");
        `int`, `float`, and `one_of` keys, those under a choice's alternatives included -> `TPE()`
        ("numbers"). So `manager` goes to "structure" and `manager.window.window_size` to "numbers". A
        choice key with one option (a bare `component()`) goes to no block, since nothing can change it.
        A `DynamicSkillLibrary` key has no default block: put it in a `Block` of your own.
        Default blocks are appended after the user's blocks, in the order their first key is declared, so
        `Search()` is the default search. `Thompson` is never a default block.

        Every block gets a name: an unnamed one is named after the kind of keys it holds ("structure" for
        `choice()` selectors only, "numbers" for `int` / `float` / `one_of` only, "text" for text only,
        "skills" for dynamic skill libraries only, else "block"); the default blocks after their kind. A
        name already taken gets the next free number ("numbers 2", "numbers 3"), your named blocks first,
        then your unnamed ones in order, then the defaults. The returned blocks are copies holding the
        names (sharing your proposers); your blocks and schedule are not changed, so the same search
        resolves the same way every time.

        The schedule is `self.schedule`, else the default built over every resolved block, defaults
        included: one `Nested` per structural block (one holding a choice key with 2+ options), outermost
        first (a block whose keys exist only under another block's choice comes after it), around
        `self.within` (default `Alternate()`); when every block is structural, the innermost isn't nested;
        `Joint()` when there is no structural block. Each `Nested` in it is copied with its outer block's
        resolved name, and the schedule is checked either way.

        Raises:
            ValueError: A variable that is neither a declared name nor a key; a key two blocks name the
                same way (both directly, or both through a declared name); a block left with no key (or
                whose declared names reach only keys its proposer can't propose); a key named directly whose
                kind the block's proposer can't propose (not in `proposer.kinds`, e.g. a text key given to
                `TPE`, or `effort` in `Block(Reflection(), "prompt", "effort")`), naming the key and the
                block; or a `Nested` (given, or in `within`) whose outer block is an unnamed `Block` not in
                this search, is outside its scope, or has keys that exist only under a choice in one of its
                inner blocks; or, for the default schedule, structural blocks whose choices depend on each
                other in a cycle; or a `DynamicSkillLibrary` key in no block.
        """
        params = space.params()
        order = {info.key: i for i, info in enumerate(params)}
        by_name: dict[str, list[str]] = {}
        for info in params:
            by_name.setdefault(info.name, []).append(info.key)
        label = [block.name or f"block {i + 1}" for i, block in enumerate(self.blocks)]
        claims: dict[str, tuple[int, bool]] = {}  # key -> (block index, named directly)
        skipped: dict[int, list[str]] = {}  # block index -> keys its declared names reach that it can't propose
        for i, block in enumerate(self.blocks):
            for variable in block.variables:
                expanded = by_name.get(variable) or ([variable] if variable in order else None)
                if expanded is None:
                    raise ValueError(
                        f"{label[i]!r} names {variable!r}, which is neither a declared name nor a key; "
                        f"declared names: {sorted(by_name)}"
                    )
                # A name that reaches several keys names none of them directly, a choice's own key included.
                direct = expanded == [variable]
                for key in expanded:
                    if not direct and space.param(key).kind not in block.proposer.kinds:
                        skipped.setdefault(i, []).append(key)  # left to another block or its kind's default
                        continue
                    held = claims.get(key)
                    if held is None or (direct and not held[1]):
                        claims[key] = (i, direct)
                    elif held[0] != i and held[1] == direct:
                        raise ValueError(f"{key} is in blocks {label[held[0]]!r} and {label[i]!r}; give it one block")
        taken = {block.name for block in self.blocks if block.name is not None}

        def unique(base: str) -> str:
            name, n = base, 2
            while name in taken:
                name, n = f"{base} {n}", n + 1
            taken.add(name)
            return name

        resolved: list[tuple[Block, list[str]]] = []
        names: dict[int, str] = {}  # id of the user's block -> its resolved name
        for i, block in enumerate(self.blocks):
            ordered = [info.key for info in params if claims.get(info.key, (None,))[0] == i]
            if not ordered and i in skipped:
                raise ValueError(
                    f"{label[i]!r} holds no variable {type(block.proposer).__name__} can propose "
                    f"({', '.join(f'{k} ({space.param(k).kind})' for k in skipped[i])}); put them in another block"
                )
            if not ordered:
                raise ValueError(f"{label[i]!r} holds no variable of its own (other blocks name all of them)")
            for key in ordered:
                kind = space.param(key).kind
                if kind not in block.proposer.kinds:
                    raise ValueError(
                        f"{label[i]!r} holds {key} ({kind}), which {type(block.proposer).__name__} can't "
                        f"propose; put it in another block"
                    )
            name = block.name
            if name is None:
                kinds = {space.param(key).kind for key in ordered}
                name = unique(next((g for g, ks in _GROUPS.items() if kinds <= ks), "block"))
            if i in skipped:
                logger.info(
                    "block=<%s>, proposer=<%s>, keys=<%s> | left to another block or their kind's default block",
                    name,
                    type(block.proposer).__name__,
                    skipped[i],
                )
            names[id(block)] = name
            resolved.append((Block(block.proposer, *block.variables, name=name), ordered))
        owner = {key for _, keys in resolved for key in keys}
        defaults: dict[str, list[str]] = {}
        for info in params:
            if info.key in owner:
                continue
            if info.kind == "skills":
                raise ValueError(
                    f"{info.key} is a DynamicSkillLibrary, which no default block proposes; put it in a "
                    "Block whose proposer's kinds include 'skills'"
                )
            if info.kind == "text":
                defaults.setdefault("text", []).append(info.key)
            elif info.kind == "choice":
                if _is_structural(info):
                    defaults.setdefault("structure", []).append(info.key)
            else:
                defaults.setdefault("numbers", []).append(info.key)
        for group, keys in defaults.items():
            proposer: Proposer = (
                Reflection() if group == "text" else TPE(n_startup_trials=2) if group == "structure" else TPE()
            )
            name = unique(group)
            logger.info(
                "block=<%s>, proposer=<%s>, keys=<%s> | added a default block", name, type(proposer).__name__, keys
            )
            resolved.append((Block(proposer, *keys, name=name), keys))
        block_of = {key: _name(block) for block, keys in resolved for key in keys}
        keys_of = {_name(block): keys for block, keys in resolved}
        if self.schedule is None:
            schedule = _default_schedule(
                resolved, space, block_of, None if self.within is None else _with_names(self.within, names)
            )
        else:
            schedule = _with_names(self.schedule, names)
        _check(schedule, [_name(block) for block, _ in resolved], keys_of, space, block_of)
        return resolved, schedule


_GROUPS: dict[str, frozenset[str]] = {
    "structure": frozenset({"choice"}),
    "numbers": frozenset({"int", "float", "one_of"}),
    "text": frozenset({"text"}),
    "skills": frozenset({"skills"}),
}  # the kinds of keys a block may hold to be named after its group


def _name(block: Block) -> str:
    """A resolved block's name (`Search.resolve` names every block)."""
    if block.name is None:
        raise ValueError(f"{block!r} has no name; Search.resolve names it")
    return block.name


def _with_names(schedule: Schedule, names: Mapping[int, str]) -> Schedule:
    """A copy of `schedule` in which every `Nested` names its outer block, a user's `Block` by the name
    `Search.resolve` gave it (`names`: id of the block -> name); a schedule other than `Nested` as is."""
    if not isinstance(schedule, Nested):
        return schedule
    outer = schedule._outer
    if isinstance(outer, Block):
        name = names.get(id(outer), outer.name)
        if name is None:
            raise ValueError(f"Nested(outer={outer!r}): that block is not in this Search; add it or name it")
        outer = name
    inner = _with_names(schedule.inner, names)
    return Nested(outer, inner, inner_iterations=schedule.inner_iterations)


def _saved(record: IterationRecord) -> bool:
    """Whether a step saved a new candidate (a duplicate or an invalid patch saves none).

    An `ineligible` candidate counts: it is new and spent rollouts, so the budget bounds a run of them, and
    an outage that makes every candidate ineligible doesn't end the search as "exhausted".
    """
    return any(p.outcome not in ("invalid", "duplicate") for p in record.proposals)


def _misses(past: Sequence[IterationRecord]) -> int:
    """How many of the latest records, in a row, saved no candidate."""
    misses = 0
    for record in reversed(past):
        if _saved(record):
            break
        misses += 1
    return misses


def _plan(schedule: Schedule, ctx: ScheduleContext) -> Step | None:
    """`schedule.next(ctx)`, or None for a schedule of your own once the last
    `(ctx.redraws + 2) * len(ctx.blocks)` steps of `ctx.past` saved no candidate (`Schedule.next`).

    `Joint`, `Alternate`, and `Nested` are planned as they are: their own rules end every run of steps that save
    nothing. The allowance exceeds the longest such run of a `Nested` over `Alternate()` on as many blocks,
    `(redraws + 2) * blocks - 1`, so a schedule that hands its context to one is not cut short. It does not cover
    a `Nested` inside a `Nested`, whose runs can be longer (44 steps against an allowance of 15 at `redraws=3` on
    three blocks): a schedule of your own that hands its context to one stops at the allowance, with the warning.
    """
    step = schedule.next(ctx)
    if step is None or type(schedule) in (Joint, Alternate, Nested):
        return step
    limit = (ctx.redraws + 2) * max(1, len(ctx.blocks))
    if _misses(ctx.past) < limit:
        return step
    warnings.warn(
        f"{type(schedule).__name__}.next planned another step after {limit} steps in a row saved no candidate; "
        f"it is treated as None, which ends the search or the Nested round it runs in (see Schedule.next)",
        UserWarning,
        stacklevel=2,
    )
    return None


def _is_structural(info: ParamInfo) -> bool:
    """Whether a key is a `choice()` selector with 2+ options; a block holding one is structural."""
    return info.kind == "choice" and len(info.options or ()) >= 2


def _selectors(space: Space, key: str) -> list[str]:
    """The choice keys with 2+ options `key` exists under, innermost first (a one-option choice, a bare
    `component()`, is always active, so nothing depends on it)."""
    out = []
    condition = space.param(key).active_when
    while condition is not None:
        if _is_structural(space.param(condition[0])):
            out.append(condition[0])
        condition = space.param(condition[0]).active_when
    return out


def _default_schedule(
    resolved: Sequence[tuple[Block, list[str]]],
    space: Space,
    block_of: Mapping[str, str],
    within: Schedule | None,
) -> Schedule:
    """The schedule `Search.resolve` builds when none is given.

    The structural blocks are ordered outermost first: a block whose keys exist only under another
    block's choice comes after that block (a cycle raises `ValueError`). Each becomes a `Nested` level
    around `within` (default `Alternate()`). When every block is structural, the innermost one is the
    inner schedule's only block instead of a level. With no level left, `Joint()`.
    """
    structural = [(block, keys) for block, keys in resolved if any(_is_structural(space.param(key)) for key in keys)]
    after = {
        block.name: {block_of[s] for key in keys for s in _selectors(space, key) if s in block_of} - {block.name}
        for block, keys in structural
    }
    levels: list[Block] = []
    while len(levels) < len(structural):
        placed = {block.name for block in levels}
        ready = [block for block, _ in structural if block.name not in placed and after[block.name] <= placed]
        if not ready:
            raise ValueError(f"the structural blocks' choices depend on each other in a cycle: {after}")
        levels.append(ready[0])
    if len(structural) == len(resolved):
        levels = levels[:-1]
    schedule: Schedule = (within if within is not None else Alternate()) if levels else Joint()
    for block in reversed(levels):
        schedule = Nested(block, schedule)
    return schedule


def _check(
    schedule: Schedule,
    scope: Sequence[str],
    keys_of: Mapping[str, Sequence[str]],
    space: Space,
    block_of: Mapping[str, str],
) -> None:
    """Raise when a given `Nested` can't run over the blocks in its scope."""
    if not isinstance(schedule, Nested):
        return
    if schedule.outer not in scope:
        raise ValueError(f"Nested(outer={schedule.outer!r}): no such block in its scope; the blocks are {list(scope)}")
    inner = [name for name in scope if name != schedule.outer]
    for key in keys_of[schedule.outer]:
        for selector in _selectors(space, key):
            if block_of.get(selector) in inner:
                raise ValueError(
                    f"Nested(outer={schedule.outer!r}): {key} exists only for some values of {selector}, which is in "
                    f"the inner block {block_of[selector]!r}; search {block_of[selector]!r} in an enclosing round"
                )
    _check(schedule.inner, inner, keys_of, space, block_of)
