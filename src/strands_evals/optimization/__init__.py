"""Eval-driven optimization of agent prompts, components, and numeric knobs.

Needs the optional `optimization` extra (numpy, scipy, optuna): importing this package without it raises `ImportError`
with the install command. Production code that shouldn't need the extra can leave its agent factory undecorated
and mount it from the eval script with `tunable(fn, inject={...})`.
"""

try:
    import numpy  # noqa: F401  # optional extra: optimization
    import optuna  # noqa: F401  # optional extra: optimization
    import scipy  # noqa: F401  # optional extra: optimization
except ImportError as error:
    raise ImportError(
        "strands_evals.optimization needs the optional dependencies; install them with "
        "pip install 'strands-agents-evals[optimization]'"
    ) from error

from ..types.optimization import (
    AttemptRecord,
    CandidateScores,
    CandidateSummary,
    CaseSplit,
    Estimate,
    Evidence,
    IterationRecord,
    LabelOutcome,
    Measured,
    Observation,
    ObservationOutcome,
    PairedComparison,
    Patch,
    PickOutcome,
    ProposalOutcome,
    Range,
    SplitName,
    StopReason,
    TestReport,
    TrialRecord,
    TrialStatus,
    Usage,
    ValidationReport,
    Value,
    Values,
)
from .candidate import Candidate
from .declaration.files import DynamicSkillLibrary, FileText, JsonField, SkillLibrary
from .declaration.markers import Choice, Component, Float, Int, JsonChoice, OneOf, TextValue, choice, component
from .declaration.space import FileSource, Marker, ParamInfo, ParamKind, Space
from .declaration.tools import ToolDescriptions, tool_descriptions
from .declaration.tunable import BuildContext, TunableFactory, tunable
from .end_phase import FinalPick
from .execution.rollout import EnvironmentFn, RolloutFn, TaskFn
from .execution.status import InfrastructureError
from .optimizer import Optimizer, ProposerError
from .result import (
    AgentSpend,
    CandidateView,
    Grain,
    OptimizationResult,
    PolicyCounts,
    PolicySummary,
    RunCost,
    Spend,
)
from .score_model.bayesbench import BayesBenchModel
from .score_model.design import design
from .score_model.effects import effects
from .score_model.protocols import Fit, FitData, MetricModel, ScoreModel
from .score_model.ranking import Assessment, LowerBound, Mean, PickRule, p_met
from .scoring.metrics import Derived, MetricRegistry
from .scoring.objectives import (
    AtLeast,
    AtMost,
    Constraint,
    Criteria,
    Maximize,
    MetricTarget,
    Minimize,
    Objective,
    Pareto,
    WeightedSum,
)
from .scoring.policy import Policy, compliant
from .search.blocks import Alternate, Block, Joint, Nested, Schedule, ScheduleContext, Search, Step
from .search.proposer import ProposalRequest, Proposer
from .search.reflection import Reflection
from .search.thompson import Thompson
from .search.tpe import TPE
from .selection.base import Selection, SelectionContext
from .selection.top_ranked import TopRanked
from .setup.budget import Budget
from .setup.splits import Split

__all__ = [
    "AgentSpend",
    "Alternate",
    "Assessment",
    "AtLeast",
    "AtMost",
    "AttemptRecord",
    "BayesBenchModel",
    "Block",
    "Budget",
    "BuildContext",
    "Candidate",
    "CandidateScores",
    "CandidateSummary",
    "CandidateView",
    "CaseSplit",
    "Choice",
    "Component",
    "Constraint",
    "Criteria",
    "Derived",
    "DynamicSkillLibrary",
    "EnvironmentFn",
    "Estimate",
    "Evidence",
    "FileSource",
    "FileText",
    "FinalPick",
    "Fit",
    "FitData",
    "Float",
    "Grain",
    "InfrastructureError",
    "Int",
    "IterationRecord",
    "Joint",
    "JsonChoice",
    "JsonField",
    "LabelOutcome",
    "LowerBound",
    "Marker",
    "Maximize",
    "Mean",
    "Measured",
    "MetricModel",
    "MetricRegistry",
    "MetricTarget",
    "Minimize",
    "Nested",
    "Objective",
    "Observation",
    "ObservationOutcome",
    "OneOf",
    "OptimizationResult",
    "Optimizer",
    "PairedComparison",
    "ParamInfo",
    "ParamKind",
    "Pareto",
    "Patch",
    "PickOutcome",
    "PickRule",
    "Policy",
    "PolicyCounts",
    "PolicySummary",
    "ProposalOutcome",
    "ProposalRequest",
    "Proposer",
    "ProposerError",
    "Range",
    "Reflection",
    "RolloutFn",
    "RunCost",
    "Schedule",
    "ScheduleContext",
    "ScoreModel",
    "Search",
    "Selection",
    "SelectionContext",
    "SkillLibrary",
    "Space",
    "Spend",
    "Split",
    "SplitName",
    "Step",
    "StopReason",
    "TPE",
    "TaskFn",
    "TestReport",
    "TextValue",
    "Thompson",
    "ToolDescriptions",
    "TopRanked",
    "TrialRecord",
    "TrialStatus",
    "TunableFactory",
    "Usage",
    "ValidationReport",
    "Value",
    "Values",
    "WeightedSum",
    "choice",
    "compliant",
    "component",
    "design",
    "effects",
    "p_met",
    "tool_descriptions",
    "tunable",
]
