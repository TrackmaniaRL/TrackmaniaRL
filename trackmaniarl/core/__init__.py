"""Stable contracts and local training runtime for RunSpec 2.0."""

from typing import Any

from trackmaniarl.core.config.spec import EvaluationMapSpec, EvaluationSuiteSpec, RunSpec
from trackmaniarl.core.contracts import (
    ActionSelectionRequest,
    BehaviorPolicy,
    CheckpointCodec,
    EnvironmentFactory,
    EpisodePaceReplayStore,
    Evaluator,
    EvaluatorRuntimeRequest,
    ExploratoryPolicy,
    FeaturePipeline,
    Learner,
    ModelContract,
    ModelFactory,
    ObservationCollator,
    OfflineSupervisedLearner,
    Policy,
    PolicyMode,
    ReplayStore,
    ReplicablePolicy,
    RunLogger,
    Sampler,
)
from trackmaniarl.core.data import (
    BatchRequest,
    EpisodeArtifact,
    PriorityUpdate,
    TrainingBatch,
    Trajectory,
    Transition,
    TransitionId,
)
from trackmaniarl.core.replay import (
    DemoMixSampler,
    InMemoryReplayStore,
    OnPolicySequenceSampler,
    PrioritizedSampler,
    SequenceSampler,
    UniformSampler,
)

__all__ = [
    "ActionSelectionRequest",
    "BatchRequest",
    "BehaviorPolicy",
    "CheckpointCodec",
    "DemoMixSampler",
    "EnvironmentFactory",
    "EpisodeArtifact",
    "EpisodePaceReplayStore",
    "EvaluationMapSpec",
    "EvaluationSuiteSpec",
    "Evaluator",
    "EvaluatorRuntimeRequest",
    "ExploratoryPolicy",
    "FeaturePipeline",
    "InMemoryReplayStore",
    "Learner",
    "ModelContract",
    "ModelFactory",
    "ObservationCollator",
    "OfflineSupervisedLearner",
    "OnPolicySequenceSampler",
    "Policy",
    "PolicyMode",
    "PrioritizedSampler",
    "PriorityUpdate",
    "ReplayStore",
    "ReplicablePolicy",
    "ResolvedRun",
    "RunLogger",
    "RunSpec",
    "Sampler",
    "SequenceSampler",
    "Trainer",
    "TrainingBatch",
    "TrainingResult",
    "Trajectory",
    "Transition",
    "TransitionId",
    "UniformSampler",
    "resolve_run",
    "validate_resolved_run",
]


def __getattr__(name: str) -> Any:
    """Load orchestration classes lazily to keep contract imports side-effect free."""

    if name in {"ResolvedRun", "resolve_run", "validate_resolved_run"}:
        from trackmaniarl.core.runtime import resolution

        return getattr(resolution, name)
    if name == "TrainingResult":
        from trackmaniarl.core.training.support import TrainingResult

        return TrainingResult
    if name == "Trainer":
        from trackmaniarl.core.training.trainer import Trainer

        return Trainer
    raise AttributeError(name)
