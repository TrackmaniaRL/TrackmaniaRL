"""First-class RunSpec 2.0 off-policy and on-policy learners."""

from trackmaniarl.algorithms.common.execution import ResolvedTorchExecution, TorchExecutionConfig
from trackmaniarl.algorithms.common.optimization import AdaptiveGradientClipper, GradientClipStats
from trackmaniarl.algorithms.discrete_sac.learner import StableDiscreteSoftActorCritic
from trackmaniarl.algorithms.ppo.learner import ProximalPolicyOptimization
from trackmaniarl.algorithms.sac.learner import SoftActorCritic
from trackmaniarl.algorithms.sac.redq import RandomizedEnsembleSAC
from trackmaniarl.algorithms.sac.tqc import TruncatedQuantileCritic
from trackmaniarl.algorithms.value_based import DiscreteValueLearner

__all__ = [
    "AdaptiveGradientClipper",
    "DiscreteValueLearner",
    "GradientClipStats",
    "ProximalPolicyOptimization",
    "RandomizedEnsembleSAC",
    "ResolvedTorchExecution",
    "SoftActorCritic",
    "StableDiscreteSoftActorCritic",
    "TorchExecutionConfig",
    "TruncatedQuantileCritic",
]
