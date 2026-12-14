"""Imitation-learning components: behavior cloning, DAgger recovery and handoff data."""

from trackmaniarl.trackmania.imitation_learning.cloning.learner import BehaviorCloningLearner
from trackmaniarl.trackmania.imitation_learning.cloning.metrics import (
    BehaviorCloningValidationBatch,
)
from trackmaniarl.trackmania.imitation_learning.cloning.model import (
    BehaviorCloningPolicy,
    LidarBehaviorCloningModel,
    LidarBehaviorCloningModelFactory,
)
from trackmaniarl.trackmania.imitation_learning.data.laps import (
    augment_behavior_cloning_laps,
    class_weights,
    clone_state,
    collate_behavior_cloning,
    flatten_behavior_cloning_laps,
    horizontal_flip_observation,
    split_behavior_cloning_laps,
)
from trackmaniarl.trackmania.imitation_learning.data.loading import (
    LapLoadRequest,
    load_behavior_cloning_laps,
)
from trackmaniarl.trackmania.imitation_learning.data.types import (
    INTERVENTION_KEY,
    RECOVERY_DATASET_FORMAT,
    SAMPLE_WEIGHT_KEY,
    STATE_ERROR_KEY,
    STUDENT_ACTION_KEY,
    BehaviorCloningLap,
    RecoveryContract,
    RecoveryProvenance,
)
from trackmaniarl.trackmania.imitation_learning.recovery.dataset import (
    RecoveryLoadRequest,
    load_behavior_cloning_recovery,
    save_behavior_cloning_recovery,
)
from trackmaniarl.trackmania.imitation_learning.recovery.types import (
    RecoveryArrays,
    RecoveryMetadata,
    RecoverySaveRequest,
)

__all__ = [
    "INTERVENTION_KEY",
    "RECOVERY_DATASET_FORMAT",
    "SAMPLE_WEIGHT_KEY",
    "STATE_ERROR_KEY",
    "STUDENT_ACTION_KEY",
    "BehaviorCloningLap",
    "BehaviorCloningLearner",
    "BehaviorCloningPolicy",
    "BehaviorCloningValidationBatch",
    "LapLoadRequest",
    "LidarBehaviorCloningModel",
    "LidarBehaviorCloningModelFactory",
    "RecoveryArrays",
    "RecoveryContract",
    "RecoveryLoadRequest",
    "RecoveryMetadata",
    "RecoveryProvenance",
    "RecoverySaveRequest",
    "augment_behavior_cloning_laps",
    "class_weights",
    "clone_state",
    "collate_behavior_cloning",
    "flatten_behavior_cloning_laps",
    "horizontal_flip_observation",
    "load_behavior_cloning_laps",
    "load_behavior_cloning_recovery",
    "save_behavior_cloning_recovery",
    "split_behavior_cloning_laps",
]
