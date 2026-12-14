"""Lazy catalogue of first-class RunSpec 2.0 learners."""

from __future__ import annotations

import importlib
from typing import Any, cast

_ALGORITHMS: dict[str, str] = {
    "discrete_value": "trackmaniarl.algorithms.value_based:DiscreteValueLearner",
    "proximal_policy_optimization": (
        "trackmaniarl.algorithms.ppo.learner:ProximalPolicyOptimization"
    ),
    "soft_actor_critic": "trackmaniarl.algorithms.sac.learner:SoftActorCritic",
    "randomized_ensemble_sac": ("trackmaniarl.algorithms.sac.redq:RandomizedEnsembleSAC"),
    "truncated_quantile_critic": ("trackmaniarl.algorithms.sac.tqc:TruncatedQuantileCritic"),
    "stable_discrete_soft_actor_critic": (
        "trackmaniarl.algorithms.discrete_sac.learner:StableDiscreteSoftActorCritic"
    ),
}


def algorithm_class(name: str) -> type[Any]:
    """Resolve one supported built-in algorithm without import-time side effects."""

    try:
        path = _ALGORITHMS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown built-in algorithm {name!r}: {sorted(_ALGORITHMS)}") from exc
    module_name, _, class_name = path.partition(":")
    return cast(type[Any], getattr(importlib.import_module(module_name), class_name))
