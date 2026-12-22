from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _Context,
)
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.distributed.protocol import (
    authenticate,
    run_fingerprint,
)


def test_authentication_requires_the_distributed_token() -> None:
    authenticate(cast(Any, _Context(f"Bearer {_DISTRIBUTED_TOKEN}")), _DISTRIBUTED_TOKEN)
    with pytest.raises(RuntimeError, match="UNAUTHENTICATED"):
        authenticate(cast(Any, _Context("Bearer wrong")), _DISTRIBUTED_TOKEN)


def test_reward_points_contents_are_part_of_run_identity(tmp_path: Path) -> None:
    reward_points = tmp_path / "reward.npz"
    reward_points.write_bytes(b"reward-route-v1")
    config = {
        "api_version": "2.0",
        "run_id": "reward-identity",
        "components": _fingerprint_components("trackmaniarl.core.runtime.components:SmokeLearner"),
        "evaluation": {
            "name": "map",
            "version": "1",
            "maps": [
                {
                    "id": "map",
                    "map_path": None,
                    "reward_points_path": reward_points.name,
                    "expected_map_uid": "uid",
                }
            ],
        },
    }
    spec = RunSpec.model_validate(config)
    before = run_fingerprint(spec, tmp_path)
    reward_points.write_bytes(b"reward-route-v2")
    assert run_fingerprint(spec, tmp_path) != before
    reward_points.unlink()
    with pytest.raises(FileNotFoundError):
        run_fingerprint(spec, tmp_path)


def _fingerprint_components(learner: str) -> dict[str, dict[str, Any]]:
    return {
        "learner": {"class_path": learner},
        "replay_store": {"class_path": "trackmaniarl.core.replay:InMemoryReplayStore"},
        "sampler": {"class_path": "trackmaniarl.core.replay:UniformSampler"},
        "feature_pipeline": {
            "class_path": "trackmaniarl.core.runtime.components:IdentityFeaturePipeline"
        },
    }
