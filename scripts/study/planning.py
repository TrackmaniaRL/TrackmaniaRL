"""Build a training configuration for each map, policy variant and seed."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from scripts.study.manifest import (
    MapAsset,
    _preflight,
    load_manifest,
    write_json,
)
from trackmaniarl.core.config.fingerprint import run_fingerprint
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.evaluation.artifacts import evaluation_protocol_fingerprint
from trackmaniarl.trackmania.environment.config import TrackmaniaEnvironmentConfig

_FACTORIES = {
    "trackmaniarl.trackmania.environment:OpenPlanetEnvironmentFactory",
    "trackmaniarl.trackmania.vision.environment:VisionEnvironmentFactory",
}


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    config: str


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1"]
    scenario: Literal["per-map", "multi-map", "zero-shot", "fine-tune"]
    training_seeds: list[StrictInt] = Field(min_length=1)
    evaluation_trials_per_checkpoint: StrictInt = Field(gt=0)
    steps_per_training_run: StrictInt = Field(ge=0)
    timeout_s: float = Field(gt=0, strict=True, allow_inf_nan=False)
    checkpoint_rule: str = Field(min_length=1)
    variants: list[Variant] = Field(min_length=1)
    required_splits: dict[Literal["development", "train", "validation", "test"], StrictInt]
    runtime_gate: str


def _bind_features(value: Any, item: MapAsset, reward: str) -> None:
    """Replace lidar routes and reject assets that the manifest cannot rebind."""
    if isinstance(value, list):
        for part in value:
            _bind_features(part, item, reward)
    if not isinstance(value, dict):
        return
    if "geometry_path" in value:
        if item.reward_kind != "geometry":
            raise ValueError("the feature pipeline requires a geometry asset for this map")
        value.update(geometry_path=reward, expected_map_uid=item.uid)
    for name, part in value.items():
        if name == "expected_map_uid":
            value[name] = item.uid
        elif part is not None and name in {
            "pace_reference_path",
            "reward_points_path",
            "map_path",
            "training_map_path",
        }:
            raise ValueError(f"the per-map manifest cannot bind {name}")
        else:
            _bind_features(part, item, reward)


def _bind_map(base: RunSpec, item: MapAsset, root: Path) -> dict[str, Any]:
    config = base.model_dump(mode="json")
    components = config["components"]
    factory = components["environment"]
    if factory is None or factory["class_path"] not in _FACTORIES:
        raise ValueError("per-map planning requires an OpenPlanet or vision environment")
    if config["evaluation"] is None or components["evaluator"] is None:
        raise ValueError("per-map planning requires an evaluation suite and evaluator")
    env = factory["kwargs"].get("config")
    if not isinstance(env, dict):
        raise ValueError("per-map planning requires environment.kwargs.config")
    if env.get("pace_reference_path") is not None:
        raise ValueError("the per-map manifest cannot bind pace_reference_path")
    for key in ("geometry_path", "reward_points_path"):
        env.pop(key, None)
    for options, key in (
        (env, "steering_curve_path"),
        (components["learner"]["kwargs"], "model_initialization_checkpoint"),
    ):
        path = options.get(key)
        if path is not None and not Path(path).is_absolute():
            raise ValueError(f"{key} must be absolute in a relocatable template")
    reward = str((root / item.reward_path).resolve())
    binding = {f"{item.reward_kind}_path": reward, "expected_map_uid": item.uid}
    env.update(binding)
    _bind_features(components["feature_pipeline"], item, reward)
    config["evaluation"].update(
        name=item.id,
        maps=[
            {
                "id": item.id,
                **binding,
                "map_path": str((root / item.map_path).resolve()) if item.map_path else None,
            }
        ],
    )
    return config


def plan_runs(manifest_path: Path, protocol_path: Path, output: Path) -> dict[str, Any]:
    """Prepare per-map YAML for manual review without starting a game or training run."""
    manifest = load_manifest(manifest_path)
    checked = _preflight(manifest.maps, manifest_path.parent)
    protocol = Protocol.model_validate_json(protocol_path.read_text(encoding="utf-8"))
    seeds = protocol.training_seeds
    if any(seed < 0 for seed in seeds):
        raise ValueError("training_seeds must be nonnegative integer identifiers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("training seeds must be independent identifiers, not duplicate trials")
    required = protocol.required_splits
    if not required or any(count < 1 for count in required.values()):
        raise ValueError("required_splits must declare positive map counts")
    if protocol.scenario == "per-map" and set(required) - {"development", "train"}:
        raise ValueError("per-map training cannot use validation or test splits")
    if protocol.scenario == "per-map" and protocol.steps_per_training_run < 1:
        raise ValueError("per-map training requires a positive interaction budget")
    blockers = [
        f"requires {count} actual map(s) in split {split}"
        for split, count in required.items()
        if sum(entry.split == split for entry in manifest.maps) < count
    ]
    if protocol.scenario != "per-map":
        blockers.append(protocol.runtime_gate or "only per-map training can be planned")
    payload: dict[str, Any] = {
        "schema_version": "1",
        "scenario": protocol.scenario,
        "status": "blocked" if blockers else "prepared",
        "blockers": blockers,
        "checkpoint_rule": protocol.checkpoint_rule,
        "maps": checked["maps"],
        "runs": [],
        "executed": False,
    }
    if blockers:
        write_json(output / "plan.json", payload)
        return payload

    configs: dict[Path, str] = {}
    seen: set[str] = set()
    for variant in protocol.variants:
        base = RunSpec.from_yaml(protocol_path.parent / variant.config)
        for entry in manifest.maps:
            if entry.split not in required:
                continue
            config = _bind_map(base, entry, manifest_path.parent)
            config["artifacts_dir"] = str((output / "artifacts").resolve())
            config["training"]["total_transitions"] = protocol.steps_per_training_run
            config["evaluation"]["trials_per_map"] = protocol.evaluation_trials_per_checkpoint
            env = config["components"]["environment"]["kwargs"]["config"]
            env["maximum_race_time_s"] = protocol.timeout_s
            TrackmaniaEnvironmentConfig.model_validate(env)
            for seed in seeds:
                run_id = f"benchmark-{entry.id}-{variant.id}-s{seed}"
                if run_id.casefold() in seen:
                    raise ValueError(f"duplicate planned run ID: {run_id}")
                seen.add(run_id.casefold())
                config["run_id"], config["seed"] = run_id, seed
                # Explicit component seeds override RunSpec.seed at construction.
                for name in ("learner", "sampler"):
                    options = config["components"][name]["kwargs"]
                    if "seed" in options:
                        options["seed"] = seed
                config_path = (output / f"{run_id}.yaml").resolve()
                planned = RunSpec.model_validate(config)
                configs[config_path] = planned.to_yaml()
                payload["runs"].append(
                    {
                        "run_id": run_id,
                        "map_uid": entry.uid,
                        "map_id": entry.id,
                        "map_asset_sha256": entry.reward_sha256,
                        "split": entry.split,
                        "condition": variant.id,
                        "timeout_s": protocol.timeout_s,
                        "expected_trials": protocol.evaluation_trials_per_checkpoint,
                        "training_transitions": protocol.steps_per_training_run,
                        "training_seed": seed,
                        "config": str(config_path),
                        "training_fingerprint": run_fingerprint(planned, config_path.parent),
                        "evaluation_protocol_sha256": evaluation_protocol_fingerprint(planned),
                        "command": [
                            "trackmaniarl",
                            "train",
                            str(config_path),
                            "--stop-file",
                            str((output / f"{run_id}.stop").resolve()),
                        ],
                    }
                )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("plan output already exists; use a fresh directory")
    for path, content in configs.items():
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    write_json(output / "plan.json", payload)
    return payload
