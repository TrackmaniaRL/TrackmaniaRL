"""Run a bounded, local, game-free recurrent IQN training measurement on CPU."""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

import trackmaniarl
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.project.scaffold_run_templates import _trackmania_vision_config


class ToyEnvironment:
    def __init__(self) -> None:
        self.steps = 0

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.steps = 0
        return np.zeros((8, 8, 3), dtype=np.uint8), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        return np.full((8, 8, 3), self.steps, dtype=np.uint8), 1.0, self.steps == 8, False, {}

    def close(self) -> None:
        pass


class ToyFactory:
    def create(self, *, seed: int, evaluation_map: Any = None) -> ToyEnvironment:
        return ToyEnvironment()


def create_output_directory(path: Path) -> None:
    """Claim a new output directory; callers choose an isolated parent."""
    path.mkdir(parents=True, exist_ok=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for training artifacts")
    parser.add_argument("--transitions", type=int, default=64)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    create_output_directory(args.output)
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000):
            raise OSError("Failed to reduce benchmark process priority")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    config = yaml.safe_load(_trackmania_vision_config("iqn"))
    config["run_id"] = "isolated-benchmark"
    config["artifacts_dir"] = str(args.output.resolve())
    config["seed"] = 42
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    components["environment"] = {"class_path": "__main__:ToyFactory"}
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["model_factory"]["kwargs"]["temporal"] = {
        "class_path": "trackmaniarl.models.temporal:GruTemporalCore",
        "kwargs": {"input_dim": 256, "hidden_dim": 256},
    }
    components["learner"]["kwargs"]["execution"] = {"device": "cpu", "precision": "float32"}
    components["learner"]["kwargs"]["burn_in"] = 1
    components["replay_store"]["kwargs"] = {"capacity": 128}
    config["training"].update(
        total_transitions=args.transitions,
        max_episode_steps=8,
        batch_size=2,
        sequence_length=4,
        n_step=1,
        warmup_transitions=8,
        updates_per_transition=0.5,
        checkpoint_interval_updates=8,
    )
    spec = RunSpec.model_validate(config)
    profiler = cProfile.Profile() if args.profile else None
    if profiler is not None:
        profiler.enable()
    start = time.perf_counter()
    # Keep the project root inside the imported checkout even when a shared
    # driver script is launched from a different checkout. Otherwise the
    # runtime archives an unrelated second project during startup.
    package_root = Path(trackmaniarl.__file__).resolve().parent.parent
    run = resolve_run(spec, base_dir=package_root)
    try:
        result = Trainer(run).train()
    finally:
        run.logger.close()
    elapsed = time.perf_counter() - start
    if profiler is not None:
        profiler.disable()
        profiler.dump_stats(args.output / "training.prof")
    print(
        json.dumps(
            {
                "elapsed_s": elapsed,
                "transitions": result.transitions,
                "updates": result.updates,
                "package_path": trackmaniarl.__file__,
            }
        )
    )


if __name__ == "__main__":
    main()
