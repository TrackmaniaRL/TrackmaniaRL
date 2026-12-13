"""Learn a three-action task and verify a reloaded policy on fresh CPU episodes."""

import argparse
from pathlib import Path

from trackmaniarl import cpu_dqn, evaluate, fit, initial_policy, load_policy
from trackmaniarl.recipes.cpu import CueEnvironment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    spec = cpu_dqn()
    baseline = evaluate(initial_policy(spec), CueEnvironment())
    result = fit(spec, directory=args.output)
    assert result.policy_path
    assert result.last_checkpoint
    actor = load_policy(result.policy_path)
    score = evaluate(actor, CueEnvironment())
    assert score == result.evaluation
    print(f"Mean reward {baseline['score']} -> {score['score']} over 4 evaluation episodes")
    print(f"Predict with {result.policy_path}")
    print(f"Resume from {result.last_checkpoint}")
    resumed = fit(spec, directory=args.output, resume=result.last_checkpoint)
    assert resumed.evaluation == score
    assert resumed.updates == result.updates


if __name__ == "__main__":
    main()
