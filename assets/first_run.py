from trackmaniarl import (
    cpu_dqn, evaluate, fit, initial_policy, load_policy,
)
from trackmaniarl.recipes.cpu import CueEnvironment

spec = cpu_dqn()
print(evaluate(initial_policy(spec), CueEnvironment()))

run = fit(spec, directory="first-run")
print(run.last_checkpoint)

actor = load_policy(run.policy_path)
print(evaluate(actor, CueEnvironment()))
