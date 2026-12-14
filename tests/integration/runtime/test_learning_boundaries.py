"""Game-free runtime checks with a real optimizer and isolated rollout journal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _Pipeline,
    _Policy,
)
from tests.integration.runtime.test_actor_critic_workflows import _spec
from tests.integration.runtime.test_distributed_wal import _request, _submit
from trackmaniarl.cli import entrypoint
from trackmaniarl.commands import distributed, training
from trackmaniarl.core.config.fingerprint import run_fingerprint
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import Transition
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.training.support import update_credit
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.distributed.actor import collection
from trackmaniarl.distributed.actor.requests import ActorProcessRequest, SpoolRequest
from trackmaniarl.distributed.coordinator.learning import _learning_step, _LearningLoop
from trackmaniarl.distributed.coordinator.policy import PolicyPublicationMode
from trackmaniarl.distributed.coordinator.rpc import _policy_response
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.support import _BatchPrefetcher
from trackmaniarl.distributed.coordinator.types import (
    CoordinatorConfig,
    LearnerProcessRequest,
    ReplayRestoreMode,
)
from trackmaniarl.distributed.journal.store import RolloutJournal
from trackmaniarl.distributed.protocol import transition_to_wire


def _settings(root: Path, algorithm: str = "sac", **overrides: Any) -> RunSpec:
    settings = _spec(algorithm, root).model_dump(mode="json")
    settings["seed"] = 31
    components = settings["components"]
    components["sampler"] = {"class_path": "trackmaniarl.core.replay:UniformSampler"}
    components["learner"]["kwargs"]["execution"] = {"device": "cpu"}
    settings["training"].update(
        total_transitions=8,
        warmup_transitions=0,
        batch_size=4,
        updates_per_transition=1,
        checkpoint_interval_updates=2,
    )
    settings["training"].update(overrides)
    settings["distributed"].update(
        strict_update_budget=True,
        max_update_credit=2,
        policy_refresh_s=600,
        hard_policy_lag_updates=2,
        soft_policy_lag_updates=1,
    )
    return RunSpec.model_validate(settings)


def _coordinator(spec: RunSpec, resume: Path | None = None) -> Coordinator:
    return Coordinator(
        resolve_run(spec),
        CoordinatorConfig("127.0.0.1:0", _DISTRIBUTED_TOKEN, "fingerprint", resume),
    )


def _transition(i: int, version: int = 0) -> Transition:
    return Transition(
        observation=torch.full((33,), i / 10),
        action=torch.tensor([0.75, 0.1, 0.0]),
        reward=1.0,
        next_observation=torch.full((33,), (i + 1) / 10),
        terminated=i % 4 == 3,
        truncated=False,
        info={"policy_version": version},
        episode_id=f"actor/session/{i // 4}",
        step=i % 4,
    )


def _submit_steps(coordinator: Coordinator, indices: range, version: int = 0) -> dict[str, Any]:
    transitions = [transition_to_wire(_transition(i, version)) for i in indices]
    message = _request(
        coordinator,
        {
            "actor_id": "actor",
            "session_id": "session",
            "sequence": indices.start,
            "policy_version": version,
            "transitions": transitions,
            "episodes": [],
            "evaluations": [],
            "evaluation_snapshot": b"",
        },
    )
    return coordinator.codec.decode(_submit(coordinator, message).value)


def test_actor_fixes_policy_for_all_chunks_until_reset(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    spec = _settings(tmp_path)
    for interrupt in (False, True):
        with subtests.test("timeout" if interrupt else "normal finish"):
            _assert_fixed_policy(spec, interrupt=interrupt)


def _assert_fixed_policy(spec: RunSpec, *, interrupt: bool) -> None:
    requests: list[SpoolRequest] = []
    actions: list[int] = []
    latest = _Policy(7)
    runtime = SimpleNamespace(
        actor_id="actor",
        session_id="session",
        stop=Event(),
        collect_allowed=Event(),
        spec=spec,
        _policy=lambda: (latest, 0.2, latest.value, "current"),
        _spool=requests.append,
        _summary=collection.summary,
        _reset_environment=lambda request: 0,
        _should_flush=lambda transitions, started: len(transitions) > 1,
    )
    runtime.collect_allowed.set()

    def step(action: int) -> Any:
        nonlocal latest
        latest = _Policy(8)
        if interrupt and len(actions) == 2:
            raise TimeoutError
        actions.append(action)
        return len(actions), 1.0, len(actions) == 3, False, {"policy_version": 100}

    context = collection.CollectionContext(runtime, SimpleNamespace(step=step), _Pipeline())
    state = collection._start_training_episode(context, 0)
    assert state is not None
    try:
        collection._run_training_episode(context, state)
    except TimeoutError as exc:
        collection._handle_training_interruption(context, state, exc)
    else:
        collection._finish_training_episode(context, state)
    assert actions == [7] * (2 if interrupt else 3)
    assert [request.policy_version for request in requests] == actions
    assert all(request.transitions[0].info["policy_version"] == 7 for request in requests)
    assert requests[-1].transitions[-1].truncated is interrupt
    assert requests[-1].summaries[-1]["trial_status"] == (
        "interrupted" if interrupt else "completed"
    )
    following = collection._start_training_episode(context, 1)
    assert following is not None
    assert following.version == 8


def test_actor_waits_for_bound_port_and_exits_on_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoints: list[str] = []
    monkeypatch.setattr(training, "_configure_child_process", lambda stop: None)
    monkeypatch.setattr(
        training, "_actor_process", lambda request: endpoints.append(request.target)
    )
    shutdown = Event()
    request = ActorProcessRequest("run.yaml", "127.0.0.1:0", "local", _DISTRIBUTED_TOKEN, shutdown)
    bound = SimpleNamespace(value=0)
    shutdown.set()
    training._local_actor(request, bound)
    assert endpoints == []
    shutdown.clear()
    bound.value = 41509
    training._local_actor(request, bound)
    assert endpoints == ["127.0.0.1:41509"]


def test_learner_cli_requests_full_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "run.yaml"
    config.write_text(_settings(tmp_path).to_yaml(), encoding="utf-8")
    requests: list[LearnerProcessRequest] = []
    monkeypatch.setattr(distributed, "_learner_process", requests.append)
    monkeypatch.setattr(distributed, "_required_token", lambda path: _DISTRIBUTED_TOKEN)
    entrypoint(["learner", str(config), "--bind", "127.0.0.1:0", "--checkpoint", "last.pt"])
    assert requests[0].bind == "127.0.0.1:0"
    assert requests[0].restore_mode is ReplayRestoreMode.FULL
    assert requests[0].resume_checkpoint == "last.pt"


def test_local_cli_dispatches_to_python_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    base = _settings(tmp_path)
    calls = []

    def fit(source: RunSpec, **options: Any) -> Any:
        calls.append((source, options["directory"], options["resume"]))
        return SimpleNamespace(transitions=8, updates=8, run_dir=tmp_path / source.run_id)

    monkeypatch.setattr("trackmaniarl.api.fit", fit)
    for runtime, flags in ((None, ["--local"]), ("local", [])):
        with subtests.test(runtime=runtime, flags=flags):
            calls.clear()
            spec = base.model_copy(update={"runtime": runtime})
            config = tmp_path / "run.yaml"
            config.write_text(spec.to_yaml(), encoding="utf-8")
            entrypoint(["train", str(config), *flags])
            entrypoint(["resume", str(config), "saved.pt", *flags])
            assert calls == [(spec, tmp_path, None), (spec, tmp_path, Path("saved.pt"))]


def test_zero_credit_refresh_admits_next_chunk(tmp_path: Path) -> None:
    coordinator = _coordinator(_settings(tmp_path, checkpoint_interval_updates=None))
    try:
        coordinator._prepare_training()
        coordinator._publish_policy(PolicyPublicationMode.FORCED)
        coordinator._last_heartbeats["actor"] = monotonic()
        assert _submit_steps(coordinator, range(4))["accepted"]
        with closing(_BatchPrefetcher(coordinator.run)) as batches:
            loop = _LearningLoop(coordinator, batches)
            for _ in range(4):
                assert _learning_step(loop)
            assert coordinator.counters.update_credit == 0
            assert _submit_steps(coordinator, range(4, 8))["reason"] == "hard_policy_lag"
            publication = _policy_response(coordinator, 0, 0)
            assert publication["snapshot"]
            assert publication["policy_version"] == 4
            assert _submit_steps(coordinator, range(4, 5), publication["policy_version"])[
                "accepted"
            ]
            assert _learning_step(loop)
            assert coordinator.counters.updates == 5
            assert coordinator.counters.policy_version == 4
            coordinator._last_policy_publish -= 601
            assert _learning_step(loop)
            assert coordinator.counters.policy_version == 5
            assert coordinator.counters.update_credit == 0
    finally:
        coordinator._close_runtime()
        coordinator.run.logger.close()


def test_interrupt_keeps_coherent_baseline_and_replays_wal_once(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for failure in ("ingest", "actor_step"):
        with subtests.test(interruption=failure), pytest.MonkeyPatch.context() as patch:
            _assert_wal_recovery(tmp_path / failure, failure, patch)


def _assert_wal_recovery(tmp_path: Path, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _settings(tmp_path, total_transitions=4)
    coordinator = _coordinator(spec)

    def serve() -> None:
        coordinator._bound_port = 0
        assert _submit_steps(coordinator, range(4))["accepted"]

    monkeypatch.setattr(coordinator, "_start_server", serve)
    append = coordinator.run.replay_store.append

    def interrupt(*args: Any) -> None:
        if failure == "ingest":
            append(args[0])
        else:
            assert coordinator.run.learner.state_dict()["critic_optimizer"]["state"]
        raise KeyboardInterrupt

    if failure == "ingest":
        monkeypatch.setattr(coordinator.run.replay_store, "append", interrupt)
    else:
        monkeypatch.setattr(coordinator.run.learner, "_actor_step", interrupt)
    with closing(coordinator.run.logger), pytest.raises(KeyboardInterrupt):
        coordinator.run_forever()
    path = coordinator.run.run_dir / "checkpoints" / "distributed-update-00000000.pt"
    previous = coordinator.run.checkpoint_codec.load(path)
    assert previous["distributed"]["transitions"] == 0
    assert previous["training_completed"] is False
    assert not previous["learner"]["critic_optimizer"]["state"]
    resumed = _coordinator(spec, path)
    assert resumed.journal.has_rows()
    assert resumed.journal.pruned_through == 0
    with closing(resumed.run.logger):
        result = resumed.run_forever()
    restored = resumed.run.checkpoint_codec.load(result.checkpoints[-1])
    assert result.updates == result.transitions == 4
    assert restored["training_run_id"] == previous["training_run_id"]
    assert restored["training_seed"] == 31
    assert restored["training_completed"] is True
    assert restored["distributed"]["journal_applied_frontier"] == 1
    for name in ("actor_optimizer", "critic_optimizer"):
        moments = restored["learner"][name]["state"]
        assert {int(moment["step"]) for moment in moments.values()} == {4}


def test_offline_interrupt_does_not_save_half_an_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = _coordinator(_settings(tmp_path, offline_pretrain_updates=2))
    coordinator.demo_paths = (tmp_path / "demonstration",)

    def load_demo() -> None:
        for i in range(4):
            coordinator.run.replay_store.append(_transition(i))

    def interrupt(*args: Any) -> None:
        assert coordinator.run.learner.state_dict()["critic_optimizer"]["state"]
        raise KeyboardInterrupt

    monkeypatch.setattr(coordinator, "_import_demonstrations", load_demo)
    monkeypatch.setattr(coordinator.run.learner, "_actor_step", interrupt)
    with closing(coordinator.run.logger), pytest.raises(KeyboardInterrupt):
        coordinator.run_offline_pretraining()
    assert coordinator.counters.updates == 0
    assert not list((coordinator.run.run_dir / "checkpoints").glob("*.pt"))


def test_oversize_checkpoint_cannot_replace_or_prune(tmp_path: Path) -> None:
    coordinator = _coordinator(_settings(tmp_path))
    try:
        coordinator._prepare_training()
        path = coordinator._checkpoint()
        coordinator._checkpoint_writer.wait()
        original = path.read_bytes()
        assert _submit_steps(coordinator, range(4))["accepted"]
        coordinator._drain_rollouts(1)
        coordinator.run.checkpoint_codec.max_decompressed_bytes = 4096
        assert coordinator._checkpoint() == path
        with pytest.raises(ValueError, match="exceeds configured limit of 4096 bytes"):
            coordinator._checkpoint_writer.wait()
        assert path.read_bytes() == original
        assert not list(path.parent.glob("*.tmp"))
    finally:
        coordinator._close_runtime()
        coordinator.run.logger.close()
    with closing(RolloutJournal(coordinator.journal.path)) as durable:
        assert durable.has_rows()
        assert durable.pruned_through == 0


def test_local_and_actor_credit_parity_across_chunks_and_resume(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    spec = _settings(tmp_path, updates_per_transition=0.75, checkpoint_interval_updates=1)
    local = resolve_run(spec)
    with closing(local.logger):
        result = Trainer(local).train()
        initial = local.checkpoint_codec.load(result.checkpoints[0])
        original = local.learner.state_dict()["model"]
    resumed = resolve_run(spec.model_copy(update={"run_id": "continued"}))
    with closing(resumed.logger):
        continuation = Trainer(resumed, resume_checkpoint=result.checkpoints[0]).train()
        final = resumed.checkpoint_codec.load(continuation.checkpoints[-1])
    assert initial["counters"]["fractional_updates"] == 2
    assert final["training_run_id"] == initial["training_run_id"]
    assert final["training_seed"] == 31
    for name, value in original.items():
        assert torch.equal(final["learner"]["model"][name], value)
    assert result.updates == continuation.updates == 6
    for size in (1, 4):
        with subtests.test(chunk_size=size):
            asynchronous = _coordinator(spec.model_copy(update={"run_id": f"async-{size}"}))
            try:
                asynchronous._prepare_training()
                for start in range(0, 8, size):
                    assert _submit_steps(asynchronous, range(start, start + size))["accepted"]
                asynchronous._learn()
                assert asynchronous.counters.update_credit == 0
                assert asynchronous.counters.updates == result.updates
                assert asynchronous.training_run_id != initial["training_run_id"]
            finally:
                asynchronous._close_runtime()
                asynchronous.run.logger.close()


def test_credit_roundoff_warmup_and_non_strict_cap(tmp_path: Path) -> None:
    spec = _settings(tmp_path, warmup_transitions=2, updates_per_transition=0.1)
    credit = 0.0
    for i in range(12):
        credit = update_credit(spec, credit, range(i, i + 1))
    assert credit == update_credit(spec, 0.0, range(12)) == 1
    assert update_credit(spec, 0.0, range(42)) == 4
    settings = spec.distributed.model_copy(update={"strict_update_budget": False})
    capped = spec.model_copy(update={"distributed": settings})
    assert update_credit(capped, 0.0, range(42)) == 2
    for count, rate, target in ((10_000, 0.03, 300), (100_000, 0.00001, 1)):
        strict = _settings(tmp_path, warmup_transitions=0, updates_per_transition=rate)
        credit = 0.0
        for offset in range(count):
            credit = update_credit(strict, credit, range(offset, offset + 1))
        assert credit == update_credit(strict, 0.0, range(count)) == target
        assert update_credit(strict, credit - 1, range(count, count * 2)) == 2 * target - 1


def test_collection_only_budget_warns_and_logs_without_inventing_updates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, subtests: pytest.Subtests
) -> None:
    for runtime in ("local", "async"):
        with subtests.test(runtime=runtime):
            caplog.clear()
            _assert_collection_only(tmp_path / runtime, caplog, runtime)


def _assert_collection_only(tmp_path: Path, caplog: pytest.LogCaptureFixture, runtime: str) -> None:
    warmup = 4 if runtime == "local" else 2
    spec = _settings(
        tmp_path, total_transitions=4, warmup_transitions=warmup, updates_per_transition=0.25
    )
    if runtime == "local":
        run = resolve_run(spec)
        with closing(run.logger):
            assert Trainer(run).train().updates == 0
    else:
        coordinator = _coordinator(spec)
        run = coordinator.run
        with closing(run.logger):
            try:
                coordinator._prepare_training()
                assert _submit_steps(coordinator, range(4))["accepted"]
                coordinator._learn()
                assert coordinator.counters.updates == 0
            finally:
                coordinator._close_runtime()
    assert "zero updates after 4 transitions" in caplog.text
    assert f"pending_credit={(4 - warmup) * 0.25:g}" in caplog.text
    assert "train/no_updates" in (run.run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_redq_restores_seeded_targets_and_preserves_strict_vector_budget(tmp_path: Path) -> None:
    streams: list[torch.Tensor] = []
    for seed, override in [(31, None), (57, None), (57, 31)]:
        spec = _settings(tmp_path, "redq").model_copy(update={"seed": seed})
        if override is not None:
            spec.components.learner.kwargs["seed"] = override
        run = resolve_run(spec)
        with closing(run.logger):
            learner = run.learner
            learner.setup(run.learner_context())
            assert learner.seed == (override or seed)
            streams.append(learner.state_dict()["target_rng"])
            torch.randperm(3, generator=learner._target_rng)
            state = learner.state_dict()
            expected = torch.randperm(3, generator=learner._target_rng)
            learner.load_state_dict(state)
            assert torch.equal(expected, torch.randperm(3, generator=learner._target_rng))
    assert not torch.equal(streams[0], streams[1])
    assert torch.equal(streams[0], streams[2])

    spec = _settings(tmp_path, "redq")
    original = run_fingerprint(spec, tmp_path)
    spec.components.learner.kwargs["entropy_coefficient"] = [0.002, 0.002, 0.2]
    restored = RunSpec.model_validate_json(spec.model_dump_json())
    assert restored.components.learner.class_path.endswith(":RandomizedEnsembleSAC")
    assert run_fingerprint(restored, tmp_path) != original
    _check_strict_redq_budget(restored)
    config = spec.model_dump(mode="json")
    config["run_id"] = "pedal-profile"
    learner_config = config["components"]["learner"]
    learner_config["class_path"] = "trackmaniarl.algorithms.sac.pedal_entropy:PedalEntropyREDQ"
    learner_config["kwargs"].update(pedal_alpha=0.002, entropy_coefficient=0.2)
    experimental = RunSpec.model_validate(config)
    assert run_fingerprint(experimental, tmp_path) != run_fingerprint(restored, tmp_path)
    _check_strict_redq_budget(experimental)


def _check_strict_redq_budget(restored: RunSpec) -> None:
    assert restored.distributed.strict_update_budget
    coordinator = _coordinator(restored)
    try:
        coordinator._prepare_training()
        assert _submit_steps(coordinator, range(8))["accepted"]
        coordinator._learn()
        assert coordinator.counters.updates == 8
        assert coordinator.counters.update_credit == 0
    finally:
        coordinator._close_runtime()
        coordinator.run.logger.close()


def test_value_initialization_is_relative_to_yaml_and_detached_from_source(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_dump(mode="json")
    settings["components"].pop("model_factory")
    settings["components"]["learner"] = {
        "class_path": "trackmaniarl.algorithms.value_based:DiscreteValueLearner",
        "kwargs": {"model_initialization_checkpoint": "models/warm.pt"},
    }
    spec = RunSpec.model_validate(settings)
    run = resolve_run(spec, base_dir=tmp_path)
    with closing(run.logger):
        spec.components.learner.kwargs["model_initialization_checkpoint"] = "elsewhere.pt"
        assert run.learner.model_initialization_checkpoint == tmp_path / "models" / "warm.pt"
        assert (
            run.spec.components.learner.kwargs["model_initialization_checkpoint"]
            == "models/warm.pt"
        )
