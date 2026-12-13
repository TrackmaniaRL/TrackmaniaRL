"""Component resolution, capability checks, and reproducible run manifests."""

from __future__ import annotations

import importlib
import inspect
import random
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trackmaniarl.core.contracts import (
    CheckpointCodec,
    EnvironmentFactory,
    EpisodePaceReplayStore,
    Evaluator,
    EvaluatorRuntimeRequest,
    FeaturePipeline,
    Learner,
    ModelContract,
    ModelFactory,
    ReplayStore,
    RunLogger,
    Sampler,
)
from trackmaniarl.core.resolved_config import resolved_config
from trackmaniarl.core.spec import ComponentSpec, EvaluationMapSpec, RunSpec


def import_symbol(path: str) -> Any:
    """Import ``package.module:Symbol`` with an actionable error."""

    module_name, separator, symbol_name = path.partition(":")
    if not separator:
        raise ValueError(f"Component path must be 'module:Symbol', got {path!r}")
    try:
        module = importlib.import_module(module_name)
        return getattr(module, symbol_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Could not import component {path!r}: {exc}") from exc


def _instantiate(spec: ComponentSpec, **injected: Any) -> Any:
    factory = import_symbol(spec.class_path)
    # Constructors may normalize their inputs in place. Keep the manifest separate.
    kwargs = deepcopy(spec.kwargs)
    try:
        parameters: dict[str, inspect.Parameter] = dict(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        parameters = {}
    # Typed **options constructors opt in to known runtime inputs. Arbitrary
    # user factories keep receiving only explicitly named parameters.
    accepted = getattr(factory, "runtime_parameters", ())
    for key, value in injected.items():
        if (key in parameters or key in accepted) and key not in kwargs:
            kwargs[key] = value
    try:
        return factory(**kwargs)
    except TypeError as exc:
        safe_kwargs = _redact_config(kwargs)
        raise TypeError(f"Cannot instantiate {spec.class_path} with {safe_kwargs}: {exc}") from exc


def _require(name: str, value: Any, contract: type[Any]) -> None:
    if not isinstance(value, contract):
        raise TypeError(f"{name} ({type(value).__name__}) does not implement {contract.__name__}")


def _validate_model_contract(learner: object, model_factory: object | None) -> None:
    if model_factory is None:
        return
    provided = getattr(model_factory, "model_contract", None)
    accepted = getattr(learner, "accepted_model_contracts", None)
    if provided is None or accepted is None:
        return
    try:
        provided_contract = ModelContract(provided)
        accepted_contracts = frozenset(ModelContract(item) for item in accepted)
    except ValueError as exc:
        raise ValueError(f"Unknown model contract: {exc}") from exc
    if provided_contract not in accepted_contracts:
        expected = ", ".join(sorted(item.value for item in accepted_contracts))
        raise ValueError(
            f"{type(learner).__name__} cannot train {type(model_factory).__name__}: "
            f"model contract is {provided_contract.value!r}, expected one of {expected}"
        )


def _validate_episode_pace_contract(replay_store: object, sampler: object) -> None:
    if getattr(sampler, "elite_time_s", None) is not None:
        _require("replay_store", replay_store, EpisodePaceReplayStore)


@dataclass(frozen=True, slots=True)
class _TrainingComponents:
    learner: object
    sampler: object
    pipeline: object


def _validate_training_contract(spec: RunSpec, components: _TrainingComponents) -> None:
    _validate_sequence_contract(spec, components)
    _validate_burn_in(spec, components.learner)
    _validate_history_contract(spec, components.pipeline)
    if spec.training.n_step != 1 and not getattr(components.learner, "supports_n_step", True):
        raise ValueError("This learner requires training.n_step=1")
    if getattr(components.learner, "on_policy", False) and spec.training.n_step != 1:
        raise ValueError("on-policy training requires training.n_step=1")
    if getattr(components.learner, "on_policy", False):
        if not getattr(components.sampler, "on_policy_rollouts", False):
            raise ValueError("On-policy learners require OnPolicySequenceSampler")
        if spec.training.total_transitions % spec.training.sequence_length:
            raise ValueError("On-policy total_transitions must be divisible by sequence_length")


def _validate_sequence_contract(spec: RunSpec, components: _TrainingComponents) -> None:
    sequence_length = spec.training.sequence_length
    factory = getattr(components.learner, "model_factory", None)
    minimum = getattr(factory, "minimum_sequence_length", 1)
    if sequence_length < minimum:
        raise ValueError(f"Recurrent training requires training.sequence_length >= {minimum}")
    if sequence_length == 1:
        return
    sampler = components.sampler
    _validate_sequence_support(components.learner, "supports_sequence_training", sequence_length)
    _validate_sequence_support(sampler, "supports_sequence_sampling", sequence_length)
    configured_length = getattr(sampler, "sequence_length", sequence_length)
    if configured_length != sequence_length:
        raise ValueError(
            "training.sequence_length must match sampler sequence_length; "
            f"got {sequence_length} and {configured_length}"
        )
    if spec.training.n_step >= sequence_length:
        raise ValueError("training.n_step must be smaller than training.sequence_length")


def _validate_sequence_support(component: object, attribute: str, sequence_length: int) -> None:
    if getattr(component, attribute, None) is False:
        raise ValueError(
            f"{type(component).__name__} requires training.sequence_length=1; got {sequence_length}"
        )


def _validate_burn_in(spec: RunSpec, learner: object) -> None:
    sequence_length = spec.training.sequence_length
    burn_in = int(getattr(learner, "burn_in", 0))
    if (sequence_length == 1 and burn_in) or burn_in >= sequence_length:
        raise ValueError(
            "learner burn_in must be zero for single-step replay and below sequence_length"
        )


def _validate_history_contract(spec: RunSpec, pipeline: object) -> None:
    if spec.training.sequence_length > 1 and int(getattr(pipeline, "history_length", 1)) > 1:
        raise ValueError(
            "training.sequence_length and feature history_length cannot both exceed one"
        )


def _validate_reward_discount(spec: RunSpec, environment_factory: object | None) -> None:
    validate = getattr(environment_factory, "validate_training_discount", None)
    if callable(validate):
        validate(spec.training.gamma)


def _redact_config(value: Any) -> Any:
    if isinstance(value, dict):
        secret_tokens = ("key", "token", "secret", "password")
        return {
            key: "<redacted>"
            if any(token in key.lower() for token in secret_tokens)
            else _redact_config(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_config(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ResolvedRun:
    """Instantiated, validated components for exactly one immutable ``RunSpec``."""

    spec: RunSpec
    run_dir: Path
    learner: Learner
    environment_factory: EnvironmentFactory | None
    model_factory: ModelFactory | None
    replay_store: ReplayStore
    sampler: Sampler
    feature_pipeline: FeaturePipeline
    logger: RunLogger
    checkpoint_codec: CheckpointCodec
    evaluator: Evaluator | None
    base_dir: Path = Path(".")

    def learner_context(self, *, restoring_checkpoint: bool = False) -> dict[str, Any]:
        """Build the same initialization context for every training runtime."""
        context = learner_setup_context(
            self.model_factory,
            self.feature_pipeline,
            seed=self.spec.training_seed,
            total_transitions=self.spec.training.total_transitions,
            restoring_checkpoint=restoring_checkpoint,
        )
        context["run_dir"] = self.run_dir
        return context


def learner_setup_context(  # noqa: PLR0913 - explicit shared setup fields
    model_factory: ModelFactory | None,
    pipeline: FeaturePipeline,
    *,
    seed: int,
    total_transitions: int | None,
    restoring_checkpoint: bool,
) -> dict[str, Any]:
    """The portable part of learner setup, shared by training and inference."""
    context: dict[str, Any] = {
        "seed": seed,
        "model_factory": model_factory,
        "feature_pipeline": pipeline,
        "restoring_checkpoint": restoring_checkpoint,
    }
    # Legacy policy bundles omitted this field.
    if total_transitions is not None:
        context["total_transitions"] = total_transitions
    return context


def resolve_run(spec: RunSpec, *, base_dir: str | Path = ".") -> ResolvedRun:
    project_dir = Path(base_dir).resolve()
    with ExitStack() as resources:
        resolver = _RunResolver(
            _resolve_evaluation_paths(resolved_config(spec), project_dir),
            project_dir,
            resources,
        )
        run = resolver.resolve()
        resources.pop_all()
        return run


def _resolve_evaluation_paths(spec: RunSpec, project_dir: Path) -> RunSpec:
    if spec.evaluation is None:
        return spec
    maps = tuple(_resolve_evaluation_map(item, project_dir) for item in spec.evaluation.maps)
    suite = spec.evaluation.model_copy(update={"maps": maps})
    return spec.model_copy(update={"evaluation": suite})


def _resolve_evaluation_map(item: EvaluationMapSpec, project_dir: Path) -> EvaluationMapSpec:
    return item.model_copy(
        update={
            "map_path": _project_path(item.map_path, project_dir) if item.map_path else None,
            "geometry_path": _project_path(item.geometry_path, project_dir)
            if item.geometry_path
            else None,
            "reward_points_path": _project_path(item.reward_points_path, project_dir)
            if item.reward_points_path
            else None,
        }
    )


def _project_path(path: Path, project_dir: Path) -> Path:
    return path if path.is_absolute() else (project_dir / path).resolve()


class _RunResolver:
    def __init__(self, spec: RunSpec, project_dir: Path, resources: ExitStack) -> None:
        self.spec = spec
        self.resources = resources
        self.project_dir = project_dir
        self.run_dir = project_dir / spec.artifacts_dir / spec.run_id
        self.pipeline = _instantiate(spec.components.feature_pipeline, base_dir=project_dir)
        self.environment_factory = self._instantiate_environment()
        _validate_reward_discount(spec, self.environment_factory)
        self.model_factory = self._instantiate_model_factory()
        self.replay_store = _instantiate(spec.components.replay_store)
        self.sampler = _instantiate(spec.components.sampler, pipeline=self.pipeline, seed=spec.seed)
        self.learner = self._instantiate_learner()
        components = _TrainingComponents(self.learner, self.sampler, self.pipeline)
        _validate_training_contract(spec, components)
        self.logger = self._instantiate_logger()
        self.checkpoint_codec = _instantiate(spec.components.checkpoint_codec)
        self.evaluator = self._instantiate_evaluator()

    def _instantiate_environment(self) -> Any | None:
        component = self.spec.components.environment
        return None if component is None else _instantiate(component, base_dir=self.project_dir)

    def _instantiate_model_factory(self) -> Any | None:
        component = self.spec.components.model_factory
        return None if component is None else _instantiate(component)

    def _instantiate_learner(self) -> Any:
        component = self.spec.components.learner
        if "warm_start_metadata" in component.kwargs:
            raise ValueError("warm_start_metadata is computed from the resolved feature pipeline")
        metadata = getattr(self.pipeline, "warm_start_metadata", None)
        initializing = component.kwargs.get("model_initialization_checkpoint") is not None
        return _instantiate(
            component,
            seed=self.spec.training_seed,
            model_factory=self.model_factory,
            base_dir=self.project_dir,
            warm_start_metadata=metadata(self.spec)
            if initializing and callable(metadata)
            else None,
        )

    def _instantiate_logger(self) -> Any:
        logger = _instantiate(
            self.spec.components.logger, run_dir=self.run_dir, run_id=self.spec.run_id
        )
        self._register_logger_cleanup(logger)
        if not self.spec.components.additional_loggers:
            return logger
        from trackmaniarl.core.builtins import CompositeRunLogger

        additional = tuple(
            self._instantiate_additional_logger(item)
            for item in self.spec.components.additional_loggers
        )
        return CompositeRunLogger(logger, *additional)

    def _instantiate_additional_logger(self, component: ComponentSpec) -> Any:
        injected = {
            "run_dir": self.run_dir,
            "run_id": self.spec.run_id,
            "config": _redact_config(self.spec.model_dump(mode="json")),
        }
        kwargs = injected | component.kwargs
        logger = _instantiate(component.model_copy(update={"kwargs": kwargs}))
        self._register_logger_cleanup(logger)
        return logger

    def _register_logger_cleanup(self, logger: Any) -> None:
        close = getattr(logger, "close", None)
        if callable(close):
            self.resources.callback(close)

    def _instantiate_evaluator(self) -> Any | None:
        component = self.spec.components.evaluator
        if component is None:
            return None
        request = EvaluatorRuntimeRequest(
            self.spec.evaluation,
            self.environment_factory,
            self.pipeline,
            self.spec.training.max_episode_steps,
            self.run_dir,
        )
        return _instantiate(component, request=request)

    def _validate(self) -> None:
        _require("feature_pipeline", self.pipeline, FeaturePipeline)
        if self.environment_factory is not None:
            _require("environment", self.environment_factory, EnvironmentFactory)
        _require("replay_store", self.replay_store, ReplayStore)
        _require("sampler", self.sampler, Sampler)
        _validate_episode_pace_contract(self.replay_store, self.sampler)
        _require("learner", self.learner, Learner)
        if self.model_factory is not None:
            _require("model_factory", self.model_factory, ModelFactory)
        _validate_model_contract(self.learner, self.model_factory)
        _require("logger", self.logger, RunLogger)
        _require("checkpoint_codec", self.checkpoint_codec, CheckpointCodec)
        if self.evaluator is not None:
            _require("evaluator", self.evaluator, Evaluator)

    def resolve(self) -> ResolvedRun:
        self._validate()
        return ResolvedRun(
            spec=self.spec,
            run_dir=self.run_dir,
            learner=self.learner,
            environment_factory=self.environment_factory,
            model_factory=self.model_factory,
            replay_store=self.replay_store,
            sampler=self.sampler,
            feature_pipeline=self.pipeline,
            logger=self.logger,
            checkpoint_codec=self.checkpoint_codec,
            evaluator=self.evaluator,
            base_dir=self.project_dir,
        )


@contextmanager
def isolated_runtime() -> Iterator[None]:
    """Keep disposable validation and inference setup out of the training RNG stream."""
    import numpy as np
    import torch

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    cuda_active = torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    devices: list[int] | None = None if cuda_active else []
    cudnn = torch.backends.cudnn
    flags = cudnn.deterministic, cudnn.benchmark
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        if (cudnn.deterministic, cudnn.benchmark) != flags:
            cudnn.deterministic, cudnn.benchmark = flags
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


def prepare_run(run: ResolvedRun) -> None:
    """Seed process RNGs and create the immutable config manifest once."""

    random.seed(run.spec.seed)
    import numpy as np
    import torch

    np.random.seed(run.spec.seed)
    torch.manual_seed(run.spec.seed)
    # Import here to keep data/contracts importable without observability cycles.
    from trackmaniarl.observability.artifacts import ensure_run_manifest

    ensure_run_manifest(run)


def record_run_attempt(run: ResolvedRun, *, training_seed: int | None = None) -> None:
    """Record environment details after learner initialization has resolved execution."""

    from trackmaniarl.observability.artifacts import record_run_attempt as record

    record(run, training_seed=training_seed)


def validate_resolved_run(run: ResolvedRun) -> dict[str, float]:
    """Execute a deterministic no-game smoke update for ``trackmaniarl validate``."""

    from trackmaniarl.core.runtime_validation import validate_resolved_run as validate

    return validate(run)
