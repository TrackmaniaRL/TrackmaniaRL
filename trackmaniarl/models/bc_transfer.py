"""Plan BC tensor copies without mutating a live model or optimizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from trackmaniarl.models.actors import CategoricalActor
from trackmaniarl.models.heads import FixedQuantileHead, ImplicitQuantileHead, ScalarQHead

type State = Mapping[str, torch.Tensor]


def preserve_index_buffers(model: nn.Module, state: State) -> dict[str, torch.Tensor]:
    """Check configuration-owned index sets before any branch is updated."""
    checked = dict(state)
    for path, module in model.named_modules():
        for key in getattr(module, "fixed_index_buffers", ()):
            name = f"{path}.{key}" if path else key
            if name not in checked:
                continue
            saved = checked[name]
            expected = module.get_buffer(key)
            if (
                not isinstance(saved, torch.Tensor)
                or saved.dtype != expected.dtype
                or saved.shape != expected.shape
                or not torch.equal(saved.cpu().sort().values, expected.cpu().sort().values)
            ):
                raise ValueError(f"checkpoint index set differs from configuration: {name}")
            checked[name] = expected.detach().clone()
    return checked


def _prefix(state: State, source: str, destination: str) -> dict[str, torch.Tensor]:
    return {
        destination + name.removeprefix(source): value
        for name, value in state.items()
        if name.startswith(source)
    }


def _encoder_path(model: nn.Module, path: str) -> str:
    # Wrappers can explicitly delegate BC initialization to their frame encoder.
    delegate = getattr(model.get_submodule(path), "bc_encoder_path", None)
    if delegate:
        path += "." + delegate
        model.get_submodule(path)
    return path + "."


def actor_encoders(model: nn.Module, selected: tuple[str, ...]) -> tuple[str, ...]:
    if not selected or not set(selected) <= {"actor", "critics"}:
        raise ValueError("actor-critic warm-start must select actor and/or critics")
    paths = []
    if "actor" in selected:
        paths.append("actor.encoder")
    if "critics" in selected:
        if hasattr(model, "value"):
            paths.append("value.encoder")
        elif isinstance(getattr(model, "critics", None), nn.ModuleList):
            paths.extend(
                f"critics.{i}.encoder"
                for i, _ in enumerate(model.get_submodule("critics").children())
            )
        else:
            for name in ("q1", "q2"):
                critic = model.get_submodule(name)
                paths.append(name + (".0" if isinstance(critic, nn.Sequential) else ".encoder"))
    return tuple(_encoder_path(model, path) for path in paths)


def representation(
    model: nn.Module, source: State, selected: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    from trackmaniarl.models.composite import CompositeValueModel

    paths: tuple[str, ...]
    if isinstance(model, CompositeValueModel):
        paths = (_encoder_path(model, "encoder"),) if "encoder" in selected else ()
        if "temporal" in selected:
            paths += ("temporal.",)
    else:
        paths = actor_encoders(model, selected)
    result = {}
    for path in paths:
        prefix = "temporal." if path == "temporal." else "encoder."
        supplied = _prefix(source, prefix, path)
        expected = {path + key for key in model.get_submodule(path[:-1]).state_dict()}
        if set(supplied) != expected or (not expected and prefix == "encoder."):
            raise ValueError(
                f"BC warm-start requires complete, shape-compatible tensors for {path}"
            )
        result.update(supplied)
    if not result:
        raise ValueError("BC warm-start requires a compatible encoder or temporal core")
    return result


def value_prior(head: nn.Module, state: State) -> dict[str, torch.Tensor]:
    """Center preferences with dueling heads and repeat across fixed quantiles."""
    if not isinstance(head, (ScalarQHead, FixedQuantileHead, ImplicitQuantileHead)):
        raise ValueError("unsupported discrete value head for BC action prior")
    # Scaling an integer or boolean tensor would silently promote it to float.
    for name, reference in head.advantage.state_dict().items():
        if state[f"head.{name}"].dtype != reference.dtype:
            raise ValueError(f"BC classifier dtype mismatch for head.{name}")
    count = head.quantile_count if isinstance(head, FixedQuantileHead) else 1
    result = {
        "advantage.weight": 0.1 * state["head.weight"].repeat(count, 1),
        "advantage.bias": 0.1 * state["head.bias"].repeat(count),
    }
    if head.value is not None:
        result.update(
            {f"value.{k}": torch.zeros_like(v) for k, v in head.value.state_dict().items()}
        )
    if isinstance(head, ImplicitQuantileHead):
        embedding = head.quantile_embedding[0]
        if not isinstance(embedding, nn.Linear) or embedding.bias is None:
            raise ValueError("BC prior requires a linear quantile embedding with bias")
        # SiLU inverse of one. Initially all quantiles predict the same preference.
        result["quantile_embedding.0.weight"] = torch.zeros_like(embedding.weight)
        result["quantile_embedding.0.bias"] = torch.full_like(embedding.bias, 1.2784645427610738)
    return result


def action_prior(
    model: nn.Module, learner: Mapping[str, Any], metadata: Mapping[str, Any] | None
) -> dict[str, torch.Tensor]:
    state = learner["model"]
    ids = tuple(learner.get("policy_action_ids", ()))
    target = (metadata or {}).get("action_ids")
    if (
        not ids
        or not target
        or tuple(target) != ids
        or any(type(i) is not int or i < 0 for i in (*ids, *target))
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("BC action prior requires identical ordered action IDs")
    if any(key.startswith("previous_action_embedding.") for key in state) or not {
        "head.weight",
        "head.bias",
    }.issubset(state):
        raise ValueError("BC action prior requires an unconditional linear classifier")
    if (
        state["head.weight"].ndim != 2
        or state["head.weight"].shape[0] != len(ids)
        or state["head.bias"].shape != (len(ids),)
    ):
        raise ValueError("BC classifier rows must match the action IDs")
    if isinstance(getattr(model, "actor", None), CategoricalActor):
        return _prefix(state, "head.", "actor.logits.")
    if not hasattr(model, "head"):
        raise ValueError("continuous actors cannot import a categorical BC action prior")
    return _prefix(value_prior(model.get_submodule("head"), state), "", "head.")
