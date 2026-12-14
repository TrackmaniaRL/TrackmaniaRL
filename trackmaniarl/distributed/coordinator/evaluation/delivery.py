"""Durable delivery state for actor evaluation assignments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator


def load(coordinator: Coordinator) -> None:
    delivery = coordinator.journal.evaluation_delivery()
    (
        coordinator._evaluation_due,
        coordinator._evaluation_assignments,
        coordinator._evaluation_schedule_frontier,
    ) = delivery if delivery is not None else (set(), {}, 0)


def save(  # noqa: PLR0913
    coordinator: Coordinator,
    due: set[str],
    assignments: dict[str, dict[str, Any]],
    *,
    schedule_frontier: int | None = None,
) -> None:
    frontier = (
        coordinator._evaluation_schedule_frontier
        if schedule_frontier is None
        else schedule_frontier
    )
    coordinator.journal.save_evaluation_delivery(
        due, assignments, frontier, coordinator._evaluation_due, coordinator._evaluation_assignments
    )
    coordinator._evaluation_due = due
    coordinator._evaluation_assignments = assignments
    coordinator._evaluation_schedule_frontier = frontier
