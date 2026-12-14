"""Check replay padding and recurrent gradients."""

from __future__ import annotations

import pytest
import torch

from tests.unit._composite_value_fixtures import _recurrent_value_model
from trackmaniarl.models.composite import BatchLayout
from trackmaniarl.models.temporal import ZeroGatedResidualGruTemporalCore


def test_missing_history_matches_live_steps_and_preserves_gradients(
    subtests: pytest.Subtests,
) -> None:
    for burn_in in (0, 5):
        with subtests.test(burn_in=burn_in):
            _assert_masked_history(burn_in)


def _assert_masked_history(burn_in: int) -> None:
    torch.manual_seed(7)
    model = _recurrent_value_model("gru")
    padding = [0, 1, 4, 7]
    observations = torch.randn(4, 8, 4, requires_grad=True)
    masks = torch.arange(8)[None, :] >= torch.tensor(padding)[:, None]
    actual = model.encode_masked_sequence(observations, BatchLayout.SEQUENCE, burn_in, masks=masks)
    for row, start in enumerate(padding):
        state = model.initial_policy_state(1, torch.device("cpu"))
        for position in range(start, 8):
            expected, state = model.policy_step(observations[row : row + 1, position], state)
            if position >= burn_in:
                torch.testing.assert_close(actual[row, position - burn_in], expected[0])
    actual[:, -1, 0].sum().backward()
    assert observations.grad is not None
    for row, start in enumerate(padding):
        assert observations.grad[row, : max(start, burn_in)].count_nonzero() == 0
        assert observations.grad[row, -1].abs().sum() > 0


def test_residual_gru_gate_learns_and_correction_is_bounded() -> None:
    torch.manual_seed(17)
    scale = 0.03
    core = ZeroGatedResidualGruTemporalCore(8, residual_scale=scale)
    features = torch.randn(2, 5, 8, requires_grad=True)

    initial = core.unroll(features, burn_in=1)
    assert torch.equal(initial, features[:, 1:])
    initial.sum().backward()
    assert core.residual_gate.grad is not None
    assert torch.count_nonzero(core.residual_gate.grad) > 0

    with torch.no_grad():
        core.residual_gate.fill_(100.0)
    correction = core.unroll(features, burn_in=1) - features[:, 1:]
    assert correction.abs().max() <= scale
    correction.sum().backward()
    assert features.grad[:, 0].count_nonzero() == 0
