from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
from google.protobuf.wrappers_pb2 import BytesValue

from trackmaniarl.distributed import coordinator_submission


def _spec(*, suite: bool, cadence: int | None, trials: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        evaluation=SimpleNamespace(trials_per_map=trials) if suite else None,
        training=SimpleNamespace(evaluate_every_episodes=cadence),
    )


@pytest.mark.parametrize(
    ("cadence", "summary", "message"),
    [
        (None, {"evaluation_assignment_id": "assignment"}, "scheduled evaluation is disabled"),
        (1, {}, "require a coordinator assignment"),
    ],
)
def test_submit_rejects_unadmitted_suite_before_journal(  # noqa: PLR0913
    monkeypatch: pytest.MonkeyPatch, cadence: int | None, summary: dict, message: str
) -> None:
    value = {"evaluations": [summary]}
    coordinator = SimpleNamespace(
        _submission_decode_lock=RLock(),
        _request=Mock(return_value=value),
        run=SimpleNamespace(spec=_spec(suite=True, cadence=cadence), feature_pipeline=None),
        codec=object(),
        journal=Mock(),
    )
    monkeypatch.setattr(coordinator_submission, "_validate_submit_payload", lambda *a, **k: None)
    context = Mock()
    context.abort.side_effect = RuntimeError("aborted")
    with pytest.raises(RuntimeError, match="aborted"):
        coordinator_submission.submit(coordinator, BytesValue(), context)
    assert context.abort.call_args.args[0] == grpc.StatusCode.FAILED_PRECONDITION
    assert message in context.abort.call_args.args[1]
    coordinator.journal.append.assert_not_called()
