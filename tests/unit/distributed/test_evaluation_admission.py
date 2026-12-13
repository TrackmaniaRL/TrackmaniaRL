from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
from google.protobuf.wrappers_pb2 import BytesValue

from trackmaniarl.distributed import coordinator_submission


def test_submit_rejects_unadmitted_suite_before_journal(
    monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    training = SimpleNamespace(evaluate_every_episodes=None)
    spec = SimpleNamespace(evaluation=SimpleNamespace(trials_per_map=1), training=training)
    coordinator = Mock(
        _submission_decode_lock=RLock(),
        _request=Mock(),
        run=SimpleNamespace(spec=spec, feature_pipeline=None),
        codec=object(),
        journal=Mock(),
    )
    monkeypatch.setattr(coordinator_submission, "_validate_submit_payload", lambda *a, **k: None)
    for cadence, summary, message in (
        (None, {"evaluation_assignment_id": "assignment"}, "scheduled evaluation is disabled"),
        (1, {}, "require a coordinator assignment"),
    ):
        with subtests.test(rejection=message):
            training.evaluate_every_episodes = cadence
            coordinator._request.return_value = {"evaluations": [summary]}
            context = Mock()
            context.abort.side_effect = RuntimeError("aborted")
            with pytest.raises(RuntimeError, match="aborted"):
                coordinator_submission.submit(coordinator, BytesValue(), context)
            assert context.abort.call_args.args[0] == grpc.StatusCode.FAILED_PRECONDITION
            assert message in context.abort.call_args.args[1]
            coordinator.journal.append.assert_not_called()
