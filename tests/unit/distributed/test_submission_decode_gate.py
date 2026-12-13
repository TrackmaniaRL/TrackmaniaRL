from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Lock, RLock
from time import sleep
from types import SimpleNamespace

import pytest
from google.protobuf.wrappers_pb2 import BytesValue

from trackmaniarl.distributed import coordinator_submission


def test_parallel_submissions_serialize_decode_but_release_before_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, guard = RLock(), Lock()
    active = maximum = calls = 0

    def request(*_: object) -> dict[str, object]:
        nonlocal active, maximum, calls
        with guard:
            active += 1
            maximum = max(maximum, active)
            calls += 1
        sleep(0.01)
        with guard:
            active -= 1
        return {"sequence": calls, "session_id": "test"}

    def response(*_: object) -> BytesValue:
        def available() -> None:
            assert gate.acquire(timeout=1)
            gate.release()

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(available).result(timeout=2)
        return BytesValue(value=b"checked")

    coordinator = SimpleNamespace(
        _submission_decode_lock=gate,
        _request=request,
        _active_submissions=set(),
        _admission=Condition(),
        _admission_closed=False,
    )
    monkeypatch.setattr(coordinator_submission, "_validate_submission", lambda *_: None)
    monkeypatch.setattr(
        coordinator_submission,
        "_submission",
        lambda *_: SimpleNamespace(coordinator=coordinator, value={}),
    )
    monkeypatch.setattr(coordinator_submission, "_policy_rejection", lambda *_: "hard_policy_lag")
    monkeypatch.setattr(coordinator_submission, "_previously_accepted", lambda *_: False)
    monkeypatch.setattr(coordinator_submission, "_reject_policy", response)
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(
            executor.map(lambda _: coordinator_submission.submit(coordinator, None, None), range(6))
        )
    assert not coordinator._active_submissions
    assert maximum == 1
    assert calls == 6
    assert all(result.value == b"checked" for result in results)
