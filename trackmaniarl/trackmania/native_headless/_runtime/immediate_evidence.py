"""Reconstruct and check current-input state from recorded frames and POST events."""

from __future__ import annotations

import struct
from typing import Any

from trackmaniarl.trackmania.native_headless._runtime import env, features
from trackmaniarl.trackmania.native_headless._runtime.shapes import QualifyReaderSpec
from trackmaniarl.trackmania.native_headless._runtime.wire import immediate_input
from trackmaniarl.trackmania.native_headless.config import IMMEDIATE_RESET_PROFILE

SCHEDULE = "current-record-before-load/v1"


def physical_state(packet: dict[str, Any], *, terminal: bool = False) -> dict[str, Any]:
    raw = bytes.fromhex(packet["boundaryHex"])
    state, native_t = env.qualify_post(raw, packet["pid"], packet["meta"])
    actual = features.native16(state)
    reader = None if terminal else bytes.fromhex(packet["readerHex"])
    current = (
        None
        if reader is None
        else env.qualify_reader(
            QualifyReaderSpec(raw=reader, pid=packet["pid"], meta=packet["meta"], anchor=native_t)
        )
    )
    return {
        "schema": "tmrl.native-immediate-state/v1",
        "resetProfile": IMMEDIATE_RESET_PROFILE,
        "inputSchedule": SCHEDULE,
        "nativeT": native_t,
        "native76Hex": state.hex(),
        "physical": actual,
        "appliedSGB": [actual["steer"], actual["gas"], actual["brake"]],
        "readerHex": None if reader is None else reader.hex(),
        "currentRecordSGB": current,
        "currentRecordIndex": None if reader is None else env.u(reader, 112),
        "currentRecordProvenance": "unissued literal record; replaced before next input load",
        "pendingSGB": None,
        "featureProfile": None,
        "features": None,
        "epoch": packet["epoch"],
    }


def qualify_immediate(  # noqa: PLR0913
    packet: dict[str, Any], before: dict[str, Any], action: int, n: int
) -> list[bytes]:
    """Join exact receipt, channel-only audits, own POSTs and response epochs."""
    return _qualify_immediate(
        packet, before, action, n, [struct.pack("<3f", *v) for v in features.action_sgb(action)[:n]]
    )


def qualify_continuous_immediate(  # noqa: PLR0913
    packet: dict[str, Any], before: dict[str, Any], action: Any, n: int
) -> list[bytes]:
    """Verify exact wire and POST records; separate physics qualification is required."""
    from trackmaniarl.trackmania.native_headless._runtime.continuous import ContinuousControl

    if type(action) is not ContinuousControl or type(n) is not int or not 1 <= n <= 5:
        raise ValueError("continuous control and one to five native ticks required")
    return _qualify_immediate(
        packet, before, action.receipt_identity(), n, [action.wire_record()] * n
    )


def _qualify_immediate(  # noqa: PLR0913
    packet: dict[str, Any], before: dict[str, Any], action: Any, n: int, afters: list[bytes]
) -> list[bytes]:
    """Common wire evidence verification; action identity and bytes are explicit."""
    env.require(packet["profile"] == immediate_input.PROFILE_ID, "V7 runtime profile required")
    pid, meta = packet["pid"], packet["meta"]
    reader = bytes.fromhex(before["readerHex"])
    anchor, p = before["nativeT"], env.u(reader, 112)
    env.qualify_reader(QualifyReaderSpec(raw=reader, pid=pid, meta=meta, anchor=anchor))
    a = packet["authorization"]
    env.require(
        (a["anchor"], a["ownP"], a["first"], a["n"], a["actionId"], a["epoch"])
        == (anchor, p, p, n, action, before["epoch"]),
        "V7 action/anchor/current-index/epoch binding",
    )
    env.require(
        len(afters) == n and all(len(value) == 12 for value in afters), "V7 requested channel bytes"
    )
    originals = [bytes.fromhex(v) for v in a["originalRecordHex"]]
    env.require(len(originals) == n and all(len(v) == 32 for v in originals), "V7 original records")
    befores = [v[4:16] for v in originals]
    receipt = bytes.fromhex(a["receiptHex"])
    env.require(
        receipt
        == struct.pack("<4I", p, p, n, 2)
        + b"".join(x + y for x, y in zip(befores, afters, strict=True))
        + bytes(144 - n * 24),
        "V7 exact accepted current-record receipt",
    )
    eof, stage = packet["eof"], packet["eofStage"]
    env.require(
        type(eof) is bool and (stage in ("boundary", "reader") if eof else stage is None),
        "V7 EOF stage",
    )
    if eof:
        error = packet["receiveError"]
        env.require(
            error["reason"].startswith("EOFError:")
            and error["currentResponseBytes"] == 0
            and error["currentResponseHex"] == "",
            "V7 only a zero-tail socket EOF may be terminal",
        )
    ack = not eof or stage == "reader"
    wanted = [(6, a["sequence"], n, before["epoch"])]
    if ack:
        wanted.append((1, a["sequence"], n, before["epoch"] + 1))
    if not eof:
        wanted.append((3, a["sequence"] + 1, 0, before["epoch"] + 2))
    frames = [bytes.fromhex(v) for v in packet["responseFramesHex"]]
    env.require(len(frames) == len(wanted), "V7 response count")
    for frame, want in zip(frames, wanted, strict=True):
        d = immediate_input.decode_v7_response(
            frame, allow_continuous_pedals=isinstance(action, dict)
        )
        env.require(
            (d["kind"], d["sequence"], d["iterations"], d["epoch"]) == want, "V7 response sequence"
        )
        env.require(d["event"]["pid"] == pid, "V7 response owner")
    env.require(frames[0][32:288] == reader and frames[0][288:] == receipt, "V7 commit frame join")
    env.require(
        packet["epoch"] == before["epoch"] + (2 if not eof else 1 if ack else 0), "V7 epoch advance"
    )
    if ack:
        env.require(frames[1][32:288].hex() == packet["boundaryHex"], "V7 ACK endpoint join")
    if not eof:
        env.require(frames[-1][32:288].hex() == packet["readerHex"], "V7 next reader join")
        next_reader = bytes.fromhex(packet["readerHex"])
        env.require(env.u(next_reader, 112) == p + n, "V7 exactly consumed current records")
    audits = [bytes.fromhex(v) for v in a["auditEventHex"]]
    env.require(len(audits) == n, "V7 one actual audit per write")
    hits = set()
    for j, audit in enumerate(audits):
        env.require(len(audit) == 256 and audit[:8] == b"TMAUD003", "V7 audit format")
        env.require(
            tuple(
                env.u(audit, o)
                for o in (8, 12, 16, 20, 176, 180, 184, 188, 200, 204, 208, 212, 248, 252)
            )
            == (256, 2, pid, pid, p, p + j, n, anchor, a["sequence"], 1, p, 12, n, j),
            "V7 own audit identity/sequence/indices",
        )
        env.require(
            env.q(audit, 192) == before["epoch"]
            and env.q(audit, 216) == meta["input_base"]
            and env.q(audit, 232) == meta["input_base"] - 4 + (p + j) * 32
            and env.q(audit, 240) == meta["input_base"] - 4 + p * 32,
            "V7 exact audit epoch/address joins",
        )
        old, new = audit[40:72], audit[72:104]
        env.require(
            old == originals[j]
            and new[:4] == old[:4]
            and new[16:] == old[16:]
            and new[4:16] == afters[j],
            "V7 channel-only record writes",
        )
        env.require(
            audit[104:136] == reader[152:184]
            and audit[136:140] == reader[152:156]
            and audit[140:152] == afters[0]
            and audit[152:168] == reader[168:184],
            "V7 current record before/after",
        )
        env.require(
            audit[168:172] == befores[j][:4] and audit[172:176] == afters[j][:4], "V7 shadow join"
        )
        env.require(env.q(audit, 24) not in hits, "V7 duplicate audit hit")
        hits.add(env.q(audit, 24))
    events = [bytes.fromhex(v) for v in a["nativeEventHex"]]
    env.require(
        0 < len(events) <= n and (eof or len(events) == n), "V7 completed actual interval count"
    )
    env.require(not ack or len(events) == n, "V7 every ACKed interval must have a POST")
    for j, post in enumerate(events):
        _, t = env.qualify_post(post, pid, meta)
        gas, brake, steer = struct.unpack_from("<3f", post, 88)
        env.require(
            t == anchor + (j + 1) * 10 and struct.pack("<3f", steer, gas, brake) == afters[j],
            "V7 actual applied POST controls/grid",
        )
        env.require(env.q(post, 24) not in hits, "V7 duplicate POST hit")
        hits.add(env.q(post, 24))
    env.require(bytes.fromhex(packet["boundaryHex"]) == events[-1], "V7 latest actual endpoint")
    return events
