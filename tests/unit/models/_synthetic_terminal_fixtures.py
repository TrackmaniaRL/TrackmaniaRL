"""Artificial protocol records built from zero-filled buffers for parser tests.

These data are not a game capture or evidence of physical behavior.
"""

from struct import pack_into

from trackmaniarl.trackmania.native_headless.full_qr.vehicle_capture import PRODUCER_RVA

PID = 123
META = {
    "module_slide": 0x10000000,
    "participant": 0x40000000,
    "sim": 0x50000000,
    "controller": 0x60000000,
    "vehicle": 0x30000000,
}


def goal_facts(callback: int = 28490, event: int = 28505, dispatch: int = 28500) -> bytes:
    manager, table, table_owner, map_pointer = 0x70000000, 0x73000000, 0x74000000, 0x75000000
    writer = [bytearray(512), bytearray(512)]
    for i, row in enumerate(writer):
        row[:8] = b"TMWP0001"
        pack_into("<4I", row, 8, 512, 1, PID, PID)
        pack_into("<Q", row, 24, i + 1)
        pack_into(
            "<IIQQII",
            row,
            32,
            i,
            (0x1216411, 0x12167D6)[i],
            META["sim"],
            META["controller"],
            callback,
            (1231, 799)[i],
        )
        pack_into("<QQ4I", row, 248, META["participant"], META["participant"], 10, 11, 2200, 2200)
    a, b = writer
    regs = [0] * 23
    for i, value in {
        8: manager,
        9: META["participant"],
        12: event,
        14: dispatch,
        10: manager,
        1: 1,
    }.items():
        regs[i] = value
    pack_into("<23Q", a, 64, *regs)
    pack_into("<QQ", a, 360, manager, META["module_slide"] + 0x11FBA27)
    pack_into("<QQ", a, 392, 0x71000000, META["module_slide"] + 0x120AC95)
    pack_into("<II", a, 416, 0, dispatch)
    pack_into("<I", a, 440, 123456)
    pack_into("<I", a, 456, event)
    pack_into("<4Q", a, 464, 0x72000000, manager, 0x120AC95, 0x71000000)
    pack_into("<III", b, 288, 0, event, 1)
    for offset, selector in ((416, 10), (448, 11)):
        pack_into("<6I", b, offset, 12, selector, 0, 1, event, 0)
    rows = []
    for i, wr in enumerate(writer):
        row = bytearray(768)
        row[:8] = b"TMGF0001"
        pack_into("<4I", row, 8, 768, 1, PID, PID)
        pack_into("<QII", row, 24, i + 1, i, callback)
        pack_into("<4Q", row, 40, manager, table_owner, table, map_pointer)
        pack_into("<4I", row, 72, 0, 1, event, dispatch)
        pack_into("<3Q", row, 88, META["participant"], META["sim"], META["controller"])
        pack_into("<Q", row, 112, table)
        row[120:124] = b"Goal"
        row[120 + 0x51] = 1
        row[240:752] = wr
        pack_into("<Q", row, 752, META["module_slide"])
        rows.append(row)
    return bytes(rows[0] + rows[1])


def goal_receipt(clock: int, event: int | None = None) -> bytes:
    row = bytearray(96)
    row[:8] = b"TMGR0001"
    pack_into("<4I", row, 8, 96, 1, PID, PID)
    pack_into("<QII", row, 24, (clock - 2190) // 10 + 1, clock, 0)
    pack_into("<QII", row, 40, int(event is not None), event or 0, int(event is not None))
    pack_into(
        "<4Q", row, 56, META["participant"], META["vehicle"], META["sim"], META["module_slide"]
    )
    return bytes(row)


def vehicle(clock: int) -> bytes:
    raw = bytearray(1280)
    raw[:8] = b"TMVH0001"
    pack_into("<4I", raw, 8, 1280, 1, PID, PID)
    seq = (clock - 2190) // 10 + 1
    pack_into("<QII", raw, 24, seq, clock, 0 if seq == 1 else 10)
    pack_into("<3Q", raw, 40, META["participant"], META["vehicle"], 0)
    pack_into("<I", raw, 204, 1)
    pack_into("<I", raw, 220, clock)
    pack_into("<9f", raw, 208 + 0x2C, 1, 0, 0, 0, 1, 0, 0, 0, 1)
    for wheel in range(4):
        raw[208 + 0xB8 + wheel * 0x2C] = 16
        pack_into("<I", raw, 208 + 0xD0 + wheel * 0x2C, 4)
    pack_into("<I", raw, 1240, PRODUCER_RVA)
    pack_into("<4I", raw, 1248, *([clock] * 4))
    pack_into("<2Q", raw, 1264, META["vehicle"] + 0x848, META["module_slide"] + PRODUCER_RVA)
    return bytes(raw)
