#!/usr/bin/env python3
"""Generate calib_slots.json: the hub-time slots of synchronised calibration uploads (X-KF-Slot).

Unlike generate.py, this file is produced by the Python *reference phone*
(`kifive_hub.net.phone.PhoneClient.calib_slot`, used by `kifive-hub sim` and `virtual-phone`),
so the hub must be installed: `hub/.venv/bin/python protocol/testvectors/generate_calib_slots.py`.
The Android phone (`app.kifive.capture.core.sync.HubTimeEstimator` + `CalibSlotPicker`) must
produce the same slots: `CalibSlotVectorsTest` (android :core) and `hub/tests/test_calib_slots.py`
replay every case. Each case starts with a fresh phone (no ping) whose last used slot is
`last_slot`; its events run in order:

* `{"ping": [t_hub_send_ns, t_phone_recv_ns]}`: a SYNC_PING received by the phone;
* `{"t_eff_ns": t, "offset_ns": o, "slot": k}`: a camera frame with effective capture time
  `t = capture_ts + exposure/2 + skew/2` (phone clock, integer ns). `o` is the phone's hub offset
  estimate (min of `t_phone_recv - t_hub_send` over the last `ping_window` pings, null before the
  first ping) and `k` the slot to upload the frame with (`X-KF-Slot`), or null: not uploaded (no
  ping yet: free-running timer; not the frame of its slot; slot not newer than the last one used).
  A non-null `k` becomes the last used slot (uploaded or skipped because the uploader is busy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "calib_slots.json"

MS = 1_000_000


def _phone(interval_ms: int, last_slot: int | None):
    from kifive_hub.net.phone import PhoneClient

    ph = PhoneClient("00000000000000a1", "reference", ("127.0.0.1", 9))
    ph.config["calib_interval_ms"] = interval_ms
    ph.last_calib_slot = last_slot
    return ph


def _case(name: str, note: str, interval_ms: int, frame_period_ns: int, events: list,
          last_slot: int | None = None) -> dict:
    """Run the reference phone over ``events`` (("ping", t_hub, t_phone) / ("frame", t_eff))."""
    ph = _phone(interval_ms, last_slot)
    out = []
    for ev in events:
        if ev[0] == "ping":
            ph.note_ping(ev[1], ev[2])
            out.append({"ping": [int(ev[1]), int(ev[2])]})
        else:
            t = int(ev[1])
            k = ph.calib_slot(t, frame_period_ns)
            if k is not None:
                ph.last_calib_slot = k
            out.append({"t_eff_ns": t, "offset_ns": ph.hub_offset_ns(), "slot": k})
    return {"name": name, "note": note, "calib_interval_ms": interval_ms, "frame_period_ns": frame_period_ns,
            "last_slot": last_slot, "events": out}


def _pings(n: int, t0_hub: int, step: int, offset: int, delay) -> list:
    return [("ping", t0_hub + i * step, t0_hub + i * step + offset + delay(i)) for i in range(n)]


def build() -> dict:
    from kifive_hub.net import phone as ref

    cases = []

    cases.append(_case(
        "no_ping_free_running", "before the first ping the phone uploads on a timer without X-KF-Slot",
        250, 16_666_666, [("frame", 123_456_789), ("frame", 5_000_000_000)]))

    # a phone 7000 s ahead of the hub, 1 ms base delay + a fixed jitter pattern; 60 fps for 2.2 s
    off = 7_000_000_000_000
    ev = _pings(80, 10_000_000_000, 100 * MS, off, lambda i: MS + (i * 7919) % 5000 * 1000)
    phase = 3_210_987
    ev += [("frame", 18_000_000_000 + off + phase + (i * 1_000_000_000) // 60) for i in range(132)]
    cases.append(_case("steady_60fps", "one upload per 250 ms slot, the frame within half a frame period",
                       250, 1_000_000_000 // 60, ev))

    # exact boundaries at 30 fps: |hub_est - k*I| <= frame_period / 2 (integer division: 16666666)
    I = 250 * MS
    ev = [("ping", 1_000_000_000, 1_000_000_000 + 42)]                  # offset 42 ns
    for est in (I - 16_666_667, I - 16_666_666, I + 16_666_666, 2 * I + 16_666_667, 2 * I + 16_666_666,
                3 * I - 16_666_666, 3 * I, 4 * I + 16_666_666):
        ev.append(("frame", est + 42))
    cases.append(_case("boundaries_30fps", "half a frame period (16666666 ns) in, one ns more out; one frame per slot",
                       250, 1_000_000_000 // 30, ev))

    # hub estimate below zero (phone clock behind the hub's): floor, half rounds up; a frame period
    # longer than the interval so that every frame qualifies
    ev = [("ping", 5_000_000_000_000, 1_000)]                           # offset 1000 - 5e12
    o = 1_000 - 5_000_000_000_000
    for est in (-1_200_000_000, -375_000_001, -375_000_000, -125_000_001, -125_000_000, -1, 0, 124_999_999,
                125_000_000):
        ev.append(("frame", est + o))
    cases.append(_case("negative_hub_estimate", "slot = floor(est / I + 0.5) for est < 0 (floorDiv)",
                       250, 300 * MS, ev))

    # the offset is the minimum over the last 64 pings: the fast ping leaves the window after 64 more
    o = -2_500_000_000
    ev = [("ping", 100 * MS, 100 * MS + o + 200_000)]                   # the fastest ping (0.2 ms)
    ev += [("ping", (101 + i) * MS * 10, (101 + i) * MS * 10 + o + 3 * MS) for i in range(62)]
    ev.append(("frame", 2_000_000_000 + o + 200_000))                   # 63 pings: offset o + 0.2 ms
    ev.append(("ping", 1_000_000_000, 1_000_000_000 + o + 3 * MS))      # 64th: the fast one is still in
    ev.append(("frame", 2_300_000_000 + o + 200_000))
    ev.append(("ping", 1_010_000_000, 1_010_000_000 + o + 2_999_999))   # 65th: the fast one drops out,
    ev.append(("frame", 2_500_000_000 + o + 2_999_999))                 # this slightly faster one is the min
    cases.append(_case("ping_window_64", "offset = min(t_phone_recv - t_hub_send) over the last 64 pings",
                       100, 1_000_000_000 // 60, ev))

    # the offset rises by 22 ms (a fast ping left the window): the estimate goes back into the
    # previous 10 ms slot, which must not be uploaded twice
    o = 123_456_789_000
    ev = [("ping", 1_000 * MS, 1_000 * MS + o)]
    ev += [("ping", (1_001 + i) * MS, (1_001 + i) * MS + o + 22 * MS) for i in range(63)]
    ev.append(("frame", 10_000 * MS + o))                               # slot 1000 (offset o)
    ev.append(("ping", 1_100 * MS, 1_100 * MS + o + 22 * MS))           # offset o + 22 ms
    ev.append(("frame", 10_000 * MS + o + 16_666_666))                  # est 9.994667 s: slot 999 again -> no
    ev.append(("frame", 10_000 * MS + o + 33_333_333))                  # est 10.011333 s: slot 1001
    ev.append(("frame", 10_000 * MS + o + 50_000_000))                  # est 10.028 s: slot 1003
    cases.append(_case("offset_rise_no_duplicate", "a slot is only taken when it is newer than the last one",
                       10, 16_666_666, ev))

    ev = [("ping", 0, 0)]
    for k in (990, 1_000, 1_001, 1_001, 1_002, 1_010):
        ev.append(("frame", k * 100 * MS + 3 * MS))
    cases.append(_case("last_slot_given", "slots up to the last one used (1000) are not taken again",
                       100, 1_000_000_000 // 60, ev, last_slot=1_000))

    restart_slots = ref.CALIB_SLOT_RESTART_NS // (250 * MS)
    ev = [("ping", 0, 0)]
    for k in (49_993, 50_000 - restart_slots, 50_000 - restart_slots - 1, 50_000 - restart_slots, 50_001):
        ev.append(("frame", k * 250 * MS - 5 * MS))
    cases.append(_case("hub_clock_went_back",
                       "a slot more than 2 s before the last one restarts the sequence (hub restarted); "
                       "up to 2 s back is a repeat",
                       250, 1_000_000_000 // 60, ev, last_slot=50_000))

    # realistic hub PC reboot: the hub clock restarts near zero. The old pings keep the old offset
    # until they have left the 64-ping window, then the slots restart
    o_old = 3_100_000_000_000_000 - 86_000_000_000_000                  # phone 36 days, hub 1 day
    t_ph = 3_100_000_000_000_000
    ev = [("ping", t_ph - o_old - 2 * MS, t_ph - 2 * MS + 0) for _ in range(1)]
    ev += [("ping", t_ph - o_old + i * 100 * MS, t_ph + i * 100 * MS + 2 * MS) for i in range(63)]
    ev += [("frame", t_ph + 6_400 * MS + (i * 1_000_000_000) // 30) for i in range(20)]
    hub_new = 5_000_000_000                                             # 5 s after the reboot
    t_ph2 = t_ph + 60_000 * MS
    ev += [("ping", hub_new + i * 100 * MS, t_ph2 + i * 100 * MS + 2 * MS) for i in range(64)]
    ev += [("frame", t_ph2 + 6_400 * MS + (i * 1_000_000_000) // 30) for i in range(20)]
    cases.append(_case("hub_reboot", "after a hub reboot the slots restart once the old pings have left the window",
                       250, 1_000_000_000 // 30, ev))

    # odd interval and the CONFIG extremes (10 ms, 60 s), real elapsedRealtime magnitudes, 120 fps
    o = 2_999_913_579_246_802
    ev = [("ping", 86_400_000_000_000 + i * 99_991_007, 86_400_000_000_000 + i * 99_991_007 + o + 1_300_000 + (i * 104_729) % 900_000)
          for i in range(70)]
    t0 = 86_400_000_000_000 + 7_000_000_000 + o + 1_234_567
    ev += [("frame", t0 + (i * 1_000_000_000) // 120 + 2_000_000 + 8_250_000) for i in range(150)]
    cases.append(_case("interval_333ms_120fps", "odd interval, large clock values, exposure + skew in t_eff",
                       333, 1_000_000_000 // 120, ev))
    ev = [("ping", 0, 777)]
    ev += [("frame", 777 + 40_000_000 + (i * 1_000_000_000) // 60) for i in range(12)]
    cases.append(_case("interval_10ms_60fps", "interval shorter than a frame: every frame is a new slot",
                       10, 1_000_000_000 // 60, ev))
    ev = [("ping", 0, -9_000)]
    ev += [("frame", -9_000 + 59_990 * MS + (i * 1_000_000_000) // 24) for i in range(8)]
    ev += [("frame", -9_000 + 120_000 * MS + 20 * MS + (i * 1_000_000_000) // 24) for i in range(4)]
    cases.append(_case("interval_60000ms_24fps", "the longest interval", 60_000, 1_000_000_000 // 24, ev))

    return {
        "description": ("Hub-time slots of calibration uploads (X-KF-Slot, SPEC 9 step 2), produced by the Python "
                        "reference phone kifive_hub.net.phone.PhoneClient.calib_slot; see generate_calib_slots.py"),
        "ping_window": ref.SLOT_PINGS,
        "restart_ns": ref.CALIB_SLOT_RESTART_NS,
        "cases": cases,
    }


def render(data: dict) -> str:
    """JSON with one event per line (stable, diff-friendly)."""
    lines = ["{"]
    for key in ("description", "ping_window", "restart_ns"):
        lines.append(f"  {json.dumps(key)}: {json.dumps(data[key])},")
    lines.append('  "cases": [')
    for ci, c in enumerate(data["cases"]):
        lines.append("    {")
        for key in ("name", "note", "calib_interval_ms", "frame_period_ns", "last_slot"):
            lines.append(f"      {json.dumps(key)}: {json.dumps(c[key])},")
        lines.append('      "events": [')
        for ei, e in enumerate(c["events"]):
            sep = "," if ei + 1 < len(c["events"]) else ""
            lines.append(f"        {json.dumps(e, separators=(', ', ': '))}{sep}")
        lines.append("      ]")
        lines.append("    }" + ("," if ci + 1 < len(data["cases"]) else ""))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    try:
        data = build()
    except ImportError as e:
        sys.exit(f"needs the hub package (pip install -e hub): {e}")
    OUT.write_text(render(data))
    for c in data["cases"]:
        frames = [e for e in c["events"] if "t_eff_ns" in e]
        print(f"{c['name']:28s} {len(frames):4d} frames {sum(e['slot'] is not None for e in frames):4d} slots")


if __name__ == "__main__":
    main()
