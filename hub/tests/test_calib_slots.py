"""X-KF-Slot: the reference phone's calibration slots match protocol/testvectors/calib_slots.json.

The same file is replayed by the Android :core test CalibSlotVectorsTest, so the Python reference
phones (sim, virtual phone) and the Android app upload with identical slot numbers.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from kifive_hub import protocol as P
from kifive_hub.net import phone as ref
from kifive_hub.net.phone import PhoneClient

TV = Path(__file__).resolve().parents[2] / "protocol" / "testvectors"
DATA = json.loads((TV / "calib_slots.json").read_text())


def _generator():
    spec = importlib.util.spec_from_file_location("generate_calib_slots", TV / "generate_calib_slots.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constants_match_the_vectors() -> None:
    assert DATA["ping_window"] == ref.SLOT_PINGS == 64
    assert DATA["restart_ns"] == ref.CALIB_SLOT_RESTART_NS


@pytest.mark.parametrize("case", DATA["cases"], ids=[c["name"] for c in DATA["cases"]])
def test_reference_phone_replays_the_vectors(case: dict) -> None:
    ph = PhoneClient("00000000000000a1", "x", ("127.0.0.1", 9))
    ph.config["calib_interval_ms"] = case["calib_interval_ms"]
    ph.last_calib_slot = case["last_slot"]
    for i, ev in enumerate(case["events"]):
        if "ping" in ev:
            ph.note_ping(*ev["ping"])
            continue
        assert ph.hub_offset_ns() == ev["offset_ns"], f"offset at event {i}"
        k = ph.calib_slot(ev["t_eff_ns"], case["frame_period_ns"])
        assert k == ev["slot"], f"slot at event {i}"
        if k is not None:
            ph.last_calib_slot = k


def test_answered_pings_feed_the_estimate() -> None:
    """The live path (_answer_ping) records the same offsets as note_ping."""
    ph = PhoneClient("00000000000000a1", "x", ("127.0.0.1", 9))
    ph._running = True                                   # no socket: the pong is not sent
    ph._answer_ping(P.SyncPing(1, 1_000), 5_000)
    ph._answer_ping(P.SyncPing(2, 2_000), 5_500)
    assert ph.hub_offset_ns() == 3_500


def test_vector_file_is_up_to_date() -> None:
    """calib_slots.json is what the current reference produces (regenerate with
    hub/.venv/bin/python protocol/testvectors/generate_calib_slots.py)."""
    gen = _generator()
    assert gen.render(gen.build()) == (TV / "calib_slots.json").read_text()


def test_vectors_cover_the_rules() -> None:
    names = {c["name"] for c in DATA["cases"]}
    for need in ("no_ping_free_running", "boundaries_30fps", "negative_hub_estimate", "ping_window_64",
                 "offset_rise_no_duplicate", "last_slot_given", "hub_clock_went_back", "hub_reboot"):
        assert need in names
    by = {c["name"]: c for c in DATA["cases"]}
    slots = [e["slot"] for e in by["boundaries_30fps"]["events"] if "t_eff_ns" in e]
    assert slots == [None, 1, None, None, 2, 3, None, 4]
    slots = [e["slot"] for e in by["offset_rise_no_duplicate"]["events"] if "t_eff_ns" in e]
    assert slots == [1000, None, 1001, 1003]                # slot 999 is not uploaded after slot 1000
    slots = [e["slot"] for e in by["hub_clock_went_back"]["events"] if "t_eff_ns" in e]
    assert slots == [None, None, 49_991, 49_992, 50_001]
