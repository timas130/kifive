"""Two slow phones with irregular frames (as measured in a real take, see irregular_sim.py): a still
actor must not flicker to gray, dropouts of one phone are bridged, tracking that is really lost is
still shown, good phones are not less accurate; and tools/replay_benchmark.py on a recording."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from kifive_hub import layouts as Lay
from kifive_hub import protocol as P
from kifive_hub.engine import EngineConfig
from kifive_hub.recorder import RecordingWriter

import irregular_sim as I
import synth_helpers as H

LAYOUT = Lay.COCO_WHOLEBODY
BODY17 = list(range(17))
#: The rules before adaptive sampling: limits from the median interval, one-frame hold, no
#: single-view continuation, delay at most 150 ms, no debounce of the gray state.
CLASSIC = dict(delay_max_ms=150.0, interp_gap_hi_factor=0.0, hold_hi_factor=0.0, single_view_max_ms=0.0,
               observed_debounce_ms=0.0)


def _cams(step_deg: float, seed: int = 0):
    return H.make_cameras(2, radius=3.0, start_deg=-90.0, step_deg=step_deg, seed=seed)


def _jitter_mm(results, after_s: float = 2.0) -> float:
    """RMS tick-to-tick displacement of the body-17 output joints (mm)."""
    J = np.array([r.joints_w[BODY17] for t, r in results if t >= after_s])
    return float(np.sqrt(np.nanmean(np.sum(np.diff(J, axis=0) ** 2, axis=2)))) * 1000.0


@pytest.mark.parametrize("step_deg", [30.0, 90.0])
def test_still_actor_with_two_irregular_phones_never_turns_gray(step_deg):
    """The user's report: "even if I stand still the tracking flickers to gray every now and then".
    Two 15 fps phones whose person detector stalls them for ~330 ms every ~2 s, 100-150 ms latency."""
    actor = H.Actor(LAYOUT, seed=1, speed=0.0)
    eng, res = I.run_irregular(_cams(step_deg), actor, duration_s=12.0, seed=0)
    g = I.gray_stats(res)
    E = I.joint_errors(actor, res)
    jit = _jitter_mm(res)
    print(f"\n{step_deg:.0f} deg: all observed {g['all_observed']:.3f}, transitions {g['transitions']}, error mean "
          f"{np.nanmean(E) * 100:.2f} cm max {np.nanmax(E) * 100:.2f} cm, jitter {jit:.2f} mm, "
          f"delay {res[-1][1].delay_ns / 1e6:.0f} ms")
    assert g["ticks"] > 550
    assert g["all_observed"] == 1.0 and g["transitions"] == 0
    assert np.isfinite(E).all()                                   # every body joint valid every tick
    assert np.nanmean(E) < 0.015 and np.nanmax(E) < 0.06
    assert jit < 4.0
    st = eng.stats()
    assert 200.0 < st["delay_ms"] <= 250.0
    ds = eng.device_stats()
    assert all(d["irregular"] and d["interval_ms"]["long"] >= 2 for d in ds.values())
    if step_deg == 30.0:
        # the classic rules flicker on the same input (the bug this test guards against)
        _, old = I.run_irregular(_cams(step_deg), actor, duration_s=12.0, seed=0,
                                 cfg=EngineConfig.from_dict(CLASSIC))
        go = I.gray_stats(old)
        assert go["any_gray"] > 0.1 and go["transitions"] > 20, go


def test_moving_actor_with_two_irregular_phones():
    actor = H.Actor(LAYOUT, seed=1, speed=0.5)
    eng, res = I.run_irregular(_cams(90.0, seed=1), actor, duration_s=12.0, seed=1)
    g = I.gray_stats(res)
    E = I.joint_errors(actor, res)
    print(f"\nmoving: all observed {g['all_observed']:.3f}, error mean {np.nanmean(E) * 100:.2f} cm, "
          f"p95 {np.nanpercentile(E, 95) * 100:.2f} cm, max {np.nanmax(E) * 100:.2f} cm")
    assert g["any_gray"] < 0.01
    assert np.isfinite(E).mean() > 0.99
    assert np.nanmean(E) < 0.02 and np.nanpercentile(E, 95) < 0.06 and np.nanmax(E) < 0.25


def test_both_phones_stalling_together_is_bridged_by_the_held_frames():
    """Both phones send nothing for 300 ms at the same time (detector stalls in phase): no fresh
    view for any joint, so the stale held frames are triangulated (a frozen pose), not dropped."""
    actor = H.Actor(LAYOUT, seed=1, speed=0.0)
    phones = [I.SlowPhone(np.random.default_rng(k), det_period_s=0) for k in range(2)]
    out = [(4.0, 4.3), (7.0, 7.3)]
    eng, res = I.run_irregular(_cams(60.0), actor, duration_s=10.0, seed=2, phones=phones,
                               dropouts={0: out, 1: out})
    g = I.gray_stats(res)
    E = I.joint_errors(actor, res)
    assert g["all_observed"] == 1.0 and g["transitions"] == 0
    assert np.nanmax(E) < 0.05


def test_a_phone_that_stops_is_not_continued_forever():
    """Phone 1 stops at 5 s: its joints follow phone 0 from one view for at most single_view_max_ms,
    then they are invalid and the bones turn gray (lost tracking is shown, nothing runs away)."""
    actor = H.Actor(LAYOUT, seed=1, speed=0.3)
    cfg = EngineConfig()
    phones = [I.SlowPhone(np.random.default_rng(k), det_period_s=0) for k in range(2)]    # no stalls
    eng, res = I.run_irregular(_cams(60.0), actor, duration_s=8.0, seed=3, phones=phones,
                               dropouts={1: [(5.0, 99.0)]})
    t = np.array([r.timestamp_ns for _, r in res]) / 1e9 - 1000.0
    single = np.array([r.single_view[BODY17].mean() for _, r in res])
    valid = np.array([r.valid[BODY17].mean() for _, r in res])
    # phone 1's last frame (< 5.0 s) can be held / continued: valid until ~5.0 + 0.5 s (+ filter hold)
    limit = 5.0 + cfg.single_view_max_ms / 1e3 + cfg.hold_missing_ms / 1e3 + 0.05
    assert valid[(t > 4.0) & (t < 5.2)].min() == 1.0
    assert single[(t > 5.2) & (t < 5.4)].min() > 0.9
    assert valid[t > limit].max() == 0.0
    g = I.gray_stats([(tt, r) for tt, r in res if r.timestamp_ns / 1e9 - 1000.0 > limit + 0.1], after_s=0.0)
    assert g["ticks"] > 60 and g["all_observed"] == 0.0
    # while continued, the joints stay close to the truth (the actor moves slowly)
    E = I.joint_errors(actor, [(tt, r) for tt, r in res if 5.2 < r.timestamp_ns / 1e9 - 1000.0 < 5.45], after_s=0.0)
    assert np.nanmax(E) < 0.15


def _lossy_run(cfg: EngineConfig, n_cams: int, seed: int) -> np.ndarray:
    """Good 60 fps phones (30 ms latency) that lose bursts of 1-5 frames (~6 % loss), moving actor:
    body-17 errors after 1.5 s."""
    rng = np.random.default_rng(seed)
    cams = H.make_cameras(n_cams, step_deg=360.0 / n_cams, seed=seed)
    phones = [I.RegularPhone(rng, loss=0.02) for _ in cams]
    actor = H.Actor(LAYOUT, seed=seed + 1, speed=1.0)
    eng, res = I.run_irregular(cams, actor, duration_s=6.0, cfg=cfg, seed=seed, phones=phones, noise_px=1.0)
    E = I.joint_errors(actor, res, after_s=1.5)
    assert np.isfinite(E).all()
    return E


@pytest.mark.parametrize("n_cams,seed", [(3, 0), (4, 7)])
def test_good_phones_with_packet_loss_are_not_less_accurate(n_cams, seed):
    E = _lossy_run(EngineConfig(), n_cams, seed)
    E0 = _lossy_run(EngineConfig.from_dict(CLASSIC), n_cams, seed)
    print(f"\n{n_cams} cams: error mean {E.mean() * 100:.3f} cm (classic {E0.mean() * 100:.3f}), "
          f"p95 {np.quantile(E, 0.95) * 100:.3f} ({np.quantile(E0, 0.95) * 100:.3f})")
    assert E.mean() <= E0.mean() * 1.02 and np.quantile(E, 0.95) <= np.quantile(E0, 0.95) * 1.02


# ------------------------------------------------------------------------------- replay benchmark
def _irregular_recording(path: Path, actor: H.Actor, cams, seconds: float = 8.0, seed: int = 0) -> None:
    """A .kfrec of two slow phones (phone clock = hub clock: the clock state in the header is a set
    of zero-offset pongs)."""
    rng = np.random.default_rng(seed)
    t0 = 1_000_000_000_000
    recs: list[tuple[int, bytes]] = []
    clocks = {}
    for i, cam in enumerate(cams):
        clocks[cam.device_id] = [[t0 - 10_000_000_000 + k * 100_000_000, t0 - 10_000_000_000 + k * 100_000_000 + 1_000_000,
                                  t0 - 10_000_000_000 + k * 100_000_000 + 1_000_000,
                                  t0 - 10_000_000_000 + k * 100_000_000 + 2_000_000] for k in range(20)]
        ph = I.SlowPhone(rng, det_period_s=(1.85, 2.2)[i])
        for seq, (tc, ta) in enumerate(ph.frames(t0, t0 + int(seconds * 1e9))):
            pkt = I.frame_packet(cam, actor, tc, seq, rng)
            pkt.capture_ts_ns = tc - pkt.exposure_ns // 2              # effective time = tc
            recs.append((ta, P.encode_frame(pkt)))
    recs.sort(key=lambda r: r[0])
    with RecordingWriter(path, {"layout_id": 1, "clocks": clocks}, H.make_calibration(cams), t_start_ns=recs[0][0]) as w:
        for t, d in recs:
            w.udp(d, t)


def test_replay_benchmark_tool(tmp_path: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import replay_benchmark as RB

    actor = H.Actor(LAYOUT, seed=1, speed=0.0)
    p = tmp_path / "irregular.kfrec"
    _irregular_recording(p, actor, _cams(30.0))
    new = RB.benchmark(p, defaults=True)
    old = RB.benchmark(p, CLASSIC, defaults=True)
    print("\nnew: " + RB.summary_line(new) + "\nclassic: " + RB.summary_line(old))
    assert new["poses"] > 400 and new["still_windows"] >= 10
    assert new["any_body_gray_pct"] < 5.0 and old["any_body_gray_pct"] > 10.0
    assert new["gray_transitions"] < old["gray_transitions"] / 4
    assert new["jitter_mm"]["hand_l"] < old["jitter_mm"]["hand_l"]
    assert new["body17_single_view_pct"] > 0.0 and old["body17_single_view_pct"] == 0.0
    assert set(new["sample_modes_pct"]) == {c.device_id[-6:] for c in _cams(30.0)}
    assert 200.0 <= new["delay_ms_p50"] <= 250.0 and old["delay_ms_p50"] == 150.0
    with pytest.raises(ValueError, match="unknown engine settings"):
        RB.benchmark(p, {"no_such_setting": 1})
    assert RB.main([str(p), "--defaults", "--set", "single_view_max_ms=0", "--json"]) == 0
