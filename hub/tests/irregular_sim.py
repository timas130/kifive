"""Simulated slow phones with irregular frame timing, as measured in a real 2-phone take.

The measured phones (rtmw-m fp32 on the NPU, CPU person detector) processed one camera frame at a
time: the pose thread grabs the newest camera frame (captured ~40-50 ms before it is available),
runs the model (45-60 ms, with a tail), sends the FRAME, and grabs the next one. Every ~2 s the
person detector runs on the pose thread (+~260 ms): that frame arrives ~400 ms after capture and
the next one is captured ~330 ms later. Resulting statistics of the take (per phone): capture
intervals p10/50/90/max 33-50 / 50-67 / 100 / 370-380 ms, latency (arrival - capture)
p10/50/90/99 ~95-105 / 100-115 / 155 / 370-400 ms, 14-17 FRAMEs per second.

:func:`run_irregular` drives a :class:`~kifive_hub.engine.FusionEngine` with such phones (capture
times are given in hub time directly: the clock model is tested elsewhere) and returns every
:class:`~kifive_hub.engine.PoseResult` with the tick time.
"""

from __future__ import annotations

import math

import numpy as np

from kifive_hub import protocol as P
from kifive_hub.engine import EngineConfig, FusionEngine

import synth_helpers as H

CAM_PERIOD_NS = 16_666_667          # 60 fps camera


class SlowPhone:
    """Frame timing of one slow phone (see module docstring); ``frames(t0, t1)`` yields
    ``(t_capture, t_arrival)`` pairs in hub ns."""

    def __init__(self, rng: np.random.Generator, infer_ms: float = 46.0, avail_ms: float = 40.0,
                 det_period_s: float = 2.0, det_ms: float = 265.0, net_ms: float = 4.0,
                 tail_ms: float = 18.0) -> None:
        self.rng = rng
        self.infer_ms = infer_ms
        self.avail_ms = avail_ms
        self.det_period_ns = int(det_period_s * 1e9) if det_period_s else 0
        self.det_ms = det_ms
        self.net_ms = net_ms
        self.tail_ms = tail_ms
        self.phase = int(rng.uniform(0, CAM_PERIOD_NS))

    def frames(self, t0: int, t1: int) -> list[tuple[int, int]]:
        rng = self.rng
        out = []
        t_free = t0 + int(rng.uniform(0, 100e6))
        next_det = t0 + int(rng.uniform(0.2, 1.0) * (self.det_period_ns or 1e9)) if self.det_period_ns else None
        last_cap = -1
        while t_free < t1:
            avail = (self.avail_ms + rng.uniform(0, 8)) * 1e6
            k = math.floor((t_free - avail - self.phase) / CAM_PERIOD_NS)
            cap = self.phase + k * CAM_PERIOD_NS
            start = t_free
            if cap <= last_cap:                          # wait for the next camera frame
                cap = last_cap + CAM_PERIOD_NS
                start = int(cap + avail)
            proc = (self.infer_ms + 4.0 + rng.exponential(self.tail_ms) - self.tail_ms / 2) * 1e6
            if next_det is not None and start >= next_det:
                proc += (self.det_ms + rng.normal(0, 15)) * 1e6
                next_det += self.det_period_ns
            t_free = int(start + max(proc, 20e6))
            out.append((int(cap), int(t_free + (self.net_ms + rng.exponential(3.0)) * 1e6)))
            last_cap = cap
        return out


class RegularPhone:
    """A good phone: every camera frame at ``fps``, latency ``latency_ms`` + exponential jitter, and
    optionally bursts of lost frames (each frame starts a burst of 1-5 lost frames with probability
    ``loss``)."""

    def __init__(self, rng: np.random.Generator, fps: float = 60.0, latency_ms: float = 30.0,
                 jitter_ms: float = 3.0, loss: float = 0.0) -> None:
        self.rng = rng
        self.period = 1e9 / fps
        self.latency_ms = latency_ms
        self.jitter_ms = jitter_ms
        self.loss = loss
        self.phase = rng.uniform(0, self.period)

    def frames(self, t0: int, t1: int) -> list[tuple[int, int]]:
        rng = self.rng
        out = []
        lost = 0
        t = t0 + self.phase
        while t < t1:
            if lost > 0:
                lost -= 1
            elif self.loss and rng.uniform() < self.loss:
                lost = int(rng.integers(0, 5))
            else:
                out.append((int(t), int(t + (self.latency_ms + rng.exponential(self.jitter_ms)) * 1e6)))
            t += self.period
        return out


def frame_packet(cam, actor: H.Actor, t_cap: int, seq: int, rng: np.random.Generator,
                 noise_px: float = 1.5, conf: float = 0.9) -> P.FramePacket:
    """FRAME of ``cam`` seeing ``actor`` at hub time ``t_cap`` (global shutter, Gaussian noise)."""
    X = actor.keypoints(t_cap / 1e9)
    uv = cam.project(X)
    uv = uv + rng.normal(0, noise_px, uv.shape)
    c = np.where(np.isfinite(uv).all(axis=1), conf, 0.0)
    kp = np.column_stack((np.nan_to_num(uv), c)).astype(np.float32)
    return P.FramePacket(device_id=cam.device_id, frame_seq=seq, capture_ts_ns=t_cap, exposure_ns=4_000_000,
                         rolling_skew_ns=0, image_w=1280, image_h=720, layout_id=actor.layout.id,
                         infer_time_ms=50.0, person_score=0.95, bbox=(0, 0, 100, 100),
                         flags=P.FLAG_PERSON | P.FLAG_TS_REALTIME, kpts=kp)


def run_irregular(cams, actor: H.Actor, duration_s: float = 10.0, cfg: EngineConfig | None = None,
                  seed: int = 0, phones: list | None = None, noise_px: float = 1.5, tick_hz: float = 60.0,
                  dropouts: dict | None = None):
    """Run the engine with ``phones`` (default: one :class:`SlowPhone` per camera with detector
    periods 1.85 s, 2.2 s, ...). ``dropouts``: ``{camera index: [(t0_s, t1_s), ...]}`` windows
    (seconds from the start) in which that phone sends nothing. Returns ``(engine, results)`` with
    ``results`` = list of ``(tick time s, PoseResult)``."""
    rng = np.random.default_rng(seed)
    engine = FusionEngine(cfg or EngineConfig(), H.make_calibration(cams), layout_id=actor.layout.id)
    if phones is None:
        phones = [SlowPhone(rng, det_period_s=(1.85, 2.2, 2.05, 1.95)[i % 4]) for i in range(len(cams))]
    t0 = 1_000_000_000_000
    end = t0 + int(duration_s * 1e9)
    events = []                                               # (arrival, camera index, capture time)
    for i, ph in enumerate(phones):
        for cap, arr in ph.frames(t0 - 500_000_000, end):
            if dropouts and any(t0 + a * 1e9 <= cap < t0 + b * 1e9 for a, b in dropouts.get(i, ())):
                continue
            events.append((arr, i, cap))
    events.sort()
    results = []
    seqs = [0] * len(cams)
    tick = int(round(1e9 / tick_hz))
    now = t0
    ei = 0
    while now < end:
        now += tick
        while ei < len(events) and events[ei][0] <= now:
            arr, i, cap = events[ei]
            ei += 1
            pkt = frame_packet(cams[i], actor, cap, seqs[i], rng, noise_px)
            seqs[i] += 1
            engine.on_frame(pkt, cap, arr)
        res = engine.step(now)
        if res is not None:
            results.append(((now - t0) / 1e9, res))
    return engine, results


def gray_stats(results, after_s: float = 2.0, bones=None) -> dict:
    """Gray-bone statistics of the body bones after ``after_s`` (see tools/replay_benchmark.py)."""
    from kifive_hub import skeleton as S

    names = bones or ("pelvis", "spine_01", "spine_05", "neck_01", "head", "clavicle_l", "clavicle_r",
                      "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "thigh_l", "thigh_r",
                      "calf_l", "calf_r")
    idx = [S.BONE_INDEX[b] for b in names]
    O = np.array([r.bone_observed[idx] for t, r in results if t >= after_s], dtype=bool)
    if not len(O):
        return {"ticks": 0, "all_observed": 0.0, "any_gray": 1.0, "transitions": 0}
    return {"ticks": len(O), "all_observed": float(O.all(axis=1).mean()), "any_gray": float((~O).any(axis=1).mean()),
            "transitions": int(np.sum(O[:-1] & ~O[1:]))}


def joint_errors(actor: H.Actor, results, after_s: float = 2.0, joints=range(17)) -> np.ndarray:
    """``(ticks, len(joints))`` distance (m) of the output joints from the truth at the pose time
    (NaN where invalid)."""
    j = list(joints)
    out = []
    for t, r in results:
        if t < after_s:
            continue
        truth = actor.keypoints(r.timestamp_ns / 1e9)[j]
        e = np.linalg.norm(r.joints_w[j] - truth, axis=1)
        out.append(np.where(r.valid[j], e, np.nan))
    return np.array(out)
