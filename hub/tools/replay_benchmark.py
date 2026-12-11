#!/usr/bin/env python3
"""Tracking-stability benchmark of a ``.kfrec`` recording (no ground truth needed).

Replays a recording as fast as possible through a :class:`~kifive_hub.engine.FusionEngine` and
reports what the dashboard user sees:

* **gray bones**: % of poses with every body bone observed, % with any body bone gray (not
  observed), the number of observed -> gray transitions (per bone) and how many gray runs are
  short flickers (< 0.1 s);
* **still-actor jitter**: still windows (1 s, step 0.5 s) are found from the phones' raw 2D
  keypoints, so they do not depend on the engine settings under test: in every phone, nose,
  shoulders, hips, wrists and ankles stay within ``--still-px`` pixels. In those windows the
  output positions of pelvis, head and the wrists (``hand_l`` / ``hand_r`` bones) are measured:
  ``jitter_mm`` = RMS distance from the window's linear trend (median over windows) and
  ``step_mm`` = RMS of the tick-to-tick displacement;
* the output **delay** (p50 / p90), the per-camera **sample modes** (interp / hold / none) and
  the fraction of body keypoints that were triangulated (and continued from a single view).

Usage (from ``hub/``)::

    .venv/bin/python tools/replay_benchmark.py take.kfrec
    .venv/bin/python tools/replay_benchmark.py take.kfrec --set delay_max_ms=250 --set single_view_max_ms=0
    .venv/bin/python tools/replay_benchmark.py take.kfrec --json

``--set key=value`` overrides one :class:`~kifive_hub.engine.EngineConfig` field on top of the
recorded engine settings (``--defaults`` starts from this hub version's defaults instead).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HUB_DIR = Path(__file__).resolve().parents[1]
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from kifive_hub import skeleton as S  # noqa: E402
from kifive_hub.engine import EngineConfig  # noqa: E402
from kifive_hub.recorder import RecordingReader, replay  # noqa: E402

#: Bones whose gray state is counted (the body without hands, fingers, balls and metacarpals).
BODY_BONES = ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02",
              "head", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r",
              "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r")
#: Output points of the still-actor jitter (bone global positions; hand_X sits at the wrist).
JITTER_POINTS = ("pelvis", "head", "hand_l", "hand_r")
#: Body-17 keypoints whose 2D range decides whether the actor is still (nose, shoulders, hips,
#: wrists, ankles).
_STILL_KPTS = (0, 5, 6, 9, 10, 11, 12, 15, 16)


def parse_value(text: str):
    """``--set`` value: JSON (numbers, true/false/null) or a plain string."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def still_windows(frames: dict[str, list[tuple[int, np.ndarray]]], t_lo: int, t_hi: int,
                  window_s: float = 1.0, step_s: float = 0.5, still_px: float = 20.0,
                  min_conf: float = 0.5) -> list[tuple[int, int]]:
    """Windows ``[t, t + window)`` (hub ns) in which every phone saw the actor still: each of
    ``_STILL_KPTS`` (conf >= ``min_conf``) stays within ``still_px`` in x and y."""
    out = []
    w = int(window_s * 1e9)
    step = int(step_s * 1e9)
    data = {}
    for did, lst in frames.items():
        if not lst:
            continue
        t = np.array([x[0] for x in lst], dtype=np.int64)
        k = np.array([x[1][: max(_STILL_KPTS) + 1] for x in lst], dtype=np.float64)
        o = np.argsort(t)
        data[did] = (t[o], k[o])
    if not data:
        return out
    t = t_lo
    while t + w <= t_hi:
        ok = True
        for tt, kk in data.values():
            m = (tt >= t) & (tt < t + w)
            if m.sum() < 3:
                ok = False
                break
            sel = kk[m][:, _STILL_KPTS]
            conf = sel[..., 2] >= min_conf
            if conf.mean() < 0.5:
                ok = False
                break
            for j in range(sel.shape[1]):
                c = conf[:, j]
                if c.sum() < 2:
                    continue
                if np.ptp(sel[c, j, :2], axis=0).max() > still_px:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append((t, t + w))
        t += step
    return out


def _runs(mask: np.ndarray) -> list[int]:
    """Lengths of the runs of True in a 1-D bool array."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    return list(ends - starts)


def benchmark(path: str | Path, overrides: dict | None = None, *, defaults: bool = False,
              still_px: float = 20.0) -> dict:
    """Replay ``path`` with the recorded engine config (or this version's defaults) plus
    ``overrides`` and return the metrics (see module docstring)."""
    reader = RecordingReader(path)
    base = {} if defaults else dict(reader.header.get("engine") or {})
    base.update(overrides or {})
    cfg = EngineConfig.from_dict(base)
    unknown = sorted(set(overrides or {}) - set(EngineConfig().to_dict()))
    if unknown:
        raise ValueError(f"unknown engine settings: {', '.join(unknown)}")
    body_idx = np.array([S.BONE_INDEX[b] for b in BODY_BONES])
    pts_idx = np.array([S.BONE_INDEX[b] for b in JITTER_POINTS])
    obs, times, pos, delays, valid17, single17 = [], [], [], [], [], []
    modes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    frames: dict[str, list] = collections.defaultdict(list)

    def on_pose(res) -> None:
        obs.append(np.asarray(res.bone_observed, dtype=bool)[body_idx])
        times.append(int(res.timestamp_ns))
        pos.append(np.asarray(res.bone_global_pos)[pts_idx])
        delays.append(res.delay_ns / 1e6)
        v = np.asarray(res.valid, dtype=bool)[:17]
        valid17.append(v)
        sv = getattr(res, "single_view", None)
        single17.append(np.zeros(17, bool) if sv is None else np.asarray(sv, dtype=bool)[:17])
        for did, pc in res.per_camera.items():
            modes[did][pc.get("sample", "?")] += 1

    from kifive_hub.engine import FusionEngine

    engine = FusionEngine(cfg, None, layout_id=int(reader.header.get("layout_id") or 1))
    orig_on_frame = engine.on_frame

    def on_frame(pkt, t_capture_hub_ns, t_recv_hub_ns):
        if pkt.kpts.shape[0] >= 17:
            k = np.array(pkt.kpts[:17], dtype=np.float32)
            if not pkt.has_person:
                k[:, 2] = 0.0
            frames[pkt.device_id].append((int(t_capture_hub_ns), k))
        return orig_on_frame(pkt, t_capture_hub_ns, t_recv_hub_ns)

    engine.on_frame = on_frame
    engine, stats = replay(reader, engine, speed=0, on_pose=on_pose)
    out: dict = {"file": str(path), "overrides": overrides or {}, "ticks": stats.ticks, "poses": stats.poses,
                 "duration_s": round(stats.duration_s, 2)}
    if not obs:
        return out
    O = np.array(obs)                          # (poses, bones) observed
    G = ~O
    trans = int(np.sum(O[:-1] & G[1:]))
    runs = [r for b in range(G.shape[1]) for r in _runs(G[:, b])]
    short = max(1, int(round(0.1 * cfg.output_fps)))
    out.update({
        "all_body_observed_pct": round(100.0 * O.all(axis=1).mean(), 2),
        "any_body_gray_pct": round(100.0 * G.any(axis=1).mean(), 2),
        "body_bone_gray_pct": round(100.0 * G.mean(), 2),
        "gray_transitions": trans,
        "gray_transitions_per_min": round(trans / max(stats.duration_s, 1e-9) * 60.0, 1),
        "short_gray_runs": int(sum(1 for r in runs if r < short)),
        "gray_run_ticks_p50": float(np.median(runs)) if runs else 0.0,
        "per_bone_gray_pct": {b: round(100.0 * G[:, i].mean(), 1) for i, b in enumerate(BODY_BONES) if G[:, i].any()},
        "delay_ms_p50": round(float(np.median(delays)), 1),
        "delay_ms_p90": round(float(np.percentile(delays, 90)), 1),
        "body17_valid_pct": round(100.0 * np.mean(valid17), 2),
        "body17_single_view_pct": round(100.0 * np.mean(single17), 2),
        "sample_modes_pct": {did[-6:]: {m: round(100.0 * n / sum(c.values()), 1) for m, n in sorted(c.items())}
                             for did, c in modes.items()},
    })
    # still-actor jitter
    t = np.array(times, dtype=np.int64)
    P = np.array(pos)                           # (N, 4, 3)
    wins = still_windows(frames, int(t[0]), int(t[-1]), still_px=still_px)
    jit = {p: [] for p in JITTER_POINTS}
    steps = {p: [] for p in JITTER_POINTS}
    still_ticks = 0
    for a, b in wins:
        m = (t >= a) & (t < b)
        if m.sum() < 10:
            continue
        still_ticks += int(m.sum())
        tt = (t[m] - a) / 1e9
        A = np.column_stack((np.ones_like(tt), tt))
        for i, p in enumerate(JITTER_POINTS):
            X = P[m, i]
            if not np.all(np.isfinite(X)):
                continue
            coef, *_ = np.linalg.lstsq(A, X, rcond=None)
            r = X - A @ coef
            jit[p].append(float(np.sqrt(np.mean(np.sum(r * r, axis=1)))))
            steps[p].extend(np.linalg.norm(np.diff(X, axis=0), axis=1).tolist())
    out["still_windows"] = len(wins)
    out["still_s"] = round(still_ticks / 60.0, 1)
    out["jitter_mm"] = {p: round(1000.0 * float(np.median(v)), 1) if v else None for p, v in jit.items()}
    out["step_mm"] = {p: round(1000.0 * float(np.sqrt(np.mean(np.square(v)))), 2) if v else None
                      for p, v in steps.items()}
    return out


def summary_line(r: dict) -> str:
    j = r.get("jitter_mm") or {}
    s = r.get("step_mm") or {}
    return (f"all-body-observed {r.get('all_body_observed_pct')} %  any-gray {r.get('any_body_gray_pct')} %  "
            f"obs->gray {r.get('gray_transitions')} ({r.get('gray_transitions_per_min')}/min, "
            f"{r.get('short_gray_runs')} gray runs < 0.1 s)  delay p50/p90 {r.get('delay_ms_p50')}/"
            f"{r.get('delay_ms_p90')} ms  valid {r.get('body17_valid_pct')} % (single-view "
            f"{r.get('body17_single_view_pct')} %)\n    still {r.get('still_s')} s: jitter mm "
            + " ".join(f"{k} {v}" for k, v in j.items()) + "   step mm " + " ".join(f"{k} {v}" for k, v in s.items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help=".kfrec recordings")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override an EngineConfig field (repeatable)")
    ap.add_argument("--defaults", action="store_true",
                    help="start from this hub version's engine defaults instead of the recorded settings")
    ap.add_argument("--still-px", type=float, default=20.0, help="2D range (px) of a still keypoint (default 20)")
    ap.add_argument("--json", action="store_true", help="print the full metrics as JSON")
    a = ap.parse_args(argv)
    over = {}
    for kv in a.set:
        if "=" not in kv:
            ap.error(f"--set needs KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        over[k.strip()] = parse_value(v.strip())
    results = []
    for f in a.files:
        r = benchmark(f, over, defaults=a.defaults, still_px=a.still_px)
        results.append(r)
        if not a.json:
            print(f"{Path(f).name} {over or ''}\n    {summary_line(r)}")
            print(f"    sample modes {r.get('sample_modes_pct')}")
    if a.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
