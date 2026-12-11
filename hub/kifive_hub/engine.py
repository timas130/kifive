"""Fusion engine (SPEC 7, 12): buffers -> interpolate -> triangulate -> filter -> solve -> curves.

``FusionEngine`` is pure (no IO, no clocks of its own): the app calls :meth:`FusionEngine.on_frame`
for every decoded FRAME (with the capture time already mapped to hub time by the phone's
``ClockModel``) and :meth:`FusionEngine.step` at the output rate with the current hub time.

Slow phones (irregular frames, 100-400 ms latency, two-phone rigs) are bridged instead of dropped
(extensions, configurable): sampling limits and the delay need follow each phone's frame-interval
distribution (``buffer.py``); a frame held longer than one interval is *stale* and only used where
a joint has no better data (:func:`drop_stale_views`); a joint triangulated before that now has a
single usable view is continued on that view's ray (:class:`~.triangulation.SingleViewContinuation`,
``single_view_max_ms``); the bones' reported observed flags are debounced (``observed_debounce_ms``).

Frames with an impossible capture time (``t_capture > t_recv + 100 ms`` or ``< t_recv - 1 s``: wrong
phone time base, stale clock model) are dropped and counted per phone (``bad_time``). Only the
*contributing* phones (in the calibration with a matching image size, sending the hub's layout and
not stale) set the adaptive delay. :meth:`FusionEngine.device_stats` reports this per phone.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, fields

import numpy as np

from .buffer import DelayController, SampleRules, SyncBuffers
from .calibration.store import Calibration
from .face import FaceConfig, FaceSolver, FaceView
from .filters import OneEuroFilter
from .layouts import FACE0, Layout, get_layout
from .protocol import FramePacket
from .skeleton import BONE_INDEX, CURVE_NAMES, FACE_CURVE_NAMES, NUM_BONES, ProportionsEstimator
from .solver import PoseSolver, SolverConfig
from .triangulation import SingleViewContinuation, TriangulationConfig, Triangulator

__all__ = ["EngineConfig", "PoseResult", "FusionEngine", "drop_stale_views"]


def drop_stale_views(kp: np.ndarray, active: np.ndarray, stale: np.ndarray, min_conf: float,
                     single_ok: np.ndarray | None = None) -> np.ndarray:
    """A stale view (a frame held longer than one frame interval, ``SampleInfo.stale``) is only a
    fallback. Its confidences are set to 0 in ``kp`` ``(C, K, 3)`` (in place) for every joint that
    has >= 2 confident views from fresh (non-stale) samples, and for every joint with one fresh
    view that single-view continuation can carry (``single_ok`` ``(K,)``). So more fresh phones
    triangulate alone, as with the classic one-frame hold; a joint seen by one fresh phone follows
    that phone's ray instead of pairing with an old ray of another phone (more accurate for moving
    joints, especially with a narrow angle between the phones); a joint without fresh views (both
    phones of a pair stalled) is triangulated from the held frames. Returns the ``(C, K)`` mask of
    removed views."""
    active = np.asarray(active, dtype=bool)
    stale = np.asarray(stale, dtype=bool)
    conf_ok = kp[..., 2] >= min_conf
    n_fresh = np.count_nonzero(conf_ok & (active & ~stale)[:, None], axis=0)
    enough = n_fresh >= 2
    if single_ok is not None:
        enough |= (n_fresh == 1) & np.asarray(single_ok, dtype=bool)
    drop = (stale & active)[:, None] & enough[None, :]
    kp[..., 2][drop] = 0.0
    return drop


@dataclass
class _DeviceCounters:
    """Per-phone FRAME counters kept by the engine."""

    frames: int = 0                 # every FRAME passed to on_frame
    wrong_layout: int = 0           # FRAMEs whose layout differs from the engine's
    layout_id: int | None = None    # layout of the latest FRAME


@dataclass
class EngineConfig:
    """All fusion tunables (SPEC section 7). Flat so that ``hub.toml`` maps onto it directly."""

    output_fps: float = 60.0
    # 7.2 buffers and delay
    buffer_horizon_s: float = 1.5
    delay_min_ms: float = 15.0
    delay_max_ms: float = 250.0
    delay_margin_ms: float = 5.0
    delay_initial_ms: float = 40.0
    delay_percentile: float = 90.0
    delay_rise_tau_s: float = 0.25
    delay_fall_tau_s: float = 3.0
    interp_max_gap_frames: float = 2.5     # interpolation gap limit: x median frame interval,
    interp_gap_hi_factor: float = 3.5      # or x p90 frame interval (the larger),
    interp_max_gap_ms: float = 400.0       # at most this
    hold_max_frames: float = 1.0           # hold limit: x median frame interval,
    hold_hi_factor: float = 2.5            # or x p90 frame interval (the larger),
    hold_max_ms: float = 250.0             # at most this
    hold_conf_factor: float = 0.7          # conf factor of a hold within one median interval,
    hold_end_factor: float = 0.5           # decaying linearly by this factor until the hold limit
    interval_percentile: float = 90.0      # "p90" frame interval (delay need, limits above)
    # 7.3 triangulation
    min_conf: float = 0.3
    max_reproj_px: float | None = None
    max_reproj_min_px: float = 12.0
    max_reproj_diag_frac: float = 0.02
    two_view_reject_factor: float = 3.0
    swap_repair: bool = True
    swap_min_ratio: float = 0.40
    swap_min_px: float = 8.0
    swap_hysteresis: int = 3
    single_view_max_ms: float = 500.0      # single-view continuation (0 = off)
    single_view_conf_factor: float = 0.3
    single_view_max_dist_m: float = 0.5
    # 7.4 filtering (min_cutoff Hz, beta); beta acts on speed in units of metres * speed_scale
    filter_body_min_cutoff: float = 1.2
    filter_body_beta: float = 0.05
    filter_hands_min_cutoff: float = 2.0
    filter_hands_beta: float = 0.02
    filter_face_min_cutoff: float = 1.5
    filter_face_beta: float = 0.01
    filter_d_cutoff: float = 1.0
    filter_speed_scale: float = 1000.0
    hold_missing_ms: float = 150.0
    # 7.5 proportions
    proportions_mode: str = "standard"        # "standard" | "actor"
    proportions_frames: int = 300
    proportions_capture_s: float = 3.0
    # 7.6 solver
    ill_conditioned: float = 0.15
    decay_s: float = 0.5
    clavicle_limit_deg: float = 25.0
    foot_ik: bool = True
    contact_height: float = 0.12
    contact_speed: float = 0.25
    contact_release_margin: float = 0.03
    contact_release_speed: float = 0.5
    contact_blend_s: float = 0.15
    max_pelvis_drop: float = 0.15
    observed_debounce_ms: float = 50.0     # a bone's reported observed state changes after this
    # 7.7 face
    face_enabled: bool = True
    face_mirror: bool = False
    face_min_conf: float = 0.3
    face_filter_min_cutoff: float = 2.0
    face_filter_beta: float = 1.0
    face_neutral_capture_s: float = 1.0
    face_deadzone: float = 0.08

    # ------------------------------------------------------------------ helpers
    @classmethod
    def from_dict(cls, d: dict | None) -> "EngineConfig":
        """Build from a mapping, ignoring unknown keys."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)

    def sample_rules(self) -> SampleRules:
        return SampleRules(
            max_gap_frames=self.interp_max_gap_frames, gap_hi_factor=self.interp_gap_hi_factor,
            max_gap_ms=self.interp_max_gap_ms, hold_frames=self.hold_max_frames, hold_hi_factor=self.hold_hi_factor,
            hold_max_ms=self.hold_max_ms, hold_conf_factor=self.hold_conf_factor, hold_end_factor=self.hold_end_factor)

    def triangulation_config(self) -> TriangulationConfig:
        return TriangulationConfig(
            min_conf=self.min_conf, max_reproj_px=self.max_reproj_px,
            max_reproj_min_px=self.max_reproj_min_px, max_reproj_diag_frac=self.max_reproj_diag_frac,
            two_view_reject_factor=self.two_view_reject_factor, swap_repair=self.swap_repair,
            swap_min_ratio=self.swap_min_ratio, swap_min_px=self.swap_min_px,
            swap_hysteresis=self.swap_hysteresis)

    def solver_config(self) -> SolverConfig:
        return SolverConfig(
            ill_conditioned=self.ill_conditioned, decay_s=self.decay_s,
            clavicle_limit_deg=self.clavicle_limit_deg, proportions_mode=self.proportions_mode,
            foot_ik=self.foot_ik, contact_height=self.contact_height, contact_speed=self.contact_speed,
            contact_release_margin=self.contact_release_margin,
            contact_release_speed=self.contact_release_speed, contact_blend_s=self.contact_blend_s,
            max_pelvis_drop=self.max_pelvis_drop)

    def face_config(self) -> FaceConfig:
        return FaceConfig(enabled=self.face_enabled, mirror=self.face_mirror, min_conf=self.face_min_conf,
                          filter_min_cutoff=self.face_filter_min_cutoff, filter_beta=self.face_filter_beta,
                          neutral_capture_s=self.face_neutral_capture_s, deadzone=self.face_deadzone)


@dataclass
class PoseResult:
    timestamp_ns: int
    joints_w: np.ndarray          # (K, 3) filtered keypoints in world metres (NaN when invalid)
    joint_conf: np.ndarray        # (K,)
    views_used: np.ndarray        # (K,) int
    bone_local_rot: np.ndarray    # (B, 4) wxyz, world-frame convention (SPEC 2.1)
    bone_local_pos: np.ndarray    # (B, 3) metres
    bone_global_rot: np.ndarray   # (B, 4)
    bone_global_pos: np.ndarray   # (B, 3)
    curves: dict[str, float]
    contacts: tuple[bool, bool]
    per_camera: dict[str, dict]   # device_id -> {"used": bool, "reproj_px": float, "swapped": bool, ...}
    layout_id: int = 1
    delay_ns: int = 0
    valid: np.ndarray | None = None        # (K,) bool
    bone_observed: np.ndarray | None = None  # (B,) bool
    root_scale: float = 1.0
    compute_ms: float = 0.0
    single_view: np.ndarray | None = None  # (K,) bool: continued from one view this tick

    @property
    def curve_values(self) -> list[float]:
        """Values in ``skeleton.CURVE_NAMES`` order."""
        return [float(self.curves.get(n, 0.0)) for n in CURVE_NAMES]

    def to_json(self, include_joints: bool = True) -> dict:
        """Compact JSON-able form (dashboard WebSocket)."""
        out = {
            "t": self.timestamp_ns / 1e9,
            "bones_pos": np.round(self.bone_global_pos, 4).tolist(),
            "bones_rot": np.round(self.bone_global_rot, 5).tolist(),
            "curves": {k: round(float(v), 4) for k, v in self.curves.items()},
            "contacts": list(self.contacts),
        }
        if include_joints:
            j = np.where(np.isfinite(self.joints_w), np.round(self.joints_w, 4), None)
            out["joints"] = j.tolist()
            out["conf"] = np.round(self.joint_conf, 3).tolist()
        return out


class FusionEngine:
    """Multi-phone fusion pipeline for one actor."""

    def __init__(self, cfg: EngineConfig | None = None, calibration: Calibration | None = None,
                 layout_id: int = 1) -> None:
        self.cfg = cfg or EngineConfig()
        self.layout: Layout = get_layout(layout_id)
        K = self.layout.num_kpts
        c = self.cfg
        self.buffers = SyncBuffers(
            K, horizon_ns=int(c.buffer_horizon_s * 1e9),
            delay=DelayController(c.delay_min_ms, c.delay_max_ms, c.delay_margin_ms, c.delay_initial_ms,
                                  c.delay_rise_tau_s, c.delay_fall_tau_s, c.delay_percentile),
            rules=c.sample_rules(), interval_percentile=c.interval_percentile)
        mc, beta = self._filter_params()
        self.filter = OneEuroFilter(K, 3, min_cutoff=mc, beta=beta, d_cutoff=c.filter_d_cutoff,
                                    speed_scale=c.filter_speed_scale, hold_ns=int(c.hold_missing_ms * 1e6),
                                    default_dt_s=1.0 / max(c.output_fps, 1.0))
        self.solver = PoseSolver(self.layout, c.solver_config())
        self.face = FaceSolver(c.face_config())
        self.proportions = ProportionsEstimator(self.layout, c.proportions_frames, c.proportions_capture_s)
        self.calibration: Calibration | None = None
        self.triangulator: Triangulator | None = None
        self.single_view: SingleViewContinuation | None = None
        # reported bone observed flags (debounced, see step)
        self._obs_report = np.zeros(NUM_BONES, dtype=bool)
        self._obs_since = np.zeros(NUM_BONES, dtype=np.int64)    # last T the raw flag equalled the report
        self._image_size: dict[str, tuple[int, int]] = {}
        self._devices: dict[str, _DeviceCounters] = {}
        self._frames_wrong_layout = 0
        self._frames_total = 0
        self._now_ns: int | None = None
        self._last_T: int | None = None
        self._last_conf = np.zeros(K)
        self._last_result: PoseResult | None = None
        self._steps = 0
        self._step_ms = 0.0
        self._step_ms_max = 0.0
        self._kp = None
        body = [i for i in self.layout.body_indices if i < 17] or list(range(min(17, K)))
        self._body17 = np.array(body, dtype=np.intp)
        self._face_idx = np.arange(FACE0, FACE0 + 68) if self.layout.id == 1 else None
        self._nose = self.layout.idx("nose")
        self.set_calibration(calibration)

    # ------------------------------------------------------------------ setup
    def _filter_params(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        K = self.layout.num_kpts
        mc = np.full(K, c.filter_body_min_cutoff)
        beta = np.full(K, c.filter_body_beta)
        for g in ("left_hand", "right_hand"):
            idx = list(self.layout.group(g))
            mc[idx] = c.filter_hands_min_cutoff
            beta[idx] = c.filter_hands_beta
        idx = list(self.layout.group("face"))
        mc[idx] = c.filter_face_min_cutoff
        beta[idx] = c.filter_face_beta
        return mc, beta

    def set_calibration(self, calibration: Calibration | None) -> None:
        """Install (or remove) the calibration; rebuilds the triangulator.

        A new calibration may re-express the world (floor step, refine, load), so the filter and
        the solver's motion state (contact locks, previous ankle positions, previous frames), which
        live in world coordinates, start over. Proportions and face ranges are kept."""
        self.filter.reset()
        self.solver.reset()
        self._last_conf[:] = 0.0
        self._obs_report[:] = False
        self.calibration = calibration
        if calibration is None or len(calibration.cameras) < 2:
            self.triangulator = None
            self.single_view = None
            self._kp = None
            return
        self.triangulator = Triangulator(calibration.cameras, self.layout, self.cfg.triangulation_config())
        c = self.cfg
        self.single_view = SingleViewContinuation(self.triangulator, c.single_view_max_ms, c.single_view_conf_factor,
                                                  c.single_view_max_dist_m)
        self._kp = np.zeros((len(calibration.cameras), self.layout.num_kpts, 3), dtype=np.float32)

    # ------------------------------------------------------------------ runtime settings
    # Public setters for settings changed at runtime (dashboard). Use these instead of touching
    # ``filter`` / ``buffers`` / ``solver`` attributes directly.
    def set_filter_strength(self, strength: float) -> float:
        """Scale every One Euro ``min_cutoff`` and ``beta`` by ``1/strength`` relative to the
        configured values (1 = as configured, > 1 = smoother). Clamped to [0.1, 10]; non-finite
        values raise ``ValueError``. Returns the applied strength."""
        st = float(strength)
        if not math.isfinite(st):
            raise ValueError(f"filter strength must be finite, got {strength!r}")
        st = float(np.clip(st, 0.1, 10.0))
        mc, beta = self._filter_params()
        self.filter.min_cutoff[:] = mc / st
        self.filter.beta[:] = beta / st
        return st

    def set_fixed_delay(self, delay_ms: float | None) -> float | None:
        """``None`` = adaptive delay within the configured [min, max]; a number = fixed delay in
        ms (clamped to [0, 1000]). Non-finite values raise ``ValueError``. Returns the applied
        value. The delay moves to the new value at a limited rate, so the pose time never goes
        backwards."""
        d = self.buffers.delay
        c = self.cfg
        if delay_ms is None:
            d.min_ns, d.max_ns = float(c.delay_min_ms) * 1e6, float(c.delay_max_ms) * 1e6
            d.target_ns = float(np.clip(d.target_ns, d.min_ns, d.max_ns))
            return None
        v = float(delay_ms)
        if not math.isfinite(v):
            raise ValueError(f"delay must be finite, got {delay_ms!r}")
        v = float(np.clip(v, 0.0, 1000.0))
        d.min_ns = d.max_ns = v * 1e6
        d.target_ns = d.min_ns
        return v

    def set_proportions_mode(self, mode: str) -> None:
        """``"standard"`` (UE5 Mannequin proportions) or ``"actor"`` (measured)."""
        if mode not in ("standard", "actor"):
            raise ValueError(f"unknown proportions mode {mode!r}")
        self.cfg.proportions_mode = mode
        self.solver.cfg.proportions_mode = mode

    def sample_keypoints(self, device_id: str, t_hub_ns: int):
        """Interpolated 2D keypoints ``(K, 3)`` of one phone at hub time ``t_hub_ns`` (or None),
        plus the sample info; used by the calibration refinement collectors."""
        return self.buffers.sample(device_id, int(t_hub_ns))

    def reset_device(self, device_id: str) -> None:
        """Forget one phone's buffered frames and latency window. Call it when the phone's clock
        model was reset (clock jump): frames mapped with the old model must not mix with new ones."""
        self.buffers.reset_device(device_id)

    @property
    def delay_ns(self) -> int:
        return int(round(self.buffers.delay.delay_ns))

    # ------------------------------------------------------------------ input
    def on_frame(self, pkt: FramePacket, t_capture_hub_ns: int, t_recv_hub_ns: int) -> bool:
        """Buffer one FRAME. ``t_capture_hub_ns`` = effective capture time mapped to hub time,
        ``t_recv_hub_ns`` = its arrival. Returns ``True`` if the frame was buffered (``False``:
        wrong layout, or an impossible capture time, counted as ``bad_time``)."""
        self._frames_total += 1
        dev = self._devices.get(pkt.device_id)
        if dev is None:
            dev = self._devices[pkt.device_id] = _DeviceCounters()
        dev.frames += 1
        dev.layout_id = int(pkt.layout_id)
        if pkt.layout_id != self.layout.id or pkt.kpts.shape[0] != self.layout.num_kpts:
            self._frames_wrong_layout += 1
            dev.wrong_layout += 1
            return False
        kpts = pkt.kpts
        if not pkt.has_person:
            kpts = np.array(kpts, dtype=np.float32, copy=True)
            kpts[:, 2] = 0.0
        size = (int(pkt.image_w), int(pkt.image_h))
        self._image_size[pkt.device_id] = size
        return self.buffers.push(pkt.device_id, int(t_capture_hub_ns), kpts, int(t_recv_hub_ns), size)

    # ------------------------------------------------------------------ actions
    def capture_proportions(self) -> None:
        """Dashboard "capture proportions": actor holds an A/T-pose for ``proportions_capture_s``."""
        self.proportions.capture(None)

    def reset_face_neutral(self) -> None:
        """Dashboard "neutral face": relearn the face ranges (neutral captured over ~1 s)."""
        self.face.reset_neutral(None)

    def reset(self) -> None:
        """Forget all motion state (buffers, filters, solver, face, proportions, swap states)."""
        self.buffers.clear()
        self.filter.reset()
        self.solver.reset()
        self.face.reset()
        self.proportions.reset()
        if self.triangulator is not None:
            self.triangulator.reset()
        if self.single_view is not None:
            self.single_view.reset()
        self._last_conf[:] = 0.0
        self._obs_report[:] = False
        self._last_result = None
        self._last_T = None

    # ------------------------------------------------------------------ tick
    def _contributing(self, now_ns: int) -> list[str]:
        """Phones that can contribute to the pose: in the calibration with a matching image size,
        latest FRAME in the engine's layout, a usable frame within the stale time."""
        if self.triangulator is None:
            return []
        out = []
        for cam in self.calibration.cameras:
            did = cam.device_id
            dev = self._devices.get(did)
            if dev is None or dev.layout_id != self.layout.id:
                continue
            sz = self._image_size.get(did)
            if sz is not None and not cam.matches_image_size(*sz):
                continue
            if self.buffers.is_fresh(did, now_ns):
                out.append(did)
        return out

    def step(self, now_ns: int) -> PoseResult | None:
        """Produce the pose at ``T = now - delay``; ``None`` until calibrated and >= 2 views.
        ``T`` increases strictly from step to step."""
        t_start = time.perf_counter()
        now_ns = int(now_ns)
        self._now_ns = now_ns
        delay = self.buffers.update_delay(now_ns, self._contributing(now_ns))
        T = now_ns - delay
        if self._last_T is not None and T <= self._last_T:
            T = self._last_T + 1
            delay = now_ns - T
        self._last_T = T
        tri_obj = self.triangulator
        if tri_obj is None:
            return None
        cams = self.calibration.cameras
        kp = self._kp
        kp[:] = 0.0
        active = np.zeros(len(cams), dtype=bool)
        stale = np.zeros(len(cams), dtype=bool)
        modes: list[str] = []
        size_ok: list[bool] = []
        for ci, cam in enumerate(cams):
            did = cam.device_id
            sz = self._image_size.get(did)
            ok_size = sz is None or cam.matches_image_size(*sz)
            size_ok.append(ok_size)
            if not ok_size:
                modes.append("needs_calibration")
                continue
            out, info = self.buffers.sample(did, T, out=kp[ci])
            modes.append(info.mode)
            if out is not None:
                active[ci] = True
                stale[ci] = info.stale
        if stale.any():
            drop_stale_views(kp, active, stale, self.cfg.min_conf,
                             None if self.single_view is None else self.single_view.usable(T))

        if int(active.sum()) < 2 and self._last_result is None:
            return None

        tri = tri_obj(kp, active)
        multi = tri.valid.copy()
        single = self.single_view.apply(T, tri) if self.single_view is not None else np.zeros_like(multi)
        x, valid, held = self.filter(T, tri.points, tri.valid)
        if self.single_view is not None:
            self.single_view.set_reference(T, x, multi)
        fresh = valid & ~held
        self._last_conf = np.where(fresh, tri.conf, np.where(valid, self._last_conf, 0.0))
        joint_conf = self._last_conf.copy()

        # bone lengths only from triangulated joints (a continued joint has a frozen depth)
        self.proportions.update(T, x, valid & ~single)
        props = self.proportions.proportions
        floor_z = self.calibration.floor_z if self.calibration is not None else 0.0
        sol = self.solver.solve(T, x, valid, props, floor_z)
        observed = self._debounce_observed(T, sol.observed)

        # face curves from the per-camera 2D face points (after swap repair)
        curves: dict[str, float] = {}
        if self._face_idx is not None:
            views = []
            for ci, cam in enumerate(cams):
                if active[ci]:
                    views.append(FaceView(cam.device_id, tri.kpts_px[ci, self._face_idx], cam.center_w))
            head_pos = x[self._nose] if self._nose is not None and valid[self._nose] else None
            head_rot = sol.global_mat[BONE_INDEX["head"]] if sol.observed[BONE_INDEX["head"]] else None
            curves.update(self.face.update(T, views, head_rot, head_pos))
        else:
            curves.update({n: 0.0 for n in FACE_CURVE_NAMES})
        curves["kf_contact_l"] = 1.0 if sol.contacts[0] else 0.0
        curves["kf_contact_r"] = 1.0 if sol.contacts[1] else 0.0
        curves["kf_confidence"] = float(np.mean(joint_conf[self._body17])) if self._body17.size else 0.0

        per_camera: dict[str, dict] = {}
        bstats = self.buffers.stats(now_ns)
        for ci, cam in enumerate(cams):
            did = cam.device_id
            err = tri.camera_err_px[ci]
            d = {
                "calibrated": True,
                "image_size_ok": size_ok[ci],
                "used": bool(active[ci] and tri.used[ci].any()),
                "sample": modes[ci],
                "views": int(tri.used[ci].sum()),
                "reproj_px": None if not np.isfinite(err) else float(err),
                "swapped": bool(tri.swapped[ci]),
            }
            d.update(bstats.get(did, {}))
            per_camera[did] = d
        for did, st in bstats.items():
            if did not in per_camera:
                d = {"calibrated": False, "image_size_ok": False, "used": False, "sample": "uncalibrated",
                     "views": 0, "reproj_px": None, "swapped": False}
                d.update(st)
                per_camera[did] = d

        dt_ms = (time.perf_counter() - t_start) * 1e3
        self._steps += 1
        self._step_ms = dt_ms
        self._step_ms_max = max(self._step_ms_max, dt_ms)
        res = PoseResult(
            timestamp_ns=T,
            joints_w=x,
            joint_conf=joint_conf,
            views_used=np.where(fresh, tri.views, 0).astype(np.int32),
            bone_local_rot=sol.local_rot,
            bone_local_pos=sol.local_pos,
            bone_global_rot=sol.global_rot,
            bone_global_pos=sol.global_pos,
            curves=curves,
            contacts=sol.contacts,
            per_camera=per_camera,
            layout_id=self.layout.id,
            delay_ns=delay,
            valid=valid,
            bone_observed=observed,
            root_scale=sol.root_scale,
            compute_ms=dt_ms,
            single_view=single & fresh,
        )
        self._last_result = res
        return res

    def _debounce_observed(self, T: int, raw: np.ndarray) -> np.ndarray:
        """Reported observed flags: a bone's flag follows the solver's only after the solver's flag
        has been different for longer than ``observed_debounce_ms`` (one-tick gray blips and
        one-tick observed blips in a lost stretch are not shown; a real loss shows that much later).
        The pose itself is not affected."""
        deb = int(self.cfg.observed_debounce_ms * 1e6)
        raw = np.asarray(raw, dtype=bool)
        if deb <= 0:
            self._obs_report = raw.copy()
            return raw.copy()
        same = raw == self._obs_report
        self._obs_since[same] = T
        flip = ~same & (T - self._obs_since > deb)
        # the first pose after a reset reports the solver's flags directly
        if self._last_result is None:
            flip = ~same
        self._obs_report[flip] = raw[flip]
        self._obs_since[flip] = T
        return self._obs_report.copy()

    # ------------------------------------------------------------------ stats
    def device_stats(self, now_ns: int | None = None) -> dict[str, dict]:
        """Per-phone health for the dashboard, for every phone that sent a FRAME.

        Keys: ``frames`` (FRAMEs received), ``wrong_layout`` (FRAMEs in another layout than the
        hub's), ``layout_id`` (of the latest FRAME), ``layout_ok``, ``bad_time`` (FRAMEs dropped for
        an impossible capture time), ``bad_time_recent`` (one within the stale time),
        ``uncalibrated`` (not in the calibration, or its image size changed), ``in_calibration``,
        ``image_size``, ``image_size_ok``, ``latency_p90_ms``, ``delay_need_ms`` (p90 latency + p90
        frame interval), ``delay_limited`` (contributing, and its need plus the margin exceeds the
        adaptive delay's maximum), ``fps`` (``None`` before 3 buffered frames), ``interval_ms``
        (recent capture intervals ``{p50, p90, max, long}``, :meth:`FrameBuffer.interval_summary`;
        ``None`` before 3 buffered frames), ``irregular`` (p90 interval >= 2 x median, or >= 2
        long gaps of >= max(150 ms, 3 x median) in the window), ``age_ms`` (since the latest
        buffered frame), ``contributing`` (sets the delay and is sampled by the fusion).
        ``now_ns`` defaults to the time of the latest :meth:`step`."""
        now = self._now_ns if now_ns is None else int(now_ns)
        sb = self.buffers
        if now is None:
            now = max((b.last_recv_ns for b in sb.buffers.values()), default=0)
        contributing = set(self._contributing(now))
        cams = {} if self.calibration is None else {c.device_id: c for c in self.calibration.cameras}
        out: dict[str, dict] = {}
        for did in sorted(set(self._devices) | set(sb.buffers)):
            dev = self._devices.get(did) or _DeviceCounters()
            buf = sb.buffers.get(did)
            cam = cams.get(did)
            size = self._image_size.get(did)
            size_ok = cam is not None and (size is None or cam.matches_image_size(*size))
            p = None if buf is None else buf.latency_percentile(90.0)
            need = sb.delay_need_ns(did)
            last_bad = None if buf is None else buf.last_bad_time_ns
            buffered_any = buf is not None and buf.frames_received > 0
            iv = None if buf is None else buf.interval_summary()
            irregular = iv is not None and (iv["p90"] >= 2.0 * iv["p50"] or iv["long"] >= 2)
            dl = sb.delay
            limited = (did in contributing and need is not None and dl.adaptive
                       and need + dl.margin_ns > dl.max_ns + 1e6)
            out[did] = {
                "frames": dev.frames,
                "wrong_layout": dev.wrong_layout,
                "layout_id": dev.layout_id,
                "layout_ok": dev.layout_id == self.layout.id,
                "bad_time": 0 if buf is None else buf.frames_bad_time,
                "bad_time_recent": last_bad is not None and now - last_bad <= sb.stale_ns,
                "uncalibrated": not size_ok,
                "in_calibration": cam is not None,
                "image_size": None if size is None else list(size),
                "image_size_ok": size_ok,
                "latency_p90_ms": None if p is None else p / 1e6,
                "delay_need_ms": None if need is None else need / 1e6,
                "delay_limited": bool(limited),
                "fps": round(buf.fps, 2) if buf is not None and len(buf) >= 3 else None,
                "interval_ms": iv,
                "irregular": bool(irregular),
                "age_ms": (now - buf.last_recv_ns) / 1e6 if buffered_any else None,
                "contributing": did in contributing,
            }
        return out

    def stats(self) -> dict:
        tri = self.triangulator
        return {
            "layout_id": self.layout.id,
            "calibrated": tri is not None,
            "cameras": [] if self.calibration is None else self.calibration.device_ids,
            "delay_ms": self.delay_ns / 1e6,
            "delay_target_ms": self.buffers.delay.target_ns / 1e6,
            "delay_need_ms": None if self.buffers.delay.need_ns is None else self.buffers.delay.need_ns / 1e6,
            "delay_max_ms": self.buffers.delay.max_ns / 1e6,
            "delay_limited": self.buffers.delay.limited,
            "steps": self._steps,
            "step_ms": self._step_ms,
            "step_ms_max": self._step_ms_max,
            "frames_total": self._frames_total,
            "frames_wrong_layout": self._frames_wrong_layout,
            "frames_bad_time": sum(b.frames_bad_time for b in self.buffers.buffers.values()),
            "swapped": {} if tri is None else {d: bool(s) for d, s in zip(tri.device_ids, tri.swapped)},
            "proportions": self.proportions.stats(),
            "face_neutral": self.face.neutral,
            "bones": NUM_BONES,
        }
