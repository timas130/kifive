# Hub internal interfaces

The hub (`hub/kifive_hub`) is built by several people/agents in parallel. These signatures are
the seams between modules. Keep them stable; extend with keyword arguments that have defaults.
All arrays are `numpy.ndarray`. Times are integers in nanoseconds of the hub clock
(`kifive_hub.clock.now_ns()` = `time.perf_counter_ns()`, SPEC 2.2; never `time.monotonic_ns()`)
unless a name ends in `_s`.

## Shared value types

```python
# clock.py
def now_ns() -> int: ...      # hub clock, integer ns (time.perf_counter_ns)
def now_s() -> float: ...     # same clock in seconds

# layouts.py
@dataclass(frozen=True)
class Layout:
    id: int                      # 1 = COCO-WholeBody-133, 2 = Halpe-26
    name: str
    num_kpts: int
    names: tuple[str, ...]       # semantic names, see below
    flip_pairs: tuple[tuple[int, int], ...]
    body_indices: tuple[int, ...]  # indices usable for person-box tracking (body + feet)
    center_points: tuple[int, ...] = ()
    groups: tuple[tuple[str, tuple[int, ...]], ...] = ()   # body, feet, face, left_hand, right_hand (layout 2: body, feet, extra)
    def idx(self, name: str) -> int | None: ...
    def group(self, name: str) -> tuple[int, ...]: ...
LAYOUTS: dict[int, Layout]
def get_layout(layout_id: int) -> Layout: ...
# Semantic names: COCO body/feet names exactly as in SPEC section 6 ('nose', 'left_eye', ...,
# 'right_heel'); Halpe extras 'head', 'neck', 'hip'; face 'face_0'..'face_67';
# hands '{left|right}_hand_{0..20}' plus aliases '{side}_wrist_h', '{side}_thumb_cmc',
# '{side}_thumb_mcp', '{side}_thumb_ip', '{side}_thumb_tip', '{side}_{index|middle|ring|pinky}_{mcp|pip|dip|tip}'.

# protocol.py
@dataclass
class FramePacket:
    device_id: str               # 16 lowercase hex chars
    frame_seq: int
    capture_ts_ns: int           # phone clock (elapsedRealtime base), start of exposure
    exposure_ns: int
    rolling_skew_ns: int
    image_w: int
    image_h: int
    layout_id: int
    infer_time_ms: float
    person_score: float
    bbox: tuple[int, int, int, int]
    flags: int
    kpts: np.ndarray             # (K, 3) float32: x, y, conf (decoded)
    @property
    def effective_ts_ns(self) -> int: ...   # capture + exposure//2 + skew//2 (phone clock)
    has_person: bool             # properties: flags & FLAG_PERSON
    ts_realtime: bool            #             flags & FLAG_TS_REALTIME
    ts_converted: bool           #             flags & FLAG_TS_CONVERTED
@dataclass
class SyncPing: seq: int; t_hub_send_ns: int
@dataclass
class SyncPong: device_id: str; seq: int; t_hub_send_ns: int; t_phone_recv_ns: int; t_phone_send_ns: int
@dataclass
class JsonMessage: type: int; body: dict; flags: int = 0
def decode(data: bytes, strict_layout: bool = False) -> FramePacket | SyncPing | SyncPong | JsonMessage | None: ...
    # strict_layout: a FRAME must carry a known layout_id with exactly that layout's num_kpts
def encode_frame(p: FramePacket) -> bytes: ...
def encode_ping(p: SyncPing) -> bytes: ...
def encode_pong(p: SyncPong) -> bytes: ...
def encode_json(msg_type: int, body: dict, flags: int = 0) -> bytes: ...
MSG_HELLO, MSG_STATUS, MSG_CONFIG, MSG_COMMAND, MSG_FRAME, MSG_SYNC_PING, MSG_SYNC_PONG, MSG_BEACON
FLAG_PERSON = 1 << 0; FLAG_TS_REALTIME = 1 << 1; FLAG_ROTATED_CROP = 1 << 2; FLAG_TS_CONVERTED = 1 << 3
PORT_UDP = 39500; PORT_BEACON = 39501; PORT_HTTP = 39580; PORT_LIVELINK = 39600; PORT_VMC = 39539
```

## Calibration (`calibration/`)

```python
# calibration/store.py
@dataclass
class CameraCalib:
    device_id: str
    name: str
    image_size: tuple[int, int]          # (w, h)
    K: np.ndarray                        # (3, 3)
    dist: np.ndarray                     # (5,)  k1 k2 p1 p2 k3
    R: np.ndarray                        # (3, 3) world -> camera
    t: np.ndarray                        # (3,)   world -> camera, metres
    intrinsics_rms_px: float = 0.0
    extrinsics_rms_px: float = 0.0
    def project(self, X_w: np.ndarray) -> np.ndarray: ...       # (N,3) -> (N,2) distorted px
    def undistort_norm(self, uv: np.ndarray) -> np.ndarray: ... # (N,2) px -> (N,2) normalised
    def matches_image_size(self, w: int, h: int) -> bool: ...
    @property
    def center_w(self) -> np.ndarray: ...                        # camera centre in world
    # also: P, diagonal_px, to_camera(), to_json(), from_json()
@dataclass
class BoardConfig:
    cols: int = 7; rows: int = 5; square_m: float = 0.110; marker_m: float = 0.082
    dictionary: str = "DICT_4X4_50"
    # to_json(), from_json()
@dataclass
class Calibration:
    cameras: list[CameraCalib]
    board: BoardConfig                   # default BoardConfig()
    world: dict                          # {"method": ..., "floor_z": 0.0, ...optional keys (SPEC 9)}
    created: str = ""
    def by_device(self, device_id: str) -> CameraCalib | None: ...
    floor_z: float                       # property
    device_ids: list[str]                # property
    def to_json(self) -> dict: ...
    @classmethod
    def from_json(cls, d: dict) -> "Calibration": ...
    @staticmethod
    def load(path) -> "Calibration": ...
    def save(self, path) -> None: ...

# calibration/session.py  (driven by the dashboard / API; thread-safe; CPU work in a thread pool)
class CalibrationSession:
    def __init__(self, board: BoardConfig, data_dir: Path, executor=None, *,
                 initial: Calibration | None = None, group_tolerance_ns: int = 15_000_000,
                 slot_tolerance_ns: int = 40_000_000, max_pending: int = 64,
                 record_dir: Path | None = None, target_views: int = 25, min_views: int = 8,
                 floor_origin: str = "board_origin", board_thickness_m: float = 0.0,
                 provisional_camera_height_m: float = 1.5, max_backups: int = 20): ...
    def add_frame(self, device_id: str, t_hub_ns: int, jpeg: bytes, image_size: tuple[int,int] | None = None,
                  intrinsics_hint=None, *, name: str | None = None, distortion_hint=None,
                  slot: int | None = None, upright_deg: float | None = None) -> None: ...
        # decode + detect asynchronously; slot = X-KF-Slot, upright_deg = STATUS upright_rotation_deg
    def set_step(self, step: str) -> None: ...        # "intrinsics" | "extrinsics" | "floor" | "idle";
        # entering "floor" (and "extrinsics" after a solve) starts a new capture
    def compute_intrinsics(self, device_id: str | None = None) -> dict: ...
    def compute_extrinsics(self, ref_device: str | None = None, refine_intrinsics: bool = False,
                           auto_intrinsics: bool = True, merge: bool = True) -> dict: ...
        # summary: cameras_added/moved/carried_over/dropped, aligned_on, world_kept, needs_confirm, warning,
        #   per_camera_views, views_inconsistent, cameras_reinitialised
    def set_floor_from_board(self) -> dict: ...       # views_used, views_total, placements, warning
    def set_floor_from_points(self, foot_points_w: np.ndarray, foot_height_m: float = 0.0,
                              upright_deg: Mapping[str, float] | None = None) -> dict: ...
    def refine_from_keypoints(self, keypoints: np.ndarray, conf: np.ndarray | None = None, **kwargs) -> dict: ...
    def result(self) -> Calibration | None: ...
    def save(self, path: Path | None = None, force: bool = False) -> Path: ...
        # default data_dir/calibration.json, backups in calibration_backups/;
        # RuntimeError while recomputed intrinsics are not in the result
    def status(self) -> dict: ...                     # cheap; groups are counted in the thread pool
        # (extrinsics.groups_available / static_groups / slot_groups / stale)
    def reset(self, step: str | None = None) -> None: ...
    def overlay(self, device_id: str) -> dict: ...    # ChArUco corners of the latest detection
    def flush(self, timeout: float | None = None) -> bool: ...
    def close(self) -> None: ...
BACKUP_DIR_NAME = "calibration_backups"; CALIBRATION_FILE_NAME = "calibration.json"
def saved_calibrations(path: Path) -> list[dict]: ...    # calibration.json, then its backups newest first:
    # name, kind ("current" | "backup"), created, modified, bytes, cameras, device_ids, names, world, error
def saved_calibration_path(path: Path, name: str) -> Path | None: ...
    # "calibration.json" or "calibration_backups/<backup name>" -> existing file; None for any other name

# calibration/offline.py: calibrate_frames_dir(...), cli_main(argv)   (`kifive-hub calibrate`)
# calibration/board.py:   BOARD_PRESETS, board_preset(paper), write_png(), write_pdf(), cli_main(argv)   (`kifive-hub board`)
```

## Fusion (`engine.py` and friends)

```python
# clocksync.py
class ClockModel:
    def __init__(self, max_samples: int = 120, keep_fraction: float = 0.30, min_fit_span_s: float = 5.0,
                 max_rtt_ms: float = 50.0, min_ready: int = 5, jump_reset_ms: float = 500.0): ...
    def add_pong(self, t_hub_send_ns: int, t_phone_recv_ns: int, t_phone_send_ns: int, t_hub_recv_ns: int) -> bool: ...
        # True if accepted; 3 consecutive pongs > jump_reset_ms off the model restart it (resets += 1)
    def phone_to_hub(self, t_phone_ns: int) -> int: ...
    def hub_to_phone(self, t_hub_ns: int) -> int: ...
    ready: bool            # at least 5 accepted samples
    num_samples: int
    offset_ns: float; drift_ppm: float; rtt_ns: float; uncertainty_ns: float
    rejected: int; resets: int
    def reset(self) -> None: ...
    def stats(self) -> dict: ...

# buffer.py: FrameBuffer (interval_stats() -> (median, p90, max) ns of the last 120 capture intervals,
#            interval_summary() -> {p50, p90, max, long} ms | None, fps = 1 / median, interval_hi_ns),
#            SampleRules (interpolation gap / hold limits from median and p90 interval, hold conf decay;
#            SPEC 7.2), SampleInfo(mode, t0_ns, t1_ns, image_size, conf_factor, stale),
#            DelayController(min_ms=15, max_ms=250, margin_ms, initial_ms, rise_tau_s, fall_tau_s,
#            percentile, max_rise_rate=0.5) with need_ns (unclamped need + margin), adaptive, limited,
#            SyncBuffers(..., rules=None, stale_ns=2 s, max_future_ns=100 ms, max_latency_ns=1 s,
#            interval_percentile=90): push() -> bool (False = bad_time), update_delay(now_ns, device_ids),
#            delay_need_ns(device_id) (p90 latency + p90 interval), is_fresh(), sample(), reset_device(), stats()

# triangulation.py: Triangulator(cameras, layout, cfg)(kpts_px, active) -> TriangulationResult (points, valid,
#            conf, views, used, ..., xn = undistorted normalised inputs); SingleViewContinuation(tri,
#            max_ms=500, conf_factor=0.3, max_dist_m=0.5, min_depth_m=0.2): reset(), set_reference(t_ns,
#            points, mask), usable(t_ns) -> (K,) bool, apply(t_ns, res) -> (K,) bool continued (SPEC 7.3)

# engine.py
@dataclass
class EngineConfig: ...   # flat, all tunables from SPEC section 7 (= hub.toml [engine]); from_dict() ignores unknown keys;
                          # sample_rules() -> SampleRules, triangulation_config()
def drop_stale_views(kp, active, stale, min_conf, single_ok=None) -> np.ndarray: ...
    # SPEC 7.3: zero the conf of stale views (C, K) where >= 2 fresh views, or 1 + continuation; returns the drop mask
@dataclass
class PoseResult:
    timestamp_ns: int             # T (hub clock)
    joints_w: np.ndarray          # (K, 3) filtered keypoints in world metres (NaN when invalid)
    joint_conf: np.ndarray        # (K,)
    views_used: np.ndarray        # (K,) int
    bone_local_rot: np.ndarray    # (B, 4) wxyz, world-frame convention (SPEC 2.1)
    bone_local_pos: np.ndarray    # (B, 3) metres
    bone_global_rot: np.ndarray   # (B, 4)
    bone_global_pos: np.ndarray   # (B, 3)
    curves: dict[str, float]
    contacts: tuple[bool, bool]
    per_camera: dict[str, dict]   # device_id -> {"used", "reproj_px", "swapped", "sample", "bad_time", ...}
    layout_id: int = 1
    delay_ns: int = 0
    valid: np.ndarray | None = None          # (K,) bool
    bone_observed: np.ndarray | None = None  # (B,) bool, debounced (observed_debounce_ms, SPEC 7.6)
    root_scale: float = 1.0
    compute_ms: float = 0.0
    single_view: np.ndarray | None = None    # (K,) bool: continued from one view this tick (SPEC 7.3)
    curve_values: list[float]     # property, CURVE_NAMES order
    def to_json(self, include_joints: bool = True) -> dict: ...
class FusionEngine:
    def __init__(self, cfg: EngineConfig | None = None, calibration: Calibration | None = None, layout_id: int = 1): ...
    def set_calibration(self, calibration: Calibration | None) -> None: ...  # also restarts filter + solver motion state
    def on_frame(self, pkt: FramePacket, t_capture_hub_ns: int, t_recv_hub_ns: int) -> bool: ...
        # False: wrong layout, or impossible capture time (counted as bad_time)
    def step(self, now_ns: int) -> PoseResult | None: ...   # None until calibrated and >= 2 views;
        # T = now - delay increases strictly from step to step
    def reset_device(self, device_id: str) -> None: ...      # call when that phone's ClockModel resets
    def set_filter_strength(self, strength: float) -> float: ...            # clamped [0.1, 10]; ValueError on NaN/inf
    def set_fixed_delay(self, delay_ms: float | None) -> float | None: ...  # None = adaptive; [0, 1000] ms;
        # rises at <= 0.5 x elapsed time; T never goes back; ValueError on NaN/inf
    def set_proportions_mode(self, mode: str) -> None: ...   # "standard" | "actor"
    def sample_keypoints(self, device_id: str, t_hub_ns: int): ...  # interpolated 2D keypoints (calibration collectors)
    def device_stats(self, now_ns: int | None = None) -> dict[str, dict]: ...
        # per phone: frames, wrong_layout, layout_id, layout_ok, bad_time, bad_time_recent, uncalibrated,
        # in_calibration, image_size, image_size_ok, latency_p90_ms, delay_need_ms, delay_limited, fps,
        # interval_ms {p50, p90, max, long} | None, irregular, age_ms, contributing
    def capture_proportions(self) -> None: ...
    def reset_face_neutral(self) -> None: ...
    def reset(self) -> None: ...
    def stats(self) -> dict: ...   # incl. delay_ms, delay_target_ms, delay_need_ms, delay_max_ms, delay_limited
    @property
    def delay_ns(self) -> int: ...
# Use the setters above; do not touch engine.filter / engine.buffers / engine.solver from outside.

# skeleton.py
BONES: tuple[str, ...]            # 64 names, parents first, 'root' at 0
PARENTS: tuple[int, ...]          # -1 for root
REST_POS_W: np.ndarray            # (64, 3) rest global positions, metres (SPEC section 8)
def rest_local_offsets(proportions: dict | None = None) -> np.ndarray: ...   # (64, 3)
def fk(local_rot: np.ndarray, local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # globals
CURVE_NAMES: tuple[str, ...]      # SPEC 7.7 order: ARKit curves then kf_* curves
FACE_CURVE_NAMES: tuple[str, ...] # ARKit subset only
class ProportionsEstimator: ...   # SPEC 7.5
```

## Outputs

```python
# outputs/livelink.py
def encode_static(subject: str, role: int, bones: Sequence[str], parents: Sequence[int], curves: Sequence[str]) -> tuple[bytes, int]: ...  # (packet, static_id)
def encode_frame(subject: str, static_id: int, frame_seq: int, timestamp_s: float,
                 transforms_ue: np.ndarray, curves: Sequence[float]) -> bytes: ...            # transforms (B, 7) tx ty tz qx qy qz qw
def pose_to_ue_transforms(pose: PoseResult) -> np.ndarray: ...   # applies SPEC 2.1 W -> U
class LiveLinkOutput:
    def __init__(self, host: str = "127.0.0.1", port: int = 39600, subject: str = "KiFive",
                 face_subject: str | None = "KiFive_Face", static_interval_s: float = 1.0,
                 sock=None, sockaddr: tuple[str, int] | None = None, resolver=None): ...
    def send(self, pose: PoseResult) -> None: ...                # also re-sends STATIC every 1 s
    def set_target(self, host: str, port: int, sockaddr: tuple[str, int] | None = None) -> None: ...
    addr -> (host, port)                                         # configured; stats() adds 'resolved' and 'resolve_error'
    def force_static(self) -> None: ...
    def close(self) -> None: ...
    def stats(self) -> dict: ...
# outputs/osc.py: def osc_message(address: str, *args) -> bytes ; def osc_bundle(messages: list[bytes], timetag: int = 1) -> bytes
#                 def pack_bundles(messages, max_bytes: int = 1400, timetag: int = 1) -> list[bytes]
# outputs/vmc.py:  class VmcOutput(host="127.0.0.1", port=39539, max_bytes=1400, send_upper_chest=True, vrm0=True,
#                  perfect_sync=False, sock=None, sockaddr=None, resolver=None): send(pose), set_target(host, port, sockaddr=None),
#                  close(), stats()
# outputs/target.py: class UdpTarget(host, port, *, sockaddr=None, refresh_s=30.0, resolver=None, background=True):
#                  .sockaddr (numeric (ip, port) or None while a name resolves), .set(host, port, sockaddr=None), .error, .stats();
#                  async def resolve_ipv4_async(host, port, timeout_s=3.0) -> str  # raises OSError
```

## Models and the 2D reference

```python
# models.py
@dataclass
class ModelSpec: id: str; name: str; url: str; layout_id: int; input_w: int; input_h: int; ...
CATALOG: dict[str, ModelSpec]; DETECTOR: ModelSpec; DEFAULT_MODEL_ID = "rtmw-m-256"
PRECISIONS = ("fp32", "a16w8"); QUANTIZED_PRECISIONS = ("a16w8",)
def variant_id(base_id: str, precision: str = "a16w8") -> str: ...       # "<base_id>-a16w8"
def split_variant_id(model_id: str) -> tuple[str, str]: ...             # ("rtmw-m-256", "a16w8")
def catalog_layout_id(model_id: str) -> int | None: ...                 # layout of a catalogue model or its variant
def is_model_id(model_id: Any) -> bool: ...                             # well-formed id: [a-z0-9][a-z0-9._-]{0,63}
NPU_NEEDS_QUANTIZED_SOCS: frozenset[str]    # STATUS soc values without fp16 on the NPU (= Android HtpSoc list)
def soc_needs_quantized(soc: Any) -> bool: ...
def models_root(data_dir: Path | str) -> Path: ...     # <data_dir>/models, the hub's model store
def fetch(model_id: str, data_dir: Path, force: bool = False, progress=None, *, cache_dir=None,
          verify: bool = True) -> Path: ...  # returns model dir with meta.json, pose.onnx, det.onnx
def list_local(data_dir: Path) -> list[dict]: ...      # meta.json objects (variants right after their base)
def index_json(data_dir: Path) -> dict: ...            # {"models": [...]}
def model_file(data_dir: Path, model_id: str, filename: str) -> Path | None: ...
def missing_dependency_message(e: ImportError) -> str: ...
def cli_main(argv=None, data_dir=None) -> int: ...     # `kifive-hub models`; data dir default $KIFIVE_DATA_DIR, else ~/.kifive

# quantize.py (`kifive-hub models quantize`)
def quantize(base_id: str, data_dir: Path, images=None, num_samples: int = 200, *, num_eval: int = 48,
             weight_type: str = "uint8", per_channel: bool = True, upright_deg: float | None = None,
             seed: int = 0, augment=None, force: bool = False, cache_dir=None, progress=None,
             htp_socs=None, htp_eval_crops: int = 0) -> Path: ...
    # writes <data_dir>/models/<base_id>-a16w8/ (pose.onnx QDQ, det.onnx copied, meta.json with
    # "precision", "base_id", "quant_eval"; source.json not served)

# pose2d.py (Python reference of SPEC 4.7, onnxruntime CPU)
class TopDownPose2D:
    def __init__(self, model_dir: Path, providers: list[str] | None = None, *, detector_interval: int = 30,
                 track_conf: float = 0.3, track_min_kpts: int = 6, track_expand: float = 0.10,
                 replace_iou: float = 0.5, refine: bool = True, intra_op_num_threads: int | None = None): ...
    def __call__(self, image_bgr: np.ndarray, upright_deg: float = 0.0) -> tuple[np.ndarray, tuple, float]: ...  # (K,3), bbox, score
def warp_matrix(center, scale, rot_deg, out_w, out_h, inv=False) -> np.ndarray: ...  # mmpose get_warp_matrix
def sample_yuv_affine(y, u, v, inv_warp, out_w, out_h, mean, std, to_rgb=True) -> np.ndarray: ...  # (3, H, W) float32
def decode_simcc(simcc_x, simcc_y, split_ratio=2.0, refine=True) -> tuple[np.ndarray, np.ndarray]: ...
```

## App wiring (`app.py`, `net/`)

`app.py` owns one asyncio loop: UDP endpoint (`net/udp.py`), HTTP/WS server (`net/http.py`),
the fusion tick (`FusionEngine.step` at `output_fps`), outputs, the beacon, the ping scheduler,
the `CalibrationSession`, and the recorder. Phone registry entries hold the phone's address,
last HELLO/STATUS, `ClockModel`, counters and the desired CONFIG.

* `net/udp.py`: `make_udp_socket(host, port, rcvbuf=4<<20) -> socket` (bound, non-blocking,
  Windows `SIO_UDP_CONNRESET`/`NETRESET` off via `disable_udp_connreset(sock) -> bool`).
  `UdpHub(cfg, *, config_for, on_frame=None, on_datagram=None, on_event=None, clock=clock.now_ns,
  validate_pongs=True, max_pending_pings=32, rx_watchdog_s=2.0)`: `start()`, `stop()`,
  `reopen() -> bool`, `receive_stalled(now) -> bool`, `send_config(ph)`, `send_config_all()`
  (per-phone errors isolated), `send_command(device_id, cmd)`, `forget(device_id)`. on_event kinds:
  new, online, offline, info, clock_reset (the app then calls `engine.reset_device`). stats() adds
  tap_errors, socket_errors, reopens. `Phone`: `pong_log`, `upright_deg()`, `model_layout_id()`,
  `model_status()` (STATUS `model`: id, layout_id, backend, loaded, precision, error, detail, typed or
  None), `camera_size()`, `intrinsics_hint()`, `distortion_hint()`, to_json() adds `ts_converted` and
  the optional STATUS `stats` keys (None when not reported): `power_save`, `sustained_perf`,
  `debuggable`, `thermal_headroom`, `camera_fps`, `timings_ms` (frame_ms, copy_ms, sample_ms, pose_ms,
  decode_ms, det_ms, det_input_ms, det_run_ms), `det_per_s`, `phone_interval_ms` {p50, p90, max}.
  `BeaconSender`, `beacon_payload()`, `parse_beacon()`.
* `net/phone.py` `PhoneClient` (Python reference phone): `note_ping(t_hub_send_ns, t_phone_recv_ns)`,
  `hub_offset_ns()`, `hub_estimate(t_phone_ns)`, `calib_interval_ns()`,
  `calib_slot(t_eff_phone_ns, frame_period_ns) -> int | None`, `last_calib_slot`,
  `upload_jpeg(..., slot=None)`.
* `net/http.py`: `create_app(hub)`, `async start_http(hub, host, port) -> (runner, port)`, `same_origin(request)`, middleware
  `guard_state_changes`, `SHUTDOWN_TIMEOUT_S = 2.0`.
* `app.py`: `HubApp(cfg, *, calibration=None, load_calibration=True, persist_settings=True)` with `start()`, `stop()`,
  `run(stop_event=None)`, `command(msg) -> dict`, `calibration_action(action, args) -> dict`,
  `handle_upload(device_id, headers, body) -> (status, message)`, `state() -> dict`,
  `tick(now_ns)`, `HubApp.tick_pacer` ('thread' on Windows, else 'asyncio'), `HubApp.spawn(coro)`,
  `HubApp.engine_settings()`, `HubApp.recording_error`, `HubApp.calib_last`,
  `phone_value(device_id, key, *, warn=True)` (a phone's CONFIG value: its override, else `[phones]`),
  `calibration_files() -> list[dict]` (`saved_calibrations`, reads files: call off the loop),
  `models_state() -> dict` (state `models`), `model_warnings() -> list[dict]`;
  `MODEL_SCAN_INTERVAL_S = 5.0` (model store re-read);
  `phone_perf_warnings(d, fs, delay_max_ms) -> list[dict]` (a phone's dashboard row and its
  `device_stats()` -> `{"level", "text", "cause"}`, causes debuggable, battery, thermal, npu, fps,
  irregular, delay; thresholds `LOW_FPS`, `CAMERA_FPS_FRACTION`, `LOW_BATTERY_PCT`,
  `MAX_GAP_PERIODS`, `NPU_POSE_MS`, `THERMAL_HEADROOM_WARN`), `phone_timing_summary(d) -> str | None`
  (the row's `timing` line).
  `Metronome(period_ns, callback, *, spin_ns=1_000_000)` with `start(loop)` / `stop()`;
  `set_timer_resolution(fine) -> bool` (Windows `timeBeginPeriod(1)` / `timeEndPeriod(1)`).
* `recorder.py`: `RecordingWriter(path, header, calibration)` (`.error`), `RecordingReader`,
  `SETTINGS_EVENT = "settings"`, `ENGINE_EVENTS`, `apply_engine_settings(engine, settings)`,
  `replay(source, engine=None, *, speed=1.0, output_fps=None, calibration=None,
  use_recorded_calibration=True, use_recorded_settings=True, on_pose=None, stop=None, ...)
  -> (engine, ReplayStats)`, `ReplayStats.clock_resets`.
* `config.py`: `load_config(path=None, data_dir=None, ...)`, `HubConfig` (sections hub, network, phones, engine, outputs,
  calibration, web, recording; `data_dir`, `calibration_path`, `recordings_dir`, `snapshots_dir`,
  `calib_frames_dir`), `DashboardSettings` (`<data_dir>/dashboard.json`; `model_id`, `phone_config`
  `{device_id: {key: value | None}}` besides the output / engine settings and `phone_names`;
  `apply_to(cfg)` skips invalid values with a warning), `check_phone_setting(key, value, layout_id,
  where="")`, `PHONE_SETTING_RANGES`, `PHONE_CONFIG_KEYS` (the keys `set_phone_config` accepts),
  `resolve_data_dir(cli_value=None, config_value=None)` (`--data-dir` > `$KIFIVE_DATA_DIR` >
  config `data_dir` > `~/.kifive`).
* `sim.py` `SimConfig`: `ts_unknown: tuple[int, ...] = ()`, `ts_convert: bool = True`,
  `sleep_s: float = 10800.0` (CLI `--ts-unknown I[,I]`, `--ts-no-convert`).
  `Simulator.install_ground_truth(save=False, timeout_s=10.0) -> dict` (`load` of the true
  calibration; CLI `--install-gt`, `--save-gt` = `save=True`).
* `cli.py`: `main(argv=None)`, `COMMANDS`, `replay_path(name, recordings_dir) -> Path` (`NAME`,
  else `<recordings_dir>/NAME`, else `<recordings_dir>/NAME.kfrec`).
