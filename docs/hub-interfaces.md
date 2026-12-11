# Hub internal interfaces

The hub (`hub/kifive_hub`) is built by several people/agents in parallel. These signatures are
the seams between modules. Keep them stable; extend with keyword arguments that have defaults.
All arrays are `numpy.ndarray`. Times are integers in nanoseconds of the hub clock
(`time.monotonic_ns()`) unless a name ends in `_s`.

## Shared value types

```python
# layouts.py
@dataclass(frozen=True)
class Layout:
    id: int                      # 1 = COCO-WholeBody-133, 2 = Halpe-26
    name: str
    num_kpts: int
    names: tuple[str, ...]       # semantic names, see below
    flip_pairs: tuple[tuple[int, int], ...]
    body_indices: tuple[int, ...]  # indices usable for person-box tracking (body + feet)
    def idx(self, name: str) -> int | None: ...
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
    capture_ts_ns: int           # phone clock, start of exposure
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
    def effective_ts_ns(self) -> int: ...   # capture + exposure/2 + skew/2 (phone clock)
@dataclass
class SyncPing: seq: int; t_hub_send_ns: int
@dataclass
class SyncPong: device_id: str; seq: int; t_hub_send_ns: int; t_phone_recv_ns: int; t_phone_send_ns: int
@dataclass
class JsonMessage: type: int; body: dict
def decode(data: bytes) -> FramePacket | SyncPing | SyncPong | JsonMessage | None: ...
def encode_frame(p: FramePacket) -> bytes: ...
def encode_ping(p: SyncPing) -> bytes: ...
def encode_pong(p: SyncPong) -> bytes: ...
def encode_json(msg_type: int, body: dict) -> bytes: ...
MSG_HELLO, MSG_STATUS, MSG_CONFIG, MSG_COMMAND, MSG_FRAME, MSG_SYNC_PING, MSG_SYNC_PONG, MSG_BEACON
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
    @property
    def center_w(self) -> np.ndarray: ...                        # camera centre in world
@dataclass
class BoardConfig:
    cols: int = 7; rows: int = 5; square_m: float = 0.055; marker_m: float = 0.041
    dictionary: str = "DICT_5X5_100"
@dataclass
class Calibration:
    cameras: list[CameraCalib]
    board: BoardConfig
    world: dict                          # {"method": ..., "floor_z": 0.0}
    created: str = ""
    def by_device(self, device_id: str) -> CameraCalib | None: ...
    @staticmethod
    def load(path) -> "Calibration": ...
    def save(self, path) -> None: ...

# calibration/session.py  (driven by the dashboard / API; thread-safe; CPU work in a thread pool)
class CalibrationSession:
    def __init__(self, board: BoardConfig, data_dir: Path, executor=None): ...
    def add_frame(self, device_id: str, t_hub_ns: int, jpeg: bytes, image_size: tuple[int,int] | None = None,
                  intrinsics_hint=None) -> None: ...  # decode + detect asynchronously
    def set_step(self, step: str) -> None: ...        # "intrinsics" | "extrinsics" | "floor" | "idle"
    def compute_intrinsics(self, device_id: str | None = None) -> dict: ...
    def compute_extrinsics(self) -> dict: ...
    def set_floor_from_board(self) -> dict: ...
    def set_floor_from_points(self, foot_points_w: np.ndarray) -> dict: ...
    def result(self) -> Calibration | None: ...
    def save(self, path: Path) -> Path: ...
    def status(self) -> dict: ...                       # JSON-able progress for the dashboard
    def reset(self, step: str | None = None) -> None: ...
```

## Fusion (`engine.py` and friends)

```python
# clocksync.py
class ClockModel:
    def add_pong(self, t_hub_send_ns: int, t_phone_recv_ns: int, t_phone_send_ns: int, t_hub_recv_ns: int) -> None: ...
    def phone_to_hub(self, t_phone_ns: int) -> int: ...
    ready: bool            # at least 5 accepted samples
    offset_ns: float; drift_ppm: float; rtt_ns: float; uncertainty_ns: float
    def stats(self) -> dict: ...

# engine.py
@dataclass
class EngineConfig: ...   # all tunables from SPEC section 7 (thresholds, filter params, delay bounds, output fps, proportions mode)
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
class FusionEngine:
    def __init__(self, cfg: EngineConfig, calibration: Calibration | None = None, layout_id: int = 1): ...
    def set_calibration(self, calibration: Calibration | None) -> None: ...
    def on_frame(self, pkt: FramePacket, t_capture_hub_ns: int, t_recv_hub_ns: int) -> None: ...
    def step(self, now_ns: int) -> PoseResult | None: ...   # None until calibrated and >= 2 views
    def capture_proportions(self) -> None: ...
    def reset_face_neutral(self) -> None: ...
    def reset(self) -> None: ...
    def stats(self) -> dict: ...
    @property
    def delay_ns(self) -> int: ...

# skeleton.py
BONES: tuple[str, ...]            # 64 names, parents first, 'root' at 0
PARENTS: tuple[int, ...]          # -1 for root
REST_POS_W: np.ndarray            # (64, 3) rest global positions, metres (SPEC section 8)
def rest_local_offsets(proportions: dict | None = None) -> np.ndarray: ...   # (64, 3)
def fk(local_rot: np.ndarray, local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # globals
CURVE_NAMES: tuple[str, ...]      # SPEC 7.7 order: ARKit curves then kf_* curves
FACE_CURVE_NAMES: tuple[str, ...] # ARKit subset only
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
                 face_subject: str | None = "KiFive_Face"): ...
    def send(self, pose: PoseResult) -> None: ...                # also re-sends STATIC every 1 s
    def close(self) -> None: ...
# outputs/osc.py: def osc_message(address: str, *args) -> bytes ; def osc_bundle(messages: list[bytes], timetag: int = 1) -> bytes
# outputs/vmc.py:  class VmcOutput(host="127.0.0.1", port=39539): send(pose), close()
```

## Models and the 2D reference

```python
# models.py
@dataclass
class ModelSpec: id: str; name: str; url: str; layout_id: int; input_w: int; input_h: int; ...
CATALOG: dict[str, ModelSpec]; DETECTOR: ModelSpec; DEFAULT_MODEL_ID = "rtmw-m-256"
def fetch(model_id: str, data_dir: Path, force: bool = False, progress=None) -> Path: ...  # returns model dir with meta.json, pose.onnx, det.onnx
def list_local(data_dir: Path) -> list[dict]: ...      # meta.json objects
def index_json(data_dir: Path) -> dict: ...            # {"models": [...]}

# pose2d.py (Python reference of SPEC 4.7, onnxruntime CPU)
class TopDownPose2D:
    def __init__(self, model_dir: Path, providers: list[str] | None = None): ...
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
