# kifive — system specification

kifive is a markerless multi-phone motion-capture system that streams into Unreal Engine.
Three or more Snapdragon Android phones each run a 2D whole-body keypoint model (RTMW by
default) on the Hexagon NPU and send keypoints with capture timestamps over Wi-Fi. A Python
hub on the PC next to Unreal syncs the clocks, triangulates, filters, solves bone rotations
(body, fingers, face curves) and streams the result to a Live Link source plugin in Unreal
(and optionally over VMC/OSC).

This file is the contract between the three code bases. Anything that crosses a process
boundary (packets, files, coordinate frames, bone names) is defined here, byte for byte.
When code and this spec disagree, fix one of them; never let them drift.

```
 phone 1..N (android/)          PC: hub (hub/)                         Unreal (unreal/)
 Camera2 60 fps                 UDP 39500  <- FRAME / PONG / HELLO      KiFiveLiveLink plugin
 detector + RTMW on HTP  -----> clock sync, ring buffers                UDP 39600 <- KFLL
 FRAME packets (UDP)            interpolate -> triangulate -> filter     Live Link subject
 JPEG uploads (HTTP)    <-----> calibration, dashboard (HTTP 39580)     Live Link Pose node
                                solve rotations + face curves  -------> (+ humanoid retarget)
                                outputs: KFLL (UDP 39600), VMC (39539)
```

## 1. Repository layout

```
android/            Capture app. Gradle (AGP 9.5.3, Gradle 9.9.4 wrapper, Kotlin 2.5.0,
                    compileSdk 37.2, minSdk 31, targetSdk 37), package app.kifive.capture.
  core/             Pure Kotlin/JVM module: protocol codec, YUV sampling, affine math,
                    SimCC decode, detector decode, person tracker. No Android deps. JUnit tests.
  app/              Android app: Camera2, ONNX Runtime (QNN HTP), networking, Compose UI.
hub/                Python >= 3.11 package kifive_hub (pip install -e hub[dev]).
  kifive_hub/       see section 12
  tests/
unreal/KiFiveLiveLink/   UE 5.5+ plugin. Source/KiFiveLiveLink (runtime module).
  Source/ThirdParty-free pure C++ core in Source/KiFiveLiveLink/Private/Core/ (no UE
  headers) so wire parsing and retarget math compile and unit-test with g++ outside UE.
  Tests/            g++ test harness for the pure C++ core (make / cmake).
protocol/testvectors/   Golden binary packets shared by the Python, Kotlin and C++ tests.
docs/               SPEC.md (this file), SETUP.md (user guide), research notes.
```

## 2. Conventions

### 2.1 Units and frames

| Frame | Handedness | Up | Units | Used by |
|---|---|---|---|---|
| Hub world `W` | right-handed | +Z | metres | calibration, triangulation, solver |
| Camera `C` (OpenCV) | right-handed | -Y (x right, y down, z forward) | metres | calibration |
| Unreal `U` | left-handed | +Z | centimetres | KFLL packets, plugin |
| Unity `Y` (VMC) | left-handed | +Y | metres | VMC output |

* `x_C = R · x_W + t` (OpenCV convention). `R`, `t` are stored per camera in the calibration file.
* Hub world origin is on the floor. Z is up (opposite gravity). X and Y lie in the floor plane.
* **Character rest frame** (KiFive skeleton rest pose, T-pose): the character faces **-Y_W**,
  its left side is **+X_W**, up is +Z_W. In Unreal this is facing **+Y_U** with left = +X_U,
  which matches the UE5 Mannequin asset.
* `W -> U`: `p_U = 100 · (x, -y, z)`. Quaternion `(w, x, y, z)_W -> (w, -x, y, -z)_U`.
* `W -> Y` (Unity): `p_Y = (-x, z, -y)`. Quaternion `(w, x, y, z)_W -> (w, x, -z, y)_Y`.
  (General rule for an axis map `M` with det = -1: `p' = M p`, `q' = (w, -M·v)`.)
* Quaternions are unit, Hamilton product, `q = (w, x, y, z)` in Python docs; **on the wire the
  order is `x, y, z, w`** (matches Unreal's FQuat and Unity).
* Image pixel coordinates: origin at the top-left of the top-left pixel's **centre is (0, 0)**
  (OpenCV convention), x right, y down, in the **raw sensor orientation of the ImageReader
  output** (never rotated for display). Calibration JPEGs are encoded from the same raw frames,
  so keypoints and calibration share one pixel frame.

### 2.2 Time

* Phone clock: `SystemClock.elapsedRealtimeNanos()`; identical time base to Camera2 sensor
  timestamps when `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME`.
* Hub clock: `time.monotonic_ns()`.
* A frame's **effective capture time** = `capture_ts_ns + exposure_ns/2 + rolling_skew_ns/2`
  (middle of exposure, middle of rolling-shutter readout), converted to hub time with the
  per-phone clock model (section 7.1).

## 3. Network ports

| Port | Proto | Direction | Purpose |
|---|---|---|---|
| 39500 | UDP | phone <-> hub | HELLO/STATUS/CONFIG/COMMAND (JSON), FRAME, SYNC ping/pong |
| 39501 | UDP broadcast | hub -> LAN | discovery beacon, 1 Hz |
| 39580 | HTTP/WS | phone/browser -> hub | dashboard, JPEG upload, model download, API |
| 39600 | UDP | hub -> Unreal | KFLL Live Link stream (default target 127.0.0.1) |
| 39539 | UDP | hub -> VMC receiver | VMC/OSC (optional, off by default) |

Each phone uses **one** UDP socket (ephemeral local port) for all traffic to/from the hub. The hub
replies to the source address of the phone's last packet.

## 4. Phone <-> hub UDP protocol ("KFV1")

All multi-byte integers and floats are **little-endian**. Every datagram starts with:

| Off | Size | Field |
|---|---|---|
| 0 | 4 | magic, ASCII `KFV1` (bytes `4B 46 56 31`) |
| 4 | 1 | type |
| 5 | 1 | version = 1 |
| 6 | 2 | flags (u16, type specific, 0 if unused) |

Receivers ignore datagrams with the wrong magic, an unknown type or a higher version.

### 4.1 Message types

| Type | Name | Direction | Body |
|---|---|---|---|
| 0x01 | HELLO | phone -> hub | UTF-8 JSON (4.3), sent every 1 s until a CONFIG arrives, then on change |
| 0x02 | STATUS | phone -> hub | UTF-8 JSON (4.3), every 1 s |
| 0x03 | CONFIG | hub -> phone | UTF-8 JSON (4.4), reply to HELLO and on change |
| 0x04 | COMMAND | hub -> phone | UTF-8 JSON (4.4) |
| 0x10 | FRAME | phone -> hub | binary keypoints (4.2) |
| 0x20 | SYNC_PING | hub -> phone | binary (4.5) |
| 0x21 | SYNC_PONG | phone -> hub | binary (4.5) |
| 0x30 | BEACON | hub -> broadcast:39501 | UTF-8 JSON (4.6) |

JSON bodies start at offset 8 and run to the end of the datagram (max 8 KiB).

### 4.2 FRAME (0x10)

Python struct: `'<4sBBHQIqIIHHBBHHH4h'` (56 bytes) followed by `num_kpts` records of `'<hhB'`.

| Off | Type | Field | Notes |
|---|---|---|---|
| 0 | 4s | magic `KFV1` | |
| 4 | u8 | type = 0x10 | |
| 5 | u8 | version = 1 | |
| 6 | u16 | flags | bit0 PERSON (a person was found; if 0 all confs are 0), bit1 TS_REALTIME (timestamp source is REALTIME), bit2 ROTATED_CROP (model ran on a rotated crop; informational) |
| 8 | u64 | device_id | random, generated once per install |
| 16 | u32 | frame_seq | increments per camera frame processed (wraps) |
| 20 | i64 | capture_ts_ns | `Image.getTimestamp()` (start of exposure), phone clock |
| 28 | u32 | exposure_ns | `SENSOR_EXPOSURE_TIME` of this frame (0 if unknown) |
| 32 | u32 | rolling_skew_ns | `SENSOR_ROLLING_SHUTTER_SKEW` (0 if unknown) |
| 36 | u16 | image_w | pixel frame of the keypoints (ImageReader width) |
| 38 | u16 | image_h | |
| 40 | u8 | layout_id | 1 = COCO-WholeBody-133, 2 = Halpe-26 |
| 41 | u8 | reserved = 0 | |
| 42 | u16 | num_kpts | must equal the layout's count |
| 44 | u16 | infer_time_100us | detector+pose time for this frame, in 0.1 ms |
| 46 | u16 | person_score_q | detector/tracker score x 1000, clamp 0..1000 |
| 48 | i16 x4 | bbox x1, y1, x2, y2 | pixels, rounded, clamp to i16 |
| 56 | ... | keypoints | `num_kpts` x (x i16, y i16, conf u8) |

Keypoint encoding: `x_q = clamp(floor(x * 8 + 0.5), -32768, 32767)` (1/8 px units, range +-4096 px),
same for y; `conf_q = clamp(floor(conf * 255 + 0.5), 0, 255)` with `conf` clamped to [0, 1] first.
All quantisation in this spec rounds half up with `floor(v + 0.5)` (not banker's rounding).
Decode: `x = x_q / 8`, `conf = conf_q / 255`. 133 keypoints -> 721 bytes (no IP fragmentation).

### 4.3 HELLO / STATUS JSON (phone -> hub)

```json
{
  "device_id": "9f3c2a1b7d4e5f60",          // 16 lowercase hex chars = the u64 in FRAME
  "name": "Phone A",                         // user-editable on the phone
  "device_model": "SM-S928B", "soc": "SM8650", "android_sdk": 36, "app_version": "0.1.0",
  "state": "idle" | "track" | "calibrate" | "preview",
  "camera": {
    "camera_id": "0", "physical_id": null,  // physical camera id when a logical multi-cam
    "width": 1280, "height": 720, "fps": 60,
    "timestamp_source": "REALTIME" | "UNKNOWN",
    "sensor_orientation": 90,                // CameraCharacteristics.SENSOR_ORIENTATION
    "upright_rotation_deg": 90.0,            // rotation applied to model crops (4.7)
    "focus_locked": true, "focus_distance_diopters": 0.35,
    "exposure_locked": true, "exposure_ns": 4000000, "iso": 800,
    "intrinsics_hint": [fx, fy, cx, cy, s] | null,   // LENS_INTRINSIC_CALIBRATION rescaled to width x height
    "distortion_hint": [k1, k2, p1, p2, k3] | null   // OpenCV order
  },
  "model": {"id": "rtmw-m-256", "layout_id": 1, "backend": "qnn-htp" | "cpu", "loaded": true},
  "stats": {"fps": 59.8, "infer_ms": 9.4, "det_ms": 0.0, "dropped": 12,
            "battery_pct": 81, "battery_temp_c": 37.5, "thermal_status": 0, "charging": true}
}
```

STATUS has the same schema (HELLO is the same object sent before the phone is configured).
Unknown keys must be ignored by the hub; missing keys mean "unknown".

### 4.4 CONFIG / COMMAND JSON (hub -> phone)

CONFIG (full desired state; any key may be absent or null = keep the phone's current value):

```json
{
  "hub_id": "c0ffee12", "hub_name": "studio-pc",
  "http_base": "http://192.168.1.10:39580",
  "mode": "idle" | "track" | "calibrate" | "preview",
  "camera": {"width": 1280, "height": 720, "fps": 60},
  "model_id": "rtmw-m-256",
  "calib_interval_ms": 250,        // JPEG upload period in calibrate mode
  "preview_interval_ms": 500,      // JPEG upload period in preview mode (and in track mode if > 0)
  "preview_max_width": 640,        // downscale for preview uploads (calibrate uploads are full size)
  "jpeg_quality": 90
}
```

COMMAND: `{"cmd": "<name>", ...}`. Commands: `identify` (flash screen/torch 2 s), `lock_focus`,
`unlock_focus`, `lock_exposure`, `unlock_exposure`, `reload_model`, `set_name` (`"name"`),
`snapshot` (upload one full-size JPEG now, even outside calibrate mode).

### 4.5 Clock sync

SYNC_PING (hub -> phone), struct `'<4sBBHIq'` (20 bytes): `seq u32`, `t_hub_send_ns i64`.

SYNC_PONG (phone -> hub), struct `'<4sBBHQIqqq'` (44 bytes): `device_id u64`, `seq u32`,
`t_hub_send_ns i64` (echoed), `t_phone_recv_ns i64`, `t_phone_send_ns i64`.

The phone stamps `t_phone_recv_ns` as soon as the datagram is read and `t_phone_send_ns`
immediately before `send()`, both with `elapsedRealtimeNanos()`. It answers every ping, in any
mode. The hub pings each phone at 10 Hz for the first 10 s after HELLO, then 2 Hz.

### 4.6 BEACON JSON

`{"hub_id": "c0ffee12", "hub_name": "studio-pc", "udp_port": 39500, "http_port": 39580, "version": 1}`
sent to `255.255.255.255:39501` and each interface's directed broadcast address, every second.
The phone listens on 39501 (with a `WifiManager.MulticastLock` held while discovering) and
offers discovered hubs; a manually entered `host[:port]` is always possible.

### 4.7 Phone pipeline (must match the hub's Python reference `kifive_hub.pose2d`)

1. Camera2 delivers `YUV_420_888` at `width x height` (default 1280x720 @ 60 fps), locked focus,
   locked or manual exposure, OIS/EIS off, distortion correction off, zoom ratio 1.0, one
   physical lens. Frames that arrive while the inference thread is busy are dropped
   (`acquireLatestImage`), never queued.
2. **Upright rotation** `theta` (degrees, clockwise rotation that makes the person upright in the
   crop, same sense as `SENSOR_ORIENTATION`: a back camera with orientation 90 on a phone held
   upright in portrait gives `theta = 90`): from the gravity vector projected into the sensor
   image plane, quantised to 90 deg unless the user picks "continuous"; overridable
   (0/90/180/270). Sent in STATUS.
3. **Person box**: if the previous frame's tracked box is valid (>= 6 body keypoints 0..22 with
   conf >= 0.3), box = min/max of those keypoints expanded by 10 % per side; otherwise run the
   detector. The detector also runs every `detector_interval` frames (default 30) and its best
   box replaces the tracked box when IoU < 0.5.
4. **Detector** (YOLOX-tiny HumanArt, end2end ONNX with NMS, input `1x3x416x416`, raw **BGR**
   0..255, no normalisation): letterbox the upright image (scale = min(416/w', 416/h'), top-left
   aligned, pad value 114), outputs `dets [1,N,5]` (x1,y1,x2,y2,score in letterboxed px) and
   `labels [1,N]`; keep label 0 and score >= 0.3; pick the box with the highest
   `score * (0.5 + 0.5*IoU(prev_box))` (IoU term only when a previous box exists); map back.
5. **Pose crop** (mmpose TopDownGetBboxCenterScale + TopDownAffine): center = box center,
   scale = box size x 1.25, then fix aspect to `w/h = input_w/input_h` by growing the short side.
   Build the 2x3 affine that maps the rotated box to the model input (`input_w x input_h`,
   192x256 for RTMW-256) exactly like mmpose `get_warp_matrix(center, scale, rot=-theta,
   output_size)` (mmpose's `rot` turns the crop content counter-clockwise, hence the minus;
   exact geometry and golden values: `protocol/testvectors/pose2d/README.md`); sample the
   YUV image bilinearly through the inverse map (out-of-image = 0
   in RGB before normalisation), convert BT.601 full-range YUV -> RGB, normalise **RGB** with
   mean (123.675, 116.28, 103.53) and std (58.395, 57.12, 57.375), write NCHW float32.
6. **Pose model** outputs `simcc_x [1,K,2*input_w]`, `simcc_y [1,K,2*input_h]`.
   Per keypoint: `ix = argmax(simcc_x)`, `iy = argmax(simcc_y)`; sub-bin refinement by a
   3-point parabola on each axis (`d = 0.5*(l-r)/(l-2c+r)`, clamp +-0.5, skip at edges or when
   the denominator >= 0); location in input px = `(i + d) / 2.0` (simcc_split_ratio 2);
   `conf = 0.5*(max_x + max_y)`; if `conf <= 0` the keypoint is invalid (conf 0).
   Map input px -> image px with the inverse affine.
7. Send FRAME. If no person: flags bit0 = 0, all keypoints zero.

The model catalogue supplies everything model-specific (input size, mean/std, layout) in
`meta.json` (section 5.2), so the phone code is generic over SimCC top-down models.

## 5. HTTP API (hub, port 39580)

| Method & path | Purpose |
|---|---|
| `GET /` | dashboard (static files from `kifive_hub/web/`) |
| `GET /ws` | WebSocket; server pushes JSON `{"type":"status",...}` at 4 Hz and `{"type":"pose",...}` at 30 Hz; client sends `{"type":"command",...}` |
| `POST /api/phones/{device_id}/frame` | JPEG upload. Headers `X-KF-Timestamp` (capture_ts_ns, phone clock, start of exposure), `X-KF-Exposure` (ns), `X-KF-Skew` (ns), `X-KF-Seq`, `X-KF-Kind` (`calib` \| `preview` \| `snapshot`). Body `image/jpeg`, raw sensor orientation, full camera resolution for `calib`/`snapshot`. 204 on success. |
| `GET /api/phones/{device_id}/preview.jpg` | latest preview JPEG |
| `GET /api/state` | full hub state JSON (phones, calibration summary, outputs, pipeline stats) |
| `POST /api/command` | same JSON commands as the WebSocket |
| `GET /models/index.json` | model catalogue (5.2) of models present on the hub |
| `GET /models/{model_id}/{file}` | model files (`pose.onnx`, `det.onnx`, `meta.json`) |
| `GET /api/calibration` / `POST /api/calibration/...` | calibration state and actions (section 9) |

### 5.2 Model catalogue `meta.json`

```json
{
  "id": "rtmw-m-256", "name": "RTMW-m 256x192 (whole body, 133 kpts)",
  "layout_id": 1, "num_kpts": 133,
  "pose": {"file": "pose.onnx", "sha256": "...", "size": 128976616,
           "input_w": 192, "input_h": 256, "simcc_split_ratio": 2.0,
           "mean": [123.675, 116.28, 103.53], "std": [58.395, 57.12, 57.375],
           "color": "RGB", "bbox_padding": 1.25},
  "det":  {"file": "det.onnx", "sha256": "...", "size": 20283006, "type": "yolox_end2end",
           "input_w": 416, "input_h": 416, "color": "BGR", "pad_value": 114,
           "score_threshold": 0.3, "person_label": 0}
}
```

Optional keys: `"precision": "fp32" | "a16w8"` (default fp32) and `"base_id"` (the fp32 model a
quantized variant was made from). Quantized variants get the id `<base_id>-a16w8` (made by
`kifive-hub models quantize`); they are required for HTP v68 (Snapdragon 888 / 778G), where fp32
graphs do not compile, and are slightly faster everywhere.

`index.json` = `{"models": [<meta.json objects>]}`. Shapes in `pose.onnx`/`det.onnx` are made
static (batch = 1) by `kifive-hub models fetch` (HTP needs static shapes).

Catalogue (ids are stable):

| id | source zip (download.openmmlab.com/mmpose/v1/projects/...) | layout | input |
|---|---|---|---|
| `rtmw-m-256` (default) | `rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip` | 1 | 192x256 |
| `rtmw-l-256` | `rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip` | 1 | 192x256 |
| `rtmw-l-384` | `rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip` | 1 | 288x384 |
| `rtmpose-m-halpe26` | `rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip` | 2 | 192x256 |
| detector (shared) | `rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip` | - | 416x416 |

## 6. Keypoint layouts

Layout 1, COCO-WholeBody-133 (subject's left/right):
* body 0-16: 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear, 5 left_shoulder,
  6 right_shoulder, 7 left_elbow, 8 right_elbow, 9 left_wrist, 10 right_wrist, 11 left_hip,
  12 right_hip, 13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
* feet 17-22: 17 left_big_toe, 18 left_small_toe, 19 left_heel, 20 right_big_toe,
  21 right_small_toe, 22 right_heel
* face 23-90: the 68 iBUG-300W points in order (face index f -> 23+f)
* left hand 91-111, right hand 112-132: 21 points each, hand index h -> base+h:
  0 wrist, 1-4 thumb (CMC, MCP, IP, tip), 5-8 index (MCP, PIP, DIP, tip), 9-12 middle,
  13-16 ring, 17-20 pinky

Layout 2, Halpe-26: 0-16 as COCO body, 17 head, 18 neck, 19 hip (centre), 20 left_big_toe,
21 right_big_toe, 22 left_small_toe, 23 right_small_toe, 24 left_heel, 25 right_heel.

The authoritative tables (with flip pairs and iBUG sub-ranges) live in
`hub/kifive_hub/layouts.py` and are mirrored in `android/core/.../Layouts.kt`. See
`docs/research/layouts.md` for sources.

## 7. Hub fusion

### 7.1 Clock model (`clocksync.py`)
Per pong: `offset = ((t_phone_recv - t_hub_send) + (t_phone_send - t_hub_recv)) / 2`
(phone minus hub), `rtt = (t_hub_recv - t_hub_send) - (t_phone_send - t_phone_recv)`.
Keep the last 120 samples; take the 30 % with the lowest RTT; fit `offset(t_hub) = a + b (t_hub - t0)`
by least squares when the samples span >= 5 s, else use the median offset of the kept samples.
Expose `phone_to_hub(t_phone) -> t_hub`, current offset, drift (ppm), RTT p50, and an
uncertainty estimate (median absolute residual). Reject pongs with RTT > 50 ms.

### 7.2 Buffers and interpolation (`buffer.py`)
Per phone, a ring buffer (>= 1 s) of decoded frames keyed by effective capture time in hub ns.
Tick time `T = now - delay`. `delay` adapts: `max_over_phones(p90(arrival - capture)) + 5 ms`,
clamped to [15, 150] ms, smoothed. For each phone find frames `f0 (t0 <= T)` and `f1 (t1 > T)`
with `t1 - t0 <= 2.5 / fps`: linearly interpolate x, y; conf = min(conf0, conf1). If only `f0`
exists and `T - t0 <= 1 / fps`, hold `f0` with conf x 0.7. Otherwise the phone does not
contribute this tick.

### 7.3 Triangulation (`triangulation.py`)
Undistort each 2D point to normalised coordinates (`cv2.undistortPoints`), projection matrices
`P_i = [R_i | t_i]`. Per joint, views with conf >= `min_conf` (0.3). Weighted DLT: rows
`w (x P3 - P1)`, `w (y P3 - P2)`, `w = conf`; batched SVD over joints. Reprojection error in
pixels (distorted). With >= 3 views, while the worst view's error > `max_reproj_px` (default
max(12, 0.02 x image diagonal of that camera)) and >= 3 views remain, drop it and retriangulate.
Joint confidence = mean conf of used views x min(1, (views-1)/2). **Left/right swap repair**:
per camera, if swapping its left/right keypoints (flip pairs) reduces that camera's median
body reprojection error by > 40 % and by > 8 px, swap them for this tick (hysteresis 3 ticks).

### 7.4 Filtering (`filters.py`)
Vectorised One Euro filter per coordinate, separate params for body, hands and face
(defaults: body min_cutoff 1.2 Hz, beta 0.05; hands 2.0, 0.02; face 1.5, 0.01; d_cutoff 1.0),
applied to triangulated points. A joint missing for <= 150 ms holds its last value; beyond that it is
invalid and its bones fall back (7.6).

### 7.5 Body proportions
Bone lengths (segment lengths between solver joints) are estimated as running medians over
valid frames (left/right averaged), frozen after 300 good frames or by the dashboard
"capture proportions" action (actor stands in A/T-pose 3 s). Used for foot IK, root scaling
and the optional "actor" proportions mode.

### 7.6 Rotation solve (`solver.py`) — see section 8 for the skeleton
For every solved bone, build an observed frame from a primary direction `d` (joint -> child
joint) and a secondary hint `h` (orthogonalised against `d`), and the same pair in the rest
pose `(d0, h0)`; then `G_bone = F(d, h) · F(d0, h0)^T` with `F(a, b) = [a, b, a x b]` (columns),
i.e. the global rotation from the rest (T-pose, world-aligned) frame. Local rotation
`L = G_parent^T · G_bone`. Rules:
* Ill-conditioned secondary (`|d x h| < 0.15`): use the previous frame's secondary
  (`G_prev · h0`), so twist holds instead of flipping.
* Missing inputs (joint invalid): the bone keeps the previous local rotation, decaying to
  rest over 0.5 s.
* Clamp: finger 02/03 bones become hinge rotations about the parent's flexion axis, angle in
  [-10, 110] deg; finger 01 flexion [-30, 100], abduction +-25; thumb looser (+-45 all axes).
  Spine bones are slerps between pelvis and chest frames (1/5 ... 5/5), neck_01/neck_02
  slerp between chest and head (1/3, 2/3).
* Root: `root` is the identity at the world origin. `pelvis` translation = observed mid-hip
  position (scaled by `standard_leg_length / actor_leg_length` in "standard" proportions mode).
* Foot contact: foot is in contact when ankle height < `contact_height` (0.12 m above the floor
  plus the rest ankle height difference) and ankle speed < 0.25 m/s (hysteresis). While in
  contact the ankle target is locked to its touchdown position (blend out over 0.15 s) and the
  leg chain (thigh, calf) is re-solved with analytic two-bone IK keeping the knee plane; the
  pelvis is lowered if needed so the leg can reach. Contact flags are output as curves.

Table of bone definitions (primary `d`, secondary `h` in terms of keypoints; rest pairs come
from the rest skeleton): `hub/kifive_hub/solver.py` is authoritative; the defaults are:

| bone | d (from -> to) | h (secondary) |
|---|---|---|
| pelvis | hip_mid -> spine/neck direction projected: up = (shoulder_mid - hip_mid) | lateral = left_hip - right_hip |
| chest (spine_05 target) | up = shoulder_mid - hip_mid | lateral = left_shoulder - right_shoulder |
| head | up from face: (eye_mid - (mouth/jaw centre)) | lateral = left_ear - right_ear (eyes as fallback) |
| clavicle_X | chest-relative direction to shoulder, limited to +-25 deg from rest | chest lateral |
| upperarm_X | shoulder -> elbow | bend: (wrist - elbow) perpendicular part; rest -Y (forward) |
| lowerarm_X | elbow -> wrist | hand across (index_MCP - pinky_MCP), rest -Y; fallback elbow hinge |
| hand_X | wrist -> middle_MCP | index_MCP - pinky_MCP |
| finger 01/02/03 | MCP->PIP, PIP->DIP, DIP->tip | palm normal (hand frame) |
| thumb 01/02/03 | CMC->MCP, MCP->IP, IP->tip | palm normal |
| thigh_X | hip -> knee | (ankle - knee) perpendicular part, rest +Y; fallback -foot_forward |
| calf_X | knee -> ankle | -foot_forward (heel -> toe mid), rest +Y |
| foot_X | ankle -> toe_mid (big+small)/2 | small_toe - big_toe for left, big - small for right (outward = +X left, -X right) |
| ball_X | not solved (local identity) | |
| metacarpals | not solved (local identity, rigid with hand) | |

### 7.7 Face curves (`face.py`)
ARKit-named curves in [0, 1], computed per camera from 2D face keypoints as size-normalised
ratios and fused with weights `conf x frontality` (frontality = cos angle between head forward
and the direction to the camera, clamp >= 0, ^2). Each curve maps a raw ratio through a
neutral/extreme range learned online (robust 5th/95th percentiles, reset by the "neutral face"
action), then a One Euro filter. Curve names are the ARKit blendshape names in the **PascalCase**
form Unreal and Live Link Face use (so MetaHuman / ARKit mapping pose assets work unchanged):
`JawOpen, MouthClose, MouthFunnel, MouthPucker, MouthSmileLeft, MouthSmileRight, MouthFrownLeft,
MouthFrownRight, MouthStretchLeft, MouthStretchRight, EyeBlinkLeft, EyeBlinkRight, EyeWideLeft,
EyeWideRight, BrowInnerUp, BrowDownLeft, BrowDownRight, BrowOuterUpLeft, BrowOuterUpRight`.
Extra non-ARKit curves: `kf_contact_l`, `kf_contact_r` (0/1), `kf_confidence` (mean body joint
confidence). Left/Right in curve names are the **subject's** left/right (ARKit convention).

## 8. KiFive skeleton

64 bones, names identical to the UE5 Mannequin (so Live Link Pose can drive Manny-named
skeletons and IK Rig auto-characterisation recognises it). Rest pose = T-pose, palms down,
thumbs forward, all bone frames world-aligned (rest local rotation = identity, rest global
rotation = identity). Rest local translation = parent-relative offset in the table below
(positions in hub world metres; `_r` bones mirror `_l` with x -> -x).

```
root (0,0,0)
 pelvis (0,0,0.95)
  spine_01 (0,0,1.00)  spine_02 (0,0,1.08)  spine_03 (0,0,1.17)  spine_04 (0,0,1.27)  spine_05 (0,0,1.37)
   neck_01 (0,0,1.47)  neck_02 (0,0,1.53)  head (0,0,1.60)
   clavicle_l (0.03,0,1.42)  upperarm_l (0.18,0,1.42)  lowerarm_l (0.46,0,1.42)  hand_l (0.72,0,1.42)
    thumb_01_l (0.735,-0.025,1.41)  thumb_02_l (0.765,-0.055,1.405)  thumb_03_l (0.79,-0.075,1.40)   [tip (0.81,-0.09,1.40)]
    index_metacarpal_l (0.73,-0.02,1.42)   index_01_l (0.81,-0.025,1.42)  index_02_l (0.85,-0.025,1.42)  index_03_l (0.875,-0.025,1.42)  [tip 0.895]
    middle_metacarpal_l (0.73,-0.005,1.42) middle_01_l (0.815,-0.005,1.42) middle_02_l (0.86,-0.005,1.42) middle_03_l (0.888,-0.005,1.42) [tip 0.91]
    ring_metacarpal_l (0.73,0.01,1.42)     ring_01_l (0.81,0.012,1.42)    ring_02_l (0.85,0.012,1.42)   ring_03_l (0.877,0.012,1.42)   [tip 0.897]
    pinky_metacarpal_l (0.73,0.022,1.42)   pinky_01_l (0.80,0.028,1.42)   pinky_02_l (0.83,0.028,1.42)  pinky_03_l (0.85,0.028,1.42)   [tip 0.867]
  thigh_l (0.09,0,0.95)  calf_l (0.09,0,0.52)  foot_l (0.09,0,0.09)  ball_l (0.09,-0.13,0.02)
```

The hub exports this skeleton as `KiFive.glb` (`kifive-hub export-skeleton`). Unreal's glTF import
maps glTF `(x, y, z)` m to `(x, z, y) x 100` cm and rotations `(x, y, z, w)` to `(-x, -z, -y, w)`, so
the exporter writes positions `(x_W, z_W, -y_W)` with identity rotations; the asset then faces +Y
with left = +X in Unreal (like Manny) and its reference pose equals the streamed rest pose. The
root joint is the top node of the skin (no "Armature" parent node), max 4 weights per vertex.

Parents: spine chain is linear (`pelvis -> spine_01 -> ... -> spine_05`), `spine_05` has
children `neck_01`, `clavicle_l`, `clavicle_r`; `hand_l` has children `thumb_01_l` and the four
metacarpals; each finger is linear (`index_metacarpal_l -> index_01_l -> index_02_l -> index_03_l`);
`pelvis` has children `spine_01`, `thigh_l`, `thigh_r`. The bone order on the wire is the
order of `kifive_hub.skeleton.BONES` (parents always precede children; `root` is index 0).

## 9. Calibration

Board: ChArUco, **OpenCV >= 4.14** (4.10-4.13 place ChArUco corners ~0.5 px off), non-legacy
pattern, an odd number of rows, default 7 x 5 squares, 110 mm squares, 82 mm markers,
`DICT_4X4_50`, printed on A1 (`kifive-hub board` writes PNG + PDF at exact scale; presets for
A2 = 80/60 mm and A3 = 55/41 mm for close-range use). Detection needs >= ~30 px per square:
at 3 m a 1280-px-wide phone frame gives ~300 px/m, hence 110 mm. Configurable in `hub.toml`.

Steps (dashboard wizard, also CLI on saved frames):
1. **Intrinsics** per phone (calibrate mode, JPEG every 250 ms): keep views with >= 12 corners,
   reject near-duplicates (coverage grid 8x6 + pose diversity); `cv2.calibrateCamera` with 5
   distortion params (k1 k2 p1 p2 k3), initial guess from `intrinsics_hint` when present;
   target >= 25 views; report RMS.
2. **Extrinsics**: group frames from all phones whose effective capture times are within 15 ms;
   per camera solvePnP of the board; pairwise relative poses; robust rotation averaging +
   spanning tree from camera 0; bundle adjustment (`scipy.optimize.least_squares`, Huber,
   sparse Jacobian) over camera poses and board poses; report per-camera RMS px.
3. **World frame**: board flat on the floor (one synchronised capture) -> origin at board
   origin, +Z = board normal towards the cameras, +X along board x. Alternative: fit the floor
   plane to ankle/heel positions while walking ("floor from feet").
4. Optional **refinement from body keypoints** (record 30 s of tracking): BA of camera poses
   (and focal lengths, optional) with triangulated joints as free points; scale locked to
   the board-derived baseline.

File `calibration.json` (in the hub data dir):

```json
{
  "version": 1, "created": "2026-12-11T10:00:00Z",
  "board": {"cols": 7, "rows": 5, "square_m": 0.110, "marker_m": 0.082, "dictionary": "DICT_4X4_50"},
  "cameras": [
    {"device_id": "9f3c2a1b7d4e5f60", "name": "Phone A", "image_size": [1280, 720],
     "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "dist": [k1, k2, p1, p2, k3],
     "R": [[...], [...], [...]], "t": [tx, ty, tz],
     "intrinsics_rms_px": 0.35, "extrinsics_rms_px": 0.9}
  ],
  "world": {"method": "board_floor" | "feet" | "camera0", "floor_z": 0.0}
}
```

A phone whose `image_size` differs from its calibration is shown as "needs calibration" and
excluded from triangulation.

## 10. Hub -> Unreal protocol ("KFLL", UDP 39600)

Little-endian. Header: magic ASCII `KFLL` (`4B 46 4C 4C`), `type u8`, `version u8 = 1`,
`flags u16 = 0`. Strings are UTF-8 with a length prefix (no terminator).

STATIC (type 1) — sent when it changes and every 1 s:

| Field | Type |
|---|---|
| header | 8 bytes |
| subject_name | u16 length + bytes |
| static_id | u32 (CRC-32/ISO-HDLC, as `zlib.crc32`, of everything after this field) |
| role | u8: 0 = Animation (skeleton), 1 = Basic (curves only) |
| num_bones | u16 (0 for Basic) |
| bones | per bone: name (u8 length + bytes), parent i16 (-1 = none) |
| num_curves | u16 |
| curves | per curve: name (u8 length + bytes) |

FRAME (type 2) — at the output rate (default 60 Hz):

| Field | Type |
|---|---|
| header | 8 bytes |
| subject_name | u16 length + bytes |
| static_id | u32 (must match the subject's current STATIC; otherwise drop the frame) |
| frame_seq | u32 |
| timestamp_s | f64, hub monotonic seconds of the pose (`T`, section 7.2) |
| num_bones | u16 (must equal STATIC num_bones) |
| transforms | per bone: tx, ty, tz, qx, qy, qz, qw (7 x f32), **parent-relative, Unreal frame, cm** |
| num_curves | u16 |
| values | f32 each |

The hub publishes two subjects: `KiFive` (Animation role: 64 bones + all curves) and
`KiFive_Face` (Basic role: the ARKit curves only). Names are configurable.
The plugin pushes STATIC as `FLiveLinkSkeletonStaticData` (bones + `PropertyNames` = curves) or
`FLiveLinkBaseStaticData` for Basic, and FRAME as `FLiveLinkAnimationFrameData` /
`FLiveLinkBaseFrameData` with `WorldTime` = receive time.

## 11. VMC output (optional)

OSC 1.0 to `host:39539` at the output rate. **Every numeric argument is float32 (`f`)**
(receivers drop or zero non-float args), and each frame is sent in this order, packed into
bundles (timetag 1 = immediately) of at most 1400 bytes per datagram: `/VMC/Ext/Root/Pos "root" p q`
(identity at the origin), one `/VMC/Ext/Bone/Pos <HumanBodyBone> px py pz qx qy qz qw` per mapped
bone, then `/VMC/Ext/Blend/Val <name> v` for every face curve (send 0 explicitly to release),
`/VMC/Ext/Blend/Apply`, `/VMC/Ext/OK 1` (int, the one exception the spec defines) and
`/VMC/Ext/T <time_s>` last (VRM4U only presents data after these trigger messages).
Bone values: local rotation relative to the **VMC hierarchy parent** computed from globals
(`q_local = inv(G_parent) * G_bone`, identity-rest T-pose, Unity frame: left-handed, +Y up,
avatar faces +Z, +X = avatar's right); position = the rest offset from that parent in metres,
except `Hips`, which carries the world position (all root motion). Blend names: VRM0 presets
(`A I U E O Blink Blink_L Blink_R`) derived from the face curves by default, optionally the ARKit
PascalCase names too ("perfect sync"). Mapping:
pelvis->Hips, spine_01->Spine, spine_03->Chest, spine_05->UpperChest, neck_01->Neck,
head->Head, clavicle->Shoulder, upperarm->UpperArm, lowerarm->LowerArm, hand->Hand,
thigh->UpperLeg, calf->LowerLeg, foot->Foot, ball->Toes, thumb_01/02/03->Thumb
Proximal/Intermediate/Distal, index/middle/ring/pinky 01/02/03 -> Index/Middle/Ring/Little
Proximal/Intermediate/Distal (Left*/Right* prefixes). Details in `docs/research/vmc-osc.md`.

## 12. Hub package layout (`hub/kifive_hub/`)

| Module | Responsibility |
|---|---|
| `config.py` | dataclasses + `hub.toml` loader (`tomllib`), defaults, data dir |
| `protocol.py` | KFV1 encode/decode (all types), constants |
| `layouts.py` | keypoint layouts, flip pairs, semantic name -> index |
| `clocksync.py` | 7.1 |
| `buffer.py` | 7.2 |
| `triangulation.py` | 7.3 |
| `filters.py` | 7.4 |
| `skeleton.py` | bones, parents, rest pose, proportions (7.5), FK utilities |
| `solver.py` | 7.6 incl. foot contact and two-bone IK |
| `face.py` | 7.7 |
| `engine.py` | `FusionEngine`: buffers -> triangulate -> filter -> solve -> `PoseResult` (pure, no IO) |
| `outputs/livelink.py` | KFLL encoder + UDP sender |
| `outputs/osc.py`, `outputs/vmc.py` | OSC encoder, VMC mapping + sender |
| `net/udp.py` | asyncio UDP endpoint, phone registry, ping scheduler, beacon |
| `net/http.py` | aiohttp app: dashboard, WS, uploads, models, API |
| `calibration/` | `board.py`, `detect.py`, `intrinsics.py`, `extrinsics.py`, `world.py`, `refine.py`, `store.py`, `session.py` (wizard state) |
| `models.py` | catalogue, fetch (download, extract, make shapes static), serve |
| `pose2d.py` | Python reference of the phone pipeline (4.7) on onnxruntime; powers `virtual-phone` and test fixtures |
| `sim.py` | synthetic actor + synthetic phones (UDP + JPEG uploads with rendered ChArUco) |
| `recorder.py` | record/replay incoming packets (`.kfrec`) |
| `gltf_export.py` | KiFive skeleton -> `.glb` for Unreal import |
| `app.py`, `cli.py`, `__main__.py` | wiring and the `kifive-hub` CLI (`run`, `board`, `models`, `sim`, `virtual-phone`, `replay`, `export-skeleton`, `calibrate`) |
| `web/` | dashboard (vanilla JS, no CDN; canvas-based 3D view) |

`PoseResult` (engine output, consumed by outputs and the dashboard):
`timestamp_ns`, `joints_w (J,3)`, `joint_conf (J,)`, `bone_local_rot (64,4 wxyz)`,
`bone_local_pos (64,3 m, W frame)`, `bone_global_rot (64,4)`, `bone_global_pos (64,3)`,
`curves: dict[str, float]`, `contacts: (bool, bool)`, `views_used (J,)`, per-camera stats.

## 13. Unreal plugin (`unreal/KiFiveLiveLink`)

* `FKiFiveLiveLinkSource : ILiveLinkSource` — owns a UDP receiver (port from settings, default
  39600, bind 0.0.0.0), parses KFLL with the pure core, pushes static/frame data per subject,
  removes subjects silent for > 5 s, reports status ("Receiving 60 Hz", "Waiting for data").
* `UKiFiveLiveLinkSourceFactory : ULiveLinkSourceFactory` — "KiFive" entry in the Live Link
  "+ Source" menu (`GetMenuType()` overridden to SubPanel; `BuildCreationPanel`). The factory
  lives in the **runtime** module (so presets recreate the source in packaged builds); its Slate
  panel is built by a separate `KiFiveLiveLinkEditor` editor module through a static delegate
  (Epic's MasterLockit pattern).
* Shutdown never blocks while Live Link holds its lock: `RequestSourceShutdown()` signals the
  receiver thread and returns false until it has finished (Live Link calls it again next tick).
* `UKiFiveLiveLinkSourceSettings : ULiveLinkSourceSettings` — port, bind address.
* `UKiFiveLiveLinkBlueprintLibrary::AddKiFiveSource(Port)` — create a source at runtime
  (packaged builds, no editor).
* `UKiFiveHumanoidRetargetAsset : ULiveLinkRetargetAsset` — drive any humanoid skeleton
  directly from the KiFive subject without an IK Retargeter: maps KiFive bones to target bones
  (default: same names), T-poses the target's reference pose by swinging each mapped bone
  toward the KiFive rest direction (parents first), auto-detects facing from the thighs, then
  per frame sets `component_rot(target) = G_kifive(bone) * component_rot_Tposed(target)`,
  leaves unmapped bones at their reference local transform, and moves the pelvis by the
  incoming pelvis translation scaled by target/KiFive hip height. Curves pass through.
* Pure C++17 core (`Private/Core/KiFiveWire.h/.cpp`, `KiFiveMath.h`, `KiFiveRetarget.h/.cpp`)
  with no UE includes, unit-tested with g++ against `protocol/testvectors/` and against
  reference numbers produced by the Python hub.
