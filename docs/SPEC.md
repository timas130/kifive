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
                    SimCC decode, detector decode, person tracker, timestamp conversion,
                    hub-time estimate and calibration slots, hub routing, per-mode frame
                    schedule. No Android deps. JUnit tests.
  app/              Android app: Camera2, ONNX Runtime (QNN HTP), networking, Compose UI.
hub/                Python >= 3.11 package kifive_hub (pip install -e hub[dev]; onnx,
                    onnxruntime >= 1.30 and threadpoolctl are core dependencies, so
                    `kifive-hub models fetch` works after a plain install; the optional extra
                    `hub[qnn]` adds onnxruntime-qnn for `kifive-hub models quantize --htp-check`).
  kifive_hub/       see section 12
  tests/
  tools/            replay_benchmark.py (tracking-stability metrics of a .kfrec: gray bones,
                    still-actor jitter, delay, sample modes), fetch_model_zips.py (CI model zip
                    cache), make_pose2d_fixtures.py (protocol/testvectors/pose2d/)
  hub.example.toml  every hub.toml key with its default
unreal/KiFiveLiveLink/   UE 5.5+ plugin. Source/KiFiveLiveLink (runtime module),
  Source/KiFiveLiveLinkEditor (editor module: the "+ Source" creation panel).
  ThirdParty-free pure C++ core in Source/KiFiveLiveLink/Private/Core/ (no UE
  headers) so wire parsing and retarget math compile and unit-test with g++ outside UE.
  Tests/            g++ test harness for the pure C++ core (make / cmake).
protocol/testvectors/   Golden binary packets shared by the Python, Kotlin and C++ tests, written
                    straight from this spec by generate.py; calib_slots.json (4.5a), written
                    by generate_calib_slots.py from the hub's Python reference phone;
                    pose2d/ fixtures of the phone pipeline (4.7).
docs/               SPEC.md (this file), SETUP.md (user guide), hub-interfaces.md (hub module
                    seams), research notes.
README.md           overview, quick start with the simulator, test commands.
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

* Phone clock: `SystemClock.elapsedRealtimeNanos()` (the clock of SYNC_PONG). Every capture
  time a phone sends (FRAME `capture_ts_ns`, `X-KF-Timestamp`) is in this base. Camera2 sensor
  timestamps already are when `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME`. With `UNKNOWN` they
  are in the uptime base (`CLOCK_MONOTONIC`, which stops in deep sleep), and the phone converts
  them: `t = t_sensor + (elapsedRealtimeNanos() - nanoTime())`. The offset is measured as a
  `nanoTime()` read between two `elapsedRealtimeNanos()` reads (the tightest of 3) and
  re-measured every second. Such FRAMEs carry flag bit3 TS_CONVERTED. A sensor timestamp later
  than the current uptime cannot be an uptime stamp (a HAL that reports UNKNOWN but stamps on the
  realtime clock); it is sent unchanged, without bit3.
* Hub clock: `kifive_hub.clock.now_ns()` = `time.perf_counter_ns()` (QueryPerformanceCounter on
  Windows for every Python version, CLOCK_MONOTONIC on Linux). It is used for every hub
  timestamp: datagram receive, ping send, fusion tick, JPEG uploads, recordings, Live Link / VMC
  timestamps. `time.monotonic_ns()` must not be used: on Windows with Python 3.11/3.12 it is
  GetTickCount64 and advances in 15.6 ms steps, which breaks clock sync and the 60 Hz output.
* A frame's **effective capture time** = `capture_ts_ns + exposure_ns/2 + rolling_skew_ns/2`
  (middle of exposure, middle of rolling-shutter readout; integer division), converted to hub
  time with the per-phone clock model (section 7.1).
* The hub drops a FRAME whose effective capture time, mapped to hub time, is later than its
  arrival + 100 ms (impossible) or earlier than its arrival - 1 s (useless): for example an
  unconverted UNKNOWN time base or a stale clock model. Such a frame is not buffered and not
  used for the latency / delay statistics. It is counted per phone as `bad_time`, and the
  dashboard shows a warning. The hub's latency statistics (dashboard) also only use arrival -
  capture values in that range.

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

All ports are configurable (`hub.toml` `[network]`, `[outputs.*]`; the plugin's source settings).

On Windows, the UDP sockets of the hub and of the Python reference phones turn off
`SIO_UDP_CONNRESET` and `SIO_UDP_NETRESET` (`WSAIoctl`). Otherwise an ICMP port unreachable, from
a phone app that closed, stops the ProactorEventLoop datagram read loop for good on CPython <
3.13.16 / 3.14.8, and every phone is cut off. As a safety net, the hub re-creates its UDP endpoint
on the same port when nothing has arrived for 2 s while phones are online (this also happens,
harmlessly, when every phone stops at once).

While a hub is targeted the Android phone binds its traffic (UDP, uploads, model downloads, DNS)
to the Wi-Fi/Ethernet network the hub is on (on-link prefix, else the first Wi-Fi network for
private addresses; public/VPN addresses use normal routing), so a router without internet works
even with mobile data on, and holds a `WIFI_MODE_FULL_LOW_LATENCY` Wi-Fi lock. On Android 17
(API 37) the app also needs the runtime permission `ACCESS_LOCAL_NETWORK`, which it requests
together with CAMERA.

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
| 6 | u16 | flags | bit0 PERSON (a person was found; if 0 all confs are 0), bit1 TS_REALTIME (camera timestamp source is REALTIME), bit2 ROTATED_CROP (model ran on a rotated crop, i.e. upright rotation != 0; informational), bit3 TS_CONVERTED (camera timestamp source is UNKNOWN and the phone converted `capture_ts_ns` from the uptime base to the elapsedRealtime base, section 2.2; informational: hub timing does not depend on it) |
| 8 | u64 | device_id | made once and kept in the app's settings: the first 8 bytes (big-endian) of SHA-256 of `"kifive.device_id:" + ANDROID_ID` (per phone and app signing key, so it survives a reinstall), random if the phone has no ANDROID_ID |
| 16 | u32 | frame_seq | increments per camera frame processed (wraps) |
| 20 | i64 | capture_ts_ns | `Image.getTimestamp()` (start of exposure), phone clock (elapsedRealtime base; converted when the timestamp source is UNKNOWN, 2.2) |
| 28 | u32 | exposure_ns | `SENSOR_EXPOSURE_TIME` of this frame (0 if unknown) |
| 32 | u32 | rolling_skew_ns | `SENSOR_ROLLING_SHUTTER_SKEW` (0 if unknown) |
| 36 | u16 | image_w | pixel frame of the keypoints (ImageReader width) |
| 38 | u16 | image_h | |
| 40 | u8 | layout_id | 1 = COCO-WholeBody-133, 2 = Halpe-26 |
| 41 | u8 | reserved = 0 | |
| 42 | u16 | num_kpts | must equal the layout's count |
| 44 | u16 | infer_time_100us | processing time of this frame on the phone, in 0.1 ms (informational: the dashboard's *Infer ms*): frame copy + crop + pose model + decode. A synchronous detector run (the Python reference phones) is included; the Android app runs the detector asynchronously (4.7 step 3), so its run time is not |
| 46 | u16 | person_score_q | detector/tracker score x 1000, clamp 0..1000 |
| 48 | i16 x4 | bbox x1, y1, x2, y2 | pixels, rounded, clamp to i16 |
| 56 | ... | keypoints | `num_kpts` x (x i16, y i16, conf u8) |

Keypoint encoding: `x_q = clamp(floor(x * 8 + 0.5), -32768, 32767)` (1/8 px units, range +-4096 px),
same for y; `conf_q = clamp(floor(conf * 255 + 0.5), 0, 255)` with `conf` clamped to [0, 1] first.
All quantisation in this spec rounds half up with `floor(v + 0.5)` (not banker's rounding).
Decode: `x = x_q / 8`, `conf = conf_q / 255`. 133 keypoints -> 721 bytes (no IP fragmentation).

Codecs check FRAMEs structurally (length = 56 + 5 x num_kpts); the golden vectors use short
keypoint lists (`kfv1_frame.bin`: layout 1 with 5 keypoints; `kfv1_frame_converted.bin`: flags
PERSON | TS_CONVERTED). The layout check (`num_kpts` = the layout's count, `layout_id` = the hub's
layout) is done where the keypoints are used: the hub engine drops such FRAMEs and counts them per
phone (`wrong_layout`, section 5 `device_stats`); `kifive_hub.protocol.decode(...,
strict_layout=True)` checks it at decode time.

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
  "model": {"id": "rtmw-m-256", "layout_id": 1, "backend": "qnn-htp" | "cpu", "loaded": true,
            "precision": "fp32" | "a16w8", "error": "...", "detail": "..."},  // precision, error, detail: optional
  "stats": {"fps": 59.8, "infer_ms": 9.4, "det_ms": 31.0, "dropped": 12,
            "battery_pct": 81, "battery_temp_c": 37.5, "thermal_status": 0, "charging": true}
}
```

STATUS has the same schema (HELLO is the same object sent before the phone is configured).
Unknown keys must be ignored by the hub; missing keys mean "unknown" (the Android app omits null
fields). The hub reports values of the wrong JSON type as null. `thermal_status` is Android's
`PowerManager.THERMAL_STATUS_*` (0 none ... 6 shutdown); from 2 (MODERATE) on, the phone slows its
processing outside track mode (4.7) and the dashboard highlights the Thermal column.

`stats`: `fps` = frames processed per second; `infer_ms` = median processing time per frame (the
FRAME `infer_time`, 4.2: frame copy + crop + pose model + decode); `det_ms` = median person
detector run (letterbox + model + decode; on the Android app it runs on its own thread and does
not delay frames, 4.7 step 3); `dropped` = camera frames replaced before processing (4.7 step 7).
The Android app always sends `infer_ms` and `det_ms` (0.0 when unknown). `model.detail` (optional)
says how the sessions run, e.g. `"QNN HTP SM8750 (HTP v79), cached context; det CPU (XNNPACK, 2
threads)"`.

Optional `stats` keys of the Android app (older apps omit them; times in ms, medians over the last
120 processed frames, detector times over its last 16 runs, rates over about 0.5 s):

| Key | Meaning |
|---|---|
| `camera_fps` | frames the camera delivers per second |
| `frame_ms` | whole processing-thread time per frame (copies, upload hand-off, pipeline, FRAME send) |
| `copy_ms` | camera planes -> heap copy (plus the detector's frame copy on frames that start a detector run) |
| `sample_ms` | pose crop sampling (YUV -> normalised model input) |
| `pose_ms` | pose model run (ONNX Runtime `session.run`) |
| `decode_ms` | SimCC decode and mapping to image pixels |
| `det_input_ms`, `det_run_ms` | detector letterbox sampling and detector model run (parts of `det_ms`) |
| `det_per_s` | detector runs per second |
| `interval_p50_ms`, `interval_p90_ms`, `interval_max_ms` | capture-time gaps between consecutive processed frames |
| `power_save` | bool: Android battery saver is on (`PowerManager.isPowerSaveMode`) |
| `sustained_perf` | bool: `Window.setSustainedPerformanceMode` is active |
| `debuggable` | bool: the app is a debuggable build (ART runs its Kotlin code several times slower) |
| `thermal_headroom` | `PowerManager.getThermalHeadroom(10)`: 1.0 = the SEVERE thermal status (absent when unsupported) |

### 4.4 CONFIG / COMMAND JSON (hub -> phone)

CONFIG (full desired state; any key may be absent or null = keep the phone's current value):

```json
{
  "hub_id": "c0ffee12", "hub_name": "studio-pc",
  "http_base": "http://192.168.1.10:39580",
  "mode": "idle" | "track" | "calibrate" | "preview",
  "camera": {"width": 1280, "height": 720, "fps": 60},
  "model_id": "rtmw-m-256",
  "calib_interval_ms": 250,        // calibrate mode: one JPEG per hub-time slot of this length (4.5a)
  "preview_interval_ms": 500,      // JPEG upload period in preview mode (and in track mode if > 0)
  "preview_max_width": 640,        // downscale for preview uploads (calibrate uploads are full size)
  "jpeg_quality": 90
}
```

`mode` semantics:

| mode | FRAMEs | JPEG uploads |
|---|---|---|
| `idle` | none | none (the Android app keeps its own camera preview and may run the model for its on-screen overlay) |
| `preview` | whenever the phone's model runs (Android: setting *Run the model outside track mode*, on by default; the simulator and virtual phones always); the hub fuses and streams them as in `track` | preview JPEGs every `preview_interval_ms` (500 ms if 0) |
| `track` | for every processed camera frame | preview JPEGs if `preview_interval_ms` > 0 |
| `calibrate` | none (no model) | full-size `calib` JPEGs on the hub-time slot grid (4.5a) |

`model_id` (from `[phones]` or a per-phone override, or chosen in the dashboard: section 5
`set_model` / `set_phone_config`) must name a model whose `layout_id` equals `hub.layout_id`. The
hub refuses catalogue models of another layout when it loads hub.toml, skips (with a log warning)
such a model kept in `dashboard.json`, and accepts in `set_model` / `set_phone_config` only a model
of its model store or of the catalogue with the hub's layout. FRAMEs of another layout are dropped
and the dashboard shows a warning for that phone.

The hub answers every HELLO with CONFIG, sends CONFIG on change, and re-sends it every
`config_resend_s` (2 s) while a phone's reported `state` differs from the desired mode. A phone
first seen through FRAME / STATUS / SYNC_PONG (e.g. after a hub restart) also gets a CONFIG.

COMMAND: `{"cmd": "<name>", ...}`. Commands: `identify` (flash screen/torch 2 s), `lock_focus`,
`unlock_focus`, `lock_exposure`, `unlock_exposure`, `reload_model`, `set_name` (`"name"`),
`snapshot` (upload one full-size JPEG now, even outside calibrate mode; the hub stores it under
`<data_dir>/snapshots/<device_id>/` and feeds it to the calibration wizard).

### 4.5 Clock sync

SYNC_PING (hub -> phone), struct `'<4sBBHIq'` (20 bytes): `seq u32`, `t_hub_send_ns i64`.

SYNC_PONG (phone -> hub), struct `'<4sBBHQIqqq'` (44 bytes): `device_id u64`, `seq u32`,
`t_hub_send_ns i64` (echoed), `t_phone_recv_ns i64`, `t_phone_send_ns i64`.

The phone stamps `t_phone_recv_ns` as soon as the datagram is read and `t_phone_send_ns`
immediately before `send()`, both with `elapsedRealtimeNanos()`. It answers every ping, in any
mode. The hub pings each phone at 10 Hz for the first 10 s after it comes online (first packet,
return after the 3 s offline timeout, or a new source port = app restart; not on every repeated
HELLO), then at 2 Hz, and again at 10 Hz for 10 s after the phone's clock model restarted (7.1).
PONGs are matched against the outstanding pings (sequence number and echoed send time).

#### 4.5a Hub time on the phone, synchronised calibration uploads

The phone estimates hub time from the pings alone: `off_ns = min over the last 64 pings of
(t_phone_recv_ns - t_hub_send_ns)`, `hub_est(t) = t - off_ns` (reset when the phone targets another
hub). In calibrate mode it uploads at most one JPEG per slot `k = floor(hub_est(t_eff) / I + 0.5)`
(I = `calib_interval_ms` in ns, `t_eff = capture_ts + exposure/2 + skew/2`, integer ns; exact
integer form `floorDiv(2*hub_est + I, 2*I)`): the first frame of slot k with
`2 * |hub_est(t_eff) - k*I| <= frame_period` (integer ns). Only a slot newer than the last one used
or skipped is taken, unless it is more than 2 s older (the hub clock went back, e.g. the hub PC
restarted: the sequence restarts). A slot whose upload cannot start (uploader busy, or backing off,
below) is skipped, never queued. The upload carries `X-KF-Slot: k` (decimal int64). Before the
first ping the phone uses a free-running timer of I and sends no `X-KF-Slot`. The Android app
(`CalibSlotPicker`, `HubTimeEstimator`) and the Python reference phone
(`kifive_hub.net.phone.PhoneClient.calib_slot`, used by `kifive-hub sim` and `virtual-phone`)
implement the same integer arithmetic, pinned by `protocol/testvectors/calib_slots.json`. Unlike
the spec-derived vectors of `generate.py`, that file is written by
`protocol/testvectors/generate_calib_slots.py` from the Python reference phone (run it with the
hub installed); `hub/tests/test_calib_slots.py` and the Android `CalibSlotVectorsTest` replay it.

`frame_period`: the Android app measures it (`FrameIntervalEstimator`): the median of the last 15
intervals between the `SENSOR_TIMESTAMP`s of consecutive capture results (every sensor frame,
also those the processing mailbox drops), ignoring intervals <= 0 or > 1 s, clamped to
1/240 ... 1/5 s; until 5 intervals are in, and after each new capture session, `1e9 / camera fps`
(configured fps, clamped the same way). So a camera that auto exposure slows down in low light
still gets a frame into every slot. The Python reference phones use `1e9 / fps`: the simulator's
cameras run at exactly that rate, `virtual-phone` takes the fps the video file or webcam reports.

Upload backoff (Android, calibration and preview uploads; snapshots are exempt and not counted):
an upload that fails (HTTP error such as 409, network or encoding error) is dropped, never
retried. After 3 failures in a row the next upload starts no sooner than 2 s after the last
failure, then 4 s, 8 s and at most 10 s (doubling per further failure). A successful upload, a mode
change or another upload URL (hub) ends the backoff. The status panel shows e.g. `uploads backing
off: 5 failed in a row, one try per 8 s, next in 3 s`.

### 4.6 BEACON JSON

`{"hub_id": "c0ffee12", "hub_name": "studio-pc", "udp_port": 39500, "http_port": 39580, "version": 1}`
sent to `255.255.255.255:39501` and each interface's directed broadcast address, every second.
The phone listens on 39501 (with a `WifiManager.MulticastLock` held while discovering) and
offers discovered hubs; a manually entered `host[:port]` is always possible. Without a target it
connects to the hub it used last, or to the only hub it sees. A phone whose hub has been silent for
5 s looks for it again: it follows a beacon whose hub_id equals the hub_id of its last CONFIG to a
new address (also when the address was entered manually), and re-resolves a manually entered host
name every 5 s.

### 4.7 Phone pipeline (must match the hub's Python reference `kifive_hub.pose2d`)

1. Camera2 delivers `YUV_420_888` at `width x height` (default 1280x720 @ 60 fps), locked focus,
   locked or manual exposure, OIS/EIS off, distortion correction off, zoom ratio 1.0, one
   physical lens. Frames that arrive while the inference thread is busy are dropped
   (`acquireLatestImage`), never queued. Android exposure policy: AE converges and is locked
   (with AWB); if the converged exposure is longer than 1/250 s the app switches to a manual
   1/250 s exposure with the ISO raised to keep the brightness (needs MANUAL_SENSOR, else a plain
   AE lock). The locked focus distance is remembered and re-applied on every start, so the
   calibration stays valid. The real frame period, which auto exposure can make longer than the
   configured fps implies, is measured from the capture results' `SENSOR_TIMESTAMP`s (4.5a).
2. **Upright rotation** `theta` (degrees, clockwise rotation that makes the person upright in the
   crop, same sense as `SENSOR_ORIENTATION`: a back camera with orientation 90 on a phone held
   upright in portrait gives `theta = 90`): from the gravity vector projected into the sensor
   image plane, quantised to 90 deg unless the user picks "continuous"; overridable
   (0/90/180/270). Sent in STATUS.
3. **Person box**: if the previous frame's tracked box is valid (>= 6 body keypoints 0..22 with
   conf >= 0.3), box = min/max of those keypoints expanded by 10 % per side; otherwise run the
   detector. The detector also runs every `detector_interval` frames (default 30) and its best
   box replaces the tracked box when IoU < 0.5. (For Halpe-26 the tracker also uses 0..22, so
   Halpe 23-25 are not used for the box.) While nobody is tracked and the last detector run found
   nobody, the phone may run the detector at most every 100 ms in track mode and 250 ms in other
   modes (4x slower at thermal status >= MODERATE); frames in between are sent with PERSON = 0 at
   the normal frame rate. At thermal status >= MODERATE the Android app also runs the model at
   most every 66 ms (~15 fps) outside track mode. The Python reference `pose2d` (and the Kotlin
   pipeline with its default `PipelineConfig.emptySceneDetectorMs = 0`, as pinned by the
   fixtures) runs the detector on every such frame.
   **Asynchronous detector (Android app).** The phone runs the detector on its own thread (CPU,
   XNNPACK, 2 threads), so a detector run (tens to hundreds of ms on the CPU) never delays a
   frame. When a detection is wanted (no tracked box, a held box (below), or `detector_interval`
   frames since the previous run started) and no run is in flight, the processing thread copies
   the frame for the detector and goes on with the tracker box (or without a box). A later frame
   uses the result: with nobody tracked, its best box (found on the older frame; the tracker
   refines it from the next frame on) becomes the box; while tracking, it replaces the tracked box
   when its IoU with the box tracked *on the detector's frame* is < 0.5. When the tracker loses the
   person, the pose model keeps running on the last box for at most 300 ms
   (`PipelineConfig.holdBoxMs`; `person_score` = mean conf of the tracker keypoints with conf >=
   0.3) until a detector result decides. The empty-scene wait counts from the start of the last
   run that found nobody. Results of runs started before a tracker reset or a model change are
   dropped. The Python reference and the Kotlin pipeline without a detector executor stay
   synchronous (the fixtures).
4. **Detector** (YOLOX-tiny HumanArt, end2end ONNX with NMS, input `1x3x416x416`, raw **BGR**
   0..255, no normalisation): letterbox the upright image (scale = min(416/w', 416/h'), top-left
   aligned, pad value 114), outputs `dets [1,N,5]` (x1,y1,x2,y2,score in letterboxed px) and
   `labels [1,N]`; keep label 0 and score >= 0.3; pick the box with the highest
   `score * (0.5 + 0.5*IoU(prev_box))` (IoU term only when a previous box exists); map back.
   The Android app always runs the detector on the CPU (XNNPACK, 2 threads, on its own thread:
   step 3); only the pose model runs on the NPU.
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
7. Send FRAME. If no person: flags bit0 = 0, all keypoints zero. A FRAME is sent for every
   processed camera frame in track mode, also when nobody is tracked, so the hub's frame-interval
   and latency statistics keep the camera rate (empty FRAMEs are normal frames for the hub, not
   `bad_time`). The Android app hands the newest camera frame to a one-slot mailbox
   (`acquireLatestImage`); frames replaced before processing are counted as `dropped`.

The model catalogue supplies everything model-specific (input size, mean/std, layout) in
`meta.json` (section 5.2), so the phone code is generic over SimCC top-down models.

## 5. HTTP API (hub, port 39580)

| Method & path | Purpose |
|---|---|
| `GET /` | dashboard (static files from `kifive_hub/web/`, assets under `/static/`) |
| `GET /ws` | WebSocket. The server sends `{"type":"hello",...}` (skeleton for the 3D view), then `{"type":"status",...}` at `web.status_hz` (4 Hz) and `{"type":"pose",...}` at `web.pose_hz` (30 Hz). The client sends `{"type":"command","id":n,"cmd":...}` and gets `{"type":"result","id":n,"cmd":...,"ok":...}`; `{"type":"ping"}` is answered with `{"type":"pong"}`. |
| `POST /api/phones/{device_id}/frame` | JPEG upload. Headers `X-KF-Timestamp` (capture_ts_ns, phone clock, start of exposure), `X-KF-Exposure` (ns), `X-KF-Skew` (ns), `X-KF-Seq`, `X-KF-Kind` (`calib` \| `preview` \| `snapshot`), optional `X-KF-Slot` (calib only: hub-time slot k of 4.5a, decimal int64; absent before the phone's first SYNC_PING). Body `image/jpeg`, raw sensor orientation, full camera resolution for `calib`/`snapshot`. 204 on success. 400 for a malformed `X-KF-*` header (also an `X-KF-Slot` that is not a decimal integer in the int64 range, for any kind: the upload is refused, not taken without a slot), an unknown `X-KF-Kind` or a body that is not a JPEG. For `calib`: 409 "phone clock not synchronised yet" before the phone's clock model is ready (send HELLO and answer SYNC_PING first), and 409 "capture timestamps do not match the hub clock" when the capture time mapped to hub time is more than 100 ms in the future or more than 10 s in the past, or the phone recently sent FRAMEs with impossible capture times (section 2.2). Phones skip a refused upload (no retry); the Android app slows its uploads down after 3 failures in a row (4.5a). |
| `GET /api/phones/{device_id}/preview.jpg` | latest JPEG of a phone (preview, calibration or snapshot) |
| `GET /api/state` | full hub state JSON (the WebSocket `status` message: hub, phones, engine, outputs, calibration, models, wizard, recording) |
| `GET /api/skeleton` | bones, parents, keypoint names and overlay edges (the WebSocket `hello`) |
| `POST /api/command` | the WebSocket commands as JSON (`{"cmd": ...}`); 200 when `ok`, else 400 |
| `GET /api/calibration` | wizard progress (`CalibrationSession.status()`, `busy`) + the calibration in use (`in_use`) |
| `POST /api/calibration/{action}` | wizard actions (section 9), JSON body with the arguments: `step` (`{"step": "intrinsics" \| "extrinsics" \| "floor" \| "idle"}`; also switches the phones to calibrate mode unless `"set_mode": false`), `intrinsics` (`device_id` optional), `extrinsics` (`ref_device`, `refine_intrinsics` optional), `floor` (from the board), `feet` (floor from feet, `duration_s`), `refine` (keypoint refinement, `duration_s`), `cancel_capture`, `apply` (use the computed result), `save`, `revert` (reload calibration.json), `reset` (`step` optional), `load` (install a calibration and use it at once: `{"calibration": {...}}`, a calibration document, e.g. the simulator's ground truth, or `{"file": name}`, a name from `GET /api/calibration/files`: `calibration.json` or `calibration_backups/<backup file name>`, any other name is refused (400); optional `"save": true` also writes it as calibration.json, backing up the old file; refused while a wizard compute runs; loading `calibration.json` itself is a revert; the reply has `cameras`, `saved`, `file`) |
| `GET /api/calibration/overlay/{device_id}` | ChArUco corners of a phone's latest detection |
| `GET /api/calibration/file` | the calibration in use as `calibration.json` (404 when none) |
| `GET /api/calibration/files` | `{"path", "files": [...]}`: `calibration.json` first, then its backups newest first; per file `name` (for `load`), `kind` (`current` \| `backup`), `created` (the document's save time), `modified`, `bytes`, `cameras`, `device_ids`, `names`, `world` (method), `error` (a file that does not load) |
| `GET /api/recordings` | `.kfrec` files in the recordings directory |
| `GET /api/config` | effective configuration (read only) |
| `GET /models/index.json` | model catalogue (5.2) of models present on the hub |
| `GET /models/{model_id}/{file}` | model files (`pose.onnx`, `det.onnx`, `meta.json`) |

`GET /api/state` per phone: the HELLO/STATUS fields (values of the wrong JSON type are reported as
null; `model` with `id`, `layout_id`, `backend`, `loaded`, `precision`, `error`, `detail`; the
optional STATUS `stats` keys of 4.3, null when not reported: `power_save`, `sustained_perf`,
`debuggable`, `thermal_headroom`, `camera_fps`, `det_per_s`, `timings_ms` (`frame_ms`, `copy_ms`,
`sample_ms`, `pose_ms`, `decode_ms`, `det_ms`, `det_input_ms`, `det_run_ms`) and `phone_interval_ms`
(`{p50, p90, max}` from `interval_*_ms`)), `timing` (a one-line summary of where the phone's time
goes, e.g. `pose 4 ms · crop 1 ms · det 45 ms async · 59/60 fps`, or null), clock and link
statistics, `warnings` (`[{"level": "bad" | "warn" | "info", "text"}]`: impossible capture
timestamps, model layout != hub layout, camera timestamp source UNKNOWN (converted or not), not
calibrated / resolution changed, the phone needs the a16w8 variant of its model and the hub does not
have it (its STATUS `soc` has no fp16 on the NPU, or its fp32 model fell back to the CPU), a model
error the phone reports in `model.error`; and, while the phone is online, performance warnings with
a `cause`: `debuggable` (a debuggable build), `battery` (battery saver on, or battery <= 15 % and
not charging), `thermal` (`thermal_headroom` >= 0.9), `npu` (`pose_ms` > 15 on `qnn-htp`), and while
it streams FRAMEs: `fps` (track mode: it processes fewer than 80 % of its camera's frames, or the
hub receives fewer than 20 FRAMEs/s), `irregular` (`fusion.irregular`, or in track mode
`interval_max_ms` above 3 camera frame periods), `delay` (`fusion.delay_limited`)), `fusion` (the
engine's per-phone statistics, `FusionEngine.device_stats()`: frames, wrong_layout, layout_id,
layout_ok, bad_time, bad_time_recent, uncalibrated, in_calibration, image_size, image_size_ok,
latency_p90_ms, delay_need_ms (p90 latency + p90 frame interval, 7.2), delay_limited (contributing,
and its need + the 5 ms margin exceeds the adaptive delay's maximum `delay_max_ms`), fps,
interval_ms (`{p50, p90, max, long}`: its last 120 capture intervals in ms, `long` = gaps of at
least max(150 ms, 3 x median); null before 3 frames), irregular (p90 interval >= 2 x median, or >= 2
long gaps), age_ms, contributing), `ts_converted` (the latest FRAME had TS_CONVERTED),
`model_override` (the phone's own model choice, or null) and `model_wanted` (the model its CONFIG
names). Top level: `engine` (`FusionEngine.stats()` plus tick, step and latency statistics and the
dashboard `settings`; among them `delay_ms`, `delay_target_ms`, `delay_need_ms` (what the
contributing phones need, margin included, before the clamp), `delay_max_ms`, `delay_limited` and
`warnings`: the adaptive delay is held below the need); `models` (`model_id` of all phones,
`layout_id`, `store` = the model store directory, `choices` = the models in the store plus
configured models that are not in it, each with `id`, `name`, `layout_id`, `precision`, `base_id`,
`local`, `usable` (the hub's layout), `label`; `warnings`: configured models (all phones or per
phone) that are not in the store or have another layout, with the `kifive-hub models fetch` /
`quantize` command that fixes it; the store is re-read every 5 s and each warning is also logged
once); `calibration` (the calibration in use: `source` = `file` (saved as calibration.json),
`wizard` (computed, not saved), `loaded` (a file loaded by name, `loaded_from`) or `uploaded` (a
document, e.g. `kifive-hub sim --install-gt`), `saved_path`, cameras, world); `recording_error` (a
recording that stopped on a write error); output stats include `resolved` and `resolve_error`
(sections 10, 11); `wizard.last` holds the last wizard compute result.

**Commands** (`POST /api/command` or WebSocket; every reply has `ok` and, on failure, `error`):

| cmd | arguments | effect |
|---|---|---|
| `set_mode` | `mode`, optional `device_id` | phone mode for all phones (or one phone) |
| `phone` | `device_id`, `action` (a 4.4 COMMAND), `name` for `set_name` | send a COMMAND; `set_name` is also stored in `dashboard.json` |
| `set_model` | `model_id` | the model of all phones (`[phones] model_id`): a well-formed id of a model in the hub's model store or in the catalogue whose layout is `hub.layout_id` (a store model of another layout is refused with "set hub.layout_id = N (and restart the hub)"); a catalogue model that is not in the store yet is accepted with a `warning` naming the `kifive-hub models fetch` / `quantize` command. Sends CONFIG to every phone; reply `model_id`, `phones` (CONFIGs sent) |
| `set_phone_config` | `device_id` + any of `model_id`, `width`, `height`, `fps`, `preview_interval_ms`, `calib_interval_ms` | per-phone CONFIG override; every value is validated before anything is stored: width/height 64-8192, fps 1-240, calib_interval_ms 10-60000, preview_interval_ms 0-60000, integers only, `model_id` as for `set_model` (with its `warning`); an empty string removes that override (the phone gets the global value again). Reply `overrides` (the phone's overrides now), `sent` |
| `forget_phone` | `device_id` | remove a phone from the registry |
| `set_output` | `output` (`livelink` \| `vmc`) + any of `enabled`, `host`, `port`, `subject`, `face_subject` (Live Link), `vrm0`, `perfect_sync`, `send_upper_chest` (VMC) | the host of an enabled output must resolve to an IPv4 address within 3 s, else nothing is stored |
| `set_delay` | `ms`: finite number (clamped to [0, 1000]) or null / `"auto"` | fixed or adaptive output delay (7.2) |
| `set_filter` | `strength`: finite number (clamped to [0.1, 10]) | One Euro strength: every `min_cutoff` and `beta` is divided by it (1 = as configured, > 1 = smoother) |
| `set_proportions_mode` | `mode`: `standard` \| `actor` | 7.5 |
| `capture_proportions`, `neutral_face`, `reset_engine` | | engine actions (7.5, 7.7; reset forgets filters, proportions and face ranges) |
| `record_start` | optional `name`: letters, digits, `.`, `_`, `-`, no leading `.`, at most 100 characters (+ `.kfrec`), inside the recordings directory | start a recording |
| `record_stop` | | |
| `calibration` | `action` + the arguments of `POST /api/calibration/{action}` | wizard action |
| `state` | | the state JSON |

Other values are refused (`ok: false`). Settings changed this way (output targets, delay, filter
strength, proportions mode, phone names, the model of all phones (`model_id`) and the per-phone
CONFIG overrides of `set_phone_config` (`phone_config`: `{device_id: {key: value}}`, null = override
removed)) are stored in `<data_dir>/dashboard.json` and override `hub.toml` (including its
`[phones.overrides]`) at the next start; a stored value that is not valid any more (e.g. a model of
another layout after `hub.layout_id` changed) is skipped with a log warning.

**Cross-site protection.** The API has no authentication (trusted LAN), but a web page in the
operator's browser must not drive it. Every POST and the `/ws` upgrade is refused with 403 when it
carries an `Origin` that is not the hub's own scheme://host:port (browsers always send one; phones
and scripts send none, and phone uploads must not send one). Bodies of `POST /api/command` and
`POST /api/calibration/*` must be `application/json` (415 otherwise). A reverse proxy that
rewrites `Host` therefore breaks state-changing requests. Dashboard commands sent over `/ws` run as
hub tasks and are not cancelled when the WebSocket closes; the last wizard compute result is in
`state.wizard.last`. The hub closes a dashboard WebSocket (code 1011) whose send stalls for 2 s,
and skips a client whose previous send has not completed. The dashboard reconnects when no status
arrives for 3 s. When the hub stops, in-flight HTTP requests get 2 s and a running floor/refine
capture ends with an error.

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

Optional keys: `"precision": "fp32" | "a16w8"` (default fp32), `"base_id"` (the fp32 model a
quantized variant was made from) and `"quant_eval"` (written by the quantizer, informational:
held-out accuracy of the variant against its fp32 base on ONNX Runtime CPU, keypoint differences in
model-input ("crop") pixels: `split`, `crops`, `keypoints`, `invalid_mismatch`, `median_px`,
`p95_px`, `max_px`, `conf_threshold`, `keypoints_conf`, `median_px_conf`, `p95_px_conf`,
`within_1px_conf`, `conf_abs_diff_median`, `conf_abs_diff_p95`, `simcc_sqnr_db`). Quantized
variants get the id `<base_id>-a16w8` (made by `kifive-hub models quantize`: uint16 activations,
per-channel uint8 Conv weights, clipped int32 biases fixed with symmetric int8 weights, research
`ort-qnn-android.md` 4.3); they are required for HTP v68 (Snapdragon 888 / 778G) and other SoCs
without fp16 on the HTP, where fp32 graphs do not compile, and are smaller (RTMW-m: ~33 MB vs
129 MB) and slightly faster everywhere. The detector `det.onnx` stays fp32 (copied from the base).
RTMW-m a16w8 differs from fp32 by ~0.2 px median; RTMPose-m Halpe-26 a16w8 by ~2 px (v68 phones
only; the CLI warns).

`index.json` = `{"models": [<meta.json objects>]}`. Shapes in `pose.onnx`/`det.onnx` are made
static (batch = 1) by `kifive-hub models fetch` (HTP needs static shapes).

Catalogue (ids are stable):

| id | source zip (download.openmmlab.com/mmpose/v1/projects/...) | layout | input | zip |
|---|---|---|---|---|
| `rtmw-m-256` (default) | `rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip` | 1 | 192x256 | 120 MB |
| `rtmw-l-256` | `rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip` | 1 | 192x256 | 213 MB |
| `rtmw-l-384` | `rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip` | 1 | 288x384 | 213 MB |
| `rtmpose-m-halpe26` | `rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip` | 2 | 192x256 | 52 MB |
| detector (shared) | `rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip` | - | 416x416 | 19 MB |

The zips' sha256 and sizes are pinned in `kifive_hub/models.py`. Models live in
`<data_dir>/models/<id>/`; downloaded zips are cached in `$KIFIVE_MODEL_CACHE` or
`<data_dir>/model-cache`. `kifive-hub models fetch` also checks the converted models against the
originals on ONNX Runtime (`--no-verify` skips it).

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

The fusion tick runs at `output_fps` (60) on an absolute hub-clock schedule and re-anchors after
falling 2 periods behind. On Windows the asyncio timers wake only on the 15.6 ms system tick, so
the tick is paced by a dedicated thread (`app.Metronome`): it sleeps (high-resolution waitable
timer) to 1 ms before the deadline, yields until the deadline, then hands the tick to the event
loop with `call_soon_threadsafe`. A tick is skipped while the previous one has not run. While
running, the hub also calls `timeBeginPeriod(1)` (and `timeEndPeriod(1)` at exit). Each tick
steps the engine and sends the outputs (Live Link, VMC).

### 7.1 Clock model (`clocksync.py`)
Per pong: `offset = ((t_phone_recv - t_hub_send) + (t_phone_send - t_hub_recv)) / 2`
(phone minus hub), `rtt = (t_hub_recv - t_hub_send) - (t_phone_send - t_phone_recv)`.
Keep the last 120 samples; take the 30 % with the lowest RTT; fit `offset(t_hub) = a + b (t_hub - t0)`
by least squares when the samples span >= 5 s, else use the median offset of the kept samples.
Expose `phone_to_hub(t_phone) -> t_hub`, current offset, drift (ppm), RTT p50, and an
uncertainty estimate (median absolute residual). Under strongly asymmetric network jitter the
low-RTT selection keeps a small bias (simulated: < 0.5 ms with 2 ms mean uplink jitter, ~0.7 ms
with 4 ms). Reject pongs with RTT > 50 ms (or < 0). The
model is ready after 5 accepted samples; FRAMEs that arrive before are counted and dropped.
After 3 consecutive pongs whose offset is more than 500 ms from the model (clock jump: phone
reboot, hub suspend), the model restarts, and the hub forgets that phone's buffered frames and
latency window (`FusionEngine.reset_device`). The hub then pings that phone at the fast rate
(10 Hz for 10 s) again.

### 7.2 Buffers and interpolation (`buffer.py`)
Per phone, a ring buffer (>= 1 s; 1.5 s by default) of decoded frames keyed by effective capture
time in hub ns. Frames with an impossible capture time (section 2.2) are dropped and counted
(`bad_time`). **Frame intervals**: per phone, the median `m` and the p90 `h`
(`interval_percentile`) of its last 120 capture intervals, kept beyond the buffer horizon (a
15 fps phone has only ~22 frames in 1.5 s, too few for a p90 that sees periodic stalls); clamped
to 1 ms ... 1 s, `h >= m`; 1/60 s before 3 frames. The phone's `fusion.fps` (section 5) is `1 / m`.

Tick time `T = now - delay`. `delay` adapts:
`max_over_contributing_phones(p90(arrival - capture) + h) + 5 ms`, clamped to [15, 250] ms
(`delay_min_ms`, `delay_max_ms`), smoothed (rise time constant 0.25 s, fall 3 s). A phone
contributes when it is in the calibration with a matching image size, its latest FRAME uses the
hub's layout, and it delivered a usable frame within the last 2 s; other phones never change the
delay. The frame interval is needed because interpolating at `T` needs the first frame captured
after `T`, which arrives up to one frame interval after the frame at `T`. This is a deliberate
trade-off: about one frame of extra latency, 16.7 ms at 60 fps; the p90 interval (not the median)
lets a phone with irregular frames be interpolated on most ticks too. When the clamp holds the
adaptive delay more than 1 ms below the need, the engine reports `delay_limited` (per phone
`fusion.delay_limited`: its own need exceeds the maximum) and the dashboard warns (section 5); such
a phone's late frames are then held, or its joints are bridged from the other phones (7.3). The delay never rises faster
than half the elapsed time, and `T` increases strictly from tick to tick, also when the delay is
raised at runtime (fixed delay, `set_delay`: the delay ramps up, about 2 s from 40 to 1000 ms).

**Sampling.** For each phone find frames `f0 (t0 <= T)` and `f1 (t1 > T)`:
* `t1 - t0 <= min(400 ms, max(2.5 m, 3.5 h))`: linearly interpolate x, y; conf = min(conf0,
  conf1);
* else, if `f0` exists and `T - t0 <= min(250 ms, max(m, 2.5 h))` (the hold limit): hold `f0` with
  conf x 0.7 while `T - t0 <= m`, then x a factor that decays linearly to 0.7 x 0.5 = 0.35 at the
  hold limit (a held view loses weight step by step and drops out below `min_conf`). A hold older
  than `m` is **stale** (7.3);
* otherwise the phone does not contribute this tick.

A regular 60 fps phone (`h = m`) is interpolated across up to 3.5 frames (two lost frames) and held
for up to 2.5 frames; a 15 fps phone with stalls (`m` 50-67 ms, `h` 100 ms) is interpolated across
up to 350 ms and held for up to 250 ms. `hub.toml` `[engine]`: `interp_max_gap_frames` (2.5),
`interp_gap_hi_factor` (3.5), `interp_max_gap_ms` (400), `hold_max_frames` (1), `hold_hi_factor`
(2.5), `hold_max_ms` (250), `hold_conf_factor` (0.7), `hold_end_factor` (0.5),
`interval_percentile` (90). FRAMEs without a person are buffered with all confidences 0.

### 7.3 Triangulation (`triangulation.py`)
Undistort each 2D point to normalised coordinates (`cv2.undistortPoints`, iterative), projection
matrices `P_i = [R_i | t_i]`. Per joint, views with conf >= `min_conf` (0.3). Weighted DLT: rows
`w (x P3 - P1)`, `w (y P3 - P2)`, `w = conf`, solved for all joints at once. The null vector (the
SVD solution) is computed from the 4x4 normal matrix by two steps of inverse iteration, with
`numpy.linalg.eigh` as fallback; it matches SVD to well below a micrometre and is ~6x faster.
Reprojection error in pixels (distorted); a view with the point behind the camera counts as an
outlier. With >= 3 views, while a view's error > `max_reproj_px` (default
max(12, 0.02 x image diagonal of that camera)) and >= 3 views remain, drop one view and
retriangulate. The dropped view is chosen by leave-one-out (the removal that best explains the
remaining views), not "largest residual of the all-view solution", which drops the good camera
when the outlier camera faces it. A joint seen by exactly two views whose error exceeds
`two_view_reject_factor` (3) x the threshold is invalid (two inconsistent rays have no majority).
Joint confidence = mean conf of used views x min(1, (views-1)/2).

**Stale views** (7.2) are used only where nothing better exists. Before triangulation a stale
view's confidence is set to 0 for every joint that has >= 2 views with conf >= `min_conf` from
fresh (not stale) samples, or exactly one such view and a single-view continuation (below)
available. So when both phones of a pair stalled at once, their held frames are triangulated.

**Single-view continuation** (`single_view_max_ms` 500, 0 = off): a joint the triangulation leaves
invalid that was triangulated from >= 2 views within the last 500 ms, and has a view with conf >=
`min_conf`, is placed on the ray of its most confident view at the depth (in that camera) of its
reference: its filtered position (7.4) at the last tick it was triangulated from >= 2 views. Not
used when that point is more than `single_view_max_dist_m` (0.5 m) from the reference or the
reference is less than 0.2 m in front of the camera. The reference is only ever set from
multi-view ticks (never from continued points) and is cleared by a reset or a new calibration.
Continued joints have views = 1 and conf = view conf x `single_view_conf_factor` (0.3), do not
feed the body proportions (7.5), and are marked in `PoseResult.single_view`. A phone that stops for
longer than 500 ms leaves its joints invalid as before (with 2 phones: gray bones, 7.6).

**Left/right swap repair**
(needs >= 3 active cameras): per camera, if swapping its left/right keypoints (flip pairs) reduces
that camera's median body reprojection error (>= 4 body joints, against the robust triangulation)
by > 40 % and by > 8 px for 3 consecutive ticks, the camera's swap state toggles and is applied from
then on (re-triangulating the current tick); at most one camera toggles per tick.

### 7.4 Filtering (`filters.py`)
Vectorised One Euro filter per coordinate, separate params for body, hands and face
(defaults: body min_cutoff 1.2 Hz, beta 0.05; hands 2.0, 0.02; face 1.5, 0.01; d_cutoff 1.0),
applied to triangulated points. **`beta` acts on the speed in mm/s** (`filter_speed_scale` =
1000: cutoff = min_cutoff + beta x |speed in m/s| x 1000); applied to m/s the defaults would make the
filter a fixed 1.2 Hz low-pass (~13 cm lag at 1 m/s). A joint missing for <= 150 ms holds its last
value; beyond that it is invalid and its bones fall back (7.6). The dashboard's filter strength `s`
divides every `min_cutoff` and `beta` by `s`. Installing a calibration restarts the filter.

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
  rest over 0.5 s. Such a bone is not *observed*; the dashboard's 3D view draws it gray. The
  reported flag (`PoseResult.bone_observed`) changes only after the solver's flag has differed
  for more than `observed_debounce_ms` (50 ms; 0 = off), so one-tick blips are not shown; the
  first pose after a reset reports the solver's flags directly. The pose itself is not affected.
* Clamp: finger 02/03 bones become hinge rotations about the parent's flexion axis, angle in
  [-10, 110] deg; finger 01 flexion [-30, 100], abduction +-25; thumb looser (+-45 all axes).
  Spine bones are slerps between pelvis and chest frames (1/5 ... 5/5), neck_01/neck_02
  slerp between chest and head (1/3, 2/3).
* Root: `root` is the identity at the world origin. `pelvis` translation = observed mid-hip
  position (scaled by `standard_leg_length / actor_leg_length` in "standard" proportions mode).
* Foot contact: a foot is in contact when ankle height < `contact_height` (0.12 m above the
  floor plus the rest ankle height difference, i.e. + (the actor's standing ankle height - the
  skeleton's 0.09 m); the actor height defaults to the skeleton's, so the threshold is 0.12 m) and
  ankle speed < 0.25 m/s. The ankle speed is the displacement over the last 0.12 s divided by that
  time, so it does not depend on the output rate and does not turn keypoint jitter into speed.
  Contact is released when the ankle rises 0.03 m above the threshold, its speed exceeds
  0.5 m/s, or the observed foot has slid more than 0.05 m horizontally from the lock. While in
  contact the ankle target is locked to its touchdown position. After a release, the IK correction
  at that moment (lock - observed ankle) fades out over 0.15 s, and contact does not re-engage
  before the fade has finished. The leg chain (thigh, calf) is re-solved with analytic two-bone IK
  keeping the knee plane; the pelvis is lowered (at most 0.15 m) if needed so the leg can reach.
  Contact flags are output as curves. Installing a calibration (which may re-express the world)
  restarts the filter and the solver's motion and contact state.

Table of bone definitions (primary `d`, secondary `h` in terms of keypoints; rest pairs come
from the rest skeleton): `hub/kifive_hub/solver.py` is authoritative; the defaults are:

| bone | d (from -> to) | h (secondary) |
|---|---|---|
| pelvis | hip_mid -> spine/neck direction projected: up = (shoulder_mid - hip_mid) | lateral = left_hip - right_hip |
| chest (spine_05 target) | up = shoulder_mid - hip_mid | lateral = left_shoulder - right_shoulder |
| head | up from face: (eye_mid - nose base), nose base = mean of face_31..face_35 (rigid with the skull; the lips move with the jaw and expressions); fallbacks nose -> eye_mid, Halpe neck -> head top | lateral = left_ear - right_ear (eyes as fallback) |
| clavicle_X | chest-frame direction to the shoulder, limited to 25 deg from rest; **swing only** (twist follows the chest: the chest lateral axis is parallel to the clavicle and cannot define its twist), so clavicles capture asymmetric shoulder elevation / protraction | - |
| upperarm_X | shoulder -> elbow | bend: (wrist - elbow) perpendicular part; rest -Y (forward) |
| lowerarm_X | elbow -> wrist | the solved hand frame's -Y (hand across), rest -Y; fallback elbow hinge axis of the upper arm |
| hand_X | wrist -> middle_MCP | index_MCP - pinky_MCP |
| finger 01/02/03 | MCP->PIP, PIP->DIP, DIP->tip | palm normal (hand frame) |
| thumb 01/02/03 | CMC->MCP, MCP->IP, IP->tip | palm normal |
| thigh_X | hip -> knee | (ankle - knee) perpendicular part, rest +Y; fallback the solved foot frame's +Y |
| calf_X | knee -> ankle | the solved foot frame's +Y, rest +Y; fallback knee hinge axis of the thigh (+X) |
| foot_X | ankle -> toe_mid (big+small)/2 | small_toe - big_toe for left, big - small for right (both +X_W at rest) |
| ball_X | not solved (local identity) | |
| metacarpals | not solved (local identity, rigid with hand) | |

Using the solved hand / foot frames for the forearm / shank twist makes it independent of wrist
flexion and ankle plantar-flexion. Hint lists are tried in order; a hint is skipped when its
inputs are missing or it is ill-conditioned.

### 7.7 Face curves (`face.py`)
ARKit-named curves in [0, 1], computed per camera from 2D face keypoints as size-normalised
ratios and fused with weights `conf x frontality` (frontality = cos angle between head forward
and the direction to the camera, clamp >= 0, ^2). Each curve maps a raw ratio through a
neutral/extreme range learned online, then a One Euro filter (min_cutoff 2 Hz, beta 1). Extremes
are the robust 5th/95th percentiles of the recent history, never closer to neutral than a
per-signal minimum span. Neutral is the mode of the history (the most common, resting value; for
the one-sided jaw / lip-gap signals the mode of the lower half), which unlike a percentile is not
biased by landmark noise; the "neutral face" action (actor relaxed for 1 s) replaces it with the
captured median. Activations below a dead zone of 0.08 are zeroed and the rest rescaled, so noise
at rest does not twitch the avatar. The ratio definitions are documented in `face.py`. At 3 m the
nose is only ~20 px tall, so expect noisier curves than with a head-mounted camera. Curve names are the ARKit blendshape names in the **PascalCase**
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
`DICT_4X4_50`, printed on A1 (`kifive-hub board` writes PNG + PDF at exact scale, landscape, with
a 100 mm scale bar; presets A0 = 160/120 mm, A1 = 110/82 mm, A2 = 80/60 mm, A3 = 55/41 mm and
A4 = 35/26 mm for close-range use). Detection needs >= ~30 px per square: at 3 m a 1280-px-wide
phone frame gives ~300 px/m, hence 110 mm. The board in use (with the measured square and marker
sizes) is `[calibration.board]` in `hub.toml`.

Steps (dashboard wizard; the same session code runs offline on saved frames):
1. **Intrinsics** per phone (calibrate mode, one JPEG per hub-time slot of 250 ms): keep views with
   >= 12 corners, reject near-duplicates (coverage grid 8x6 + pose diversity);
   `cv2.calibrateCameraExtended` with 5 distortion params (k1 k2 p1 p2 k3), initial guess from
   `intrinsics_hint` when present; outlier views are rejected and the calibration repeated;
   `CALIB_FIX_K3` is set automatically when the image border is poorly covered; target >= 25
   views (`calibration.target_views`, minimum `min_views` = 8); report RMS. Intrinsics recomputed
   for a phone that is in the current calibration are not part of it until the extrinsics are
   computed again (that phone plus at least two unmoved phones is enough); Save is refused
   meanwhile (the dashboard disables *Save & use*).
2. **Extrinsics**: in calibrate mode each phone uploads at most one JPEG per hub-time slot
   (`X-KF-Slot: k`, k = floor(hub_est(t_eff) / calib_interval_ms + 0.5), the first frame within half
   a frame period of the slot time, 4.5a). Uploads of different phones with the same slot form one
   group (one board pose) when their hub capture times are all within 40 ms. A phone's upload is
   left out of its slot group when the board moved in that camera by more than 0.2 px over its time
   offset from the group's median time (image speed from that phone's neighbouring uploads within
   600 ms), so a hand-held board groups at every hold but a board swept between phones does not.
   Uploads without a slot are grouped when their effective capture times are within 15 ms
   (`calibration.group_tolerance_ms`), or when the board was still in both cameras over
   overlapping intervals. Then: per camera solvePnP of the board (both IPPE solutions + LM,
   ambiguous views flagged); robust pairwise relative poses; maximum spanning tree from the
   reference camera; IRLS rotation averaging and a robust translation solve over all pairs, both
   starting from the tree poses with Cauchy weights (kept only if they fit the pairs better than the
   tree). View consistency: with these poses the views of one group must put the board at the same
   pose (within 10 deg and 10 cm + 5 % of the camera-board distance, either IPPE solution); only the
   largest agreeing set of views of each group is kept, because the grouping cannot tell apart
   frames of different boards or board positions that share an upload slot (several boards in view,
   a board moved within the slot, a phone with a wrong clock, boards left over from the intrinsics
   step); the initialisation is repeated without the others, and a camera agreeing with fewer than
   half of its groups is re-initialised by resection (its views against the other cameras' board
   poses). Then sparse bundle adjustment (`scipy.optimize.least_squares`, Huber) over camera poses
   and board poses; corner and view outlier rejection with per-camera thresholds (3 x 1.4826 x
   median residual, >= 2 px; 4 x median view RMS, >= 3 px; each over the camera's own residuals,
   capped at 3 x the all-camera median) and a second BA pass (optionally also fx, fy, cx, cy, k1,
   k2: `refine_intrinsics`); a camera keeping fewer than a quarter of its views is re-initialised by
   resection and the first pass repeated. A camera with no consistent view, or none that fits the
   solution, fails the step with an error naming the phone, the likely causes and what to capture;
   views left out and phones keeping fewer than half of their views are reported in the result's
   `warning`. The result reports per-camera RMS px and views used (`per_camera_views`). Phones
   without intrinsics are first calibrated from their selected intrinsics views. The reference camera is `ref_device` or the first camera
   (cameras are ordered as in the calibration in use, then by arrival).
   When a calibration is in use (calibration.json or an earlier result), the new solve is placed in
   its world through the phones that did not move: each shared phone implies the transform, and the
   largest set that agrees within 3 cm / 1 deg is averaged. Phones without new views keep their
   poses. Shared phones whose pose changed are reported as moved and get their new pose. If no
   shared phone confirms the old world (none shared, or several shared that all disagree, so it is
   unknown which moved), the result gets a provisional world and the hub asks before using it: an
   extrinsics result that would drop phones of the calibration in use, or replace its floor world
   by a provisional one (`needs_confirm`), is not applied until the operator presses *Apply* in the
   dashboard. Starting a new extrinsics capture after a solve discards the previous capture. Until a
   floor is set the world is provisional (`camera0`): the reference phone level at 1.5 m
   (`calibration.camera0_height_m`), X/Y/Z = its upright image right / optical axis / upright image
   up (from its `upright_rotation_deg`, 4.7).
3. **World frame**: board flat on the floor, printed side up (one synchronised capture; starting
   the floor step discards older floor frames; if the board lay in several places during one
   capture, the most recent placement is used and reported) -> origin at the board origin (its
   outer corner; `calibration.floor_origin = "board_center"` puts it at the board centre, and
   `board_thickness_m` lifts the floor by the board's thickness), +Z = board normal towards the
   cameras, +X along board x. Alternative: fit the floor plane to ankle/heel positions while
   walking ("floor from feet", 10 s of Track mode, `calibration.feet_capture_s`). The fit's up
   direction comes from the current floor world, or else from the phones' upright rotations
   (perpendicular to all upright image right axes). The fit fails when the plane holds fewer than
   25 % of the foot points or is tilted more than 45 deg from that direction.
4. Optional **refinement from body keypoints** (record 30 s of tracking,
   `calibration.refine_capture_s`): BA of camera poses (and focal lengths, optional) with
   triangulated joints as free points, the reference camera fixed and a weak prior towards the board
   calibration; scale locked to the board-derived baseline (sum of camera baselines); iterative
   rejection at 20 / 10 / 6 px.
5. **Save** writes `calibration.json` atomically; the previous file is copied to
   `<data_dir>/calibration_backups/calibration-<UTC time>.json` (the last 20 are kept). Every
   successful compute step is applied to the engine at once ("live" result, except `needs_confirm`);
   *Revert* reloads calibration.json. Save is refused while recomputed intrinsics are not in the
   result. The dashboard's *Load* control installs calibration.json or one of its backups
   (`load` with `file`, section 5) without saving it; *Save & use* then makes it calibration.json.
   Installing a calibration (load, revert) starts a new wizard session, discarding captured frames.

Offline: with `calibration.record_frames = true` the hub keeps every calibration upload under
`<data_dir>/calib_frames/<time>/` in the layout `kifive-hub calibrate --frames DIR` reads:
`board.json` (optional), `cameras.json` (optional: name, hints, upright_deg per phone),
`{intrinsics,extrinsics,floor}/<device_id>/<t>.jpg` (`<t>` = effective capture time in hub ns, the
last integer in the file name; a stem `slot<k>_<t>` also gives the upload slot). A flat
`<frames>/<device_id>/<t>.jpg` layout is also accepted (used for intrinsics and extrinsics).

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
  "world": {"method": "board_floor" | "feet" | "camera0", "floor_z": 0.0, ...}
}
```

Optional world keys: board_floor: `origin`, `board_thickness_m`; feet: `foot_height_m`; camera0:
`camera0_height_m`, `camera0_upright_deg`.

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
| timestamp_s | f64, hub clock seconds (section 2.2) of the pose (`T`, section 7.2) |
| num_bones | u16 (must equal STATIC num_bones) |
| transforms | per bone: tx, ty, tz, qx, qy, qz, qw (7 x f32), **parent-relative, Unreal frame, cm** |
| num_curves | u16 |
| values | f32 each |

The hub publishes two subjects: `KiFive` (Animation role: 64 bones + all curves) and
`KiFive_Face` (Basic role: the ARKit curves only). Names are configurable (`face_subject = ""`
disables the face subject). STATIC is re-sent every 1 s (and at once when the target changes), so a
restarted Unreal picks the stream up within a second.
The plugin pushes STATIC as `FLiveLinkSkeletonStaticData` (bones + `PropertyNames` = curves) or
`FLiveLinkBaseStaticData` for Basic, and FRAME as `FLiveLinkAnimationFrameData` /
`FLiveLinkBaseFrameData` with `WorldTime` = receive time (the source setting *Use Hub Timestamps*,
off by default, uses `timestamp_s` instead and lets Live Link estimate the clock offset).

A `KiFive` FRAME (64 bones, 22 curves) is 1916 bytes, above the 1472-byte UDP payload of a 1500-byte
MTU: on localhost (the default, hub and Unreal on one PC) this does not matter; across a network it
is IP-fragmented, and losing one fragment loses the frame (prefer a wired link to the Unreal PC).

The target host is an IPv4 address or a host name. A name is resolved off the output path, once
when it is set and then every 30 s, keeping the last good address; it is never resolved per packet.
Packets are dropped while a name has not resolved. The dashboard rejects a name that does not
resolve within 3 s. This applies to the VMC target (section 11) as well.

## 11. VMC output (optional)

OSC 1.0 to `host:39539` at the output rate. **Every numeric argument is float32 (`f`)**
(receivers drop or zero non-float args), except the single int32 (`i`) argument of `/VMC/Ext/OK`
(type tags `,i`, as the VMC protocol defines it), and each frame is sent in this order, packed into
bundles (timetag 1 = immediately) of at most 1400 bytes per datagram: `/VMC/Ext/Root/Pos "root" p q`
(identity at the origin), one `/VMC/Ext/Bone/Pos <HumanBodyBone> px py pz qx qy qz qw` per mapped
bone (Hips first, parents before children), then `/VMC/Ext/Blend/Val <name> v` for every blend
value (send 0 explicitly to release), `/VMC/Ext/Blend/Apply`, `/VMC/Ext/OK 1` (int, the one
exception the spec defines) and `/VMC/Ext/T <time_s>` last (seconds since the output started;
VRM4U only presents data after these trigger messages).
Bone values: local rotation relative to the **VMC hierarchy parent** computed from globals
(`q_local = inv(G_parent) * G_bone`, identity-rest T-pose, Unity frame: left-handed, +Y up,
avatar faces +Z, +X = avatar's right); position = the rest offset from that parent in metres,
except `Hips`, which carries the world position (all root motion). Blend names: VRM0 presets
(`A I U E O Blink Blink_L Blink_R`) derived heuristically from the face curves by default
(`vrm0`; `Blink` is the part shared by both eyes and `Blink_L` / `Blink_R` the remainder, so an
avatar that sums the clips does not over-close the eyes), optionally the 19 ARKit PascalCase names
too (`perfect_sync`). `UpperChest` is sent by default (`send_upper_chest`). With false, Neck and the
shoulders are computed relative to Chest and UpperChest is not sent, which gives the same world
result on avatars with or without an UpperChest bone (the model-agnostic default recommended in
`docs/research/vmc-osc.md`; use it when an avatar's upper body looks wrong). The
target host may be a name (resolved as in section 10). Mapping:
pelvis->Hips, spine_01->Spine, spine_03->Chest, spine_05->UpperChest, neck_01->Neck,
head->Head, clavicle->Shoulder, upperarm->UpperArm, lowerarm->LowerArm, hand->Hand,
thigh->UpperLeg, calf->LowerLeg, foot->Foot, ball->Toes, thumb_01/02/03->Thumb
Proximal/Intermediate/Distal, index/middle/ring/pinky 01/02/03 -> Index/Middle/Ring/Little
Proximal/Intermediate/Distal (Left*/Right* prefixes). Details in `docs/research/vmc-osc.md`.

## 12. Hub package layout (`hub/kifive_hub/`)

| Module | Responsibility |
|---|---|
| `config.py` | dataclasses + `hub.toml` loader (`tomllib`), defaults, data dir (`--data-dir` > `$KIFIVE_DATA_DIR` > `data_dir` in an explicitly given config file > `~/.kifive`), phone setting validation, `dashboard.json` settings |
| `clock.py` | the hub clock `now_ns()` / `now_s()` (2.2) |
| `protocol.py` | KFV1 encode/decode (all types), constants |
| `layouts.py` | keypoint layouts, flip pairs, semantic name -> index |
| `quat.py` | batched quaternion helpers (wxyz) |
| `clocksync.py` | 7.1 |
| `buffer.py` | 7.2 |
| `triangulation.py` | 7.3 incl. `SingleViewContinuation` |
| `filters.py` | 7.4 |
| `skeleton.py` | bones, parents, rest pose, proportions (7.5), FK utilities, curve names |
| `solver.py` | 7.6 incl. foot contact and two-bone IK |
| `face.py` | 7.7 |
| `engine.py` | `FusionEngine`: buffers -> triangulate -> filter -> solve -> `PoseResult` (pure, no IO); stale-view rule (7.3), observed-flag debounce (7.6); runtime setters, per-phone `device_stats()` |
| `outputs/livelink.py` | KFLL encoder + UDP sender |
| `outputs/osc.py`, `outputs/vmc.py` | OSC encoder, VMC mapping + sender |
| `outputs/target.py` | output destination: IPv4 literal or host name resolved off the sending path (10) |
| `net/udp.py` | asyncio UDP endpoint, phone registry, CONFIG / COMMAND, ping scheduler, FRAME intake, receive watchdog, beacon |
| `net/http.py` | aiohttp app: dashboard, WS, uploads, models, API, cross-site guard |
| `net/phone.py` | Python reference phone (`PhoneClient`: KFV1, clock-sync answers, hub-time slots, JPEG uploads), network delay/loss model, beacon discovery |
| `calibration/` | `board.py` (printable board, presets, `kifive-hub board`), `detect.py`, `intrinsics.py`, `extrinsics.py`, `world.py`, `refine.py`, `store.py` (calibration.json), `session.py` (wizard state), `offline.py` (`kifive-hub calibrate`), `cvcompat.py` (OpenCV 4.x/5.x differences), `geometry.py`, `synth.py` (rendered board views), `blas.py` (BLAS thread limit) |
| `models.py` | catalogue, fetch (download, extract, make shapes static, verify), serve, `kifive-hub models`; model ids and variants, the SoCs whose NPU needs a16w8 (the Android app's list, checked by a test) |
| `quantize.py` | a16w8 QDQ variants for the phone NPU (`kifive-hub models quantize`, 5.2) |
| `pose2d.py` | Python reference of the phone pipeline (4.7) on onnxruntime; powers `virtual-phone`, the quantizer's calibration crops and test fixtures |
| `sim.py` | synthetic actor + synthetic phones (UDP + JPEG uploads with rendered ChArUco), `kifive-hub sim` (`--install-gt`: `load` of the true calibration without saving it; `--save-gt`: with `"save": true`) |
| `virtual_phone.py` | webcam / video file as a phone (`kifive-hub virtual-phone`) |
| `recorder.py` | record/replay incoming packets (`.kfrec`). Record `t_ns` = hub clock. The header has `settings` ({filter_strength, delay_ms, proportions_mode}) and `clocks` ({device_id: [[t_hub_send, t_phone_recv, t_phone_send, t_hub_recv], ...]}, the accepted pongs behind each phone's clock model at the start). Event records include `{"event": "settings", ...}` whenever a dashboard engine setting changes, and the engine actions (capture_proportions, neutral_face, reset_engine). Replay seeds the clock models from `clocks` (older files: each phone's first 10 pongs of the first 30 s), applies the settings, and resets a phone's buffers when its replayed clock model restarts. A write error ends the recording, never the phone intake. |
| `gltf_export.py` | KiFive skeleton -> `.glb` for Unreal import |
| `app.py`, `cli.py`, `__main__.py` | wiring (`HubApp`, the fusion tick, `Metronome`, model choices and warnings, per-phone performance warnings, saved calibrations) and the `kifive-hub` CLI (`run`, `sim`, `virtual-phone`, `replay`, `board`, `models`, `export-skeleton`, `calibrate`, `config`) |
| `web/` | dashboard (vanilla JS, no CDN; canvas-based 3D view) |

`PoseResult` (engine output, consumed by outputs and the dashboard):
`timestamp_ns`, `joints_w (J,3)`, `joint_conf (J,)`, `bone_local_rot (64,4 wxyz)`,
`bone_local_pos (64,3 m, W frame)`, `bone_global_rot (64,4)`, `bone_global_pos (64,3)`,
`curves: dict[str, float]`, `contacts: (bool, bool)`, `views_used (J,)`, `per_camera` (per-camera
stats), plus `layout_id`, `delay_ns`, `valid (J,)`, `bone_observed (64,)` (debounced, 7.6),
`root_scale`, `compute_ms`, `single_view (J,)` (continued from one view this tick, 7.3) and
`to_json()`.

## 13. Unreal plugin (`unreal/KiFiveLiveLink`)

* `FKiFiveLiveLinkSource : ILiveLinkSource` — owns a UDP receiver thread (port from settings,
  default 39600, bind 0.0.0.0; no `SO_REUSEADDR`, a failed bind is retried every 2 s), parses KFLL
  with the pure core, pushes static data only when a subject's static_id changes and frame data per
  subject, removes subjects silent (no STATIC and no FRAME) for > `SubjectTimeoutSeconds` (5 s),
  reports status ("Receiving 60 Hz (2 subjects)", "Waiting for data on ...", "Socket error: cannot
  bind ...", "Receiving invalid data (not KFLL?)"). Changing port or bind address in the settings
  rebinds the socket. The receiver is stricter than section 10: it checks static_id against the
  CRC; rejects datagrams with trailing bytes, invalid UTF-8 or NUL, parents that do not precede
  their children, or duplicate (case-insensitive) names; requires version = 1 and ignores the flags
  field; limits subject names to 1023 bytes; drops frames with an unknown or mismatched static_id
  or mismatched counts, and stale frames (a frame_seq up to 120 behind the newest is treated as
  reordered).
* `UKiFiveLiveLinkSourceFactory : ULiveLinkSourceFactory` — "KiFive" entry in the Live Link
  "+ Source" menu (`GetMenuType()` overridden to SubPanel when the editor panel is available,
  MenuEntry otherwise; `BuildCreationPanel`). The factory lives in the **runtime** module (so
  presets recreate the source in packaged builds); its Slate panel is built by a separate
  `KiFiveLiveLinkEditor` editor module through a static delegate (Epic's MasterLockit pattern).
  ConnectionString: `Port=39600;BindAddress=0.0.0.0` (keys case-insensitive, `;` or `,` separators,
  unknown keys ignored; `39600`, `0.0.0.0` and `0.0.0.0:39600` are accepted too).
* Shutdown never blocks while Live Link holds its lock: `RequestSourceShutdown()` signals the
  receiver thread and returns false until it has finished (Live Link calls it again next tick).
* `UKiFiveLiveLinkSourceSettings : ULiveLinkSourceSettings` — `Port`, `BindAddress`,
  `SubjectTimeoutSeconds` (5), and (advanced) `bUseHubTimestamps` (off: `WorldTime` = receive time,
  section 10; on: the hub's `timestamp_s`).
* `UKiFiveLiveLinkBlueprintLibrary::AddKiFiveSource(Port = 39600, BindAddress = "0.0.0.0")` —
  "Add KiFive Live Link Source": create a source at runtime (packaged builds, no editor). Idempotent
  per endpoint: Live Link keeps sources until they are removed, across PIE sessions and level loads.
  So if the client already has an active KiFive source on the same port and bind address, the node
  returns that source's handle instead of adding a duplicate, which could never bind the port. The
  existing source may come from an earlier call, the "+ Source" menu or a preset. Active means:
  added, not removed / pending kill, not shutting down; a pending endpoint change counts as the new
  endpoint. All callers share that source; Remove Source on the handle removes it for everyone.
* `UKiFiveHumanoidRetargetAsset : ULiveLinkRemapAsset` (a `ULiveLinkRetargetAsset`) — "KiFive
  Humanoid Retarget Asset": drive any humanoid skeleton directly from the KiFive subject without an
  IK Retargeter: maps KiFive bones to target bones (`BoneMap`, default: same names;
  `bMapUnlistedBonesByName`), T-poses the target's reference pose by swinging each mapped bone
  toward the KiFive rest direction (parents first; bones with several children use preferred ends:
  pelvis -> spine_01, spine_05 -> neck_01, hand -> middle_01; chains skip unmapped bones; leaf bones
  (head, finger tips, ball) are not swung; `BonesKeepingReferenceDirection`, default the
  metacarpals, keep the target's own direction), twists the forearms and hands so the palms face
  down (`bAlignPalms`, from index_01 -> pinky_01), auto-detects facing from the thighs
  (`TargetFacing` overrides), then per frame sets
  `component_rot(target) = G_kifive(bone) * component_rot_Tposed(target)`, leaves unmapped bones at
  their input (reference) local transform, and moves the pelvis by the incoming pelvis translation
  scaled by target/KiFive hip height (`bTranslatePelvis`, `PelvisScaleOverride`; hip height = pelvis
  height above the lowest mapped leg joint in the T-pose). Curves pass through (`bApplyCurves`). No
  foot IK and no twist bones on the target. The retarget is rebuilt when the skeleton, the options
  or the incoming rest translations change.
* `KiFiveLiveLink.uplugin`: runtime module `KiFiveLiveLink` + editor module `KiFiveLiveLinkEditor`,
  depends on the LiveLink plugin, `EnabledByDefault: true`, no `EngineVersion`.
* Pure C++17 core (`Private/Core/KiFiveWire.h/.cpp`, `KiFiveMath.h`, `KiFiveRetarget.h/.cpp`,
  `KiFiveSubjectRegistry.h/.cpp`, `KiFiveConnection.h/.cpp`, `KiFiveSkeleton.h/.cpp`) with no UE
  includes, no exceptions/RTTI, unit-tested with g++/clang (CMake or make, ASan + UBSan) against
  `protocol/testvectors/` and against reference numbers produced by the Python hub
  (`Tests/tools/make_hub_fixture.py`).
