# kifive capture (Android)

The phone side of kifive: Camera2 frames -> person detector + RTMW whole-body keypoints on the
Snapdragon Hexagon NPU (ONNX Runtime + Qualcomm QNN plugin EP) -> `FRAME` packets over UDP to the
hub, plus clock sync, discovery, JPEG uploads for calibration/preview and a Compose UI.
The contract is `docs/SPEC.md` (sections 2, 3, 4, 5); the phone pipeline mirrors the hub's
Python reference `hub/kifive_hub/pose2d.py` and is pinned by `protocol/testvectors/pose2d/`.

```
android/
  settings.gradle.kts, build.gradle.kts, gradle.properties, gradlew(.bat), gradle/wrapper/
  core/   pure Kotlin/JVM (no Android): everything that can be tested on a desktop JVM
    src/main/kotlin/app/kifive/capture/core/
      protocol/Kfv1.kt        KFV1 codec, all message types, floor(v+0.5) quantisation, DeviceId
      protocol/Kfll.kt        KFLL codec (only so every golden vector is checked here too)
      sync/PongBuilder.kt     allocation-free SYNC_PONG builder (recv/send stamps)
      sync/SensorClock.kt     sensor timestamps -> elapsedRealtime (UNKNOWN/uptime source conversion)
      sync/HubTimeEstimator.kt  hub clock from SYNC_PINGs (min one-way offset over 64 pings)
      sync/CalibSlotPicker.kt   synchronised calibration uploads on the hub-time slot grid
      net/HubRouting.kt       which local network carries hub traffic; auto-connect / follow the hub
      net/UploadRequest.kt    JPEG upload headers (X-KF-*, X-KF-Slot) and error text
      net/UploadBackoff.kt    backoff of calibration / preview uploads the hub keeps refusing
      json/Json.kt            minimal JSON parser/writer (sorted keys, Python float repr)
      messages/Messages.kt    HELLO/STATUS, CONFIG, COMMAND, BEACON models, host[:port]
      layout/Layouts.kt       COCO-WholeBody-133 / Halpe-26 (identical to hub layouts.py)
      geometry/Geometry.kt    mmpose get_warp_matrix (rot = -theta), crop scale, letterbox, IoU, PersonBox
      image/YuvPlanes.kt      YUV_420_888 planes (row/pixel strides, I420/NV12/NV21)
      image/YuvFrame.kt       bulk heap copy of the planes (sampled by the pipeline, the detector thread, uploads)
      image/AffineSampler.kt  bilinear affine YUV -> normalised NCHW (BT.601 full range), border value;
                              reference (planes) and array (YuvFrame) samplers, bit-identical
      image/Nv21.kt           strided planes / frame copy -> NV21 for YuvImage, box downscale for previews
      pose/SimCC.kt           SimCC decode with parabolic sub-bin refinement
      pose/Detections.kt      YOLOX end2end decode + box choice, keypoint tracker
      pose/Pipeline.kt        TopDownPipeline (SPEC 4.7 steps 2-6) behind the ModelRunner interface;
                              synchronous detector (reference) or asynchronous on an executor (phone)
      pose/FrameFactory.kt    pipeline result + capture metadata -> FRAME
      pose/ModelMeta.kt       meta.json (SPEC 5.2), quantized variant ids
      pose/ModelVariants.kt   SoC -> HTP arch / fp16 table, a16w8 variant choice and NPU fallback
      pose/FrameSchedule.kt   per-mode model / FRAME rules, empty-scene detector rate, thermal backoff
      stats/RollingStats.kt   medians / percentiles of recent stage times for STATUS and the UI
      camera/CameraMath.kt    Camera2 intrinsics -> OpenCV, stream rect / tap-to-focus region,
                              upright rotation from gravity, display mapping
      camera/CameraSession.kt focus / exposure locks that survive session rebuilds, reopen backoff
      camera/FrameIntervalEstimator.kt  real frame period from consecutive sensor timestamps
    src/test/kotlin/...       JUnit 6 tests (golden vectors, pose2d fixtures, optional real model)
  app/    the Android app (package app.kifive.capture)
    src/main/kotlin/app/kifive/capture/
      KiFiveApp.kt, MainActivity.kt, AppSettings.kt, CaptureController.kt (orchestrator)
      camera/CameraController.kt   Camera2: camera choice, 60/30 fps, locks, preview, per-frame metadata
      camera/FrameMetaCache.kt     exposure / rolling-shutter skew by SENSOR_TIMESTAMP
      inference/OrtSessions.kt     QNN HTP plugin EP + EP-context cache, CPU/XNNPACK fallback
      inference/OrtModelRunner.kt  ModelRunner on ORT (pinned outputs, direct buffers)
      inference/SocInfo.kt         Build.SOC_* -> HTP facts (no fp16 on the HTP needs a16w8 models)
      models/ModelStore.kt         hub downloads (sha256), adb-pushed models, variant choice
      net/HubLink.kt               the one UDP socket, ping answers on the receive thread
      net/HubNetwork.kt            binds hub traffic to the hub's Wi-Fi/Ethernet network, low-latency Wi-Fi lock
      net/Discovery.kt             BEACON listener on 39501 with a MulticastLock
      net/JpegUploader.kt          NV21 + YuvImage JPEG + HTTP POST with X-KF-* headers (upload thread)
      processing/FrameProcessor.kt processing thread (latest-frame mailbox, never blocks the camera),
                                   detector thread, per-stage timing
      system/DeviceSensors.kt      gravity -> upright rotation, battery / battery saver / thermal
      ui/*.kt                      Compose: preview + overlay, status, controls, settings
```

## Build and test

Requirements: JDK 17+ (21 works), Android SDK with `platforms;android-37.2` and
`build-tools;37.0.0`. Point Gradle at the SDK with `ANDROID_HOME` or `local.properties`
(`sdk.dir=/path/to/sdk`, not committed). The wrapper downloads Gradle 9.9.4.

```bash
cd android
export ANDROID_HOME=/opt/android-sdk
./gradlew :core:test :app:assembleRelease    # unit tests + release APK
./gradlew :app:assembleDebug                 # the same app without R8
./gradlew :app:lintDebug                     # Android lint (~40 s)
```

| Build | APK | |
|---|---|---|
| release | `app/build/outputs/apk/release/app-release.apk` (~95 MB) | R8 shrinks and optimizes the code (25 MB of dex down to 2.5 MB), without renaming anything (`-dontobfuscate`); ONNX Runtime and the QNN plugin are kept whole (`proguard-rules.pro`). `-Pkifive.minify=false` builds it without R8. R8 changes line numbers: retrace a stack trace with `app/build/outputs/mapping/release/mapping.txt` (CI: `kifive-capture-<version>-mapping.txt.gz`). |
| debug | `app/build/outputs/apk/debug/app-debug.apk` (~120 MB) | No R8. |

Most of the size is native code: the QNN runtime ships HTP skel libraries for v68...v85 and the
92 MB on-device graph compiler `libQnnHtpPrepare.so`. Both APKs carry Qualcomm's licence and
notices for it in `assets/licenses/qnn-runtime/` (copied from the AAR by the `qnnRuntimeNotices`
task; THIRD_PARTY_NOTICES.md).

Neither APK is **debuggable** (both are `profileable`): ART turns off most compiler
optimizations in debuggable apps, which makes the per-frame Kotlin work (YUV crop sampling,
detector letterbox) several times slower and cost the first two-phone test most of its frame
rate. For a debugger or `adb shell run-as`, build a debuggable APK with
`./gradlew -Pkifive.debuggable=true :app:assembleDebug`; the status panel then warns, and STATUS
reports `"debuggable": true`.

**Signing and versions.** Both build types are signed with one committed, public key
(`signing/README.md`), so any kifive APK, from CI or from any computer, installs over any other.
`versionCode` is 1 unless `-Pkifive.versionCode=N` is given; CI passes its run number, so a newer
CI APK installs over an older one, and a self-built APK (1) does not install over a CI APK
(uninstall first). `versionName` is `baseVersionName` from `app/build.gradle.kts`;
`-Pkifive.versionName=X` replaces it and `-Pkifive.versionSuffix=S` appends to it (CI:
`-ci.<run>+<commit>`, and the tag's version for a tag `v*`). The phone shows it in Settings and
sends it in STATUS (`app_version`; the dashboard shows it under each phone).

**CI** (`.github/workflows/ci.yml`, job *Android app*) runs the unit tests with the real models,
builds both APKs and lint, checks each APK with `.github/scripts/check_apk.sh` (signed with the
public key, the run's versionCode, not debuggable, licence files present), checks with
`.github/scripts/check_r8_keep.py` that R8 kept every ONNX Runtime class and member of the
debug APK, and uploads `kifive-capture-<version>.apk`, `kifive-capture-<version>-debug.apk` and
the R8 mapping as run artifacts (kept 90 days). A pushed tag `v1.2.3` builds version `1.2.3` and,
when every job passes, publishes a GitHub release with all three (job *GitHub release*; a tag
with a `-`, such as `v1.3.0-beta.1`, makes a pre-release). Set `baseVersionName` to the tag's
version first, so later CI builds are labelled after it:

```bash
git tag v0.1.0 && git push origin v0.1.0
```

**Windows** (PowerShell): `gradlew.bat` needs `JAVA_HOME`; Android Studio's bundled JBR works.
`adb` is in `<sdk>\platform-tools` (Android Studio's SDK is in `%LOCALAPPDATA%\Android\Sdk`),
which is not on `PATH`:

```powershell
cd C:\kifive\android
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:Path += ";$env:ANDROID_HOME\platform-tools"
.\gradlew.bat :core:test :app:assembleDebug
```

Running the `app` configuration from Android Studio needs none of this.

**Real-model test** (optional): runs RTMW (+ YOLOX) through desktop ONNX Runtime on the fixture
frame and compares with the fixture keypoints (< 1 px; in practice ~1e-4 px), synchronously and
with the detector on its own thread:

```bash
KIFIVE_MODEL_DIR=/path/to/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122 \
KIFIVE_DET_MODEL=/path/to/yolox_tiny_.../end2end.onnx \
./gradlew :core:test --rerun
```

`KIFIVE_MODEL_DIR` may be a hub model directory (`meta.json`, `pose.onnx`, `det.onnx`) or an
extracted mmdeploy `onnx_sdk` zip (`end2end.onnx`). Without `KIFIVE_DET_MODEL` the fixture's
detector output is used.

**Desktop timings** (optional, print only): `KIFIVE_BENCH=1 [KIFIVE_DET_MODEL=...] ./gradlew
:core:test --tests '*PerfBenchmarkTest*' --rerun` times the frame copy, pose crop, detector
letterbox, NV21 repack and SimCC decode on a 1280x720 frame and the YOLOX detector on desktop ORT
at 1/2/4 threads; `KIFIVE_BENCH=xint` runs the JVM interpreted (-Xint), a rough stand-in for a
debuggable build. On a 2.3 GHz Xeon: crop 0.8 ms (old ByteBuffer sampler 1.7 ms; interpreted
17 ms vs 114 ms), letterbox 3.0 ms (5.3; interpreted 47 vs 265), YOLOX-tiny 50 / 36 / 28 ms.

## Install and first run

```bash
adb install -r app/build/outputs/apk/release/app-release.apk   # or a kifive-capture-*.apk from CI
adb logcat -s kifive kifive.camera kifive.ort kifive.models kifive.udp kifive.proc onnxruntime
```

If Android refuses the update with `INSTALL_FAILED_UPDATE_INCOMPATIBLE`, the installed app was
built before the public key: uninstall it once. That resets the phone's settings and its
`device_id`, so the hub needs it calibrated again (`signing/README.md`). With
`INSTALL_FAILED_VERSION_DOWNGRADE` the APK has a lower versionCode than the installed one: build
it with `-Pkifive.versionCode=1000000` instead of uninstalling.

1. Allow the camera. The screen stays on; the camera runs while the app is in the foreground.
2. Start the hub on the PC (same Wi-Fi). The phone listens for its beacon (UDP 39501) and
   connects automatically to the hub it used last (or to the only hub it sees). **Connect**
   also lists discovered hubs and accepts a manual `host[:port]` (UDP port, default 39500).
   When the hub has been silent for 5 s the phone looks for it again: it follows the hub's
   beacon (same `hub_id`) to a new address (new DHCP lease, PC moved from Wi-Fi to Ethernet)
   and re-resolves a manually entered host name.
3. The phone sends HELLO every second until the hub answers with CONFIG, then STATUS every
   second. The hub decides the mode (`idle` / `track` / `calibrate` / `preview`), camera size and
   model. FRAME packets are sent in `track` mode, and in `preview` mode while the model runs
   (Settings: *Run the model outside track mode*, on by default), so the hub's previews show
   keypoints. In `idle` the model only runs while the preview is on the phone's screen.
4. Mount the phone, then **Lock focus** (or tap the preview where the actor will be; the app
   focuses once and locks `LENS_FOCUS_DISTANCE`; the value is remembered and re-applied on every
   start, so calibration stays valid; locks and unlocks also survive camera session rebuilds,
   and opening Settings does not restart the camera). Exposure converges and locks automatically; if the
   converged exposure is longer than 1/250 s it becomes a manual 1/250 s exposure with higher ISO
   (needs the MANUAL_SENSOR capability). Re-lock after changing the lighting.
5. **Screen off** blacks the screen at minimum backlight (less heat); tap to wake.
6. The `identify` command from the dashboard flashes the screen (and the torch) for 2 s.

Upright rotation: by default the app quantises the gravity direction to 90° steps (with
hysteresis), so a phone on its side gives crops in which the actor stands upright. Settings
offer continuous angles or a fixed 0/90/180/270.

Timing: every capture time sent to the hub (FRAME `capture_ts_ns`, `X-KF-Timestamp`) is on the
`SystemClock.elapsedRealtimeNanos()` clock of the SYNC_PONGs. Cameras that report
`SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN` stamp frames on the uptime clock, which stops in deep
sleep; the app adds `elapsedRealtimeNanos() - nanoTime()` (re-measured every second) and sets
FRAME flag bit3 `TS_CONVERTED` (bit1 `TS_REALTIME` stays 0). A HAL that reports UNKNOWN but
stamps on the realtime clock is recognised (its stamps are later than the current uptime) and
left unchanged.

Calibration uploads: in `calibrate` mode each phone uploads at most one JPEG per hub-time slot
`k = floor(hub_time / calib_interval + 0.5)` (hub time estimated from the SYNC_PINGs), the
frame closest to the slot (within half a frame period), with header `X-KF-Slot: k`, so all
phones sample the board at the same instant. The frame period is measured (median of the last
15 intervals between capture results' `SENSOR_TIMESTAMP`s, clamped to 1/240...1/5 s; the
configured fps until 5 intervals are in), so a camera that auto exposure slows down in low light
still gets a frame into every slot. A slot is skipped while the previous upload is still
running. Before the first ping arrives a free-running timer is used (no `X-KF-Slot`).

A refused upload (e.g. HTTP 409 "phone clock not synchronised yet" or "capture timestamps do not
match the hub clock") is dropped, never retried, and shown in the status panel (`upload: HTTP
409: ...`). After 3 failed calibration / preview uploads in a row the phone backs off: the next
attempt waits 2 s after the last failure, then 4, 8 and at most 10 s (the status panel shows
`uploads backing off: N failed in a row, ...`). A successful upload, a mode change or another
hub ends the backoff. Snapshots are always sent.

Network: while a hub is targeted, the app binds its traffic to the Wi-Fi (or Ethernet) network
the hub is on (a studio router without internet otherwise loses to mobile data, which Android
keeps as the default network) and holds a `WIFI_MODE_FULL_LOW_LATENCY` Wi-Fi lock (no power-save
delay on the hub's pings).

Camera errors: when the camera is disconnected or fails (camera service restart, another app
taking it) while the app is in the foreground, it is reopened after 1, 2, 5, then every 10 s,
and as soon as Android reports it available again.

## Models

The phone needs a model directory with `meta.json` (SPEC 5.2), `pose.onnx` and `det.onnx`
(static shapes, as written by `kifive-hub models fetch`).

* **From the hub** (normal case): when a model is requested (CONFIG `model_id` or Settings) and
  not on the phone, it is downloaded from `GET {http_base}/models/index.json` and
  `/models/<id>/<file>` into `filesDir/models/<id>/`, sha256-checked while streaming.
* **With adb**: push a hub model directory from the hub's data dir (`~/.kifive` by default,
  `%USERPROFILE%\.kifive` on Windows, or `--data-dir` / `KIFIVE_DATA_DIR`); the directory name
  is not important, `meta.json` is:
  ```bash
  adb push ~/.kifive/models/rtmw-m-256 /sdcard/Android/data/app.kifive.capture/files/models/
  ```
  ```powershell
  adb push "$env:USERPROFILE\.kifive\models\rtmw-m-256" /sdcard/Android/data/app.kifive.capture/files/models/
  ```
  The files are sha256-verified once against `meta.json` before the first load.
* **Quantized variants**: SoCs without fp16 on the HTP (Snapdragon 888 / 778G = HTP v68, and the
  Snapdragon 7 Gen 4) cannot compile fp32 graphs. Make the a16w8 variant on the hub
  (`kifive-hub models quantize rtmw-m-256` -> `rtmw-m-256-a16w8`); with "Quantized variant: Auto"
  the phone picks `<id>-a16w8` directly on the SoCs it knows (local or on the hub), and on any
  other SoC retries with it when the fp32 model fails to compile for the NPU, keeping whichever
  runs on the NPU (the status shows why). "Always" uses it everywhere (smaller and slightly
  faster; ~0.2 px median difference in the model crop according to the hub's quantizer).

Backends (Settings): **Auto** = QNN HTP, falling back to CPU (XNNPACK) with the reason shown in
the status panel; **QNN HTP** = no fallback (an error is shown instead); **CPU**. The detector
always runs on the CPU (XNNPACK, 2 threads) **on its own thread** ("kf-detect"), so it never
delays a frame: the processing thread copies the frame (a bulk copy, < 1 ms) and goes on with
the tracker box; a later frame uses the result (with nobody tracked its box, from the frame the
detector ran on; while tracking it replaces the tracked box when they disagree, IoU < 0.5). It
runs when nobody is tracked and every *detector interval* frames (default 30, once the previous
run finished); otherwise the person box is tracked from the previous keypoints. When the
tracker loses the person, the pose model keeps running on the last box ("hold", at most 300 ms)
until a detector result decides. While nobody is in view it runs at most every 100 ms in `track`
mode and every 250 ms in the other modes (frames in between are sent as "no person").

The status panel shows the per-stage timing (medians over ~2 s): `frame` = processing-thread
time per frame, `copy` (camera planes -> heap), `crop` (pose input sampling), `pose` (ORT
`session.run`), `dec` (SimCC decode); the capture-time `interval` between processed frames
(p50/p90/max, orange when the max exceeds 100 ms); the detector time (`input` = letterbox,
`run` = ORT) and runs per second. STATUS sends the same numbers (`stats.frame_ms`, `copy_ms`,
`sample_ms`, `pose_ms`, `decode_ms`, `det_ms`, `det_input_ms`, `det_run_ms`, `det_per_s`,
`interval_p50_ms` / `_p90_ms` / `_max_ms`, `camera_fps`) plus `power_save` (battery saver),
`sustained_perf`, `debuggable`, `thermal_headroom` and `model.detail`. Warnings: debuggable
build, battery saver, battery <= 15 % and not charging. Settings -> *Sustained performance mode*
(only where the device supports it) requests steady, lower clocks.

## Troubleshooting QNN

Watch `adb logcat -s kifive.ort onnxruntime`. The status line shows `[qnn-htp]` or `[cpu]`, the
session detail (Settings -> Model) and any fallback reason.

* *"not a Qualcomm SoC" / "no QNN NPU device found"*: the QNN plugin only claims Snapdragon NPUs
  (`Build.SOC_MANUFACTURER == "QTI"`; an empty / unknown `ro.soc.manufacturer` still tries the
  plugin's NPU enumeration). Other phones use the CPU.
* *"Failed to finalize QNN graph ... QNN_COMMON_ERROR_MEM_ALLOC"* on SM8350/SM7325: fp32 model on
  HTP v68; with "Quantized variant: Auto" the app retries with the a16w8 variant if the hub (or
  the phone) has it (see above).
* *"User disabled CPU EP fallback but not all nodes are supported by QNN-EP"*: the model has
  dynamic shapes or unsupported ops; serve models made by `kifive-hub models fetch` (static batch).
* Skel / FastRPC errors (messages mentioning `libQnnHtpV**Skel.so` or the DSP transport): the native
  libraries must be extracted (`useLegacyPackaging = true` -> `extractNativeLibs=true`, already set);
  the app passes the absolute `backend_path` and prepends `nativeLibraryDir` to
  `ADSP_LIBRARY_PATH`; the manifest declares `<uses-native-library libcdsprpc.so>`. Check
  `adb shell ls /data/app/*/app.kifive.capture*/lib/arm64` lists `libQnnHtpV75Skel.so` etc.
* First start with QNN compiles the graph on the NPU (can take tens of seconds; the UI says
  "creating session") and stores an EP-context model in `files/qnn_ctx/` keyed by model sha256,
  SoC, QNN and ORT versions; later starts only load it (much faster). To force a recompile:
  `adb shell run-as app.kifive.capture rm -r files/qnn_ctx` (needs a debuggable build, see
  "Build and test"), or reinstall the app after `adb uninstall app.kifive.capture`.
* Slow frames: compare the status panel's `pose` with the NPU's few ms (RTMW-m on 8 Gen 3 / 8
  Elite: expect ~2-6 ms). A large `crop` / `copy` / `dec` means slow CPU code (debuggable build,
  battery saver, throttling); a large `pose` with `[qnn-htp]` means a slow NPU path (try the
  *Performance mode* `burst`; `htp_performance_mode` is applied per thread on the first run).
  `interval max` near 2 x the frame period is normal (a dropped camera frame).
* NaNs / garbage keypoints on 8 Elite (v79+): try the a16w8 model (fp16 overflow).
* Thermal throttling (status shows `thermal moderate/SEVERE`): from `moderate` on the app
  slows the empty-scene detector 4x and runs the model at most ~15 fps outside `track` mode,
  and shows a warning. Use the screen-off mode, a fan, `sustained_high_performance` (default) or
  `balanced` performance mode, 30 fps, or a larger detector interval.
* An `OrtException` during inference (e.g. HTP subsystem restart) drops the session and reloads
  the model automatically.

## Notes / limitations

* Everything in `:core` is tested on the desktop JVM; the Android parts (Camera2, ORT on the
  device, QNN, UDP/HTTP, Compose) compile, pass lint, and follow the verified API research,
  but have not been run on a phone in this repository's CI.
* Keypoints are in the raw sensor orientation of the ImageReader frames (SPEC 2.1); calibration
  JPEGs come from the same frames.
* The preview assumes Camera2's TextureView transform rotates the stream into the device's
  natural orientation (standard behaviour); the overlay uses the same mapping, so a device that
  behaves differently shows a rotated preview but correct FRAME data.
