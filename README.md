# kifive

kifive is a markerless motion-capture system built from three or more Snapdragon Android phones,
a Python hub on a PC and a Live Link plugin for Unreal Engine 5.5 or newer. It captures the
**body, the fingers and the face** of one actor and streams the result to Unreal in real time.

Each phone runs a 2D whole-body keypoint model (RTMW, 133 keypoints, or RTMPose Halpe-26) on its
Hexagon NPU and sends the keypoints with exact capture timestamps over Wi-Fi. The hub synchronises
the phone clocks, triangulates the keypoints in 3D, filters them, solves bone rotations for a
64-bone skeleton named like the UE5 Mannequin, computes ARKit face curves and sends everything to
Unreal (Live Link) and optionally to VRM tools (VMC protocol).

```
   PHONES (android/)             PC: HUB (hub/)                        UNREAL 5.5+ (unreal/)
+-----------------------+        +----------------------------+        +---------------------------+
| Camera2 720p @ 60 fps |  KFV1  | clock sync                 |  KFLL  | KiFiveLiveLink plugin     |
| YOLOX-tiny person box | -----> | buffers, interpolation     | -----> | Live Link source KiFive   |
| RTMW 2D keypoints     |  UDP   | triangulation, One Euro    |  UDP   | subjects: KiFive,         |
|   on the Hexagon NPU  |  39500 | rotation solve, foot IK    |  39600 |   KiFive_Face             |
|                       |        | ARKit face curves          |        | Live Link Pose node       |
| calibration / preview |  HTTP  | calibration wizard         |        | KiFive Humanoid Retarget  |
|   JPEGs, model files  | <----> | dashboard, recorder        |        +---------------------------+
|                       |  39580 |                            |  VMC   +---------------------------+
|                       | <----- | discovery beacon           | -----> | VRM tools (optional)      |
+-----------------------+  39501 +----------------------------+  39539 +---------------------------+
    x 3 or more                  dashboard: http://<pc>:39580/
```

## Components

| Path | What | Language / build |
|---|---|---|
| `android/` | Capture app `app.kifive.capture`: `:core` (pure JVM: protocol, image sampling, SimCC decode, tracker, timing) and `:app` (Camera2, ONNX Runtime 1.30 with the Qualcomm QNN HTP plugin EP, CPU/XNNPACK fallback, Compose UI). See `android/README.md`. | Kotlin 2.5, Gradle 9.9.4 wrapper, AGP 9.5.3 |
| `hub/` | Python package `kifive_hub` with the `kifive-hub` CLI: `run`, `sim`, `virtual-phone`, `replay`, `board`, `models`, `export-skeleton`, `calibrate`, `config`. Dashboard at `http://<pc>:39580/`. | Python >= 3.11 |
| `unreal/KiFiveLiveLink/` | UE 5.5+ plugin: Live Link source (runtime module), its "+ Source" panel (editor module), the *Add KiFive Live Link Source* Blueprint node and the *KiFive Humanoid Retarget Asset*. Its protocol and retarget math live in a pure C++17 core tested with CMake. See `unreal/KiFiveLiveLink/README.md`. | C++ (UBT), core: CMake |
| `protocol/testvectors/` | Golden packets shared by the Python, Kotlin and C++ tests (written straight from the SPEC by `generate.py`); `calib_slots.json`, the calibration upload slots, written by `generate_calib_slots.py` from the hub's Python reference phone; `pose2d/` fixtures for the phone pipeline. | |
| `docs/SPEC.md` | The master contract: packets, coordinate frames, timing, fusion, skeleton, calibration, plugin. | |
| `docs/SETUP.md` | Step-by-step guide for a real rig (phones, PC, router, Unreal). | |
| `docs/hub-interfaces.md`, `docs/research/` | Hub module seams; verified API research (ONNX Runtime QNN, Camera2 + calibration, Live Link, VMC, keypoint layouts). | |

## Requirements

* **Phones:** 3 or more Android 12+ (API 31+) phones with a Snapdragon SoC; 4 or more give better
  coverage. 2 phones work for a test (placed 60-120 degrees apart), with less robust tracking.
  Snapdragon 8 Gen 1 or newer run the default fp32 model on the NPU; Snapdragon 888 /
  778G (HTP v68) and 7 Gen 4 need the quantized variant (`kifive-hub models quantize`). Other
  phones fall back to the CPU, which is much slower. Keep the phones charging with battery saver
  off during capture (Android throttles a phone in battery saver).
* **PC:** Windows (usually the PC that runs Unreal), Linux or macOS with Python 3.11 or newer
  (3.12 or 3.13 recommended), on the same network as the phones.
* **Unreal Engine 5.5 or newer** with a C++ toolchain to build the plugin (Visual Studio 2022 on
  Windows). Without a C++ toolchain, the hub's VMC output can drive a VRM avatar through the
  third-party VRM4U plugin, which its GitHub releases offer prebuilt per engine version: body and
  fingers plus VRM 0 expressions or perfect-sync face curves, without Live Link
  (`docs/SETUP.md`, section 11).
* **Network:** a dedicated 5 GHz or 6 GHz Wi-Fi router; no internet connection is needed once the
  models are downloaded.

## Quick start without hardware (simulator)

The simulator plays three phones watching a synthetic actor (walking, waving, finger curls,
talking) and speaks the real phone protocol, so the whole hub, the dashboard and the Unreal
plugin can be tried without phones.

```bash
git clone <this repository> kifive && cd kifive
python -m venv .venv
. .venv/bin/activate                      # Windows: .venv\Scripts\activate
pip install -e "./hub[dev]"

kifive-hub --data-dir sim-data run --mode track   # terminal 1: the hub; open the dashboard URL it prints
kifive-hub sim --install-gt                       # terminal 2: 3 simulated phones, already calibrated
```

Open `http://localhost:39580/`: the Phones table shows *Sim A/B/C* in `track`, the 3D view shows
the actor and the face-curve bars move. The hub streams Live Link to `127.0.0.1:39600`; in
Unreal, add the KiFive source (see `docs/SETUP.md`, section 10) to see the `KiFive` and
`KiFive_Face` subjects. Without `--mode track` the phones start in `idle`; click **Track** in the
dashboard header. To try the calibration wizard instead, run `kifive-hub sim` without
`--install-gt` and follow the *Calibration* card (the simulated phones show a rendered board).

`--install-gt` sends the simulator's true calibration to the running hub, which uses it until it
restarts; the hub's `calibration.json` is not changed (*Revert* in the dashboard goes back to it).
`--save-gt` also saves it as `calibration.json` (the previous file goes to `calibration_backups/`).
`--data-dir sim-data` gives the simulated session its own data directory, so dashboard settings,
recordings and anything saved stay out of a real rig's `~/.kifive`; leave it out to use the
default. The dashboard (and the hub log) warns that the model `rtmw-m-256` is not in the hub's
model store: real phones download their model from the hub, the simulated phones need none.

Other things to try (they use the default data directory; put `--data-dir sim-data` right after
`kifive-hub` to work in the simulator's):

```bash
kifive-hub run --mode track --record take1   # record the raw phone data to <data dir>/recordings/take1.kfrec
kifive-hub replay take1.kfrec --info         # what a recording contains
kifive-hub replay take1.kfrec --livelink 127.0.0.1:39600   # replay into Unreal
python hub/tools/replay_benchmark.py ~/.kifive/recordings/take1.kfrec --defaults   # gray bones, jitter, delay of a take
kifive-hub models fetch                      # download + convert the default model (rtmw-m-256)
kifive-hub virtual-phone video.mp4 --loop    # a video file (or webcam index) as a phone; needs the model
kifive-hub export-skeleton                   # KiFive.glb for Unreal's IK Retargeter workflow
kifive-hub board                             # printable ChArUco board (A1 PNG + PDF)
kifive-hub config                            # effective configuration
```

The hub keeps its data (hub.toml, calibration, models, recordings) in `~/.kifive`
(`--data-dir` or `$KIFIVE_DATA_DIR` to change it); `hub/hub.example.toml` lists every setting.

## Real setup

See **[docs/SETUP.md](docs/SETUP.md)**: choosing and mounting the phones, the router and the
firewall, installing the hub on Windows, the models (and switching them), building and installing
the Android app (and checking each phone's speed), printing the board, the calibration wizard
(and restoring an earlier calibration), tracking, diagnosing a take, Unreal (Mannequin, MetaHuman,
face curves), VMC, and troubleshooting.

## Tests

Each block starts in the repository root.

```bash
# Hub (Python >= 3.11). The model tests need the mmpose zips, the HTP checks the QNN wheel;
# without them those tests are skipped.
cd hub
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
#   KIFIVE_MODEL_CACHE=<dir with the mmpose zips> enables the model tests
#   (KIFIVE_TEST_DOWNLOAD=1 downloads them; KIFIVE_TEST_LARGE_MODELS=1 adds the RTMW-l models);
#   .venv/bin/pip install -e ".[qnn]" enables the HTP compile checks of the quantizer.
```

```bash
# Android (JDK 17+, Android SDK platform 37.2 + build-tools 37.0.0 via ANDROID_HOME or local.properties)
cd android
./gradlew :core:test :app:assembleRelease   # add --offline when all dependencies are cached
./gradlew :app:lintDebug
# app-release.apk (R8-optimized) and app-debug.apk (:app:assembleDebug, no R8) are both
# profileable, not debuggable (debuggable builds run several times slower), and both are signed
# with the committed public key (android/signing/README.md).
# For a debugger or `adb shell run-as`: ./gradlew -Pkifive.debuggable=true :app:assembleDebug
```

```bash
# Unreal plugin core (no Unreal needed; g++ or clang, AddressSanitizer + UBSan by default)
cmake -S unreal/KiFiveLiveLink/Tests -B build/kifive-ue-tests -DCMAKE_CXX_COMPILER=g++
cmake --build build/kifive-ue-tests -j4
ctest --test-dir build/kifive-ue-tests --output-on-failure
# or: make -C unreal/KiFiveLiveLink/Tests test
```

## Project status

Verified automatically (GitHub Actions CI, `.github/workflows/ci.yml`, on every push to `main`):

* **Hub:** the full pytest suite on Linux (Python 3.11, 3.13, 3.14), Windows (3.11, 3.14) and
  macOS (3.14). Integration tests run the real `kifive-hub sim` over UDP and HTTP: 3 phones,
  sub-centimetre body error against ground truth, 60 Hz fusion with a ~3 ms engine step, the
  calibration wizard through the HTTP API on rendered ChArUco images, recording and replay.
* **Calibration:** synthetic rendered board views (OpenCV 4.14 and 5.1), offline calibration from
  JPEG folders, printed-board PDF/PNG geometry.
* **Models:** `kifive-hub models fetch` (conversion to static shapes, verified against the
  original models); the a16w8 quantizer was additionally compiled for HTP v68 and v73 with the x86
  QNN tools and run in the QNN HTP host emulation (not part of CI).
* **Android:** `:core` unit tests on the JVM (golden packets, bit-exact pose2d fixtures, the real
  RTMW + YOLOX models through desktop ONNX Runtime); `:app` builds and passes lint. Every run
  publishes the app as `kifive-capture-<version>.apk` (release build, R8) and
  `kifive-capture-<version>-debug.apk` (no R8), checked to be signed with the public kifive key
  and not debuggable, and the R8 build to keep every ONNX Runtime class and member that its
  native code looks up by name; a tag `v1.2.3` also creates a GitHub release with both APKs. The
  R8 build has not run on a phone yet.
* **Unreal:** the pure C++ core (KFLL decoding against golden vectors and hub-produced fixtures,
  fuzzing, retarget math incl. the UE5 Mannequin reference pose) with GCC and Clang (sanitizers),
  Apple Clang and MSVC.

Run on real hardware so far: one short 2-phone test (Snapdragon 8 Elite and 8 Elite Gen 5, pose
model on the NPU): discovery, clock sync, calibration and tracking worked over Wi-Fi, but the
phones processed only 7-17 frames/s with periodic stalls, which made the pose flicker. The fixes
for that (asynchronous person detector, non-debuggable APK, hub tolerance for slow or irregular
phones) are tested against that recording and in simulation, not yet on the phones.

Not run yet:

* The Android app at full speed on a phone (target: near the camera rate; the phone's timing line
  shows it), the a16w8 fallback on a v68 phone, long takes (thermal behaviour).
* The hub on a Windows PC with real phones (60 Hz tick pacing, firewall).
* The Unreal plugin: it has not been compiled with Unreal Build Tool or run in the editor;
  `KiFive.glb` has not been imported into Unreal; MetaHuman / ARKit face setups and VMC
  receivers are untested.

## License

There is no LICENSE file in this repository (`hub/pyproject.toml` declares `Proprietary`).
**[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** lists the third-party components that the
Android app bundles and that the hub installs or downloads (libraries, the Qualcomm QNN runtime,
the OpenMMLab models and their training data), with their licences.
