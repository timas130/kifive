# Third-party notices

kifive itself has no licence file in this repository (`hub/pyproject.toml` declares `Proprietary`;
see the README). This file lists the third-party components that kifive uses, with their licences:

* what the Android app **bundles in its APK** (section 1);
* what `pip install` of the hub **downloads from PyPI** (section 2);
* the keypoint **models** that `kifive-hub models fetch` downloads, converts and serves to the
  phones, and their **training data** (section 3);
* third-party material **in this repository** (section 4).

The licences below were read on 2026-12-11 from the package metadata of the versions this
repository resolves: the Maven POMs and AARs in the Gradle cache for the Android app, the
`*.dist-info` metadata of the installed wheels for the hub, and the OpenMMLab repositories on
GitHub for the models. Newer versions may differ. This is a list, not legal advice: read the full
licence texts (named below) before you distribute an APK, a hub installation or converted models.

## 1. Android app (`android/`, bundled in the APK)

| Component | Version | Licence | Where the licence was read |
|---|---|---|---|
| Qualcomm QNN runtime `com.qualcomm.qti:qnn-runtime` (`libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV68Skel.so` ... `libQnnHtpV85Skel.so` and their stubs, `libQnnSystem.so`) | 2.53.0 | **Proprietary Qualcomm licence**: the POM names it *Qualcomm AI Hub Model License* (`https://softwarecenter.qualcomm.com/api/download/software/licenses/ai_model_hub/v1/LICENSE.pdf`); the `LICENSE.pdf` inside the AAR is titled *AI Stack License*. See below. | POM; `LICENSE.pdf` and `NOTICE.txt` in the AAR |
| ONNX Runtime QNN execution provider plugin `com.qualcomm.qti:onnxruntime-android-qnn` (`libonnxruntime_providers_qnn.so`) | 2.9.0 | MIT | POM |
| ONNX Runtime `com.microsoft.onnxruntime:onnxruntime-android` (`libonnxruntime.so`, `libonnxruntime4j_jni.so`, Java API) | 1.30.0 | MIT; its classes jar also carries `META-INF/LICENSE-1DS` (Apache-2.0), which ends up in the APK | POM; AAR |
| Jetpack Compose (`androidx.compose.*`: runtime, ui, foundation, animation, material-ripple, material3) | BOM 2026.12.00 (Compose 1.13.1, Material 3 1.5.0) | Apache-2.0 | POMs |
| AndroidX (`activity`, `annotation`, `arch.core`, `autofill`, `collection`, `concurrent`, `core`, `customview`, `emoji2`, `graphics`, `interpolator`, `lifecycle`, `navigationevent`, `profileinstaller`, `savedstate`, `startup`, `tracing`, `versionedparcelable`, `window`) | as resolved by the BOM and `activity-compose` 1.13.0 / `core-ktx` 1.19.1 | Apache-2.0 | POMs |
| Kotlin standard library `org.jetbrains.kotlin:kotlin-stdlib` | 2.5.0 | Apache-2.0 | POM |
| kotlinx-coroutines (`-core`, `-android`), kotlinx-serialization-core (transitive) | 1.11.0, 1.7.3 | Apache-2.0 | POMs |
| `org.jetbrains:annotations`, `org.jspecify:jspecify`, `com.google.guava:listenablefuture` | 23.0.0, 1.0.0, 1.0 | Apache-2.0 | POMs |

The full list is the `releaseRuntimeClasspath` of `:app`
(`./gradlew :app:dependencies --configuration releaseRuntimeClasspath`); every library in it other
than the three Qualcomm / Microsoft artifacts is Apache-2.0 according to its POM. The AndroidX
libraries put their licence texts into the APK (`META-INF/androidx/.../LICENSE.txt`).

**Qualcomm QNN runtime.** The *AI Stack License* in the AAR grants a non-exclusive, revocable
licence to use the software to develop your applications and to distribute it **only in object
code, as part of your application, not on its own**. It forbids reverse engineering and removing
proprietary notices, lists prohibited uses (among them real-time remote biometric identification
in public spaces for law enforcement, biometric categorisation by sensitive characteristics and
social scoring) and high-risk uses (among them biometric identification) that it advises against,
and contains export-control terms. The AAR also contains `NOTICE.txt` with the notices of
open-source components inside the QNN libraries (for example LLVM / libc++, protobuf, TensorFlow,
PyTorch, TVM, XNNPACK, pthreadpool, cpuinfo). The app's build copies both files from the AAR
into every APK, as `assets/licenses/qnn-runtime/LICENSE.pdf` and `NOTICE.txt` (task
`qnnRuntimeNotices` in `android/app/build.gradle.kts`; CI checks that they are there). CI
publishes the APK (run artifacts on every run, GitHub releases for tags): that distributes the
QNN libraries, always inside the app and never on their own.

Test-only dependencies of `:core` are not in the APK: JUnit 6 (EPL-2.0) and the desktop
`com.microsoft.onnxruntime:onnxruntime` 1.29.0 (MIT).

## 2. Hub (`hub/`, installed from PyPI by pip)

This repository contains none of these packages; `pip install -e ./hub` downloads them. Versions
are those installed in the hub's development environment (pip may resolve newer ones).

| Package | Version | Licence (wheel metadata) | Needed by |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | hub |
| scipy | 1.18.1 | BSD (`LICENSE.txt` also lists the bundled components) | hub |
| opencv-python-headless | 5.1.0.95 | packaging: MIT; the OpenCV library: Apache-2.0; the wheel also bundles third-party libraries under their own licences, among them FFmpeg (LGPL-2.1) and libvpx, see `cv2/LICENSE-3RD-PARTY.txt` | hub |
| aiohttp | 3.14.5 | Apache-2.0 AND MIT (vendored llhttp: MIT) | hub |
| aiohappyeyeballs, aiosignal, attrs, frozenlist, idna, multidict, propcache, yarl | 2.7.1, 1.4.0, 26.1.0, 1.8.0, 3.22, 7.2.1, 0.5.4, 1.25.1 | PSF-2.0, Apache-2.0, MIT, Apache-2.0, BSD-3-Clause, Apache-2.0, Apache-2.0, Apache-2.0 | aiohttp |
| onnx | 1.23.2 | Apache-2.0 | hub (`models fetch` / `quantize`) |
| protobuf, typing_extensions, ml_dtypes | 7.37.0, 4.16.0, 0.7.0 | BSD-3-Clause, PSF-2.0, Apache-2.0 | onnx |
| onnxruntime | 1.32.0 | MIT (ships `onnxruntime/ThirdPartyNotices.txt`) | hub (`models`, `virtual-phone`) |
| flatbuffers, packaging | 25.12.19, 26.4 | Apache-2.0, Apache-2.0 OR BSD-2-Clause | onnxruntime |
| threadpoolctl | 3.8.0 | BSD-3-Clause | hub |
| onnxruntime-qnn (extra `qnn`) | 2.9.0 | MIT for the execution provider; the wheel also contains Qualcomm's QNN libraries under `onnxruntime_qnn/Qualcomm_LICENSE.pdf` (the same *AI Stack License* as above) and `ThirdPartyNotices.txt` | `models quantize --htp-check` |
| coloredlogs, humanfriendly, sympy, mpmath (extra `qnn`) | 15.0.1, 10.1, 1.14.0, 1.3.0 | MIT, MIT, BSD, BSD | onnxruntime-qnn |
| pytest, pytest-asyncio, python-osc (extra `dev`) | 9.2.0, 1.5.0, 1.10.3 | MIT, Apache-2.0, public domain (Unlicense) | tests |
| iniconfig, pluggy, Pygments (extra `dev`) | 2.3.1, 1.7.0, 2.21.0 | MIT, MIT, BSD-2-Clause | pytest |

## 3. Models (downloaded by `kifive-hub models fetch`, served to the phones)

`kifive-hub models fetch` downloads mmdeploy "onnx_sdk" zips from `download.openmmlab.com` (URLs
and SHA-256 in `hub/kifive_hub/models.py`, SPEC 5.2), converts them (static shapes) into
`<data dir>/models/<id>/` and serves them to the phones; `kifive-hub models quantize` writes
quantized `-a16w8` variants. Nothing of this is in the repository.

| Model id | Model | Published by | Licence |
|---|---|---|---|
| `rtmw-m-256`, `rtmw-l-256`, `rtmw-l-384` | RTMW (RTMPose whole body, 133 keypoints) | OpenMMLab, MMPose project `rtmpose` | MMPose is released under Apache-2.0 (`github.com/open-mmlab/mmpose`, README: "This project is released under the Apache 2.0 license") |
| `rtmpose-m-halpe26` | RTMPose-m, Halpe-26 | OpenMMLab, MMPose | as above |
| person detector (`det.onnx` of every model) | YOLOX-tiny trained on Human-Art | OpenMMLab, MMPose (`projects/rtmpose/yolox/humanart`), YOLOX implementation from MMDetection (Apache-2.0) | as above |

The zips themselves carry no licence file (they hold `end2end.onnx`, `deploy.json`,
`pipeline.json`, `detail.json` and two demo images). The converted and quantized models are
modified versions of these files; if you distribute them, follow Apache-2.0 (licence text and a
notice that the files were changed).

**Training data have their own terms.** The model weights were trained on public datasets, as
listed in MMPose's `projects/rtmpose/README.md` and the training configs:

* RTMW ("Cocktail14"): AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18,
  COCO-WholeBody, UBody, Human-Art, WFLW, 300W, COFW, LaPa, InterHand2.6M.
* RTMPose-m Halpe-26 ("Body8" model; training config): COCO, AI Challenger, CrowdPose, MPII,
  sub-JHMDB, Halpe, PoseTrack18 (OCHuman for validation).
* YOLOX-tiny detector: Human-Art.

Some of these datasets are restricted to non-commercial use. Verified examples: COCO-WholeBody's
terms of use say it is "ONLY for research and non-commercial use" (its images fall under the
Flickr terms of use); LaPa is made available "for non-commercial purposes"; the InterHand2.6M
repository is licensed CC BY-NC 4.0. How such terms apply to models trained on the data is for
you to assess; the other datasets' terms were not reviewed here. **Check them, and OpenMMLab's
statements, before any commercial use of the models.**

## 4. Third-party material in this repository

| Path | What | Licence |
|---|---|---|
| `android/gradlew`, `android/gradlew.bat`, `android/gradle/wrapper/gradle-wrapper.jar` | Gradle wrapper | Apache-2.0 (file headers; `META-INF/LICENSE` in the jar) |
| `protocol/testvectors/pose2d/frame_320x240.i420`, `frame_320x240.nv21`, and the derived `input_rtmw_192x256.f32`, `simcc_x.f32`, `simcc_y.f32` | a downscaled, rotated copy of the skier in the demo image `output_onnxruntime.jpg` from the RTMW-m zip (see `protocol/testvectors/pose2d/README.md`), and model data computed from it | no licence is stated for the demo image in the zip; check before redistributing the repository |

Everything else (hub, Android app, Unreal plugin and its C++ core, dashboard, tests, tools) is
kifive's own code. The Unreal plugin builds against Unreal Engine and Epic's Live Link plugin,
which are governed by the Unreal Engine EULA and are not part of this repository. Tools the user
installs separately (Android Studio and SDK, Visual Studio, Python, the optional VRM4U plugin for
the VMC route, which is MIT-licensed) are not redistributed by kifive.
