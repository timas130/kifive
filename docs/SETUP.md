# kifive setup guide

This guide takes you from a box of phones to an animated character in Unreal Engine. It assumes
3 or more Snapdragon Android phones, a Windows PC with Unreal Engine 5.5 or newer (the hub runs on
the same PC), and a Wi-Fi router. Linux and macOS notes are given where the steps differ.

Contents:
1. [Hardware](#1-hardware)
2. [Network](#2-network)
3. [Install the hub](#3-install-the-hub)
4. [Models](#4-models)
5. [The Android app](#5-the-android-app)
6. [Mount and connect the phones](#6-mount-and-connect-the-phones)
7. [Print the calibration board](#7-print-the-calibration-board)
8. [Calibrate](#8-calibrate)
9. [Track, record, replay](#9-track-record-replay)
10. [Unreal Engine](#10-unreal-engine)
11. [VMC output for VRM tools](#11-vmc-output-for-vrm-tools)
12. [Troubleshooting](#12-troubleshooting)

The technical contract behind every step is `docs/SPEC.md`.

## 1. Hardware

### Phones

* **3 phones minimum, 4 or more is better.** With 3 phones a joint that one phone cannot see
  (occluded by the body) is triangulated from the remaining two, and left/right mix-ups can only be
  repaired with 3 or more phones seeing the person. Every extra phone makes the pose steadier.
  **2 phones work** for a first test: a joint that one of them loses (occlusion, a late frame) is
  carried on the other phone's view for at most 0.5 s with its depth frozen, then its bones turn
  gray in the dashboard. Place 2 phones 60 to 120 degrees apart (see *Mounts*).
* **Snapdragon SoC, Android 12 or newer.** The keypoint model runs on the Hexagon NPU through
  Qualcomm's QNN backend:

  | SoC (examples) | NPU (HTP) | Model to serve |
  |---|---|---|
  | Snapdragon 8 Gen 1 / 8+ Gen 1 | v69 | `rtmw-m-256` (fp32 runs as fp16 on the NPU) |
  | Snapdragon 8 Gen 2, 8s Gen 3, 7+ Gen 3 | v73 | `rtmw-m-256` |
  | Snapdragon 8 Gen 3 | v75 | `rtmw-m-256` (or `rtmw-l-*` for more detail) |
  | Snapdragon 8 Elite and newer | v79+ | `rtmw-m-256` (or `rtmw-l-*`) |
  | Snapdragon 888, 778G (v68), 7 Gen 4 | no fp16 on the NPU | also make the quantized variant: `kifive-hub models quantize rtmw-m-256` (section 4) |

  The app picks the quantized `-a16w8` variant by itself on the SoCs that need it, as long as the
  hub has it. Non-Snapdragon phones (or a failed NPU setup) fall back to the CPU, which is several
  times slower.
* The phones do not need to be the same model. The hub sends every phone its camera settings
  (default 1280x720 at 60 fps, per-phone overrides possible); prefer phones whose main camera
  does 60 fps at that size.

### Mounts

* One tripod, light stand or wall/ceiling mount per phone, with a phone clamp that does **not
  move once tightened**. Every millimetre a phone moves after calibration shows up as error;
  a moved phone must be re-calibrated (section 8.7).
* Place **3 phones about 120 degrees apart** around the capture area (4 phones: about 90 degrees
  apart, e.g. at the corners), **2.5 to 3.5 m from the centre**, **above head height (about
  2.0 to 2.4 m)** and **angled down** so that the actor's whole body, from the feet to above the
  raised hands, is in view everywhere in the capture area. The simulator uses 3 m and 2.3 m, aimed
  at 1 m above the centre.
* **2 phones: 60 to 120 degrees apart** around the actor (90 degrees is best), not side by side.
  Two phones only about 30 degrees (1 m) apart see the actor from almost the same direction and
  measure depth poorly.
* Portrait orientation fits a standing person better (more pixels along the body); landscape covers
  a wider area. The app detects the orientation from gravity (`upright rotation`), so either works.
* Use the main (1x) back camera. Do not zoom.
* Make sure at least one phone sees the actor's face from the front: the face curves are weighted
  by how frontal each phone's view is.

### Light

* Bright, even, **flicker-free** light. The app locks exposure at no more than 1/250 s to avoid
  motion blur (it raises the ISO instead), so a dim room gives noisy images. Cheap LED or
  fluorescent lights flicker at 100/120 Hz and can show as bands at short exposures; prefer
  flicker-free LED panels or diffuse daylight.
* Check the **ISO** on every phone once the exposure has locked: the phone's status panel shows it
  (`exp locked 4.00ms ISO800`). An ISO of several thousand means too little light: noisy images
  give less confident, jittery keypoints. Add light until it drops.
* No direct sunlight on the phones (heat) and no strong back light behind the actor.
* Plain clothes that contrast with the background work best; avoid very loose clothing.

### Power and heat

* Keep every phone **on a charger** during a session (long USB cables or a power strip near each
  mount); running the camera and the NPU at 60 fps drains the battery quickly.
* Keep **battery saver off** on every phone: with it Android throttles the CPU, GPU and NPU, and
  the phone processes fewer frames, irregularly. A nearly empty battery often turns it on by itself.
  The app warns *"battery saver is on: ..."* and *"battery N% and not charging: plug in ..."* (at
  15 % or less); the dashboard's Phones table shows the same warnings under the phone's name.
* Phones get hot. The app shows the Android thermal status (`thermal ...` in its status panel; the
  dashboard's *Thermal* column turns amber at `moderate` and red from `severe`). From `moderate` on
  the app runs the person detector less often on an empty scene and the model at most ~15 fps
  outside Track mode, and shows *"phone is hot (...): detector and preview keypoints slowed
  down; use Screen off, a fan or 30 fps"*. The dashboard also warns *"thermal headroom ..."* when
  a phone is about to throttle. Then: tap **Screen off** in the app (black screen, minimum
  backlight), put a small fan on the phone, remove the case, keep it out of the sun, or run at
  30 fps (section 9.4).

### Network hardware

* A **dedicated 5 GHz or 6 GHz Wi-Fi router** used only for the capture rig. Each phone sends about
  60 small packets per second; what hurts is latency and loss on a busy or 2.4 GHz network.
* Connect the PC to the router **by Ethernet** if you can.
* **No internet connection is needed** during capture. The PC needs internet once to download the
  models (section 4); the phones get the model from the hub.

### PC

* Windows 10/11 (or Linux/macOS) with Python 3.11 or newer. The hub's fusion step took about
  3 ms per frame for 3 phones on a 2.3 GHz server CPU core, so the PC that runs Unreal can also run
  the hub.

## 2. Network

1. Set up the router with its own network name (SSID) on 5 GHz or 6 GHz. Turn off **client / AP
   isolation** and do not use a "guest" network: the phones and the PC must reach each other and
   receive broadcasts.
2. Connect the PC (Ethernet preferred) and all phones to it.
3. Mobile data can stay on: the app binds hub traffic to the Wi-Fi network the hub is on, so a
   router without internet works.
4. On Windows, make the network **Private** (Settings > Network & Internet > the connection >
   *Network profile type: Private*) or add the firewall rules in section 3.2 for both profiles.

Ports used (all configurable in `hub.toml`):

| Port | Protocol | Direction | Purpose |
|---|---|---|---|
| 39500 | UDP | phones <-> hub (inbound on the PC) | phone protocol: hello/status/config, keypoint frames, clock sync |
| 39501 | UDP broadcast | hub -> network (outbound) | discovery beacon, once per second |
| 39580 | TCP (HTTP) | phones and browser -> hub (inbound on the PC) | dashboard, calibration JPEG uploads, model downloads |
| 39600 | UDP | hub -> Unreal (inbound on the Unreal PC) | Live Link stream (default target 127.0.0.1) |
| 39539 | UDP | hub -> VMC receiver | VMC/OSC output (optional, off by default) |

## 3. Install the hub

### 3.1 Windows

1. Install **Python 3.12 or 3.13** (3.11 is the minimum) from python.org; tick *Add python.exe to
   PATH* (the `py` launcher is installed too).
2. Get the kifive repository (git clone or a zip) to e.g. `C:\kifive`.
3. In PowerShell:

   ```powershell
   cd C:\kifive
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1          # if scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   python -m pip install --upgrade pip
   pip install -e .\hub
   kifive-hub --version
   ```

   `pip install -e .\hub` installs everything the hub needs, including ONNX Runtime (>= 1.30) for
   `kifive-hub models`. Optional extras: `pip install -e ".\hub[dev]"` (test tools) and
   `pip install -e ".\hub[qnn]"` (onnxruntime-qnn, for `kifive-hub models quantize --htp-check`).
   Without activating the venv you can call `C:\kifive\.venv\Scripts\kifive-hub.exe` directly.
4. Start the hub once to see that it works:

   ```powershell
   kifive-hub run
   ```

   It prints the dashboard URL, e.g. `dashboard: http://192.168.50.10:39580/`. Open it in a browser
   on the PC (or on a tablet on the same network). Stop the hub with Ctrl+C.

   The hub paces its 60 Hz output with a dedicated thread on Windows and asks Windows for 1 ms
   timer resolution (`timeBeginPeriod(1)`) while it runs; nothing to configure.

### 3.2 Windows firewall

The first time `python.exe` opens a port, Windows Defender may ask whether to allow it. Allow it on
**Private** networks (and Public if your capture network is Public). If you clicked *Cancel*,
Windows created a *block* rule for python.exe, which wins over allow rules: delete it in
*Windows Defender Firewall with Advanced Security* (`wf.msc`) > *Inbound Rules* (rules named
`python.exe` with a red block icon).

Add explicit rules in an **administrator** PowerShell:

```powershell
# phones -> hub
New-NetFirewallRule -DisplayName "kifive hub UDP 39500" -Direction Inbound -Protocol UDP -LocalPort 39500 -Action Allow -Profile Private,Public
New-NetFirewallRule -DisplayName "kifive hub HTTP 39580" -Direction Inbound -Protocol TCP -LocalPort 39580 -Action Allow -Profile Private,Public
# discovery beacon (outbound is allowed by default; only needed if outbound traffic is blocked)
New-NetFirewallRule -DisplayName "kifive beacon UDP 39501" -Direction Outbound -Protocol UDP -RemotePort 39501 -Action Allow -Profile Private,Public
# Unreal's Live Link port: needed on the Unreal PC when the hub runs on another machine
# (hub and Unreal on the same PC talk over 127.0.0.1)
New-NetFirewallRule -DisplayName "kifive Live Link UDP 39600" -Direction Inbound -Protocol UDP -LocalPort 39600 -Action Allow -Profile Private,Public
```

Or make the capture network Private instead of opening ports on Public networks:

```powershell
Get-NetConnectionProfile
Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private   # use your interface's alias
```

### 3.3 Linux and macOS

```bash
cd kifive
python3 -m venv .venv && . .venv/bin/activate
pip install -e ./hub
kifive-hub run
```

* Linux with `ufw`: `sudo ufw allow 39500/udp` and `sudo ufw allow 39580/tcp`.
* macOS: allow incoming connections for Python when the system asks (System Settings > Network >
  Firewall).
* If Unreal runs on another PC, set the Live Link target to that PC (section 10.3) and open UDP
  39600 there.

### 3.4 Data directory and configuration

The hub keeps everything in its data directory: `%USERPROFILE%\.kifive` on Windows, `~/.kifive`
elsewhere (change it with `kifive-hub --data-dir DIR ...` or `$KIFIVE_DATA_DIR`):

| Path | Content |
|---|---|
| `hub.toml` | configuration (optional; copy `hub\hub.example.toml`, which lists every key with its default) |
| `calibration.json`, `calibration_backups\` | the saved calibration and its earlier versions (the last 20; section 8.4) |
| `models\<id>\` | models served to the phones; `model-cache\` holds the downloaded zips |
| `recordings\` | `.kfrec` recordings |
| `snapshots\<device_id>\` | full-size snapshots taken with the dashboard's *Snap* button |
| `calib_frames\` | saved calibration uploads (only with `calibration.record_frames = true`) |
| `dashboard.json` | settings changed in the dashboard (outputs, delay, filter, proportions, phone names, the model of all phones, per-phone models); they override `hub.toml`, delete the file to go back |

`kifive-hub config` prints the effective configuration. Settings you may want in `hub.toml`:

```toml
[hub]
name = "studio-pc"          # shown on the phones

[phones]                    # sent to every phone
width = 1280
height = 720
fps = 60
model_id = "rtmw-m-256"

# per-phone override (device id from the dashboard / the phone's Settings)
# [phones.overrides."9f3c2a1b7d4e5f60"]
# name = "Front"

[outputs.livelink]
host = "127.0.0.1"          # the PC running Unreal

[calibration.board]         # the measured board, section 7
square_m = 0.110
marker_m = 0.082
```

## 4. Models

The phones download their model from the hub, so the hub must have it first. On the PC, with
internet:

```powershell
kifive-hub models fetch          # the default model rtmw-m-256 + the person detector
kifive-hub models list           # catalogue and local models
```

| Model id | Keypoints | Model input | Download | Notes |
|---|---|---|---|---|
| `rtmw-m-256` (default) | 133: body, feet, face, hands | 192x256 | 120 MB + 19 MB detector | about 150 MB in `models\` (plus the zips in `model-cache\`) |
| `rtmw-l-256` | 133 | 192x256 | 213 MB | larger, more accurate, slower |
| `rtmw-l-384` | 133 | 288x384 | 213 MB | higher-resolution crop: more face and finger detail, slowest |
| `rtmpose-m-halpe26` | 26: body + feet only | 192x256 | 52 MB | no face, no fingers; needs `hub.layout_id = 2` |

`kifive-hub models fetch --all` fetches every model. The models come from
download.openmmlab.com; the zips are kept in `<data dir>\model-cache` (or `$KIFIVE_MODEL_CACHE`), so
copying that folder to an offline PC and running `models fetch` there works too.

All phones must use a model with the hub's keypoint layout (`hub.layout_id`: 1 = the RTMW models,
2 = Halpe-26). The hub refuses other models in `hub.toml` and warns about phones that send another
layout.

**Older NPUs (Snapdragon 888 / 778G / 7 Gen 4):** make the quantized variant once:

```powershell
kifive-hub models quantize rtmw-m-256                    # -> rtmw-m-256-a16w8 (about 1-2 minutes)
kifive-hub models quantize rtmw-m-256 --images D:\photos  # better: calibrate on your own photos of people
```

With `--images` the quantizer uses photos of people from your capture setup (phone snapshots from
the dashboard's *Snap* button, `<data dir>\snapshots`, work well) instead of the demo images in the
model zips. It reports the accuracy against the fp32 model (typically about 0.2 px median for
RTMW-m). The variant is smaller and slightly faster on every phone; with the phone setting
*Quantized (a16w8) variant: Auto (when the NPU needs it)* (the default) only the phones that need it
use it. The Halpe-26 variant is less accurate (about 2 px) and only meant for v68 phones.

### Switch the model

The model can be changed at any time. The calibration stays valid: it describes the cameras, not
the model.

1. Put the model into the hub's model store: `kifive-hub models fetch rtmw-l-256` (any id from
   `kifive-hub models list`). For Snapdragon 888 / 778G / 7 Gen 4 phones also run
   `kifive-hub models quantize rtmw-l-256` (it fetches the base model first if needed).
2. Choose it, in the dashboard or in `hub.toml`:
   * **Dashboard**, *Phones* card: **Model (all phones)** lists the models in the hub's model
     store. Choose the base model (e.g. `rtmw-l-256 (+ a16w8)`): phones whose NPU needs the a16w8
     variant take it by themselves when the hub has it. Models of another keypoint layout are
     listed but cannot be chosen (`... (layout 2: needs hub.layout_id = 2)`). For one phone use
     the **Model** column of the Phones table; its first entry, *all phones (...)*, removes that
     phone's own choice. The line below it shows what the phone runs, e.g.
     `running: rtmw-l-256 qnn-htp`. Both choices are kept in `dashboard.json` and win over
     `hub.toml`.
   * **`hub.toml`**: `model_id` in `[phones]` (all phones) or in a phone's
     `[phones.overrides."<device id>"]`, then restart the hub. A model chosen in the dashboard
     still wins: choose again in the dashboard, or remove `model_id` / `phone_config` from
     `dashboard.json`.
3. The hub sends the new model id to the phones (CONFIG). A phone that does not have the model
   downloads it from the hub (section 5.5) and compiles it on its first NPU start (tens of
   seconds). The Phones card and the hub log warn about a chosen model that is not in the hub's
   model store, and about a phone that needs an a16w8 variant the hub does not have, with the
   command that fixes it.

**Halpe-26** (`rtmpose-m-halpe26`: body and feet only, no face and no fingers) uses another
keypoint layout, which the dashboard cannot change. Set both in `hub.toml` and restart the hub:

```toml
[hub]
layout_id = 2

[phones]
model_id = "rtmpose-m-halpe26"
```

To go back, set `layout_id = 1` and an RTMW model.

## 5. The Android app

### 5.1 Get and install the app

**Download it** (no build tools needed). Every CI run on GitHub builds the app: open the
repository's *Actions* tab, pick the newest successful **CI** run on `main` and download
**`kifive-capture-<version>.apk`** from its *Artifacts* (about 95 MB, arm64; you have to be signed
in to GitHub). A tagged version (`v1.2.3`) is also attached to the repository's *Releases*. The
same run also has `kifive-capture-<version>-debug.apk`, the same app built without the R8 code
optimizer, for when you suspect R8 broke something.

**Or build it.** You need the Android SDK (platform 37.2, build-tools 37.0.0) and JDK 17 or newer;
Android Studio brings a JDK, and its SDK Manager installs the SDK packages. Either open the
`android` folder in a current Android Studio and run the `app` configuration, or build on the
command line:

```powershell
cd C:\kifive\android
.\gradlew.bat :app:assembleRelease     # Linux/macOS: ./gradlew :app:assembleRelease
```

(Point Gradle at the SDK with `ANDROID_HOME` or a `local.properties` file containing
`sdk.dir=...`.) The APK is `app\build\outputs\apk\release\app-release.apk`;
`:app:assembleDebug` builds `app\build\outputs\apk\debug\app-debug.apk` (no R8, about 120 MB).

Neither APK is **debuggable** (both are *profileable*, for Perfetto and simpleperf): Android runs
the code of debuggable apps several times slower, which costs a phone much of its frame rate. To
attach a debugger or use `adb shell run-as`, build a debuggable APK with
`.\gradlew.bat -Pkifive.debuggable=true :app:assembleDebug`; the phone then warns *"debuggable
build: ..."*. Do not capture with such a build.

On the Windows command line `gradlew.bat` also needs `JAVA_HOME` (Android Studio's bundled JBR
works), and `adb` is in the SDK's `platform-tools` folder, which is not on `PATH`. In PowerShell,
with Android Studio's default locations:

```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:Path += ";$env:ANDROID_HOME\platform-tools"
```

Running the `app` configuration from Android Studio needs none of this.

**Install.** Either copy the APK to the phone and open it (Android asks once to allow installing
apps from your browser or file manager), or enable *Developer options* (Settings > About phone >
tap *Build number* 7 times) and *USB debugging*, connect the phone by USB and run:

```powershell
adb install -r kifive-capture-<version>.apk     # or app\build\outputs\apk\release\app-release.apk
```

Every kifive APK, downloaded or built anywhere, is signed with the same public key
(`android/signing/README.md`), so a newer one installs over an older one and keeps the phone's
settings and its `device_id`. Android refuses an install (*"App not installed"*) in two cases:

* **The installed app is signed with another key** (adb: `INSTALL_FAILED_UPDATE_INCOMPATIBLE`):
  any kifive APK built before the public key was added, such as the old
  `kifive-capture-debug-apk` CI artifact. This happens once. Uninstall kifive capture, then
  install. The uninstall resets the phone's settings (hub address, name, camera, focus lock,
  exposure) and gives it a new `device_id`, so the hub sees a new, uncalibrated phone: set the
  phone up again (section 6) and calibrate (section 8; when all phones were reinstalled, the full
  calibration, not 8.7). Per-phone entries in `hub.toml` (`[phones.overrides."<device_id>"]`)
  need the new id, shown in full in the app's Settings.
* **The APK has a lower `versionCode`** (adb: `INSTALL_FAILED_VERSION_DOWNGRADE`). CI APKs are
  numbered by run; APKs you build yourself are number 1, so a self-built APK does not install
  over a downloaded one. Build it with a higher number instead of uninstalling:
  `.\gradlew.bat -Pkifive.versionCode=1000000 :app:assembleRelease`.

### 5.2 Permissions

Start **kifive capture**. It asks for:

* **Camera** ("Allow camera").
* On Android 17 (API 37) also **local network access** (`ACCESS_LOCAL_NETWORK`), requested
  together with the camera. If it was denied the app shows *"Local network access denied: the hub
  cannot be reached."* with an **Allow** button.

Keep the app in the foreground while capturing; the screen stays on (use **Screen off** to black
it out; tap to wake).

### 5.3 Connect to the hub

With the hub running, the phone hears the hub's beacon and connects by itself (to the hub it used
last, or to the only hub it sees; Settings > *Connect automatically*). The status panel shows
`hub <name>` and the mode the hub requested (`IDLE` at first). Otherwise:

* Tap **Connect**: the dialog *Connect to a hub* lists the hubs found on the network; tap one, or
  type the PC's address in *Hub address (host[:port])* (port = UDP port, default 39500).
* Or Settings > *Hub* > *Manual hub address host[:port]*.

If the hub's PC gets a new address later, the phone follows the hub's beacon within about 5-10 s.
The phone appears in the dashboard's **Phones** table. Rename it there (*Rename*) or in the app's
Settings (*Phone name*), e.g. "Front left"; *Identify* flashes the phone's screen and torch for 2 s
so you can tell the phones apart.

### 5.4 Settings

The hub decides the mode, the camera resolution and frame rate and the model (from `hub.toml`, or
the dashboard's model choice, section 4); the phone follows. The app's Settings hold the rest:

| Setting | Default | Notes |
|---|---|---|
| Camera > Upright rotation | Auto (90°) | rotation that makes the person upright in the model crop; *Auto continuous* or fixed 0/90/180/270 for unusual mounts |
| Camera > Exposure | Auto, then lock | exposure converges and locks; longer than the maximum (1/250 s) becomes a manual exposure with higher ISO. *Continuous auto* is for testing only. |
| Camera > Focus once and lock on start | on | the focus lock is remembered across restarts |
| Model > Pose model | from the hub | *Refresh lists*, *Reload model* |
| Model > Backend | Auto | Auto = NPU (QNN HTP) with CPU fallback; *QNN HTP* (no fallback, shows the error); *CPU* |
| Model > Quantized (a16w8) variant | Auto (when the NPU needs it) | *Always* / *Never* |
| Model > Performance mode (HTP) | sustained_high_performance | *balanced* runs cooler |
| Model > Detector interval (frames) | 30 | how often the person detector re-checks the tracked box (it runs on its own thread and never delays a frame) |
| Model > Run the model outside track mode | on | keypoints in the hub's Preview mode and on the phone's own preview |
| Model > Sustained performance mode | off | only shown where the phone supports it: steady but lower clocks |

### 5.5 The model on the phone

When the hub names a model the phone does not have, the phone downloads it from the hub (progress
in the status panel; sha256-checked). The first start on the NPU compiles the model for the phone's
NPU, which can take tens of seconds ("creating session"); the compiled model is cached, so later
starts are fast. The status panel then shows `model rtmw-m-256 [qnn-htp]`. `[cpu]` with a line
*"CPU fallback: ..."* means the NPU could not be used (section 12).

### 5.6 Check the phone's speed

In Track mode each phone should process every camera frame at a steady rate. The status panel
shows two timing lines (medians over the last ~2 s), for example:

```
fps 59.8 (cam 60.0)  frame 9.1: copy 0.4 crop 1.2 pose 4.5 dec 0.6  drop 3
interval p50 17 p90 17 max 33  det 41 (input 3.1 run 37) 2.0/s
```

* `fps` = frames the phone processes per second, `cam` = frames the camera delivers. Both should be
  close to the configured rate (60, or 30).
* `frame` = processing time per frame (ms), made of `copy` (camera image into memory), `crop` (the
  model input), `pose` (the keypoint model; a few ms on the NPU) and `dec` (keypoint decoding). It
  must stay below the frame period (16.7 ms at 60 fps); otherwise camera frames are skipped
  (`drop` counts them) and `fps` falls below `cam`.
* `interval` = capture time between processed frames (p50 / p90 / max, ms). The line turns orange
  when the max exceeds 100 ms. A max of about two frame periods is normal (one skipped frame);
  gaps of several hundred ms make the pose flicker with 2 phones.
* `det` = the person detector's time per run (`input` = its image preparation, `run` = the
  model) and runs per second. It runs on the CPU on its own thread, so even a long `det` does not
  delay frames.

Large `copy` / `crop` / `dec` times mean slow CPU code: a debuggable build (the panel warns
*"debuggable build: ..."*, section 5.1), battery saver, or a hot phone. A large `pose` with
`[qnn-htp]` means a slow NPU path: try *Performance mode (HTP)* = *burst*. The phone also sends
these numbers to the hub: the dashboard's Phones table shows a short timing line under each
phone's name (e.g. `pose 4 ms · crop 1 ms · det 45 ms async · 59/60 fps`; hover over it for all
numbers) and warnings for these problems (section 12). `android/README.md` explains the numbers in
more detail.

## 6. Mount and connect the phones

1. Mount the phones as in section 1, plug in the chargers and turn battery saver off.
2. Start the hub (`kifive-hub run`) and the app on every phone; check that all phones are listed
   and online in the dashboard.
3. Click **Preview** in the dashboard header: the *Camera previews* card shows each phone's image
   (tick *upright* to rotate them upright) with the 2D keypoints. Adjust each mount until the
   whole capture area is in view.
4. **Lock focus** on every phone at the capture distance: tap the preview on the phone where the
   actor will stand (the app focuses there once and locks), or use **Lock focus**; the dashboard's
   *AF* button per phone does the same. The status line shows `focus locked`. Do not change the
   focus after calibrating: focus changes the lens geometry.
5. Exposure locks by itself (`exp locked` or `exp manual`). After changing the light, unlock and
   lock it again (*Unlock exposure* / *Lock exposure*, or the dashboard's *AE* button).

## 7. Print the calibration board

The calibration uses a ChArUco board (chessboard with markers). Generate it on the hub:

```powershell
kifive-hub board                  # A1 (default): 7 x 5 squares of 110 mm, 82 mm markers
kifive-hub board --paper A2       # presets: A0 160/120 mm, A1 110/82, A2 80/60, A3 55/41, A4 35/26
```

It writes `kifive_charuco_A1_7x5_110mm.png` and `.pdf` (`--out PREFIX` to choose the name) and
prints the matching `hub.toml` lines. A1 is right for phones 2.5-3.5 m away (the detector needs about
30 px per square); the smaller presets are for close-range rigs.

1. Print the PDF at **100 % / actual size** (no "fit to page") on matte paper. Check the printed
   100 mm scale bar with a ruler.
2. Glue it **flat** onto a rigid panel (foam board, aluminium composite, plywood). A bent or wavy
   board ruins the calibration.
3. **Measure** a square and a marker with calipers (over several squares, divided by their
   number) and put the measured sizes into `hub.toml`, then restart the hub:

   ```toml
   [calibration.board]
   cols = 7
   rows = 5
   square_m = 0.1098      # measured
   marker_m = 0.0818      # measured
   dictionary = "DICT_4X4_50"
   ```

   The dashboard's *Calibration* card shows the board it expects.

## 8. Calibrate

Calibration finds each phone's lens parameters (intrinsics), the phones' positions and directions
(extrinsics) and the floor. It is done in the dashboard's **Calibration** card. Pressing *Start
capture* in a step switches all phones to **Calibrate** mode: they upload full-size JPEGs, all
phones at the same instants (synchronised to the hub clock, one image per 250 ms slot), and the
dashboard shows the detected board corners on the previews.

Before you start: focus locked on every phone (section 6), resolution final, the measured board in
`hub.toml`.

### 8.1 Step 1: Intrinsics (each phone)

1. Press **Start capture** in *1 · Intrinsics*.
2. Go to each phone in turn and hold the board in front of it, about 1-1.5 m away (close enough to
   fill a good part of the image, far enough to stay sharp with the locked focus). Move it slowly
   over the whole image, **including the corners and edges**, and tilt it 30-50 degrees in different
   directions. Hold each pose still for a moment.
3. The table below the steps shows per phone the received/detected frames, the selected *Views*
   (target 25) and a *Coverage* grid. Continue until each phone has its views and good coverage.
   You can do this before raising the stands, as long as the focus is already locked at the
   capture distance.
4. Press **Compute** (all phones) or the *Compute* button in a phone's row. Check *Intrinsics RMS*.

### 8.2 Step 2: Extrinsics (all phones together)

1. Press **Start capture** in *2 · Extrinsics*.
2. Walk through the capture area with the board and **hold it still for about 1 s** at many places
   (20-40 holds), each seen by **two or more phones**. Cover the whole volume: low, middle and high,
   near every phone, tilted towards different pairs of phones, and in the middle where the actor
   will be. Every phone must be connected to the others through shared views.
3. The line below the step counts the synchronised board views. Press **Compute**. Phones without
   intrinsics are calibrated from their selected views first.
4. Check *Extrinsics RMS* per phone. The result is applied at once (the 3D view shows the camera
   frusta), in a provisional world (one phone level at 1.5 m) until the floor is set.

If a calibration was already in use and the new one would drop phones of it or replace its floor,
the dashboard shows the changes (dropped / moved / carried over / added) and waits for **Apply**
(or *Discard*).

### 8.3 Step 3: Floor

* **From the board** (recommended): press **Start capture** in *3 · Floor*, lay the board **flat on
  the floor, printed side up**, where as many phones as possible see it (the board's corner becomes
  the world origin), step away and press **Set from board**. If the board was moved during the
  capture, the latest placement is used; *Reset* clears the floor frames.
* **From the feet**: switch to **Track**, let the actor walk around the whole area and press
  **Floor from feet** (records 10 s; *Cancel* stops it). The floor plane is fitted to the ankle and
  heel positions.
* Optional, in Track mode with the actor moving for 30 s: **Refine (30 s)** refines the camera poses
  from the body keypoints, keeping the board's scale.

### 8.4 Step 4: Save

Press **Save & use**. The calibration is written to `calibration.json` in the data directory (the
previous one is kept in `calibration_backups`) and used from then on, also after a restart. *Save
& use* is disabled while recomputed intrinsics are not in the extrinsics yet (compute the extrinsics
again). *Stop capture* makes the wizard ignore further uploads; *Revert* reloads `calibration.json`;
*Download* saves a copy. Then click **Track** in the header (the phones stay in Calibrate mode
until you change the mode).

The line above the buttons says which calibration is in use and whether it is saved (`saved`, or
`NOT saved` with the reason).

**Going back to an earlier calibration.** Every *Save & use* first copies the previous
`calibration.json` to `calibration_backups\calibration-<UTC time>.json` (the last 20 are kept).
The list below the buttons holds `calibration.json` and these backups, newest first, with their
number of cameras, save time and floor method. Pick one and press **Load**: the hub uses it at
once (the frames captured in the wizard are discarded, so the dashboard asks first). A loaded
backup is not saved (`NOT saved (loaded from calibration_backups/...)`): press **Save & use** to
make it `calibration.json` (the current file is backed up first), or *Revert* to go back.
*Load* is refused while a wizard computation runs.

Without the dashboard, copy the backup over `calibration.json` and press *Revert* (or restart the
hub); unlike *Save & use*, this keeps no copy of the replaced file:

```powershell
Copy-Item "$env:USERPROFILE\.kifive\calibration_backups\calibration-20261211T101500.123456Z.json" "$env:USERPROFILE\.kifive\calibration.json"
```

`kifive-hub sim --install-gt` (the simulator, README) replaces the calibration in use but not
`calibration.json`: *Revert* or a hub restart brings the rig's calibration back. Only
`kifive-hub sim --save-gt` overwrites the file (with a backup).

### 8.5 What good numbers look like

| Value | Good | Investigate |
|---|---|---|
| Intrinsics RMS | about 0.2-0.5 px | above 1 px: motion blur, a board that is not flat, the board not sharp (focus), too few views in the corners |
| Extrinsics RMS | below about 0.5-1 px | above 1-2 px: a phone moved or wobbled during capture, the board moved during a hold, wrong board size in `hub.toml` |
| fx | similar for phones of the same model | very different values for identical phones: redo that phone's intrinsics |

After calibrating, walk around in Track mode: the 3D view should show a stable skeleton standing on
the floor grid, inside the camera frusta, and the 2D keypoints in every phone's preview should sit on
the body.

### 8.6 Phones that are not calibrated

A phone that is not in the calibration (*not calibrated*) or whose resolution changed (*needs
calibration (resolution changed)*) is shown in the Phones table and is not used for the pose until
it is calibrated.

### 8.7 Re-calibrating a moved phone

If a phone was bumped or moved (focus and resolution unchanged):

1. *2 · Extrinsics* > **Start capture**, show the board (held still, ~1 s each) to that phone
   **together with at least two phones that did not move**, at several places.
2. **Compute**. The hub keeps the world (and floor) through the unmoved phones, reports the bumped
   phone as *moved* and the others as carried over. Check the RMS, then **Save & use**.

If the focus or the resolution of a phone changed, redo its intrinsics first (*1 · Intrinsics* >
*Start capture*, board views for that phone, then *Compute* in its row), then the extrinsics as
above (that phone plus at least two unmoved phones is enough). *Save & use* stays disabled until
the extrinsics are computed again.

### 8.8 Offline calibration

To keep the calibration images for later, set in `hub.toml`:

```toml
[calibration]
record_frames = true
```

Every calibration upload is then saved under `<data dir>\calib_frames\<YYYYmmdd-HHMMSS>\` (a new
folder each time the hub starts, or a calibration is loaded or reverted), in sub-folders `intrinsics`, `extrinsics` and `floor`
per phone. Re-run the calibration from such a folder at any time (also on another PC):

```powershell
kifive-hub calibrate --frames "$env:USERPROFILE\.kifive\calib_frames\20261211-101500" --out "$env:USERPROFILE\.kifive\calibration.json"
```

Then restart the hub or press *Revert* in the dashboard to load the new `calibration.json`.
`kifive-hub calibrate --help` lists more options (`--ref` reference phone, `--initial` to take the
intrinsics from an existing calibration, `--no-floor`, `--report`).

## 9. Track, record, replay

### 9.1 Modes

The dashboard header sets the mode of all phones:

| Mode | Phones send | Use |
|---|---|---|
| **Idle** | nothing | phones standing by |
| **Preview** | preview images every 500 ms, and keypoints whenever their model runs | framing; the pose is already fused and streamed |
| **Track** | keypoints at the full frame rate | capture |
| **Calibrate** | full-size images for the calibration wizard | calibration |

`kifive-hub run --mode track` starts the hub in Track mode.

### 9.2 The actor

* **Proportions** (Engine card): *standard (Manny)* streams the UE5 Mannequin's bone lengths and
  scales the root motion to them (best for driving Manny or MetaHuman-sized characters); *actor*
  streams the actor's own bone lengths. The actor's proportions are measured automatically over the
  first 300 good frames; for a clean measurement have the actor stand in an **A- or T-pose** and
  press **Capture** (3 s).
* **Neutral face**: have the actor keep a relaxed face and press **Neutral face** (1 s). Without
  it the hub learns the neutral face over time.
* **Reset tracking** forgets filters, proportions and face ranges (e.g. for a new actor).
* Body, fingers and face come from the same whole-body model. Fingers and face are small in the
  model's crop (a whole face is only about 25 px tall in a 192x256 input), so they are coarser than
  the body;
  `rtmw-l-384` gives more detail on fast phones.

### 9.3 Delay and filter

* **Delay** (Engine card): the hub waits a short time before fusing so that every phone's frame for
  that moment has arrived. *adaptive* (default) sets it to the slowest contributing phone's p90
  latency + p90 frame interval + 5 ms, within 15-250 ms (the Engine card shows the current value).
  When the phones need more than 250 ms, the Engine card warns *"output delay at its maximum
  ..."* and the slow phone's row shows *"needs a N ms output delay ... but the delay is limited to
  250 ms"*: its late frames are held or bridged from the other phones. Fix the phone (sections 5.6
  and 12) rather than raising the limit (`delay_max_ms` in `[engine]` of `hub.toml`), which adds
  latency. Untick *adaptive* to set a fixed delay with the slider (up to 400 ms): lower = less
  latency but more phones fall back to holding their last frame (jitter); higher = smoother.
* **Filter strength** (x0.25 ... x4, default x1): higher is smoother with more lag, lower is more
  responsive with more jitter.

These settings are remembered (`dashboard.json`).

### 9.4 Frame rate and resolution

The default is 1280x720 at 60 fps. Set `fps = 30` in `[phones]` of `hub.toml` for hot phones or a
congested network (more latency, less load). After changing the resolution, calibrate again.

### 9.5 Recording and replay

* Click **Record** in the dashboard header (or start the hub with `kifive-hub run --record [NAME]`).
  The hub records the raw phone data (not the solved pose) to `<data dir>\recordings\<name>.kfrec`,
  together with the calibration and the dashboard settings. Click again to stop. The *Recordings*
  card lists the files.
* Replay a take through the fusion again, e.g. with another calibration or into Unreal:

  ```powershell
  kifive-hub replay take1 --info                                # what it contains (a name is looked up in recordings\)
  kifive-hub replay take1.kfrec --livelink 127.0.0.1:39600      # stream to Unreal in real time
  kifive-hub replay take1.kfrec --max-speed --out take1.npz     # solved poses to a file
  kifive-hub replay take1.kfrec --calibration other.json --speed 0.5
  ```

  Stop a running hub (or disable its Live Link output) while replaying into Unreal, otherwise
  both stream to the same subject.

### 9.6 Diagnosing a take

`hub\tools\replay_benchmark.py` replays a recording much faster than real time and measures what
the dashboard shows: how often body bones turn gray (% of poses with all body bones observed,
observed -> gray transitions, short flickers), the jitter while the actor stands still, the
output delay, and how each phone was sampled (`interp` / `hold` / `none`). In the activated venv,
from the repository folder:

```powershell
$take = "$env:USERPROFILE\.kifive\recordings\take1.kfrec"
python hub\tools\replay_benchmark.py $take --defaults
python hub\tools\replay_benchmark.py $take --defaults --set delay_max_ms=150   # try a setting
python hub\tools\replay_benchmark.py $take --json                              # all metrics
```

Without `--defaults` it uses the `[engine]` settings stored in the recording, so a take recorded
by an older hub keeps that hub's settings (e.g. its 150 ms delay limit); `--defaults` uses this
hub version's defaults. `--set KEY=VALUE` changes one `[engine]` setting of `hub.toml`
(repeatable). Several files can be compared in one run.

**Sending a recording for diagnosis.** Record a take that shows the problem (click **Record**, or
start the hub with `kifive-hub run --record`) and send the `.kfrec` file from
`<data dir>\recordings\`. It holds the phones' keypoints and timing (FRAME packets, clock sync,
HELLO/STATUS with the phone names, models, timings and battery state), the calibration and the
dashboard settings; no camera images (preview and calibration JPEGs are not recorded).

## 10. Unreal Engine

### 10.1 Install the plugin

1. Copy `unreal\KiFiveLiveLink` into your project as `<YourProject>\Plugins\KiFiveLiveLink\`.
2. The project needs to build C++ (Visual Studio 2022 with the *Game development with C++*
   workload). Open the `.uproject`; Unreal offers to build the plugin's modules. (A Blueprint-only
   project: add any C++ class once, or build from the IDE in *Development Editor*.)
3. Check *Edit > Plugins > Animation > KiFive Live Link* is enabled (it is by default; it also
   enables Epic's Live Link plugin) and restart the editor if asked.

The plugin has **not been compiled with Unreal Build Tool** in this repository (only its
engine-independent core is built and tested, with g++ and clang), so a build error on your engine
version is possible. If Unreal reports that the modules could not be compiled:

1. Close the editor. Right-click the `.uproject` > *Generate Visual Studio project files* (a
   Blueprint-only project needs a C++ class first, step 2).
2. Open the generated `<YourProject>.sln` in Visual Studio 2022, choose the *Development Editor*
   configuration and the *Win64* platform, and build the project (*Build > Build Solution*).
3. The *Error List* / *Output* window shows the compiler errors (file and line in
   `Plugins\KiFiveLiveLink\Source\...`); the editor's log is in `<YourProject>\Saved\Logs\`.
   Fix them or report them together with the engine version; once the build succeeds, open the
   `.uproject` again.

Without Visual Studio, section 11 (VMC into the prebuilt VRM4U plugin) works with no C++ build.

### 10.2 Add the source

1. Start the hub (it sends Live Link to `127.0.0.1:39600` by default).
2. In Unreal: **Window > Virtual Production > Live Link** (or *Window > Live Link*), **+ Source >
   KiFive**, keep port `39600` and bind address `0.0.0.0`, press **Add**.
3. The subjects **KiFive** (64 bones + curves) and **KiFive_Face** (face curves only) appear within
   a second; the source status shows e.g. `Receiving 60 Hz (2 subjects)`.
4. To recreate the source automatically, save a Live Link preset (*Presets > Save As Preset*) and
   set it as the project's *Default Live Link Preset*. In a packaged game, call the Blueprint node
   **Add KiFive Live Link Source** (category *KiFive | Live Link*) in BeginPlay; calling it again
   returns the existing source.

Source settings (select the source): port, bind address, subject timeout (5 s) and, under
*Advanced*, **Use Hub Timestamps** (off by default; on: Live Link uses the hub's pose times, which
evens out Wi-Fi jitter when the hub is on another PC).

### 10.3 Hub on another PC

Set the Live Link target in the dashboard (*Outputs > Live Link (Unreal)*: host = the Unreal PC's
IP address or name, port 39600, **Apply**), in `hub.toml` (`host` in `[outputs.livelink]`) or with
`kifive-hub run --livelink HOST[:PORT]`, and open UDP 39600 on the Unreal PC (section 3.2). A host
name must resolve within 3 s, else the dashboard refuses it. Prefer a wired connection between the
two PCs: a full skeleton frame (1916 bytes) is larger than one network packet.

### 10.4 Drive a character: KiFive Humanoid Retarget Asset (Manny, MetaHuman, other humanoids)

1. Create an Animation Blueprint for the character's skeleton (e.g. `SK_Mannequin` or the
   MetaHuman body).
2. In the AnimGraph: **Live Link Pose** -> **Output Pose**. Set *Live Link Subject Name* =
   `KiFive`.
3. Set the node's **Retarget Asset** to **KiFive Humanoid Retarget Asset**.
4. Use this Animation Blueprint on the character. The asset T-poses the character's reference pose
   (Manny's A-pose, for example), detects which way it faces, and applies the KiFive rotations; the
   pelvis moves with the actor, scaled by the hip-height ratio.
5. For a rig with other bone names, create a Blueprint class with parent *KiFive Humanoid Retarget
   Asset*, edit its **Bone Map** (KiFive bone -> your bone; `None` skips a bone) and pick that class
   on the node. Options: *Target Facing*, *Align Palms*, *Translate Pelvis*, *Pelvis Scale
   Override*, *Apply Curves*.

The asset does no foot IK on the target and does not drive twist bones (the hub already locks the
feet on the KiFive skeleton).

**Seeing it move in the editor.** A character placed in the level evaluates its Animation
Blueprint in the editor viewport only while the game runs, so without that it stays in its
reference pose although the Live Link subject is green. Either press **Play** (or **Simulate**),
or select the character's Skeletal Mesh component and tick **Update Animation in Editor**
(Details panel); a *Live Link Skeletal Animation* component on the actor also makes its skeletal
meshes animate in the editor. The Animation Blueprint editor's preview viewport runs the
Animation Blueprint too and shows the live pose while you edit it.

### 10.5 Alternative: KiFive.glb + IK Retargeter

For full IK Retargeter control:

1. `kifive-hub export-skeleton` writes `KiFive.glb` (the streamed skeleton with a simple mesh).
2. Import it into Unreal (drag it into the Content Browser). Its bones carry the Mannequin names and
   its reference pose equals the streamed rest pose (T-pose, facing +Y like Manny).
3. Animation Blueprint for the KiFive mesh: **Live Link Pose** (`KiFive`, default retarget asset)
   -> **Output Pose**.
4. Put the KiFive mesh on your actor (hidden, *Visibility Based Anim Tick Option* = *Always Tick
   Pose and Refresh Bones*), attach the character mesh and give it an Animation Blueprint with
   **Retarget Pose From Mesh** and an IK Retargeter between IK Rigs of the KiFive mesh (*Auto Create
   Retarget Chains* recognises it as a UE5 Mannequin) and your character; align the retarget poses
   (*Auto Align*).
5. Press **Play** / **Simulate** to see the character move, or tick **Update Animation in Editor**
   on both skeletal mesh components (see the end of 10.4).

### 10.6 Face

The face curves use the ARKit blendshape names as Live Link Face does (`JawOpen`, `EyeBlinkLeft`,
`MouthSmileLeft`, ...; *Left* is the actor's left), with values from 0 to 1. The hub computes
**19 of the 52 ARKit curves** from the 68 face keypoints of the RTMW models:

| Area | Curves |
|---|---|
| Jaw and mouth | `JawOpen`, `MouthClose`, `MouthFunnel`, `MouthPucker`, `MouthSmileLeft`, `MouthSmileRight`, `MouthFrownLeft`, `MouthFrownRight`, `MouthStretchLeft`, `MouthStretchRight` |
| Eyes | `EyeBlinkLeft`, `EyeBlinkRight`, `EyeWideLeft`, `EyeWideRight` |
| Brows | `BrowInnerUp`, `BrowDownLeft`, `BrowDownRight`, `BrowOuterUpLeft`, `BrowOuterUpRight` |

Not produced: eye gaze (`EyeLook*`) and `EyeSquint*`, `JawForward` / `JawLeft` / `JawRight`,
`MouthLeft` / `MouthRight`, `MouthRoll*`, `MouthShrug*`, `MouthPress*`, `MouthDimple*`,
`MouthUpperUp*`, `MouthLowerDown*`, `CheekPuff`, `CheekSquint*`, `NoseSneer*` and `TongueOut`,
nor Live Link Face's head and eye rotation curves (`HeadYaw`, `HeadPitch`, `HeadRoll`,
`LeftEyeYaw` ...). The head turns with the `head` and neck bones of the `KiFive` body subject;
there are no eye bones. With `rtmpose-m-halpe26` (no face keypoints) all face curves stay at 0.
Expect coarser curves than from a head-mounted camera (section 9.2); **Neutral face** (9.2)
improves them.

* **MetaHuman face**: in the face Animation Blueprint use the Live Link Face ARKit path with
  subject `KiFive_Face`, or a **Live Link Pose** node on `KiFive_Face` feeding the ARKit mapping
  pose asset (`mh_arkit_mapping_pose`). On the MetaHuman Blueprint (Details panel, *Live Link*
  section) set the face subject (*LLink Face Subj*) to `KiFive_Face` and leave the Live Link
  head-rotation option (*LLink Face Head*) **off**: KiFive sends no head rotation curves, and
  the body subject already turns the head.
* **Any mesh with ARKit morph targets**: a Live Link Pose node on `KiFive_Face`; curves whose names
  match morph targets drive them only when the curve is flagged as a morph target curve on the
  Skeleton (Skeleton editor, *Anim Curves* tab): check the flag if a face does not move.
* The `KiFive` subject also carries `kf_contact_l` / `kf_contact_r` (1 while a foot is planted) and
  `kf_confidence`; read them with *Get Curve Value*.

### 10.7 Latency in Unreal

Live Link's default *Engine Time* evaluation adds about 1.5 frames of smoothing delay. For the
lowest latency set the source's *Evaluation Mode* to *Latest*, or reduce *Engine Time Offset*.

## 11. VMC output for VRM tools

The hub can also send the pose with the VMC protocol (OSC over UDP), for VRM avatars.

**Unreal without a C++ build.** The KiFive Live Link plugin must be compiled (section 10.1). If
you have no Visual Studio, use the VMC output with the third-party **VRM4U** plugin
(github.com/ruyo/VRM4U, MIT licence): its releases page offers the plugin per engine version,
ready to unzip into `<YourProject>\Plugins\` (prebuilt for Windows), and it imports `.vrm` avatars
and receives VMC in an Animation Blueprint (its *VrmVMC* node, default port 39539). What this
route drives and what it does not:

* Drives the VRM humanoid bones: hips (with the root motion), spine, chest, upper chest, neck,
  head, shoulders, arms, hands, legs, feet, toes and all finger bones (thumb, index, middle, ring,
  little: proximal, intermediate, distal).
* Face: the VRM 0 expressions `A I U E O Blink Blink_L Blink_R` derived from the face curves, or
  with *ARKit names (perfect sync)* also the 19 ARKit curves of 10.6, for avatars that have
  perfect-sync blend shapes.
* Does not: the avatar must be a VRM import, since the VrmVMC node reads the stream itself rather
  than through Live Link (the retarget asset and the Manny / MetaHuman setups of section 10 do
  not apply); no eye bones or gaze, no foot-contact or confidence curves, no twist bones. VRM 1
  avatars may need *bIgnoreLocalRotation* (step 3), and VRM4U maps VRM 1 thumbs differently
  from VRM 0 (`docs/research/vmc-osc.md`).

Set it up:

1. Dashboard *Outputs > VMC (OSC)*: tick *enabled*, host = the PC running the receiver
   (`127.0.0.1` for this PC), port 39539, **Apply**. Or start the hub with `--vmc HOST[:PORT]`, or
   set `[outputs.vmc]` in `hub.toml`.
2. Tick *ARKit names (perfect sync)* for avatars with perfect-sync blendshapes; by default the VRM 0
   expressions `A I U E O Blink Blink_L Blink_R` are derived from the face curves (`vrm0`).
3. Receivers: VRM4U in Unreal (enable *bIgnoreLocalRotation* on its VMC node for VRM 1 models whose
   rest pose is not normalised), EVMC4U in Unity, VMC4UE, or any other VMC "Marionette" listening on
   39539. Open UDP 39539 on the receiving PC.
4. If an avatar's upper body looks wrong, set `send_upper_chest = false` in `[outputs.vmc]`.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| **"App not installed"** when installing kifive capture (adb: `INSTALL_FAILED_UPDATE_INCOMPATIBLE` or `INSTALL_FAILED_VERSION_DOWNGRADE`) | `UPDATE_INCOMPATIBLE`: the installed app is signed with another key (built before the public key was added): uninstall it once, set the phone up again and calibrate it (5.1: it gets a new `device_id`). `VERSION_DOWNGRADE`: the APK is older than the installed one (a self-built APK over a CI APK): build with `-Pkifive.versionCode=1000000` (5.1). |
| **Phones do not find the hub** (no hub in *Connect*) | Phones and PC on the same router/SSID? Client/AP isolation or a guest network blocks broadcasts. Android 17: local network permission (*Allow*). The beacon goes to `255.255.255.255` and each interface's broadcast address (on Windows the hub assumes /24 subnets); if the phones still do not see it, add the network's broadcast address, e.g. `beacon_targets = ["192.168.50.255"]`, to `[network]`. You can always enter the PC's address manually (*Connect* > *Hub address*). |
| Phone shows the hub but stays `connecting to ...` / `(waiting for CONFIG)`, dashboard shows no phone | The PC firewall blocks UDP 39500 inbound (the beacon is outbound, so it still gets through): section 3.2, check for a python.exe *block* rule. |
| Dashboard shows the phone, but no previews / calibration uploads (`upload: ...` on the phone) | TCP 39580 blocked by the firewall, or the hub advertises the wrong address: set `advertise_host = "<PC address>"` in `[network]`. |
| Upload refused with **409 phone clock not synchronised yet** (phone: `upload: HTTP 409: ...`) | Normal for the first second after connecting. If it persists, the clock-sync pings do not get through (firewall, UDP 39500). After 3 failed uploads in a row the phone slows its calibration / preview uploads down (2 s, then 4, 8, at most 10 s between tries; status panel: `uploads backing off: 5 failed in a row, one try per 8 s, next in 3 s`) until an upload succeeds, the mode changes or it connects to another hub. |
| Upload refused with **409 capture timestamps do not match the hub clock** / red warning *"capture timestamps do not match the hub clock (camera timestamp source UNKNOWN not converted, or a clock jump): frames dropped"* | The phone's frames carry impossible timestamps and are dropped. An old app build on a phone whose camera reports `UNKNOWN` timestamps: install the current app (an amber warning *"... not converted to elapsedRealtime: update the kifive app"* says so). After a phone reboot or a hub PC suspend the clock re-syncs within a few seconds. The info line *"camera timestamp source UNKNOWN: timestamps converted to elapsedRealtime"* is harmless. |
| **"model layout X does not match the hub layout Y"** | The phone runs a model of another keypoint layout. Make `phones.model_id` (and per-phone overrides) match `hub.layout_id` (RTMW models = 1, `rtmpose-m-halpe26` = 2). |
| *not calibrated* / *needs calibration (resolution changed)* | Calibrate the phone (section 8), or set the resolution back. |
| **Jitter** | Check the calibration RMS (8.5) and that no phone moved; lock focus and exposure; more light (shorter exposures); add phones or raise them so the body is not occluded; raise *Filter strength*; check the phones' *Loss* and latency in the Phones table (Wi-Fi quality); in Unreal try *Use Hub Timestamps*. |
| **Latency too high** | The delay follows the slowest contributing phone (Engine card shows it): find the phone with the highest latency p90 in the Phones table (Wi-Fi signal, heat). Use 5/6 GHz, the PC on Ethernet, 60 fps. A fixed lower delay trades latency for jitter. In Unreal use *Evaluation Mode = Latest* (10.7). |
| **Pose flickers gray** (bones turn gray and back) / Engine card: *"output delay at its maximum ..."* | Phones deliver frames late or irregularly. Read the warnings under each phone in the Phones table: *"irregular frames ..."*, *"processes only ..."*, *"needs a N ms output delay ... but the delay is limited to 250 ms ..."*, *"debuggable APK ..."*, *"battery saver is on ..."*, *"battery N % and not charging ..."*, *"thermal headroom ..."*, *"NPU slower than expected ..."*, and fix that phone (*Phone slow*, next row). With 2 phones a joint that one phone loses for more than 0.5 s turns gray: place them 60-120 degrees apart (section 1), or add a third phone. To measure a take before and after a change, record it and run `hub\tools\replay_benchmark.py` (9.6). |
| **Phone slow** (dashboard *"processes only ..."* / *"irregular frames ..."*, orange `interval` line on the phone) | Read the phone's timing lines (5.6). Large `copy` / `crop` / `dec`: a debuggable build (*"debuggable build ..."* on the phone, *"debuggable APK ..."* in the dashboard: install a normal APK, 5.1), battery saver or a low battery (charge, battery saver off), or heat (*Phone hot* below). Large `pose` with `[qnn-htp]` (*"NPU slower than expected ..."*): *Performance mode (HTP)* = *burst*; `[cpu]`: the model is not on the NPU (*Model on the CPU* below). Dashboard *"irregular frames ... frames are lost or late on the network"*: the phone itself is regular, check the Wi-Fi (*Loss* column). Gaps of 300-400 ms about every 2 s with an app from before the person detector got its own thread: install the current app. 30 fps (9.4) halves the load. |
| Skeleton wrong or flipping left/right | A phone sees the person mirrored or badly: check its preview keypoints; recalibrate if a phone moved; the hub repairs left/right swaps only with 3+ phones seeing the person. |
| Avatar floats above / sinks into the floor | Floor step (8.3) missing or done with the board upside down; in Unreal, *Pelvis Scale Override* on the retarget asset. |
| **Phone hot** (amber/red *Thermal* in the dashboard, "phone is hot" on the phone) | Screen off, a fan, no direct sun, no case, *Performance mode (HTP)* = balanced, or 30 fps (9.4). |
| **Model on the CPU** (`[cpu]`, *"CPU fallback: ..."* on the phone) | Snapdragon 888 / 778G / 7 Gen 4: run `kifive-hub models quantize rtmw-m-256` (or the model you use) on the hub and keep *Quantized (a16w8) variant* on *Auto*; the dashboard's Phones table then stops warning *"needs the a16w8 model ..."*. Other errors: the phone's warning in the Phones table (*"model ... (runs on the CPU): ..."*), Settings > Model (*running: ...*) and `adb logcat -s kifive.ort onnxruntime`; serve only models made by `kifive-hub models fetch`; `android/README.md` has a QNN troubleshooting list. |
| Model download fails on the phone | Fetch the model on the hub first (`kifive-hub models list` shows what the hub has; the Phones card warns *"model ... is not in the hub's model store"* with the command). |
| Real phones show *not calibrated* after trying the simulator | `kifive-hub sim --install-gt` replaced the calibration in use: press *Revert* (or restart the hub). After `--save-gt`, load the rig's calibration from the backups (section 8.4). |
| **Live Link subject missing** | Source status `Waiting for data on 0.0.0.0:39600`: hub not running, Live Link output disabled, wrong host/port, or firewall (Unreal on another PC). `Socket error: cannot bind`: another program or a second KiFive source uses the port. `Connected, waiting for frames`: the hub is not tracking (no calibration, phones not in Track/Preview, nobody in view). The subject name on the Live Link Pose node must match (`KiFive` / `KiFive_Face`). See `unreal/KiFiveLiveLink/README.md` for more. |
| Character stays in its reference pose in the editor although the subject is green | The level's Animation Blueprints run only in Play / Simulate, or with *Update Animation in Editor* ticked on the Skeletal Mesh component (10.4). |
| Unreal: the KiFive modules *could not be compiled* | Build the project in Visual Studio 2022 (*Development Editor*) to see the errors (10.1). |
| Character faces the wrong way / twisted in Unreal | Set *Target Facing* on the retarget asset; check the Bone Map. |
| Dashboard: *"recording ... stopped: ..."* | The recording hit a write error (disk full, drive removed); tracking continued. |
| Hub log: *"nothing received for ... s while phones are online: re-creating the UDP endpoint"* | Harmless when all phones stopped at once. If it repeats while phones stream, check the network. |
| Dashboard refuses commands (HTTP 403) | It was opened through a proxy or another origin; open it directly at `http://<pc>:39580/`. |
