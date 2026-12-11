# KiFive Live Link (Unreal Engine 5.5+ plugin)

Live Link source for the **kifive** markerless multi-phone motion-capture hub. The hub streams solved
skeletons and face curves over UDP ("KFLL", `docs/SPEC.md` section 10). This plugin turns them into
Live Link subjects:

| Subject (default name) | Live Link role | Content |
|---|---|---|
| `KiFive` | Animation | 64 bones with UE5 Mannequin names (parent-relative transforms, cm), plus all curves: the ARKit face curves (`JawOpen`, `EyeBlinkLeft`, ...), `kf_contact_l`, `kf_contact_r`, `kf_confidence` |
| `KiFive_Face` | Basic | the ARKit face curves only |

The plugin contains:

* **KiFive Live Link source**: a "KiFive" entry in the Live Link window's **+ Source** menu (UDP port and
  bind address). It creates one Live Link subject per KFLL subject, pushes static data only when the
  hub's skeleton/curve layout changes, drops frames that do not match the current layout, removes
  subjects that were silent for 5 s and shows a status such as `Receiving 60 Hz (2 subjects)`.
* **Add KiFive Live Link Source** Blueprint node, for packaged games (no editor UI).
* **KiFive Humanoid Retarget Asset**: a retarget asset for the **Live Link Pose** node that drives a
  UE5 Mannequin, a MetaHuman body or any humanoid rig directly, without an IK Retargeter.

Modules: `KiFiveLiveLink` (Runtime: source, settings, factory, Blueprint library, retarget asset) and
`KiFiveLiveLinkEditor` (Editor: the creation panel). The plugin depends on Epic's **Live Link**
plugin, which it enables automatically.

## Install

1. Copy this folder to `<YourProject>/Plugins/KiFiveLiveLink/` (so that
   `<YourProject>/Plugins/KiFiveLiveLink/KiFiveLiveLink.uplugin` exists).
2. The project must be a C++ project, or Unreal must be able to build the plugin for it: open the
   `.uproject`; Unreal offers to build the missing modules (needs Visual Studio 2022 / the platform
   toolchain). Alternatively build from the IDE (`Development Editor`).
3. Check **Edit > Plugins > Animation > KiFive Live Link** is enabled (it is enabled by default) and
   restart the editor if asked.

Tested here: only the engine-independent core (see "Tests" below). The Unreal glue targets the
UE 5.5 / 5.6 / 5.7 APIs documented in `docs/research/ue-livelink.md`, with `!UE_VERSION_OLDER_THAN`
guards for version differences; the signatures it uses were checked against the 5.5, 5.6 and 5.7
engine source, but the plugin has not been compiled with Unreal Build Tool or run in the editor yet.

**If the build fails** (Unreal says the modules could not be compiled): close the editor,
right-click the `.uproject` > *Generate Visual Studio project files*, open the `.sln` in Visual
Studio 2022, build the *Development Editor* / *Win64* configuration and read the errors in the
*Error List* / *Output* window (the editor log is in `<YourProject>/Saved/Logs/`). Please report
them with the engine version.

## Add the source

1. Start the hub (`kifive-hub run`). By default its Live Link output sends KFLL to `127.0.0.1:39600`;
   if Unreal runs on another PC, set the hub's Live Link output host to that PC's IP (hub
   configuration, `hub.toml`).
2. In Unreal: **Window > Virtual Production > Live Link** (or **Window > Live Link**), **+ Source >
   KiFive**, keep port `39600` and bind address `0.0.0.0` (all network interfaces; `127.0.0.1` accepts
   only local traffic), press **Add**.
3. The subjects `KiFive` and `KiFive_Face` appear within one second (the hub repeats its STATIC packet
   every second; frames that arrive before it are dropped). The source status shows the frame rate.

Selecting the source shows its settings: port, bind address (editing them rebinds the socket),
subject timeout (default 5 s) and, under *Advanced*, **Use Hub Timestamps** (off by default: frames
are stamped with their receive time, as `docs/SPEC.md` specifies; on: they carry the hub's pose time
and Live Link estimates the clock offset, which removes network jitter from the frame spacing).

**Presets.** *Presets > Save As Preset* stores the source with its ConnectionString, so the preset
(or the project's *Default Live Link Preset*, or `-ExecCmds="LiveLink.Preset.Apply Preset=/Game/..."`)
recreates it - also in packaged builds, because the factory lives in the runtime module.
ConnectionString format: `Port=39600;BindAddress=0.0.0.0` (keys case-insensitive, `;` or `,`
separators, unknown keys ignored; `39600`, `0.0.0.0` and `0.0.0.0:39600` are accepted too).

**Packaged games / Blueprint.** Call **Add KiFive Live Link Source** (category *KiFive | Live Link*,
inputs `Port`, `Bind Address`) e.g. in BeginPlay; it returns a Live Link source handle you can pass to
Live Link's *Remove Source* or *Is Source Still Valid*. Calling it again is safe: Live Link keeps its
sources until they are removed (also across PIE sessions and level loads), so if a KiFive source on
the same port and bind address already exists - from an earlier call, the **+ Source** menu or a
preset - the node adds nothing and returns that source's handle. A source that was removed, or moved
to another port in its settings, does not count. Because every caller then shares one source,
*Remove Source* on the handle removes it for all of them. Call it in EndPlay only if the port should be
freed when play ends; the next BeginPlay then adds a fresh source, which binds the port once the
removed one has released it (it retries every 2 s).

## Drive a character

### Option 1 - KiFive Humanoid Retarget Asset (direct, no IK Retargeter)

For UE5 Mannequin (`SKM_Manny`/`SKM_Quinn`), MetaHuman bodies and other humanoids:

1. Create an Animation Blueprint for the character's skeleton.
2. In the AnimGraph: **Live Link Pose** -> **Output Pose**. Set *Live Link Subject Name* = `KiFive`.
3. Set the node's **Retarget Asset** to **KiFive Humanoid Retarget Asset**.
4. For a rig with other bone names, create a Blueprint class with parent *KiFive Humanoid Retarget
   Asset* (Content Browser: *Blueprint Class > All Classes*), edit its **Bone Map** (KiFive bone name ->
   your bone name; map to `None` to skip a bone) and pick that Blueprint class on the node instead.
5. To see the character move, press **Play** or **Simulate**, or tick **Update Animation in Editor**
   on its Skeletal Mesh component. A character placed in the level does not run its Animation
   Blueprint in the editor viewport otherwise and stays in its reference pose, although the subject
   is green in the Live Link window. The Animation Blueprint editor's preview also shows the live
   pose.

What it does (the math is in `Source/KiFiveLiveLink/Private/Core/KiFiveRetarget.h`):

* maps KiFive bones to target bones (default: same names; Manny and MetaHuman use KiFive's names);
* detects which way the target faces from its thighs (option *Target Facing* to force +Y/+X/-Y/-X);
* builds a T-pose from the target's reference pose (Manny's A-pose, for example) by swinging every
  mapped bone toward the KiFive rest direction, parents first, and twisting the forearms so the palms
  face down like KiFive's rest pose (*Align Palms*). Metacarpals keep the character's own palm shape
  (*Bones Keeping Reference Direction*, advanced);
* every frame sets `component rotation(target bone) = G_kifive(bone) * T-pose rotation(target bone)`,
  where `G_kifive` is the bone's rotation away from the KiFive T-pose, so bone axes, A-pose vs T-pose
  and facing differences do not matter;
* leaves unmapped bones (twist, corrective, IK bones) at their input/reference local transform;
* moves the pelvis with the KiFive pelvis, scaled by target hip height / KiFive hip height
  (*Translate Pelvis*, *Pelvis Scale Override*);
* passes curves through (*Apply Curves*).

Limits: no foot IK on the target (feet follow the solved leg rotations; the hub already locks feet in
contact on the KiFive skeleton), finger tips/head/toes keep the reference curl relative to their
parents (KiFive has no tip bones), and twist bones are not driven (add a Control Rig / post-process
AnimBP if your character needs them).

### Option 2 - KiFive skeleton as source mesh + IK Retargeter

Gives full IK Retargeter control (retarget poses, chain settings, IK):

1. Export the KiFive skeleton from the hub: `kifive-hub export-skeleton` (writes `KiFive.glb`).
2. Import `KiFive.glb` into Unreal (drag into the Content Browser; Interchange glTF import). It becomes
   a Skeletal Mesh whose bones carry the Mannequin names and whose reference pose equals the streamed
   rest pose (T-pose, identity bone frames, facing +Y like Manny).
3. Make an Animation Blueprint for the imported KiFive skeleton: **Live Link Pose** (`KiFive`, default
   Retarget Asset) -> **Output Pose**. Because the stream uses the same bones, axes and proportions as
   the mesh, the default remap asset is exact.
4. Put this KiFive mesh on your actor (hidden; set *Visibility Based Anim Tick Option* to *Always Tick
   Pose and Refresh Bones*), attach your character mesh to it and give the character an Animation
   Blueprint with **Retarget Pose From Mesh** (source = the parent/KiFive mesh component, IK Retargeter
   asset = see below).
5. IK Retargeter: create IK Rigs for the KiFive mesh and for your character (*Auto Create Retarget
   Chains*: the KiFive mesh is recognised as "UE5 Mannequin"), create an IK Retargeter between them and
   align the retarget poses (*Auto Align*), since KiFive is a T-pose and most characters are not.
6. As in option 1, press **Play** / **Simulate** or tick **Update Animation in Editor** on both
   skeletal mesh components to see the character move.

### Face curves

The curves use the ARKit blendshape names in the PascalCase form Unreal and Live Link Face use
(`EyeBlinkLeft`, `JawOpen`, `MouthSmileLeft`, ... - *Left* is the subject's left), so MetaHuman and
ARKit pose-asset setups work unchanged. The hub sends 19 of the 52 ARKit curves: jaw open, mouth
close / funnel / pucker / smile / frown / stretch, eye blink / wide, brow inner up / down / outer
up (the list is in `docs/SETUP.md` section 10.6). There is no gaze, cheek, nose or tongue curve and
no `HeadYaw` / `HeadPitch` / `HeadRoll`: the head rotates with the `KiFive` subject's bones.

* **MetaHuman face**: in the face AnimBP use the Live Link Face ARKit path with subject `KiFive_Face`
  (Basic role, curves only), or a Live Link Pose node with subject `KiFive_Face` feeding the ARKit
  mapping pose asset (`mh_arkit_mapping_pose`). On the MetaHuman Blueprint (*Live Link* section) set
  the face subject (*LLink Face Subj*) to `KiFive_Face` and leave the head-rotation option (*LLink
  Face Head*) off.
* **Any mesh with ARKit morph targets**: a Live Link Pose node on `KiFive_Face`; curves whose names
  match morph targets drive them when the curve is flagged as a morph target curve (check the
  Skeleton's *Anim Curves* tab).
* In the Event Graph, **Get Curve Value** reads any curve, e.g. `kf_contact_l` / `kf_contact_r` (1 when
  the foot is planted) and `kf_confidence`.

## Troubleshooting

| Symptom | Check |
|---|---|
| Status `Waiting for data on 0.0.0.0:39600` | Is the hub running with the Live Link output on? Same port on both sides? Hub host set to this PC's IP when they are different machines? Windows firewall: allow inbound UDP 39600 for UnrealEditor.exe (the first-run firewall prompt may have been dismissed; it must allow *Private* networks). |
| Status `Socket error: cannot bind ...` | Another program or a second KiFive source uses the port (the *Add KiFive Live Link Source* node never adds a second source on the same endpoint, but the **+ Source** menu does). Remove the duplicate source or pick another port in the source settings (the source retries every 2 s). |
| Status `Receiving invalid data (not KFLL?)` | Something else sends to this port, e.g. the VMC output (39539) or a phone stream (39500) pointed at the Live Link port. The tooltip (UE 5.6+) and the log (`LogKiFiveLiveLink`) show the decode error. |
| `Connected, waiting for frames` | STATIC packets arrive but no frames: the hub is not tracking (no calibration or no person in view). |
| Subject missing / yellow | Subjects appear after the first STATIC (<= 1 s) and turn yellow when no frame arrived for 0.5 s (Live Link setting). Subject names are configurable on the hub (defaults `KiFive`, `KiFive_Face`); the Live Link Pose node must use the same name. A subject removed by hand in the Live Link window comes back only when the source is re-created, the hub changes its layout, or the hub stops for longer than the subject timeout. |
| Motion jitters or lags | Live Link interpolates in *Engine Time* mode and deliberately lags ~1.5 frames (`LiveLink.TimedDataInput.NumFramesForSmoothOffset`). For lower latency use *Evaluation Mode = Latest* in the source settings or reduce *Engine Time Offset*; for smoother Wi-Fi streams enable *Use Hub Timestamps*. *Buffer Size (Frames)* (default 10) is plenty at 60 Hz. |
| Subject is green but the character keeps its reference pose | In the editor viewport the Animation Blueprint of a placed character runs only in Play / Simulate or with *Update Animation in Editor* ticked on its Skeletal Mesh component. |
| Character faces the wrong way / is twisted | Set *Target Facing* explicitly on the retarget asset; check the bone map; a rig whose reference pose is far from a humanoid A/T-pose may need *Bones Keeping Reference Direction*. |
| Character floats or sinks | *Pelvis Scale Override* (0 = automatic hip-height ratio). |

## Tests (no Unreal needed)

All logic that does not need Unreal lives in `Source/KiFiveLiveLink/Private/Core/` (C++17, no Unreal
headers, no exceptions/RTTI) and is unit-tested with CMake + g++/clang:

```
cmake -S unreal/KiFiveLiveLink/Tests -B build/kifive-ue-tests
cmake --build build/kifive-ue-tests -j
ctest --test-dir build/kifive-ue-tests --output-on-failure
# or: make -C unreal/KiFiveLiveLink/Tests test
```

* `KiFiveWire` - KFLL STATIC/FRAME decoding/encoding, checked byte-for-byte against
  `protocol/testvectors/` (`vectors.json` + `.bin`), and fuzzed (every truncation, every single-bit
  flip, hostile length fields, random garbage, structured random packets) under AddressSanitizer +
  UndefinedBehaviorSanitizer.
* `KiFiveSubjectRegistry` - static push policy, frame dropping, timeouts, rate, status text.
* `KiFiveConnection` - ConnectionString parsing, endpoint comparison, and the rule by which *Add
  KiFive Live Link Source* reuses an existing source instead of adding a duplicate.
* `KiFiveMath`, `KiFiveSkeleton` - quaternion/transform math, SPEC 2.1 conversions, SPEC 8 skeleton.
* `KiFiveRetarget` - (a) identical skeleton reproduces the input, (b) an A-posed, re-axed, re-faced,
  renamed target reaches the T-pose at KiFive rest, (c) rotation equivariance conjugated by the facing,
  (d) pelvis scaling; plus the real UE5 Mannequin reference pose.

## Protocol summary (KFLL v1, little-endian)

Header `KFLL`, type u8, version u8 = 1, flags u16 (ignored). STATIC (type 1): subject (u16 len + UTF-8),
static_id u32 (CRC-32 of the rest), role u8 (0 Animation, 1 Basic), bones (u8-length name + parent
i16), curves (u8-length names). FRAME (type 2): subject, static_id, frame_seq u32, timestamp_s f64,
transforms (7 x f32: tx ty tz qx qy qz qw, parent-relative, Unreal frame, cm), curve values (f32).
The receiver rejects datagrams with a wrong magic/version/type, truncated or trailing bytes, invalid
UTF-8, parents that do not precede their children, duplicate (case-insensitive) names, or a static_id
that does not match the CRC of the STATIC body.
