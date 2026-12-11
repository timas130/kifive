# VMC protocol (OSC) for kifive: spec, receivers (VRM4U / EVMC4U / VMC4UE), stdlib Python emitter

Researched 2026-12-11. Legend: **[V]** = VERIFIED (the source is named next to it), **[U]** = UNVERIFIED (from memory, or inferred without running it).

## 0. Sources actually read

| Source | What / version |
|---|---|
| VMC spec site source: `github.com/sh-akira/VirtualMotionCaptureProtocol` `docs/*.markdown` (its `docs/CNAME` = `protocol.vmc.info`), commit `c1cd77a` (2026-10-09) | `english.markdown` (= protocol.vmc.info/english), `specification.markdown`, `marionette-spec.markdown`, `performer-spec.markdown`, `Combinations.markdown`, plus the `sample/` C# senders and receivers. The spec says it is at protocol **V3.1**. |
| VRM4U `github.com/ruyo/VRM4U` master `d1279f5` (2026-12-11) | `Source/VRM4UCapture/{Public,Private}/VrmVMCObject.*`, `VRM4U_VMCSubsystem.*`, `AnimNode_VrmVMC.*`, `VRM4UCaptureEditor/Private/AnimGraphNode_VrmVMC.cpp`, `VRM4U.uplugin`, `VrmUtil.cpp`, `VrmConvertMetadata.cpp`, `VrmConvertPose.cpp`, `VrmImportUI.h`. Asset names come from `git ls-tree` and from `strings` run on the .uasset files. |
| EVMC4U `github.com/gpsnmeajp/EasyVirtualMotionCaptureForUnity` `02c81e8` (2024-08-17) | `EVMC4U/ExternalReceiver.cs` (v5.0a) |
| VMC4UE `github.com/HAL9HARUKU/VMC4UE` `b5a6cf9` (2022-11-20, v0.4.7) | `VMC4UEBlueprintFunctionLibrary.cpp`, `AnimNode_ModifyVMC4UEBones.*` |
| VMagicMirror `github.com/malaybaku/VMagicMirror` `94f3e31` | `VMCPSender.cs`, `PerfectSyncBlendShapeNames.cs` |
| UniVRM `github.com/vrm-c/UniVRM` `0c9d335` | `ExpressionPreset.cs`, `glTF_VRM_BlendShape.cs`, `Axes.cs`, `UnityExtensions.cs`, `ImporterContextSettings.cs`, `Vrm10Importer.cs`, `Vrm10HumanoidBoneSpecification.cs`, `MigrationVrmHumanoid.cs` |
| vrm-specification (raw.githubusercontent) | `VRMC_vrm-1.0/humanoid.md`, `VRMC_vrm-1.0/tpose.md`, `0.0/README.md` |
| UnityCsReference (raw.githubusercontent) | `Modules/Animation/ScriptBindings/Avatar.bindings.cs` (the `HumanBodyBones` enum) |
| OSC 1.0 spec | `https://opensoundcontrol.stanford.edu/spec-1_0.html` |
| python-osc 1.10.3 (pip) | `parsing/osc_types.py`, `osc_message_builder.py`, `osc_bundle_builder.py`. I compared bytes against my encoder (section 6). |

The session's proxy blocked these hosts, so I used the GitHub sources above in their place: `protocol.vmc.info`, `ruyo.github.io` (VRM4U manual), `hinzka.hatenablog.com` (the Perfect Sync article), `malaybaku.github.io`. The source of the protocol.vmc.info pages is the same markdown I read.

---

## 1. TL;DR for the implementer (kifive acting as a VMC Performer)

1. Send UDP to `<UE host>:39539`. The Marionette (receiver) port is 39539 by default, and VRM4U's node also defaults to 39539. Make the host and port configurable. **[V] spec + AnimNode_VrmVMC.h**
2. Use OSC 1.0. Encode **every numeric argument as float32 `f`**, never `i` or `d`. VRM4U collects floats with `UOSCManager::GetAllFloats`. EVMC4U requires `values[n] is float`, so a message carrying ints is dropped or misread (section 7.3). **[V] source**
3. Send the messages of each frame in this order:
   1. `/VMC/Ext/Root/Pos "root" 0 0 0 0 0 0 1`
   2. `/VMC/Ext/Bone/Pos <HumanBodyBones name> px py pz qx qy qz qw` for every bone you have, Hips first
   3. `/VMC/Ext/Blend/Val <name> v` for each value, followed by one `/VMC/Ext/Blend/Apply`
   4. `/VMC/Ext/OK 1`
   5. `/VMC/Ext/T <seconds>`

   **The order matters for VRM4U:** it publishes the received data to the AnimGraph only when it receives `/VMC/Ext/OK`, `/VMC/Ext/T` or `/VMC/Ext/Blend/Apply`. A sender that sends only bones shows nothing in VRM4U. **[V] VrmVMCObject.cpp**
4. Pack the messages into OSC bundles with timetag `0x0000000000000001` ("immediately"). Keep each datagram at or below about 1400 B. The spec asks for bundles within 1500 B. A full 55-bone frame is about 4.5 kB, so split it into about 4 datagrams. **[V] spec + measured**
5. Use Unity coordinates: left-handed, +Y up, +Z = the avatar's forward, +X = the avatar's right, meters. Quaternions go as `(x, y, z, w)`.
6. **Bone rotation = the bone's local rotation relative to its parent humanoid bone, on a "normalized" rig.** In a normalized rig every bone's rest (T-pose) local rotation is identity, as in VRM 0.x ("No local rotation for bone"). Compute it as `q_local = inverse(G_parent) * G_bone`, where `G` is the bone's world rotation relative to the T-pose. VRM4U writes the value straight into the UE bone's parent-space rotation. If the UE skeleton's rest rotations are not identity, enable `bIgnoreLocalRotation` on the VrmVMC node; it then retargets the value correctly (section 7.2). **[V] source**
7. Put all root motion into the **Hips local position**: Hips relative to the model root, in meters, Y up, about 0.9-1.0 m for a standing adult. Keep Root/Pos at the origin with identity rotation. VRM4U uses incoming translation only for the first humanoid bone (Hips); every other bone keeps its reference-pose offset. EVMC4U (by default) and VMC4UE do apply each bone's local position, so send sensible offsets in meters for the other bones too. **[V] source**
8. Facial values:
   - Send the VRM0 preset names `A I U E O Blink Blink_L Blink_R Joy Angry Sorrow Fun`. The spec makes VRM0 names the mandatory default. The VRM1 names (`aa ih ou ee oh blink blinkLeft blinkRight happy angry sad relaxed surprised`) are an option.
   - For Perfect Sync models, send the 52 ARKit names in **PascalCase** (`JawOpen`, `EyeBlinkLeft`, …).
   - Send 0 explicitly to release an expression: VRM4U keeps the last value of every name forever.

---

## 2. VMC spec: Performer → Marionette messages

Spec notation: `/Address (Type){Value}`. Strings are UTF-8. "Unknown addresses and too many arguments should be ignored." Too few arguments, or a wrong type, means the message is ignored. **[V] english.markdown**

| Address | Args (exact order and type) | Ver | Notes |
|---|---|---|---|
| `/VMC/Ext/OK` | `(int)loaded` | base | 0 = not loaded, 1 = loaded. It says whether bone info is being sent. |
| `/VMC/Ext/OK` | `(int)loaded (int)calibrationState (int)calibrationMode` | V2.5 | state: 0 Uncalibrated, 1 WaitingForCalibrating, 2 Calibrating, 3 Calibrated. mode: 0 Normal, 1 MR Normal, 2 MR Floor fix. |
| `/VMC/Ext/OK` | `+ (int)trackingStatus` | V2.7 | 1 OK, 0 Bad. "not implemented in Virtual Motion Capture". |
| `/VMC/Ext/T` | `(float)time` | base | The sender's relative time in seconds (the samples send Unity `Time.time`). Used mainly as a liveness check. |
| `/VMC/Ext/Root/Pos` | `(string)name (float)p.x p.y p.z (float)q.x q.y q.z q.w` | V2.0 | Absolute pose of the model root. **name is fixed to `"root"`** (JP spec: 「nameは"root"固定」). "It is recommended to treat it as a Local posture on the receiving side." |
| `/VMC/Ext/Root/Pos` | `+ (float)s.x s.y s.z (float)o.x o.y o.z` | V2.1 | MR scale and MR offset. Do **not** send these unless you mean them: VRM4U applies `s` as the root bone's scale. |
| `/VMC/Ext/Bone/Pos` | `(string)name (float)p.x p.y p.z (float)q.x q.y q.z q.w` | base | "name is HumanBodyBones type name (UnityEngine)". JP: 「モデルのBoneのLocal姿勢」 (the bone's local pose). "All HumanBodyBones will be sent (include eye and finger bones)". |
| `/VMC/Ext/Blend/Val` | `(string)name (float)value` | base | BlendShapeProxy value. **Case-sensitive** per spec; lenient receivers such as EVMC4U ignore case. |
| `/VMC/Ext/Blend/Apply` | (no args) | base | "After all have been sent, apply will be sent." (UniVRM's AccumulateValue then Apply.) |
| `/VMC/Ext/Cam` | `(string)name (float)p.xyz (float)q.xyzw (float)fov` | V2.1 | Camera. |
| `/VMC/Ext/Con` | `(int)active (string)name (int)IsLeft (int)IsTouch (int)IsAxis (float)Axis.x y z` | V2.1 | Controller input. active: 1 press, 0 release, 2 axis change. |
| `/VMC/Ext/Key` | `(int)active (string)name (int)keycode` | V2.1 | Keyboard. |
| `/VMC/Ext/Midi/Note` | `(int)active (int)channel (int)note (float)velocity` | V2.2 | |
| `/VMC/Ext/Midi/CC/Val` | `(int)knob (float)value` | V2.2 | |
| `/VMC/Ext/Midi/CC/Bit` | `(int)knob (int)active` | V2.2 | |
| `/VMC/Ext/Hmd/Pos`, `/VMC/Ext/Con/Pos`, `/VMC/Ext/Tra/Pos` | `(string)serial (float)p.xyz (float)q.xyzw` | V2.2 | Device poses at avatar scale. |
| `/VMC/Ext/Hmd/Pos/Local`, `/Con/Pos/Local`, `/Tra/Pos/Local` | same | V2.3 | Raw device scale. |
| `/VMC/Ext/Rcv` | `(int)enable (int)port [(string)IP]` | V2.4 / V2.7 | Low frequency. |
| `/VMC/Ext/Light` | `(string)name (float)p.xyz (float)q.xyzw (float)r g b a` | V2.4 | |
| `/VMC/Ext/VRM` | `(string)path (string)title [(string)hash]` | V2.4 / V2.7 | Local VRM path. |
| `/VMC/Ext/Remote` | `(string)service (string)json` | V3.0 | |
| `/VMC/Ext/Opt` | `(string)option` | V2.4 | |
| `/VMC/Ext/Setting/Color` | `(float)r g b a` | V2.4 | |
| `/VMC/Ext/Setting/Win` | `(int)IsTopMost (int)IsTransparent (int)WindowClickThrough (int)HideBorder` | V2.4 | |
| `/VMC/Ext/Config` | `(string)path` | V2.5 | |
| `/VMC/Thru/<any>/<any>` | `(string)arg1 [(float or int)arg2]` | V2.6 | Vendor pass-through. |

Messages in the other direction (Marionette or Assistant → Performer, received on 39540), for completeness:
- `/VMC/Ext/Set/Period (int)Status Root Bone BlendShape Camera Devices`: send interval as 1/x frames.
- `/VMC/Ext/Set/Eye (int)enable (float)p.xyz`: head-relative since V2.8.
- `/VMC/Ext/Set/Req`, `/VMC/Ext/Set/Res (string)`.
- `/VMC/Ext/Set/Calib/Ready`, `/VMC/Ext/Set/Calib/Exec (int)mode`.
- `/VMC/Ext/Set/Config (string)`, `/VMC/Ext/Set/Shortcut (string)` (V3.1).
- Device poses, Blend/Val and Apply, Cam, Light, Midi CC.

**[V] english.markdown / performer-spec.markdown**

**Roles and ports [V]:**
- **Marionette** = receiver/renderer (EVMC4U, VMC4UE, VRM4U). It is "commonly port 39539".
- **Performer** = sends all bones (VMC app, VSeeFace, MocapForAll, TDPT; and **kifive**). It sends to 39539 and listens on 39540 for Assistants.
- **Assistant** sends partial data (face and so on) to the Performer on 39540.
- The spec recommends making ports configurable "for user experience". The JP spec warns that connecting an Assistant directly to a Marionette usually lacks data.

**Transport rules [V]:**
- OSC over UDP, one direction.
- "Packets may be bundled."
- JP spec: 「パケットは適切な範囲(1500byte以内)でbundle化されており、受信者は適切に扱う必要があります」 ("packets are bundled within an appropriate range (≤1500 bytes)").
- "The transmission period is undefined". Senders should make the period adjustable or send at a sufficiently low rate. Receivers may discard what they don't need.

**Send rate:** nothing is mandated. The reference senders send once per rendered frame (Unity `LateUpdate`, about 60 Hz). **[V] samples**
- EVMC4U counts `/VMC/Ext/T` messages per rendered frame. Its `PacktLimiter` (default on, `PACKET_LIMIT_MAX = 30`) drops packets when more than 30 T-frames arrive within one rendered frame. **[V] ExternalReceiver.cs**
- Recommendation: send at the solver rate (30-60 Hz) with exactly one `/VMC/Ext/T` per frame.

**Reference sender behaviour [V] sample/VRM0/SampleBonesSendBundle.cs, sample/VRM1/SampleBonesSendBundle.cs:**
- Root/Pos sends `Model.transform.position/rotation`.
- All 55 bones go into ONE bundle as `animator.GetBoneTransform(bone).localPosition / localRotation`. The VRM1 sample uses `vrmRoot.Humanoid.GetBoneTransform` (non-normalized).
- The blend values go into one bundle that ends with `/VMC/Ext/Blend/Apply`.
- Then `/VMC/Ext/OK 1` (or 0 when no model is loaded), then `/VMC/Ext/T Time.time`.
- Note: the sample's single bundle (about 4.5 kB) itself exceeds the 1500 B guidance. It works on localhost.

---

## 3. Coordinate system and the meaning of bone pos and rot

### 3.1 What the spec says [V]
- Bone/Pos: the JP spec says 「モデルのBoneのLocal姿勢」, i.e. the **local** (parent-relative) transform of the Unity bone Transform: `Transform.localPosition` and `Transform.localRotation` (samples).
- Root/Pos: the absolute pose of the model root object.
- The VRM1 notice (english.markdown, verbatim): *"In VRM1, there are normalized bone poses controlled by ControlRig and original bone poses … The recommended approach as VMCProtocol is to use **non-normalized (original)** bone information without ControlRig applied. (This is the pose obtained with instance.Humanoid.GetBoneTransform) While it is not prohibited to send normalized bones (instance.Runtime.ControlRig.GetBoneTransform), it is not recommended. If you choose to do so, handle it as an option setting that is disabled by default."*
- VRM 0.x spec rules, verbatim from vrm-specification `0.0/README.md`: "Model faces towards -Z direction", "Model hierarchy is T-Pose", "**No local rotation for bone**", "No scale for bone". So for VRM0 models (the large majority in the VMC ecosystem), "original" and "normalized" local rotations are the same thing: identity at T-pose.
- VRM 1.0 (`tpose.md`): T-pose faces +Z in glTF. Arms, hands and four fingers lie along the X axis with palms facing -Y. Thumbs are at 45° between X and +Z. Node transforms only need a positive uniform scale; **rest local rotations are allowed** in VRM1.

### 3.2 Unity frame [V]
- Unity is left-handed, +Y up. UniVRM imports VRM0 with `Axes.Z` (ReverseZ is the default in `ImporterContextSettings`) and VRM1 with `Axes.X` (`Vrm10Importer`: `new ImporterContextSettings(false, Axes.X)`).
- Either way the avatar faces **+Z in Unity**, so in Unity **+X is the avatar's right and -X its left** (LeftUpperArm points to -X in T-pose).
- Units are meters. Quaternions are Unity `Quaternion(x, y, z, w)`, a Hamilton product (`a*b` applies b first), and `localRotation = Inverse(parent.rotation) * rotation`.

### 3.3 What receivers do with it [V source]

**EVMC4U:**
- `t.localPosition = pos` (if `BonePositionSynchronize`, default **true**) and `t.localRotation = rot` (always).
- Root goes to `RootPositionTransform.localPosition` and `RootRotationTransform.localRotation` (defaults on).
- Per-bone "CutBone*" options exist. By default it cuts nothing (`CutBonesEnable=false`).

**VRM4U** (`VrmVMCObject.cpp`), converting Unity to UE:
```cpp
t.SetLocation(FVector(-curve[0], curve[2], curve[1]) * 100.f);   // m -> cm, (x,y,z)->(-x,z,y)
t.SetRotation(FQuat(-curve[3], curve[5], curve[4], curve[6]));    // (qx,qy,qz,qw)->(-qx,qz,qy,qw)
if (curve.Num() >= 10) t.SetScale3D(FVector(curve[7], curve[9], curve[8]));
```
Then `AnimNode_VrmVMC`:
- Default `bIgnoreLocalRotation=false`: the rotation becomes the UE bone's **parent-space rotation as is**. Translation comes from the ref pose, except for the first matched humanoid bone (Hips).
- `bIgnoreLocalRotation=true` retargets it as a normalized-rig rotation (section 7.2).

**VMC4UE** uses the same mapping: `Location = (-x, z, y)*100`, `Rotation = (-qx, qz, qy, qw)`. It applies **both** the incoming local location and rotation to every mapped bone: `FTransform(Rotation, Location)`.

The Unity→UE map `M = [[-1,0,0],[0,0,1],[0,1,0]]` has det = +1 (both systems are left-handed). It sends Unity +Z (avatar forward) to UE +Y, which matches UE skeletal-mesh convention (mannequin faces +Y). Avatar left (Unity -X) goes to UE +X.

### 3.4 Conversions numerically verified (scipy, 2000 random quats each; `vmc/check_axes.py`) [V]

| From → to | Position | Quaternion (x, y, z, w) | det M |
|---|---|---|---|
| Unity → UE (VRM4U / VMC4UE) | `(-x, z, y)*100` | `(-qx, qz, qy, qw)` | +1 |
| UE (cm, Z-up, avatar faces +Y) → Unity | `(-X, Z, Y)/100` | `(-qx, qz, qy, qw)` (an involution) | +1 |
| **RH Z-up hub (X = avatar right, Y = avatar forward, Z up) → Unity** | `(x, z, y)` | `(-qx, -qz, -qy, qw)` | -1 |
| glTF/VRM1 (RH Y-up, avatar faces +Z, +X = avatar left) → Unity (ReverseX) | `(-x, y, z)` | `(qx, -qy, -qz, qw)` | -1 |
| glTF/VRM0 (avatar faces -Z) → Unity (ReverseZ) | `(x, y, -z)` | `(-qx, -qy, qz, qw)` | -1 |

General rule for any basis change `p' = M p` (M orthonormal, det ±1): `R' = M R Mᵀ`, which is always a proper rotation. In quaternion form: `q' = (det(M)·M·q_vec, q_w)`. I also checked that `local = inv(Rparent)*Rchild` commutes with the basis change, so you may compute locals in the hub frame and convert afterwards. **[V]**

### 3.5 Recommended kifive computation (normalized-rig convention)
For every bone `b` with VMC parent `p` (section 4 hierarchy), working in the hub frame and converting at the end:

1. `G_b` = the world rotation that takes bone b from its **T-pose orientation** to the current orientation, where the T-pose follows the VRM T-pose definition above. In the T-pose all `G = I`, the avatar faces hub "forward" and the arms lie along the hub left/right axis.
2. `q_b(local) = G_p⁻¹ · G_b`. For Hips, `q_hips = G_hips` (Root/Pos is identity).
3. Positions:
   - `Hips.pos` = hips joint position relative to the floor origin, in meters.
   - Other bones: `pos` = constant rest offset from the parent joint, expressed in the parent's rest frame (identity rest, so world axes), in meters. VRM4U ignores these. EVMC4U and VMC4UE apply them and therefore re-proportion the avatar to the actor's bone lengths. Option: load the target VRM's rest offsets from a JSON or config.
4. Convert positions and quaternions to Unity with the table above. Normalize the quaternions.

This matches VRM0 models exactly and non-normalized VRM1 models via VRM4U `bIgnoreLocalRotation=true`. Sending true VRM1 "original" rotations would require knowing the target model's rest rotations, which a mocap source does not know.

```python
# hub RH Z-up (X=actor right, Y=actor forward, Z=up)  ->  Unity
import numpy as np
from scipy.spatial.transform import Rotation as R
def pos_to_unity(p):            # meters
    return (float(p[0]), float(p[2]), float(p[1]))
def quat_to_unity(q_xyzw):      # scipy as_quat() order
    x, y, z, w = q_xyzw
    return (-float(x), -float(z), -float(y), float(w))
def local_rot(G_parent: R, G_bone: R) -> R:
    return G_parent.inv() * G_bone   # same convention as Unity Inverse(parent)*child
```

---

## 4. Bone names (Unity `HumanBodyBones`) and hierarchy

Enum values are **[V]** from UnityCsReference `Avatar.bindings.cs`. Send `bone.ToString()`; matching is case-sensitive in strict receivers. EVMC4U uses `HumanBodyBonesTryParse`. VRM4U compares the name **case-insensitively** with the VRM humanoid bone names (`hips`, `leftUpperArm`, …). Do **not** send `LastBone` (55): samples skip it and receivers ignore it.

Parents follow the VRM 1.0 humanoid spec (`humanoid.md`, **[V]**): "If no non-essential parent bone exists, look for the parent bone of the parent bone." Bones in parentheses are optional in VRM (VRM 0.x requires chest and neck).

| # | Name | Parent | | # | Name | Parent |
|---|---|---|---|---|---|---|
| 0 | Hips | (root) | | 24 | LeftThumbProximal | LeftHand |
| 7 | Spine | Hips | | 25 | LeftThumbIntermediate | LeftThumbProximal |
| 8 | Chest (opt) | Spine | | 26 | LeftThumbDistal | LeftThumbIntermediate |
| 54 | UpperChest (opt) | Chest | | 27 | LeftIndexProximal | LeftHand |
| 9 | Neck (opt) | UpperChest, else Chest | | 28 | LeftIndexIntermediate | LeftIndexProximal |
| 10 | Head | Neck | | 29 | LeftIndexDistal | LeftIndexIntermediate |
| 21 | LeftEye (opt) | Head | | 30 | LeftMiddleProximal | LeftHand |
| 22 | RightEye (opt) | Head | | 31 | LeftMiddleIntermediate | LeftMiddleProximal |
| 23 | Jaw (opt) | Head | | 32 | LeftMiddleDistal | LeftMiddleIntermediate |
| 11 | LeftShoulder (opt) | UpperChest, else Chest | | 33 | LeftRingProximal | LeftHand |
| 13 | LeftUpperArm | LeftShoulder, else (Upper)Chest | | 34 | LeftRingIntermediate | LeftRingProximal |
| 15 | LeftLowerArm | LeftUpperArm | | 35 | LeftRingDistal | LeftRingIntermediate |
| 17 | LeftHand | LeftLowerArm | | 36 | LeftLittleProximal | LeftHand |
| 12 | RightShoulder (opt) | UpperChest, else Chest | | 37 | LeftLittleIntermediate | LeftLittleProximal |
| 14 | RightUpperArm | RightShoulder, else (Upper)Chest | | 38 | LeftLittleDistal | LeftLittleIntermediate |
| 16 | RightLowerArm | RightUpperArm | | 39-41 | RightThumbProximal / Intermediate / Distal | RightHand chain |
| 18 | RightHand | RightLowerArm | | 42-44 | RightIndexProximal / Intermediate / Distal | RightHand chain |
| 1 | LeftUpperLeg | Hips | | 45-47 | RightMiddleProximal / Intermediate / Distal | RightHand chain |
| 3 | LeftLowerLeg | LeftUpperLeg | | 48-50 | RightRingProximal / Intermediate / Distal | RightHand chain |
| 5 | LeftFoot | LeftLowerLeg | | 51-53 | RightLittleProximal / Intermediate / Distal | RightHand chain |
| 19 | LeftToes (opt) | LeftFoot | | 55 | LastBone | (sentinel, never send) |
| 2 | RightUpperLeg | Hips | | | | |
| 4 | RightLowerLeg | RightUpperLeg | | | | |
| 6 | RightFoot | RightLowerLeg | | | | |
| 20 | RightToes (opt) | RightFoot | | | | |

Notes:
- **VRM0 ↔ Unity names:** the same strings with the first letter lowered (`LeftUpperArm` ↔ `leftUpperArm`). VRM4U's `vrm_humanoid_bone_list` is exactly the Unity enum order in lowerCamel **[V] VrmUtil.cpp**.
- **VRM1 thumb renaming [V] UniVRM `Vrm10HumanoidBoneSpecification.cs`, `MigrationVrmHumanoid.cs`:**

  | Unity `HumanBodyBones` | VRM 1.0 bone |
  |---|---|
  | `LeftThumbProximal` | `leftThumbMetacarpal` |
  | `LeftThumbIntermediate` | `leftThumbProximal` |
  | `LeftThumbDistal` | `leftThumbDistal` |

  The right hand is the same. VMC always uses the Unity names. **VRM4U pitfall:** for a VRM1-imported model the humanoid table keys are VRM1 names, and VRM4U matches by name without translating. So `LeftThumbProximal` data lands on the VRM1 `leftThumbProximal` (the 2nd joint), `LeftThumbIntermediate` is dropped, and the metacarpal gets nothing (inferred from source, **[V]** code path). Options: re-import the VRM1 model as VRM0, or offer an optional "VRM1 thumb names" sender mode. Strict receivers ignore unknown names such as `LeftThumbMetacarpal`.
- **Optional-bone mismatch:** local rotations are relative to the parent *that exists in the target*. Recommended default for a model-agnostic sender:
  - Do **not** send UpperChest. Fold its rotation into Chest and compute Neck and Shoulders relative to Chest. A target that has UpperChest then keeps it at rest (identity), which gives the same world result.
  - Likewise, if you don't solve Shoulders, compute UpperArm relative to Chest and either send `LeftShoulder` as identity or omit it.
- VRM4U's internal `vrm_humanoid_parent_list` parents shoulders to `chest` and neck to `chest`, a simplified table. Its AnimNode uses the real UE skeleton parent instead. **[V] VrmUtil.cpp / AnimNode_VrmVMC.cpp**

---

## 5. Blendshape and expression names

### 5.1 Presets [V]

VRM 0.x `BlendShapePreset` (UniVRM `glTF_VRM_BlendShape.cs`):
`Unknown, Neutral, A, I, U, E, O, Blink, Joy, Angry, Sorrow, Fun, LookUp, LookDown, LookLeft, LookRight, Blink_L, Blink_R`.
VMC senders send `Preset.ToString()` for preset clips, and the clip's `BlendShapeName` for custom (Unknown) clips.

VRM 1.0 `ExpressionPreset` (UniVRM `ExpressionPreset.cs`):
`custom, happy, angry, sad, relaxed, surprised, aa, ih, ou, ee, oh, blink, blinkLeft, blinkRight, lookUp, lookDown, lookLeft, lookRight, neutral`.

Spec mapping table (VRM0 → VRM1):

| VRM0 | VRM1 |
|---|---|
| Joy | happy |
| Angry | angry |
| Sorrow | sad |
| Fun | relaxed |
| A | aa |
| I | ih |
| U | ou |
| E | ee |
| O | oh |
| Blink_L | blinkLeft |
| Blink_R | blinkRight |

`Blink` ↔ `blink` and `Neutral` ↔ `neutral` differ only in case. `surprised` has no VRM0 preset.

Spec rule: "Senders using VRM1 system must implement transmission in VRM0 format. However, it is recommended to prepare transmission in VRM1 format as an option. Recipients using VRM1 system should convert to VRM1 format … when receiving in VRM0 format." Names are **case-sensitive** per spec. **[V] english.markdown**

### 5.2 Perfect Sync (ARKit 52) [V names]
The VRM-side clip names are the ARKit names in **PascalCase**; the VMC spec links Unity's `ARKitBlendShapeLocation` enum. The same list appears in VMagicMirror `PerfectSyncBlendShapeNames.cs` and VRM4U `VrmConvertPose.cpp::GetPerfectSyncPoseNames`:
```
EyeBlinkLeft EyeLookDownLeft EyeLookInLeft EyeLookOutLeft EyeLookUpLeft EyeSquintLeft EyeWideLeft
EyeBlinkRight EyeLookDownRight EyeLookInRight EyeLookOutRight EyeLookUpRight EyeSquintRight EyeWideRight
JawForward JawLeft JawRight JawOpen
MouthClose MouthFunnel MouthPucker MouthLeft MouthRight MouthSmileLeft MouthSmileRight MouthFrownLeft MouthFrownRight
MouthDimpleLeft MouthDimpleRight MouthStretchLeft MouthStretchRight MouthRollLower MouthRollUpper MouthShrugLower MouthShrugUpper
MouthPressLeft MouthPressRight MouthLowerDownLeft MouthLowerDownRight MouthUpperUpLeft MouthUpperUpRight
BrowDownLeft BrowDownRight BrowInnerUp BrowOuterUpLeft BrowOuterUpRight
CheekPuff CheekSquintLeft CheekSquintRight NoseSneerLeft NoseSneerRight TongueOut
```
Apple's raw ARKit names are the same in lowerCamel (`jawOpen`, `eyeBlinkLeft`) **[U]**.

Do ARKit names pass through VMC? Yes: they are just `/VMC/Ext/Blend/Val` names. They work only if the receiving model has clips or morphs with those names:
- **EVMC4U** registers every clip (preset → `Preset.ToString()`, custom → `BlendShapeName`) lowercased, so the match is **case-insensitive** **[V]**. If there is no direct match it aliases VRM0↔VRM1 names (`happy↔joy`, `aa↔a`, `blinkleft↔blink_l`, …) for both VRM0 and VRM1 models **[V] ExternalReceiver.cs SetBlend**. Unknown names are ignored.
- **VRM4U** (UE ≥ 5.3 path) **[V] AnimNode_VrmVMC.cpp**:
  - If `bApplyPerfectSync` (default true) and the key **contains** `"BlendShape."`, it chops the first 11 characters (`RightChopInline(11)`).
  - Then it looks for a **morph target** with that name, **case-insensitive**. If found it sets curve `<morph name>` (direct morph drive). Otherwise it sets an **animation curve** named exactly as the key.
  - At import VRM4U builds a face PoseAsset `POSE_face_<file>`. Its pose names are the model's VRM expression names (VRM0 group `name`, VRM1 preset key such as `happy`, `aa`) plus the 52 PascalCase Perfect Sync names and `HeadYaw/HeadPitch/HeadRoll`, `LeftEyeYaw…`. Fallbacks: `EyeBlinkLeft→Blink_L`, `EyeBlinkRight→Blink_R`, `JawOpen→A` when the morph is missing **[V] VrmConvertPose.cpp**.
  - The curves drive faces only if the AnimBP evaluates that pose asset. VRM4U's VMC sample ABP has a `ModifyCurve` node **[U exact wiring]**.
  - VRM4U does **no** VRM0↔VRM1 name aliasing in the VMC path. Send the names your target model uses, or both sets.
  - `CurveData` is never cleared between frames, so **send explicit 0** to release.
- **VMC4UE** stores names verbatim (`FutureBlendShapes` → `CurrentBlendShapes` on Apply). Mapping to morphs goes through its VRMMapping asset.

Recommended kifive face output:
- Always send the VRM0 set `A I U E O Blink Blink_L Blink_R` (plus `Joy Angry Sorrow Fun` if you estimate them), followed by `Apply`.
- Optionally send the PascalCase ARKit 52.
- Optionally send the VRM1 set (config flag).

---

## 6. OSC 1.0 binary encoding (to hand-roll the encoder)

**[V] OSC 1.0 spec text:**
- *int32*: 32-bit big-endian two's complement. *float32*: 32-bit big-endian IEEE 754. *OSC-timetag*: 64-bit big-endian fixed point (NTP).
- *OSC-string*: "A sequence of non-null ASCII characters followed by a null, followed by 0-3 additional null characters to make the total number of bits a multiple of 32." Consequently there is **always ≥1 NUL**: a 4-byte string takes 8 bytes. VMC uses UTF-8 here; python-osc does the same.
- *OSC-blob*: int32 size + bytes + 0-3 pad.
- Message = Address Pattern (OSC-string starting `/`) + Type Tag String (OSC-string starting `,`: `i`, `f`, `s`, `b`, optional `h t d S c r m T F N I [ ]`) + arguments in order.
- A message with no args still carries `","` padded to 4 bytes (`2c000000`).
- Bundle = OSC-string `"#bundle"` (8 bytes: `23 62 75 6e 64 6c 65 00`) + 8-byte timetag + repeated (int32 element size, element). The size is always a multiple of 4, and elements may be messages or bundles.
- The packet size is always a multiple of 4.
- Timetag `0x0000000000000001` (63 zero bits followed by a one) means **"immediately"**. A future timetag must be held until that time, so always use 1. A wall-clock timetag from an unsynced clock risks delayed dispatch on receivers that schedule (UE OSC scheduling behaviour **[U]**).
- "Messages in the same bundle are atomic"; methods are invoked in packet order.
- Characters not allowed in OSC address parts: space `#` `*` `,` `/` `?` `[` `]` `{` `}`.

**Message sizes (bytes) [V measured]:**

| Message | Size |
|---|---|
| `/VMC/Ext/Bone/Pos` | 20 (addr) + 12 (`,sfffffff`) + name(pad4, incl. NUL) + 28 = **64-84 B**. `Hips` = 68, `LeftThumbIntermediate` = 84, `Jaw` = 64 |
| `/VMC/Ext/Root/Pos "root"` | 68 |
| `/VMC/Ext/Blend/Val` | 28 + name(pad4). `Blink_L` = 36 |
| `/VMC/Ext/Blend/Apply` | 28 |
| `/VMC/Ext/OK 1` | 20 |
| `/VMC/Ext/T` | 20 |

- Each bundle element costs +4 bytes; the bundle header is 16 bytes.
- All 55 bones: 4232 B of messages; as a single bundle 4468 B.
- A full frame (root + 55 bones + 8 blends + Apply + OK + T) packed greedily: ≤1400 B gives 4 datagrams `[1400, 1380, 1380, 808]`; ≤1472 B gives 4 datagrams `[1400, 1468, 1456, 644]`.

**Max payload advice:**
- IPv4 Ethernet MTU 1500 − 20 (IP) − 8 (UDP) = **1472 B** without fragmentation **[V arithmetic]**.
- The VMC JP spec asks for bundles ≤1500 B.
- Use ≤1400 B to leave headroom for VPN, PPPoE or Wi-Fi.
- The absolute UDP/IPv4 limit is 65507 B. Oversized datagrams are IP-fragmented on a LAN, and losing any fragment loses the whole datagram. Localhost tolerates large bundles, which is why the samples get away with a single 4.5 kB bundle.

**Hex of `/VMC/Ext/Bone/Pos "Hips" 0 0.95 0 0 0 0 1` (68 B) [V]:**
```
0000  2f564d43 2f457874 2f426f6e 652f506f   /VMC/Ext/Bone/Po
0010  73000000 2c736666 66666666 66000000   s\0\0\0 ,sfffffff\0\0\0
0020  48697073 00000000 00000000 3f733333   Hips\0\0\0\0  0.0  0.95
0030  00000000 00000000 00000000 00000000   0 0 0 0
0040  3f800000                              1.0
```
Bundle head: `2362756e646c6500 0000000000000001 <int32 size> …`

**Stdlib encoder.** Verified byte-identical to python-osc 1.10.3 for all VMC message shapes: OK with 1 and 4 ints, T, Root, Bone with 4-, 3- and 22-char names, Blend/Val with ASCII and UTF-8 Japanese, Apply, and an 11-message bundle with IMMEDIATE timetag. It was also parsed back by `pythonosc.osc_bundle.OscBundle`, and 61 messages were delivered over real UDP loopback to `pythonosc.osc_server.ThreadingOSCUDPServer`. Test files: `docs/research/reference/vmc_osc.py` and `docs/research/reference/test_vmc_osc.py`.
```python
import socket, struct
_IMMEDIATE = b"\x00\x00\x00\x00\x00\x00\x00\x01"

def osc_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return b + b"\x00" * (4 - (len(b) % 4))          # 1..4 NULs, total % 4 == 0

def osc_message(address: str, *args) -> bytes:
    tags, payload = [","], []
    for a in args:
        if isinstance(a, str):   tags.append("s"); payload.append(osc_string(a))
        elif isinstance(a, bool): raise TypeError("send int 0/1")
        elif isinstance(a, int):  tags.append("i"); payload.append(struct.pack(">i", a))
        elif isinstance(a, float):tags.append("f"); payload.append(struct.pack(">f", a))
        else: raise TypeError(f"cast {type(a)} to float()/int()/str() first")  # e.g. np.float32
    return osc_string(address) + osc_string("".join(tags)) + b"".join(payload)

def osc_bundle(msgs, timetag=_IMMEDIATE) -> bytes:
    return b"#bundle\x00" + timetag + b"".join(struct.pack(">i", len(m)) + m for m in msgs)

def pack_bundles(msgs, max_bytes=1400):
    out, cur, size = [], [], 16
    for m in msgs:
        if cur and size + 4 + len(m) > max_bytes:
            out.append(osc_bundle(cur)); cur, size = [], 16
        cur.append(m); size += 4 + len(m)
    if cur: out.append(osc_bundle(cur))
    return out

def vmc_bone(name, px, py, pz, qx, qy, qz, qw):      # ALWAYS float() -> 'f'
    return osc_message("/VMC/Ext/Bone/Pos", name, *map(float, (px, py, pz, qx, qy, qz, qw)))

def send_frame(sock, addr, t, bones, blends):
    msgs = [osc_message("/VMC/Ext/Root/Pos", "root", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)]
    msgs += [vmc_bone(n, *v) for n, v in bones.items()]          # Hips first
    msgs += [osc_message("/VMC/Ext/Blend/Val", n, float(v)) for n, v in blends.items()]
    msgs += [osc_message("/VMC/Ext/Blend/Apply"),
             osc_message("/VMC/Ext/OK", 1),
             osc_message("/VMC/Ext/T", float(t))]                # OK/T LAST (VRM4U publish trigger)
    for pkt in pack_bundles(msgs):
        sock.sendto(pkt, addr)
# sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); addr = ("192.168.1.20", 39539)
```

Pitfalls:
- Python `0` is an `int`, so an un-cast `0` encodes as `i`. python-osc behaves the same way: an int becomes `i`, a float becomes `f` (never `d`) **[V] osc_message_builder.py `_get_arg_type`**.
- python-osc raises `ValueError` for `np.float32`; `np.float64` is a float subclass and passes.
- `T` as float32 loses precision over long sessions: resolution is about 8 ms after a day. Use seconds since sender start.
- Across datagrams, UDP may reorder on a LAN. A late Apply or T only delays publishing by a frame.

---

## 7. VRM4U VMC receiver in UE5 (and VMC4UE)

### 7.1 Setup [V from source and asset names; editor UI wording U]
1. **Enable the VRM4U plugin.** Its `.uplugin` lists `"Plugins": [{"Name":"OSC","Enabled":true}, {"Name":"IKRig",...}]`, so Epic's **OSC** plugin is pulled in automatically. Module `VRM4UCapture` (Runtime) depends on `OSC`, `Networking`, `Sockets`, `AnimGraphRuntime`.
2. **Import a `.vrm`** by drag-and-drop. This creates the SkeletalMesh, a `UVrmMetaObject` (with `humanoidBoneTable`: VRM bone name → skeleton bone name) and a `UVrmAssetListObject`.
   - Import options of interest (`VrmImportUI.h`):
     - "VRM10 Remove Local Rotation" (`bVrm10RemoveLocalRotation`, default **false** in the import UI): normalizes VRM1 rest rotations.
     - "Remove RootBone Rotation" (default true).
     - "VRM10 Convert to Restpose from Bindpose" (default true).
3. **Option A: anim node.** In an AnimBlueprint for the VRM skeleton, add the **`VrmVMC`** node (`FAnimNode_VrmVMC`, a SkeletalControl node, so it works in component space). Wire it as `… → Local To Component → VrmVMC → Component To Local → Output Pose`; VRM4U's `ABP_VRoidVMCNode` uses exactly `AnimGraphNode_LocalToComponentSpace / VrmVMC / ComponentToLocalSpace`. The node title shows `VrmVMC - <ServerAddress>:<Port>`.

   Pins and defaults **[V] AnimNode_VrmVMC.h**:

   | Property | Default | Meaning |
   |---|---|---|
   | `ServerAddress` | `"0.0.0.0"` | Receive IP, all interfaces |
   | `Port` | `39539` | |
   | `bUseRemoteCenterPos` | `true` | Use the incoming Hips translation; otherwise the ref-pose translation |
   | `ModelRelativeScale` | `1.0` | Multiplies the Hips translation |
   | `bIgnoreLocalRotation` | `false` | Normalized-rig retarget (7.2) |
   | `bApplyEyeBone` | `true` | |
   | `bApplyPerfectSync` | `true` | Strips the `BlendShape.` prefix |
   | `bForceUpdate` | `false` | Hidden pin; publishes on every message instead of waiting for OK/T/Apply |
   | `EnableAutoSearchMetaData` | `true` | Finds the VrmMetaObject from the mesh |
   | `VrmMetaObject` | — | **Required**: the node returns early without one |

4. **Option B: Blueprint or C++ data access.** Use Engine subsystem `UVRM4U_VMCSubsystem`:
   - `CreateVMCServer(FString ServerAddress, int port) -> bool`
   - `GetVMCData(TMap<FString,FTransform>& BoneData, TMap<FString,float>& CurveData, FString ServerAddress, int port) -> bool` (the data is already converted to UE space and cm)
   - `DestroyVMCServer(addr, port)`, `DestroyVMCServerAll()`

   Servers are keyed by (address, port) and shared between nodes. Each one is created via the call `UOSCManager::CreateOSCServer(ServerAddress, port, true, true, FString(), this)` **[V]**. The parameter names (ReceiveIPAddress, Port, bMulticastLoopback, bStartListening, ServerName, Outer) are from memory of the UE API **[U]**. The server is created with `SetTickInEditor(true)`, so it also receives in the editor preview. They are destroyed on `BeginStandaloneLocalPlay`.
5. **Ready-made sample content:**
   - Map `Content/Maps/latest/VRM4U_VMC.umap`.
   - `Content/Util/Actor/latest/BP_VMCCharacter` (variables `PortNo`, `bUsePort`, `bUpdateVMC`; AnimClass `ABP_VRoidVMC_Bone`, which uses `GetBoneByPort`/`GetRawdataByPort` + `ModifyCurve`).
   - `ABP_VRoidVMCNode` (the VrmVMC node, port 39539), `ABP_VRoidVMC_Tracker`, `sub/BP_VMCReceiver`, `WBP_VMC`.
6. Allow UDP 39539 inbound in the Windows firewall for UnrealEditor.exe **[U, standard]**.

### 7.2 Exact runtime behaviour [V AnimNode_VrmVMC.cpp, VrmVMCObject.cpp]

**Parsing:**
- Strings come from `GetAllStrings` and floats from `GetAllFloats`.
- 7 or more floats → a transform (converted per section 3.3); 10 or more floats → also scale; exactly 1 float → a curve value.
- Root/Pos and Bone/Pos are stored in `BoneData[str[0]]`; Blend/Val in `CurveData[str[0]]`.
- If a Bone/Pos arrives with ints (fewer than 7 floats), an **identity** transform is stored.

**Publishing:**
- The working copy is copied to the cache read by the AnimGraph only when `/VMC/Ext/OK`, `/VMC/Ext/T` or `/VMC/Ext/Blend/Apply` arrives (or `bForceUpdate`).
- Maps persist: bones and curves not re-sent keep their last value.

**Bone application:**
- The node iterates `VrmMetaObject->humanoidBoneTable` and matches incoming names **case-insensitively** to the VRM humanoid names.
- For the **first** matched bone (normally `hips`), translation = incoming × `ModelRelativeScale` (if `bUseRemoteCenterPos`).
- The `"root"` entry: if hips is skeleton index 0, only its *location* is added to hips; otherwise the whole root transform goes to skeleton bone 0.
- **All other bones take translation from the ref pose and rotation from VMC.**
- Missing intermediate parents are filled with the ref pose.
- The result is composed parent-to-child into component space.

**`bIgnoreLocalRotation=true`:** `r_out = r_ref * (r_refg⁻¹ * r_vmc * r_refg)`, where `r_ref` = rest local rotation and `r_refg` = rest component-space rotation.
- I derived that this equals the exact retarget of a normalized-rig local rotation (identity rest) onto a skeleton with arbitrary rest rotations: `a_b = r_ref_b · W_b⁻¹ · n_b · W_b`.
- So: **send normalized rotations, and turn this on for skeletons whose rest bones are not identity** (VRM1 without "Remove Local Rotation", or non-VRM rigs).
- With it off, the VMC rotation replaces the bone's local rotation as is, which is right for VRM0 (identity rest, per spec) **[U: not run in UE, but this is the path VSeeFace/VMC→VRM4U users rely on]**.

**Curves:** see section 5.2.

### 7.3 Receiver tolerance summary (why "always float")
- **EVMC4U** ignores a Bone/Pos unless `values[0] is string` and `values[1..7] is float`; Blend/Val needs `string` + `float`; `/VMC/Ext/T` needs a float. **[V]**
- **VRM4U** uses `GetAllFloats`, so int arguments are skipped. That method's exact semantics in the UE OSC plugin are **[U]**: I could not read the UE source.
- **VMC4UE** reads `Data[i].FloatValue` and needs `Data.Num()` ≥ 8 for Bone/Pos and ≥ 7 for Root.
- Whether the UE OSC plugin dispatches bundled messages in order and ignores timetags is **[U]**. VMC apps that bundle (VSeeFace, VMC) do drive VRM4U in practice.

### 7.4 VMC4UE (alternative), brief [V]
- `HAL9HARUKU/VMC4UE` v0.4.7, last commit 2022-11-20. It supports UE4.26-5.1 only and needs its own `UEOSC` plugin. The README targets VirtualMotionCapture ≥ v0.36. MIT license.
- AnimGraph node **"Modify VMC4UE Bones"** (`FAnimNode_ModifyVMC4UEBones`) has pins `VRMMapping` (a `UVMC4UEVRMMapping` asset mapping Unity bone names to skeleton bones) and `Port`. **"Modify VMC4UE Morph"** does the same for curves.
- It applies incoming local **location and rotation** to every mapped bone (unmapped bones use the ref pose) and Root/Pos to the root.
- Blend values are latched on `/VMC/Ext/Blend/Apply`.
- `RefreshConnection(Seconds)` reconnects idle receivers.
- For UE 5.5+ use VRM4U.

---

## 8. Open items (UNVERIFIED)
- UE OSC plugin internals: bundle and nested-bundle dispatch order, timetag handling, max datagram size, UTF-8 handling of non-ASCII strings, and the semantics of `UOSCManager::GetAllFloats` / `GetAllStrings`. UE source is not accessible here.
- That VRM4U-imported VRM0 skeletons have identity rest local rotations in UE. Inferred from the VRM0 spec, the "Remove RootBone Rotation" default and the plain application path; not run in UE.
- Order of `humanoidBoneTable` (TMap insertion order from the VRM JSON). The "first bone gets translation" logic assumes `hips` comes first, which is typical but not guaranteed by the code.
- How the VRM4U sample ABPs wire received curves into the face PoseAsset (binary uasset; only names were inspected).
- Hinzka's Perfect Sync article, the VRM4U manual (ruyo.github.io) and protocol.vmc.info itself were blocked. I used their GitHub sources and equivalent code instead.
