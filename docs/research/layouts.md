# kifive facts: keypoint layouts, UE5 Mannequin skeleton, ARKit face curves, minimal skinned glTF for Unreal

Research date: 2026-12-11. Tags: **[V]** = VERIFIED (the source named next to it was read in this session); **[U]** = UNVERIFIED (from memory, or inferred and not checked against a primary source). **[D]** = derived by computation from verified data; the method is stated.

Local copies of sources (scratch, may be wiped): `/tmp/claude-0/s/436055714718/scratchpad/dl/`.

| Short name | What it is |
|---|---|
| MMPOSE | `mmpose-1.3.2.tar.gz` (PyPI sdist), files `mmpose/.mim/configs/_base_/datasets/coco_wholebody.py`, `halpe26.py`, `configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-*.py` |
| RTMLIB | `rtmlib-0.0.16.tar.gz` (PyPI sdist), `rtmlib/visualization/skeleton/coco133.py`, `halpe26.py`, `tools/solution/wholebody.py`, `tools/pose_estimation/post_processings.py` |
| CWB-FIG | COCO-WholeBody README + `imgs/Fig2_anno.png` (raw.githubusercontent.com/jin-s13/COCO-WholeBody/master). The figure is **1-based**. |
| IBUG-FIG | https://ibug.doc.ic.ac.uk/media/uploads/images/annotpics/figure_68_markup.jpg (300-W 68-point mark-up, **1-based**) |
| IMUTILS | `imutils-0.5.4` (PyPI sdist) `face_utils/helpers.py` FACIAL_LANDMARKS_68_IDXS |
| LILA | `UE5_Manny.lilarig` from github lila-3d/Lila (`extensions/RigTemplates/resources/templates/`), a third-party JSON export of **SKM_Manny reference pose, UE 5.8**, 161 joints, with parent, world position and orientation. Its axes note: "UE (x, y, z) is Lila (x, z, y)". |
| VALK | github RoFi13/Valkyrie `ue_skeleton_names.py` (Epic skeleton enum "as of 5/4/24": basic and corrective joints) |
| MH2M | github HakanErunsal/MetahumanToManny `bone_keep_list.json` + README |
| APPLE | developer.apple.com doc JSON for `ARFaceAnchor.BlendShapeLocation` (+ per-symbol pages) |
| UE58 | Unreal Engine **5.8.4** source mirror (github UnrealEngine/UnrealEngine, `Engine/Build/Build.version` = 5.8.4): Interchange glTF translator/parsers, `InterchangeHelper.cpp`, `NameTypes.h`, `ARTrackable.h`, AppleARKitFaceSupport |
| UE54 | UE **5.4** copy of the Interchange plugin (github JianingLUMC/ECMOSimulationNew-5.4-5.4): `GLTFCore/Private/GLTF/ConversionUtilities.h`, `InterchangeGltfTranslator.cpp`, `InterchangeGltfMesh.cpp`, `GLTFReader.cpp`, `GLTFAsset.cpp` |
| KHR | glTF 2.0 spec source `specification/2.0/Specification.adoc` (raw.githubusercontent.com/KhronosGroup/glTF/main) |
| FORUM | forums.unrealengine.com threads 2875623, 2745391, 2740512, 1906626 (read as JSON) |

Blocked hosts in this session: dev.epicgames.com (Epic docs) and manual.reallusion.com. Nothing here is taken from Epic's documentation pages. UE facts come from engine source (UE58/UE54).

---

## 1. COCO-WholeBody 133 keypoints (the output order of RTMW and DWPose)

### 1.1 Provenance
- [V MMPOSE] `dataset_info = dict(dataset_name='coco_wholebody', keypoint_info={0..132}, skeleton_info={0..64}, joint_weights=[1.]*133, sigmas=[...])`.
- [V RTMLIB] `rtmlib/visualization/skeleton/coco133.py` has the same 133 names, ids and swap partners. A script compared the names, all 61 flip pairs and the 11 centre points: identical.
- [V MMPOSE] RTMW config `cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py`: `num_keypoints = 133`, `input_size = (192, 256)` (**W, H**), codec `SimCCLabel(input_size, sigma=(4.9, 5.66), simcc_split_ratio=2.0, normalize=False, use_dark=False)`, data_preprocessor `mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], bgr_to_rgb=True`. The val/test dataset is `CocoWholeBodyDataset` with `coco_wholebody_val_v1.0.json`. So the model's 133 output channels follow the coco_wholebody meta order. The other cocktail14 training sets (AIC, CrowdPose, MPII, JHMDB, Halpe, PoseTrack18, HumanArt, UBody, 300W, WFLW, COFW, LaPa, InterHand) are mapped into this layout with 12 `KeypointConverter` transforms in the config.
  - So simcc_x length = 192*2 = 384 and simcc_y length = 256*2 = 512, which matches the ONNX outputs [1,133,384] and [1,133,512].
- [V RTMLIB `tools/solution/wholebody.py`] Default ONNX zips: `rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip` (mode `lightweight`, pose_input_size (192,256)), `rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip` (`balanced`), `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip` (`performance`, (288,384)), all under `https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/`.
- [U] DWPose (the distilled RTMPose for wholebody) outputs the same 133 layout. rtmlib draws 133-point output with `coco133` whatever the model.
- [V RTMLIB `convert_coco_to_openpose`] With rtmlib's `to_openpose=True`, the output becomes **134** points: a neck (mean of 5 and 6; score = min of the two) is inserted at index 17, then body indices are permuted into OpenPose-18 order (`mmpose_idx=[17,6,8,10,7,9,12,14,16,13,15,2,1,4,3]` → `openpose_idx=[1,2,3,4,6,7,8,9,10,12,13,14,15,16,17]`). Do **not** enable it. The rest of this file assumes the native 133 order.

### 1.2 "left" = the SUBJECT's left [V CWB-FIG]
In Fig2_anno.png a person faces the camera. Label 2 (left_eye, id 1) and label 6 (left_shoulder, id 5) are on the **image right**. Labels 92–112 (left hand, ids 91–111) are drawn on a left hand seen palm-on (thumb on the image left). The face contour starts at label 24 (id 23) on the **image left**, which is the subject's right.
→ Implementation consequence: if a frame is mirrored (front-camera preview, or a flip for display), every left/right label swaps. Run inference on the unmirrored sensor image, or remap with the flip map in 1.8.

### 1.3 Body 0–16 [V MMPOSE]
| id | name | id | name |
|---|---|---|---|
| 0 | nose | 9 | left_wrist |
| 1 | left_eye | 10 | right_wrist |
| 2 | right_eye | 11 | left_hip |
| 3 | left_ear | 12 | right_hip |
| 4 | right_ear | 13 | left_knee |
| 5 | left_shoulder | 14 | right_knee |
| 6 | right_shoulder | 15 | left_ankle |
| 7 | left_elbow | 16 | right_ankle |
| 8 | right_elbow | | |

### 1.4 Feet 17–22 [V MMPOSE]
`17 left_big_toe, 18 left_small_toe, 19 left_heel, 20 right_big_toe, 21 right_small_toe, 22 right_heel` (all left, then all right).
[V CWB-FIG] The toe points are on the toe tips/pads (not the MTP joints). The heel point is under the heel. **Halpe26 interleaves these differently** (section 2).

### 1.5 Face 23–90 = iBUG/300-W 68 points, `coco_id = 23 + ibug0` [V MMPOSE names `face-0`..`face-67` = ids 23..90; V IBUG-FIG; V CWB-FIG; V IMUTILS ranges]
Sides are the subject's (for a camera-facing subject, "right" is on the image left).

| region | iBUG 0-based | COCO ids | point order / meaning |
|---|---|---|---|
| jaw / contour | 0–16 | 23–39 | 23 = subject's right side at ear/temple level; along the jaw to **31 = chin** (iBUG 8); to 39 = subject's left side |
| right eyebrow | 17–21 | 40–44 | 40 outer end → 44 inner end |
| left eyebrow | 22–26 | 45–49 | 45 inner end → 49 outer end |
| nose bridge | 27–30 | 50–53 | 50 top (between the eyes) → **53 nose tip** |
| lower nose | 31–35 | 54–58 | 54 right ala/nostril, 55, **56 centre below the tip (subnasale)**, 57, 58 left ala |
| right eye | 36–41 | 59–64 | **59 outer corner**, 60 upper lid (outer), 61 upper lid (inner), **62 inner corner**, 63 lower lid (inner), 64 lower lid (outer) |
| left eye | 42–47 | 65–70 | **65 inner corner**, 66 upper lid (inner), 67 upper lid (outer), **68 outer corner**, 69 lower lid (outer), 70 lower lid (inner) |
| outer lips | 48–59 | 71–82 | **71 right mouth corner**, 72–73 upper lip (right half), **74 upper-lip top centre**, 75–76 upper lip (left half), **77 left mouth corner**, 78–79 lower lip (left half), **80 lower-lip bottom centre**, 81–82 lower lip (right half) |
| inner lips | 60–67 | 83–90 | **83 right inner corner**, 84 upper inner (right), **85 upper inner centre**, 86 upper inner (left), **87 left inner corner**, 88 lower inner (left), **89 lower inner centre**, 90 lower inner (right) |

Lid pairs for an eye-aspect ratio (upper over lower): right eye (60,64), (61,63), corners (59,62). Left eye (67,69), (66,70), corners (68,65). Mouth: inner vertical (85,89), outer vertical (74,80), corners outer (71,77), inner (83,87).
The upper/lower and inner/outer labels come from reading IBUG-FIG (1-based 37–42 / 43–48) and agree with mmpose's swaps (36↔45, 37↔44, 38↔43, 39↔42, 40↔47, 41↔46).

### 1.6 Hands: left 91–111, right 112–132 [V MMPOSE names; V CWB-FIG positions]
`hand_kpt = base + k` with base 91 (left) or 112 (right):

| k | mmpose name suffix | anatomical point (standard 21-point hand; positions agree with CWB-FIG) |
|---|---|---|
| 0 | hand_root | wrist |
| 1,2,3,4 | thumb1..thumb4 | thumb CMC, MCP, IP, tip |
| 5,6,7,8 | forefinger1..4 | index MCP, PIP, DIP, tip |
| 9,10,11,12 | middle_finger1..4 | middle MCP, PIP, DIP, tip |
| 13,14,15,16 | ring_finger1..4 | ring MCP, PIP, DIP, tip |
| 17,18,19,20 | pinky_finger1..4 | pinky MCP, PIP, DIP, tip |

The joint labels (CMC/MCP/IP, MCP/PIP/DIP) are [U]: they are the common OpenPose/Panoptic convention and agree with the figure, where the thumb's first point sits near the wrist and finger point 1 sits on the knuckle.
Names: `left_hand_root, left_thumb1..4, left_forefinger1..4, left_middle_finger1..4, left_ring_finger1..4, left_pinky_finger1..4`, the same with `right_`.
Note: body wrist (9/10) and hand root (91/112) are separate predictions of nearly the same point.

### 1.7 Skeleton links in the meta [V MMPOSE `skeleton_info`, 65 links, no face links]
Body/feet: (15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),(5,6),(5,7),(6,8),(7,9),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(15,17),(15,18),(15,19),(16,20),(16,21),(16,22). Hands (per hand, base b): (b,b+1),(b+1,b+2),(b+2,b+3),(b+3,b+4), (b,b+5)…(b+7,b+8), (b,b+9)…, (b,b+13)…, (b,b+17)…(b+19,b+20), i.e. wrist→each finger chain.

### 1.8 Flip pairs / centre points [V MMPOSE swap fields; cross-checked with RTMLIB]
61 pairs. Centre points (no partner): `[0, 31, 50, 51, 52, 53, 56, 74, 80, 85, 89]`. See the constants block below (checked by script against both source files: names, pairs and centres all identical).

### 1.9 Per-keypoint sigmas (COCO-WholeBody OKS constants) [V MMPOSE]
They can serve as a prior on per-keypoint 2D noise (relative to object scale) for weighting the triangulation.
```
body 0-16 : .026 .025 .025 .035 .035 .079 .079 .072 .072 .062 .062 .107 .107 .087 .087 .089 .089
feet 17-22: .068 .066 .066 .092 .094 .094
face 23-90: .042 .043 .044 .043 .040 .035 .031 .025 .020 .023 .029 .032 .037 .038 .043 .041 .045
            .013 .012 .011 .011 .012 .012 .011 .011 .013 .015 .009 .007 .007 .007 .012 .009 .008 .016
            .010 .017 .011 .009 .011 .009 .007 .013 .008 .011 .012 .010 .034 .008 .008 .009 .008 .008
            .007 .010 .008 .009 .009 .009 .007 .007 .008 .011 .008 .008 .008 .010 .008
hand 91-111 (same for 112-132): .029 .022 .035 .037 .047 .026 .025 .024 .035 .018 .024 .022 .026 .017 .021 .021 .032 .020 .019 .022 .031
```

### 1.10 Python constants (tested: names/flip pairs/centres equal both MMPOSE and RTMLIB)
```python
# COCO-WholeBody 133 (RTMW / DWPose / rtmlib "coco133") -- constants for the hub.
# "left"/"right" = the SUBJECT's anatomical side.
BODY_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]                                                                        # 0..16
FOOT_NAMES = ["left_big_toe", "left_small_toe", "left_heel",
              "right_big_toe", "right_small_toe", "right_heel"]          # 17..22
FACE_NAMES = [f"face-{i}" for i in range(68)]                            # 23..90 (iBUG-68, 0-based i)
_HAND = ["hand_root",
         "thumb1", "thumb2", "thumb3", "thumb4",
         "forefinger1", "forefinger2", "forefinger3", "forefinger4",
         "middle_finger1", "middle_finger2", "middle_finger3", "middle_finger4",
         "ring_finger1", "ring_finger2", "ring_finger3", "ring_finger4",
         "pinky_finger1", "pinky_finger2", "pinky_finger3", "pinky_finger4"]
LHAND_NAMES = ["left_" + n for n in _HAND]                               # 91..111
RHAND_NAMES = ["right_" + n for n in _HAND]                              # 112..132
NAMES = BODY_NAMES + FOOT_NAMES + FACE_NAMES + LHAND_NAMES + RHAND_NAMES
assert len(NAMES) == 133

BODY = range(0, 17); FEET = range(17, 23); FACE = range(23, 91)
LHAND = range(91, 112); RHAND = range(112, 133)
FACE0 = 23            # COCO index = FACE0 + iBUG-68 0-based index
LHAND0, RHAND0 = 91, 112
# within-hand offsets (add LHAND0 / RHAND0)
WRIST, THUMB, INDEX, MIDDLE, RING, PINKY = 0, (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)

# face regions (COCO indices, inclusive ranges as python ranges)
FACE_JAW = range(23, 40)          # 23 = subject-right temple/ear level ... 31 = chin ... 39 = subject-left
FACE_RBROW = range(40, 45)        # subject's right brow: 40 outer -> 44 inner
FACE_LBROW = range(45, 50)        # subject's left brow : 45 inner -> 49 outer
FACE_NOSE_BRIDGE = range(50, 54)  # 50 top (nasion) -> 53 nose tip
FACE_NOSE_LOWER = range(54, 59)   # 54 right ala, 56 subnasale (center), 58 left ala
FACE_REYE = range(59, 65)         # 59 outer corner, 60/61 upper lid (outer/inner), 62 inner corner, 63/64 lower lid (inner/outer)
FACE_LEYE = range(65, 71)         # 65 inner corner, 66/67 upper lid (inner/outer), 68 outer corner, 69/70 lower lid (outer/inner)
FACE_LIPS_OUTER = range(71, 83)   # 71 right corner, 74 upper-lip top centre, 77 left corner, 80 lower-lip bottom centre
FACE_LIPS_INNER = range(83, 91)   # 83 right inner corner, 85 upper inner centre, 87 left inner corner, 89 lower inner centre
# eye openness pairs (upper, lower) and corner pairs (outer, inner)
REYE_LIDS = [(60, 64), (61, 63)]; REYE_CORNERS = (59, 62)
LEYE_LIDS = [(67, 69), (66, 70)]; LEYE_CORNERS = (68, 65)
MOUTH_CORNERS_OUTER = (71, 77); MOUTH_CORNERS_INNER = (83, 87)
MOUTH_INNER_VERTICAL = (85, 89); MOUTH_OUTER_VERTICAL = (74, 80)

# left<->right flip pairs (exactly mmpose's 'swap' fields), 61 pairs; 11 centre points have no partner
FLIP_PAIRS = (
    [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
     (17, 20), (18, 21), (19, 22)]
    + [(FACE0 + a, FACE0 + b) for a, b in [
        (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
        (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
        (31, 35), (32, 34),
        (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
        (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
        (60, 64), (61, 63), (65, 67)]]
    + [(LHAND0 + k, RHAND0 + k) for k in range(21)]
)
CENTER_POINTS = [0, 31, 50, 51, 52, 53, 56, 74, 80, 85, 89]


def flip_index_map():
    """perm such that kpts_flipped = kpts[perm] (after mirroring x)."""
    perm = list(range(133))
    for a, b in FLIP_PAIRS:
        perm[a], perm[b] = b, a
    return perm
```

### 1.11 Suggested keypoint → UE5 Manny joint correspondence [D/U design aid]
Manny joint *positions* (section 3) vs. COCO-WB points. A bone's aim direction comes from its own joint to its child's joint.

| Manny bone | joint ≈ kpt | aim (child) kpt | notes |
|---|---|---|---|
| pelvis | mid(11,12) | mid(5,6) | COCO hip points sit lateral/low vs. anatomical hip centres. Manny thigh_l is 10 cm from the midline (hip width 19.9 cm) |
| spine_01..05, neck_01/02 | interpolate pelvis→mid(5,6)→head | | no direct points; distribute rotation |
| head | ears 3/4, eyes 1/2, nose 0, face 23–90 | | head rotation from face/ears |
| clavicle_l | ~mid(5,6) shifted left | 5 | weakly observed |
| upperarm_l | 5 | 7 | |
| lowerarm_l | 7 | 9 | forearm twist from the palm plane |
| hand_l | 9 / 91 | 100 (middle MCP) | palm plane from 96 (index MCP), 108 (pinky MCP) |
| thumb_01_l / 02 / 03 | 92 / 93 / 94 | 93 / 94 / 95 | |
| index_metacarpal_l | (no kpt; ~hand_l) | 96 | Manny metacarpals start near the wrist |
| index_01/02/03_l | 96 / 97 / 98 | 97 / 98 / 99 | middle: 100–103, ring: 104–107, pinky: 108–111 |
| thigh_l | 11 | 13 | |
| calf_l | 13 | 15 | |
| foot_l | 15 | mid(17,18) | heel 19 gives the sole direction |
| ball_l | ~ between 15 and toes | toe tips 17/18 | toe flexion is barely observable |
Right side: +1 on the body ids (6,8,10,12,14,16), feet 20/21/22, hand base 112.

---

## 2. Halpe26 (mmpose `halpe26`, rtmlib "body_with_feet" / RTMPose body7-halpe26 models) [V MMPOSE; V RTMLIB]
```
 0 nose        1 left_eye      2 right_eye     3 left_ear      4 right_ear
 5 left_shoulder 6 right_shoulder 7 left_elbow 8 right_elbow  9 left_wrist 10 right_wrist
11 left_hip   12 right_hip    13 left_knee    14 right_knee   15 left_ankle  16 right_ankle
17 head       18 neck         19 hip
20 left_big_toe 21 right_big_toe 22 left_small_toe 23 right_small_toe 24 left_heel 25 right_heel
```
- 0–16 are identical to COCO-17 / COCO-WB 0–16.
- **Feet are interleaved L,R,L,R** (20 LBigToe, 21 RBigToe, 22 LSmallToe, 23 RSmallToe, 24 LHeel, 25 RHeel). COCO-WB uses 17–19 left then 20–22 right. Do not reuse foot indices between the two layouts.
- Links include (head,neck), (neck,hip), (left_hip,hip), (right_hip,hip), (neck,left_shoulder), (neck,right_shoulder). [U] "head" is the top of the head, "neck" the neck base, "hip" the pelvis centre (AlphaPose Halpe convention).
- Flip pairs: (1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16),(20,21),(22,23),(24,25). Centre: 0,17,18,19.
- rtmlib halpe26 models: `rtmpose-{s,m,x}_simcc-body7_pt-body7-halpe26_700e-{256x192,384x288}-*.zip`.

---

## 3. UE5 Mannequin skeleton (SK_Mannequin / SKM_Manny / SKM_Quinn)

### 3.1 Provenance and confidence
- [V LILA, third-party export of SKM_Manny's reference pose from **UE 5.8**] 161 joints, with names, parents and world positions. The hierarchy below was rebuilt from it by script. Positions converted back to UE with UE = (lila.x, lila.z, lila.y).
- Cross-checks: [V VALK] lists the same basic and corrective joint names ("as of 5/4/24"). [V MH2M] its keep-list contains the same names. A script confirmed the 73 `_l` and 73 `_r` names mirror exactly, with identical parent structure.
- Not checked against Epic docs (blocked). The corrective joints (`*_correctiveRoot_*`, `*_bck/_fwd/_in/_out_*`, `*twistCor*`, `*_bicep/_tricep_*`, `clavicle_out/scap/pec`, `spine_04_latissimus`, `calf_knee*`, `ankle_bck/fwd`, `thigh_*_lwr`, `wrist_inner/outer`) are in the 5.8 asset. [U] Older UE5 versions may lack some of them. Do not hard-require them.

### 3.2 Orientation / handedness of the asset [D from LILA positions]
UE component space: left-handed, X forward, Y right, Z up, cm. The **skeletal mesh faces +Y** (ball_l y = +13.9 vs foot_l y = −1.0) and the **character's left is +X** (clavicle_l/upperarm_l/thigh_l have x > 0). Feet are on z ≈ 0 and root is at the origin.
[U] Character blueprints rotate the mesh −90° yaw so it faces actor +X.

### 3.3 Core bones (64): reference-pose positions, UE component space, cm [V LILA → D]
Right side = the same with x → −x and `_l` → `_r` (verified mirror-exact to 0.01 cm except ring_03 length 2.26 vs 2.27).

| bone | parent | position (x, y, z) cm | length to parent cm |
|---|---|---|---|
| root | – | (0.00, 0.00, 0.00) | |
| pelvis | root | (0.00, 2.28, 95.90) | 95.92 |
| spine_01 | pelvis | (0.00, 2.05, 99.57) | 3.68 |
| spine_02 | spine_01 | (0.00, 3.32, 106.24) | 6.80 |
| spine_03 | spine_02 | (0.00, 4.25, 113.42) | 7.24 |
| spine_04 | spine_03 | (0.00, 3.72, 121.93) | 8.52 |
| spine_05 | spine_04 | (0.00, 0.53, 141.10) | 19.44 |
| neck_01 | spine_05 | (0.00, -1.57, 152.80) | 11.89 |
| neck_02 | neck_01 | (0.00, -0.35, 157.77) | 5.11 |
| head | neck_02 | (0.00, 0.66, 162.58) | 4.91 |
| clavicle_l | spine_05 | (1.43, -1.74, 146.30) | 5.85 |
| upperarm_l | clavicle_l | (19.01, -2.56, 143.58) | 17.81 |
| lowerarm_l | upperarm_l | (35.01, -1.91, 120.89) | 27.77 |
| hand_l | lowerarm_l | (47.77, 15.70, 104.47) | 27.25 |
| thumb_01_l | hand_l | (46.23, 18.50, 102.96) | 3.53 |
| thumb_02_l | thumb_01_l | (45.19, 22.22, 100.91) | 4.38 |
| thumb_03_l | thumb_02_l | (45.05, 24.23, 98.57) | 3.09 |
| index_metacarpal_l | hand_l | (48.14, 19.70, 103.23) | 4.20 |
| index_01_l | index_metacarpal_l | (50.53, 23.73, 99.68) | 5.88 |
| index_02_l | index_01_l | (50.99, 25.94, 96.28) | 4.08 |
| index_03_l | index_02_l | (50.81, 26.93, 93.89) | 2.60 |
| middle_metacarpal_l | hand_l | (49.69, 18.13, 102.92) | 3.46 |
| middle_01_l | middle_metacarpal_l | (52.65, 21.98, 99.22) | 6.10 |
| middle_02_l | middle_01_l | (52.97, 24.27, 94.60) | 5.17 |
| middle_03_l | middle_02_l | (52.39, 24.88, 92.28) | 2.47 |
| ring_metacarpal_l | hand_l | (50.33, 17.13, 102.40) | 3.59 |
| ring_01_l | ring_metacarpal_l | (53.69, 19.78, 98.72) | 5.65 |
| ring_02_l | ring_01_l | (54.47, 21.69, 94.19) | 4.98 |
| ring_03_l | ring_02_l | (54.15, 22.25, 92.01) | 2.27 |
| pinky_metacarpal_l | hand_l | (50.95, 16.07, 101.90) | 4.10 |
| pinky_01_l | pinky_metacarpal_l | (53.54, 17.63, 97.97) | 4.96 |
| pinky_02_l | pinky_01_l | (54.55, 18.76, 94.47) | 3.82 |
| pinky_03_l | pinky_02_l | (54.36, 19.20, 92.48) | 2.04 |
| thigh_l | pelvis | (9.97, 2.54, 93.54) | 10.25 |
| calf_l | thigh_l | (12.33, 2.60, 50.27) | 43.34 |
| foot_l | calf_l | (14.09, -0.99, 8.24) | 42.22 |
| ball_l | foot_l | (15.78, 13.93, 0.75) | 16.78 |

Notes: there are no finger-tip, toe-tip or head-top bones. Fingers have 3 phalanx bones (`*_01` at MCP, `*_02` PIP, `*_03` DIP); the thumb has `thumb_01` (CMC/metacarpal), `thumb_02` (MCP), `thumb_03` (IP). Metacarpal bones (index/middle/ring/pinky) start near the wrist.

### 3.4 Full hierarchy in UE 5.8 (161 bones) [V LILA]
```
root
├─ pelvis
│  ├─ spine_01 ─ spine_02 ─ spine_03 ─ spine_04 ─ spine_05
│  │     spine_05 children: neck_01 ─ neck_02 ─ head
│  │                        clavicle_l, clavicle_r
│  │                        clavicle_pec_l, clavicle_pec_r, spine_04_latissimus_l, spine_04_latissimus_r   (helpers, parented to spine_05)
│  ├─ thigh_l, thigh_r
├─ ik_foot_root ─ ik_foot_l, ik_foot_r
├─ ik_hand_root ─ ik_hand_gun ─ ik_hand_l, ik_hand_r
├─ interaction
└─ center_of_mass
clavicle_l
├─ upperarm_l
│  ├─ lowerarm_l
│  │  ├─ hand_l
│  │  │  ├─ wrist_inner_l, wrist_outer_l, weapon_l            (helpers)
│  │  │  ├─ thumb_01_l ─ thumb_02_l ─ thumb_03_l
│  │  │  ├─ index_metacarpal_l ─ index_01_l ─ index_02_l ─ index_03_l
│  │  │  ├─ middle_metacarpal_l ─ middle_01_l ─ middle_02_l ─ middle_03_l
│  │  │  ├─ ring_metacarpal_l ─ ring_01_l ─ ring_02_l ─ ring_03_l
│  │  │  └─ pinky_metacarpal_l ─ pinky_01_l ─ pinky_02_l ─ pinky_03_l
│  │  ├─ lowerarm_twist_01_l, lowerarm_twist_02_l          (twist; children of lowerarm_l)
│  │  └─ lowerarm_correctiveRoot_l ─ lowerarm_in_l, lowerarm_out_l, lowerarm_fwd_l, lowerarm_bck_l
│  ├─ upperarm_twist_01_l ─ upperarm_twistCor_01_l
│  ├─ upperarm_twist_02_l ─ upperarm_tricep_l, upperarm_bicep_l, upperarm_twistCor_02_l
│  └─ upperarm_correctiveRoot_l ─ upperarm_bck_l, upperarm_fwd_l, upperarm_in_l, upperarm_out_l
├─ clavicle_out_l
└─ clavicle_scap_l
thigh_l
├─ calf_l
│  ├─ foot_l
│  │  ├─ ball_l
│  │  └─ ankle_bck_l, ankle_fwd_l
│  ├─ calf_twist_01_l
│  ├─ calf_twist_02_l ─ calf_twistCor_02_l
│  └─ calf_correctiveRoot_l ─ calf_kneeBack_l, calf_knee_l
├─ thigh_twist_01_l ─ thigh_twistCor_01_l
├─ thigh_twist_02_l ─ thigh_twistCor_02_l
└─ thigh_correctiveRoot_l ─ thigh_bck_l, thigh_fwd_l, thigh_out_l, thigh_in_l, thigh_bck_lwr_l, thigh_fwd_lwr_l
(right side identical with _r)
```
Bone classes:
- **Core/deform, drive these from mocap (64)**: section 3.3.
- **Twist (8 per side incl. twistCor)**: `upperarm_twist_01/02`, `lowerarm_twist_01/02`, `thigh_twist_01/02`, `calf_twist_01/02` (+ `*_twistCor_*`). Twist joint positions are along the limb (e.g. lowerarm_twist_01_l at (43.51, 9.83, 109.94), close to the hand). [D LILA rig metadata, third-party] The Lila template drives them as fractions of the source twist: upperarm_twist_01 = −0.667 and _02 = −0.333 of upperarm twist; lowerarm_twist_01 = 0.667 and _02 = 0.333 of **hand** twist; similarly for thigh (from thigh) and calf (from foot). [U] On the Manny asset these are normally driven in UE by the post-process AnimBP/Control Rig, so a Live Link source may leave them alone.
- **IK / virtual (non-deform)**: `ik_foot_root, ik_foot_l, ik_foot_r, ik_hand_root, ik_hand_gun, ik_hand_l, ik_hand_r` (ik_hand_gun sits at hand_r, ik_hand_l/r at the hands, ik_foot_l/r at the feet; their roots at the origin), plus `interaction`, `center_of_mass`. All optional for mocap. Copy hand/foot positions into them only if downstream game anims need them.
- **Corrective/helper (non-deform per LILA's `nonDeform` list)**: everything else. Optional. Do not stream.

### 3.5 Reference (rest) pose = A-pose [D from LILA positions]
- Upper arm (upperarm_l→lowerarm_l) points out and **54.8° below horizontal**, 1.3° forward.
- **Elbows bent 39.0°**, with the forearm swinging **forward** (+Y): lowerarm dir (0.468, 0.646, −0.603). Hands sit 15.7 cm in front of the body.
- Legs almost straight (knee 5.0°), thighs splayed 3.1° from vertical. Foot→ball dir (0.10, 0.89, −0.45).
- Shoulder width (upperarm_l↔r) 38.0 cm, hip width (thigh_l↔r) 19.9 cm, head joint z = 162.6 cm. The head joint is at the skull base, not the top.
- [U] Manny's default "retarget pose" in the IK Retargeter is this reference pose. Epic's Game Animation Sample notes (per forum search snippets) that Manny/Quinn and MetaHuman retarget poses differ slightly (spine, shoulders, finger curl).

### 3.6 Bone local-axis conventions [D from LILA orientations; approximate, verify in-engine]
Computed from LILA's joint orientations (with its stated axis mapping; agreement to child direction shown as dot product):
- Spine chain (pelvis…head): **+X points up the chain toward the child** (dot = +1.000), +Y ≈ forward (+Y world), +Z ≈ character's right (−X world).
- **Left arm and fingers: +X points toward the child** (dot +1.0). **Right arm and fingers: +X points toward the parent** (dot −1.0), i.e. right-side children have negative local X translations.
- **Left leg (thigh_l, calf_l): +X points toward the PARENT (up)** (dot −1.0). **Right leg: +X toward the child** (dot +1.0). The legs are the opposite of the arms.
- Do not hard-code axes beyond this. Read the target's reference pose at runtime (e.g. `USkeleton::GetReferenceSkeleton().GetRefBonePose()` [U]) and solve rotations as deltas from that pose. Alternatively stream component-space rotations and convert in the plugin.

### 3.7 MetaHuman body skeleton [partly V MH2M (third-party), rest U]
- [V MH2M keep-list + README] MetaHuman bodies contain all the Manny core and corrective names above (`root, pelvis, spine_01..05, neck_01, neck_02, head, clavicle_*, upperarm_*, lowerarm_*, hand_*, *_metacarpal_*, *_01/02/03_*, thigh_*, calf_*, foot_*, ball_*`, twist/twistCor/corrective names). They also have extra finger helper joints (`*_bulge_*`, `*_half_*`, `*_mcp_*`, `*_pip_*`, `*_dip_*`, `*_palm_*`, `*_palmMid_*`, `*_side_inn_*`, `*_side_out_*`, `*_in_*`, `*_slide_*`) and **toe joints** (merged into ball_l/ball_r by that tool).
- [V MH2M README] The tool's "Generate IK Bones" adds `ik_foot_root, ik_foot_l/r, ik_hand_root, ik_hand_gun, ik_hand_l/r, interaction, center_of_mass` → [U] MetaHuman bodies lack the IK/virtual bones.
- [V via forum search snippet] All MetaHumans of a UE version share one skeleton asset `/Game/MetaHumans/Common/Female/Medium/NormalWeight/Body/metahuman_base_skel`.
- [U] The MetaHuman face skeletal mesh repeats the body chain root→…→head and adds `FACIAL_*` joints under head. Face animation is curve-driven (ARKit curves via the pose asset, or MetaHuman `CTRL_expressions_*` curves).
- Practical rule: if the Live Link subject uses Manny core names, the same data maps onto a MetaHuman body by name (extra MetaHuman bones stay at ref pose). Rest-pose differences still need a retarget, or the delta-from-ref approach above.

---

## 4. ARKit 52 blendshapes and Live Link Face curve names

### 4.1 Names [V APPLE (52 names + descriptions); V UE58 `Engine/Source/Runtime/AugmentedReality/Public/ARTrackable.h` `enum class EARFaceBlendShape : uint8`; V UE58 `AppleARKitLiveLinkSource.cpp`]
- **Apple / ARKit Swift names are camelCase** (`eyeBlinkLeft`). **UE / Live Link / MetaHuman curve names are the same words in PascalCase** (`EyeBlinkLeft`). A script checked that all 52 Apple names equal the UE enum names with the first letter lowercased.
- UE builds curve names as the enum value name with the 19-character prefix `EARFaceBlendShape::` stripped (`ParseEnumName`, `BlendShapeEnumNameLength = 19`) → `FName("EyeBlinkLeft")`.
- Table order = UE enum order = Live Link Face packet/property order. Apple's documentation topic order (Left Eye, Right Eye, Mouth and Jaw, Eyebrows/Cheeks/Nose, Tongue) is the same sequence [V APPLE topicSections].

| UE idx | UE / Live Link curve name | ARKit (Apple) name | Apple description |
|---|---|---|---|
| 0 | EyeBlinkLeft | eyeBlinkLeft | closure of the eyelids over the left eye |
| 1 | EyeLookDownLeft | eyeLookDownLeft | movement of the left eyelids consistent with a downward gaze |
| 2 | EyeLookInLeft | eyeLookInLeft | movement of the left eyelids consistent with a rightward gaze |
| 3 | EyeLookOutLeft | eyeLookOutLeft | movement of the left eyelids consistent with a leftward gaze |
| 4 | EyeLookUpLeft | eyeLookUpLeft | movement of the left eyelids consistent with an upward gaze |
| 5 | EyeSquintLeft | eyeSquintLeft | contraction of the face around the left eye |
| 6 | EyeWideLeft | eyeWideLeft | a widening of the eyelids around the left eye |
| 7 | EyeBlinkRight | eyeBlinkRight | closure of the eyelids over the right eye |
| 8 | EyeLookDownRight | eyeLookDownRight | movement of the right eyelids consistent with a downward gaze |
| 9 | EyeLookInRight | eyeLookInRight | movement of the right eyelids consistent with a leftward gaze |
| 10 | EyeLookOutRight | eyeLookOutRight | movement of the right eyelids consistent with a rightward gaze |
| 11 | EyeLookUpRight | eyeLookUpRight | movement of the right eyelids consistent with an upward gaze |
| 12 | EyeSquintRight | eyeSquintRight | contraction of the face around the right eye |
| 13 | EyeWideRight | eyeWideRight | a widening of the eyelids around the right eye |
| 14 | JawForward | jawForward | forward movement of the lower jaw |
| 15 | JawLeft | jawLeft | leftward movement of the lower jaw |
| 16 | JawRight | jawRight | rightward movement of the lower jaw |
| 17 | JawOpen | jawOpen | an opening of the lower jaw |
| 18 | MouthClose | mouthClose | closure of the lips |
| 19 | MouthFunnel | mouthFunnel | contraction of both lips into an open shape |
| 20 | MouthPucker | mouthPucker | contraction and compression of both closed lips |
| 21 | MouthLeft | mouthLeft | leftward movement of both lips together |
| 22 | MouthRight | mouthRight | rightward movement of both lips together |
| 23 | MouthSmileLeft | mouthSmileLeft | upward movement of the left corner of the mouth |
| 24 | MouthSmileRight | mouthSmileRight | upward movement of the right corner of the mouth |
| 25 | MouthFrownLeft | mouthFrownLeft | downward movement of the left corner of the mouth |
| 26 | MouthFrownRight | mouthFrownRight | downward movement of the right corner of the mouth |
| 27 | MouthDimpleLeft | mouthDimpleLeft | backward movement of the left corner of the mouth |
| 28 | MouthDimpleRight | mouthDimpleRight | backward movement of the right corner of the mouth |
| 29 | MouthStretchLeft | mouthStretchLeft | leftward movement of the left corner of the mouth |
| 30 | MouthStretchRight | mouthStretchRight | rightward movement of the right corner of the mouth |
| 31 | MouthRollLower | mouthRollLower | movement of the lower lip toward the inside of the mouth |
| 32 | MouthRollUpper | mouthRollUpper | movement of the upper lip toward the inside of the mouth |
| 33 | MouthShrugLower | mouthShrugLower | outward movement of the lower lip |
| 34 | MouthShrugUpper | mouthShrugUpper | outward movement of the upper lip |
| 35 | MouthPressLeft | mouthPressLeft | upward compression of the lower lip on the left side |
| 36 | MouthPressRight | mouthPressRight | upward compression of the lower lip on the right side |
| 37 | MouthLowerDownLeft | mouthLowerDownLeft | downward movement of the lower lip on the left side |
| 38 | MouthLowerDownRight | mouthLowerDownRight | downward movement of the lower lip on the right side |
| 39 | MouthUpperUpLeft | mouthUpperUpLeft | upward movement of the upper lip on the left side |
| 40 | MouthUpperUpRight | mouthUpperUpRight | upward movement of the upper lip on the right side |
| 41 | BrowDownLeft | browDownLeft | downward movement of the outer portion of the left eyebrow |
| 42 | BrowDownRight | browDownRight | downward movement of the outer portion of the right eyebrow |
| 43 | BrowInnerUp | browInnerUp | upward movement of the inner portion of both eyebrows |
| 44 | BrowOuterUpLeft | browOuterUpLeft | upward movement of the outer portion of the left eyebrow |
| 45 | BrowOuterUpRight | browOuterUpRight | upward movement of the outer portion of the right eyebrow |
| 46 | CheekPuff | cheekPuff | outward movement of both cheeks |
| 47 | CheekSquintLeft | cheekSquintLeft | upward movement of the cheek around and below the left eye |
| 48 | CheekSquintRight | cheekSquintRight | upward movement of the cheek around and below the right eye |
| 49 | NoseSneerLeft | noseSneerLeft | a raising of the left side of the nose around the nostril |
| 50 | NoseSneerRight | noseSneerRight | a raising of the right side of the nose around the nostril |
| 51 | TongueOut | tongueOut | extension of the tongue |
| 52 | HeadYaw | (not an ARKit blendshape) | |
| 53 | HeadPitch | (not an ARKit blendshape) | |
| 54 | HeadRoll | (not an ARKit blendshape) | |
| 55 | LeftEyeYaw | (not an ARKit blendshape) | |
| 56 | LeftEyePitch | (not an ARKit blendshape) | |
| 57 | LeftEyeRoll | (not an ARKit blendshape) | |
| 58 | RightEyeYaw | (not an ARKit blendshape) | |
| 59 | RightEyePitch | (not an ARKit blendshape) | |
| 60 | RightEyeRoll | (not an ARKit blendshape) | |

### 4.2 The 9 extra Live Link Face curves (indices 52–60) [V UE58 `AppleARKitFaceMeshConversion.h`]
`HeadYaw, HeadPitch, HeadRoll, LeftEyeYaw, LeftEyePitch, LeftEyeRoll, RightEyeYaw, RightEyePitch, RightEyeRoll`. Values are **normalized: degrees / 180** ("Map the -180..180 range to -1..1") from an FRotator of the head/eye transform. Without mirroring, Yaw and Roll are negated. `MAX = 61`. Live Link Face UDP packets carry `BlendShapeCount = 61` floats in enum order.
Blendshape values: ARKit gives 0.0 (neutral) … 1.0 (max) [V APPLE]. UE clamps at ≥ 0 (`FMath::Max(value, 0.f)`) [V UE58].

### 4.3 Left/Right meaning
- [V APPLE] "Left" is the **subject's** left: `eyeLookInLeft` = "movement of the left eyelids consistent with a **rightward** gaze", `eyeLookOutLeft` = leftward gaze.
- [V UE58] With `bFaceMirrored == true`, ARKit `...Left` → UE `...Left` unchanged. With `bFaceMirrored == false`, UE **swaps** every Left/Right pair (e.g. `ARBlendShapeLocationEyeBlinkLeft → EyeBlinkRight`) and negates head/eye yaw and roll. For kifive: compute curves for the subject's anatomical sides from COCO-WB (whose left = subject's left) and emit them unchanged under the UE names. Expose a "mirror" toggle for avatars that expect the mirrored convention.
- [V third-party nmfisher/blender_livelinkface, LLF CSV header] The Live Link Face app's CSV export header reads `Timecode,BlendShapeCount,EyeBlinkLeft,...,JawForward,JawRight,JawLeft,JawOpen,MouthClose,MouthFunnel,MouthPucker,MouthRight,MouthLeft,...,TongueOut,HeadYaw,...,RightEyeRoll`. That differs from the enum order at JawRight/JawLeft and MouthRight/MouthLeft, and the repo comments "Invert Mouth Left and Right shapes to compensate for LiveLinkFace bug". [U] Do not rely on CSV column order. Use names.
- [U] The ObjC constants are `ARBlendShapeLocationEyeBlinkLeft` etc. (V UE58 uses them). Their string raw values are e.g. `"eyeBlink_L"`, `"jawOpen"`, not the Swift names. This matters only for code that reads raw dictionaries.

### 4.4 Consumers [U]
- MetaHuman face AnimBP (Live Link Face "ARKit" mode) reads the PascalCase curves above and maps them through a pose asset (`mh_arkit_mapping_pose`) to MetaHuman `CTRL_expressions_*` controls.
- VRM "Perfect Sync" / VMC: blendshape clip names are usually the 52 ARKit names. VSeeFace/VMC tools commonly use PascalCase (`EyeBlinkLeft`), some use camelCase. Make the VMC sender's name style configurable (the VMC research file should be authoritative).

---

## 5. Minimal glTF 2.0 skinned mesh that UE 5.5+ imports as a Skeletal Mesh (Interchange)

### 5.1 glTF spec facts [V KHR Specification.adoc]
- "glTF uses a right-handed coordinate system. glTF defines +Y as up; the front side of a glTF asset faces +Z, and the **left side faces +X**." "The units for all linear distances are meters."
- Skin: `skins[i].joints` (REQUIRED, node indices), `inverseBindMatrices` (OPTIONAL accessor; if absent all identity) of type `MAT4`, float32, count ≥ joints. Its bufferView **MUST NOT** define `byteStride` or `target`. 4th row MUST be (0,0,0,1). `skeleton` (optional) = a common ancestor or the root joint.
- Joint hierarchy = node hierarchy. Joints MUST have a common ancestor (which may itself be a joint).
- Attributes `JOINTS_n` (VEC4; unsigned byte 5121 or unsigned short 5123, not normalized) and `WEIGHTS_n` (VEC4; float 5126, or normalized ubyte/ushort). Each pair holds up to 4 influences; more need `JOINTS_1/WEIGHTS_1`…. Weights non-negative; float weights SHOULD sum to 1 (epsilon 2e-7 × non-zero count); normalized-integer weights MUST sum to exactly 1. Joint indices with non-zero weight MUST be unique per vertex; unused joint slots SHOULD be 0. A node with `skin` MUST have `mesh`, and all its primitives MUST have JOINTS_n/WEIGHTS_n.
- `POSITION` accessor MUST have `min`/`max`. Vertex attribute accessor offsets MUST be 4-byte aligned. Matrices are **column-major**.
- GLB: header `magic=0x46546C67 ("glTF"), version=2, length=total`. Chunks `[u32 length][u32 type][data]`: JSON chunk type `0x4E4F534A`, padded with spaces (0x20) to 4 bytes. BIN chunk type `0x004E4942`, padded with zeros. JSON comes first. buffers[0] has no `uri` and refers to the BIN chunk.
- Triangle front face = CCW (mode 4).

### 5.2 What UE's Interchange glTF importer does [V UE58 and UE54 source, identical in both unless noted]
- **Axis/handedness conversion** (`GLTFCore/Private/GLTF/ConversionUtilities.h`, byte-identical in 5.4 and 5.8):
  ```cpp
  inline FVector ConvertVec3(const FVector& Vec) { return {Vec.X, Vec.Z, Vec.Y}; }   // swap Y<->Z
  template<typename T> TQuat<T> ConvertQuat(const TQuat<T>& Q) { return TQuat<T>(-Q.X, -Q.Z, -Q.Y, Q.W); }
  inline FMatrix ConvertMat(const FMatrix& M) { /* transpose: glTF column-major -> UE row-major */ }
  ```
  So **UE = (gx, gz, gy) × 100 cm** and **q_UE = (−qx, −qz, −qy, qw)**. The swap is a mirror (det −1), which is how the right-handed to left-handed change happens. Consequences: glTF up +Y → UE +Z; glTF front +Z → **UE +Y** (the UE skeletal-mesh convention, same as Manny); glTF left +X → **UE +X** (Manny's left is +X). A glTF character built "facing +Z, left at +X" lands in UE oriented exactly like Manny. The inverse mapping has the same form (involution): glTF = (ux, uz, uy)/100, q_glTF = (−ux, −uz, −uy, w).
- **Units**: `static float GltfUnitConversionMultiplier = 100.f;` (InterchangeGltfPrivate.h). Node translations and local bind poses are scaled ×100 (`ScaleNodeTranslations`). Mesh vertices go through `MeshFactory.SetUniformScale(100)` ("GLTF is in meters while UE is in centimeters").
- **Which nodes are bones**: every node listed in any `skin.joints` gets type `Joint`. A skeleton's **root bone = the topmost joint reached by walking up parents while the parent is also a Joint** (`FindRootJointIndex`). A non-joint parent (e.g. a Blender "Armature" node) is **not** a bone; it stays a scene node. Skinned meshes are grouped by (mesh, topmost joint of the skin) using `GetRootNodeIndex`, which picks the joint in `skin.joints` closest to the scene root. **Use exactly one root joint**, list all bones in `skin.joints`, and make the root joint a top-level scene node.
- **Bind pose**: inverse bind matrices are converted (ConvertMat, then ConvertQuat/ConvertVec3 on the decomposed transform) and turned into per-joint local bind poses (`SetCustomBindPoseLocalTransform`). The node TRS is the "time-zero" transform (`SetCustomTimeZeroLocalTransform`). Pipeline option `bUseT0AsRefPose` ("Use T0 As Ref Pose") defaults to **false**, so the **ref pose comes from inverseBindMatrices**. Keep node TRS consistent with the IBMs. If the same joint appears in several skins with different IBMs, all IBMs are ignored, with a warning.
- **Influences**: only `JOINTS_0`/`WEIGHTS_0` are read (`GetJointInfluences` reads JOINTS_0/WEIGHTS_0; loop `for BoneIndex < 4`) in 5.4 and 5.8. JOINTS_1+ are silently dropped. [V FORUM 2745391] The bug was confirmed, ticketed UE-397404 and closed as a duplicate of the known issue **UE-392966**. Joint indices are read as u8/u16 VEC4 non-normalized. Weights are re-normalized by UE.
- **Names**: joint/node names come from `node.name`. Unnamed nodes get `<file>_joint_<i>` / `<file>_node_<i>`. Joint names are sanitized (`UE::Interchange::SanitizeName(Name, bIsJoint=true)`): spaces → `-`, `+` → `_`, and each char of `INVALID_OBJECTNAME_CHARACTERS` = `"' ,/.:|&!~\n\r\t@#(){}[]=;^%$\`` → `_`. A name equal to `None` becomes `Null`. Names like `spine_01`, `index_metacarpal_l` pass through **unchanged**.
- **Asset naming**: the skeletal mesh name = `<mesh.name>_<root joint name>` (translator naming policy, 5.4 and 5.8). [V FORUM 2740512] In **5.8** the shipped glTF pipeline presets set `CombineSkeletalMeshesBehavior = DoNotCombine`, so several mesh nodes sharing a skin import as **separate** skeletal meshes (5.3–5.7 combined them). The C++ default is `BySkeleton`. Fix: import dialog → Skeletal Meshes → Combine Skeletal Meshes = "Combine All That Use Same Skeleton", or use **one mesh node**.
- **Skinned mesh node placement**: the translator warns `"Node [%s] with a skinned mesh is not root. Parent transforms will not affect a skinned mesh."` → put the skinned mesh node at the top level with an identity transform. [V FORUM 2875623, UE 5.8.4] If the root joint has a parent node (e.g. identity "Armature"), the pipeline's Import Offset (scale/rotation) is applied **twice** to the mesh and once to the bones. Avoid parent nodes above the root joint. The forum's workaround is `AlignSkeletalMeshInScene = true` in a pre-pipeline.
- [V FORUM 1906626] In 5.4.x some glTF bones were missing after import. Epic: "we have a fix that is scheduled to come in 5.5.0".
- Other pipeline options [V UE58 headers]: `bImportSkeletalMeshes=true`, `bImportMorphTargets=true`, `bUpdateSkeletonReferencePose=false`, `bAddCurveMetadataToSkeleton=true`, `bTryAutoSelectSkeleton=false`, `bRecomputeNormals=true`, `bRecomputeTangents=true`, `bImportSockets=true`, `bBakeMeshes=true`.
- [U] UE does not insert an extra root bone for glTF. The topmost joint is the root (no evidence of any insertion in translator code). [U] Joints with no vertex weights are kept as bones (the skeleton is built from the joint scene-node tree). The recipe weights every joint anyway, so either way is safe.

### 5.3 Pitfall checklist
1. One top-level root joint (e.g. `root` at the origin), no "Armature"/empty parent above it. Mesh node top-level, identity TRS, `skin: 0`.
2. All bones in `skins[0].joints`, ordered parent-before-child (UE's own ordering doesn't need it, but it keeps IBM/hierarchy code simple).
3. ≤ 4 influences per vertex (only JOINTS_0/WEIGHTS_0 survive). JOINTS as u16 (5123), WEIGHTS as f32 (5126) summing to 1.
4. IBM = inverse(global bind matrix), column-major, bufferView with no target/byteStride. Node TRS = the same bind pose (UE ref pose comes from the IBMs by default).
5. POSITION min/max present, 4-byte aligned views, JSON padded with spaces, BIN with zeros.
6. Model facing glTF +Z with its left at +X, in meters → UE faces +Y, left at +X, cm (Manny-compatible).
7. Bone names: use `[A-Za-z0-9_]` only (Manny names) so they survive sanitization verbatim.
8. 5.8+: one mesh node, or set "Combine Skeletal Meshes" if there are several.
9. Joint rotations: identity rotations (as in the recipe) give bone axes equal to UE component axes. That is simplest for a kifive-owned skeleton, but Manny's real bones have per-bone axes (section 3.6). Animation authored for Manny will need the IK Retargeter or a delta-from-ref approach.

### 5.4 Recipe (numpy + struct + json): tested
Saved as `docs/research/reference/kifive_glb_recipe.py`; run as `python kifive_glb_recipe.py out.glb`. Produces the 64-bone Manny core skeleton with a bone-shaped octahedron per joint (each vertex weighted 1.0 to one joint).
```python
import json
import struct

import numpy as np

# glTF enums
FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
GLB_MAGIC, GLB_JSON, GLB_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


def ue_to_gltf_pos(p_cm):
    x, y, z = p_cm
    return np.array([x, z, y], dtype=np.float64) / 100.0


def ue_to_gltf_quat(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([-x, -z, -y, w], dtype=np.float64)


def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs(t, q=(0, 0, 0, 1)):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat3(q)
    m[:3, 3] = t
    return m


def _octahedron(a, b, radius):
    """Flat-shaded octahedron spanning a->b (bone shape). Returns (pos[24,3], nrm[24,3])."""
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-6:                      # leaf joint: small diamond around a
        d = np.array([0.0, 1.0, 0.0]) * radius * 2
        length = np.linalg.norm(d)
    u = d / length
    tmp = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 0, 1.0])
    v = np.cross(u, tmp); v /= np.linalg.norm(v)
    w = np.cross(u, v)
    mid = a + d * 0.2
    ring = [mid + radius * v, mid + radius * w, mid - radius * v, mid - radius * w]
    tip0, tip1 = a, a + d
    tris = []
    for i in range(4):
        r0, r1 = ring[i], ring[(i + 1) % 4]
        tris.append((tip0, r1, r0))       # CCW seen from outside (glTF front face = CCW)
        tris.append((tip1, r0, r1))
    pos, nrm = [], []
    for p0, p1, p2 in tris:
        n = np.cross(p1 - p0, p2 - p0)
        n /= (np.linalg.norm(n) or 1.0)
        pos += [p0, p1, p2]
        nrm += [n, n, n]
    return np.array(pos), np.array(nrm)


def write_skinned_glb(path, names, parents, local_t, local_q=None, radius=0.01, mesh_name="Body"):
    """names[i], parents[i] (-1 for the single root), local_t[i] (m, glTF), local_q[i] (xyzw).
    Joints must be ordered parent-before-child."""
    n = len(names)
    local_q = [np.array([0, 0, 0, 1.0])] * n if local_q is None else [np.asarray(q, float) for q in local_q]
    assert sum(1 for p in parents if p < 0) == 1, "exactly one root joint"
    glob = [None] * n
    for i in range(n):
        L = trs(local_t[i], local_q[i])
        glob[i] = L if parents[i] < 0 else glob[parents[i]] @ L
    world = np.array([g[:3, 3] for g in glob])
    ibm = np.array([np.linalg.inv(g) for g in glob])          # inverse bind matrices

    # geometry: one octahedron per joint, toward its first child
    first_child = {}
    for i, p in enumerate(parents):
        if p >= 0:
            first_child.setdefault(p, i)
    P, N, J, W = [], [], [], []
    for i in range(n):
        b = world[first_child[i]] if i in first_child else world[i]
        pos, nrm = _octahedron(world[i], b, radius)
        P.append(pos); N.append(nrm)
        J.append(np.tile([i, 0, 0, 0], (len(pos), 1)))
        W.append(np.tile([1.0, 0, 0, 0], (len(pos), 1)))
    P = np.concatenate(P).astype("<f4"); N = np.concatenate(N).astype("<f4")
    J = np.concatenate(J).astype("<u2"); W = np.concatenate(W).astype("<f4")
    idx = np.arange(len(P), dtype="<u4")
    idx_type = UNSIGNED_INT
    if len(P) < 65536:
        idx = idx.astype("<u2"); idx_type = UNSIGNED_SHORT

    blob = bytearray(); views = []; accs = []

    def add_view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        blob.extend(data); views.append(v)
        return len(views) - 1

    def add_acc(arr, ctype, atype, target=None, minmax=False):
        a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype,
             "count": int(arr.shape[0]), "type": atype}
        if minmax:
            a["min"] = arr.min(axis=0).astype(float).tolist()
            a["max"] = arr.max(axis=0).astype(float).tolist()
        accs.append(a)
        return len(accs) - 1

    a_pos = add_acc(P, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)   # POSITION needs min/max
    a_nrm = add_acc(N, FLOAT, "VEC3", ARRAY_BUFFER)
    a_jnt = add_acc(J, UNSIGNED_SHORT, "VEC4", ARRAY_BUFFER)       # JOINTS_0: u8/u16, not normalized
    a_wgt = add_acc(W, FLOAT, "VEC4", ARRAY_BUFFER)                # WEIGHTS_0: f32 (sum = 1)
    a_idx = add_acc(idx, idx_type, "SCALAR", ELEMENT_ARRAY_BUFFER)
    # MAT4 is column-major in glTF: numpy row-major M -> write M.T in C order
    ibm_cm = np.ascontiguousarray(ibm.transpose(0, 2, 1)).astype("<f4").reshape(n, 16)
    a_ibm = add_acc(ibm_cm, FLOAT, "MAT4")                         # no target / byteStride allowed

    nodes = []
    for i in range(n):
        nd = {"name": names[i], "translation": [float(x) for x in local_t[i]]}
        if not np.allclose(local_q[i], [0, 0, 0, 1]):
            nd["rotation"] = [float(x) for x in local_q[i]]
        kids = [k for k, p in enumerate(parents) if p == i]
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    root = parents.index(-1)
    mesh_node = len(nodes)
    nodes.append({"name": mesh_name, "mesh": 0, "skin": 0})      # top-level, identity transform

    gltf = {
        "asset": {"version": "2.0", "generator": "kifive make_skinned_glb"},
        "scene": 0,
        "scenes": [{"nodes": [root, mesh_node]}],                   # root joint is top-level (no 'Armature' parent)
        "nodes": nodes,
        "meshes": [{"name": mesh_name, "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
            "indices": a_idx, "mode": 4}]}],
        "skins": [{"name": "skin", "inverseBindMatrices": a_ibm, "joints": list(range(n)), "skeleton": root}],
        "accessors": accs,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)                                     # JSON chunk padded with spaces
    bin_ = bytes(blob) + b"\x00" * (-len(blob) % 4)                 # BIN chunk padded with zeros
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total))
        f.write(struct.pack("<II", len(js), GLB_JSON)); f.write(js)
        f.write(struct.pack("<II", len(bin_), GLB_BIN)); f.write(bin_)
    return gltf, P, J, W, glob, ibm


# --- UE5 Manny core skeleton, reference pose, UE component space (cm), center + left side.
#     Right side = mirror (x -> -x, "_l" -> "_r"). Source: SKM_Manny UE 5.8 export (see section 3).
MANNY_CORE_CL = [
    ("root", None, (0.00, 0.00, 0.00)), ("pelvis", "root", (0.00, 2.28, 95.90)),
    ("spine_01", "pelvis", (0.00, 2.05, 99.57)), ("spine_02", "spine_01", (0.00, 3.32, 106.24)),
    ("spine_03", "spine_02", (0.00, 4.25, 113.42)), ("spine_04", "spine_03", (0.00, 3.72, 121.93)),
    ("spine_05", "spine_04", (0.00, 0.53, 141.10)), ("neck_01", "spine_05", (0.00, -1.57, 152.80)),
    ("neck_02", "neck_01", (0.00, -0.35, 157.77)), ("head", "neck_02", (0.00, 0.66, 162.58)),
    ("clavicle_l", "spine_05", (1.43, -1.74, 146.30)), ("upperarm_l", "clavicle_l", (19.01, -2.56, 143.58)),
    ("lowerarm_l", "upperarm_l", (35.01, -1.91, 120.89)), ("hand_l", "lowerarm_l", (47.77, 15.70, 104.47)),
    ("thumb_01_l", "hand_l", (46.23, 18.50, 102.96)), ("thumb_02_l", "thumb_01_l", (45.19, 22.22, 100.91)),
    ("thumb_03_l", "thumb_02_l", (45.05, 24.23, 98.57)),
    ("index_metacarpal_l", "hand_l", (48.14, 19.70, 103.23)), ("index_01_l", "index_metacarpal_l", (50.53, 23.73, 99.68)),
    ("index_02_l", "index_01_l", (50.99, 25.94, 96.28)), ("index_03_l", "index_02_l", (50.81, 26.93, 93.89)),
    ("middle_metacarpal_l", "hand_l", (49.69, 18.13, 102.92)), ("middle_01_l", "middle_metacarpal_l", (52.65, 21.98, 99.22)),
    ("middle_02_l", "middle_01_l", (52.97, 24.27, 94.60)), ("middle_03_l", "middle_02_l", (52.39, 24.88, 92.28)),
    ("ring_metacarpal_l", "hand_l", (50.33, 17.13, 102.40)), ("ring_01_l", "ring_metacarpal_l", (53.69, 19.78, 98.72)),
    ("ring_02_l", "ring_01_l", (54.47, 21.69, 94.19)), ("ring_03_l", "ring_02_l", (54.15, 22.25, 92.01)),
    ("pinky_metacarpal_l", "hand_l", (50.95, 16.07, 101.90)), ("pinky_01_l", "pinky_metacarpal_l", (53.54, 17.63, 97.97)),
    ("pinky_02_l", "pinky_01_l", (54.55, 18.76, 94.47)), ("pinky_03_l", "pinky_02_l", (54.36, 19.20, 92.48)),
    ("thigh_l", "pelvis", (9.97, 2.54, 93.54)), ("calf_l", "thigh_l", (12.33, 2.60, 50.27)),
    ("foot_l", "calf_l", (14.09, -0.99, 8.24)), ("ball_l", "foot_l", (15.78, 13.93, 0.75)),
]


def manny_core():
    rows = list(MANNY_CORE_CL)
    for name, par, (x, y, z) in MANNY_CORE_CL:
        if name.endswith("_l"):
            rows.append((name[:-2] + "_r", par[:-2] + "_r" if par.endswith("_l") else par, (-x, y, z)))
    return rows


if __name__ == "__main__":
    import sys
    rows = manny_core()                                 # parent-before-child order preserved
    names = [r[0] for r in rows]
    parents = [-1 if r[1] is None else names.index(r[1]) for r in rows]
    world = {r[0]: ue_to_gltf_pos(r[2]) for r in rows}
    local_t = [world[n] - (world[rows[i][1]] if rows[i][1] else 0) for i, n in enumerate(names)]
    write_skinned_glb(sys.argv[1], names, parents, local_t)   # identity joint rotations
    print("wrote", sys.argv[1], len(names), "joints")
```

### 5.5 Validation performed (this session)
- **Khronos glTF-Validator 2.0.0-dev.3.10** (npm `gltf-validator`, `validateBytes`) on the recipe output `kifive_manny_core.glb` (64 joints, 1536 verts, 512 tris, 89 KB): **0 errors, 0 warnings, 0 infos, 0 hints**; `hasSkins: true`, `maxInfluences: 4`.
- A second test with random non-identity joint rotations (`test_rot.glb`) also gave 0 issues.
- **pygltflib 1.16.5** loads both files. Node names, `skins[0].joints` and IBM accessor are correct. IBMs read back from the BIN chunk match to 3e-8, and the bottom rows are (0,0,0,1).
- Numeric skinning self-check: Σ w·(G_j · IBM_j)·v = v at the bind pose, max error 0.0 (identity rotations) and 1e-16 (random rotations).
- **Not done**: an actual import into Unreal 5.5+ (no engine available here). The UE behaviour in 5.2 comes from reading the source.

### 5.6 Runtime conversion helpers (hub ↔ UE) [V from ConvertVec3/ConvertQuat above]
```python
def gltf_to_ue_pos(p_m):  x, y, z = p_m;  return (100*x, 100*z, 100*y)     # m, RH Y-up -> cm, LH Z-up
def ue_to_gltf_pos(p_cm): x, y, z = p_cm; return (x/100, z/100, y/100)
def swap_quat(q):         x, y, z, w = q; return (-x, -z, -y, w)          # glTF<->UE, both directions
```
These hold for any right-handed Y-up frame whose "front" is +Z and "left" is +X. For other hub frames (e.g. OpenCV: x right, y down, z forward), first rotate into that convention, then apply the swap.
