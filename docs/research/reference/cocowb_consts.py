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
