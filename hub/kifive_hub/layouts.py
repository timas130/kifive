"""Keypoint layouts (SPEC section 6): names, flip pairs, groups and named face sub-ranges.

Two layouts are supported, identified by the ``layout_id`` byte of a FRAME packet:

* ``1`` COCO-WholeBody-133 (RTMW / DWPose / rtmlib "coco133"): body 0-16, feet 17-22,
  face 23-90 (iBUG-300W 68 points, ``23 + ibug``), left hand 91-111, right hand 112-132.
* ``2`` Halpe-26 (RTMPose body7-halpe26): COCO body 0-16, 17 head (top), 18 neck, 19 hip
  (centre), feet interleaved L/R 20-25.

"left"/"right" always mean the **subject's** anatomical side (see docs/research/layouts.md 1.2).
Tables, flip pairs and centre points are taken from docs/research/reference/cocowb_consts.py
(checked there against mmpose and rtmlib).

Semantic names (``Layout.idx``): COCO body/feet names (``nose`` ... ``right_heel``), Halpe extras
``head``, ``neck``, ``hip``; face ``face_0`` .. ``face_67`` (iBUG 0-based); hands
``left_hand_0`` .. ``left_hand_20`` / ``right_hand_*`` plus the aliases ``{side}_wrist_h``,
``{side}_thumb_{cmc,mcp,ip,tip}``, ``{side}_{index,middle,ring,pinky}_{mcp,pip,dip,tip}``. The
original mmpose names (``face-0``, ``left_hand_root``, ``left_forefinger1``, ...) are accepted
as aliases too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "Layout",
    "LAYOUTS",
    "COCO_WHOLEBODY",
    "HALPE26",
    "LAYOUT_COCO_WHOLEBODY",
    "LAYOUT_HALPE26",
    "get_layout",
    # COCO-WholeBody constants
    "COCO_BODY_NAMES",
    "COCO_FOOT_NAMES",
    "COCO_WB_NAMES",
    "COCO_WB_MMPOSE_NAMES",
    "COCO_WB_FLIP_PAIRS",
    "COCO_WB_CENTER_POINTS",
    "COCO_WB_SIGMAS",
    "BODY",
    "FEET",
    "FACE",
    "LHAND",
    "RHAND",
    "FACE0",
    "LHAND0",
    "RHAND0",
    "HAND_WRIST",
    "HAND_THUMB",
    "HAND_INDEX",
    "HAND_MIDDLE",
    "HAND_RING",
    "HAND_PINKY",
    "HAND_FINGERS",
    "FACE_JAW",
    "FACE_CHIN",
    "FACE_RBROW",
    "FACE_LBROW",
    "FACE_NOSE_BRIDGE",
    "FACE_NASION",
    "FACE_NOSE_TIP",
    "FACE_NOSE_LOWER",
    "FACE_SUBNASALE",
    "FACE_REYE",
    "FACE_LEYE",
    "FACE_LIPS_OUTER",
    "FACE_LIPS_INNER",
    "REYE_LIDS",
    "REYE_CORNERS",
    "LEYE_LIDS",
    "LEYE_CORNERS",
    "RBROW_OUTER",
    "RBROW_INNER",
    "LBROW_INNER",
    "LBROW_OUTER",
    "MOUTH_CORNERS_OUTER",
    "MOUTH_CORNERS_INNER",
    "MOUTH_INNER_VERTICAL",
    "MOUTH_OUTER_VERTICAL",
    "HALPE26_NAMES",
    "HALPE26_FLIP_PAIRS",
    "HALPE26_CENTER_POINTS",
]


@dataclass(frozen=True)
class Layout:
    """A keypoint layout. Instances are immutable and shared (``LAYOUTS``)."""

    id: int
    name: str
    num_kpts: int
    names: tuple[str, ...]
    flip_pairs: tuple[tuple[int, int], ...]
    body_indices: tuple[int, ...]
    center_points: tuple[int, ...] = ()
    #: Named index groups: ``body``, ``feet``, ``face``, ``left_hand``, ``right_hand`` (layout 1)
    #: or ``body``, ``feet``, ``extra`` (layout 2). Absent groups are empty tuples.
    groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    #: Extra names accepted by :meth:`idx` (alias -> index).
    aliases: tuple[tuple[str, int], ...] = ()
    _index: dict[str, int] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if len(self.names) != self.num_kpts:
            raise ValueError(f"layout {self.id}: {len(self.names)} names for {self.num_kpts} kpts")
        index: dict[str, int] = {}
        for i, n in enumerate(self.names):
            index[n] = i
        for n, i in self.aliases:
            if not 0 <= i < self.num_kpts:
                raise ValueError(f"alias {n!r} -> {i} out of range")
            index.setdefault(n, i)
        object.__setattr__(self, "_index", index)

    def idx(self, name: str) -> int | None:
        """Index of a semantic name or alias, ``None`` if this layout has no such keypoint."""
        return self._index.get(name)

    def require(self, name: str) -> int:
        """Like :meth:`idx` but raises ``KeyError`` for unknown names."""
        i = self._index.get(name)
        if i is None:
            raise KeyError(f"layout {self.name} has no keypoint {name!r}")
        return i

    def group(self, name: str) -> tuple[int, ...]:
        """Indices of a named group (empty tuple when the layout lacks it)."""
        for g, idx in self.groups:
            if g == name:
                return idx
        return ()

    @property
    def flip_perm(self) -> tuple[int, ...]:
        """Permutation ``perm`` such that ``kpts_swapped = kpts[perm]`` exchanges left and right."""
        perm = list(range(self.num_kpts))
        for a, b in self.flip_pairs:
            perm[a], perm[b] = b, a
        return tuple(perm)


# --------------------------------------------------------------------------------------------
# COCO-WholeBody 133
# --------------------------------------------------------------------------------------------

COCO_BODY_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)                                                                         # 0..16
COCO_FOOT_NAMES: tuple[str, ...] = (
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
)                                                                         # 17..22

BODY = range(0, 17)
FEET = range(17, 23)
FACE = range(23, 91)
LHAND = range(91, 112)
RHAND = range(112, 133)
FACE0 = 23                 # COCO index = FACE0 + iBUG-68 0-based index
LHAND0, RHAND0 = 91, 112   # hand keypoint = base + within-hand offset

# within-hand offsets (add LHAND0 / RHAND0)
HAND_WRIST = 0
HAND_THUMB = (1, 2, 3, 4)       # CMC, MCP, IP, tip
HAND_INDEX = (5, 6, 7, 8)       # MCP, PIP, DIP, tip
HAND_MIDDLE = (9, 10, 11, 12)
HAND_RING = (13, 14, 15, 16)
HAND_PINKY = (17, 18, 19, 20)
HAND_FINGERS: dict[str, tuple[int, int, int, int]] = {
    "thumb": HAND_THUMB, "index": HAND_INDEX, "middle": HAND_MIDDLE,
    "ring": HAND_RING, "pinky": HAND_PINKY,
}

# Face regions (COCO indices; subject's sides; ranges are python ranges)
FACE_JAW = range(23, 40)          # 23 = subject-right temple/ear level ... 31 = chin ... 39 = subject-left
FACE_CHIN = 31                    # iBUG 8
FACE_RBROW = range(40, 45)        # subject's right brow: 40 outer -> 44 inner
FACE_LBROW = range(45, 50)        # subject's left brow : 45 inner -> 49 outer
FACE_NOSE_BRIDGE = range(50, 54)  # 50 top (nasion) -> 53 nose tip
FACE_NASION = 50
FACE_NOSE_TIP = 53
FACE_NOSE_LOWER = range(54, 59)   # 54 right ala, 56 subnasale (centre), 58 left ala
FACE_SUBNASALE = 56
FACE_REYE = range(59, 65)         # 59 outer corner, 60/61 upper lid (outer/inner), 62 inner corner, 63/64 lower lid (inner/outer)
FACE_LEYE = range(65, 71)         # 65 inner corner, 66/67 upper lid (inner/outer), 68 outer corner, 69/70 lower lid (outer/inner)
FACE_LIPS_OUTER = range(71, 83)   # 71 right corner, 74 upper-lip top centre, 77 left corner, 80 lower-lip bottom centre
FACE_LIPS_INNER = range(83, 91)   # 83 right inner corner, 85 upper inner centre, 87 left inner corner, 89 lower inner centre
# eye openness pairs (upper, lower) and corner pairs (outer, inner)
REYE_LIDS: tuple[tuple[int, int], ...] = ((60, 64), (61, 63))
REYE_CORNERS: tuple[int, int] = (59, 62)
LEYE_LIDS: tuple[tuple[int, int], ...] = ((67, 69), (66, 70))
LEYE_CORNERS: tuple[int, int] = (68, 65)
RBROW_OUTER, RBROW_INNER = 40, 44
LBROW_INNER, LBROW_OUTER = 45, 49
MOUTH_CORNERS_OUTER: tuple[int, int] = (71, 77)   # (right, left)
MOUTH_CORNERS_INNER: tuple[int, int] = (83, 87)   # (right, left)
MOUTH_INNER_VERTICAL: tuple[int, int] = (85, 89)  # (upper, lower)
MOUTH_OUTER_VERTICAL: tuple[int, int] = (74, 80)  # (upper, lower)

_MM_HAND = (
    "hand_root",
    "thumb1", "thumb2", "thumb3", "thumb4",
    "forefinger1", "forefinger2", "forefinger3", "forefinger4",
    "middle_finger1", "middle_finger2", "middle_finger3", "middle_finger4",
    "ring_finger1", "ring_finger2", "ring_finger3", "ring_finger4",
    "pinky_finger1", "pinky_finger2", "pinky_finger3", "pinky_finger4",
)

#: Names exactly as in mmpose's coco_wholebody dataset meta (``face-0``, ``left_hand_root``...).
COCO_WB_MMPOSE_NAMES: tuple[str, ...] = (
    COCO_BODY_NAMES + COCO_FOOT_NAMES
    + tuple(f"face-{i}" for i in range(68))
    + tuple("left_" + n for n in _MM_HAND)
    + tuple("right_" + n for n in _MM_HAND)
)

#: kifive semantic names (hub-interfaces.md).
COCO_WB_NAMES: tuple[str, ...] = (
    COCO_BODY_NAMES + COCO_FOOT_NAMES
    + tuple(f"face_{i}" for i in range(68))
    + tuple(f"left_hand_{k}" for k in range(21))
    + tuple(f"right_hand_{k}" for k in range(21))
)

#: left<->right flip pairs (exactly mmpose's 'swap' fields), 61 pairs.
COCO_WB_FLIP_PAIRS: tuple[tuple[int, int], ...] = tuple(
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
#: Keypoints without a mirror partner.
COCO_WB_CENTER_POINTS: tuple[int, ...] = (0, 31, 50, 51, 52, 53, 56, 74, 80, 85, 89)

#: COCO-WholeBody OKS sigmas (per keypoint, relative to object scale), a prior on 2D noise.
COCO_WB_SIGMAS: tuple[float, ...] = (
    # body 0-16
    .026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089,
    # feet 17-22
    .068, .066, .066, .092, .094, .094,
    # face 23-90
    .042, .043, .044, .043, .040, .035, .031, .025, .020, .023, .029, .032, .037, .038, .043, .041, .045,
    .013, .012, .011, .011, .012, .012, .011, .011, .013, .015, .009, .007, .007, .007, .012, .009, .008, .016,
    .010, .017, .011, .009, .011, .009, .007, .013, .008, .011, .012, .010, .034, .008, .008, .009, .008, .008,
    .007, .010, .008, .009, .009, .009, .007, .007, .008, .011, .008, .008, .008, .010, .008,
    # left hand 91-111
    .029, .022, .035, .037, .047, .026, .025, .024, .035, .018, .024, .022, .026, .017, .021, .021, .032, .020, .019, .022, .031,
    # right hand 112-132
    .029, .022, .035, .037, .047, .026, .025, .024, .035, .018, .024, .022, .026, .017, .021, .021, .032, .020, .019, .022, .031,
)


def _hand_aliases(side: str, base: int) -> list[tuple[str, int]]:
    out = [(f"{side}_wrist_h", base + HAND_WRIST)]
    for j, k in zip(("cmc", "mcp", "ip", "tip"), HAND_THUMB):
        out.append((f"{side}_thumb_{j}", base + k))
    for finger in ("index", "middle", "ring", "pinky"):
        for j, k in zip(("mcp", "pip", "dip", "tip"), HAND_FINGERS[finger]):
            out.append((f"{side}_{finger}_{j}", base + k))
    return out


def _coco_wb() -> Layout:
    aliases: list[tuple[str, int]] = []
    aliases += _hand_aliases("left", LHAND0)
    aliases += _hand_aliases("right", RHAND0)
    aliases += [(n, i) for i, n in enumerate(COCO_WB_MMPOSE_NAMES) if n != COCO_WB_NAMES[i]]
    groups = (
        ("body", tuple(BODY)),
        ("feet", tuple(FEET)),
        ("face", tuple(FACE)),
        ("left_hand", tuple(LHAND)),
        ("right_hand", tuple(RHAND)),
    )
    return Layout(
        id=1,
        name="COCO-WholeBody-133",
        num_kpts=133,
        names=COCO_WB_NAMES,
        flip_pairs=COCO_WB_FLIP_PAIRS,
        body_indices=tuple(range(0, 23)),
        center_points=COCO_WB_CENTER_POINTS,
        groups=groups,
        aliases=tuple(aliases),
    )


# --------------------------------------------------------------------------------------------
# Halpe-26
# --------------------------------------------------------------------------------------------

HALPE26_NAMES: tuple[str, ...] = COCO_BODY_NAMES + (
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe", "left_heel", "right_heel",
)
HALPE26_FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (20, 21), (22, 23), (24, 25),
)
HALPE26_CENTER_POINTS: tuple[int, ...] = (0, 17, 18, 19)


def _halpe26() -> Layout:
    return Layout(
        id=2,
        name="Halpe-26",
        num_kpts=26,
        names=HALPE26_NAMES,
        flip_pairs=HALPE26_FLIP_PAIRS,
        body_indices=tuple(range(26)),
        center_points=HALPE26_CENTER_POINTS,
        groups=(
            ("body", tuple(range(17))),
            ("feet", (20, 21, 22, 23, 24, 25)),
            ("extra", (17, 18, 19)),
        ),
        aliases=(),
    )


COCO_WHOLEBODY: Layout = _coco_wb()
HALPE26: Layout = _halpe26()
LAYOUT_COCO_WHOLEBODY = 1
LAYOUT_HALPE26 = 2

LAYOUTS: dict[int, Layout] = {1: COCO_WHOLEBODY, 2: HALPE26}


def get_layout(layout_id: int) -> Layout:
    """Layout by id; raises ``KeyError`` for unknown ids."""
    try:
        return LAYOUTS[int(layout_id)]
    except KeyError:
        raise KeyError(f"unknown keypoint layout id {layout_id}") from None
