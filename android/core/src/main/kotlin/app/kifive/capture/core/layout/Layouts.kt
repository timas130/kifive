package app.kifive.capture.core.layout

/**
 * Keypoint layouts (SPEC section 6), mirrored from the hub's `kifive_hub/layouts.py` (the
 * authoritative tables; sources in docs/research/layouts.md). "left"/"right" always mean the
 * **subject's** side.
 *
 * * layout 1, COCO-WholeBody-133: body 0-16, feet 17-22, face 23-90 (iBUG-300W 68 points,
 *   `23 + ibug`), left hand 91-111, right hand 112-132.
 * * layout 2, Halpe-26: COCO body 0-16, 17 head (top), 18 neck, 19 hip (centre), feet 20-25.
 */
class Layout(
    val id: Int,
    val name: String,
    val names: List<String>,
    val flipPairs: List<Pair<Int, Int>>,
    /** Indices usable for person-box tracking (body + feet). */
    val bodyIndices: IntArray,
    val centerPoints: IntArray,
    /** Named index groups: body, feet, face, left_hand, right_hand (layout 1) / body, feet, extra (layout 2). */
    val groups: Map<String, IntArray>,
    aliases: List<Pair<String, Int>>,
    /** Keypoint pairs drawn as lines in the on-screen overlay. */
    val skeletonEdges: List<Pair<Int, Int>>,
) {
    val numKpts: Int get() = names.size

    private val index: Map<String, Int> = HashMap<String, Int>().also { m ->
        names.forEachIndexed { i, n -> m[n] = i }
        for ((n, i) in aliases) {
            require(i in names.indices) { "alias $n -> $i out of range" }
            m.putIfAbsent(n, i)
        }
    }

    /** Index of a semantic name or alias, null if this layout has no such keypoint. */
    fun idx(name: String): Int? = index[name]

    fun group(name: String): IntArray = groups[name] ?: IntArray(0)

    /** Permutation that exchanges left and right keypoints. */
    val flipPerm: IntArray
        get() = IntArray(numKpts) { it }.also { p -> for ((a, b) in flipPairs) { p[a] = b; p[b] = a } }
}

object Layouts {
    const val LAYOUT_COCO_WHOLEBODY = 1
    const val LAYOUT_HALPE26 = 2

    // ---- COCO-WholeBody constants (same names as layouts.py) --------------------------------
    const val FACE0 = 23
    const val LHAND0 = 91
    const val RHAND0 = 112
    const val HAND_WRIST = 0
    val HAND_THUMB = intArrayOf(1, 2, 3, 4)
    val HAND_INDEX = intArrayOf(5, 6, 7, 8)
    val HAND_MIDDLE = intArrayOf(9, 10, 11, 12)
    val HAND_RING = intArrayOf(13, 14, 15, 16)
    val HAND_PINKY = intArrayOf(17, 18, 19, 20)

    /** Keypoints 0..22 drive the person-box tracker (SPEC 4.7 step 3). */
    const val TRACK_KPT_COUNT = 23

    val COCO_BODY_NAMES = listOf(
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    )
    val COCO_FOOT_NAMES = listOf(
        "left_big_toe", "left_small_toe", "left_heel",
        "right_big_toe", "right_small_toe", "right_heel",
    )

    private val MM_HAND = listOf(
        "hand_root",
        "thumb1", "thumb2", "thumb3", "thumb4",
        "forefinger1", "forefinger2", "forefinger3", "forefinger4",
        "middle_finger1", "middle_finger2", "middle_finger3", "middle_finger4",
        "ring_finger1", "ring_finger2", "ring_finger3", "ring_finger4",
        "pinky_finger1", "pinky_finger2", "pinky_finger3", "pinky_finger4",
    )

    /** Names exactly as in mmpose's coco_wholebody meta (accepted as aliases). */
    val COCO_WB_MMPOSE_NAMES: List<String> =
        COCO_BODY_NAMES + COCO_FOOT_NAMES + (0 until 68).map { "face-$it" } +
            MM_HAND.map { "left_$it" } + MM_HAND.map { "right_$it" }

    /** kifive semantic names (hub-interfaces.md). */
    val COCO_WB_NAMES: List<String> =
        COCO_BODY_NAMES + COCO_FOOT_NAMES + (0 until 68).map { "face_$it" } +
            (0 until 21).map { "left_hand_$it" } + (0 until 21).map { "right_hand_$it" }

    /** Left <-> right flip pairs (mmpose 'swap' fields), 61 pairs. */
    val COCO_WB_FLIP_PAIRS: List<Pair<Int, Int>> =
        listOf(1 to 2, 3 to 4, 5 to 6, 7 to 8, 9 to 10, 11 to 12, 13 to 14, 15 to 16, 17 to 20, 18 to 21, 19 to 22) +
            listOf(
                0 to 16, 1 to 15, 2 to 14, 3 to 13, 4 to 12, 5 to 11, 6 to 10, 7 to 9,
                17 to 26, 18 to 25, 19 to 24, 20 to 23, 21 to 22,
                31 to 35, 32 to 34,
                36 to 45, 37 to 44, 38 to 43, 39 to 42, 40 to 47, 41 to 46,
                48 to 54, 49 to 53, 50 to 52, 55 to 59, 56 to 58,
                60 to 64, 61 to 63, 65 to 67,
            ).map { (a, b) -> (FACE0 + a) to (FACE0 + b) } +
            (0 until 21).map { (LHAND0 + it) to (RHAND0 + it) }

    val COCO_WB_CENTER_POINTS = intArrayOf(0, 31, 50, 51, 52, 53, 56, 74, 80, 85, 89)

    private fun handAliases(side: String, base: Int): List<Pair<String, Int>> {
        val out = ArrayList<Pair<String, Int>>()
        out += "${side}_wrist_h" to base + HAND_WRIST
        listOf("cmc", "mcp", "ip", "tip").forEachIndexed { j, n -> out += "${side}_thumb_$n" to base + HAND_THUMB[j] }
        val fingers = mapOf("index" to HAND_INDEX, "middle" to HAND_MIDDLE, "ring" to HAND_RING, "pinky" to HAND_PINKY)
        for ((f, idx) in fingers) {
            listOf("mcp", "pip", "dip", "tip").forEachIndexed { j, n -> out += "${side}_${f}_$n" to base + idx[j] }
        }
        return out
    }

    // body limbs shared by both layouts (COCO indices 0..16)
    private val BODY_EDGES = listOf(
        5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 11, 6 to 12, 11 to 12,
        11 to 13, 13 to 15, 12 to 14, 14 to 16, 0 to 1, 0 to 2, 1 to 3, 2 to 4,
    )

    private fun handEdges(base: Int): List<Pair<Int, Int>> {
        val e = ArrayList<Pair<Int, Int>>()
        for (finger in listOf(HAND_THUMB, HAND_INDEX, HAND_MIDDLE, HAND_RING, HAND_PINKY)) {
            e += (base + HAND_WRIST) to (base + finger[0])
            for (j in 0 until 3) e += (base + finger[j]) to (base + finger[j + 1])
        }
        return e
    }

    val COCO_WHOLEBODY: Layout = run {
        val aliases = handAliases("left", LHAND0) + handAliases("right", RHAND0) +
            COCO_WB_MMPOSE_NAMES.mapIndexedNotNull { i, n -> if (n != COCO_WB_NAMES[i]) n to i else null }
        val faceEdges = ArrayList<Pair<Int, Int>>()
        // jaw 0-16, brows 17-21 / 22-26, nose 27-30 / 31-35, eyes 36-41 / 42-47 (closed), lips 48-59 / 60-67 (closed)
        fun chain(a: Int, b: Int, closed: Boolean = false) {
            for (i in a until b) faceEdges += (FACE0 + i) to (FACE0 + i + 1)
            if (closed) faceEdges += (FACE0 + b) to (FACE0 + a)
        }
        chain(0, 16); chain(17, 21); chain(22, 26); chain(27, 30); chain(31, 35)
        chain(36, 41, true); chain(42, 47, true); chain(48, 59, true); chain(60, 67, true)
        Layout(
            id = 1,
            name = "COCO-WholeBody-133",
            names = COCO_WB_NAMES,
            flipPairs = COCO_WB_FLIP_PAIRS,
            bodyIndices = IntArray(23) { it },
            centerPoints = COCO_WB_CENTER_POINTS,
            groups = linkedMapOf(
                "body" to IntArray(17) { it },
                "feet" to IntArray(6) { 17 + it },
                "face" to IntArray(68) { FACE0 + it },
                "left_hand" to IntArray(21) { LHAND0 + it },
                "right_hand" to IntArray(21) { RHAND0 + it },
            ),
            aliases = aliases,
            skeletonEdges = BODY_EDGES + listOf(
                15 to 17, 15 to 18, 15 to 19, 16 to 20, 16 to 21, 16 to 22, // feet
                9 to LHAND0, 10 to RHAND0,
            ) + handEdges(LHAND0) + handEdges(RHAND0) + faceEdges,
        )
    }

    val HALPE26_NAMES: List<String> = COCO_BODY_NAMES + listOf(
        "head", "neck", "hip",
        "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe", "left_heel", "right_heel",
    )
    val HALPE26_FLIP_PAIRS: List<Pair<Int, Int>> = listOf(
        1 to 2, 3 to 4, 5 to 6, 7 to 8, 9 to 10, 11 to 12, 13 to 14, 15 to 16, 20 to 21, 22 to 23, 24 to 25,
    )

    val HALPE26: Layout = Layout(
        id = 2,
        name = "Halpe-26",
        names = HALPE26_NAMES,
        flipPairs = HALPE26_FLIP_PAIRS,
        bodyIndices = IntArray(26) { it },
        centerPoints = intArrayOf(0, 17, 18, 19),
        groups = linkedMapOf(
            "body" to IntArray(17) { it },
            "feet" to intArrayOf(20, 21, 22, 23, 24, 25),
            "extra" to intArrayOf(17, 18, 19),
        ),
        aliases = emptyList(),
        skeletonEdges = BODY_EDGES + listOf(
            17 to 18, 18 to 19, 15 to 20, 15 to 22, 15 to 24, 16 to 21, 16 to 23, 16 to 25,
        ),
    )

    val ALL: Map<Int, Layout> = mapOf(1 to COCO_WHOLEBODY, 2 to HALPE26)

    fun get(layoutId: Int): Layout = ALL[layoutId] ?: throw NoSuchElementException("unknown keypoint layout id $layoutId")

    fun getOrNull(layoutId: Int): Layout? = ALL[layoutId]
}
