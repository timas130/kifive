package app.kifive.capture.core.pose

import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.geometry.pmod
import app.kifive.capture.core.image.ImageSource
import kotlin.math.roundToInt

/**
 * The model side of the pipeline, implemented on the phone by ONNX Runtime (QNN HTP / CPU) and
 * in tests by fakes or desktop ONNX Runtime. All calls come from one thread (the processing
 * thread), which the QNN HTP backend requires for its per-thread power settings.
 */
interface ModelRunner : AutoCloseable {
    val meta: ModelMeta

    /** True if a person detector is available ([runDetector] may be called). */
    val hasDetector: Boolean

    /** Short backend label for STATUS / UI, e.g. "qnn-htp" or "cpu". */
    val backend: String

    /**
     * Run the pose model on [input] (NCHW `1 x 3 x input_h x input_w`, normalised) and write
     * `simcc_x` (`K x 2*input_w`) into [outX] and `simcc_y` (`K x 2*input_h`) into [outY].
     */
    fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray)

    /** Run the detector on [input] (NCHW `1 x 3 x det_h x det_w`, raw 0..255 in the meta's colour order). */
    fun runDetector(input: FloatArray): DetectorOutput

    override fun close() {}
}

/** Tunables of SPEC 4.7 steps 3/4/6 (defaults = the spec / the hub reference). */
data class PipelineConfig(
    /** The detector also runs every N frames while tracking (SPEC: default 30). */
    val detectorInterval: Int = 30,
    val trackConf: Double = 0.3,
    val trackMinKpts: Int = 6,
    val trackExpand: Double = 0.10,
    /** A detector box replaces the tracked box when their IoU is below this. */
    val replaceIou: Double = 0.5,
    /** Parabolic sub-bin SimCC refinement. */
    val refine: Boolean = true,
    /**
     * While nobody is tracked and the last detector run found nobody, the detector runs at most
     * once per this many ms (0 = on every such frame, the reference behaviour); the frames in
     * between are reported without a person. Saves the CPU detector on an empty scene.
     */
    val emptySceneDetectorMs: Long = 0,
)

/** Everything the phone puts into a FRAME packet, plus intermediates for the UI and tests. */
class Pose2DResult(
    /** `numKpts x 3` (x, y in image px, conf); all zero when there is no person. */
    val keypoints: DoubleArray,
    val numKpts: Int,
    /** Image bounds (x1, y1, x2, y2) of the person box (zeros: none). */
    val bbox: DoubleArray,
    /** Detector score, or mean tracker keypoint confidence. */
    val score: Double,
    val person: Boolean,
    val boxSource: PersonBox.Source,
    val uprightDeg: Double,
    val box: PersonBox?,
    /** Crop centre (image px) and size (upright px) after padding + aspect fix. */
    val center: DoubleArray?,
    val scale: DoubleArray?,
    /** image -> model input, and model input -> image. */
    val warp: Affine2?,
    val invWarp: Affine2?,
    val detRan: Boolean,
    val detMs: Double,
    val poseMs: Double,
    /** Detector + crop + pose + decode wall time. */
    val inferMs: Double,
)

/**
 * The phone's per-frame 2D pipeline (SPEC 4.7 steps 2-6), a mirror of
 * `kifive_hub.pose2d.TopDownPose2D._process`: tracker box from the previous keypoints, detector
 * when there is none and every [PipelineConfig.detectorInterval] frames, mmpose crop with the
 * upright rotation, pose model, SimCC decode, map back to image pixels.
 *
 * Keeps tracker state between frames; use one instance per camera stream and [reset] when the
 * stream restarts. Not thread-safe (one processing thread).
 */
class TopDownPipeline(
    runner: ModelRunner,
    config: PipelineConfig = PipelineConfig(),
    private val clockNs: () -> Long = System::nanoTime,
) {
    var config: PipelineConfig = config
        set(value) {
            field = value.copy(detectorInterval = maxOf(1, value.detectorInterval))
        }

    var runner: ModelRunner = runner
        private set

    private lateinit var meta: ModelMeta
    private var numKpts = 0
    private var inputW = 0
    private var inputH = 0
    private var wx = 0
    private var wy = 0
    private lateinit var poseInput: FloatArray
    private lateinit var simccX: FloatArray
    private lateinit var simccY: FloatArray
    private var detInput: FloatArray? = null
    private var simcc: SimccResult? = null

    private var prevKpts: DoubleArray? = null
    private var lastBox: PersonBox? = null
    private var sinceDet = 0
    /** [clockNs] of the last detector run that found nobody while nobody was tracked, or null. */
    private var emptyDetNs: Long? = null

    init {
        this.config = config
        bind(runner)
    }

    /** Switch to another model (e.g. after a download); also resets the tracker. */
    fun setRunner(r: ModelRunner) {
        bind(r)
    }

    private fun bind(r: ModelRunner) {
        runner = r
        meta = r.meta
        numKpts = meta.numKpts
        inputW = meta.pose.inputW
        inputH = meta.pose.inputH
        wx = (inputW * meta.pose.simccSplitRatio).roundToInt()
        wy = (inputH * meta.pose.simccSplitRatio).roundToInt()
        poseInput = FloatArray(3 * inputW * inputH)
        simccX = FloatArray(numKpts * wx)
        simccY = FloatArray(numKpts * wy)
        val d = meta.det
        detInput = if (r.hasDetector && d != null) FloatArray(3 * d.inputW * d.inputH) else null
        simcc = SimccResult(numKpts)
        reset()
    }

    /** Forget the tracked person (the next frame runs the detector). */
    fun reset() {
        prevKpts = null
        lastBox = null
        sinceDet = config.detectorInterval
        emptyDetNs = null
    }

    /** The pose model input of the last processed frame (NCHW floats). */
    val lastPoseInput: FloatArray get() = poseInput

    /** Letterboxed detector tensor of the quarter-turn upright image + the letterbox inverse. */
    fun detectorInput(src: ImageSource, uprightDeg: Double, out: FloatArray): Geometry.Letterbox {
        val d = meta.det ?: throw IllegalStateException("model has no detector")
        val tq = Geometry.quantizeUpright(uprightDeg)
        val lb = Geometry.letterboxInverse(src.width, src.height, tq, d.inputW, d.inputH)
        src.sample(lb.inv, d.inputW, d.inputH, ZERO3, ONE3, d.rgb, d.padValue, out, 0)
        return lb
    }

    /** Run the detector and return the person candidates in image coordinates. */
    fun detect(src: ImageSource, uprightDeg: Double): List<Candidate> {
        val d = meta.det ?: return emptyList()
        val buf = detInput ?: return emptyList()
        val lb = detectorInput(src, uprightDeg, buf)
        val out = runner.runDetector(buf)
        return Detections.decode(out, lb.inv, uprightDeg, d.scoreThreshold, d.personLabel)
    }

    /** Box for the next frame from keypoints (SPEC 4.7 step 3), or null. */
    fun trackedBox(kpts: DoubleArray?, uprightDeg: Double): PersonBox? {
        if (kpts == null) return null
        return Tracker.trackedBox(kpts, numKpts, uprightDeg, config.trackConf, config.trackMinKpts, config.trackExpand)
    }

    /** Crop geometry for a box: `(center, scale, warp, invWarp)`. */
    fun cropGeometry(box: PersonBox, uprightDeg: Double): CropGeometry {
        val sc = Geometry.cropScale(box.w, box.h, meta.pose.bboxPadding, inputW, inputH)
        val rot = -uprightDeg // mmpose's rot turns the crop content counter-clockwise
        val warp = Geometry.warpMatrix(box.cx, box.cy, sc[0], rot, inputW, inputH, inv = false)
        val inv = Geometry.warpMatrix(box.cx, box.cy, sc[0], rot, inputW, inputH, inv = true)
        return CropGeometry(doubleArrayOf(box.cx, box.cy), sc, warp, inv)
    }

    class CropGeometry(val center: DoubleArray, val scale: DoubleArray, val warp: Affine2, val inv: Affine2)

    /** Sample the pose model input for [box] into [lastPoseInput]. */
    fun crop(src: ImageSource, box: PersonBox, uprightDeg: Double): CropGeometry {
        val g = cropGeometry(box, uprightDeg)
        src.sample(g.inv, inputW, inputH, meta.pose.mean, meta.pose.std, meta.pose.rgb, 0.0, poseInput, 0)
        return g
    }

    /** Crop + pose model + decode -> keypoints (`K x 3`, float32-rounded like the reference). */
    fun estimate(src: ImageSource, box: PersonBox, uprightDeg: Double): Pair<DoubleArray, CropGeometry> {
        val g = crop(src, box, uprightDeg)
        runner.runPose(poseInput, simccX, simccY)
        val dec = SimCC.decode(simccX, wx, simccY, wy, numKpts, meta.pose.simccSplitRatio, config.refine, simcc)
        val k = DoubleArray(3 * numKpts)
        for (j in 0 until numKpts) {
            val c = dec.conf[j]
            if (c > 0.0) {
                val lx = dec.locs[2 * j]
                val ly = dec.locs[2 * j + 1]
                k[3 * j] = g.inv.x(lx, ly).toFloat().toDouble()
                k[3 * j + 1] = g.inv.y(lx, ly).toFloat().toDouble()
                k[3 * j + 2] = c.toFloat().toDouble()
            }
        }
        return k to g
    }

    /** The last SimCC decode (for diagnostics/tests). */
    val lastSimcc: SimccResult? get() = simcc

    /** Process one frame; [uprightDeg] is the upright rotation `theta` (SPEC 4.7 step 2). */
    fun process(src: ImageSource, uprightDeg: Double): Pose2DResult {
        val t0 = clockNs()
        val theta = pmod(uprightDeg, 360.0)
        val prevBounds = lastBox?.bounds()
        val tracked = trackedBox(prevKpts, theta)
        sinceDet++
        var detRan = false
        var detMs = 0.0
        var box: PersonBox? = tracked
        if (tracked == null || sinceDet >= config.detectorInterval) {
            val hasDetector = runner.hasDetector && meta.det != null
            val lastEmpty = emptyDetNs
            val emptySceneWait = tracked == null && lastEmpty != null &&
                t0 - lastEmpty < config.emptySceneDetectorMs * 1_000_000L
            if (hasDetector && !emptySceneWait) {
                val td = clockNs()
                val cands = detect(src, theta)
                detMs = (clockNs() - td) / 1e6
                detRan = true
                sinceDet = 0
                val i = Detections.select(cands, prevBounds)
                val best = if (i != null) cands[i].box else null
                if (tracked == null) {
                    box = best
                    emptyDetNs = if (best == null) td else null
                } else if (best != null && Geometry.iou(best.bounds(), tracked.bounds()) < config.replaceIou) {
                    box = best
                }
            } else if (tracked == null && !hasDetector) {
                // No detector: the whole (upright) image is the person box.
                val w1 = (src.width - 1).toDouble()
                val h1 = (src.height - 1).toDouble()
                box = PersonBox.fromPoints(
                    doubleArrayOf(0.0, w1, w1, 0.0), doubleArrayOf(0.0, 0.0, h1, h1), 4, theta, 0.0, 0.0,
                    PersonBox.Source.FULL,
                )
                sinceDet = 0
            }
        }

        if (box == null) {
            prevKpts = null
            lastBox = null
            return Pose2DResult(
                keypoints = DoubleArray(3 * numKpts), numKpts = numKpts, bbox = DoubleArray(4), score = 0.0,
                person = false, boxSource = PersonBox.Source.NONE, uprightDeg = theta, box = null, center = null,
                scale = null, warp = null, invWarp = null, detRan = detRan, detMs = detMs, poseMs = 0.0,
                inferMs = (clockNs() - t0) / 1e6,
            )
        }

        val tp = clockNs()
        val (kpts, g) = estimate(src, box, theta)
        val poseMs = (clockNs() - tp) / 1e6
        var score = box.score
        if (box.source == PersonBox.Source.FULL) {
            val n = minOf(app.kifive.capture.core.layout.Layouts.TRACK_KPT_COUNT, numKpts)
            var s = 0.0
            var c = 0
            for (j in 0 until n) if (kpts[3 * j + 2] >= config.trackConf) { s += kpts[3 * j + 2]; c++ }
            score = if (c > 0) s / c else 0.0
        }
        prevKpts = kpts
        lastBox = box
        return Pose2DResult(
            keypoints = kpts, numKpts = numKpts, bbox = box.bounds(), score = score, person = true,
            boxSource = box.source, uprightDeg = theta, box = box, center = g.center, scale = g.scale,
            warp = g.warp, invWarp = g.inv, detRan = detRan, detMs = detMs, poseMs = poseMs,
            inferMs = (clockNs() - t0) / 1e6,
        )
    }

    companion object {
        private val ZERO3 = doubleArrayOf(0.0, 0.0, 0.0)
        private val ONE3 = doubleArrayOf(1.0, 1.0, 1.0)
    }
}
