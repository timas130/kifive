package app.kifive.capture.core.pose

import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.geometry.pmod
import app.kifive.capture.core.image.ImageSource
import app.kifive.capture.core.image.YuvFrame
import app.kifive.capture.core.image.YuvFrameSource
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.roundToInt

/**
 * The model side of the pipeline, implemented on the phone by ONNX Runtime (QNN HTP / CPU) and
 * in tests by fakes or desktop ONNX Runtime. [runPose] is always called from one thread (the
 * processing thread), which the QNN HTP backend requires for its per-thread power settings.
 * [runDetector] is called either from that thread too (synchronous pipeline) or from one
 * detector thread ([TopDownPipeline] with a detector executor), never concurrently with itself;
 * it may run while [runPose] runs on the processing thread.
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

    /**
     * Run the detector on [input] (NCHW `1 x 3 x det_h x det_w`, raw 0..255 in the meta's colour
     * order). The returned arrays may be reused by the next call.
     */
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
    /**
     * Asynchronous detector only: when the tracker loses the person, the pose model keeps running
     * on the last box ([PersonBox.Source.HOLD]) for at most this many ms, until a detector result
     * decides (0 = never; frames without a box are reported without a person).
     */
    val holdBoxMs: Long = 0,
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
    /**
     * A detector result was used for this frame: run on this frame (synchronous pipeline), or a
     * finished asynchronous run consumed by this frame.
     */
    val detRan: Boolean,
    /** Detector wall time (letterbox + model + decode) of that run; with the asynchronous detector it did not delay this frame. */
    val detMs: Double,
    /** Crop + pose model + decode wall time. */
    val poseMs: Double,
    /** Wall time of this frame on the calling thread: (synchronous detector +) crop + pose + decode. */
    val inferMs: Double,
    /** Pose crop sampling ([TopDownPipeline.crop]). */
    val sampleMs: Double = 0.0,
    /** [ModelRunner.runPose]. */
    val runMs: Double = 0.0,
    /** SimCC decode + mapping to image pixels. */
    val decodeMs: Double = 0.0,
    /** Detector letterbox sampling and [ModelRunner.runDetector] parts of [detMs]. */
    val detInputMs: Double = 0.0,
    val detRunMs: Double = 0.0,
    /** An asynchronous detector run was started on this frame (its frame copy cost [snapshotMs]). */
    val detSubmitted: Boolean = false,
    val snapshotMs: Double = 0.0,
)

/**
 * A finished asynchronous detector run (see [TopDownPipeline] with a detector executor).
 * [trackedBounds] / [prevBounds] are the tracked box and the previous frame's box of the frame
 * the detector ran on, [submitNs] the pipeline clock when it was started.
 */
class DetectorRun(
    val generation: Int,
    val candidates: List<Candidate>,
    val trackedBounds: DoubleArray?,
    val prevBounds: DoubleArray?,
    val submitNs: Long,
    val inputMs: Double,
    val runMs: Double,
    val totalMs: Double,
    val error: Throwable?,
)

/** The detector failed on the detector thread (e.g. an ORT error); thrown from [TopDownPipeline.process]. */
class DetectorFailedException(cause: Throwable) : RuntimeException("detector failed: ${cause.message}", cause)

/**
 * The phone's per-frame 2D pipeline (SPEC 4.7 steps 2-6), a mirror of
 * `kifive_hub.pose2d.TopDownPose2D._process`: tracker box from the previous keypoints, detector
 * when there is none and every [PipelineConfig.detectorInterval] frames, mmpose crop with the
 * upright rotation, pose model, SimCC decode, map back to image pixels.
 *
 * **Detector modes.** Without [detectorExecutor] the detector runs synchronously inside
 * [process] (the reference behaviour, pinned by the fixtures). With an executor (the phone) it
 * never blocks a frame: when a detection is wanted (nobody tracked, or the periodic re-check is
 * due) and no run is in flight, [process] copies the frame ([ImageSource.copyTo], a bulk copy)
 * and the executor letterboxes it and runs the detector; frames keep using the tracker box
 * meanwhile. A later frame consumes the result: with nobody tracked its best box becomes the
 * box (it is from an older frame; the tracker refines it on the next frame); while tracking it
 * replaces the tracked box when its IoU with the box tracked *on the frame the detector ran on*
 * is below [PipelineConfig.replaceIou]. When the tracker loses the person, the last box is held
 * for up to [PipelineConfig.holdBoxMs] until a detection decides. One run at a time; results of
 * runs started before [reset] / [setRunner] are dropped.
 *
 * Keeps tracker state between frames; use one instance per camera stream and [reset] when the
 * stream restarts. [process] is not thread-safe (one processing thread).
 */
class TopDownPipeline(
    runner: ModelRunner,
    config: PipelineConfig = PipelineConfig(),
    private val clockNs: () -> Long = System::nanoTime,
    private val detectorExecutor: Executor? = null,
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

    // ---- asynchronous detector (processing thread, except the fields guarded by detLock) ----
    private val detLock = ReentrantLock()
    private val detIdle = detLock.newCondition()
    /** A run is in flight or its result waits to be consumed (guarded by `detLock`). */
    private var detPending = false
    /** A run is executing, i.e. uses its runner (guarded by `detLock`). */
    private var detRunning = false
    private var detResult: DetectorRun? = null
    private var generation = 0
    private val detFrame = YuvFrame()
    private val detSource = YuvFrameSource(detFrame)
    private var holdBox: PersonBox? = null
    private var holdSinceNs = 0L

    init {
        this.config = config
        bind(runner)
    }

    /** True when the detector runs asynchronously (an executor was given and the model has a detector). */
    val asyncDetector: Boolean get() = detectorExecutor != null && runner.hasDetector && meta.det != null

    /**
     * Switch to another model (e.g. after a download); also resets the tracker. An asynchronous
     * run of the old runner may still be executing: close the old runner only after
     * [awaitDetectorIdle] (or on the detector executor).
     */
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
        // a fresh buffer: an asynchronous run of the previous runner may still be writing the old one
        detInput = if (r.hasDetector && d != null) FloatArray(3 * d.inputW * d.inputH) else null
        simcc = SimccResult(numKpts)
        reset()
    }

    /** Forget the tracked person (the next frame runs the detector); drops pending detector results. */
    fun reset() {
        prevKpts = null
        lastBox = null
        sinceDet = config.detectorInterval
        emptyDetNs = null
        holdBox = null
        generation++
    }

    /** Wait until no asynchronous detector run executes (true), at most [timeoutMs] (false on timeout). */
    fun awaitDetectorIdle(timeoutMs: Long): Boolean {
        var left = timeoutMs * 1_000_000L
        detLock.withLock {
            while (detRunning) {
                if (left <= 0) return false
                left = detIdle.awaitNanos(left)
            }
        }
        return true
    }

    /** True while an asynchronous run is in flight or its result was not consumed yet. */
    val detectorBusy: Boolean get() = detLock.withLock { detPending }

    /** The pose model input of the last processed frame (NCHW floats). */
    val lastPoseInput: FloatArray get() = poseInput

    /** Letterboxed detector tensor of the quarter-turn upright image + the letterbox inverse. */
    fun detectorInput(src: ImageSource, uprightDeg: Double, out: FloatArray): Geometry.Letterbox {
        val d = meta.det ?: throw IllegalStateException("model has no detector")
        return letterbox(src, uprightDeg, d, out)
    }

    private fun letterbox(src: ImageSource, uprightDeg: Double, d: ModelMeta.DetMeta, out: FloatArray): Geometry.Letterbox {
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
        val e = estimateTimed(src, box, uprightDeg)
        return e.kpts to e.geometry
    }

    private class Estimate(val kpts: DoubleArray, val geometry: CropGeometry, val sampleMs: Double, val runMs: Double, val decodeMs: Double)

    private fun estimateTimed(src: ImageSource, box: PersonBox, uprightDeg: Double): Estimate {
        val t0 = clockNs()
        val g = crop(src, box, uprightDeg)
        val t1 = clockNs()
        runner.runPose(poseInput, simccX, simccY)
        val t2 = clockNs()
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
        val t3 = clockNs()
        return Estimate(k, g, ms(t1 - t0), ms(t2 - t1), ms(t3 - t2))
    }

    /** The last SimCC decode (for diagnostics/tests). */
    val lastSimcc: SimccResult? get() = simcc

    /** Process one frame; [uprightDeg] is the upright rotation `theta` (SPEC 4.7 step 2). */
    fun process(src: ImageSource, uprightDeg: Double): Pose2DResult =
        if (asyncDetector) processAsync(src, uprightDeg) else processSync(src, uprightDeg)

    private fun processSync(src: ImageSource, uprightDeg: Double): Pose2DResult {
        val t0 = clockNs()
        val theta = pmod(uprightDeg, 360.0)
        val prevBounds = lastBox?.bounds()
        val tracked = trackedBox(prevKpts, theta)
        sinceDet++
        var detRan = false
        var detMs = 0.0
        var detInputMs = 0.0
        var detRunMs = 0.0
        var box: PersonBox? = tracked
        if (tracked == null || sinceDet >= config.detectorInterval) {
            val hasDetector = runner.hasDetector && meta.det != null
            val lastEmpty = emptyDetNs
            val emptySceneWait = tracked == null && lastEmpty != null &&
                t0 - lastEmpty < config.emptySceneDetectorMs * 1_000_000L
            if (hasDetector && !emptySceneWait) {
                val d = meta.det!!
                val buf = detInput!!
                val td = clockNs()
                val lb = letterbox(src, theta, d, buf)
                val ti = clockNs()
                val out = runner.runDetector(buf)
                val tr = clockNs()
                val cands = Detections.decode(out, lb.inv, theta, d.scoreThreshold, d.personLabel)
                detMs = ms(clockNs() - td)
                detInputMs = ms(ti - td)
                detRunMs = ms(tr - ti)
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
        return finish(src, theta, box, t0, detRan, detMs, detInputMs, detRunMs, false, 0.0)
    }

    private fun processAsync(src: ImageSource, uprightDeg: Double): Pose2DResult {
        val t0 = clockNs()
        val theta = pmod(uprightDeg, 360.0)
        val prevBounds = lastBox?.bounds()
        val tracked = trackedBox(prevKpts, theta)
        sinceDet++
        var box: PersonBox? = tracked
        if (tracked != null) holdBox = null

        // 1. a finished detector run decides (with nobody tracked) or may replace the tracked box
        val done = takeDetection()
        if (done != null) {
            done.error?.let { throw DetectorFailedException(it) }
            val i = Detections.select(done.candidates, done.prevBounds)
            val best = if (i != null) done.candidates[i].box else null
            if (tracked == null) {
                box = best
                emptyDetNs = if (best == null) done.submitNs else null
                holdBox = null
            } else {
                val tb = done.trackedBounds
                if (best != null && tb != null && Geometry.iou(best.bounds(), tb) < config.replaceIou) box = best
            }
        } else if (tracked == null) {
            // 2. tracker lost and nothing decided yet: hold the last box for a moment
            val last = lastBox
            if (holdBox == null && last != null && config.holdBoxMs > 0) {
                holdBox = last.copy(source = PersonBox.Source.HOLD)
                holdSinceNs = t0
            }
            val hb = holdBox
            if (hb != null) {
                if (t0 - holdSinceNs <= config.holdBoxMs * 1_000_000L) box = hb else holdBox = null
            }
        }

        // 3. start a detector run when one is wanted and none is in flight
        val want = if (tracked == null) box == null || box.source == PersonBox.Source.HOLD else sinceDet >= config.detectorInterval
        val lastEmpty = emptyDetNs
        val emptySceneWait = tracked == null && box == null && lastEmpty != null &&
            t0 - lastEmpty < config.emptySceneDetectorMs * 1_000_000L
        var submitted = false
        var snapMs = 0.0
        if (want && !emptySceneWait && !detectorBusy) {
            val s = submitDetection(src, theta, tracked?.bounds(), prevBounds, t0)
            if (s != null) {
                snapMs = s
                submitted = true
                sinceDet = 0
            }
        }
        return finish(
            src, theta, box, t0, done != null, done?.totalMs ?: 0.0, done?.inputMs ?: 0.0, done?.runMs ?: 0.0,
            submitted, snapMs,
        )
    }

    /** Pose on [box] (or the empty result) and the tracker state for the next frame. */
    private fun finish(
        src: ImageSource, theta: Double, box: PersonBox?, t0: Long, detRan: Boolean, detMs: Double,
        detInputMs: Double, detRunMs: Double, submitted: Boolean, snapMs: Double,
    ): Pose2DResult {
        if (box == null) {
            prevKpts = null
            lastBox = null
            return Pose2DResult(
                keypoints = DoubleArray(3 * numKpts), numKpts = numKpts, bbox = DoubleArray(4), score = 0.0,
                person = false, boxSource = PersonBox.Source.NONE, uprightDeg = theta, box = null, center = null,
                scale = null, warp = null, invWarp = null, detRan = detRan, detMs = detMs, poseMs = 0.0,
                inferMs = ms(clockNs() - t0), detInputMs = detInputMs, detRunMs = detRunMs,
                detSubmitted = submitted, snapshotMs = snapMs,
            )
        }

        val tp = clockNs()
        val e = estimateTimed(src, box, theta)
        val kpts = e.kpts
        val g = e.geometry
        val poseMs = ms(clockNs() - tp)
        var score = box.score
        if (box.source == PersonBox.Source.FULL || box.source == PersonBox.Source.HOLD) {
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
            inferMs = ms(clockNs() - t0), sampleMs = e.sampleMs, runMs = e.runMs, decodeMs = e.decodeMs,
            detInputMs = detInputMs, detRunMs = detRunMs, detSubmitted = submitted, snapshotMs = snapMs,
        )
    }

    /** The finished run of the current generation, if any (older results are dropped). */
    private fun takeDetection(): DetectorRun? {
        val r = detLock.withLock {
            val x = detResult ?: return null
            detResult = null
            detPending = false
            x
        }
        return if (r.generation == generation) r else null
    }

    /**
     * Copy the frame and start a detector run on the executor; returns the copy time (ms), or
     * null when the executor refused the task (shut down).
     */
    private fun submitDetection(
        src: ImageSource, theta: Double, trackedBounds: DoubleArray?, prevBounds: DoubleArray?, nowNs: Long,
    ): Double? {
        val exec = detectorExecutor ?: return null
        val r = runner
        val d = meta.det ?: return null
        val buf = detInput ?: return null
        val gen = generation
        val ts = clockNs()
        src.copyTo(detFrame)
        val snapMs = ms(clockNs() - ts)
        detLock.withLock {
            detPending = true
            detRunning = true
        }
        val task = Runnable {
            val result = try {
                val a = clockNs()
                val lb = letterbox(detSource, theta, d, buf)
                val b = clockNs()
                val out = r.runDetector(buf)
                val c = clockNs()
                val cands = Detections.decode(out, lb.inv, theta, d.scoreThreshold, d.personLabel)
                DetectorRun(gen, cands, trackedBounds, prevBounds, nowNs, ms(b - a), ms(c - b), ms(clockNs() - a), null)
            } catch (e: Throwable) {
                DetectorRun(gen, emptyList(), trackedBounds, prevBounds, nowNs, 0.0, 0.0, 0.0, e)
            }
            detLock.withLock {
                detResult = result
                detRunning = false
                detIdle.signalAll()
            }
        }
        try {
            exec.execute(task)
        } catch (e: RejectedExecutionException) {
            detLock.withLock {
                detPending = false
                detRunning = false
                detIdle.signalAll()
            }
            return null
        }
        return snapMs
    }

    companion object {
        private val ZERO3 = doubleArrayOf(0.0, 0.0, 0.0)
        private val ONE3 = doubleArrayOf(1.0, 1.0, 1.0)

        private fun ms(ns: Long): Double = ns / 1e6
    }
}
