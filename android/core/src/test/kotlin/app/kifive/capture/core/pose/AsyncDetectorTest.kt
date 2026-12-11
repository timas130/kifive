package app.kifive.capture.core.pose

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.at
import app.kifive.capture.core.d
import app.kifive.capture.core.dArr
import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.i
import app.kifive.capture.core.image.ImageSource
import app.kifive.capture.core.image.YuvPlanes
import app.kifive.capture.core.image.YuvSource
import app.kifive.capture.core.l
import app.kifive.capture.core.m
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * The asynchronous person detector of [TopDownPipeline] (the phone's mode): the detector never
 * blocks a frame, its results are consumed by later frames, stale results are dropped, and the
 * frame rate stays regular while a 260 ms detector runs (the CPU detector time measured on the
 * phones in the first two-phone test). Simulated with a fake clock: camera frames every
 * 16.7 ms (60 fps), a processing thread that takes the newest frame when it is free (the
 * phone's one-slot mailbox), a pose model that costs [POSE_NS] and a detector that costs
 * [DET_NS] on its own thread.
 */
class AsyncDetectorTest {
    private val fx = TestFiles.json("pose2d/pose2d.json")
    private val w = fx.at("frame.width").i()
    private val h = fx.at("frame.height").i()
    private val upright = fx.at("frame.upright_deg").d()
    private val meta = fixtureMeta()
    private val src = RecordingSource(YuvSource(YuvPlanes.i420(TestFiles.bytes("pose2d/frame_320x240.i420"), w, h)), meta)
    /** The fixture person's keypoints in image pixels (`x, y, conf`). */
    private val personKpts: List<DoubleArray> = fx.at("decoded.keypoints").l().map { it.dArr() }
    private val personDets: DetectorOutput = fixtureDets()
    private val noDets = DetectorOutput(FloatArray(10), LongArray(2), 2)

    private fun fixtureMeta(): ModelMeta {
        val m = fx["model"].m()
        val det = fx["detector"].m()
        return ModelMeta.fromJson(
            mapOf(
                "id" to m["id"], "layout_id" to m["layout_id"], "num_kpts" to m["num_kpts"],
                "pose" to mapOf("input_w" to m["input_w"], "input_h" to m["input_h"], "simcc_split_ratio" to m["simcc_split_ratio"],
                    "mean" to m["mean"], "std" to m["std"], "color" to m["color"], "bbox_padding" to m["bbox_padding"]),
                "det" to mapOf("input_w" to det["input_w"], "input_h" to det["input_h"], "color" to det["color"],
                    "pad_value" to det["pad_value"], "score_threshold" to det["score_threshold"], "person_label" to det["person_label"]),
            ),
        )
    }

    private fun fixtureDets(): DetectorOutput {
        val det = fx["detector"].m()
        val rows = det["dets"].l()
        val d = FloatArray(5 * rows.size)
        for (i in rows.indices) for (k in 0 until 5) d[5 * i + k] = rows[i].dArr()[k].toFloat()
        return DetectorOutput(d, LongArray(rows.size) { (det["labels"].l()[it] as Number).toLong() }, rows.size)
    }

    /** One fake clock for the processing thread and (while its task runs) the detector thread. */
    class Clock {
        var now = 0L
    }

    /** Records the inverse warp of the last pose crop, so the fake pose model can answer in image space. */
    class RecordingSource(private val inner: ImageSource, private val meta: ModelMeta) : ImageSource by inner {
        var lastPoseInv: Affine2? = null
        override fun sample(
            inv: Affine2, outW: Int, outH: Int, mean: DoubleArray, std: DoubleArray, rgb: Boolean,
            border: Double, out: FloatArray, outOffset: Int,
        ) {
            if (outW == meta.pose.inputW && outH == meta.pose.inputH) lastPoseInv = inv
            inner.sample(inv, outW, outH, mean, std, rgb, border, out, outOffset)
        }
    }

    /**
     * A pose model that "sees" the fixture person at fixed image positions whatever the crop
     * (SimCC peaks at the person's keypoints mapped into the current crop), or nobody ([lost]);
     * fixture or custom detections.
     */
    inner class SimRunner(private val clock: Clock, var detNs: Long = DET_NS, var poseNs: Long = POSE_NS) : ModelRunner {
        override val meta: ModelMeta = this@AsyncDetectorTest.meta
        override val hasDetector = true
        override val backend = "sim"
        var dets: DetectorOutput = personDets
        var lost = false
        var detCalls = 0
        var failDetector = false

        override fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray) {
            clock.now += poseNs
            outX.fill(0f)
            outY.fill(0f)
            if (lost) return
            val toCrop = src.lastPoseInv!!.inverse()
            val wx = outX.size / meta.numKpts
            val wy = outY.size / meta.numKpts
            for ((j, k) in personKpts.withIndex()) {
                if (k[2] <= 0.0) continue
                val ix = Math.round(toCrop.x(k[0], k[1]) * 2.0).toInt().coerceIn(0, wx - 1)
                val iy = Math.round(toCrop.y(k[0], k[1]) * 2.0).toInt().coerceIn(0, wy - 1)
                outX[j * wx + ix] = k[2].toFloat()
                outY[j * wy + iy] = k[2].toFloat()
            }
        }

        override fun runDetector(input: FloatArray): DetectorOutput {
            detCalls++
            clock.now += detNs
            if (failDetector) throw IllegalStateException("HTP subsystem restart")
            return dets
        }
    }

    /**
     * The detector thread: a task submitted at `t` starts when the thread is free and finishes
     * [SimRunner.detNs] later; it is executed (on the fake clock of its own timeline) once the
     * processing thread's time passes its finish time.
     */
    class SimExecutor(private val clock: Clock, private val runner: () -> SimRunner) : Executor {
        private val queue = ArrayDeque<Pair<Runnable, Long>>()
        private var freeAt = 0L
        var runs = 0
        override fun execute(command: Runnable) {
            queue.addLast(command to clock.now)
        }

        fun runFinished(t: Long) {
            while (queue.isNotEmpty()) {
                val (task, submitted) = queue.first()
                val start = maxOf(submitted, freeAt)
                if (start + runner().detNs > t) return
                queue.removeFirst()
                val saved = clock.now
                clock.now = start
                task.run()
                freeAt = clock.now
                clock.now = saved
                runs++
            }
        }
    }

    class Processed(val frame: Int, val captureNs: Long, val startNs: Long, val endNs: Long, val res: Pose2DResult) {
        val busyNs: Long get() = endNs - startNs
    }

    /** Camera at 60 fps for [frames] frames; the processing thread takes the newest frame when free. */
    private fun simulate(
        pipe: TopDownPipeline, clock: Clock, exec: SimExecutor?, frames: Int, firstFrame: Int = 0,
        perFrame: (Int) -> Unit = {},
    ): List<Processed> {
        val out = ArrayList<Processed>()
        var free = firstFrame * PERIOD_NS
        var k = firstFrame
        val end = firstFrame + frames
        while (k < end) {
            val start = maxOf(k * PERIOD_NS, free)
            val idx = minOf((start / PERIOD_NS).toInt(), end - 1).coerceAtLeast(k)
            exec?.runFinished(start)
            perFrame(idx)
            clock.now = start
            val res = pipe.process(src, upright)
            out += Processed(idx, idx * PERIOD_NS, start, clock.now, res)
            free = clock.now
            k = idx + 1
        }
        return out
    }

    private fun maxIntervalMs(p: List<Processed>): Double =
        p.zipWithNext { a, b -> (b.captureNs - a.captureNs) / 1e6 }.maxOrNull() ?: 0.0

    @Test
    fun slowDetectorNeverBlocksFramesAndTheFrameRateStaysRegular() {
        // the synchronous reference pipeline: every detector run stalls the stream for 260 ms
        val syncClock = Clock()
        val syncRunner = SimRunner(syncClock)
        val sync = simulate(TopDownPipeline(syncRunner, PipelineConfig(), { syncClock.now }), syncClock, null, 300)
        val syncMax = maxIntervalMs(sync)
        println("sync detector: ${sync.size}/300 frames processed, max interval %.0f ms, %d detector runs".format(syncMax, syncRunner.detCalls))
        assertTrue(syncMax > 260.0, "the synchronous detector should stall the stream ($syncMax ms)")

        // the asynchronous pipeline with the same costs
        val clock = Clock()
        val runner = SimRunner(clock)
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(), { clock.now }, exec)
        assertTrue(pipe.asyncDetector)
        val res = simulate(pipe, clock, exec, 300)
        val maxInt = maxIntervalMs(res)
        val maxBusy = res.maxOf { it.busyNs } / 1e6
        println("async detector: ${res.size}/300 frames processed, max interval %.1f ms, max frame time %.1f ms, %d detector runs"
            .format(maxInt, maxBusy, exec.runs))
        assertEquals(300, res.size, "every camera frame is processed")
        assertTrue(maxInt < PERIOD_NS / 1e6 + 0.01, "max interval $maxInt ms")
        assertTrue(maxBusy <= POSE_NS / 1e6 + 1e-9, "a frame took $maxBusy ms: the detector blocked it")
        // nobody is known until the first detection (260 ms = 16 frames), then the person is never lost
        val first = res.indexOfFirst { it.res.person }
        assertEquals(DET_NS / PERIOD_NS + 1, first.toLong())
        assertTrue(res.drop(first).all { it.res.person })
        assertEquals(PersonBox.Source.DETECTOR, res[first].res.boxSource)
        assertTrue(res[first].res.detRan)
        assertEquals(DET_NS / 1e6, res[first].res.detMs, 1e-9)
        assertEquals(PersonBox.Source.TRACKER, res[first + 1].res.boxSource)
        // the periodic re-check keeps running (every 30 frames once the previous run finished)
        assertTrue(exec.runs >= 8, "detector runs ${exec.runs}")
        assertTrue(res.count { it.res.detSubmitted } in exec.runs..exec.runs + 1)
        // with the same detector box the tracked box stays (IoU >= 0.5): no detector box after the first
        assertTrue(res.drop(first + 1).all { it.res.boxSource == PersonBox.Source.TRACKER })
        // stage timing reported per frame
        val t = res[first + 2].res
        assertEquals(POSE_NS / 1e6, t.runMs, 1e-9)
        assertEquals(POSE_NS / 1e6, t.inferMs, 1e-9)
    }

    @Test
    fun detectorBoxReplacesTheTrackedBoxOnlyWhenTheyDisagree() {
        val clock = Clock()
        val runner = SimRunner(clock)
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(detectorInterval = 5), { clock.now }, exec)
        val warm = simulate(pipe, clock, exec, 40)
        assertTrue(warm.last().res.person)
        // the detector now sees "the person" in a small box elsewhere: IoU with the box tracked on
        // the frame it ran on < 0.5 -> its (older) box replaces the tracked one when it arrives
        runner.dets = DetectorOutput(floatArrayOf(250f, 10f, 310f, 90f, 0.9f), LongArray(1), 1)
        val next = simulate(pipe, clock, exec, 60, firstFrame = 40)
        val replaced = next.filter { it.res.detRan && it.res.boxSource == PersonBox.Source.DETECTOR }
        assertTrue(replaced.isNotEmpty(), "no replacement")
        // and runs that agree with the tracker leave it alone
        runner.dets = personDets
        val later = simulate(pipe, clock, exec, 80, firstFrame = 100)
        val tail = later.drop(40)
        assertTrue(tail.any { it.res.detRan })
        assertTrue(tail.all { it.res.boxSource == PersonBox.Source.TRACKER })
    }

    @Test
    fun resultsOfRunsStartedBeforeResetAreDropped() {
        val clock = Clock()
        val runner = SimRunner(clock)
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(), { clock.now }, exec)
        val r0 = pipe.process(src, upright)
        assertTrue(r0.detSubmitted)
        assertFalse(r0.person)
        assertTrue(pipe.detectorBusy)
        pipe.reset() // e.g. the stream paused: that detection is stale
        clock.now = DET_NS + PERIOD_NS
        exec.runFinished(clock.now)
        val r1 = pipe.process(src, upright)
        assertFalse(r1.detRan, "a result from before the reset was used")
        assertFalse(r1.person)
        assertTrue(r1.detSubmitted, "a new run starts right away")
        clock.now += DET_NS + PERIOD_NS
        exec.runFinished(clock.now)
        val r2 = pipe.process(src, upright)
        assertTrue(r2.detRan)
        assertTrue(r2.person)
    }

    @Test
    fun lostTrackerHoldsTheLastBoxUntilADetectionDecides() {
        val clock = Clock()
        val runner = SimRunner(clock, detNs = 400_000_000L)
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(holdBoxMs = 300, detectorInterval = 1000), { clock.now }, exec)
        val warm = simulate(pipe, clock, exec, 40)
        assertEquals(PersonBox.Source.TRACKER, warm.last().res.boxSource)
        // the person disappears (no keypoints) and the detector will find nobody
        runner.dets = noDets
        var lostAt = -1
        val res = simulate(pipe, clock, exec, 60, firstFrame = 40) { i -> if (lostAt < 0) { lostAt = i; runner.lost = true } }
        // frame 40 runs the pose on the tracked box (keypoints now empty); from frame 41 the tracker is lost
        val holds = res.filter { it.res.boxSource == PersonBox.Source.HOLD }
        assertTrue(holds.isNotEmpty())
        assertTrue(holds.all { it.res.person && it.res.score == 0.0 })
        val holdMs = (holds.last().startNs - holds.first().startNs) / 1e6
        assertTrue(holdMs <= 300.0, "held for $holdMs ms")
        assertTrue(holds.first().res.detSubmitted, "the first lost frame starts a detection")
        // after the hold: no person, no new hold; the detector (nobody) decides when it arrives
        val after = res.filter { it.startNs > holds.last().startNs }
        assertTrue(after.isNotEmpty() && after.none { it.res.person })
        assertTrue(after.any { it.res.detRan })

        // the pose on the held box finds the person again: the tracker resumes at once, without
        // waiting for the detector (whose late result then agrees and changes nothing)
        val clock2 = Clock()
        val r2 = SimRunner(clock2, detNs = 100_000_000L)
        val e2 = SimExecutor(clock2) { r2 }
        val p2 = TopDownPipeline(r2, PipelineConfig(holdBoxMs = 300, detectorInterval = 1000), { clock2.now }, e2)
        simulate(p2, clock2, e2, 40)
        var n = 0
        val res2 = simulate(p2, clock2, e2, 30, firstFrame = 40) { r2.lost = n++ == 0 }
        assertEquals(PersonBox.Source.TRACKER, res2[0].res.boxSource) // keypoints lost on this frame
        assertEquals(PersonBox.Source.HOLD, res2[1].res.boxSource)
        assertTrue(res2[1].res.score > 0.3)
        assertTrue(res2.drop(2).all { it.res.boxSource == PersonBox.Source.TRACKER && it.res.person })
        assertTrue(res2.any { it.res.detRan })
    }

    @Test
    fun emptySceneDetectorRateLimitAsync() {
        val clock = Clock()
        val runner = SimRunner(clock, detNs = 50_000_000L)
        runner.dets = noDets
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(emptySceneDetectorMs = 100), { clock.now }, exec)
        val res = simulate(pipe, clock, exec, 60)
        assertTrue(res.none { it.res.person })
        // one run per ~100 ms (each waits 100 ms from the start of the previous empty one)
        assertTrue(exec.runs in 8..10, "runs ${exec.runs}")
        // the default (0) runs back to back
        val c2 = Clock()
        val r2 = SimRunner(c2, detNs = 50_000_000L).apply { dets = noDets }
        val e2 = SimExecutor(c2) { r2 }
        simulate(TopDownPipeline(r2, PipelineConfig(), { c2.now }, e2), c2, e2, 60)
        assertTrue(e2.runs >= 18, "runs ${e2.runs}")
    }

    @Test
    fun detectorErrorsSurfaceOnTheProcessingThread() {
        val clock = Clock()
        val runner = SimRunner(clock).apply { failDetector = true }
        val exec = SimExecutor(clock) { runner }
        val pipe = TopDownPipeline(runner, PipelineConfig(), { clock.now }, exec)
        pipe.process(src, upright)
        clock.now = 2 * DET_NS
        exec.runFinished(clock.now)
        val e = assertThrows(DetectorFailedException::class.java) { pipe.process(src, upright) }
        assertTrue(e.cause is IllegalStateException)
    }

    @Test
    fun withoutExecutorOrDetectorThePipelineIsSynchronous() {
        val clock = Clock()
        val runner = SimRunner(clock)
        assertFalse(TopDownPipeline(runner, PipelineConfig(), { clock.now }).asyncDetector)
        val noDet = object : ModelRunner by runner {
            override val hasDetector = false
        }
        assertFalse(TopDownPipeline(noDet, PipelineConfig(), { clock.now }, Executor { it.run() }).asyncDetector)
    }

    @Test
    fun realDetectorThread() {
        // a real executor thread and a detector that sleeps: frames on this thread stay fast
        val sim = SimRunner(Clock())
        val runner = object : ModelRunner by sim {
            @Volatile var detCalls = 0
            override fun runDetector(input: FloatArray): DetectorOutput {
                detCalls++
                Thread.sleep(400)
                return personDets
            }
        }
        val exec = Executors.newSingleThreadExecutor { r -> Thread(r, "test-detect").apply { isDaemon = true } }
        try {
            val pipe = TopDownPipeline(runner, PipelineConfig(detectorInterval = 10), detectorExecutor = exec)
            var worstMs = 0.0
            var person = 0
            val t0 = System.nanoTime()
            while (System.nanoTime() - t0 < 1_500_000_000L) {
                val a = System.nanoTime()
                val r = pipe.process(src, upright)
                worstMs = maxOf(worstMs, (System.nanoTime() - a) / 1e6)
                if (r.person) person++
                Thread.sleep(10)
            }
            println("real detector thread: worst frame %.1f ms with a 400 ms detector, %d frames with a person, %d runs"
                .format(worstMs, person, runner.detCalls))
            assertTrue(worstMs < 200.0, "a frame waited for the detector ($worstMs ms)")
            assertTrue(person > 0)
            assertTrue(runner.detCalls >= 2)
            assertTrue(pipe.awaitDetectorIdle(2000))
        } finally {
            exec.shutdownNow()
            exec.awaitTermination(2, TimeUnit.SECONDS)
        }
    }

    companion object {
        const val PERIOD_NS = 16_666_667L
        const val POSE_NS = 8_000_000L
        const val DET_NS = 260_000_000L
    }
}
