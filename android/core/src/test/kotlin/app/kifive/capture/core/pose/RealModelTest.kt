package app.kifive.capture.core.pose

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.at
import app.kifive.capture.core.d
import app.kifive.capture.core.dArr
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.i
import app.kifive.capture.core.image.YuvPlanes
import app.kifive.capture.core.image.YuvSource
import app.kifive.capture.core.l
import app.kifive.capture.core.m
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/**
 * Runs the real RTMW model (and optionally the YOLOX detector) through desktop ONNX Runtime on
 * the fixture frame and compares with the fixture's expected keypoints.
 *
 * Enabled when `KIFIVE_MODEL_DIR` is set: either a hub model directory (`meta.json`,
 * `pose.onnx`, optional `det.onnx`) or an extracted mmdeploy `onnx_sdk` directory with
 * `end2end.onnx` (then the fixture's RTMW-m parameters are used). `KIFIVE_DET_MODEL` may point
 * to the YOLOX `end2end.onnx` (or its directory) to also run the real detector.
 */
class RealModelTest {

    /** [ModelRunner] on desktop ONNX Runtime (CPU EP, single thread for determinism). */
    class OrtDesktopRunner(
        override val meta: ModelMeta, poseFile: File, detFile: File?,
    ) : ModelRunner {
        private val env = OrtEnvironment.getEnvironment()
        private val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(1) }
        private val pose = env.createSession(poseFile.path, opts)
        private val det = detFile?.let { env.createSession(it.path, opts) }
        private val poseIn = pose.inputNames.first()
        private val poseOut = pose.outputNames.toList().let { if ("simcc_x" in it && "simcc_y" in it) listOf("simcc_x", "simcc_y") else it.take(2) }
        override val hasDetector: Boolean get() = det != null
        override val backend: String = "cpu-desktop"
        var lastDets: FloatArray? = null

        override fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray) {
            val shape = longArrayOf(1, 3, meta.pose.inputH.toLong(), meta.pose.inputW.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { t ->
                pose.run(mapOf(poseIn to t)).use { r ->
                    (r.get(poseOut[0]).get() as OnnxTensor).floatBuffer.get(outX)
                    (r.get(poseOut[1]).get() as OnnxTensor).floatBuffer.get(outY)
                }
            }
        }

        override fun runDetector(input: FloatArray): DetectorOutput {
            val s = det ?: error("no detector")
            val d = meta.det!!
            val shape = longArrayOf(1, 3, d.inputH.toLong(), d.inputW.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { t ->
                s.run(mapOf(s.inputNames.first() to t)).use { r ->
                    val names = s.outputNames.toList()
                    val dn = if ("dets" in names) "dets" else names[0]
                    val ln = if ("labels" in names) "labels" else names[1]
                    val dt = r.get(dn).get() as OnnxTensor
                    val lt = r.get(ln).get() as OnnxTensor
                    val n = dt.info.shape[1].toInt()
                    val dets = FloatArray(5 * n).also { dt.floatBuffer.get(it) }
                    val labels = LongArray(n)
                    when (lt.info.type) {
                        ai.onnxruntime.OnnxJavaType.INT64 -> lt.longBuffer.get(labels)
                        else -> { val ib = lt.intBuffer; for (k in 0 until n) labels[k] = ib.get(k).toLong() }
                    }
                    lastDets = dets
                    return DetectorOutput(dets, labels, n)
                }
            }
        }

        override fun close() {
            pose.close(); det?.close(); opts.close()
        }
    }

    private val fx = TestFiles.json("pose2d/pose2d.json")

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

    private fun resolve(): Triple<ModelMeta, File, File?>? {
        val dirName = System.getenv("KIFIVE_MODEL_DIR")?.takeIf { it.isNotBlank() } ?: return null
        val dir = File(dirName)
        val detEnv = System.getenv("KIFIVE_DET_MODEL")?.takeIf { it.isNotBlank() }?.let { File(it) }
            ?.let { if (it.isDirectory) File(it, "end2end.onnx") else it }?.takeIf { it.isFile }
        val metaFile = File(dir, "meta.json")
        if (metaFile.isFile) {
            val meta = ModelMeta.parse(metaFile.readText())
            val det = meta.det?.let { File(dir, it.file) }?.takeIf { it.isFile } ?: detEnv
            return Triple(meta, File(dir, meta.pose.file), det)
        }
        val e2e = File(dir, "end2end.onnx")
        require(e2e.isFile) { "KIFIVE_MODEL_DIR=$dir has neither meta.json nor end2end.onnx" }
        return Triple(fixtureMeta(), e2e, detEnv)
    }

    @Test
    fun realModelOnFixtureFrame() {
        val r = resolve()
        assumeTrue(r != null, "KIFIVE_MODEL_DIR not set: real-model test skipped")
        val (meta, poseFile, detFile) = r!!
        assumeTrue(meta.layoutId == 1 && meta.numKpts == 133 && meta.pose.inputW == 192, "fixture is for RTMW 256x192")
        val w = fx.at("frame.width").i()
        val h = fx.at("frame.height").i()
        val upright = fx.at("frame.upright_deg").d()
        val src = YuvSource(YuvPlanes.i420(TestFiles.bytes("pose2d/frame_320x240.i420"), w, h))
        val det = fx["detector"].m()
        println("real model: pose=$poseFile det=${detFile ?: "(fixture detections)"}")

        OrtDesktopRunner(meta, poseFile, detFile).use { ort ->
            // Without a real detector, feed the fixture's detector output (the model output is an input
            // to the decode tests, README), with the real pose model.
            val runner: ModelRunner = if (detFile != null) ort else object : ModelRunner by ort {
                override val hasDetector = true
                override fun runDetector(input: FloatArray): DetectorOutput {
                    val rows = det["dets"].l()
                    val d = FloatArray(5 * rows.size)
                    for (i in rows.indices) for (k in 0 until 5) d[5 * i + k] = rows[i].dArr()[k].toFloat()
                    return DetectorOutput(d, LongArray(rows.size) { (det["labels"].l()[it] as Number).toLong() }, rows.size)
                }
            }
            val pipe = TopDownPipeline(runner)
            val t0 = System.nanoTime()
            val res = pipe.process(src, upright)
            val ms = (System.nanoTime() - t0) / 1e6
            assertTrue(res.person, "no person found")
            assertEquals(PersonBox.Source.DETECTOR, res.boxSource)

            // detector box vs fixture (real detector only)
            val chosen = det["chosen_box"].m()
            val cb = chosen["bounds"].dArr()
            val gb = res.box!!.bounds()
            val boxErr = (0 until 4).maxOf { abs(cb[it] - gb[it]) }
            println("detector box max |d| = $boxErr px (score ${res.score} vs ${chosen["score"].d()})")
            assertTrue(boxErr < 0.05, "detector box differs by $boxErr px")
            if (detFile != null) {
                val fd = det["dets"].l()[0].dArr()
                val ld = ort.lastDets!!
                for (k in 0 until 5) assertEquals(fd[k], ld[k].toDouble(), 1e-2, "dets[0][$k]")
            }

            // keypoints vs fixture (< 1 px), and the raw SimCC maps vs the fixture's
            val kp = fx.at("decoded.keypoints").l()
            var maxPx = 0.0
            var maxConf = 0.0
            for (j in 0 until 133) {
                val e = kp[j].dArr()
                maxPx = max(maxPx, hypot(e[0] - res.keypoints[3 * j], e[1] - res.keypoints[3 * j + 1]))
                maxConf = max(maxConf, abs(e[2] - res.keypoints[3 * j + 2]))
            }
            val sx = TestFiles.floats("pose2d/simcc_x.f32")
            val dec = pipe.lastSimcc!!
            val argmaxSame = (0 until 133).count { dec.argmaxX[it] == fx.at("decoded.argmax_x").l()[it].i() }
            println("real model: keypoints max |d| = $maxPx px, conf max |d| = $maxConf, argmax_x equal ${argmaxSame}/133, " +
                "first frame ${"%.1f".format(ms)} ms (simcc_x fixture size ${sx.size})")
            assertTrue(maxPx < 1.0, "keypoints differ by $maxPx px")
            assertTrue(maxConf < 1e-2, "confidences differ by $maxConf")

            // a second frame uses the tracker; keypoints must stay on the person
            val res2 = pipe.process(src, upright)
            assertEquals(PersonBox.Source.TRACKER, res2.boxSource)
            var d2 = 0.0
            for (j in 0 until 17) d2 = max(d2, hypot(res2.keypoints[3 * j] - res.keypoints[3 * j], res2.keypoints[3 * j + 1] - res.keypoints[3 * j + 1]))
            println("tracker frame: body keypoints moved at most $d2 px (different crop)")
            assertTrue(d2 < 8.0)
            assertTrue(Geometry.iou(res.bbox, res2.bbox) > 0.5)
        }
    }

    /**
     * The phone's mode: the real YOLOX detector on its own thread (desktop ORT session used from
     * that thread while the pose session runs on this one), the frame sampled from a heap copy.
     * The first frame only starts the detector; once it finished, the next frame uses its box and
     * must give the same keypoints as the synchronous reference.
     */
    @Test
    fun realModelAsyncDetector() {
        val r = resolve()
        assumeTrue(r != null, "KIFIVE_MODEL_DIR not set: real-model test skipped")
        val (meta, poseFile, detFile) = r!!
        assumeTrue(detFile != null, "KIFIVE_DET_MODEL not set: async detector test skipped")
        assumeTrue(meta.layoutId == 1 && meta.numKpts == 133 && meta.pose.inputW == 192, "fixture is for RTMW 256x192")
        val w = fx.at("frame.width").i()
        val h = fx.at("frame.height").i()
        val upright = fx.at("frame.upright_deg").d()
        val frame = app.kifive.capture.core.image.YuvFrame().apply {
            copyFrom(YuvPlanes.i420(TestFiles.bytes("pose2d/frame_320x240.i420"), w, h))
        }
        val src = app.kifive.capture.core.image.YuvFrameSource(frame)
        val exec = java.util.concurrent.Executors.newSingleThreadExecutor()
        try {
            OrtDesktopRunner(meta, poseFile, detFile).use { ort ->
                val pipe = TopDownPipeline(ort, PipelineConfig(), detectorExecutor = exec)
                assertTrue(pipe.asyncDetector)
                val r0 = pipe.process(src, upright)
                assertTrue(r0.detSubmitted)
                assertTrue(!r0.person, "nobody is known before the first detection")
                assertTrue(pipe.awaitDetectorIdle(30_000))
                val r1 = pipe.process(src, upright)
                assertTrue(r1.detRan && r1.person)
                assertEquals(PersonBox.Source.DETECTOR, r1.boxSource)
                val kp = fx.at("decoded.keypoints").l()
                var maxPx = 0.0
                for (j in 0 until 133) {
                    val e = kp[j].dArr()
                    maxPx = max(maxPx, hypot(e[0] - r1.keypoints[3 * j], e[1] - r1.keypoints[3 * j + 1]))
                }
                println(("real model, async detector: det %.1f ms (input %.1f, run %.1f) on its thread, frame %.1f ms " +
                    "(crop %.2f, pose %.1f, decode %.2f), keypoints max |d| = %g px").format(
                        r1.detMs, r1.detInputMs, r1.detRunMs, r1.inferMs, r1.sampleMs, r1.runMs, r1.decodeMs, maxPx,
                    ))
                assertTrue(maxPx < 1.0, "keypoints differ by $maxPx px")
                val r2 = pipe.process(src, upright)
                assertEquals(PersonBox.Source.TRACKER, r2.boxSource)
            }
        } finally {
            exec.shutdown()
        }
    }
}
