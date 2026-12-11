package app.kifive.capture.core.pose

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.image.AffineSampler
import app.kifive.capture.core.image.Nv21
import app.kifive.capture.core.image.YuvFrame
import app.kifive.capture.core.image.YuvPlanes
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer

/**
 * Desktop timings of the per-frame CPU work (opt-in: `KIFIVE_BENCH=1`, prints only, no
 * assertions): the Kotlin pose crop and detector letterbox on a Camera2-like 1280x720 frame,
 * the SimCC decode, and (with `KIFIVE_DET_MODEL`) the YOLOX detector on desktop ONNX Runtime at
 * several thread counts. The phone is slower than this desktop (and much slower in a debuggable
 * build); use these numbers for relative comparisons.
 */
class PerfBenchmarkTest {
    private val enabled = System.getenv("KIFIVE_BENCH")?.let { it.isNotBlank() && it != "0" } == true

    /** `KIFIVE_BENCH=xint`: the test JVM runs interpreted (-Xint), a rough stand-in for ART without JIT/inlining. */
    private val xint = System.getenv("KIFIVE_BENCH") == "xint"

    /** Camera2 NV21-like 1280x720 frame in direct buffers (row stride 1280, chroma 1 byte short). */
    private fun cameraFrame(w: Int = 1280, h: Int = 720): YuvPlanes {
        val cw = w / 2
        val ch = h / 2
        val y = ByteBuffer.allocateDirect(w * h)
        for (r in 0 until h) for (c in 0 until w) y.put(r * w + c, ((r * 7 + c * 3) and 0xFF).toByte())
        val vu = ByteBuffer.allocateDirect(w * ch)
        for (i in 0 until w * ch) vu.put(i, ((i * 5) and 0xFF).toByte())
        val v = YuvPlanes.slice(vu, 0, w * ch - 1)
        val u = YuvPlanes.slice(vu, 1, w * ch - 1)
        return YuvPlanes(w, h, y, w, u, v, w, 2)
    }

    private inline fun time(name: String, warm: Int, n: Int, f: () -> Unit): Double {
        repeat(warm) { f() }
        val t = LongArray(n)
        for (i in 0 until n) {
            val t0 = System.nanoTime()
            f()
            t[i] = System.nanoTime() - t0
        }
        t.sort()
        val med = t[n / 2] / 1e6
        println("bench %-52s median %7.2f ms  p90 %7.2f ms".format(name, med, t[(n * 9) / 10] / 1e6))
        return med
    }

    @Test
    fun cpuStages() {
        assumeTrue(enabled, "KIFIVE_BENCH not set: benchmark skipped")
        val planes = cameraFrame()
        val theta = 90.0
        // pose crop: a person filling ~70 % of a portrait frame (upright 720 x 1280)
        val box = PersonBox(640.0, 360.0, 300.0, 600.0, theta, 0.9, PersonBox.Source.TRACKER)
        val sc = Geometry.cropScale(box.w, box.h, 1.25, 192, 256)
        val inv = Geometry.warpMatrix(box.cx, box.cy, sc[0], -theta, 192, 256, inv = true)
        val pose = FloatArray(3 * 192 * 256)
        val mean = ModelMeta.IMAGENET_MEAN
        val std = ModelMeta.IMAGENET_STD
        val frame = YuvFrame()
        val warm = if (xint) 2 else 30
        val n = if (xint) 5 else 100
        time("frame copy 1280x720 (YuvFrame.copyFrom planes)", warm, n) { frame.copyFrom(planes) }
        val det2 = YuvFrame()
        time("frame copy 1280x720 (YuvFrame.copyFrom frame)", warm, n) { det2.copyFrom(frame) }
        time("pose crop 192x256, old (ByteBuffer planes)", warm, n) {
            AffineSampler.sampleYuv(planes, inv, 192, 256, mean, std, true, 0.0, pose, 0)
        }
        time("pose crop 192x256, new (frame copy)", warm, n) {
            AffineSampler.sampleFrame(frame, inv, 192, 256, mean, std, true, 0.0, pose, 0)
        }
        val lb = Geometry.letterboxInverse(1280, 720, 90, 416, 416)
        val det = FloatArray(3 * 416 * 416)
        val zero = doubleArrayOf(0.0, 0.0, 0.0)
        val one = doubleArrayOf(1.0, 1.0, 1.0)
        time("detector letterbox 416x416, old (ByteBuffer planes)", warm / 3 + 1, n / 2 + 1) {
            AffineSampler.sampleYuv(planes, lb.inv, 416, 416, zero, one, false, 114.0, det, 0)
        }
        time("detector letterbox 416x416, new (frame copy)", warm / 3 + 1, n / 2 + 1) {
            AffineSampler.sampleFrame(frame, lb.inv, 416, 416, zero, one, false, 114.0, det, 0)
        }
        val nv = ByteArray(Nv21.size(1280, 720))
        time("NV21 for a JPEG, old (fromPlanes)", warm, n) { Nv21.fromPlanes(planes, nv) }
        time("NV21 for a JPEG, new (fromFrame)", warm, n) { Nv21.fromFrame(frame, nv) }
        val k = 133
        val sx = FloatArray(k * 384) { ((it * 37) % 101) / 101f }
        val sy = FloatArray(k * 512) { ((it * 53) % 103) / 103f }
        val res = SimccResult(k)
        time("SimCC decode 133 kpts", warm, n) { SimCC.decode(sx, 384, sy, 512, k, 2.0, true, res) }
    }

    @Test
    fun detectorOnDesktopOrt() {
        assumeTrue(enabled, "KIFIVE_BENCH not set: benchmark skipped")
        val f = System.getenv("KIFIVE_DET_MODEL")?.takeIf { it.isNotBlank() }?.let { File(it) }
            ?.let { if (it.isDirectory) File(it, "end2end.onnx") else it }?.takeIf { it.isFile }
        assumeTrue(f != null && !xint, "KIFIVE_DET_MODEL not set (or interpreted run)")
        val env = OrtEnvironment.getEnvironment()
        println("bench ORT providers: ${OrtEnvironment.getAvailableProviders()}")
        val input = FloatBuffer.allocate(3 * 416 * 416)
        for (i in 0 until input.capacity()) input.put(i, ((i * 13) % 255).toFloat())
        val configs = buildList {
            for (t in listOf(1, 2, 4)) add("cpu intra_op=$t" to { so: OrtSession.SessionOptions -> so.setIntraOpNumThreads(t) })
            if (OrtProvider.XNNPACK in OrtEnvironment.getAvailableProviders()) {
                for (t in listOf(1, 2, 4)) add("xnnpack threads=$t" to { so: OrtSession.SessionOptions ->
                    so.addXnnpack(mapOf("intra_op_num_threads" to t.toString())); so.setIntraOpNumThreads(1)
                })
            }
        }
        for ((name, cfg) in configs) {
            OrtSession.SessionOptions().use { so ->
                so.addConfigEntry("session.intra_op.allow_spinning", "0")
                cfg(so)
                env.createSession(f!!.path, so).use { s ->
                    val inName = s.inputNames.first()
                    OnnxTensor.createTensor(env, input, longArrayOf(1, 3, 416, 416)).use { t ->
                        time("YOLOX-tiny 416 ORT $name", 3, 15) { s.run(mapOf(inName to t)).close() }
                    }
                }
            }
        }
        // the input shape: dynamic dims allow a smaller detector input
        env.createSession(f!!.path, OrtSession.SessionOptions()).use { s ->
            println("bench detector input info: ${s.inputInfo.values.first().info}")
        }
    }
}
