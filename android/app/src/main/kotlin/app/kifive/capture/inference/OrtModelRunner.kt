package app.kifive.capture.inference

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxValue
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.util.Log
import app.kifive.capture.BackendPref
import app.kifive.capture.core.pose.DetectorOutput
import app.kifive.capture.core.pose.ModelMeta
import app.kifive.capture.core.pose.ModelRunner
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/**
 * [ModelRunner] on ONNX Runtime: the pose model (QNN HTP or CPU) and the person detector (CPU).
 *
 * Zero-copy I/O for the pose model (research 5.1): one direct native-order input buffer wrapped
 * once in an [OnnxTensor], and preallocated direct output tensors passed as *pinned outputs*, so
 * a frame costs one bulk `put` of the input and two bulk `get`s of the SimCC maps. If a pinned
 * run fails (not verified on every device), the runner switches to ORT-allocated outputs.
 *
 * Threads: [runPose] only from the processing thread (the QNN HTP backend applies its power
 * configuration per calling thread); [runDetector] from the detector thread (its own input
 * tensor, buffers and run options), concurrently with [runPose]. [close] only when neither runs.
 */
class OrtModelRunner private constructor(
    override val meta: ModelMeta,
    private val pose: OrtSessions.Created,
    private val det: OrtSessions.Created?,
) : ModelRunner {

    override val hasDetector: Boolean get() = det != null && meta.det != null
    override val backend: String get() = pose.backend

    /** e.g. "QNN HTP SM8650 (HTP v75), cached context; det CPU (XNNPACK, 2 threads)". */
    val detail: String get() = pose.detail + (det?.let { "; det ${it.detail}" } ?: "; no detector")
    val fallbackReason: String? get() = pose.fallbackReason

    private val env = Ort.env
    private val h = meta.pose.inputH
    private val w = meta.pose.inputW
    private val k = meta.numKpts
    private val wx = (w * meta.pose.simccSplitRatio).roundToInt()
    private val wy = (h * meta.pose.simccSplitRatio).roundToInt()

    private val poseInName = pose.session.inputNames.first()
    private val poseOutNames: List<String> = pose.session.outputNames.toList().let {
        if ("simcc_x" in it && "simcc_y" in it) listOf("simcc_x", "simcc_y") else it.take(2)
    }

    private fun direct(n: Int): FloatBuffer =
        ByteBuffer.allocateDirect(4 * n).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val inBuf = direct(3 * h * w)
    private val inTensor = OnnxTensor.createTensor(env, inBuf, longArrayOf(1, 3, h.toLong(), w.toLong()))
    private val xBuf = direct(k * wx)
    private val yBuf = direct(k * wy)
    private val xTensor = OnnxTensor.createTensor(env, xBuf, longArrayOf(1, k.toLong(), wx.toLong()))
    private val yTensor = OnnxTensor.createTensor(env, yBuf, longArrayOf(1, k.toLong(), wy.toLong()))
    private val inputs = mapOf(poseInName to inTensor)
    private val pinned: Map<String, OnnxValue> = linkedMapOf(poseOutNames[0] to xTensor, poseOutNames[1] to yTensor)
    private val runOptions = OrtSession.RunOptions()
    private var usePinned = true

    private val detIn: FloatBuffer?
    private val detInTensor: OnnxTensor?
    private val detInputs: Map<String, OnnxTensor>?
    private val detOutDets: String?
    private val detOutLabels: String?
    private val detOutNames: Set<String>?
    private val detRunOptions = OrtSession.RunOptions()
    private var detDets = FloatArray(5 * 100)
    private var detLabels = LongArray(100)

    init {
        checkPoseShapes()
        val d = meta.det
        if (det != null && d != null) {
            detIn = direct(3 * d.inputW * d.inputH)
            detInTensor = OnnxTensor.createTensor(env, detIn, longArrayOf(1, 3, d.inputH.toLong(), d.inputW.toLong()))
            detInputs = mapOf(det.session.inputNames.first() to detInTensor)
            val names = det.session.outputNames.toList()
            detOutDets = if ("dets" in names) "dets" else names[0]
            detOutLabels = if ("labels" in names) "labels" else names[1]
            detOutNames = setOf(detOutDets, detOutLabels)
        } else {
            detIn = null
            detInTensor = null
            detInputs = null
            detOutDets = null
            detOutLabels = null
            detOutNames = null
        }
    }

    private fun checkPoseShapes() {
        fun shape(info: NodeInfo?): LongArray? = (info?.info as? TensorInfo)?.shape
        val inShape = shape(pose.session.inputInfo[poseInName])
        val expectIn = longArrayOf(1, 3, h.toLong(), w.toLong())
        if (inShape != null && inShape.size == 4) {
            for (i in 0 until 4) require(inShape[i] < 0 || inShape[i] == expectIn[i]) {
                "pose input shape ${inShape.contentToString()} does not match meta.json ${expectIn.contentToString()}"
            }
        }
        val outInfo = pose.session.outputInfo
        val ex = longArrayOf(1, k.toLong(), wx.toLong())
        val ey = longArrayOf(1, k.toLong(), wy.toLong())
        for ((name, e) in listOf(poseOutNames[0] to ex, poseOutNames[1] to ey)) {
            val s = shape(outInfo[name]) ?: continue
            if (s.size == 3) for (i in 0 until 3) require(s[i] < 0 || s[i] == e[i]) {
                "pose output $name shape ${s.contentToString()} does not match ${e.contentToString()}"
            }
        }
    }

    override fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray) {
        inBuf.rewind()
        inBuf.put(input, 0, 3 * h * w)
        inBuf.rewind()
        if (usePinned) {
            try {
                pose.session.run(inputs, emptySet(), pinned, runOptions).close()
                xBuf.rewind(); xBuf.get(outX, 0, k * wx)
                yBuf.rewind(); yBuf.get(outY, 0, k * wy)
                return
            } catch (e: Exception) {
                Log.w(OrtSessions.TAG, "pinned-output run failed, switching to ORT-allocated outputs: ${e.message}")
                usePinned = false
            }
        }
        pose.session.run(inputs, poseOutNames.toSet(), runOptions).use { r ->
            (r.get(poseOutNames[0]).get() as OnnxTensor).floatBuffer.get(outX, 0, k * wx)
            (r.get(poseOutNames[1]).get() as OnnxTensor).floatBuffer.get(outY, 0, k * wy)
        }
    }

    override fun runDetector(input: FloatArray): DetectorOutput {
        val s = det?.session ?: throw IllegalStateException("no detector")
        val buf = detIn!!
        buf.rewind()
        buf.put(input, 0, buf.capacity())
        buf.rewind()
        val dn = detOutDets!!
        val ln = detOutLabels!!
        s.run(detInputs!!, detOutNames!!, detRunOptions).use { r ->
            val dt = r.get(dn).get() as OnnxTensor
            val lt = r.get(ln).get() as OnnxTensor
            val shape = dt.info.shape
            val n = if (shape.size >= 2) shape[shape.size - 2].toInt() else 0
            if (detDets.size < 5 * n) detDets = FloatArray(5 * n)
            if (detLabels.size < n) detLabels = LongArray(n)
            dt.floatBuffer.get(detDets, 0, 5 * n)
            when (lt.info.type) {
                OnnxJavaType.INT64 -> lt.longBuffer.get(detLabels, 0, n)
                OnnxJavaType.INT32 -> { val ib = lt.intBuffer; for (i in 0 until n) detLabels[i] = ib.get(i).toLong() }
                else -> { val fb = lt.floatBuffer; for (i in 0 until n) detLabels[i] = fb.get(i).toLong() }
            }
            return DetectorOutput(detDets, detLabels, n)
        }
    }

    override fun close() {
        try {
            inTensor.close(); xTensor.close(); yTensor.close(); detInTensor?.close(); runOptions.close(); detRunOptions.close()
        } finally {
            pose.session.close()
            det?.session?.close()
        }
    }

    companion object {
        /**
         * Create the sessions for a model directory (`pose.onnx`, optional `det.onnx`).
         * [modelKey] identifies the pose model for the QNN context cache (sha256 prefix).
         */
        fun create(
            sessions: OrtSessions, meta: ModelMeta, dir: File, modelKey: String,
            pref: BackendPref, perfMode: String,
        ): OrtModelRunner {
            val poseFile = File(dir, meta.pose.file)
            require(poseFile.isFile) { "missing ${poseFile.path}" }
            val pose = sessions.createPose(poseFile, modelKey, pref, perfMode, fp32 = !meta.isQuantized)
            var det: OrtSessions.Created? = null
            try {
                val detFile = meta.det?.let { File(dir, it.file) }
                if (detFile != null && detFile.isFile) det = sessions.createDetector(detFile)
                return OrtModelRunner(meta, pose, det)
            } catch (e: Throwable) {
                det?.session?.close()
                pose.session.close()
                throw e
            }
        }
    }
}
