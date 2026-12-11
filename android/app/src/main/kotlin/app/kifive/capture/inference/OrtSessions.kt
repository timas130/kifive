package app.kifive.capture.inference

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtHardwareDevice
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import android.content.Context
import android.system.Os
import android.util.Log
import app.kifive.capture.BackendPref
import app.kifive.capture.BuildConfig
import app.kifive.capture.core.pose.FrameSchedule
import java.io.File
import ai.onnxruntime.qnnpluginep.getEpName as qnnEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath as qnnLibraryPath

/**
 * ONNX Runtime session factory (docs/research/ort-qnn-android.md 1-3, 5).
 *
 * * QNN HTP through Qualcomm's **plugin EP** (`com.qualcomm.qti:onnxruntime-android-qnn`):
 *   `registerExecutionProviderLibrary` once per process, then `addExecutionProvider` with the
 *   NPU `OrtEpDevice`s. `backend_path` is the absolute path of `libQnnHtp.so` in the app's
 *   `nativeLibraryDir` (extracted thanks to `useLegacyPackaging`), which also makes the plugin
 *   point FastRPC's `ADSP_LIBRARY_PATH` at that directory so the cDSP finds the
 *   `libQnnHtpV**Skel.so` libraries; we additionally prepend it to `ADSP_LIBRARY_PATH` ourselves.
 * * `session.disable_cpu_ep_fallback=1` for the QNN attempt: creation fails instead of silently
 *   running a partially offloaded graph on the CPU.
 * * EP context caching: the first session compiles the HTP graph and dumps an EPContext model
 *   (`ep.context_enable/_file_path/_embed_mode`) into `filesDir/qnn_ctx/`, keyed by model sha256,
 *   SoC, and the ORT / QNN versions; later sessions load that file directly.
 * * Fallback: CPU with XNNPACK (else the default CPU EP), with the reason reported to the UI.
 */
class OrtSessions(private val context: Context) {

    /** A created session and how it runs. */
    class Created(
        val session: OrtSession,
        /** "qnn-htp" | "cpu" (the STATUS `model.backend` values). */
        val backend: String,
        /** Human-readable detail, e.g. "QNN HTP SM8650 (HTP v75), cached context". */
        val detail: String,
        /** Why QNN was not used (null when it was, or when CPU was requested). */
        val fallbackReason: String?,
    )

    class QnnUnavailableException(msg: String, cause: Throwable? = null) : Exception(msg, cause)

    val env: OrtEnvironment get() = Ort.env

    private val nativeLibDir: String get() = context.applicationInfo.nativeLibraryDir

    /**
     * Pose-model session according to [pref]: AUTO = QNN, falling back to CPU; QNN = QNN only
     * (throws when unavailable); CPU = CPU only.
     */
    fun createPose(modelFile: File, modelKey: String, pref: BackendPref, perfMode: String, fp32: Boolean = true): Created {
        if (pref == BackendPref.CPU) return createCpu(modelFile, null, cpuThreads())
        try {
            return createQnn(modelFile, modelKey, perfMode, fp32)
        } catch (e: Throwable) {
            val reason = describe(e)
            Log.w(TAG, "QNN session failed for ${modelFile.name}: $reason", e)
            if (pref == BackendPref.QNN) throw QnnUnavailableException("QNN HTP unavailable: $reason", e)
            return createCpu(modelFile, reason, cpuThreads())
        }
    }

    /**
     * Detector session: always CPU (XNNPACK); its NMS tail has data-dependent shapes. It runs on
     * its own thread and never delays a frame, so it gets [FrameSchedule.DETECTOR_THREADS]
     * threads, leaving the other cores to the processing, camera and network threads.
     */
    fun createDetector(modelFile: File): Created = createCpu(modelFile, null, FrameSchedule.DETECTOR_THREADS)

    /** CPU threads for a pose model on the CPU (it runs on the processing thread, per frame). */
    private fun cpuThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)

    // ---------------------------------------------------------------------------------------
    // QNN HTP
    // ---------------------------------------------------------------------------------------

    private fun createQnn(modelFile: File, modelKey: String, perfMode: String, fp32: Boolean): Created {
        if (!SocInfo.mayHaveQnnNpu) throw QnnUnavailableException("not a Qualcomm SoC (${SocInfo.socManufacturer})")
        Ort.ensureQnnRegistered(nativeLibDir)
        val devices = env.epDevices.filter {
            it.epName == qnnEpName() && it.device.type == OrtHardwareDevice.OrtHardwareDeviceType.NPU
        }
        if (devices.isEmpty()) throw QnnUnavailableException("no QNN NPU device found on ${SocInfo.describe()}")

        val backendPath = File(nativeLibDir, "libQnnHtp.so")
        if (!backendPath.isFile) throw QnnUnavailableException("libQnnHtp.so not extracted to $nativeLibDir")
        val providerOptions = buildMap {
            put("backend_path", backendPath.absolutePath)
            // applied per calling thread on its first run (the processing thread), research 2.5
            put("htp_performance_mode", perfMode)
            put("htp_graph_finalization_optimization_mode", "3")
            // fp32 graphs as fp16 on the HTP. Plugin docs: with QAIRT >= 2.35 (we ship 2.53) the
            // HTP uses fp16 for float ops regardless of this option; explicit for older runtimes.
            if (fp32) put("enable_htp_fp16_precision", "1")
        }

        fun options(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
            addExecutionProvider(devices, providerOptions)
            addConfigEntry("session.disable_cpu_ep_fallback", "1")
            addConfigEntry("session.intra_op.allow_spinning", "0")
            setIntraOpNumThreads(1)
            setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING)
        }

        val dir = File(context.filesDir, "qnn_ctx").apply { mkdirs() }
        val safeSoc = SocInfo.socModel.ifEmpty { "unknown" }.replace(Regex("[^A-Za-z0-9]"), "")
        val cache = File(dir, "${modelKey}_${safeSoc}_qnn${BuildConfig.QNN_RUNTIME_VERSION}_ort${BuildConfig.ORT_VERSION}_ctx.onnx")
        val label = "QNN HTP ${SocInfo.describe()}"
        if (cache.isFile && cache.length() > 0) {
            try {
                val so = options()
                val s = env.createSession(cache.path, so)
                so.close()
                return Created(s, BACKEND_QNN, "$label, cached context", null)
            } catch (e: OrtException) {
                Log.w(TAG, "cached QNN context ${cache.name} unusable, recompiling: ${e.message}")
                cache.delete()
            }
        }
        // Compile once on the HTP and write the EPContext model next to it.
        val tmp = File(dir, cache.name + ".tmp")
        tmp.delete()
        val so = options().apply {
            addConfigEntry("ep.context_enable", "1")
            addConfigEntry("ep.context_file_path", tmp.path)
            addConfigEntry("ep.context_embed_mode", "1")
        }
        val t0 = System.nanoTime()
        val s = try {
            env.createSession(modelFile.path, so)
        } finally {
            so.close()
        }
        val secs = (System.nanoTime() - t0) / 1e9
        // remove stale contexts of the same model (other ORT/QNN versions)
        dir.listFiles()?.filter { it.name.startsWith(modelKey + "_") && it != cache && it != tmp }?.forEach { it.delete() }
        val cached = tmp.isFile && tmp.length() > 0 && tmp.renameTo(cache)
        return Created(s, BACKEND_QNN, "$label, compiled in %.1f s%s".format(secs, if (cached) " (cached)" else ""), null)
    }

    // ---------------------------------------------------------------------------------------
    // CPU (XNNPACK, else default CPU EP)
    // ---------------------------------------------------------------------------------------

    private fun createCpu(modelFile: File, fallbackReason: String?, threads: Int): Created {
        try {
            val so = OrtSession.SessionOptions().apply {
                addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                setIntraOpNumThreads(1) // XNNPACK owns the threads
                addConfigEntry("session.intra_op.allow_spinning", "0")
            }
            val s = try { env.createSession(modelFile.path, so) } finally { so.close() }
            return Created(s, BACKEND_CPU, "CPU (XNNPACK, $threads threads)", fallbackReason)
        } catch (e: OrtException) {
            Log.w(TAG, "XNNPACK session failed, using the default CPU EP: ${e.message}")
        }
        val so = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            addConfigEntry("session.intra_op.allow_spinning", "0")
        }
        val s = try { env.createSession(modelFile.path, so) } finally { so.close() }
        return Created(s, BACKEND_CPU, "CPU ($threads threads)", fallbackReason)
    }

    companion object {
        const val TAG = "kifive.ort"
        const val BACKEND_QNN = "qnn-htp"
        const val BACKEND_CPU = "cpu"

        fun describe(e: Throwable): String {
            val m = (e.message ?: e.javaClass.simpleName).lineSequence().firstOrNull()?.trim().orEmpty()
            return if (m.length > 200) m.take(200) + "…" else m
        }
    }
}

/** Process-wide ORT environment and one-time QNN plugin registration. */
object Ort {
    val env: OrtEnvironment by lazy {
        OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING, "kifive").also {
            try {
                it.setTelemetry(false)
            } catch (e: Throwable) {
                Log.d(OrtSessions.TAG, "setTelemetry unavailable: ${e.message}")
            }
        }
    }

    private var qnnRegistered = false
    private var qnnError: Throwable? = null

    /** Register the QNN plugin EP library once per process (registering twice throws). */
    @Synchronized
    fun ensureQnnRegistered(nativeLibDir: String) {
        if (qnnRegistered) return
        qnnError?.let { throw OrtSessions.QnnUnavailableException("QNN plugin registration failed earlier: ${OrtSessions.describe(it)}", it) }
        // FastRPC searches ADSP_LIBRARY_PATH (';'-separated) for the HTP skel libraries; the app's
        // extracted native libs come first, then the conventional vendor locations.
        try {
            val cur = Os.getenv("ADSP_LIBRARY_PATH")
            if (cur == null || !cur.split(';').contains(nativeLibDir)) {
                val v = listOf(nativeLibDir) + (cur?.split(';')?.filter { it.isNotBlank() }
                    ?: listOf("/vendor/dsp/cdsp", "/vendor/lib/rfsa/adsp", "/system/lib/rfsa/adsp", "/dsp"))
                Os.setenv("ADSP_LIBRARY_PATH", v.joinToString(";"), true)
            }
        } catch (e: Exception) {
            Log.w(OrtSessions.TAG, "could not set ADSP_LIBRARY_PATH: ${e.message}")
        }
        val abs = File(nativeLibDir, "libonnxruntime_providers_qnn.so")
        val path = if (abs.isFile) abs.absolutePath else qnnLibraryPath()
        try {
            env.registerExecutionProviderLibrary(qnnEpName(), path)
            qnnRegistered = true
        } catch (e: Throwable) {
            qnnError = e
            throw OrtSessions.QnnUnavailableException("cannot register QNN plugin ($path): ${OrtSessions.describe(e)}", e)
        }
    }
}
