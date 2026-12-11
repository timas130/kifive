package app.kifive.capture.core.messages

import app.kifive.capture.core.json.int
import app.kifive.capture.core.json.obj
import app.kifive.capture.core.json.str

/**
 * JSON messages of the KFV1 protocol (SPEC 4.3, 4.4, 4.6).
 *
 * Phone -> hub objects ([PhoneStatus] for HELLO and STATUS) omit every field that is null
 * ("missing keys mean unknown"), so an object with only some fields set encodes to exactly
 * those keys (the golden HELLO vector is such a minimal object). Hub -> phone objects are
 * parsed leniently: unknown keys are ignored and missing / null keys read as null ("keep the
 * phone's current value").
 */

/** Phone states (`state` in HELLO/STATUS, `mode` in CONFIG). */
enum class PhoneMode(val wire: String) {
    IDLE("idle"), TRACK("track"), CALIBRATE("calibrate"), PREVIEW("preview");

    companion object {
        fun fromWire(s: String?): PhoneMode? = entries.firstOrNull { it.wire == s }
    }
}

private fun MutableMap<String, Any?>.putIfNotNull(k: String, v: Any?) {
    if (v != null) this[k] = v
}

data class CameraStatus(
    val cameraId: String? = null,
    val physicalId: String? = null,
    val width: Int? = null,
    val height: Int? = null,
    val fps: Int? = null,
    /** "REALTIME" | "UNKNOWN". */
    val timestampSource: String? = null,
    val sensorOrientation: Int? = null,
    val uprightRotationDeg: Double? = null,
    val focusLocked: Boolean? = null,
    val focusDistanceDiopters: Double? = null,
    val exposureLocked: Boolean? = null,
    val exposureNs: Long? = null,
    val iso: Int? = null,
    /** `[fx, fy, cx, cy, s]` for width x height (OpenCV pixel centres). */
    val intrinsicsHint: DoubleArray? = null,
    /** `[k1, k2, p1, p2, k3]` (OpenCV order). */
    val distortionHint: DoubleArray? = null,
) {
    fun toJson(): Map<String, Any?> = LinkedHashMap<String, Any?>().apply {
        putIfNotNull("camera_id", cameraId)
        putIfNotNull("physical_id", physicalId)
        putIfNotNull("width", width)
        putIfNotNull("height", height)
        putIfNotNull("fps", fps)
        putIfNotNull("timestamp_source", timestampSource)
        putIfNotNull("sensor_orientation", sensorOrientation)
        putIfNotNull("upright_rotation_deg", uprightRotationDeg)
        putIfNotNull("focus_locked", focusLocked)
        putIfNotNull("focus_distance_diopters", focusDistanceDiopters)
        putIfNotNull("exposure_locked", exposureLocked)
        putIfNotNull("exposure_ns", exposureNs)
        putIfNotNull("iso", iso)
        putIfNotNull("intrinsics_hint", intrinsicsHint?.toList())
        putIfNotNull("distortion_hint", distortionHint?.toList())
    }
}

data class ModelStatus(
    val id: String? = null,
    val layoutId: Int? = null,
    /** "qnn-htp" | "cpu". */
    val backend: String? = null,
    val loaded: Boolean? = null,
    /** Extra (non-spec, ignored by the hub): why QNN was not used, or a load error. */
    val error: String? = null,
    val precision: String? = null,
    /**
     * Optional: how the sessions run, e.g. "QNN HTP SM8750 (HTP v79), cached context; det CPU
     * (XNNPACK, 2 threads)".
     */
    val detail: String? = null,
) {
    fun toJson(): Map<String, Any?> = LinkedHashMap<String, Any?>().apply {
        putIfNotNull("id", id)
        putIfNotNull("layout_id", layoutId)
        putIfNotNull("backend", backend)
        putIfNotNull("loaded", loaded)
        putIfNotNull("error", error)
        putIfNotNull("precision", precision)
        putIfNotNull("detail", detail)
    }
}

/**
 * STATUS `stats` (SPEC 4.3). Besides the spec keys the phone reports an optional per-stage timing
 * breakdown and power state (all optional; times are medians over the recent frames, in ms).
 */
data class PhoneStats(
    /** Processed (model) frames per second. */
    val fps: Double? = null,
    /** Per-frame time on the processing thread (FRAME `infer_time`): crop + pose + decode (+ frame copies). */
    val inferMs: Double? = null,
    /** Detector run (letterbox + model + decode); asynchronous, does not delay frames. */
    val detMs: Double? = null,
    val dropped: Long? = null,
    val batteryPct: Int? = null,
    val batteryTempC: Double? = null,
    val thermalStatus: Int? = null,
    val charging: Boolean? = null,
    /** Frames delivered by the camera per second. */
    val cameraFps: Double? = null,
    /** Whole processing-thread time per frame (copy, uploads, pipeline, FRAME send). */
    val frameMs: Double? = null,
    /** Camera planes -> heap copy. */
    val copyMs: Double? = null,
    /** Pose crop sampling (YUV -> normalised NCHW). */
    val sampleMs: Double? = null,
    /** Pose model run (ORT `session.run`, incl. input/output copies). */
    val poseMs: Double? = null,
    /** SimCC decode + mapping to image pixels. */
    val decodeMs: Double? = null,
    /** Detector letterbox sampling / detector model run (parts of [detMs]). */
    val detInputMs: Double? = null,
    val detRunMs: Double? = null,
    /** Detector runs per second. */
    val detPerS: Double? = null,
    /** Capture-time intervals between consecutive processed frames: median, p90, max. */
    val intervalP50Ms: Double? = null,
    val intervalP90Ms: Double? = null,
    val intervalMaxMs: Double? = null,
    /** Android battery saver is on (`PowerManager.isPowerSaveMode`): CPU/GPU throttled. */
    val powerSave: Boolean? = null,
    /** `Window.setSustainedPerformanceMode` is active. */
    val sustainedPerf: Boolean? = null,
    /** The app is a debuggable build: ART runs its Kotlin code much slower (install a release build). */
    val debuggable: Boolean? = null,
    /** `PowerManager.getThermalHeadroom(10)`: 1.0 = throttling starts (SEVERE); null when unsupported. */
    val thermalHeadroom: Double? = null,
) {
    fun toJson(): Map<String, Any?> = LinkedHashMap<String, Any?>().apply {
        putIfNotNull("fps", fps)
        putIfNotNull("infer_ms", inferMs)
        putIfNotNull("det_ms", detMs)
        putIfNotNull("dropped", dropped)
        putIfNotNull("battery_pct", batteryPct)
        putIfNotNull("battery_temp_c", batteryTempC)
        putIfNotNull("thermal_status", thermalStatus)
        putIfNotNull("charging", charging)
        putIfNotNull("camera_fps", cameraFps)
        putIfNotNull("frame_ms", frameMs)
        putIfNotNull("copy_ms", copyMs)
        putIfNotNull("sample_ms", sampleMs)
        putIfNotNull("pose_ms", poseMs)
        putIfNotNull("decode_ms", decodeMs)
        putIfNotNull("det_input_ms", detInputMs)
        putIfNotNull("det_run_ms", detRunMs)
        putIfNotNull("det_per_s", detPerS)
        putIfNotNull("interval_p50_ms", intervalP50Ms)
        putIfNotNull("interval_p90_ms", intervalP90Ms)
        putIfNotNull("interval_max_ms", intervalMaxMs)
        putIfNotNull("power_save", powerSave)
        putIfNotNull("sustained_perf", sustainedPerf)
        putIfNotNull("debuggable", debuggable)
        putIfNotNull("thermal_headroom", thermalHeadroom)
    }
}

/** HELLO / STATUS body (SPEC 4.3). */
data class PhoneStatus(
    /** 16 lowercase hex chars = the u64 in FRAME. */
    val deviceId: String,
    val name: String? = null,
    val deviceModel: String? = null,
    val soc: String? = null,
    val androidSdk: Int? = null,
    val appVersion: String? = null,
    val state: PhoneMode? = null,
    val camera: CameraStatus? = null,
    val model: ModelStatus? = null,
    val stats: PhoneStats? = null,
) {
    fun toJson(): Map<String, Any?> = LinkedHashMap<String, Any?>().apply {
        put("device_id", deviceId)
        putIfNotNull("name", name)
        putIfNotNull("device_model", deviceModel)
        putIfNotNull("soc", soc)
        putIfNotNull("android_sdk", androidSdk)
        putIfNotNull("app_version", appVersion)
        putIfNotNull("state", state?.wire)
        putIfNotNull("camera", camera?.toJson())
        putIfNotNull("model", model?.toJson())
        putIfNotNull("stats", stats?.toJson())
    }
}

/** CONFIG body (SPEC 4.4): the hub's full desired state; null = keep the current value. */
data class HubConfig(
    val hubId: String? = null,
    val hubName: String? = null,
    val httpBase: String? = null,
    val mode: PhoneMode? = null,
    val cameraWidth: Int? = null,
    val cameraHeight: Int? = null,
    val cameraFps: Int? = null,
    val modelId: String? = null,
    val calibIntervalMs: Int? = null,
    val previewIntervalMs: Int? = null,
    val previewMaxWidth: Int? = null,
    val jpegQuality: Int? = null,
) {
    companion object {
        fun fromJson(m: Map<String, Any?>): HubConfig {
            val cam = m.obj("camera")
            return HubConfig(
                hubId = m.str("hub_id"),
                hubName = m.str("hub_name"),
                httpBase = m.str("http_base")?.trimEnd('/'),
                mode = PhoneMode.fromWire(m.str("mode")),
                cameraWidth = cam?.int("width"),
                cameraHeight = cam?.int("height"),
                cameraFps = cam?.int("fps"),
                modelId = m.str("model_id"),
                calibIntervalMs = m.int("calib_interval_ms"),
                previewIntervalMs = m.int("preview_interval_ms"),
                previewMaxWidth = m.int("preview_max_width"),
                jpegQuality = m.int("jpeg_quality")?.coerceIn(1, 100),
            )
        }
    }
}

/** COMMAND body (SPEC 4.4): `{"cmd": "<name>", ...}`. */
data class HubCommand(val cmd: String, val args: Map<String, Any?>) {
    /** `"name"` of `set_name`. */
    val name: String? get() = args.str("name")

    companion object {
        const val IDENTIFY = "identify"
        const val LOCK_FOCUS = "lock_focus"
        const val UNLOCK_FOCUS = "unlock_focus"
        const val LOCK_EXPOSURE = "lock_exposure"
        const val UNLOCK_EXPOSURE = "unlock_exposure"
        const val RELOAD_MODEL = "reload_model"
        const val SET_NAME = "set_name"
        const val SNAPSHOT = "snapshot"

        fun fromJson(m: Map<String, Any?>): HubCommand? = m.str("cmd")?.let { HubCommand(it, m) }
    }
}

/** BEACON body (SPEC 4.6). */
data class Beacon(
    val hubId: String,
    val hubName: String,
    val udpPort: Int,
    val httpPort: Int,
    val version: Int,
) {
    companion object {
        fun fromJson(m: Map<String, Any?>): Beacon? {
            val id = m.str("hub_id") ?: return null
            return Beacon(
                hubId = id,
                hubName = m.str("hub_name") ?: id,
                udpPort = m.int("udp_port") ?: 39500,
                httpPort = m.int("http_port") ?: 39580,
                version = m.int("version") ?: 1,
            )
        }
    }
}

/** Parse a manually entered hub address `host[:port]` (IPv6 as `[addr]:port`). */
object HostPort {
    fun parse(text: String, defaultPort: Int = 39500): Pair<String, Int>? {
        val t = text.trim()
        if (t.isEmpty()) return null
        if (t.startsWith("[")) {
            val end = t.indexOf(']')
            if (end < 0) return null
            val host = t.substring(1, end)
            val rest = t.substring(end + 1)
            if (rest.isEmpty()) return host to defaultPort
            if (!rest.startsWith(":")) return null
            val p = rest.substring(1).toIntOrNull() ?: return null
            return if (p in 1..65535) host to p else null
        }
        val colons = t.count { it == ':' }
        if (colons == 1) {
            val host = t.substringBefore(':')
            val p = t.substringAfter(':').toIntOrNull() ?: return null
            if (host.isEmpty() || p !in 1..65535) return null
            return host to p
        }
        return t to defaultPort // hostname, IPv4, or bare IPv6
    }
}
