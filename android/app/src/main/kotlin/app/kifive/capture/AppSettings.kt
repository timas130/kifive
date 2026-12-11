package app.kifive.capture

import android.annotation.SuppressLint
import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.provider.Settings.Secure
import androidx.core.content.edit
import app.kifive.capture.core.protocol.DeviceId
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** Which execution provider runs the pose model. */
enum class BackendPref(val label: String) { AUTO("Auto"), QNN("QNN HTP"), CPU("CPU") }

/** When to use a quantized (a16w8) model variant instead of the fp32 model. */
enum class QuantPref(val label: String) { AUTO("Auto (when the NPU needs it)"), ALWAYS("Always"), NEVER("Never") }

/** Upright rotation source (SPEC 4.7 step 2). */
enum class RotationMode(val label: String, val fixedDeg: Int?) {
    AUTO_90("Auto (90°)", null),
    AUTO_CONTINUOUS("Auto continuous", null),
    FIXED_0("0°", 0),
    FIXED_90("90°", 90),
    FIXED_180("180°", 180),
    FIXED_270("270°", 270),
}

/** Exposure strategy (SPEC 4.7 step 1). */
enum class ExposureMode(val label: String) {
    /** AE converges, then locks; exposures longer than the maximum become manual (default). */
    AUTO_LOCK("Auto, then lock"),
    /** Fixed exposure time + ISO (needs MANUAL_SENSOR). */
    MANUAL("Manual"),
    /** Continuous AE (not recommended for capture). */
    AUTO("Continuous auto"),
}

/** HTP power profiles of the QNN EP (`htp_performance_mode`). */
val PERF_MODES = listOf("burst", "sustained_high_performance", "high_performance", "balanced", "power_saver")

/** Immutable snapshot of all persisted settings. */
data class Settings(
    val deviceId: Long,
    val name: String,
    /** Manually entered hub `host[:port]`; empty = use discovery. */
    val hubHost: String,
    /** hub_id of the last hub we were configured by (auto-connect when its beacon is seen). */
    val lastHubId: String,
    val autoConnect: Boolean,
    val width: Int,
    val height: Int,
    val fps: Int,
    /** Camera id to open; empty = main back camera. */
    val cameraId: String,
    /** Physical camera of a logical multi-camera; empty = automatic main lens. */
    val physicalId: String,
    val modelId: String,
    val backend: BackendPref,
    val quantPref: QuantPref,
    val rotation: RotationMode,
    val detectorInterval: Int,
    val perfMode: String,
    val exposureMode: ExposureMode,
    val manualExposureUs: Int,
    val manualIso: Int,
    val maxExposureUs: Int,
    /** Remembered focus lock in diopters (re-applied on every camera start); null = not locked. */
    val focusLockDiopters: Float?,
    val autoLockFocus: Boolean,
    /**
     * Run the model outside track mode: in preview mode (keypoints for the hub's previews, sent
     * as FRAMEs) and in idle mode while the preview is on screen (keypoint overlay).
     */
    val localPreview: Boolean,
    /**
     * Request `Window.setSustainedPerformanceMode` while the app is on screen (where the device
     * supports it): a lower but steady performance level instead of boost-then-throttle.
     */
    val sustainedPerformance: Boolean = false,
) {
    val deviceIdHex: String get() = DeviceId.toHex(deviceId)
}

/** SharedPreferences-backed settings with a [StateFlow] for the UI. */
class AppSettings(context: Context) {
    private val prefs: SharedPreferences = context.getSharedPreferences("kifive", Context.MODE_PRIVATE)
    private val _flow = MutableStateFlow(load(context))
    val flow: StateFlow<Settings> = _flow.asStateFlow()
    val current: Settings get() = _flow.value

    @Synchronized
    fun update(f: (Settings) -> Settings) {
        val n = f(_flow.value)
        if (n == _flow.value) return
        save(n)
        _flow.value = n
    }

    private fun load(context: Context): Settings {
        var id = DeviceId.parse(prefs.getString(K_DEVICE_ID, "") ?: "")
        if (id == null || id == 0L) {
            // Same id after an uninstall and reinstall (DeviceId.fromAndroidId), so the hub still
            // knows the phone and its calibration; random only if Android gives no ANDROID_ID.
            id = DeviceId.fromAndroidId(androidId(context)) ?: DeviceId.random()
            prefs.edit { putString(K_DEVICE_ID, DeviceId.toHex(id)) }
        }
        return Settings(
            deviceId = id,
            name = prefs.getString("name", null) ?: Build.MODEL ?: "Phone",
            hubHost = prefs.getString("hub_host", "") ?: "",
            lastHubId = prefs.getString("last_hub_id", "") ?: "",
            autoConnect = prefs.getBoolean("auto_connect", true),
            width = prefs.getInt("width", 1280),
            height = prefs.getInt("height", 720),
            fps = prefs.getInt("fps", 60),
            cameraId = prefs.getString("camera_id", "") ?: "",
            physicalId = prefs.getString("physical_id", "") ?: "",
            modelId = prefs.getString("model_id", DEFAULT_MODEL_ID) ?: DEFAULT_MODEL_ID,
            backend = enumOr(prefs.getString("backend", null), BackendPref.AUTO),
            quantPref = enumOr(prefs.getString("quant_pref", null), QuantPref.AUTO),
            rotation = enumOr(prefs.getString("rotation", null), RotationMode.AUTO_90),
            detectorInterval = prefs.getInt("detector_interval", 30),
            perfMode = prefs.getString("perf_mode", "sustained_high_performance") ?: "sustained_high_performance",
            exposureMode = enumOr(prefs.getString("exposure_mode", null), ExposureMode.AUTO_LOCK),
            manualExposureUs = prefs.getInt("manual_exposure_us", 2000),
            manualIso = prefs.getInt("manual_iso", 800),
            maxExposureUs = prefs.getInt("max_exposure_us", 4000),
            focusLockDiopters = if (prefs.contains("focus_lock")) prefs.getFloat("focus_lock", 0f) else null,
            autoLockFocus = prefs.getBoolean("auto_lock_focus", true),
            localPreview = prefs.getBoolean("local_preview", true),
            sustainedPerformance = prefs.getBoolean("sustained_performance", false),
        )
    }

    // ANDROID_ID is app-scoped (per signing key) since Android 8 and only hashed into device_id.
    @SuppressLint("HardwareIds")
    private fun androidId(context: Context): String? =
        runCatching { Secure.getString(context.contentResolver, Secure.ANDROID_ID) }.getOrNull()

    private fun save(s: Settings) {
        prefs.edit {
            putString(K_DEVICE_ID, DeviceId.toHex(s.deviceId))
            putString("name", s.name)
            putString("hub_host", s.hubHost)
            putString("last_hub_id", s.lastHubId)
            putBoolean("auto_connect", s.autoConnect)
            putInt("width", s.width)
            putInt("height", s.height)
            putInt("fps", s.fps)
            putString("camera_id", s.cameraId)
            putString("physical_id", s.physicalId)
            putString("model_id", s.modelId)
            putString("backend", s.backend.name)
            putString("quant_pref", s.quantPref.name)
            putString("rotation", s.rotation.name)
            putInt("detector_interval", s.detectorInterval)
            putString("perf_mode", s.perfMode)
            putString("exposure_mode", s.exposureMode.name)
            putInt("manual_exposure_us", s.manualExposureUs)
            putInt("manual_iso", s.manualIso)
            putInt("max_exposure_us", s.maxExposureUs)
            if (s.focusLockDiopters != null) putFloat("focus_lock", s.focusLockDiopters) else remove("focus_lock")
            putBoolean("auto_lock_focus", s.autoLockFocus)
            putBoolean("local_preview", s.localPreview)
            putBoolean("sustained_performance", s.sustainedPerformance)
        }
    }

    private inline fun <reified E : Enum<E>> enumOr(name: String?, def: E): E =
        enumValues<E>().firstOrNull { it.name == name } ?: def

    companion object {
        const val DEFAULT_MODEL_ID = "rtmw-m-256"
        private const val K_DEVICE_ID = "device_id"
    }
}
