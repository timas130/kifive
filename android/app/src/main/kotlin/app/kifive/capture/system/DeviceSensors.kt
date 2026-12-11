package app.kifive.capture.system

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.BatteryManager
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.content.ContextCompat
import app.kifive.capture.core.camera.UprightEstimator

/**
 * Upright rotation from gravity (SPEC 4.7 step 2): feeds `TYPE_GRAVITY` (or the accelerometer,
 * low-pass filtered by the estimator) into the core [UprightEstimator], which projects gravity
 * into the image plane using `SENSOR_ORIENTATION` and the lens facing.
 */
class UprightSensor(context: Context) : SensorEventListener {
    private val sm = context.getSystemService(SensorManager::class.java)
    private val sensor: Sensor? = sm?.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: sm?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val thread = HandlerThread("kf-sensors").apply { start() }
    private val handler = Handler(thread.looper)
    private val estimator = UprightEstimator(sensorOrientation = 90, alpha = if (sensor?.type == Sensor.TYPE_GRAVITY) 0.3 else 0.1)

    /** Current theta in degrees (read from any thread). */
    @Volatile
    var thetaDeg: Double = estimator.thetaDeg
        private set

    val available: Boolean get() = sensor != null

    private var registered = false

    @Synchronized
    fun start() {
        if (registered) return
        sensor?.let { registered = sm?.registerListener(this, it, SensorManager.SENSOR_DELAY_UI, handler) == true }
    }

    @Synchronized
    fun stop() {
        if (!registered) return
        sm?.unregisterListener(this)
        registered = false
    }

    /** Camera geometry and mode (fixedDeg != null = manual override). */
    fun configure(sensorOrientation: Int, facingFront: Boolean, continuous: Boolean, fixedDeg: Int?) = handler.post {
        val changed = estimator.sensorOrientation != sensorOrientation || estimator.facingFront != facingFront
        estimator.sensorOrientation = sensorOrientation
        estimator.facingFront = facingFront
        estimator.mode = when {
            fixedDeg != null -> UprightEstimator.Mode.FIXED
            continuous -> UprightEstimator.Mode.CONTINUOUS
            else -> UprightEstimator.Mode.QUANTIZED
        }
        estimator.fixedDeg = fixedDeg ?: 0
        if (changed) estimator.reset()
        thetaDeg = estimator.thetaDeg
    }

    override fun onSensorChanged(event: SensorEvent) {
        val v = event.values
        thetaDeg = estimator.update(v[0].toDouble(), v[1].toDouble(), v[2].toDouble())
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    fun release() {
        stop()
        thread.quitSafely()
    }
}

/** Battery, power-saving and thermal state for STATUS and the UI. */
class DeviceStatus(private val context: Context) {
    data class Snapshot(
        val batteryPct: Int?,
        val batteryTempC: Double?,
        val charging: Boolean?,
        val thermalStatus: Int,
        /** Battery saver is on (`PowerManager.isPowerSaveMode`): the system throttles CPU / GPU. */
        val powerSave: Boolean = false,
        /** `PowerManager.getThermalHeadroom(10)`: 1.0 = severe throttling; null when unsupported. */
        val thermalHeadroom: Double? = null,
    ) {
        /** Low and not charging: some vendors throttle hard near empty (and battery saver may start). */
        val lowBattery: Boolean get() = (batteryPct ?: 100) <= LOW_BATTERY_PCT && charging != true
    }

    private val pm = context.getSystemService(PowerManager::class.java)
    private val bm = context.getSystemService(BatteryManager::class.java)
    private var headroomAtMs = 0L
    private var headroom: Double? = null

    fun read(): Snapshot {
        val intent: Intent? = ContextCompat.registerReceiver(
            context, null, IntentFilter(Intent.ACTION_BATTERY_CHANGED), ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val pct = if (level >= 0 && scale > 0) level * 100 / scale else bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)?.takeIf { it in 0..100 }
        val temp = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)?.takeIf { it != Int.MIN_VALUE }?.let { it / 10.0 }
        val plugged = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1) ?: -1
        val charging = if (plugged >= 0) plugged != 0 else bm?.isCharging
        return Snapshot(pct, temp, charging, pm?.currentThermalStatus ?: 0, pm?.isPowerSaveMode == true, thermalHeadroom())
    }

    /** At most every [HEADROOM_INTERVAL_MS] (more frequent calls may return NaN); null when unsupported. */
    private fun thermalHeadroom(): Double? {
        val now = SystemClock.elapsedRealtime()
        if (now - headroomAtMs >= HEADROOM_INTERVAL_MS) {
            headroomAtMs = now
            val h = pm?.getThermalHeadroom(10)
            headroom = h?.takeIf { it.isFinite() }?.let { Math.round(it * 100) / 100.0 }
        }
        return headroom
    }

    companion object {
        const val LOW_BATTERY_PCT = 15
        private const val HEADROOM_INTERVAL_MS = 2000L

        fun thermalLabel(s: Int): String = when (s) {
            PowerManager.THERMAL_STATUS_NONE -> "ok"
            PowerManager.THERMAL_STATUS_LIGHT -> "light"
            PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
            PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
            else -> "?"
        }
    }
}
