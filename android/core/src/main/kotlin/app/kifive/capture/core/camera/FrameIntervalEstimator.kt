package app.kifive.capture.core.camera

/**
 * The camera's real frame period, measured from the `SENSOR_TIMESTAMP`s of consecutive capture
 * results: the median of the last [window] intervals, clamped to [MIN_PERIOD_NS]..[MAX_PERIOD_NS].
 * With auto exposure in low light the camera can run slower than the configured fps; the
 * calibration slot tolerance (half a frame period, [app.kifive.capture.core.sync.CalibSlotPicker])
 * must follow the real rate, or every other slot finds no frame. Intervals that are not positive
 * or longer than [MAX_GAP_NS] (out-of-order results, a stalled or restarted stream) are ignored;
 * the median also ignores the occasional double interval of a dropped result. Until [minSamples]
 * intervals have been seen, [periodNs] returns the configured fps' period.
 *
 * Thread-safe: fed from the camera thread, read from the processing thread.
 */
class FrameIntervalEstimator(private val window: Int = 15, private val minSamples: Int = 5) {
    private val intervals = LongArray(window)
    private val sorted = LongArray(window)
    private var count = 0
    private var next = 0
    private var lastTsNs = 0L
    private var hasLast = false

    @Volatile
    private var measured = 0L

    /** The measured (clamped) frame period in ns, or null before [minSamples] intervals. */
    val measuredNs: Long?
        get() = measured.takeIf { it > 0 }

    /** The measured frame period, or the period of [configuredFps] before there is one (ns). */
    fun periodNs(configuredFps: Int): Long = measuredNs ?: nominalPeriodNs(configuredFps)

    /** The sensor timestamp of the next capture result (results arrive in capture order). */
    @Synchronized
    fun add(sensorTsNs: Long) {
        val d = sensorTsNs - lastTsNs
        val valid = hasLast && d > 0 && d <= MAX_GAP_NS
        lastTsNs = sensorTsNs
        hasLast = true
        if (!valid) return
        intervals[next] = d
        next = (next + 1) % window
        if (count < window) count++
        if (count < minSamples) return
        System.arraycopy(intervals, 0, sorted, 0, count)
        sorted.sort(0, count)
        measured = sorted[(count - 1) / 2].coerceIn(MIN_PERIOD_NS, MAX_PERIOD_NS)
    }

    /** Forget all intervals (new capture session: another frame rate). */
    @Synchronized
    fun reset() {
        count = 0
        next = 0
        hasLast = false
        measured = 0L
    }

    companion object {
        /** 240 fps. */
        const val MIN_PERIOD_NS = 1_000_000_000L / 240

        /** 5 fps. */
        const val MAX_PERIOD_NS = 1_000_000_000L / 5

        /** A longer interval is a stall or a restarted stream, not a frame period. */
        const val MAX_GAP_NS = 1_000_000_000L

        /** `1e9 / fps` (integer ns), clamped like a measured period. */
        fun nominalPeriodNs(fps: Int): Long = (1_000_000_000L / fps.coerceAtLeast(1)).coerceIn(MIN_PERIOD_NS, MAX_PERIOD_NS)
    }
}
