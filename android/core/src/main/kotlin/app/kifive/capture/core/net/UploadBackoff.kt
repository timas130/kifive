package app.kifive.capture.core.net

/**
 * Backoff for the periodic JPEG uploads (calibration and preview frames). A hub that keeps
 * refusing them (e.g. HTTP 409: the phone's clock is not synchronised yet, or its capture
 * timestamps do not match the hub clock) would otherwise get a full-size JPEG on every slot.
 * After [threshold] failed uploads in a row, the next attempt waits [minDelayMs] after the last
 * failure, doubling with every further failure up to [maxDelayMs] (2, 4, 8, 10, 10... s). A
 * successful upload or [reset] (another mode, another hub) ends the backoff.
 *
 * Times are in ms of one monotonic clock (`SystemClock.elapsedRealtime`). Thread-safe: results
 * come from the upload thread, [allow] is asked on the processing thread.
 */
class UploadBackoff(
    private val threshold: Int = 3,
    private val minDelayMs: Long = 2_000L,
    private val maxDelayMs: Long = 10_000L,
) {
    private var failures = 0
    private var lastFailureMs = 0L

    /** Failed uploads since the last success or [reset]. */
    val consecutiveFailures: Int
        @Synchronized get() = failures

    /** Minimum time from a failure to the next attempt (ms); 0 below [threshold] failures. */
    val delayMs: Long
        @Synchronized get() = delayFor(failures)

    /** True if an upload may start at [nowMs]. */
    @Synchronized
    fun allow(nowMs: Long): Boolean = waitMs(nowMs) == 0L

    /** Time (ms) until an upload may start, 0 if it may start now. */
    @Synchronized
    fun waitMs(nowMs: Long): Long {
        val d = delayFor(failures)
        return if (d == 0L) 0L else (d - (nowMs - lastFailureMs)).coerceIn(0L, d)
    }

    @Synchronized
    fun onSuccess() {
        failures = 0
    }

    /** An upload failed at [nowMs] (refused by the hub, network error, encoding error). */
    @Synchronized
    fun onFailure(nowMs: Long) {
        if (failures < Int.MAX_VALUE) failures++
        lastFailureMs = nowMs
    }

    @Synchronized
    fun reset() {
        failures = 0
    }

    /** Status while backing off, e.g. `5 failed in a row, one try per 8 s, next in 3 s`; else null. */
    @Synchronized
    fun statusText(nowMs: Long): String? {
        val d = delayFor(failures)
        if (d == 0L) return null
        val wait = waitMs(nowMs)
        return "$failures failed in a row, one try per ${ceilSeconds(d)} s, " +
            if (wait > 0) "next in ${ceilSeconds(wait)} s" else "next now"
    }

    private fun delayFor(n: Int): Long {
        if (n < threshold) return 0L
        val doublings = (n - threshold).coerceAtMost(30)
        return (minDelayMs shl doublings).coerceAtMost(maxDelayMs)
    }

    private fun ceilSeconds(ms: Long): Long = (ms + 999) / 1000
}
