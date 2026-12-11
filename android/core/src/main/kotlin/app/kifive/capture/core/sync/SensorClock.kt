package app.kifive.capture.core.sync

/**
 * Puts camera sensor timestamps on the phone clock of SPEC 2.2 (`elapsedRealtimeNanos`, the
 * clock of SYNC_PONG), so the hub's clock model maps every capture time correctly.
 *
 * With `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME` the timestamps already are on that clock. With
 * `UNKNOWN` they are in the uptime base (`CLOCK_MONOTONIC`, which stops during deep sleep), so
 * `t_realtime = t_sensor + (elapsedRealtimeNanos - monotonic)`: the offset is the total time the
 * phone has slept since boot. It is measured with a monotonic read between two realtime reads
 * (the tightest of [tries] such brackets) and measured again every [refreshNs] of realtime.
 *
 * Some HALs report UNKNOWN but stamp on the realtime clock anyway. A timestamp later than the
 * current monotonic time cannot be an uptime stamp, so it is passed through unchanged. (A
 * realtime stamp older than the time the phone has slept since boot is still shifted; the
 * result then lies between the true capture time and now, off by at most the frame's age.)
 *
 * Thread-safe; normally used from the processing thread.
 */
class SensorClock(
    private val realtimeNs: () -> Long,
    private val monotonicNs: () -> Long,
    private val refreshNs: Long = 1_000_000_000L,
    private val tries: Int = 3,
) {
    /** A capture timestamp on the phone clock; [converted] = shifted from the uptime base. */
    data class Stamp(val tsNs: Long, val converted: Boolean)

    private var offset = 0L
    private var sampledAtNs = 0L
    private var sampled = false

    /** [sensorTsNs] on the phone clock; [sourceRealtime] = `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME`. */
    @Synchronized
    fun toRealtime(sensorTsNs: Long, sourceRealtime: Boolean): Stamp {
        if (sourceRealtime || sensorTsNs > monotonicNs()) return Stamp(sensorTsNs, false)
        return Stamp(convert(sensorTsNs, false, offsetNs()), true)
    }

    /** elapsedRealtime - monotonic (ns), measured at most [refreshNs] ago. */
    @Synchronized
    fun offsetNs(): Long {
        val now = realtimeNs()
        if (sampled && now - sampledAtNs in 0 until refreshNs) return offset
        var bestGap = Long.MAX_VALUE
        repeat(tries.coerceAtLeast(1)) {
            val a = realtimeNs()
            val m = monotonicNs()
            val b = realtimeNs()
            val gap = b - a
            if (gap < bestGap) {
                bestGap = gap
                offset = a + gap / 2 - m
            }
        }
        sampledAtNs = now
        sampled = true
        return offset
    }

    companion object {
        /** `t_sensor` on the realtime clock: unchanged for a REALTIME source, else `+ offsetNs`. */
        fun convert(sensorTsNs: Long, sourceRealtime: Boolean, offsetNs: Long): Long =
            if (sourceRealtime) sensorTsNs else sensorTsNs + offsetNs
    }
}
