package app.kifive.capture.core.sync

/**
 * The hub's clock as seen by the phone, from SYNC_PINGs alone (used to synchronise calibration
 * uploads across phones): `offset = min over the last [window] pings of (t_phone_recv -
 * t_hub_send)` (the ping that spent the least time in flight) and `hub_est(t) = t - offset`.
 * The estimate runs early by the smallest one-way delay (a few ms on a LAN), the same for every
 * phone on the same network.
 *
 * Thread-safe: fed from the UDP receive thread, read from the processing thread.
 */
class HubTimeEstimator(private val window: Int = 64) {
    private val diffs = LongArray(window)
    private var count = 0
    private var next = 0

    @Volatile
    private var current: Long? = null

    /** `min(t_phone_recv - t_hub_send)` over the last [window] pings (ns), or null before the first ping. */
    val offsetNs: Long? get() = current

    /** Hub time (ns) of phone time [tPhoneNs], or null before the first ping. */
    fun hubTimeNs(tPhoneNs: Long): Long? = current?.let { tPhoneNs - it }

    /** One SYNC_PING: its `t_hub_send_ns` and the phone's receive stamp. */
    @Synchronized
    fun addPing(tHubSendNs: Long, tPhoneRecvNs: Long) {
        diffs[next] = tPhoneRecvNs - tHubSendNs
        next = (next + 1) % window
        if (count < window) count++
        var m = Long.MAX_VALUE
        for (i in 0 until count) if (diffs[i] < m) m = diffs[i]
        current = m
    }

    /** Forget all pings (another hub, another clock). */
    @Synchronized
    fun reset() {
        count = 0
        next = 0
        current = null
    }
}
