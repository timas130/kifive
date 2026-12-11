package app.kifive.capture.core.sync

import kotlin.math.abs

/**
 * Synchronised calibration uploads: every phone uploads at most one JPEG per hub-time slot
 * `k = floor(hub_est(t_eff) / interval + 0.5)` (`t_eff` = effective capture time, `interval` =
 * CONFIG `calib_interval_ms`), namely the first frame of the slot whose `hub_est(t_eff)` is
 * within half a frame period of `k * interval`. The uploads of one slot from all phones are then
 * at most about one frame period apart in hub time and are sent with `X-KF-Slot: k`. A slot whose
 * frame cannot be uploaded (uploader busy) is skipped, never queued.
 *
 * Not thread-safe: use from the processing thread.
 */
class CalibSlotPicker {
    private var lastSlot = Long.MIN_VALUE

    /**
     * The slot to upload the frame with effective capture time [tEffPhoneNs] (phone clock) for,
     * or null. [hubOffsetNs] is [HubTimeEstimator.offsetNs]. Call [consume] with the returned slot
     * whether or not the upload could be started.
     */
    fun pick(tEffPhoneNs: Long, hubOffsetNs: Long, intervalNs: Long, framePeriodNs: Long): Long? {
        if (intervalNs <= 0) return null
        val k = slotOf(tEffPhoneNs - hubOffsetNs, intervalNs)
        if (k == lastSlot) return null
        val d = tEffPhoneNs - hubOffsetNs - k * intervalNs
        return if (abs(d) <= framePeriodNs / 2) k else null
    }

    /** The frame of [slot] was uploaded or skipped: no other frame of it is taken. */
    fun consume(slot: Long) {
        lastSlot = slot
    }

    companion object {
        /** `floor(hubNs / intervalNs + 0.5)` in exact integer arithmetic. */
        fun slotOf(hubNs: Long, intervalNs: Long): Long = Math.floorDiv(2 * hubNs + intervalNs, 2 * intervalNs)
    }
}
