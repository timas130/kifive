package app.kifive.capture.core.sync

import kotlin.math.abs

/**
 * Synchronised calibration uploads: every phone uploads at most one JPEG per hub-time slot
 * `k = floor(hub_est(t_eff) / interval + 0.5)` (`t_eff` = effective capture time, `interval` =
 * CONFIG `calib_interval_ms`), namely the first frame of the slot whose `hub_est(t_eff)` is
 * within half a frame period of `k * interval`. The uploads of one slot from all phones are then
 * at most about one frame period apart in hub time and are sent with `X-KF-Slot: k`. A slot whose
 * frame cannot be uploaded (uploader busy) is skipped, never queued. Only slots newer than the last
 * one used or skipped are taken, unless the slot is more than [RESTART_NS] older (the hub clock
 * went back, e.g. the hub PC restarted): then the sequence restarts.
 *
 * Mirrors the Python reference `kifive_hub.net.phone.PhoneClient.calib_slot` exactly; both are
 * pinned by `protocol/testvectors/calib_slots.json`.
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
        val d = tEffPhoneNs - hubOffsetNs - k * intervalNs
        if (abs(d) > framePeriodNs / 2) return null
        if (lastSlot != Long.MIN_VALUE && k <= lastSlot && lastSlot - k <= RESTART_NS / intervalNs) return null
        return k
    }

    /** The frame of [slot] was uploaded or skipped: no other frame of it is taken. */
    fun consume(slot: Long) {
        lastSlot = slot
    }

    companion object {
        /** A slot this far (ns) before the last one used restarts the sequence (the hub clock went back). */
        const val RESTART_NS = 2_000_000_000L

        /** `floor(hubNs / intervalNs + 0.5)` in exact integer arithmetic. */
        fun slotOf(hubNs: Long, intervalNs: Long): Long = Math.floorDiv(2 * hubNs + intervalNs, 2 * intervalNs)
    }
}
