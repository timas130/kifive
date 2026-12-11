package app.kifive.capture.core.sync

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.i
import app.kifive.capture.core.l
import app.kifive.capture.core.m
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * X-KF-Slot: [HubTimeEstimator] + [CalibSlotPicker] (used as FrameProcessor does) replay
 * protocol/testvectors/calib_slots.json, which the Python reference phone
 * (`kifive_hub.net.phone.PhoneClient.calib_slot`) generated, so Android phones and the simulator /
 * virtual phones upload calibration frames with identical slot numbers.
 */
class CalibSlotVectorsTest {
    private val data = TestFiles.json("calib_slots.json")

    @Test
    fun constantsMatch() {
        assertEquals(64, data["ping_window"].i())
        assertEquals(CalibSlotPicker.RESTART_NS, (data["restart_ns"] as Number).toLong())
    }

    @Test
    fun everyCaseReplays() {
        val cases = data["cases"].l()
        assertTrue(cases.size >= 8)
        var frames = 0
        var slots = 0
        for (c in cases.map { it.m() }) {
            val name = c["name"] as String
            val intervalNs = (c["calib_interval_ms"] as Number).toLong() * 1_000_000L
            val period = (c["frame_period_ns"] as Number).toLong()
            val est = HubTimeEstimator()
            val picker = CalibSlotPicker()
            (c["last_slot"] as Number?)?.let { picker.consume(it.toLong()) }
            for ((i, e) in c["events"].l().map { it.m() }.withIndex()) {
                val ping = e["ping"]
                if (ping != null) {
                    val p = ping.l()
                    est.addPing((p[0] as Number).toLong(), (p[1] as Number).toLong())
                    continue
                }
                frames++
                val off = est.offsetNs
                assertEquals((e["offset_ns"] as Number?)?.toLong(), off, "$name: offset at event $i")
                val k = off?.let { picker.pick((e["t_eff_ns"] as Number).toLong(), it, intervalNs, period) }
                assertEquals((e["slot"] as Number?)?.toLong(), k, "$name: slot at event $i")
                if (k != null) {
                    picker.consume(k)
                    slots++
                }
            }
        }
        assertTrue(frames > 300 && slots > 40, "frames $frames slots $slots")
    }
}
