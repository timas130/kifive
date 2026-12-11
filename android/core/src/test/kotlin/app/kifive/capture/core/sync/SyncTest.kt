package app.kifive.capture.core.sync

import app.kifive.capture.core.pose.CaptureInfo
import app.kifive.capture.core.pose.FrameFactory
import app.kifive.capture.core.protocol.Kfv1
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class SyncTest {
    /** elapsedRealtime = monotonic + [sleptNs]; every read advances time by [stepNs]. */
    private class Clocks(var nowNs: Long, var sleptNs: Long, val stepNs: Long = 1_000) {
        var reads = 0
        val gaps = ArrayDeque<Long>() // extra delay injected before the next realtime read
        fun realtime(): Long {
            reads++
            nowNs += stepNs + (gaps.removeFirstOrNull() ?: 0)
            return nowNs
        }

        fun monotonic(): Long {
            reads++
            nowNs += stepNs
            return nowNs - sleptNs
        }
    }

    private val h3 = 3 * 3600 * 1_000_000_000L
    private val ms = 1_000_000L

    @Test
    fun convertIsIdentityForRealtimeSources() {
        assertEquals(1000L, SensorClock.convert(1000, true, h3))
        assertEquals(1000L + h3, SensorClock.convert(1000, false, h3))
    }

    @Test
    fun uptimeTimestampsAreShiftedByTheSleepTime() {
        val c = Clocks(nowNs = 50 * h3, sleptNs = h3)
        val sc = SensorClock(c::realtime, c::monotonic)
        // frame captured 40 ms ago, stamped on the uptime clock
        val captureRt = c.nowNs - 40 * ms
        val s = sc.toRealtime(captureRt - h3, sourceRealtime = false)
        assertTrue(s.converted)
        assertEquals(captureRt.toDouble(), s.tsNs.toDouble(), 5_000.0) // bracket error of a few reads
        // a REALTIME source is never touched
        assertEquals(SensorClock.Stamp(captureRt, false), sc.toRealtime(captureRt, sourceRealtime = true))
    }

    @Test
    fun offsetUsesTheTightestBracketAndRefreshesEverySecond() {
        val c = Clocks(nowNs = 10 * h3, sleptNs = h3)
        val sc = SensorClock(c::realtime, c::monotonic, tries = 3)
        // the first bracket is preempted for 5 ms: its midpoint is 2.5 ms off; the others are tight
        c.gaps.addAll(listOf(0L, 0L, 5 * ms))
        val off = sc.offsetNs()
        assertEquals(h3.toDouble(), off.toDouble(), 2_000.0)
        // cached for one second of realtime even if the true offset changes
        c.sleptNs = h3 + 10 * ms
        assertEquals(off, sc.offsetNs())
        // deep sleep moves the realtime clock on: the next call measures again
        c.nowNs += 2_000 * ms
        assertEquals((h3 + 10 * ms).toDouble(), sc.offsetNs().toDouble(), 2_000.0)
    }

    @Test
    fun halThatStampsRealtimeDespiteUnknownIsNotShifted() {
        val c = Clocks(nowNs = 50 * h3, sleptNs = h3)
        val sc = SensorClock(c::realtime, c::monotonic)
        // 3 h later than the current uptime: cannot be an uptime stamp, passed through
        val ts = c.nowNs - 30 * ms
        assertEquals(SensorClock.Stamp(ts, false), sc.toRealtime(ts, sourceRealtime = false))
        val late = c.nowNs - 1_500 * ms
        assertEquals(SensorClock.Stamp(late, false), sc.toRealtime(late, sourceRealtime = false))
        // a real uptime stamp on the same camera is still converted
        assertTrue(sc.toRealtime(c.nowNs - 20 * ms - h3, sourceRealtime = false).converted)
    }

    @Test
    fun conversionNeverPutsAFrameInTheFuture() {
        // realtime-stamping HAL on a phone that slept only 1 s since boot; a frame processed
        // 1.1 s after its capture looks like an uptime stamp and is shifted, but stays in the past
        val c = Clocks(nowNs = 10 * h3, sleptNs = 1_000 * ms)
        val sc = SensorClock(c::realtime, c::monotonic)
        val stalled = c.nowNs - 1_100 * ms
        val s = sc.toRealtime(stalled, sourceRealtime = false)
        assertTrue(s.converted)
        assertTrue(s.tsNs <= c.nowNs)
        // fresh frames of that camera are passed through
        val fresh = c.nowNs - 40 * ms
        assertEquals(SensorClock.Stamp(fresh, false), sc.toRealtime(fresh, sourceRealtime = false))
    }

    @Test
    fun shortSleepFollowsTheDocumentedUptimeBase() {
        // slept 100 ms since boot: a frame 120 ms old on the realtime clock is 20 ms old on uptime
        val c = Clocks(nowNs = 10 * h3, sleptNs = 100 * ms)
        val sc = SensorClock(c::realtime, c::monotonic)
        val ts = c.nowNs - 120 * ms
        val s = sc.toRealtime(ts, sourceRealtime = false)
        assertTrue(s.converted)
        assertEquals((ts + 100 * ms).toDouble(), s.tsNs.toDouble(), 5_000.0)
        assertTrue(s.tsNs <= c.nowNs)
    }

    @Test
    fun hubTimeIsTheMinimumOverTheLast64Pings() {
        val e = HubTimeEstimator()
        assertNull(e.offsetNs)
        assertNull(e.hubTimeNs(5))
        // phone clock = hub clock + 1 s; one-way delays 2..9 ms, one ping with 0.5 ms
        val skew = 1_000 * ms
        for (i in 0 until 10) {
            val delay = if (i == 3) ms / 2 else (2 + i % 8) * ms
            val tHub = 100_000 * ms + i * 100 * ms
            e.addPing(tHub, tHub + skew + delay)
        }
        assertEquals(skew + ms / 2, e.offsetNs)
        assertEquals(42 * ms - skew - ms / 2, e.hubTimeNs(42 * ms))
        // 64 later pings push the fast one out of the window
        for (i in 0 until 64) {
            val tHub = 200_000 * ms + i * 100 * ms
            e.addPing(tHub, tHub + skew + 2 * ms)
        }
        assertEquals(skew + 2 * ms, e.offsetNs)
        e.reset()
        assertNull(e.offsetNs)
    }

    @Test
    fun calibSlotsAreAlignedOnHubTime() {
        assertEquals(4L, CalibSlotPicker.slotOf(1_000 * ms, 250 * ms))
        assertEquals(4L, CalibSlotPicker.slotOf(1_124 * ms, 250 * ms))
        assertEquals(5L, CalibSlotPicker.slotOf(1_125 * ms, 250 * ms)) // floor(x + 0.5): half rounds up
        assertEquals(-1L, CalibSlotPicker.slotOf(-200 * ms, 250 * ms))

        // two phones with different clock offsets and frame phases, 60 fps, 250 ms slots
        val interval = 250 * ms
        val period = 1_000_000_000L / 60
        fun uploads(offset: Long, phaseNs: Long): Map<Long, Long> {
            val p = CalibSlotPicker()
            val out = LinkedHashMap<Long, Long>()
            var t = 100 * ms + phaseNs
            while (t < 2_900 * ms) {
                val phoneT = t + offset
                p.pick(phoneT, offset, interval, period)?.let { k ->
                    p.consume(k)
                    out[k] = t // hub time of the uploaded frame
                }
                t += period
            }
            return out
        }
        val a = uploads(offset = 7_777 * ms, phaseNs = 3 * ms)
        val b = uploads(offset = -123_456 * ms, phaseNs = 11 * ms)
        assertEquals((1L..11L).toList(), a.keys.toList()) // one upload per slot
        assertEquals(a.keys, b.keys)
        for (k in a.keys) {
            assertTrue(kotlin.math.abs(a[k]!! - k * interval) <= period / 2)
            assertTrue(kotlin.math.abs(a[k]!! - b[k]!!) <= period, "slot $k: ${a[k]} vs ${b[k]}")
        }
        // a slot is used once, even if a second frame of it qualifies
        val p = CalibSlotPicker()
        assertEquals(4L, p.pick(1_000 * ms, 0, interval, period))
        p.consume(4)
        assertNull(p.pick(1_000 * ms + 1, 0, interval, period))
        // frames far from the slot centre are not taken
        assertNull(CalibSlotPicker().pick(1_100 * ms, 0, interval, period))
        assertNull(CalibSlotPicker().pick(1_000 * ms, 0, 0, period))
    }

    @Test
    fun frameFlagsMarkConvertedTimestamps() {
        val conv = CaptureInfo(5, 0, 0, 64, 48, timestampRealtime = false, timestampConverted = true)
        assertEquals(Kfv1.FLAG_TS_CONVERTED, FrameFactory.flags(null, conv))
        assertEquals(8, Kfv1.FLAG_TS_CONVERTED)
        val rt = CaptureInfo(5, 4, 2, 64, 48, timestampRealtime = true)
        assertEquals(Kfv1.FLAG_TS_REALTIME, FrameFactory.flags(null, rt))
        assertEquals(5L + 2 + 1, rt.effectiveTsNs)
        assertFalse(FrameFactory.flags(null, rt) and Kfv1.FLAG_TS_CONVERTED != 0)
    }
}
