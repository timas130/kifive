package app.kifive.capture.core.camera

import app.kifive.capture.core.sync.CalibSlotPicker
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test
import kotlin.random.Random

class FrameIntervalEstimatorTest {
    private val ms = 1_000_000L
    private val fps30 = 1_000_000_000L / 30
    private val fps15 = 1_000_000_000L / 15

    @Test
    fun configuredFpsUntilEnoughIntervals() {
        val e = FrameIntervalEstimator()
        assertEquals(fps30, FrameIntervalEstimator.nominalPeriodNs(30))
        assertEquals(1_000_000_000L / 60, e.periodNs(60))
        // 5 timestamps = 4 intervals: not enough yet
        for (i in 0 until 5) e.add(7_000_000_000L + i * fps15)
        assertNull(e.measuredNs)
        assertEquals(fps30, e.periodNs(30))
        e.add(7_000_000_000L + 5 * fps15)
        assertEquals(fps15, e.measuredNs)
        assertEquals(fps15, e.periodNs(30))
    }

    @Test
    fun followsAutoExposureSlowingTheCameraDown() {
        val e = FrameIntervalEstimator()
        val rnd = Random(3)
        var t = 1_000_000_000_000L
        // configured 30 fps, timestamps with +-0.3 ms jitter
        repeat(60) {
            t += fps30 + rnd.nextLong(-300_000L, 300_000L)
            e.add(t)
        }
        assertEquals(fps30.toDouble(), e.periodNs(30).toDouble(), 0.3 * ms)
        // low light: AE lengthens the frames to 1/15 s; the median follows within half the window
        repeat(8) {
            t += fps15 + rnd.nextLong(-300_000L, 300_000L)
            e.add(t)
        }
        assertEquals(fps15.toDouble(), e.periodNs(30).toDouble(), 0.3 * ms)
    }

    @Test
    fun droppedResultsGapsAndReorderingAreIgnored() {
        val e = FrameIntervalEstimator()
        var t = 50_000_000_000L
        repeat(40) { i ->
            // every 4th capture result is missing: a double interval
            t += if (i % 4 == 3) 2 * fps30 else fps30
            e.add(t)
        }
        assertEquals(fps30, e.measuredNs)
        // a stalled stream (> 1 s), a duplicate and an out-of-order result change nothing
        t += 3_000 * ms
        e.add(t)
        e.add(t)
        e.add(t - fps30)
        e.add(t + fps30)
        assertEquals(fps30, e.measuredNs)
    }

    @Test
    fun clampedToASaneRange() {
        val slow = FrameIntervalEstimator()
        for (i in 0 until 10) slow.add(i * 500 * ms) // 2 fps
        assertEquals(FrameIntervalEstimator.MAX_PERIOD_NS, slow.measuredNs)
        val fast = FrameIntervalEstimator()
        for (i in 0 until 10) fast.add(i * ms) // 1000 fps
        assertEquals(FrameIntervalEstimator.MIN_PERIOD_NS, fast.measuredNs)
        assertEquals(FrameIntervalEstimator.MAX_PERIOD_NS, FrameIntervalEstimator.nominalPeriodNs(0))
        assertEquals(FrameIntervalEstimator.MIN_PERIOD_NS, FrameIntervalEstimator.nominalPeriodNs(1000))
    }

    @Test
    fun resetStartsOverForANewSession() {
        val e = FrameIntervalEstimator()
        for (i in 0 until 10) e.add(i * fps15)
        e.reset()
        assertNull(e.measuredNs)
        assertEquals(1_000_000_000L / 60, e.periodNs(60))
        // the first timestamp of the new session makes no interval with the old ones
        for (i in 0 until 6) e.add(100 * fps15 + i * (1_000_000_000L / 60))
        assertEquals(1_000_000_000L / 60, e.measuredNs)
    }

    @Test
    fun measuredPeriodKeepsEveryCalibrationSlot() {
        // configured 30 fps, but AE runs the camera at 15 fps; slots every 250 ms for 10 s
        val intervalNs = 250 * ms
        val offset = 123_456_789L
        val t0 = 5_000_000_000_017L
        val period = 66_666_667L

        fun slots(framePeriod: (FrameIntervalEstimator) -> Long): List<Long> {
            val e = FrameIntervalEstimator()
            val picker = CalibSlotPicker()
            val out = ArrayList<Long>()
            for (i in 0 until 150) {
                val t = t0 + i * period
                e.add(t)
                val k = picker.pick(t, offset, intervalNs, framePeriod(e)) ?: continue
                picker.consume(k)
                out += k
            }
            return out
        }

        val measured = slots { it.periodNs(30) }
        val nominal = slots { FrameIntervalEstimator.nominalPeriodNs(30) }
        // all 40 slots after the first few frames (which still use the configured fps)
        assertEquals((20_001L..20_039L).toList(), measured.filter { it > 20_000L })
        assertEquals(20, nominal.size)
    }
}
