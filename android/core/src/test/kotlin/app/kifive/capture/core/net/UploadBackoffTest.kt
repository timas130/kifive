package app.kifive.capture.core.net

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class UploadBackoffTest {
    @Test
    fun backsOffAfterThreeFailuresGrowingToTenSeconds() {
        val b = UploadBackoff()
        b.onFailure(1_000)
        b.onFailure(1_250)
        assertTrue(b.allow(1_250))
        assertEquals(0L, b.delayMs)
        assertNull(b.statusText(1_250))
        b.onFailure(1_500)
        assertEquals(3, b.consecutiveFailures)
        assertEquals(2_000L, b.delayMs)
        assertFalse(b.allow(1_500))
        assertFalse(b.allow(3_499))
        assertEquals(1L, b.waitMs(3_499))
        assertTrue(b.allow(3_500))
        // 2, 4, 8 s, then capped at 10 s
        var t = 3_500L
        for (want in listOf(4_000L, 8_000L, 10_000L, 10_000L)) {
            b.onFailure(t)
            assertEquals(want, b.delayMs)
            assertFalse(b.allow(t + want - 1))
            assertTrue(b.allow(t + want))
            t += want
        }
        assertEquals(7, b.consecutiveFailures)
    }

    @Test
    fun successAndResetEndTheBackoff() {
        val b = UploadBackoff()
        repeat(5) { b.onFailure(10_000) }
        assertFalse(b.allow(10_001))
        b.onSuccess()
        assertTrue(b.allow(10_001))
        assertEquals(0, b.consecutiveFailures)
        assertNull(b.statusText(10_001))
        // three new failures are needed before the next backoff, which starts at 2 s again
        repeat(2) { b.onFailure(20_000) }
        assertTrue(b.allow(20_000))
        b.onFailure(20_000)
        assertEquals(2_000L, b.delayMs)
        // mode change / another hub
        repeat(3) { b.onFailure(30_000) }
        assertEquals(10_000L, b.delayMs)
        b.reset()
        assertTrue(b.allow(30_000))
        assertEquals(0L, b.waitMs(30_000))
    }

    @Test
    fun refusedCalibrationUploadsAtFourSlotsPerSecond() {
        // every upload is refused (409) as soon as it is sent; a slot every 250 ms for a minute
        val b = UploadBackoff()
        val attempts = ArrayList<Long>()
        for (t in 0L until 60_000L step 250L) {
            if (!b.allow(t)) continue
            attempts += t
            b.onFailure(t)
        }
        assertEquals(listOf(0L, 250L, 500L, 2_500L, 6_500L, 14_500L, 24_500L, 34_500L, 44_500L, 54_500L), attempts)
        // instead of 240 full-size JPEGs; the first success brings the full rate back
        b.onSuccess()
        assertTrue(b.allow(54_750))
    }

    @Test
    fun statusTextShowsTheStreakAndTheNextTry() {
        val b = UploadBackoff()
        repeat(3) { b.onFailure(1_000) }
        assertEquals("3 failed in a row, one try per 2 s, next in 2 s", b.statusText(1_000))
        assertEquals("3 failed in a row, one try per 2 s, next in 1 s", b.statusText(2_100))
        assertEquals("3 failed in a row, one try per 2 s, next now", b.statusText(3_000))
        repeat(3) { b.onFailure(5_000) }
        assertEquals("6 failed in a row, one try per 10 s, next in 7 s", b.statusText(8_000))
    }

    @Test
    fun clockGoingBackNeverWaitsLongerThanTheDelay() {
        val b = UploadBackoff(threshold = 1, minDelayMs = 500, maxDelayMs = 4_000)
        b.onFailure(10_000)
        assertEquals(500L, b.waitMs(9_000))
        assertEquals(500L, b.delayMs)
        b.onFailure(10_000)
        assertEquals(1_000L, b.delayMs)
    }
}
