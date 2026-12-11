package app.kifive.capture.core.stats

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class RollingStatsTest {
    @Test
    fun percentilesOverTheLastValues() {
        val s = RollingStats(5)
        assertTrue(s.median().isNaN())
        assertTrue(s.max().isNaN())
        for (v in listOf(10.0, 1.0, 7.0)) s.add(v)
        assertEquals(7.0, s.median())
        assertEquals(10.0, s.max())
        assertEquals(1.0, s.percentile(0.0))
        assertEquals(6.0, s.mean(), 1e-12)
        // the window keeps the last 5 values: 7, 3, 4, 5, 6
        for (v in listOf(3.0, 4.0, 5.0, 6.0)) s.add(v)
        assertEquals(5, s.count)
        assertEquals(7L, s.total)
        assertEquals(5.0, s.median())
        assertEquals(7.0, s.percentile(90.0))
        assertEquals(7.0, s.max())
        s.add(Double.NaN)
        s.add(Double.POSITIVE_INFINITY)
        assertEquals(7L, s.total)
        s.clear()
        assertEquals(0, s.count)
        assertTrue(s.percentile(50.0).isNaN())
    }
}
