package app.kifive.capture.core.stats

import kotlin.math.ceil

/**
 * The last [capacity] values of a series (per-frame stage times, frame intervals) for the
 * STATUS / UI timing breakdown: median, percentiles, max, mean. Non-finite values are ignored.
 * Not thread-safe (the processing thread adds and reads).
 */
class RollingStats(val capacity: Int) {
    init {
        require(capacity > 0) { "capacity must be > 0" }
    }

    private val buf = DoubleArray(capacity)
    private val sorted = DoubleArray(capacity)
    private var next = 0
    private var dirty = false

    /** Values currently held (at most [capacity]). */
    var count: Int = 0
        private set

    /** Values ever added (since construction or [clear]). */
    var total: Long = 0
        private set

    fun add(v: Double) {
        if (!v.isFinite()) return
        buf[next] = v
        next = (next + 1) % capacity
        if (count < capacity) count++
        total++
        dirty = true
    }

    fun clear() {
        count = 0
        next = 0
        total = 0
        dirty = true
    }

    private fun sort() {
        if (!dirty) return
        System.arraycopy(buf, 0, sorted, 0, count)
        sorted.sort(0, count)
        dirty = false
    }

    /** Nearest-rank percentile [p] (0..100) of the held values; NaN when empty. */
    fun percentile(p: Double): Double {
        if (count == 0) return Double.NaN
        sort()
        val rank = ceil(p.coerceIn(0.0, 100.0) / 100.0 * count).toInt().coerceIn(1, count)
        return sorted[rank - 1]
    }

    fun median(): Double = percentile(50.0)

    fun max(): Double = if (count == 0) Double.NaN else percentile(100.0)

    fun mean(): Double {
        if (count == 0) return Double.NaN
        var s = 0.0
        for (i in 0 until count) s += buf[i]
        return s / count
    }
}
