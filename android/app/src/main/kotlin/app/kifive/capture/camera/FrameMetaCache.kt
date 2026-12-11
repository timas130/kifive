package app.kifive.capture.camera

/**
 * Per-frame capture metadata from `CaptureResult`s, looked up by `SENSOR_TIMESTAMP` (which
 * equals `Image.getTimestamp()` for a plain YUV ImageReader with the SENSOR timestamp base).
 * Written on the camera thread, read on the processing thread.
 */
class FrameMetaCache(private val capacity: Int = 32) {
    class Entry(
        val timestampNs: Long,
        val exposureNs: Long,
        val rollingSkewNs: Long,
        val iso: Int,
        val focusDistance: Float,
    )

    private val ring = arrayOfNulls<Entry>(capacity)
    private var next = 0
    @Volatile
    private var latest: Entry? = null

    @Synchronized
    fun put(e: Entry) {
        ring[next] = e
        next = (next + 1) % capacity
        latest = e
    }

    /** Exact match by timestamp, else null. */
    @Synchronized
    fun get(timestampNs: Long): Entry? {
        for (e in ring) if (e != null && e.timestampNs == timestampNs) return e
        return null
    }

    /**
     * The entry for [timestampNs]; when its result has not arrived yet, the most recent entry
     * if it is at most [maxAgeNs] older (exposure and skew are locked during capture, so the
     * latest values are the right ones), else null.
     */
    fun lookup(timestampNs: Long, maxAgeNs: Long = 200_000_000L): Entry? {
        get(timestampNs)?.let { return it }
        val l = latest ?: return null
        return if (kotlin.math.abs(timestampNs - l.timestampNs) <= maxAgeNs) l else null
    }

    @Synchronized
    fun clear() {
        ring.fill(null)
        latest = null
    }
}
