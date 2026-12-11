package app.kifive.capture.net

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.SystemClock
import android.util.Log
import app.kifive.capture.core.image.Nv21
import app.kifive.capture.core.image.YuvFrame
import app.kifive.capture.core.net.UploadBackoff
import app.kifive.capture.core.net.UploadRequest
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * HTTP JPEG uploads to the hub (SPEC 5: `POST /api/phones/{device_id}/frame`): calibration
 * frames, preview frames and snapshots, in the raw sensor orientation, with the capture
 * metadata in `X-KF-*` headers (`X-KF-Slot` for calibration frames taken on the hub-time slot
 * grid). The caller only bulk-copies the camera planes into a [YuvFrame] from a small pool owned
 * by this class (~0.2 ms); NV21 repacking, the preview downscale, JPEG encoding and the HTTP
 * request all run on one background thread, so they never delay the processing thread. A new
 * job is dropped while the previous one is still running (never queue frames behind a slow
 * network). The results of calibration and preview uploads feed [backoff], which the caller
 * asks before starting one.
 */
class JpegUploader(poolSize: Int = 2, maxBytes: Int = 4096 * 3072 * 3 / 2) {

    enum class Kind(val wire: String) { CALIB("calib"), PREVIEW("preview"), SNAPSHOT("snapshot") }

    class Job(
        val url: String,
        /** A copy of the camera frame from [obtainFrame] (returned to the pool after the upload). */
        val frame: YuvFrame,
        /** Downscale (integer factor, [Nv21.downscaleFactor]) to at most this width; 0 = full size. */
        val maxWidth: Int,
        val quality: Int,
        val kind: Kind,
        val captureTsNs: Long,
        val exposureNs: Long,
        val skewNs: Long,
        val seq: Long,
        /** Hub-time calibration slot (`X-KF-Slot`, synchronised calibration uploads), or null. */
        val slot: Long? = null,
    )

    private val pool = ArrayBlockingQueue<YuvFrame>(poolSize)
    private val maxBytes = maxBytes
    private val exec = Executors.newSingleThreadExecutor { r -> Thread(r, "kf-upload").apply { isDaemon = true } }
    private val busy = AtomicBoolean(false)
    val sent = AtomicLong()
    val failed = AtomicLong()
    val dropped = AtomicLong()
    @Volatile
    var lastError: String? = null
        private set

    /** Backoff of the periodic (calibration and preview) uploads; snapshots neither wait nor count. */
    val backoff = UploadBackoff()

    // upload thread only: NV21 scratch buffers (full size and downscaled)
    private var nv21 = ByteArray(0)
    private var small = ByteArray(0)

    init {
        repeat(poolSize) { pool.add(YuvFrame()) }
    }

    /** True if a job could be started now (call before copying a frame). */
    val isIdle: Boolean get() = !busy.get()

    /** A frame buffer from the pool for a `w x h` image, or null when all are in use or the image is too large. */
    fun obtainFrame(w: Int, h: Int): YuvFrame? {
        if (Nv21.size(w, h) > maxBytes) return null
        return pool.poll()
    }

    fun recycle(frame: YuvFrame) {
        pool.offer(frame)
    }

    /** Start [job] in the background; false (and the buffer recycled) when busy. */
    fun submit(job: Job): Boolean {
        if (!busy.compareAndSet(false, true)) {
            dropped.incrementAndGet()
            recycle(job.frame)
            return false
        }
        exec.execute {
            val periodic = job.kind != Kind.SNAPSHOT
            try {
                upload(job)
                sent.incrementAndGet()
                lastError = null
                if (periodic) backoff.onSuccess()
            } catch (e: Exception) {
                failed.incrementAndGet()
                lastError = e.message
                if (periodic) backoff.onFailure(SystemClock.elapsedRealtime())
                if (failed.get() % 20 == 1L) Log.w(TAG, "upload failed: ${e.message}")
            } finally {
                recycle(job.frame)
                busy.set(false)
            }
        }
        return true
    }

    /** NV21 of [job]'s frame (downscaled for previews) in a scratch buffer: (buffer, width, height). */
    private fun toNv21(job: Job): Triple<ByteArray, Int, Int> {
        val f = job.frame
        val w = f.width
        val h = f.height
        if (nv21.size < Nv21.size(w, h)) nv21 = ByteArray(Nv21.size(w, h))
        Nv21.fromFrame(f, nv21)
        val factor = if (job.maxWidth > 0) Nv21.downscaleFactor(w, job.maxWidth) else 1
        if (factor <= 1) return Triple(nv21, w, h)
        val sz = Nv21.downscaledSize(w, h, factor)
        if (small.size < Nv21.size(sz[0], sz[1])) small = ByteArray(Nv21.size(sz[0], sz[1]))
        Nv21.downscale(nv21, w, h, factor, small)
        return Triple(small, sz[0], sz[1])
    }

    private fun upload(job: Job) {
        val (buf, width, height) = toNv21(job)
        val bos = ByteArrayOutputStream(width * height / 4)
        val yuv = YuvImage(buf, ImageFormat.NV21, width, height, null)
        if (!yuv.compressToJpeg(Rect(0, 0, width, height), job.quality.coerceIn(1, 100), bos)) {
            throw IOException("JPEG encoding failed")
        }
        val body = bos.toByteArray()
        val conn = (URL(job.url).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 2000
            readTimeout = 5000
            doOutput = true
            useCaches = false
            setFixedLengthStreamingMode(body.size)
            for ((k, v) in UploadRequest.headers(job.kind.wire, job.captureTsNs, job.exposureNs, job.skewNs, job.seq, job.slot)) {
                setRequestProperty(k, v)
            }
        }
        try {
            conn.outputStream.use { it.write(body) }
            val code = conn.responseCode
            if (code !in 200..299) {
                // e.g. 409 "capture timestamps do not match the hub clock": dropped, never retried
                // (repeated failures make the caller back off, see `backoff`)
                val msg = try {
                    conn.errorStream?.bufferedReader()?.use { r ->
                        val cb = CharArray(300)
                        val n = r.read(cb)
                        if (n > 0) String(cb, 0, n) else null
                    }
                } catch (_: IOException) {
                    null
                }
                throw IOException(UploadRequest.errorText(code, msg))
            }
        } finally {
            conn.disconnect()
        }
    }

    fun shutdown() {
        exec.shutdownNow()
    }

    companion object {
        const val TAG = "kifive.upload"
    }
}
