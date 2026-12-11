package app.kifive.capture.core.image

import java.nio.ByteBuffer

/**
 * A YUV 4:2:0 frame copied out of [YuvPlanes] into heap arrays, keeping the source strides.
 *
 * Copying is three bulk `ByteBuffer.get(byte[])` calls (a native memcpy on Android, about
 * 1.8 MB for 1280x720), never a per-pixel loop. Sampling from the arrays ([YuvFrameSource],
 * [AffineSampler.sampleFrame]) avoids a `ByteBuffer.get(index)` call per tap, which is the
 * expensive part on ART (and very expensive in a debuggable build, where ART does not inline).
 * A copy also outlives the camera `Image`, so another thread (the asynchronous person detector,
 * the JPEG upload thread) can sample it after the image is closed.
 *
 * Buffers are reused across frames and only grow. Each plane array holds the bytes
 * `0 until limit()` of the source buffer (absolute indices, as [YuvPlanes] reads them; Camera2's
 * chroma views end one byte short, and so do the copies). Not thread-safe: one writer, and
 * readers only after the writer handed the frame over.
 */
class YuvFrame {
    var width: Int = 0
        private set
    var height: Int = 0
        private set
    var y: ByteArray = EMPTY
        private set
    var u: ByteArray = EMPTY
        private set
    var v: ByteArray = EMPTY
        private set
    var yRowStride: Int = 0
        private set
    var yPixelStride: Int = 1
        private set
    var uvRowStride: Int = 0
        private set
    var uvPixelStride: Int = 1
        private set
    /** Valid bytes in [y], [u], [v] (the arrays may be longer). */
    var yLen: Int = 0
        private set
    var uLen: Int = 0
        private set
    var vLen: Int = 0
        private set

    val isEmpty: Boolean get() = width == 0

    /** Bytes held by the three plane arrays (the reused allocation). */
    val capacityBytes: Int get() = y.size + u.size + v.size

    /** Copy [p] (three bulk copies). */
    fun copyFrom(p: YuvPlanes) {
        yLen = p.y.limit()
        uLen = p.u.limit()
        vLen = p.v.limit()
        y = ensure(y, yLen)
        u = ensure(u, uLen)
        v = ensure(v, vLen)
        bulk(p.y, y, yLen)
        bulk(p.u, u, uLen)
        bulk(p.v, v, vLen)
        width = p.width
        height = p.height
        yRowStride = p.yRowStride
        yPixelStride = p.yPixelStride
        uvRowStride = p.uvRowStride
        uvPixelStride = p.uvPixelStride
    }

    /** Copy another frame (three `System.arraycopy`s). */
    fun copyFrom(f: YuvFrame) {
        require(f !== this) { "copy onto itself" }
        yLen = f.yLen
        uLen = f.uLen
        vLen = f.vLen
        y = ensure(y, yLen)
        u = ensure(u, uLen)
        v = ensure(v, vLen)
        System.arraycopy(f.y, 0, y, 0, yLen)
        System.arraycopy(f.u, 0, u, 0, uLen)
        System.arraycopy(f.v, 0, v, 0, vLen)
        width = f.width
        height = f.height
        yRowStride = f.yRowStride
        yPixelStride = f.yPixelStride
        uvRowStride = f.uvRowStride
        uvPixelStride = f.uvPixelStride
    }

    /** A [YuvPlanes] view of this copy (heap buffers over the arrays; for code that takes planes). */
    fun planes(): YuvPlanes {
        check(!isEmpty) { "empty frame" }
        return YuvPlanes(
            width, height, ByteBuffer.wrap(y, 0, yLen).slice(), yRowStride,
            ByteBuffer.wrap(u, 0, uLen).slice(), ByteBuffer.wrap(v, 0, vLen).slice(), uvRowStride, uvPixelStride, yPixelStride,
        )
    }

    fun lumaAt(x: Int, y: Int): Int = this.y[y * yRowStride + x * yPixelStride].toInt() and 0xFF
    fun uAt(cx: Int, cy: Int): Int = u[cy * uvRowStride + cx * uvPixelStride].toInt() and 0xFF
    fun vAt(cx: Int, cy: Int): Int = v[cy * uvRowStride + cx * uvPixelStride].toInt() and 0xFF

    companion object {
        private val EMPTY = ByteArray(0)

        private fun ensure(a: ByteArray, n: Int): ByteArray = if (a.size >= n) a else ByteArray(n)

        /** Bytes `0 until n` of [b] (absolute, position ignored) into [dst]. */
        private fun bulk(b: ByteBuffer, dst: ByteArray, n: Int) {
            if (b.hasArray()) {
                System.arraycopy(b.array(), b.arrayOffset(), dst, 0, n)
            } else {
                val d = b.duplicate()
                d.position(0)
                d.get(dst, 0, n)
            }
        }
    }
}

/** [ImageSource] over a [YuvFrame] copy, sampled with [AffineSampler.sampleFrame]. */
class YuvFrameSource(val frame: YuvFrame) : ImageSource {
    override val width: Int get() = frame.width
    override val height: Int get() = frame.height

    override fun sample(
        inv: app.kifive.capture.core.geometry.Affine2, outW: Int, outH: Int, mean: DoubleArray, std: DoubleArray,
        rgb: Boolean, border: Double, out: FloatArray, outOffset: Int,
    ) = AffineSampler.sampleFrame(frame, inv, outW, outH, mean, std, rgb, border, out, outOffset)

    override fun copyTo(dst: YuvFrame) = dst.copyFrom(frame)
}
