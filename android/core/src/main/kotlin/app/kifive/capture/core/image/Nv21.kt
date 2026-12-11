package app.kifive.capture.core.image

/**
 * NV21 helpers for the JPEG uploads (SPEC 5: calibrate / preview / snapshot). Android's
 * `YuvImage` only accepts NV21 (or YUY2), so camera planes are repacked into a tightly packed
 * NV21 buffer: Y (w*h), then interleaved V, U at `ceil(w/2) x ceil(h/2)`.
 */
object Nv21 {
    fun size(w: Int, h: Int): Int = w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2)

    /**
     * Repack [src] (any strides, I420 / NV12 / NV21-like) into NV21 in [out] (at least
     * [size] bytes). Rows are copied in bulk where the layout allows; chroma is gathered
     * element-wise so the one-byte-short last chroma row of Camera2 buffers is never overrun.
     */
    fun fromPlanes(src: YuvPlanes, out: ByteArray) {
        val w = src.width
        val h = src.height
        require(out.size >= size(w, h)) { "output too small" }
        // Y
        if (src.yPixelStride == 1) {
            val yb = src.y.duplicate()
            for (r in 0 until h) {
                yb.limit(r * src.yRowStride + w)
                yb.position(r * src.yRowStride)
                yb.get(out, r * w, w)
                yb.limit(yb.capacity())
            }
        } else {
            for (r in 0 until h) for (c in 0 until w) out[r * w + c] = src.y.get(r * src.yRowStride + c * src.yPixelStride)
        }
        // VU interleaved
        val cw = src.chromaWidth
        val ch = src.chromaHeight
        val u = src.u
        val v = src.v
        val rs = src.uvRowStride
        val ps = src.uvPixelStride
        var o = w * h
        for (r in 0 until ch) {
            val base = r * rs
            for (c in 0 until cw) {
                val i = base + c * ps
                out[o++] = v.get(i)
                out[o++] = u.get(i)
            }
        }
    }

    /** [fromPlanes] from a heap copy of the frame (array reads; same output). */
    fun fromFrame(src: YuvFrame, out: ByteArray) {
        val w = src.width
        val h = src.height
        require(out.size >= size(w, h)) { "output too small" }
        val y = src.y
        val yrs = src.yRowStride
        val yps = src.yPixelStride
        if (yps == 1) {
            for (r in 0 until h) System.arraycopy(y, r * yrs, out, r * w, w)
        } else {
            for (r in 0 until h) for (c in 0 until w) out[r * w + c] = y[r * yrs + c * yps]
        }
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val u = src.u
        val v = src.v
        val rs = src.uvRowStride
        val ps = src.uvPixelStride
        var o = w * h
        for (r in 0 until ch) {
            var i = r * rs
            for (c in 0 until cw) {
                out[o++] = v[i]
                out[o++] = u[i]
                i += ps
            }
        }
    }

    /** Integer downscale factor so that `w / f <= maxWidth` (1 when no downscale is needed). */
    fun downscaleFactor(w: Int, maxWidth: Int): Int {
        if (maxWidth <= 0 || w <= maxWidth) return 1
        return (w + maxWidth - 1) / maxWidth
    }

    /** Output size of [downscale] for factor [f]: even dimensions (JPEG 4:2:0 friendly). */
    fun downscaledSize(w: Int, h: Int, f: Int): IntArray {
        val ow = maxOf(2, (w / f) and 1.inv())
        val oh = maxOf(2, (h / f) and 1.inv())
        return intArrayOf(ow, oh)
    }

    /**
     * Box-filter downscale of an NV21 image by the integer factor [f] into [out] (see
     * [downscaledSize]); returns the output size. Luma averages `f x f` blocks; chroma
     * averages the `f x f` chroma blocks of the same area.
     */
    fun downscale(src: ByteArray, w: Int, h: Int, f: Int, out: ByteArray): IntArray {
        require(f >= 1)
        val sz = downscaledSize(w, h, f)
        val ow = sz[0]
        val oh = sz[1]
        require(out.size >= size(ow, oh)) { "output too small" }
        val n = f * f
        val half = n / 2
        for (y in 0 until oh) {
            for (x in 0 until ow) {
                var acc = 0
                for (dy in 0 until f) {
                    val row = minOf(h - 1, y * f + dy) * w
                    for (dx in 0 until f) acc += src[row + minOf(w - 1, x * f + dx)].toInt() and 0xFF
                }
                out[y * ow + x] = ((acc + half) / n).toByte()
            }
        }
        val scw = (w + 1) / 2
        val sch = (h + 1) / 2
        val ocw = (ow + 1) / 2
        val och = (oh + 1) / 2
        val sBase = w * h
        val oBase = ow * oh
        for (y in 0 until och) {
            for (x in 0 until ocw) {
                var av = 0
                var au = 0
                for (dy in 0 until f) {
                    val cy = minOf(sch - 1, y * f + dy)
                    for (dx in 0 until f) {
                        val cx = minOf(scw - 1, x * f + dx)
                        val i = sBase + 2 * (cy * scw + cx)
                        av += src[i].toInt() and 0xFF
                        au += src[i + 1].toInt() and 0xFF
                    }
                }
                val oi = oBase + 2 * (y * ocw + x)
                out[oi] = ((av + half) / n).toByte()
                out[oi + 1] = ((au + half) / n).toByte()
            }
        }
        return sz
    }

    /** Planes view of a tightly packed NV21 buffer. */
    fun planes(data: ByteArray, w: Int, h: Int): YuvPlanes = YuvPlanes.nv21(data, w, h)
}
