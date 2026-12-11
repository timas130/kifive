package app.kifive.capture.core.image

import java.nio.ByteBuffer

/**
 * A YUV 4:2:0 image described exactly like Android's `Image.getPlanes()` for
 * `ImageFormat.YUV_420_888`: three planes, each with its own buffer, row stride and pixel
 * stride. U and V share row/pixel strides; [uvPixelStride] is 1 for planar (I420-like) and 2
 * for semi-planar (NV12 / NV21-like) layouts, where the U and V buffers are usually two views of
 * one interleaved buffer offset by one byte. Rows may be padded (`rowStride > width`) and the
 * last chroma row may be one byte short, so code must only ever touch the bytes it needs.
 *
 * Index 0 of each buffer is the first byte of that plane; buffers are read with absolute
 * `get(index)` only (positions are never modified), so the same planes can be read from
 * several places.
 *
 * Chroma sample `(cx, cy)` covers luma pixels `(2cx..2cx+1, 2cy..2cy+1)`; the chroma planes are
 * `ceil(w/2) x ceil(h/2)`.
 */
class YuvPlanes(
    val width: Int,
    val height: Int,
    val y: ByteBuffer,
    val yRowStride: Int,
    val u: ByteBuffer,
    val v: ByteBuffer,
    val uvRowStride: Int,
    val uvPixelStride: Int,
    val yPixelStride: Int = 1,
) {
    init {
        require(width > 0 && height > 0) { "empty image" }
        require(yRowStride >= width * yPixelStride) { "bad Y row stride" }
        require(uvPixelStride >= 1 && uvRowStride >= ((width + 1) / 2 - 1) * uvPixelStride + 1) { "bad chroma strides" }
    }

    val chromaWidth: Int get() = (width + 1) / 2
    val chromaHeight: Int get() = (height + 1) / 2

    fun lumaAt(x: Int, y: Int): Int = this.y.get(y * yRowStride + x * yPixelStride).toInt() and 0xFF
    fun uAt(cx: Int, cy: Int): Int = u.get(cy * uvRowStride + cx * uvPixelStride).toInt() and 0xFF
    fun vAt(cx: Int, cy: Int): Int = v.get(cy * uvRowStride + cx * uvPixelStride).toInt() and 0xFF

    companion object {
        /** Planar I420 buffer: Y (w*h), U (cw*ch), V (cw*ch), tightly packed. */
        fun i420(data: ByteArray, w: Int, h: Int): YuvPlanes {
            val cw = (w + 1) / 2
            val ch = (h + 1) / 2
            require(data.size == w * h + 2 * cw * ch) { "I420 size mismatch" }
            val all = ByteBuffer.wrap(data)
            return YuvPlanes(
                w, h,
                slice(all, 0, w * h), w,
                slice(all, w * h, cw * ch), slice(all, w * h + cw * ch, cw * ch), cw, 1,
            )
        }

        /** NV21 buffer: Y (w*h), then interleaved V, U (V first). */
        fun nv21(data: ByteArray, w: Int, h: Int): YuvPlanes = semiPlanar(data, w, h, vFirst = true)

        /** NV12 buffer: Y (w*h), then interleaved U, V (U first). */
        fun nv12(data: ByteArray, w: Int, h: Int): YuvPlanes = semiPlanar(data, w, h, vFirst = false)

        private fun semiPlanar(data: ByteArray, w: Int, h: Int, vFirst: Boolean): YuvPlanes {
            val cw = (w + 1) / 2
            val ch = (h + 1) / 2
            require(data.size == w * h + 2 * cw * ch) { "NV21/NV12 size mismatch" }
            val all = ByteBuffer.wrap(data)
            val n = 2 * cw * ch - 1 // like Camera2: each chroma view is one byte short
            val first = slice(all, w * h, n)
            val second = slice(all, w * h + 1, n)
            return if (vFirst) {
                YuvPlanes(w, h, slice(all, 0, w * h), w, second, first, 2 * cw, 2)
            } else {
                YuvPlanes(w, h, slice(all, 0, w * h), w, first, second, 2 * cw, 2)
            }
        }

        /** A view of `len` bytes of [b] starting at [off] (index 0 = [off]). */
        fun slice(b: ByteBuffer, off: Int, len: Int): ByteBuffer {
            val d = b.duplicate()
            d.limit(off + len)
            d.position(off)
            return d.slice()
        }
    }
}
