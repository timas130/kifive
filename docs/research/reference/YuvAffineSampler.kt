import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.File
import kotlin.math.floor

/**
 * Sample an outW x outH RGB crop from a YUV_420_888 frame through an affine map and write it
 * as planar float CHW (plane 0 = R, 1 = G, 2 = B), normalised (v - mean[c]) / std[c].
 *
 * inv = dst->src affine (OpenCV pixel-centre convention), 6 floats [m00 m01 m02 m10 m11 m12]:
 *     xs = m00*xd + m01*yd + m02 ;  ys = m10*xd + m11*yd + m12
 * i.e. the INVERSE of the matrix you would pass to cv2.warpAffine (cv2.invertAffineTransform).
 * Luma: bilinear. Chroma: nearest 2x2 block (same as OpenCV cvtColor NV21/I420).
 * Works for both I420-like (uvPixelStride==1) and NV12/NV21-like (uvPixelStride==2) layouts because
 * it only uses each plane's own rowStride/pixelStride (never assumes U/V interleaving order).
 * Buffers are read with absolute get(index) so their position is not modified.
 */
object YuvAffineSampler {
    fun sample(
        yBuf: ByteBuffer, yRowStride: Int,
        uBuf: ByteBuffer, vBuf: ByteBuffer, uvRowStride: Int, uvPixelStride: Int,
        srcW: Int, srcH: Int,
        inv: FloatArray, outW: Int, outH: Int, out: FloatArray,
        mean: FloatArray, std: FloatArray, fullRange: Boolean = true, pad: Float = 0f
    ) {
        val plane = outW * outH
        val isR = 1f / std[0]; val isG = 1f / std[1]; val isB = 1f / std[2]
        val maxX = srcW - 1; val maxY = srcH - 1
        val cMaxX = (srcW - 1) shr 1; val cMaxY = (srcH - 1) shr 1
        var o = 0
        for (yd in 0 until outH) {
            // incremental affine: x/y advance by (m00, m10) per output pixel
            var xs = inv[1] * yd + inv[2]
            var ys = inv[4] * yd + inv[5]
            for (xd in 0 until outW) {
                var r: Float; var g: Float; var b: Float
                if (xs < -0.5f || ys < -0.5f || xs > maxX + 0.5f || ys > maxY + 0.5f) {
                    r = pad; g = pad; b = pad
                } else {
                    // ---- luma, bilinear (clamped at borders) ----
                    val fx = floor(xs); val fy = floor(ys)
                    val ax = xs - fx; val ay = ys - fy
                    var x0 = fx.toInt(); var y0 = fy.toInt()
                    var x1 = x0 + 1; var y1 = y0 + 1
                    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0
                    if (x1 > maxX) x1 = maxX; if (y1 > maxY) y1 = maxY
                    if (x0 > maxX) x0 = maxX; if (y0 > maxY) y0 = maxY
                    val r0 = y0 * yRowStride; val r1 = y1 * yRowStride
                    val p00 = yBuf.get(r0 + x0).toInt() and 0xFF
                    val p01 = yBuf.get(r0 + x1).toInt() and 0xFF
                    val p10 = yBuf.get(r1 + x0).toInt() and 0xFF
                    val p11 = yBuf.get(r1 + x1).toInt() and 0xFF
                    val top = p00 + (p01 - p00) * ax
                    val bot = p10 + (p11 - p10) * ax
                    var yy = top + (bot - top) * ay
                    // ---- chroma, nearest 2x2 block ----
                    var xi = (xs + 0.5f).toInt(); var yi = (ys + 0.5f).toInt()
                    if (xi > maxX) xi = maxX; if (yi > maxY) yi = maxY
                    var cx = xi shr 1; var cy = yi shr 1
                    if (cx > cMaxX) cx = cMaxX; if (cy > cMaxY) cy = cMaxY
                    val ci = cy * uvRowStride + cx * uvPixelStride
                    val u = (uBuf.get(ci).toInt() and 0xFF) - 128f
                    val v = (vBuf.get(ci).toInt() and 0xFF) - 128f
                    if (fullRange) {            // BT.601 full range (JFIF)
                        r = yy + 1.402f * v
                        g = yy - 0.344136f * u - 0.714136f * v
                        b = yy + 1.772f * u
                    } else {                    // BT.601 limited (video) range, same as OpenCV cvtColor YUV2RGB_NV21
                        yy = 1.164f * (yy - 16f)
                        r = yy + 1.596f * v
                        g = yy - 0.391f * u - 0.813f * v
                        b = yy + 2.018f * u
                    }
                    r = if (r < 0f) 0f else if (r > 255f) 255f else r
                    g = if (g < 0f) 0f else if (g > 255f) 255f else g
                    b = if (b < 0f) 0f else if (b > 255f) 255f else b
                }
                out[o] = (r - mean[0]) * isR
                out[plane + o] = (g - mean[1]) * isG
                out[2 * plane + o] = (b - mean[2]) * isB
                o++
                xs += inv[0]; ys += inv[3]
            }
        }
    }
}

/** Test harness: args = nv21_padded.bin W H rowStride inv(6 floats) outW outH fullRange out.bin */
fun main(args: Array<String>) {
    val raw = File(args[0]).readBytes()
    val w = args[1].toInt(); val h = args[2].toInt(); val rs = args[3].toInt()
    val inv = FloatArray(6) { args[4 + it].toFloat() }
    val ow = args[10].toInt(); val oh = args[11].toInt(); val full = args[12].toBoolean()
    // emulate android Image planes for an NV21 buffer (Y rows, then interleaved V U rows), row padding rs
    val all = ByteBuffer.allocateDirect(raw.size).put(raw); all.rewind()
    val ySize = rs * h
    val yBuf = all.duplicate().also { it.position(0); it.limit(ySize) }.slice()
    // V plane starts at the first chroma byte, U plane one byte later; both pixelStride 2.
    // Like real devices, the last plane is 1 byte short: limit = rs*(h/2-1) + w - 1
    val cLen = rs * (h / 2 - 1) + w - 1
    val vBuf = all.duplicate().also { it.position(ySize); it.limit(ySize + cLen) }.slice()
    val uBuf = all.duplicate().also { it.position(ySize + 1); it.limit(ySize + 1 + cLen) }.slice()
    val out = FloatArray(3 * ow * oh)
    val mean = floatArrayOf(0f, 0f, 0f); val std = floatArrayOf(1f, 1f, 1f)
    val t0 = System.nanoTime()
    var reps = 0
    while (System.nanoTime() - t0 < 1_000_000_000L) {
        YuvAffineSampler.sample(yBuf, rs, uBuf, vBuf, rs, 2, w, h, inv, ow, oh, out, mean, std, full); reps++
    }
    System.err.println("sample() avg %.3f ms over %d reps (JVM desktop)".format((System.nanoTime() - t0) / 1e6 / reps, reps))
    val bb = ByteBuffer.allocate(out.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    for (f in out) bb.putFloat(f)
    File(args[13]).writeBytes(bb.array())
}
