package app.kifive.capture.core.image

import app.kifive.capture.core.geometry.Affine2
import kotlin.math.floor

/**
 * Something the 2D pipeline can sample model inputs from (SPEC 4.7 step 5).
 * Implemented for YUV 4:2:0 planes ([YuvSource]) and for their heap copy ([YuvFrameSource]).
 */
interface ImageSource {
    val width: Int
    val height: Int

    /**
     * Sample an `outW x outH` 3-channel tensor through [inv] (output pixel -> source pixel)
     * into [out] as planar NCHW floats starting at [outOffset]: plane `c` holds
     * `(value_c - mean[c]) / std[c]`, channel order RGB if [rgb] else BGR. Source pixels outside
     * the image read as RGB grey [border].
     */
    fun sample(
        inv: Affine2, outW: Int, outH: Int, mean: DoubleArray, std: DoubleArray, rgb: Boolean,
        border: Double, out: FloatArray, outOffset: Int = 0,
    )

    /**
     * Copy the pixels into [dst], so they can be sampled after this source is gone (the
     * asynchronous detector samples its copy on another thread after the camera image closed).
     */
    fun copyTo(dst: YuvFrame)
}

/** [ImageSource] over YUV 4:2:0 planes, sampled with [AffineSampler.sampleYuv]. */
class YuvSource(val planes: YuvPlanes) : ImageSource {
    override val width: Int get() = planes.width
    override val height: Int get() = planes.height

    override fun sample(
        inv: Affine2, outW: Int, outH: Int, mean: DoubleArray, std: DoubleArray, rgb: Boolean,
        border: Double, out: FloatArray, outOffset: Int,
    ) = AffineSampler.sampleYuv(planes, inv, outW, outH, mean, std, rgb, border, out, outOffset)

    override fun copyTo(dst: YuvFrame) = dst.copyFrom(planes)
}

/**
 * Bilinear affine resampling of a YUV 4:2:0 frame into a normalised NCHW float tensor, exactly
 * like the hub's `kifive_hub.pose2d.sample_yuv_affine` (and therefore like
 * `cv2.warpAffine(INTER_LINEAR, BORDER_CONSTANT)` on the virtual RGB image):
 *
 * For output pixel `(u, v)`: `(xs, ys) = inv @ (u, v, 1)`, `x0 = floor(xs)`, `y0 = floor(ys)`,
 * `fx = xs - x0`, `fy = ys - y0`; taps `(x0,y0) w=(1-fx)(1-fy)`, `(x0+1,y0) w=fx(1-fy)`,
 * `(x0,y0+1) w=(1-fx)fy`, `(x0+1,y0+1) w=fx fy`. A tap inside the image contributes
 * `(Y, U-128, V-128)` with the chroma of its own 2x2 block (nearest chroma); a tap outside
 * contributes `(border, 0, 0)`. The weighted sums are converted once with BT.601 full range
 * (`R = Y + 1.402 V'`, `G = Y - 0.344136 U' - 0.714136 V'`, `B = Y + 1.772 U'`), clamped to
 * [0, 255] and normalised. Because the colour conversion is affine, this equals converting every
 * source pixel first.
 *
 * Everything is computed in double precision with the same operation order as the numpy
 * reference, so results agree with the golden tensor to float32 rounding.
 */
object AffineSampler {
    const val RV = 1.402
    const val GU = 0.344136
    const val GV = 0.714136
    const val BU = 1.772

    fun sampleYuv(
        src: YuvPlanes, inv: Affine2, outW: Int, outH: Int,
        mean: DoubleArray, std: DoubleArray, rgb: Boolean, border: Double,
        out: FloatArray, outOffset: Int = 0,
    ) {
        require(mean.size == 3 && std.size == 3) { "mean/std need 3 values" }
        val plane = outW * outH
        require(out.size >= outOffset + 3 * plane) { "output too small" }
        val w = src.width
        val h = src.height
        val yb = src.y
        val ub = src.u
        val vb = src.v
        val yrs = src.yRowStride
        val yps = src.yPixelStride
        val crs = src.uvRowStride
        val cps = src.uvPixelStride
        val m00 = inv.m00; val m01 = inv.m01; val m02 = inv.m02
        val m10 = inv.m10; val m11 = inv.m11; val m12 = inv.m12
        // output channel order: index 0..2 -> (R,G,B) if rgb else (B,G,R)
        val mean0 = mean[0]; val mean1 = mean[1]; val mean2 = mean[2]
        val std0 = std[0]; val std1 = std[1]; val std2 = std[2]
        val o0 = outOffset
        val o1 = outOffset + plane
        val o2 = outOffset + 2 * plane

        for (v in 0 until outH) {
            val vd = v.toDouble()
            var o = v * outW
            for (u in 0 until outW) {
                val ud = u.toDouble()
                val xs = m00 * ud + m01 * vd + m02
                val ys = m10 * ud + m11 * vd + m12
                val x0f = floor(xs)
                val y0f = floor(ys)
                val fx = xs - x0f
                val fy = ys - y0f
                val w00 = (1.0 - fx) * (1.0 - fy)
                val w10 = fx * (1.0 - fy)
                val w01 = (1.0 - fx) * fy
                val w11 = fx * fy
                var sy: Double
                var su: Double
                var sv: Double
                if (x0f >= 0.0 && y0f >= 0.0 && x0f + 1.0 < w && y0f + 1.0 < h) {
                    // fast path: all four taps inside
                    val x0 = x0f.toInt()
                    val y0 = y0f.toInt()
                    val x1 = x0 + 1
                    val y1 = y0 + 1
                    val r0 = y0 * yrs
                    val r1 = y1 * yrs
                    val cx0 = (x0 shr 1) * cps
                    val cx1 = (x1 shr 1) * cps
                    val cr0 = (y0 shr 1) * crs
                    val cr1 = (y1 shr 1) * crs
                    sy = w00 * (yb.get(r0 + x0 * yps).toInt() and 0xFF)
                    sy += w10 * (yb.get(r0 + x1 * yps).toInt() and 0xFF)
                    sy += w01 * (yb.get(r1 + x0 * yps).toInt() and 0xFF)
                    sy += w11 * (yb.get(r1 + x1 * yps).toInt() and 0xFF)
                    su = w00 * ((ub.get(cr0 + cx0).toInt() and 0xFF) - 128)
                    su += w10 * ((ub.get(cr0 + cx1).toInt() and 0xFF) - 128)
                    su += w01 * ((ub.get(cr1 + cx0).toInt() and 0xFF) - 128)
                    su += w11 * ((ub.get(cr1 + cx1).toInt() and 0xFF) - 128)
                    sv = w00 * ((vb.get(cr0 + cx0).toInt() and 0xFF) - 128)
                    sv += w10 * ((vb.get(cr0 + cx1).toInt() and 0xFF) - 128)
                    sv += w01 * ((vb.get(cr1 + cx0).toInt() and 0xFF) - 128)
                    sv += w11 * ((vb.get(cr1 + cx1).toInt() and 0xFF) - 128)
                } else {
                    sy = 0.0; su = 0.0; sv = 0.0
                    for (t in 0 until 4) {
                        val dx = t and 1
                        val dy = t shr 1
                        val wt = when (t) { 0 -> w00; 1 -> w10; 2 -> w01; else -> w11 }
                        val xf = x0f + dx
                        val yf = y0f + dy
                        if (xf >= 0.0 && yf >= 0.0 && xf < w && yf < h) {
                            val xi = xf.toInt()
                            val yi = yf.toInt()
                            val ci = (yi shr 1) * crs + (xi shr 1) * cps
                            val yy = (yb.get(yi * yrs + xi * yps).toInt() and 0xFF).toDouble()
                            val uu = ((ub.get(ci).toInt() and 0xFF) - 128).toDouble()
                            val vv = ((vb.get(ci).toInt() and 0xFF) - 128).toDouble()
                            if (t == 0) { sy = wt * yy; su = wt * uu; sv = wt * vv } else { sy += wt * yy; su += wt * uu; sv += wt * vv }
                        } else {
                            if (t == 0) { sy = wt * border; su = wt * 0.0; sv = wt * 0.0 } else { sy += wt * border; su += wt * 0.0; sv += wt * 0.0 }
                        }
                    }
                }
                var r = sy + RV * sv
                var g = sy - GU * su - GV * sv
                var b = sy + BU * su
                if (r < 0.0) r = 0.0 else if (r > 255.0) r = 255.0
                if (g < 0.0) g = 0.0 else if (g > 255.0) g = 255.0
                if (b < 0.0) b = 0.0 else if (b > 255.0) b = 255.0
                if (rgb) {
                    out[o0 + o] = ((r - mean0) / std0).toFloat()
                    out[o1 + o] = ((g - mean1) / std1).toFloat()
                    out[o2 + o] = ((b - mean2) / std2).toFloat()
                } else {
                    out[o0 + o] = ((b - mean0) / std0).toFloat()
                    out[o1 + o] = ((g - mean1) / std1).toFloat()
                    out[o2 + o] = ((r - mean2) / std2).toFloat()
                }
                o++
            }
        }
    }

    /**
     * [sampleYuv] on a heap copy of the frame: the same arithmetic in the same order (results
     * are bit-identical), but the taps are array reads instead of `ByteBuffer.get` calls, floor
     * is an integer truncation (exact for |x| < 1e9, `Math.floor` beyond), and output pixels whose
     * four taps all lie outside the image (the detector letterbox padding) skip the per-tap work.
     * This is the per-frame hot loop on the phone (pose crop every frame, detector letterbox).
     */
    fun sampleFrame(
        src: YuvFrame, inv: Affine2, outW: Int, outH: Int,
        mean: DoubleArray, std: DoubleArray, rgb: Boolean, border: Double,
        out: FloatArray, outOffset: Int = 0,
    ) {
        require(mean.size == 3 && std.size == 3) { "mean/std need 3 values" }
        require(!src.isEmpty) { "empty frame" }
        val plane = outW * outH
        require(out.size >= outOffset + 3 * plane) { "output too small" }
        val w = src.width
        val h = src.height
        val wd = w.toDouble()
        val hd = h.toDouble()
        val yb = src.y
        val ub = src.u
        val vb = src.v
        val yrs = src.yRowStride
        val yps = src.yPixelStride
        val crs = src.uvRowStride
        val cps = src.uvPixelStride
        val m00 = inv.m00; val m01 = inv.m01; val m02 = inv.m02
        val m10 = inv.m10; val m11 = inv.m11; val m12 = inv.m12
        val mean0 = mean[0]; val mean1 = mean[1]; val mean2 = mean[2]
        val std0 = std[0]; val std1 = std[1]; val std2 = std[2]
        // channel planes in output order: index 0..2 -> (R,G,B) if rgb else (B,G,R)
        val oR = if (rgb) outOffset else outOffset + 2 * plane
        val oG = outOffset + plane
        val oB = if (rgb) outOffset + 2 * plane else outOffset
        val meanR = if (rgb) mean0 else mean2
        val stdR = if (rgb) std0 else std2
        val meanB = if (rgb) mean2 else mean0
        val stdB = if (rgb) std2 else std0
        // a pixel with all taps outside and border 0 is exactly (0, 0, 0) in RGB (weights >= 0)
        val zeroR = ((0.0 - meanR) / stdR).toFloat()
        val zeroG = ((0.0 - mean1) / std1).toFloat()
        val zeroB = ((0.0 - meanB) / stdB).toFloat()
        val borderIsZero = border == 0.0 && 1.0 / border > 0.0 // +0.0 only

        for (v in 0 until outH) {
            val vd = v.toDouble()
            val ax = m01 * vd
            val ay = m11 * vd
            var o = v * outW
            var ud = 0.0
            for (u in 0 until outW) {
                // same evaluation order as sampleYuv: (m00*u + m01*v) + m02
                val xs = m00 * ud + ax + m02
                val ys = m10 * ud + ay + m12
                ud += 1.0
                val x0f = floorExact(xs)
                val y0f = floorExact(ys)
                val fx = xs - x0f
                val fy = ys - y0f
                val w00 = (1.0 - fx) * (1.0 - fy)
                val w10 = fx * (1.0 - fy)
                val w01 = (1.0 - fx) * fy
                val w11 = fx * fy
                var r: Double
                var g: Double
                var b: Double
                if (x0f >= 0.0 && y0f >= 0.0 && x0f + 1.0 < wd && y0f + 1.0 < hd) {
                    val x0 = x0f.toInt()
                    val y0 = y0f.toInt()
                    val x1 = x0 + 1
                    val y1 = y0 + 1
                    val r0 = y0 * yrs
                    val r1 = y1 * yrs
                    val cx0 = (x0 shr 1) * cps
                    val cx1 = (x1 shr 1) * cps
                    val cr0 = (y0 shr 1) * crs
                    val cr1 = (y1 shr 1) * crs
                    var sy = w00 * (yb[r0 + x0 * yps].toInt() and 0xFF)
                    sy += w10 * (yb[r0 + x1 * yps].toInt() and 0xFF)
                    sy += w01 * (yb[r1 + x0 * yps].toInt() and 0xFF)
                    sy += w11 * (yb[r1 + x1 * yps].toInt() and 0xFF)
                    var su = w00 * ((ub[cr0 + cx0].toInt() and 0xFF) - 128)
                    su += w10 * ((ub[cr0 + cx1].toInt() and 0xFF) - 128)
                    su += w01 * ((ub[cr1 + cx0].toInt() and 0xFF) - 128)
                    su += w11 * ((ub[cr1 + cx1].toInt() and 0xFF) - 128)
                    var sv = w00 * ((vb[cr0 + cx0].toInt() and 0xFF) - 128)
                    sv += w10 * ((vb[cr0 + cx1].toInt() and 0xFF) - 128)
                    sv += w01 * ((vb[cr1 + cx0].toInt() and 0xFF) - 128)
                    sv += w11 * ((vb[cr1 + cx1].toInt() and 0xFF) - 128)
                    r = sy + RV * sv
                    g = sy - GU * su - GV * sv
                    b = sy + BU * su
                } else if (x0f < -1.0 || y0f < -1.0 || x0f >= wd || y0f >= hd) {
                    // all four taps outside: (border, 0, 0) with the reference's summation order
                    if (borderIsZero) {
                        out[oR + o] = zeroR
                        out[oG + o] = zeroG
                        out[oB + o] = zeroB
                        o++
                        continue
                    }
                    var sy = w00 * border
                    sy += w10 * border
                    sy += w01 * border
                    sy += w11 * border
                    r = sy + RV * 0.0
                    g = sy - GU * 0.0 - GV * 0.0
                    b = sy + BU * 0.0
                } else {
                    var sy = 0.0
                    var su = 0.0
                    var sv = 0.0
                    for (t in 0 until 4) {
                        val wt = when (t) { 0 -> w00; 1 -> w10; 2 -> w01; else -> w11 }
                        val xf = x0f + (t and 1)
                        val yf = y0f + (t shr 1)
                        val yy: Double
                        val uu: Double
                        val vv: Double
                        if (xf >= 0.0 && yf >= 0.0 && xf < wd && yf < hd) {
                            val xi = xf.toInt()
                            val yi = yf.toInt()
                            val ci = (yi shr 1) * crs + (xi shr 1) * cps
                            yy = (yb[yi * yrs + xi * yps].toInt() and 0xFF).toDouble()
                            uu = ((ub[ci].toInt() and 0xFF) - 128).toDouble()
                            vv = ((vb[ci].toInt() and 0xFF) - 128).toDouble()
                        } else {
                            yy = border
                            uu = 0.0
                            vv = 0.0
                        }
                        if (t == 0) { sy = wt * yy; su = wt * uu; sv = wt * vv } else { sy += wt * yy; su += wt * uu; sv += wt * vv }
                    }
                    r = sy + RV * sv
                    g = sy - GU * su - GV * sv
                    b = sy + BU * su
                }
                if (r < 0.0) r = 0.0 else if (r > 255.0) r = 255.0
                if (g < 0.0) g = 0.0 else if (g > 255.0) g = 255.0
                if (b < 0.0) b = 0.0 else if (b > 255.0) b = 255.0
                out[oR + o] = ((r - meanR) / stdR).toFloat()
                out[oG + o] = ((g - mean1) / std1).toFloat()
                out[oB + o] = ((b - meanB) / stdB).toFloat()
                o++
            }
        }
    }

    /** `floor(x)` without a library call for |x| < 1e9 (exact there); NaN / huge values use [floor]. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun floorExact(x: Double): Double {
        if (x > -1e9 && x < 1e9) {
            val t = x.toInt()
            if (t == 0 && x == 0.0) return x // keep the sign of zero, as floor(-0.0) = -0.0
            return (if (x < t) t - 1 else t).toDouble()
        }
        return floor(x)
    }
}
