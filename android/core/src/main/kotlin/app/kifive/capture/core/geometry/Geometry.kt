package app.kifive.capture.core.geometry

import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * A 2x3 affine map `[[m00, m01, m02], [m10, m11, m12]]` in double precision:
 * `x' = m00 x + m01 y + m02`, `y' = m10 x + m11 y + m12` (OpenCV `warpAffine` convention).
 *
 * Evaluation order matches numpy's `p @ M[:, :2].T + M[:, 2]` (`(m00 x + m01 y) + m02`) so the
 * results are bit-identical to the hub's Python reference.
 */
data class Affine2(
    val m00: Double, val m01: Double, val m02: Double,
    val m10: Double, val m11: Double, val m12: Double,
) {
    fun x(x: Double, y: Double): Double = m00 * x + m01 * y + m02
    fun y(x: Double, y: Double): Double = m10 * x + m11 * y + m12

    /** Map an (x, y) point. */
    fun apply(x: Double, y: Double): DoubleArray = doubleArrayOf(x(x, y), y(x, y))

    /** Inverse affine; throws if singular. */
    fun inverse(): Affine2 {
        val det = m00 * m11 - m01 * m10
        require(det != 0.0 && det.isFinite()) { "singular affine" }
        val i00 = m11 / det
        val i01 = -m01 / det
        val i10 = -m10 / det
        val i11 = m00 / det
        return Affine2(i00, i01, -(i00 * m02 + i01 * m12), i10, i11, -(i10 * m02 + i11 * m12))
    }

    /** `this ∘ other` (apply [other] first). */
    fun compose(other: Affine2): Affine2 = Affine2(
        m00 * other.m00 + m01 * other.m10, m00 * other.m01 + m01 * other.m11, m00 * other.m02 + m01 * other.m12 + m02,
        m10 * other.m00 + m11 * other.m10, m10 * other.m01 + m11 * other.m11, m10 * other.m02 + m11 * other.m12 + m12,
    )

    fun toArray(): DoubleArray = doubleArrayOf(m00, m01, m02, m10, m11, m12)

    companion object {
        val IDENTITY = Affine2(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        fun of(rows: Array<DoubleArray>): Affine2 =
            Affine2(rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2])
    }
}

/** Python-style float modulo for a positive divisor (result in [0, m]; zero is +0.0). */
internal fun pmod(a: Double, m: Double): Double {
    val r = a % m
    return when {
        r == 0.0 -> 0.0
        r < 0.0 -> r + m
        else -> r
    }
}

/**
 * Geometry of the phone's 2D pipeline (SPEC 4.7, protocol/testvectors/pose2d/README.md),
 * a line-by-line mirror of `kifive_hub.pose2d`. All of it in double precision.
 *
 * Upright rotation `theta` is the **clockwise** rotation (as seen on screen, y down) that makes
 * the person upright, i.e. the sense of `SENSOR_ORIENTATION`. In the upright frame the unit axes
 * in image coordinates are `e_x = (cos t, -sin t)` and `e_y = (sin t, cos t)`.
 */
object Geometry {

    /** `(cos, sin)` of an angle in degrees, exact (0 / +-1) for multiples of 90 degrees. */
    fun cosSinDeg(deg: Double): DoubleArray {
        val d = pmod(deg, 360.0)
        when (d) {
            0.0 -> return doubleArrayOf(1.0, 0.0)
            90.0 -> return doubleArrayOf(0.0, 1.0)
            180.0 -> return doubleArrayOf(-1.0, 0.0)
            270.0 -> return doubleArrayOf(0.0, -1.0)
        }
        val r = Math.toRadians(d)
        return doubleArrayOf(cos(r), sin(r))
    }

    /** Nearest multiple of 90 degrees in {0, 90, 180, 270} (used for the detector). */
    fun quantizeUpright(deg: Double): Int {
        val k = floor(deg / 90.0 + 0.5).toLong()
        return (Math.floorMod(k, 4L) * 90L).toInt()
    }

    /** Image-space unit vectors of the upright frame's +x (right) and +y (down) axes: `[ex_x, ex_y, ey_x, ey_y]`. */
    fun uprightAxes(deg: Double): DoubleArray {
        val cs = cosSinDeg(deg)
        val c = cs[0]
        val s = cs[1]
        return doubleArrayOf(c, -s, s, c)
    }

    /**
     * mmpose `get_warp_matrix(center, scale, rot, output_size=(outW, outH), inv)` in closed form:
     * `dst - c_out = k R(-rot) (src - center)`, `k = outW / scale_w`. A positive [rotDeg] turns
     * the crop content counter-clockwise on screen (the pipeline passes `rot = -theta`).
     * `inv = false`: image -> crop; `inv = true`: crop -> image.
     */
    fun warpMatrix(cx: Double, cy: Double, scaleW: Double, rotDeg: Double, outW: Int, outH: Int, inv: Boolean = false): Affine2 {
        val k = outW.toDouble() / scaleW
        val cs = cosSinDeg(rotDeg)
        val c = cs[0]
        val s = cs[1]
        val cxo = outW * 0.5
        val cyo = outH * 0.5
        if (!inv) {
            return Affine2(
                k * c, k * s, cxo - k * (c * cx + s * cy),
                -k * s, k * c, cyo - k * (-s * cx + c * cy),
            )
        }
        val ik = 1.0 / k
        return Affine2(
            c * ik, -s * ik, cx - ik * (c * cxo - s * cyo),
            s * ik, c * ik, cy - ik * (s * cxo + c * cyo),
        )
    }

    /**
     * mmpose TopDownGetBboxCenterScale + the aspect fix of TopDownAffine: the box size (upright
     * frame) times [padding], then the short side grown so that `w / h == inputW / inputH`.
     * Returns `[w, h]` (the centre is unchanged).
     */
    fun cropScale(boxW: Double, boxH: Double, padding: Double, inputW: Int, inputH: Int): DoubleArray {
        var w = boxW * padding
        var h = boxH * padding
        val aspect = inputW.toDouble() / inputH.toDouble()
        if (w > h * aspect) h = w / aspect else w = h * aspect
        return doubleArrayOf(w, h)
    }

    /** Intersection over union of axis-aligned boxes (x1, y1, x2, y2), continuous areas. */
    fun iou(a: DoubleArray, b: DoubleArray): Double {
        val ix = min(a[2], b[2]) - max(a[0], b[0])
        val iy = min(a[3], b[3]) - max(a[1], b[1])
        val inter = max(0.0, ix) * max(0.0, iy)
        val areaA = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        val areaB = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        val union = areaA + areaB - inter
        return if (union > 0) inter / union else 0.0
    }

    /**
     * Image pixel that becomes the top-left pixel of the image rotated clockwise by [thetaQ]
     * (a multiple of 90; equals `cv2.rotate`).
     */
    fun uprightOrigin(thetaQ: Int, imgW: Int, imgH: Int): DoubleArray = when (Math.floorMod(thetaQ, 360)) {
        0 -> doubleArrayOf(0.0, 0.0)
        90 -> doubleArrayOf(0.0, (imgH - 1).toDouble())
        180 -> doubleArrayOf((imgW - 1).toDouble(), (imgH - 1).toDouble())
        270 -> doubleArrayOf((imgW - 1).toDouble(), 0.0)
        else -> throw IllegalArgumentException("thetaQ must be a multiple of 90, got $thetaQ")
    }

    /** Result of [letterboxInverse]. */
    class Letterbox(
        /** detector-input pixel -> image pixel. */
        val inv: Affine2,
        /** Letterbox scale `s = min(detW / w', detH / h')`. */
        val scale: Double,
        /** Size `(w', h')` of the quarter-turn upright image. */
        val uprightW: Int,
        val uprightH: Int,
    )

    /**
     * Inverse map of the detector letterbox: the image rotated clockwise by [thetaQ] (size
     * `w' x h'`) is scaled by `s = min(detW/w', detH/h')` and placed top-left aligned; letterbox
     * pixel `(u, v)` shows image pixel `O + (u/s) e_x + (v/s) e_y`.
     */
    fun letterboxInverse(imgW: Int, imgH: Int, thetaQ: Int, detW: Int, detH: Int): Letterbox {
        val t = Math.floorMod(thetaQ, 360)
        val uw = if (t == 0 || t == 180) imgW else imgH
        val uh = if (t == 0 || t == 180) imgH else imgW
        val s = min(detW.toDouble() / uw, detH.toDouble() / uh)
        val ax = uprightAxes(t.toDouble())
        val o = uprightOrigin(t, imgW, imgH)
        val inv = Affine2(ax[0] / s, ax[2] / s, o[0], ax[1] / s, ax[3] / s, o[1])
        return Letterbox(inv, s, uw, uh)
    }
}

/**
 * A person box: a rectangle in the upright frame (rotated by [uprightDeg] in the image).
 * [cx]/[cy] are in image pixels; [w]/[h] are measured along the upright axes.
 */
data class PersonBox(
    val cx: Double,
    val cy: Double,
    val w: Double,
    val h: Double,
    val uprightDeg: Double = 0.0,
    val score: Double = 0.0,
    val source: Source = Source.NONE,
) {
    enum class Source(val label: String) {
        NONE(""), DETECTOR("detector"), TRACKER("tracker"), FULL("full"),

        /**
         * The last box held for a few frames after the tracker lost the person, while an
         * asynchronous detector run is pending ([app.kifive.capture.core.pose.PipelineConfig.holdBoxMs]).
         */
        HOLD("hold"),
    }

    /** 4 corners as `[x0, y0, x1, y1, x2, y2, x3, y3]`: upright top-left, top-right, bottom-right, bottom-left. */
    fun corners(): DoubleArray {
        val a = Geometry.uprightAxes(uprightDeg)
        val exx = a[0]; val exy = a[1]; val eyx = a[2]; val eyy = a[3]
        val hw = 0.5 * w
        val hh = 0.5 * h
        return doubleArrayOf(
            cx - hw * exx - hh * eyx, cy - hw * exy - hh * eyy,
            cx + hw * exx - hh * eyx, cy + hw * exy - hh * eyy,
            cx + hw * exx + hh * eyx, cy + hw * exy + hh * eyy,
            cx - hw * exx + hh * eyx, cy - hw * exy + hh * eyy,
        )
    }

    /** Axis-aligned image bounds (x1, y1, x2, y2) of the rectangle. */
    fun bounds(): DoubleArray {
        val p = corners()
        var x1 = p[0]; var x2 = p[0]; var y1 = p[1]; var y2 = p[1]
        for (i in 1 until 4) {
            x1 = min(x1, p[2 * i]); x2 = max(x2, p[2 * i])
            y1 = min(y1, p[2 * i + 1]); y2 = max(y2, p[2 * i + 1])
        }
        return doubleArrayOf(x1, y1, x2, y2)
    }

    companion object {
        /**
         * Upright-frame bounding rectangle of image points (`xs[i], ys[i]` for `i < n`), each
         * side pushed out by [expand] x the extent (the tracker uses 0.10).
         */
        fun fromPoints(
            xs: DoubleArray, ys: DoubleArray, n: Int, uprightDeg: Double,
            expand: Double = 0.0, score: Double = 0.0, source: Source = Source.NONE,
        ): PersonBox {
            require(n > 0) { "no points" }
            val ax = Geometry.uprightAxes(uprightDeg)
            val exx = ax[0]; val exy = ax[1]; val eyx = ax[2]; val eyy = ax[3]
            var a1 = Double.POSITIVE_INFINITY; var a2 = Double.NEGATIVE_INFINITY
            var b1 = Double.POSITIVE_INFINITY; var b2 = Double.NEGATIVE_INFINITY
            for (i in 0 until n) {
                val a = xs[i] * exx + ys[i] * exy
                val b = xs[i] * eyx + ys[i] * eyy
                if (a < a1) a1 = a
                if (a > a2) a2 = a
                if (b < b1) b1 = b
                if (b > b2) b2 = b
            }
            val w = a2 - a1
            val h = b2 - b1
            a1 -= expand * w; a2 += expand * w
            b1 -= expand * h; b2 += expand * h
            val ca = 0.5 * (a1 + a2)
            val cb = 0.5 * (b1 + b2)
            return PersonBox(
                cx = ca * exx + cb * eyx, cy = ca * exy + cb * eyy,
                w = a2 - a1, h = b2 - b1, uprightDeg = uprightDeg, score = score, source = source,
            )
        }
    }
}
