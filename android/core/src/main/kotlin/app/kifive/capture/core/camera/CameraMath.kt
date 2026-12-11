package app.kifive.capture.core.camera

import app.kifive.capture.core.geometry.Affine2
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Camera2 `LENS_INTRINSIC_CALIBRATION` / `LENS_DISTORTION` -> OpenCV K and distCoeffs for an
 * `outW x outH` ImageReader buffer (docs/research/calib-camera2.md B6, numerically checked
 * there against the Android distortion model mapped through CTS ITS `undo_zoom`).
 *
 * * Intrinsics are in pre-correction active-array pixels with the pixel centre at +0.5
 *   (OpenCV: 0), hence the `- 0.5` after scaling.
 * * Each output stream takes the crop region and crops it further, centred, to its own aspect
 *   ratio (letterbox if the output is wider, pillarbox if narrower), then scales.
 * * `LENS_DISTORTION` is `[k1, k2, k3, p1, p2]`; OpenCV wants `[k1, k2, p1, p2, k3]` =
 *   `[d0, d1, d3, d4, d2]`. Distortion is in normalised coordinates, so it does not change with
 *   scale or crop.
 *
 * Use as a hint only (initial guess / sanity check for the hub's ChArUco calibration).
 */
object Camera2Intrinsics {
    class OpenCv(
        /** `[fx, fy, cx, cy, s]` (the HELLO `intrinsics_hint` order). */
        val intrinsics: DoubleArray,
        /** `[k1, k2, p1, p2, k3]` or null. */
        val distortion: DoubleArray?,
    )

    /**
     * @param intr `[fx, fy, cx, cy, s]` from `LENS_INTRINSIC_CALIBRATION`
     * @param lensDistortion `[k1, k2, k3, p1, p2]` from `LENS_DISTORTION`, or null
     * @param crop `(left, top, right, bottom)` = `SCALER_CROP_REGION` in pre-correction coordinates
     *   (distortion correction OFF); `(0, 0, preCorrW, preCorrH)` without zoom
     */
    /**
     * The part of the crop region an `outW x outH` stream shows: the crop cropped further,
     * centred, to the output's aspect ratio. [left]/[top]/[width]/[height] are in crop-region
     * (active-array) pixels; output pixel = (array - (left, top)) * [scale].
     */
    class StreamRect(val left: Double, val top: Double, val width: Double, val height: Double, val scale: Double)

    /** [StreamRect] of an `outW x outH` stream in `crop = (left, top, right, bottom)`, or null if degenerate. */
    fun streamRect(crop: IntArray, outW: Int, outH: Int): StreamRect? {
        if (crop.size < 4 || outW <= 0 || outH <= 0) return null
        val l = crop[0].toDouble()
        val t = crop[1].toDouble()
        val cw = (crop[2] - crop[0]).toDouble()
        val ch = (crop[3] - crop[1]).toDouble()
        if (cw <= 0 || ch <= 0) return null
        val outAspect = outW.toDouble() / outH
        return if (outAspect > cw / ch) { // output wider than crop -> letterbox: full crop width
            StreamRect(l, t + (ch - cw / outAspect) / 2, cw, cw / outAspect, outW / cw)
        } else { // output narrower -> pillarbox: full crop height
            StreamRect(l + (cw - ch * outAspect) / 2, t, ch * outAspect, ch, outH / ch)
        }
    }

    fun toOpenCv(intr: FloatArray, lensDistortion: FloatArray?, crop: IntArray, outW: Int, outH: Int): OpenCv? {
        if (intr.size < 5) return null
        if (intr.all { it == 0f }) return null // reported but not calibrated
        val r = streamRect(crop, outW, outH) ?: return null
        val fx = intr[0].toDouble()
        val fy = intr[1].toDouble()
        val cx = intr[2].toDouble()
        val cy = intr[3].toDouble()
        val s = intr[4].toDouble()
        val scale = r.scale
        val k = doubleArrayOf(fx * scale, fy * scale, (cx - r.left) * scale - 0.5, (cy - r.top) * scale - 0.5, s * scale)
        val d = lensDistortion?.takeIf { it.size >= 5 }?.let {
            doubleArrayOf(it[0].toDouble(), it[1].toDouble(), it[3].toDouble(), it[4].toDouble(), it[2].toDouble())
        }
        return OpenCv(k, d)
    }

    /**
     * Tap-to-focus metering rectangle `[x, y, w, h]` in crop-region (active-array) pixels for a
     * point at normalised raw-image coordinates ([nx], [ny]) of an `outW x outH` stream: the
     * point is mapped through the stream's [streamRect] (16:9 streams show only the middle 75 %
     * of a 4:3 sensor's rows), the box is a square of [sizeFrac] x the shorter visible side,
     * clamped to the visible part. Null if the geometry is degenerate.
     */
    fun focusRegion(crop: IntArray, outW: Int, outH: Int, nx: Double, ny: Double, sizeFrac: Double = 0.16): IntArray? {
        val r = streamRect(crop, outW, outH) ?: return null
        val x0 = ceil(r.left).toInt()
        val y0 = ceil(r.top).toInt()
        val x1 = floor(r.left + r.width).toInt()
        val y1 = floor(r.top + r.height).toInt()
        if (x1 <= x0 || y1 <= y0) return null
        val cx = r.left + nx.coerceIn(0.0, 1.0) * r.width
        val cy = r.top + ny.coerceIn(0.0, 1.0) * r.height
        val size = floor(min(r.width, r.height) * sizeFrac + 0.5).toInt().coerceIn(1, min(x1 - x0, y1 - y0))
        val left = floor(cx - size / 2.0 + 0.5).toInt().coerceIn(x0, x1 - size)
        val top = floor(cy - size / 2.0 + 0.5).toInt().coerceIn(y0, y1 - size)
        return intArrayOf(left, top, size, size)
    }
}

/**
 * Upright rotation `theta` from gravity (SPEC 4.7 step 2): the clockwise rotation (screen
 * sense, same as `SENSOR_ORIENTATION`) that makes the world's up direction point to the top
 * of the rotated camera image.
 *
 * Device orientation `phi` follows `OrientationEventListener`: 0 when the device is in its
 * natural orientation, 90 when its left side is at the top, 180 upside down, 270 right side up;
 * from the accelerometer / gravity vector `(ax, ay, az)` (device axes: x right, y up, z out of
 * the screen; at rest the sensor reads the reaction to gravity, i.e. it points up):
 * `phi = 90 - atan2(ay, -ax)` (degrees). This is the gravity direction projected into the
 * screen plane, which the camera image plane is parallel to. Then, exactly like Android's
 * `CaptureRequest.JPEG_ORIENTATION` recipe: `theta = SENSOR_ORIENTATION + phi` for back
 * cameras and `SENSOR_ORIENTATION - phi` for front cameras (whose image is mirrored). A back
 * camera with orientation 90 on an upright portrait phone gives `theta = 90`.
 */
object Upright {
    /**
     * Continuous device orientation in [0, 360), or null when the screen faces (almost)
     * straight up or down (tilt from flat < ~26.6 degrees, `4 (ax² + ay²) < az²`), where the
     * projection is meaningless.
     */
    fun deviceOrientationDeg(ax: Double, ay: Double, az: Double): Double? {
        val mag = ax * ax + ay * ay
        if (!(mag * 4.0 >= az * az) || mag < 1e-6) return null
        val angle = Math.toDegrees(atan2(ay, -ax))
        return norm360(90.0 - angle)
    }

    /** `theta` for a device orientation [phiDeg] (see class doc). */
    fun theta(sensorOrientation: Int, facingFront: Boolean, phiDeg: Double): Double =
        norm360(if (facingFront) sensorOrientation - phiDeg else sensorOrientation + phiDeg)

    fun norm360(d: Double): Double {
        var r = d % 360.0
        if (r < 0) r += 360.0
        if (r >= 360.0) r -= 360.0
        return r
    }

    /** Nearest multiple of 90 in {0, 90, 180, 270}. */
    fun quantize90(d: Double): Int = ((floor(norm360(d) / 90.0 + 0.5).toInt()) % 4) * 90

    /** Smallest absolute angular difference in degrees. */
    fun angDiff(a: Double, b: Double): Double {
        val d = abs(norm360(a) - norm360(b))
        return min(d, 360.0 - d)
    }
}

/**
 * Stateful upright-rotation estimator fed with accelerometer / gravity samples.
 *
 * * [Mode.QUANTIZED] (default): theta is a multiple of 90 with hysteresis: it only changes when
 *   the continuous angle is more than `45 + hysteresisDeg` away from the current value, so a
 *   phone mounted near 45 degrees does not flicker between crops.
 * * [Mode.CONTINUOUS]: the low-pass filtered continuous angle.
 * * [Mode.FIXED]: always [fixedDeg] (manual override 0/90/180/270).
 *
 * When the phone lies flat the last value is kept (initially `SENSOR_ORIENTATION`, i.e. the
 * natural orientation).
 */
class UprightEstimator(
    var sensorOrientation: Int,
    var facingFront: Boolean = false,
    var mode: Mode = Mode.QUANTIZED,
    var fixedDeg: Int = 0,
    private val hysteresisDeg: Double = 15.0,
    /** Low-pass factor per sample for the gravity vector (1 = no filtering). */
    private val alpha: Double = 0.2,
) {
    enum class Mode { QUANTIZED, CONTINUOUS, FIXED }

    private var gx = 0.0
    private var gy = 0.0
    private var gz = 0.0
    private var hasG = false
    private var quantized: Int = Upright.quantize90(sensorOrientation.toDouble())
    private var continuous: Double = Upright.norm360(sensorOrientation.toDouble())

    /** Current theta in degrees [0, 360). */
    val thetaDeg: Double
        get() = when (mode) {
            Mode.FIXED -> Upright.norm360(fixedDeg.toDouble())
            Mode.CONTINUOUS -> continuous
            Mode.QUANTIZED -> quantized.toDouble()
        }

    /** Feed one gravity sample (m/s², device axes); returns the current theta. */
    fun update(ax: Double, ay: Double, az: Double): Double {
        if (!hasG) {
            gx = ax; gy = ay; gz = az; hasG = true
        } else {
            gx += alpha * (ax - gx); gy += alpha * (ay - gy); gz += alpha * (az - gz)
        }
        val n = sqrt(gx * gx + gy * gy + gz * gz)
        if (n < 1e-3) return thetaDeg
        val phi = Upright.deviceOrientationDeg(gx, gy, gz) ?: return thetaDeg
        val t = Upright.theta(sensorOrientation, facingFront, phi)
        continuous = t
        if (Upright.angDiff(t, quantized.toDouble()) > 45.0 + hysteresisDeg) quantized = Upright.quantize90(t)
        return thetaDeg
    }

    /** Reset the filter (e.g. after a camera switch). */
    fun reset() {
        hasG = false
        quantized = Upright.quantize90(sensorOrientation.toDouble())
        continuous = Upright.norm360(sensorOrientation.toDouble())
    }
}

/**
 * Mapping from raw image coordinates (sensor orientation, as the ImageReader delivers them and
 * as keypoints are expressed) to an on-screen view: rotate the image clockwise by
 * [rotationDeg] (a multiple of 90; `SENSOR_ORIENTATION - displayRotation` for a back camera),
 * then scale uniformly and centre it in a `viewW x viewH` view ([fill] = crop to fill, else fit).
 * Works in continuous coordinates (image edges at 0 and w); a keypoint at pixel-centre
 * coordinate `x` (OpenCV convention) is at continuous `x + 0.5`.
 */
class DisplayMapping(
    val imageW: Int,
    val imageH: Int,
    rotationDeg: Int,
    val viewW: Double,
    val viewH: Double,
    val fill: Boolean = false,
) {
    val rotationDeg: Int = Math.floorMod(rotationDeg, 360).also {
        require(it % 90 == 0) { "rotation must be a multiple of 90" }
    }

    /** Size of the rotated image. */
    val rotatedW: Int = if (this.rotationDeg % 180 == 0) imageW else imageH
    val rotatedH: Int = if (this.rotationDeg % 180 == 0) imageH else imageW

    val scale: Double = run {
        val sx = viewW / rotatedW
        val sy = viewH / rotatedH
        if (fill) maxOf(sx, sy) else minOf(sx, sy)
    }

    /** Continuous raw-image coordinates -> view coordinates. */
    val matrix: Affine2 = run {
        val w = imageW.toDouble()
        val h = imageH.toDouble()
        // clockwise rotation of the image content (y down), continuous coordinates
        val rot = when (this.rotationDeg) {
            0 -> Affine2(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            90 -> Affine2(0.0, -1.0, h, 1.0, 0.0, 0.0)          // (x, y) -> (h - y, x)
            180 -> Affine2(-1.0, 0.0, w, 0.0, -1.0, h)          // (x, y) -> (w - x, h - y)
            else -> Affine2(0.0, 1.0, 0.0, -1.0, 0.0, w)        // (x, y) -> (y, w - x)
        }
        val ox = (viewW - rotatedW * scale) / 2
        val oy = (viewH - rotatedH * scale) / 2
        Affine2(scale, 0.0, ox, 0.0, scale, oy).compose(rot)
    }

    /** Map a keypoint in pixel-centre coordinates to the view. */
    fun mapKeypoint(x: Double, y: Double): DoubleArray = matrix.apply(x + 0.5, y + 0.5)

    /** Inverse: view coordinates -> continuous raw-image coordinates. */
    fun viewToImage(vx: Double, vy: Double): DoubleArray = matrix.inverse().apply(vx, vy)
}
