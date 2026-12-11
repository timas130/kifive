package app.kifive.capture.core.camera

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Random
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class CameraMathTest {

    @Test
    fun camera2IntrinsicsMatchAndroidModel() {
        // the example of docs/research/reference/camera2_k.py (4:3 sensor, 16:9 output -> letterbox)
        val intr = floatArrayOf(3050.0f, 3048.0f, 2010.3f, 1515.8f, 0.0f)
        val ld = floatArrayOf(0.08f, -0.21f, 0.11f, 0.0011f, -0.0007f)
        val crop = intArrayOf(0, 0, 4032, 3024)
        val cv = Camera2Intrinsics.toOpenCv(intr, ld, crop, 1280, 720)!!
        val zoom = 1280.0 / 4032
        val offY = (3024 - 4032 / (1280.0 / 720)) / 2 // 378
        assertEquals(378.0, offY, 1e-9)
        val k = cv.intrinsics
        assertEquals(intr[0] * zoom, k[0], 1e-9)
        assertEquals(intr[1] * zoom, k[1], 1e-9)
        assertEquals(intr[2] * zoom - 0.5, k[2], 1e-9)
        assertEquals((intr[3] - offY) * zoom - 0.5, k[3], 1e-9)
        assertArrayEquals(doubleArrayOf(ld[0].toDouble(), ld[1].toDouble(), ld[3].toDouble(), ld[4].toDouble(), ld[2].toDouble()), cv.distortion, 0.0)

        // project random points with the Android model (AOSP DistortionMapper + CTS undo_zoom)
        // and with the OpenCV model using the converted K/dist: identical
        val rng = Random(3)
        var maxErr = 0.0
        repeat(200) {
            val x = rng.nextDouble() * 2 - 1
            val y = rng.nextDouble() - 0.5
            val z = 2 + rng.nextDouble() * 2
            val xw = x / z
            val yw = y / z
            // Android: [k1,k2,k3,k4,k5]
            val r2 = xw * xw + yw * yw
            val f = 1 + ld[0] * r2 + ld[1] * r2 * r2 + ld[2] * r2 * r2 * r2
            val xc = xw * f + ld[3] * 2 * xw * yw + ld[4] * (r2 + 2 * xw * xw)
            val yc = yw * f + ld[4] * 2 * xw * yw + ld[3] * (r2 + 2 * yw * yw)
            val xs = intr[0] * xc + intr[4] * yc + intr[2]
            val ys = intr[1] * yc + intr[3]
            val uA = xs * zoom - 0.5
            val vA = (ys - offY) * zoom - 0.5
            // OpenCV: [k1,k2,p1,p2,k3]
            val d = cv.distortion!!
            val fr = 1 + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2
            val xd = xw * fr + 2 * d[2] * xw * yw + d[3] * (r2 + 2 * xw * xw)
            val yd = yw * fr + d[2] * (r2 + 2 * yw * yw) + 2 * d[3] * xw * yw
            val uO = k[0] * xd + k[4] * yd + k[2]
            val vO = k[1] * yd + k[3]
            maxErr = max(maxErr, max(abs(uA - uO), abs(vA - vO)))
        }
        assertTrue(maxErr < 1e-6, "max error $maxErr px")

        // pillarbox (output narrower than the crop) and invalid inputs
        val p = Camera2Intrinsics.toOpenCv(intr, null, intArrayOf(0, 0, 4000, 2000), 1000, 1000)!!
        assertEquals(1000.0 / 2000, p.intrinsics[0] / intr[0], 1e-9)
        assertEquals((intr[2] - 1000.0) * 0.5 - 0.5, p.intrinsics[2], 1e-6)
        assertNull(p.distortion)
        assertNull(Camera2Intrinsics.toOpenCv(FloatArray(5), null, crop, 1280, 720))
    }

    private val g = 9.81

    @Test
    fun deviceOrientationLikeOrientationEventListener() {
        assertEquals(0.0, Upright.deviceOrientationDeg(0.0, g, 0.0)!!, 1e-9)    // natural portrait
        assertEquals(90.0, Upright.deviceOrientationDeg(-g, 0.0, 0.0)!!, 1e-9)  // left side up
        assertEquals(180.0, Upright.deviceOrientationDeg(0.0, -g, 0.0)!!, 1e-9) // upside down
        assertEquals(270.0, Upright.deviceOrientationDeg(g, 0.0, 0.0)!!, 1e-9)  // right side up
        assertNull(Upright.deviceOrientationDeg(0.1, 0.2, g))                     // lying flat
        // 30 degrees tilt towards the left side: continuous
        assertEquals(30.0, Upright.deviceOrientationDeg(-g * sin(Math.toRadians(30.0)), g * cos(Math.toRadians(30.0)), 0.0)!!, 1e-9)
    }

    @Test
    fun uprightThetaBackAndFront() {
        // back camera, SENSOR_ORIENTATION 90, phone upright in portrait -> 90 (SPEC 4.7 step 2)
        assertEquals(90.0, Upright.theta(90, false, 0.0), 1e-9)
        assertEquals(180.0, Upright.theta(90, false, 90.0), 1e-9)
        assertEquals(0.0, Upright.theta(90, false, 270.0), 1e-9)
        assertEquals(270.0, Upright.theta(90, false, 180.0), 1e-9)
        // front camera: JPEG_ORIENTATION recipe (sensor - device)
        assertEquals(270.0, Upright.theta(270, true, 0.0), 1e-9)
        assertEquals(180.0, Upright.theta(270, true, 90.0), 1e-9)
        assertEquals(0, Upright.quantize90(359.0)); assertEquals(90, Upright.quantize90(134.9)); assertEquals(180, Upright.quantize90(135.0))
    }

    @Test
    fun estimatorQuantizedWithHysteresis() {
        val e = UprightEstimator(sensorOrientation = 90, alpha = 1.0)
        assertEquals(90.0, e.thetaDeg)
        fun tilt(deg: Double) = e.update(-g * sin(Math.toRadians(deg)), g * cos(Math.toRadians(deg)), 0.0)
        assertEquals(90.0, tilt(0.0))
        assertEquals(90.0, tilt(50.0))   // past 45 but inside the hysteresis band
        assertEquals(180.0, tilt(61.0))  // beyond 45 + 15
        assertEquals(180.0, tilt(35.0))  // 125 deg is within 45 + 15 of 180: stays
        assertEquals(90.0, tilt(20.0))
        assertEquals(90.0, e.update(0.0, 0.0, g)) // flat: keep
        e.mode = UprightEstimator.Mode.CONTINUOUS
        assertEquals(120.0, tilt(30.0), 1e-9)
        e.mode = UprightEstimator.Mode.FIXED
        e.fixedDeg = 270
        assertEquals(270.0, tilt(0.0))
        // low-pass: the first sample initialises the filter, later ones are smoothed
        val lp = UprightEstimator(90, alpha = 0.1)
        lp.update(0.0, g, 0.0)
        repeat(3) { lp.update(-g, 0.0, 0.0) }
        assertEquals(90.0, lp.thetaDeg) // not yet beyond 60 deg
        repeat(60) { lp.update(-g, 0.0, 0.0) }
        assertEquals(180.0, lp.thetaDeg)
    }

    @Test
    fun displayMapping() {
        // 1280x720 sensor image, rotated 90 deg clockwise into a 720x1280 portrait view
        val m = DisplayMapping(1280, 720, 90, 720.0, 1280.0)
        assertEquals(1.0, m.scale, 1e-12)
        assertArrayEquals(doubleArrayOf(720.0, 0.0), m.matrix.apply(0.0, 0.0), 1e-9)     // TL -> TR
        assertArrayEquals(doubleArrayOf(720.0, 1280.0), m.matrix.apply(1280.0, 0.0), 1e-9) // TR -> BR
        assertArrayEquals(doubleArrayOf(0.0, 0.0), m.matrix.apply(0.0, 720.0), 1e-9)      // BL -> TL
        assertArrayEquals(doubleArrayOf(719.5, 0.5), m.mapKeypoint(0.0, 0.0), 1e-9)       // pixel centre
        assertArrayEquals(doubleArrayOf(10.0, 20.0), m.matrix.apply(m.viewToImage(10.0, 20.0)[0], m.viewToImage(10.0, 20.0)[1]), 1e-9)
        // fit into a smaller view with letterboxing; 270 and 180
        val f = DisplayMapping(1280, 720, 0, 640.0, 640.0)
        assertEquals(0.5, f.scale, 1e-12)
        assertArrayEquals(doubleArrayOf(0.0, 140.0), f.matrix.apply(0.0, 0.0), 1e-9)
        val r270 = DisplayMapping(1280, 720, 270, 720.0, 1280.0)
        assertArrayEquals(doubleArrayOf(0.0, 1280.0), r270.matrix.apply(0.0, 0.0), 1e-9)
        val r180 = DisplayMapping(1280, 720, -180, 1280.0, 720.0)
        assertArrayEquals(doubleArrayOf(1280.0, 720.0), r180.matrix.apply(0.0, 0.0), 1e-9)
        val fill = DisplayMapping(1280, 720, 0, 640.0, 640.0, fill = true)
        assertEquals(640.0 / 720, fill.scale, 1e-12)
        assertNotNull(fill.matrix)
    }
}
