package app.kifive.capture.core.image

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.at
import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.i
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer
import kotlin.random.Random

/**
 * [YuvFrame] copies and the array sampler [AffineSampler.sampleFrame], which must be
 * bit-identical to the reference [AffineSampler.sampleYuv] (itself pinned by the pose2d golden
 * fixtures) for every plane layout, transform and border.
 */
class YuvFrameTest {
    private val fx = TestFiles.json("pose2d/pose2d.json")
    private val w = fx.at("frame.width").i()
    private val h = fx.at("frame.height").i()
    private val i420 = TestFiles.bytes("pose2d/frame_320x240.i420")
    private val nv21 = TestFiles.bytes("pose2d/frame_320x240.nv21")

    /** Camera2-like NV21 in direct buffers: padded rows, V/U views one byte short, last luma row short. */
    private fun cameraNv21(rowStride: Int): YuvPlanes {
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val buf = ByteBuffer.allocateDirect(rowStride * h + rowStride * ch)
        for (r in 0 until h) for (c in 0 until w) buf.put(r * rowStride + c, nv21[r * w + c])
        for (r in 0 until ch) for (c in 0 until 2 * cw) buf.put(rowStride * h + r * rowStride + c, nv21[w * h + r * 2 * cw + c])
        val ySize = rowStride * h
        val cLen = rowStride * (ch - 1) + 2 * cw - 1
        val y = YuvPlanes.slice(buf, 0, ySize - (rowStride - w))
        val v = YuvPlanes.slice(buf, ySize, cLen)
        val u = YuvPlanes.slice(buf, ySize + 1, cLen)
        return YuvPlanes(w, h, y, rowStride, u, v, rowStride, 2)
    }

    /** Luma with pixel stride 2 (interleaved with junk) and planar chroma. */
    private fun lumaStride2(): YuvPlanes {
        val y2 = ByteArray(2 * w * h)
        for (k in 0 until w * h) { y2[2 * k] = i420[k]; y2[2 * k + 1] = 0x55 }
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val all = ByteBuffer.wrap(i420)
        return YuvPlanes(
            w, h, ByteBuffer.wrap(y2), 2 * w,
            YuvPlanes.slice(all, w * h, cw * ch), YuvPlanes.slice(all, w * h + cw * ch, cw * ch), cw, 1, 2,
        )
    }

    private fun layouts(): Map<String, YuvPlanes> = linkedMapOf(
        "I420" to YuvPlanes.i420(i420, w, h),
        "NV21" to YuvPlanes.nv21(nv21, w, h),
        "Camera2 NV21 rowStride 336 (direct)" to cameraNv21(336),
        "luma pixel stride 2" to lumaStride2(),
    )

    /** Crops, letterboxes, rotations, partly / fully outside the image, tiny and huge scales. */
    private fun transforms(): List<Pair<String, Affine2>> {
        val list = ArrayList<Pair<String, Affine2>>()
        for (rot in listOf(0.0, 90.0, 180.0, 270.0, 30.0, -17.5)) {
            for ((cx, cy, s) in listOf(Triple(160.0, 120.0, 150.0), Triple(10.0, 230.0, 90.0), Triple(-80.0, 50.0, 60.0), Triple(160.0, 120.0, 900.0))) {
                list += "rot $rot c ($cx,$cy) s $s" to Geometry.warpMatrix(cx, cy, s, rot, 48, 64, inv = true)
            }
        }
        for (t in listOf(0, 90, 180, 270)) list += "letterbox $t" to Geometry.letterboxInverse(w, h, t, 96, 96).inv
        val rnd = Random(7)
        repeat(20) { k ->
            list += "random $k" to Affine2(
                rnd.nextDouble(-3.0, 3.0), rnd.nextDouble(-3.0, 3.0), rnd.nextDouble(-100.0, 400.0),
                rnd.nextDouble(-3.0, 3.0), rnd.nextDouble(-3.0, 3.0), rnd.nextDouble(-100.0, 300.0),
            )
        }
        list += "exact integer grid" to Affine2(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        list += "negative zero offsets" to Affine2(1.0, 0.0, -0.0, 0.0, 1.0, -0.0)
        return list
    }

    @Test
    fun sampleFrameIsBitIdenticalToReference() {
        val mean = doubleArrayOf(123.675, 116.28, 103.53)
        val std = doubleArrayOf(58.395, 57.12, 57.375)
        val zero = doubleArrayOf(0.0, 0.0, 0.0)
        val one = doubleArrayOf(1.0, 1.0, 1.0)
        val ow = 48
        val oh = 64
        var compared = 0
        for ((lname, planes) in layouts()) {
            val frame = YuvFrame().apply { copyFrom(planes) }
            for ((tname, inv) in transforms()) {
                for ((norm, border, rgb) in listOf(Triple(true, 0.0, true), Triple(false, 114.0, false), Triple(true, 37.5, false))) {
                    val m = if (norm) mean else zero
                    val s = if (norm) std else one
                    val ref = FloatArray(3 * ow * oh + 5) { -9f }
                    val got = FloatArray(3 * ow * oh + 5) { -9f }
                    AffineSampler.sampleYuv(planes, inv, ow, oh, m, s, rgb, border, ref, 5)
                    AffineSampler.sampleFrame(frame, inv, ow, oh, m, s, rgb, border, got, 5)
                    for (k in ref.indices) {
                        if (ref[k].toRawBits() != got[k].toRawBits()) {
                            throw AssertionError("$lname / $tname / border $border rgb $rgb: index $k ref ${ref[k]} got ${got[k]}")
                        }
                    }
                    compared++
                }
            }
        }
        assertEquals(4 * transforms().size * 3, compared)
    }

    @Test
    fun frameSourceMatchesPlanesSourceOnFixtureCrop() {
        // the golden pose input through both sources (the fixture test pins the planes source)
        val planes = YuvPlanes.i420(i420, w, h)
        val frame = YuvFrame().apply { copyFrom(planes) }
        val inv = Geometry.warpMatrix(150.0, 120.0, 200.0, -90.0, 192, 256, inv = true)
        val a = FloatArray(3 * 192 * 256)
        val b = FloatArray(3 * 192 * 256)
        YuvSource(planes).sample(inv, 192, 256, doubleArrayOf(123.675, 116.28, 103.53), doubleArrayOf(58.395, 57.12, 57.375), true, 0.0, a, 0)
        YuvFrameSource(frame).sample(inv, 192, 256, doubleArrayOf(123.675, 116.28, 103.53), doubleArrayOf(58.395, 57.12, 57.375), true, 0.0, b, 0)
        assertArrayEquals(a, b)
    }

    @Test
    fun copiesKeepLayoutAndReuseBuffers() {
        val cam = cameraNv21(336)
        val f = YuvFrame()
        assertTrue(f.isEmpty)
        f.copyFrom(cam)
        assertEquals(w, f.width)
        assertEquals(h, f.height)
        assertEquals(cam.y.limit(), f.yLen)
        assertEquals(cam.u.limit(), f.uLen)
        assertEquals(336, f.yRowStride)
        assertEquals(2, f.uvPixelStride)
        for ((x, y) in listOf(0 to 0, 319 to 239, 17 to 101, 200 to 3)) {
            assertEquals(cam.lumaAt(x, y), f.lumaAt(x, y))
            assertEquals(cam.uAt(x / 2, y / 2), f.uAt(x / 2, y / 2))
            assertEquals(cam.vAt(x / 2, y / 2), f.vAt(x / 2, y / 2))
        }
        // the source buffers' positions are untouched (other readers use absolute indices too)
        assertEquals(0, cam.y.position())
        // reused allocation: a second copy of the same size allocates nothing new
        val y0 = f.y
        f.copyFrom(YuvPlanes.nv21(nv21, w, h))
        assertTrue(y0 === f.y)
        // frame -> frame copy and the planes view
        val g = YuvFrame().apply { copyFrom(f) }
        val n1 = ByteArray(Nv21.size(w, h))
        val n2 = ByteArray(Nv21.size(w, h))
        Nv21.fromPlanes(g.planes(), n1)
        Nv21.fromFrame(g, n2)
        assertArrayEquals(nv21, n1)
        assertArrayEquals(nv21, n2)
    }

    @Test
    fun nv21FromFrameMatchesFromPlanesForAllLayouts() {
        for ((name, planes) in layouts()) {
            val a = ByteArray(Nv21.size(w, h))
            val b = ByteArray(Nv21.size(w, h))
            Nv21.fromPlanes(planes, a)
            Nv21.fromFrame(YuvFrame().apply { copyFrom(planes) }, b)
            assertArrayEquals(a, b, name)
        }
    }
}
