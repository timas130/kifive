package app.kifive.capture.core.image

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.layout.Layouts
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer

class ImageAndLayoutTest {
    private val w = 320
    private val h = 240
    private val i420 = TestFiles.bytes("pose2d/frame_320x240.i420")
    private val nv21 = TestFiles.bytes("pose2d/frame_320x240.nv21")

    @Test
    fun nv21FromPlanes() {
        val out = ByteArray(Nv21.size(w, h))
        Nv21.fromPlanes(YuvPlanes.i420(i420, w, h), out)
        assertArrayEquals(nv21, out)
        java.util.Arrays.fill(out, 0)
        Nv21.fromPlanes(YuvPlanes.nv21(nv21, w, h), out)
        assertArrayEquals(nv21, out)
        // strided Camera2-like planes (row padding, short last rows, direct buffers)
        val rs = 384
        val buf = ByteBuffer.allocateDirect(rs * h + rs * (h / 2))
        for (r in 0 until h) for (c in 0 until w) buf.put(r * rs + c, nv21[r * w + c])
        for (r in 0 until h / 2) for (c in 0 until w) buf.put(rs * h + r * rs + c, nv21[w * h + r * w + c])
        val y = YuvPlanes.slice(buf, 0, rs * (h - 1) + w)
        val cl = rs * (h / 2 - 1) + w - 1
        val p = YuvPlanes(w, h, y, rs, YuvPlanes.slice(buf, rs * h + 1, cl), YuvPlanes.slice(buf, rs * h, cl), rs, 2)
        java.util.Arrays.fill(out, 0)
        Nv21.fromPlanes(p, out)
        assertArrayEquals(nv21, out)
    }

    @Test
    fun nv21Downscale() {
        assertEquals(1, Nv21.downscaleFactor(640, 640))
        assertEquals(2, Nv21.downscaleFactor(1280, 640))
        assertEquals(3, Nv21.downscaleFactor(1920, 640))
        assertEquals(2, Nv21.downscaleFactor(1000, 640))
        assertArrayEquals(intArrayOf(640, 360), Nv21.downscaledSize(1280, 720, 2))
        assertArrayEquals(intArrayOf(332, 120), Nv21.downscaledSize(1000, 360, 3))
        // constant image stays constant; a 2x2 block average is exact
        val src = ByteArray(Nv21.size(8, 4))
        for (i in 0 until 32) src[i] = (if ((i % 8) % 2 == 0) 10 else 30).toByte()
        for (i in 32 until src.size) src[i] = (if (i % 2 == 0) 200 else 50).toByte()
        val out = ByteArray(Nv21.size(4, 2))
        val sz = Nv21.downscale(src, 8, 4, 2, out)
        assertArrayEquals(intArrayOf(4, 2), sz)
        for (i in 0 until 8) assertEquals(20, out[i].toInt() and 0xFF)
        for (i in 8 until out.size) assertEquals(if (i % 2 == 0) 200 else 50, out[i].toInt() and 0xFF)
        // the fixture frame: downscaled luma is the 2x2 mean
        val o2 = ByteArray(Nv21.size(160, 120))
        Nv21.downscale(nv21, w, h, 2, o2)
        val y00 = ((nv21[0].toInt() and 0xFF) + (nv21[1].toInt() and 0xFF) + (nv21[w].toInt() and 0xFF) + (nv21[w + 1].toInt() and 0xFF) + 2) / 4
        assertEquals(y00, o2[0].toInt() and 0xFF)
    }

    @Test
    fun samplerIdentityAndBorder() {
        // identity map reproduces the virtual RGB image; outside pixels read as the border grey
        val planes = YuvPlanes.i420(i420, w, h)
        val out = FloatArray(3 * 4 * 4)
        AffineSampler.sampleYuv(planes, Affine2(1.0, 0.0, 10.0, 0.0, 1.0, 20.0), 4, 4,
            doubleArrayOf(0.0, 0.0, 0.0), doubleArrayOf(1.0, 1.0, 1.0), true, 0.0, out)
        val yv = i420[20 * w + 10].toInt() and 0xFF
        val u = (i420[w * h + 10 * (w / 2) + 5].toInt() and 0xFF) - 128
        val v = (i420[w * h + (w / 2) * (h / 2) + 10 * (w / 2) + 5].toInt() and 0xFF) - 128
        assertEquals((yv + 1.402 * v).coerceIn(0.0, 255.0), out[0].toDouble(), 1e-4)
        assertEquals((yv - 0.344136 * u - 0.714136 * v).coerceIn(0.0, 255.0), out[16].toDouble(), 1e-4)
        assertEquals((yv + 1.772 * u).coerceIn(0.0, 255.0), out[32].toDouble(), 1e-4)
        val far = FloatArray(3 * 2 * 2)
        AffineSampler.sampleYuv(planes, Affine2(1.0, 0.0, -100.0, 0.0, 1.0, -100.0), 2, 2,
            doubleArrayOf(0.0, 0.0, 0.0), doubleArrayOf(1.0, 1.0, 1.0), false, 114.0, far)
        assertTrue(far.all { it == 114f })
        // half a pixel outside: blends with the border
        val edge = FloatArray(3)
        AffineSampler.sampleYuv(planes, Affine2(1.0, 0.0, -0.5, 0.0, 1.0, 0.0), 1, 1,
            doubleArrayOf(0.0, 0.0, 0.0), doubleArrayOf(1.0, 1.0, 1.0), true, 0.0, edge)
        val y0 = i420[0].toInt() and 0xFF
        val u0 = (i420[w * h].toInt() and 0xFF) - 128
        val v0 = (i420[w * h + (w / 2) * (h / 2)].toInt() and 0xFF) - 128
        assertEquals((0.5 * y0 + 1.402 * 0.5 * v0).coerceIn(0.0, 255.0), edge[0].toDouble(), 1e-4)
        assertEquals((0.5 * y0 + 1.772 * 0.5 * u0).coerceIn(0.0, 255.0), edge[2].toDouble(), 1e-4)
    }

    @Test
    fun layouts() {
        val c = Layouts.COCO_WHOLEBODY
        assertEquals(133, c.numKpts)
        assertEquals(61, c.flipPairs.size)
        assertEquals("right_heel", c.names[22])
        assertEquals("face_0", c.names[23]); assertEquals("face_67", c.names[90])
        assertEquals(91, c.idx("left_wrist_h")); assertEquals(112, c.idx("right_hand_0"))
        assertEquals(97, c.idx("left_index_pip")); assertEquals(132, c.idx("right_pinky_tip"))
        assertEquals(116, c.idx("right_thumb_tip")); assertEquals(23, c.idx("face-0"))
        assertEquals(91, c.idx("left_hand_root")); assertNull(c.idx("head"))
        assertEquals(23, c.bodyIndices.size)
        val perm = c.flipPerm
        for (i in perm.indices) assertEquals(i, perm[perm[i]])
        for (p in c.centerPoints) assertEquals(p, perm[p])
        assertEquals(133 - c.centerPoints.size, perm.indices.count { perm[it] != it })
        assertEquals(68, c.group("face").size)
        val hp = Layouts.HALPE26
        assertEquals(26, hp.numKpts); assertEquals(11, hp.flipPairs.size)
        assertEquals(18, hp.idx("neck")); assertEquals(25, hp.idx("right_heel"))
        for (l in Layouts.ALL.values) for ((a, b) in l.skeletonEdges) assertTrue(a in 0 until l.numKpts && b in 0 until l.numKpts)
        assertEquals(c, Layouts.get(1))
        // spot-check against the hub's table (kifive_hub/layouts.py)
        val hub = java.io.File(TestFiles.root, "../../hub/kifive_hub/layouts.py")
        if (hub.isFile) {
            val t = hub.readText()
            for (n in Layouts.COCO_BODY_NAMES + Layouts.COCO_FOOT_NAMES) assertTrue(t.contains("\"$n\""), n)
            assertTrue(t.contains("(17, 20), (18, 21), (19, 22)"))
            assertTrue(t.contains("COCO_WB_CENTER_POINTS: tuple[int, ...] = (0, 31, 50, 51, 52, 53, 56, 74, 80, 85, 89)"))
        }
    }
}
