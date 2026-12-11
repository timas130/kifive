package app.kifive.capture.core.pose

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.at
import app.kifive.capture.core.d
import app.kifive.capture.core.dArr
import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox
import app.kifive.capture.core.i
import app.kifive.capture.core.image.ImageSource
import app.kifive.capture.core.image.YuvFrame
import app.kifive.capture.core.image.YuvFrameSource
import app.kifive.capture.core.image.YuvPlanes
import app.kifive.capture.core.image.YuvSource
import app.kifive.capture.core.l
import app.kifive.capture.core.m
import app.kifive.capture.core.protocol.FramePacket
import app.kifive.capture.core.protocol.Kfv1
import app.kifive.capture.core.rows
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max

/**
 * The phone's 2D pipeline against the golden fixtures in protocol/testvectors/pose2d
 * (README.md there; tolerances from its table).
 */
class Pose2dFixtureTest {
    private val fx = TestFiles.json("pose2d/pose2d.json")
    private val w = fx.at("frame.width").i()
    private val h = fx.at("frame.height").i()
    private val upright = fx.at("frame.upright_deg").d()
    private val i420 = TestFiles.bytes("pose2d/frame_320x240.i420")
    private val nv21 = TestFiles.bytes("pose2d/frame_320x240.nv21")
    private val meta = metaFromFixture()

    private fun metaFromFixture(): ModelMeta {
        val m = fx["model"].m()
        val det = fx["detector"].m()
        return ModelMeta.fromJson(
            mapOf(
                "id" to m["id"], "name" to "fixture", "layout_id" to m["layout_id"], "num_kpts" to m["num_kpts"],
                "pose" to mapOf(
                    "file" to "pose.onnx", "input_w" to m["input_w"], "input_h" to m["input_h"],
                    "simcc_split_ratio" to m["simcc_split_ratio"], "mean" to m["mean"], "std" to m["std"],
                    "color" to m["color"], "bbox_padding" to m["bbox_padding"],
                ),
                "det" to mapOf(
                    "file" to "det.onnx", "type" to "yolox_end2end", "input_w" to det["input_w"],
                    "input_h" to det["input_h"], "color" to det["color"], "pad_value" to det["pad_value"],
                    "score_threshold" to det["score_threshold"], "person_label" to det["person_label"],
                ),
            ),
        )
    }

    // ---- helpers ----------------------------------------------------------------------------

    private fun relClose(e: Double, a: Double, rel: Double = 1e-6, msg: String = "") {
        val tol = rel * max(1.0, abs(e))
        assertTrue(abs(e - a) <= tol, "$msg expected $e got $a (|d|=${abs(e - a)}, tol $tol)")
    }

    private fun assertAffine(expected: Array<DoubleArray>, a: Affine2, rel: Double = 1e-6, msg: String = "") {
        val got = a.toArray()
        for (r in 0 until 2) for (c in 0 until 3) relClose(expected[r][c], got[3 * r + c], rel, "$msg[$r][$c]")
    }

    private fun assertBox(e: Map<String, Any?>, b: PersonBox, msg: String) {
        val c = e["center"].dArr()
        val s = e["size"].dArr()
        relClose(c[0], b.cx, msg = "$msg cx"); relClose(c[1], b.cy, msg = "$msg cy")
        relClose(s[0], b.w, msg = "$msg w"); relClose(s[1], b.h, msg = "$msg h")
        assertEquals(e["upright_deg"].d(), b.uprightDeg, 0.0)
        relClose(e["score"].d(), b.score, msg = "$msg score")
        assertEquals(e["source"], b.source.label)
        val bb = e["bounds"].dArr()
        val got = b.bounds()
        for (k in 0 until 4) relClose(bb[k], got[k], msg = "$msg bounds[$k]")
    }

    private fun boxFrom(e: Map<String, Any?>): PersonBox {
        val c = e["center"].dArr()
        val s = e["size"].dArr()
        return PersonBox(c[0], c[1], s[0], s[1], e["upright_deg"].d(), e["score"].d(),
            PersonBox.Source.entries.first { it.label == e["source"] })
    }

    /** Camera2-like NV21 planes: rows padded to [rowStride], V/U views 1 byte short. */
    private fun paddedNv21(rowStride: Int): YuvPlanes {
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val buf = ByteBuffer.allocateDirect(rowStride * h + rowStride * ch)
        for (r in 0 until h) for (c in 0 until w) buf.put(r * rowStride + c, nv21[r * w + c])
        for (r in 0 until ch) for (c in 0 until 2 * cw) buf.put(rowStride * h + r * rowStride + c, nv21[w * h + r * 2 * cw + c])
        val ySize = rowStride * h
        val cLen = rowStride * (ch - 1) + 2 * cw - 1
        val y = YuvPlanes.slice(buf, 0, ySize - (rowStride - w)) // last luma row short too
        val v = YuvPlanes.slice(buf, ySize, cLen)
        val u = YuvPlanes.slice(buf, ySize + 1, cLen)
        return YuvPlanes(w, h, y, rowStride, u, v, rowStride, 2)
    }

    /** NV12 built from the I420 planes (U first, interleaved), tightly packed. */
    private fun nv12(): YuvPlanes {
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val out = ByteArray(i420.size)
        System.arraycopy(i420, 0, out, 0, w * h)
        for (k in 0 until cw * ch) {
            out[w * h + 2 * k] = i420[w * h + k]
            out[w * h + 2 * k + 1] = i420[w * h + cw * ch + k]
        }
        return YuvPlanes.nv12(out, w, h)
    }

    private fun sources(): Map<String, ImageSource> = linkedMapOf(
        "I420" to YuvSource(YuvPlanes.i420(i420, w, h)),
        "NV21" to YuvSource(YuvPlanes.nv21(nv21, w, h)),
        "NV21 padded rowStride 336" to YuvSource(paddedNv21(336)),
        "NV12" to YuvSource(nv12()),
        // the phone samples a heap copy of the camera planes (array sampler, bit-identical)
        "NV21 padded rowStride 336, frame copy" to YuvFrameSource(YuvFrame().apply { copyFrom(paddedNv21(336)) }),
        "I420 frame copy" to YuvFrameSource(YuvFrame().apply { copyFrom(YuvPlanes.i420(i420, w, h)) }),
    )

    // ---- step 1: detector letterbox ------------------------------------------------------------

    @Test
    fun letterboxGeometry() {
        val det = fx["detector"].m()
        val tq = Geometry.quantizeUpright(upright)
        assertEquals(det["theta_q"].i(), tq)
        val lb = Geometry.letterboxInverse(w, h, tq, det["input_w"].i(), det["input_h"].i())
        assertArrayEquals(intArrayOf(det["upright_size"].l()[0].i(), det["upright_size"].l()[1].i()), intArrayOf(lb.uprightW, lb.uprightH))
        relClose(det["letterbox_scale"].d(), lb.scale)
        assertAffine(det["letterbox_inv"].rows(), lb.inv, msg = "letterbox_inv")
        val cs = det["content_size"].l()
        assertEquals(cs[0].i(), kotlin.math.floor(lb.uprightW * lb.scale + 0.5).toInt())
        assertEquals(cs[1].i(), kotlin.math.floor(lb.uprightH * lb.scale + 0.5).toInt())
        // other quarter turns: origin + axes as cv2.rotate
        for (t in listOf(0, 90, 180, 270)) {
            val l = Geometry.letterboxInverse(w, h, t, 416, 416)
            val o = Geometry.uprightOrigin(t, w, h)
            assertEquals(o[0], l.inv.m02); assertEquals(o[1], l.inv.m12)
            // the last upright pixel maps to the opposite image corner
            val p = l.inv.apply((l.uprightW - 1) * l.scale, (l.uprightH - 1) * l.scale)
            val opp = Geometry.uprightOrigin((t + 180) % 360, w, h)
            assertEquals(opp[0], p[0], 1e-9); assertEquals(opp[1], p[1], 1e-9)
        }
    }

    @Test
    fun letterboxSamples() {
        val det = fx["detector"].m()
        val pipe = TopDownPipeline(FakeRunner(meta, null, null, null))
        for ((name, src) in sources()) {
            val out = FloatArray(3 * 416 * 416)
            pipe.detectorInput(src, upright, out)
            for (s in det["letterbox_samples"].l()) {
                val v = s.dArr()
                val u = v[0].toInt()
                val vv = v[1].toInt()
                for (c in 0 until 3) {
                    val got = out[c * 416 * 416 + vv * 416 + u].toDouble()
                    assertEquals(v[2 + c], got, 1e-2, "$name letterbox ($u,$vv) ch $c")
                }
            }
        }
    }

    // ---- step 2/3: detections and selection -----------------------------------------------------

    private fun detOut(dets: List<Any?>, labels: List<Any?>): DetectorOutput {
        val n = dets.size
        val d = FloatArray(5 * n)
        for (i in 0 until n) { val r = dets[i].dArr(); for (k in 0 until 5) d[5 * i + k] = r[k].toFloat() }
        return DetectorOutput(d, LongArray(n) { (labels[it] as Number).toLong() }, n)
    }

    @Test
    fun detectorDecodeAndChoice() {
        val det = fx["detector"].m()
        val lb = Geometry.letterboxInverse(w, h, det["theta_q"].i(), 416, 416)
        val cands = Detections.decode(detOut(det["dets"].l(), det["labels"].l()), lb.inv, upright,
            det["score_threshold"].d(), (det["person_label"] as Number).toLong())
        val exp = det["candidates"].l()
        assertEquals(exp.size, cands.size)
        for ((i, e) in exp.withIndex()) assertBox(e.m(), cands[i].box, "candidate $i")
        val chosen = Detections.select(cands, null)
        assertEquals(det["chosen_candidate"].i(), chosen)
        assertBox(det["chosen_box"].m(), cands[chosen!!].box, "chosen")
    }

    @Test
    fun selectionWithPreviousBox() {
        val sel = fx["selection"].m()
        val inv = Affine2.of(sel["letterbox_inv"].rows())
        val cands = Detections.decode(detOut(sel["dets"].l(), sel["labels"].l()), inv, upright, 0.3, 0)
        for ((ci, case) in sel["cases"].l().withIndex()) {
            val c = case.m()
            val prev = c["prev_bounds"]?.dArr()
            val values = c["values"].dArr()
            assertEquals(values.size, cands.size)
            for ((k, cand) in cands.withIndex()) relClose(values[k], Detections.value(cand.box, prev), msg = "case $ci value $k")
            val idx = Detections.select(cands, prev)!!
            assertEquals(c["expected_index"].i(), cands[idx].row, "case $ci")
            assertBox(c["expected_box"].m(), cands[idx].box, "case $ci box")
        }
    }

    // ---- step 4: crop geometry ------------------------------------------------------------------

    @Test
    fun cropGeometry() {
        val crop = fx["crop"].m()
        val pipe = TopDownPipeline(FakeRunner(meta, null, null, null))
        val box = boxFrom(crop["box"].m())
        val g = pipe.cropGeometry(box, crop["upright_deg"].d())
        assertEquals(-crop["upright_deg"].d(), crop["rot_deg"].d())
        relClose(crop["center"].dArr()[0], g.center[0]); relClose(crop["center"].dArr()[1], g.center[1])
        relClose(crop["scale"].dArr()[0], g.scale[0]); relClose(crop["scale"].dArr()[1], g.scale[1])
        assertAffine(crop["warp"].rows(), g.warp, msg = "warp")
        assertAffine(crop["inv_warp"].rows(), g.inv, msg = "inv_warp")
    }

    @Test
    fun warpCases() {
        for ((i, c0) in fx["warp_cases"].l().withIndex()) {
            val c = c0.m()
            val ctr = c["center"].dArr()
            val sc = c["scale"].dArr()
            val warp = Geometry.warpMatrix(ctr[0], ctr[1], sc[0], c["rot_deg"].d(), c["out_w"].i(), c["out_h"].i())
            val inv = Geometry.warpMatrix(ctr[0], ctr[1], sc[0], c["rot_deg"].d(), c["out_w"].i(), c["out_h"].i(), inv = true)
            assertAffine(c["warp"].rows(), warp, msg = "case $i warp")
            assertAffine(c["inv_warp"].rows(), inv, msg = "case $i inv")
            // the two are inverses of each other
            val id = warp.compose(inv).toArray()
            val e = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            for (k in 0 until 6) assertEquals(e[k], id[k], 1e-9, "case $i warp*inv")
        }
    }

    // ---- step 5: affine YUV sampler -> model input -------------------------------------------

    @Test
    fun inputTensorAllYuvLayouts() {
        val crop = fx["crop"].m()
        val expected = TestFiles.floats("pose2d/input_rtmw_192x256.f32")
        assertEquals(3 * 256 * 192, expected.size)
        val inv = Affine2.of(crop["inv_warp"].rows())
        for ((name, src) in sources()) {
            val out = FloatArray(expected.size)
            src.sample(inv, 192, 256, meta.pose.mean, meta.pose.std, true, 0.0, out, 0)
            var maxErr = 0.0
            for (k in expected.indices) maxErr = max(maxErr, abs(expected[k] - out[k]).toDouble())
            println("input tensor [$name]: max |err| = $maxErr")
            assertTrue(maxErr < 1e-3, "$name: max abs error $maxErr")
            // spot values (README tolerance 2e-3)
            for (s in crop["spot_values"].l()) {
                val v = s.dArr()
                for (ch in 0 until 3) {
                    assertEquals(v[2 + ch], out[ch * 256 * 192 + v[1].toInt() * 192 + v[0].toInt()].toDouble(), 2e-3)
                }
            }
        }
    }

    @Test
    fun pipelineCropMatchesFixtureTensor() {
        // same through the pipeline's crop() (geometry from the box, not from the JSON matrices)
        val crop = fx["crop"].m()
        val expected = TestFiles.floats("pose2d/input_rtmw_192x256.f32")
        val pipe = TopDownPipeline(FakeRunner(meta, null, null, null))
        pipe.crop(YuvSource(YuvPlanes.i420(i420, w, h)), boxFrom(crop["box"].m()), upright)
        var maxErr = 0.0
        for (k in expected.indices) maxErr = max(maxErr, abs(expected[k] - pipe.lastPoseInput[k]).toDouble())
        assertTrue(maxErr < 1e-3, "max abs error $maxErr")
    }

    @Test
    fun rotatedCrop30() {
        val r = fx["rotated_crop_30"].m()
        val pipe = TopDownPipeline(FakeRunner(meta, null, null, null))
        val box = boxFrom(r["box"].m())
        assertBox(r["box"].m(), box, "box30")
        for ((name, src) in sources()) {
            val g = pipe.crop(src, box, r["upright_deg"].d())
            relClose(r["center"].dArr()[0], g.center[0]); relClose(r["center"].dArr()[1], g.center[1])
            relClose(r["scale"].dArr()[0], g.scale[0]); relClose(r["scale"].dArr()[1], g.scale[1])
            assertAffine(r["warp"].rows(), g.warp, msg = "warp30")
            assertAffine(r["inv_warp"].rows(), g.inv, msg = "inv30")
            for (s in r["spot_values"].l()) {
                val v = s.dArr()
                for (ch in 0 until 3) {
                    val got = pipe.lastPoseInput[ch * 256 * 192 + v[1].toInt() * 192 + v[0].toInt()].toDouble()
                    assertEquals(v[2 + ch], got, 2e-3, "$name spot (${v[0]},${v[1]}) ch $ch")
                }
            }
        }
    }

    // ---- step 6: SimCC decode ------------------------------------------------------------------

    @Test
    fun simccDecode() {
        val sx = TestFiles.floats("pose2d/simcc_x.f32")
        val sy = TestFiles.floats("pose2d/simcc_y.f32")
        val dec = fx["decoded"].m()
        val k = 133
        assertEquals(k * 384, sx.size); assertEquals(k * 512, sy.size)
        val r = SimCC.decode(sx, 384, sy, 512, k, 2.0, true)
        val plain = SimCC.decode(sx, 384, sy, 512, k, 2.0, false)
        val ax = dec["argmax_x"].l(); val ay = dec["argmax_y"].l()
        val locs = dec["locs_input"].l(); val locs0 = dec["locs_input_no_refine"].l()
        val conf = dec["conf"].dArr()
        val kp = dec["keypoints"].l()
        val inv = Affine2.of(fx.at("crop.inv_warp").rows())
        for (j in 0 until k) {
            assertEquals(ax[j].i(), r.argmaxX[j], "argmax_x[$j]")
            assertEquals(ay[j].i(), r.argmaxY[j], "argmax_y[$j]")
            assertEquals(locs[j].dArr()[0], r.locs[2 * j], 1e-4); assertEquals(locs[j].dArr()[1], r.locs[2 * j + 1], 1e-4)
            assertEquals(locs0[j].dArr()[0], plain.locs[2 * j], 1e-4); assertEquals(locs0[j].dArr()[1], plain.locs[2 * j + 1], 1e-4)
            assertEquals(conf[j], r.conf[j], 1e-6)
            val e = kp[j].dArr()
            assertEquals(e[0], inv.x(r.locs[2 * j], r.locs[2 * j + 1]), 1e-3)
            assertEquals(e[1], inv.y(r.locs[2 * j], r.locs[2 * j + 1]), 1e-3)
            assertEquals(e[2], r.conf[j], 1e-6)
        }
    }

    @Test
    fun simccEdgeCases() {
        // ties -> first index; edges -> no refinement; den >= 0 -> no refinement; conf <= 0 -> invalid
        val x = floatArrayOf(0.2f, 0.9f, 0.9f, 0.1f, /* kp1 */ 0.9f, 0.1f, 0.1f, 0.1f, /* kp2 */ -1f, -2f, -3f, -4f)
        val y = floatArrayOf(0.1f, 0.5f, 0.5f, 0.5f, /* kp1 */ 0.1f, 0.2f, 0.3f, 0.8f, /* kp2 */ -1f, -1f, -1f, -1f)
        val r = SimCC.decode(x, 4, y, 4, 3, 2.0, true)
        assertEquals(1, r.argmaxX[0]); assertEquals(1, r.argmaxY[0])
        // x: l=0.2 c=0.9 r=0.9 -> d = 0.5*(0.2-0.9)/(0.2-1.8+0.9) = 0.5 (clamped at 0.5)
        assertEquals((1 + 0.5) / 2, r.locs[0], 1e-9)
        // y: l=0.1 c=0.5 r=0.5 -> den = -0.4, d = 0.5*(-0.4)/(-0.4) = 0.5
        assertEquals((1 + 0.5) / 2, r.locs[1], 1e-9)
        assertEquals(0.0, r.locs[2], 0.0) // argmax at edge 0
        assertEquals(1.5, r.locs[3], 1e-9) // argmax at edge 3
        assertEquals(-1.0, r.locs[4]); assertEquals(-1.0, r.locs[5]); assertEquals(0.0, r.conf[2])
    }

    // ---- step 7 (step 3 of SPEC): tracker ------------------------------------------------------

    @Test
    fun trackerBox() {
        val t = fx["tracker"].m()
        // the pipeline's keypoints are float32 (like the Python reference)
        val kp = fx.at("decoded.keypoints").l()
        val k = DoubleArray(3 * kp.size) { kp[it / 3].dArr()[it % 3].toFloat().toDouble() }
        val box = Tracker.trackedBox(k, kp.size, t["upright_deg"].d(), t["min_conf"].d(), t["min_count"].i(), t["expand_per_side"].d())
        assertNotNull(box)
        assertBox(t["box"].m(), box!!, "tracker")
        val valid = (0..22).count { k[3 * it + 2] >= t["min_conf"].d() }
        assertEquals(t["valid_count"].i(), valid)
        // too few confident keypoints -> no box
        val weak = k.copyOf().also { a -> for (j in 0 until 133) if (j >= 5) a[3 * j + 2] = 0.1 }
        assertNull(Tracker.trackedBox(weak, 133, 90.0))
    }

    // ---- whole pipeline with a fake model runner ---------------------------------------------

    /** Returns the fixture's detector output and SimCC maps; counts calls. */
    class FakeRunner(
        override val meta: ModelMeta,
        private val det: DetectorOutput?,
        private val sx: FloatArray?,
        private val sy: FloatArray?,
    ) : ModelRunner {
        var poseCalls = 0
        var detCalls = 0
        val inputs = ArrayList<FloatArray>()
        override val hasDetector: Boolean get() = det != null
        override val backend: String = "fake"
        override fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray) {
            poseCalls++
            inputs += input.copyOf()
            System.arraycopy(sx!!, 0, outX, 0, sx.size)
            System.arraycopy(sy!!, 0, outY, 0, sy.size)
        }

        override fun runDetector(input: FloatArray): DetectorOutput {
            detCalls++
            return det!!
        }
    }

    @Test
    fun pipelineEndToEndWithFakeModels() {
        val det = fx["detector"].m()
        val runner = FakeRunner(meta, detOut(det["dets"].l(), det["labels"].l()),
            TestFiles.floats("pose2d/simcc_x.f32"), TestFiles.floats("pose2d/simcc_y.f32"))
        val pipe = TopDownPipeline(runner, PipelineConfig(detectorInterval = 3))
        val expected = TestFiles.floats("pose2d/input_rtmw_192x256.f32")
        val kpExp = fx.at("decoded.keypoints").l()
        for ((name, src) in sources()) {
            pipe.reset()
            runner.inputs.clear()
            val det0 = runner.detCalls
            // frame 1: detector box
            val r1 = pipe.process(src, upright)
            assertTrue(r1.person)
            assertTrue(r1.detRan)
            assertEquals(PersonBox.Source.DETECTOR, r1.boxSource)
            assertBox(det["chosen_box"].m(), r1.box!!, "$name frame1 box")
            relClose(det["chosen_box"].m()["score"].d(), r1.score)
            var maxErr = 0.0
            for (k in expected.indices) maxErr = max(maxErr, abs(expected[k] - runner.inputs[0][k]).toDouble())
            assertTrue(maxErr < 1e-3, "$name pipeline input error $maxErr")
            for (j in 0 until 133) {
                val e = kpExp[j].dArr()
                assertEquals(e[0], r1.keypoints[3 * j], 1e-3, "$name kp $j x")
                assertEquals(e[1], r1.keypoints[3 * j + 1], 1e-3, "$name kp $j y")
                assertEquals(e[2], r1.keypoints[3 * j + 2], 1e-6, "$name kp $j conf")
            }
            // frame 2: tracker box from frame-1 keypoints (fixture "tracker"), no detector
            val r2 = pipe.process(src, upright)
            assertFalse(r2.detRan)
            assertEquals(PersonBox.Source.TRACKER, r2.boxSource)
            assertBox(fx.at("tracker.box").m(), r2.box!!, "$name frame2 tracker box")
            // frame 3: tracker; frame 4: detector interval reached -> the detector runs and its
            // box replaces the tracked one only if IoU < 0.5
            val r3 = pipe.process(src, upright)
            assertFalse(r3.detRan)
            val tracked4 = pipe.trackedBox(r3.keypoints, upright)!!
            val r4 = pipe.process(src, upright)
            assertTrue(r4.detRan)
            assertEquals(det0 + 2, runner.detCalls)
            val iou = Geometry.iou(r1.box!!.bounds(), tracked4.bounds())
            assertEquals(if (iou < 0.5) PersonBox.Source.DETECTOR else PersonBox.Source.TRACKER, r4.boxSource)
            // FRAME packet of frame 1
            val info = CaptureInfo(123, 4_000_000, 16_000_000, w, h, true)
            val pkt = FrameFactory.build(0x9f3c2a1b7d4e5f60uL.toLong(), 1, meta.layoutId, 133, info, r1)
            assertEquals(Kfv1.FLAG_PERSON or Kfv1.FLAG_TS_REALTIME or Kfv1.FLAG_ROTATED_CROP, pkt.flags)
            val dec = Kfv1.decode(Kfv1.encodeFrame(pkt)) as FramePacket
            assertEquals(721, Kfv1.encodeFrame(pkt).size)
            for (j in 0 until 133) {
                assertEquals(r1.keypoints[3 * j], dec.keypoints[3 * j], 1.0 / 16 + 1e-9)
                assertEquals(r1.keypoints[3 * j + 2], dec.keypoints[3 * j + 2], 1.0 / 510 + 1e-9)
            }
            assertEquals(kotlin.math.floor(r1.score * 1000 + 0.5) / 1000, dec.personScore, 1e-12)
        }
    }

    @Test
    fun pipelineNoPersonAndNoDetector() {
        // detector finds nothing -> no person, all-zero FRAME
        val empty = DetectorOutput(FloatArray(10), LongArray(2), 2)
        val runner = FakeRunner(meta, empty, TestFiles.floats("pose2d/simcc_x.f32"), TestFiles.floats("pose2d/simcc_y.f32"))
        val pipe = TopDownPipeline(runner)
        val src = YuvSource(YuvPlanes.i420(i420, w, h))
        val r = pipe.process(src, upright)
        assertFalse(r.person)
        assertEquals(0, runner.poseCalls)
        val pkt = FrameFactory.build(1, 7, 1, 133, CaptureInfo(5, 0, 0, w, h, false), r)
        assertEquals(0, pkt.flags)
        assertTrue(pkt.keypoints.all { it == 0.0 })
        // the detector runs again on the next frame (no tracked box)
        pipe.process(src, upright)
        assertEquals(2, runner.detCalls)

        // no detector at all: the whole upright image is the box ("full")
        val noDet = FakeRunner(meta.copy(det = null), null, TestFiles.floats("pose2d/simcc_x.f32"), TestFiles.floats("pose2d/simcc_y.f32"))
        val p2 = TopDownPipeline(noDet)
        val r2 = p2.process(src, upright)
        assertTrue(r2.person)
        assertEquals(PersonBox.Source.FULL, r2.boxSource)
        assertArrayEquals(doubleArrayOf(0.0, 0.0, (w - 1).toDouble(), (h - 1).toDouble()), r2.bbox, 1e-9)
        assertEquals(240.0 - 1, r2.box!!.w, 1e-9) // upright width = image height - 1 at 90 deg
    }

    @Test
    fun emptySceneDetectorRateLimit() {
        val empty = DetectorOutput(FloatArray(10), LongArray(2), 2)
        val det = fx["detector"].m()
        val person = detOut(det["dets"].l(), det["labels"].l())
        var out = empty
        val runner = object : ModelRunner {
            var detCalls = 0
            override val meta = this@Pose2dFixtureTest.meta
            override val hasDetector = true
            override val backend = "fake"
            private val sx = TestFiles.floats("pose2d/simcc_x.f32")
            private val sy = TestFiles.floats("pose2d/simcc_y.f32")
            override fun runPose(input: FloatArray, outX: FloatArray, outY: FloatArray) {
                System.arraycopy(sx, 0, outX, 0, sx.size)
                System.arraycopy(sy, 0, outY, 0, sy.size)
            }

            override fun runDetector(input: FloatArray): DetectorOutput {
                detCalls++
                return out
            }
        }
        var nowMs = 0L
        val pipe = TopDownPipeline(runner, PipelineConfig(emptySceneDetectorMs = 250), clockNs = { nowMs * 1_000_000L })
        val src = YuvSource(YuvPlanes.i420(i420, w, h))
        // 60 fps on an empty scene for one second: the detector runs every 250 ms, not 60 times
        val results = (0 until 60).map { i ->
            nowMs = i * 1000L / 60
            pipe.process(src, upright)
        }
        assertEquals(4, runner.detCalls)
        assertTrue(results.none { it.person })
        assertEquals(listOf(0, 15, 30, 45), results.indices.filter { results[it].detRan })
        // somebody walks in: found by the next detector run, then tracked without the detector
        out = person
        nowMs = 1000
        assertTrue(pipe.process(src, upright).person)
        assertEquals(5, runner.detCalls)
        nowMs = 1017
        val tracked = pipe.process(src, upright)
        assertTrue(tracked.person)
        assertFalse(tracked.detRan)
        // after a reset (e.g. a processing pause) the detector runs at once
        out = empty
        pipe.reset()
        pipe.process(src, upright)
        pipe.reset()
        pipe.process(src, upright)
        assertEquals(7, runner.detCalls)
        // the default config keeps the reference behaviour: a detector run on every empty frame
        val ref = FakeRunner(meta, empty, null, null)
        val p2 = TopDownPipeline(ref)
        repeat(5) { p2.process(src, upright) }
        assertEquals(5, ref.detCalls)
    }
}
