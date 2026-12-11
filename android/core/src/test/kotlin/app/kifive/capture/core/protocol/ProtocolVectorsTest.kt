package app.kifive.capture.core.protocol

import app.kifive.capture.core.TestFiles
import app.kifive.capture.core.d
import app.kifive.capture.core.dArr
import app.kifive.capture.core.i
import app.kifive.capture.core.json.Json
import app.kifive.capture.core.l
import app.kifive.capture.core.m
import app.kifive.capture.core.messages.CameraStatus
import app.kifive.capture.core.messages.ModelStatus
import app.kifive.capture.core.messages.PhoneMode
import app.kifive.capture.core.messages.PhoneStatus
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/** Every golden packet in protocol/testvectors: decode and re-encode byte for byte. */
class ProtocolVectorsTest {
    private val vectors = TestFiles.json("vectors.json")

    private fun vec(name: String) = vectors[name].m()
    private fun fields(name: String) = vec(name)["fields"].m()
    private fun bin(name: String): ByteArray = TestFiles.bytes(vec(name)["file"] as String).also {
        assertEquals(vec(name)["size"].i(), it.size, "size of $name")
    }

    @Test
    fun frameDecode() {
        val f = fields("kfv1_frame")
        val p = Kfv1.decode(bin("kfv1_frame")) as FramePacket
        assertEquals(f["flags"].i(), p.flags)
        assertEquals(f["device_id"], DeviceId.toHex(p.deviceId))
        assertEquals((f["frame_seq"] as Number).toLong(), p.frameSeq)
        assertEquals((f["capture_ts_ns"] as Number).toLong(), p.captureTsNs)
        assertEquals((f["exposure_ns"] as Number).toLong(), p.exposureNs)
        assertEquals((f["rolling_skew_ns"] as Number).toLong(), p.rollingSkewNs)
        assertEquals(f["image_w"].i(), p.imageW)
        assertEquals(f["image_h"].i(), p.imageH)
        assertEquals(f["layout_id"].i(), p.layoutId)
        assertEquals(f["infer_time_100us"].i() / 10.0, p.inferTimeMs, 1e-12)
        assertEquals(f["person_score_q"].i() / 1000.0, p.personScore, 1e-12)
        assertArrayEquals(f["bbox"].dArr(), p.bbox, 0.0)
        val dec = f["decoded_keypoints"].l()
        assertEquals(dec.size, p.numKpts)
        for ((i, kp) in dec.withIndex()) {
            val e = kp.dArr()
            assertEquals(e[0], p.keypoints[3 * i], 0.0, "x[$i]")
            assertEquals(e[1], p.keypoints[3 * i + 1], 0.0, "y[$i]")
            assertEquals(e[2], p.keypoints[3 * i + 2], 1e-15, "conf[$i]")
        }
        val expectEff = p.captureTsNs + p.exposureNs / 2 + p.rollingSkewNs / 2
        assertEquals(expectEff, p.effectiveTsNs)
    }

    @Test
    fun frameEncode() {
        val f = fields("kfv1_frame")
        val kp = f["keypoints"].l().map { it.dArr() }
        val p = FramePacket(
            deviceId = DeviceId.parse(f["device_id"] as String)!!,
            frameSeq = (f["frame_seq"] as Number).toLong(),
            captureTsNs = (f["capture_ts_ns"] as Number).toLong(),
            exposureNs = (f["exposure_ns"] as Number).toLong(),
            rollingSkewNs = (f["rolling_skew_ns"] as Number).toLong(),
            imageW = f["image_w"].i(),
            imageH = f["image_h"].i(),
            layoutId = f["layout_id"].i(),
            inferTimeMs = f["infer_time_100us"].i() / 10.0,
            personScore = f["person_score_q"].i() / 1000.0,
            bbox = f["bbox"].dArr(),
            flags = f["flags"].i(),
            keypoints = DoubleArray(3 * kp.size) { kp[it / 3][it % 3] },
        )
        assertArrayEquals(bin("kfv1_frame"), Kfv1.encodeFrame(p))
        // allocation-free variant into a larger buffer
        val buf = ByteArray(200)
        val n = Kfv1.encodeFrameInto(p, buf)
        assertArrayEquals(bin("kfv1_frame"), buf.copyOf(n))
        // decoded -> re-encoded is identical too
        val again = Kfv1.decode(bin("kfv1_frame")) as FramePacket
        assertArrayEquals(bin("kfv1_frame"), Kfv1.encodeFrame(again))
    }

    @Test
    fun frameConvertedFlagBit3() {
        // PERSON | TS_CONVERTED (0x09): the phone converted UNKNOWN-source (uptime) timestamps
        val name = "kfv1_frame_converted"
        val f = fields(name)
        assertEquals(Kfv1.FLAG_PERSON or Kfv1.FLAG_TS_CONVERTED, f["flags"].i())
        assertEquals(0x09, f["flags"].i())
        val p = Kfv1.decode(bin(name)) as FramePacket
        assertEquals(0x09, p.flags)
        assertEquals(0, p.flags and Kfv1.FLAG_TS_REALTIME)
        assertEquals(f["device_id"], DeviceId.toHex(p.deviceId))
        assertEquals((f["frame_seq"] as Number).toLong(), p.frameSeq)
        assertEquals((f["capture_ts_ns"] as Number).toLong(), p.captureTsNs)
        assertEquals(f["layout_id"].i(), p.layoutId)
        assertArrayEquals(f["bbox"].dArr(), p.bbox, 0.0)
        val dec = f["decoded_keypoints"].l()
        assertEquals(dec.size, p.numKpts)
        for ((i, kp) in dec.withIndex()) {
            val e = kp.dArr()
            assertEquals(e[0], p.keypoints[3 * i], 0.0, "x[$i]")
            assertEquals(e[1], p.keypoints[3 * i + 1], 0.0, "y[$i]")
            assertEquals(e[2], p.keypoints[3 * i + 2], 1e-15, "conf[$i]")
        }
        assertArrayEquals(bin(name), Kfv1.encodeFrame(p))
        // what the app builds for such a frame: FrameFactory sets bit3 from CaptureInfo.timestampConverted
        val kp = f["keypoints"].l().map { it.dArr() }
        val built = FramePacket(
            deviceId = DeviceId.parse(f["device_id"] as String)!!,
            frameSeq = (f["frame_seq"] as Number).toLong(),
            captureTsNs = (f["capture_ts_ns"] as Number).toLong(),
            exposureNs = (f["exposure_ns"] as Number).toLong(),
            rollingSkewNs = (f["rolling_skew_ns"] as Number).toLong(),
            imageW = f["image_w"].i(),
            imageH = f["image_h"].i(),
            layoutId = f["layout_id"].i(),
            inferTimeMs = f["infer_time_100us"].i() / 10.0,
            personScore = f["person_score_q"].i() / 1000.0,
            bbox = f["bbox"].dArr(),
            flags = Kfv1.FLAG_PERSON or Kfv1.FLAG_TS_CONVERTED,
            keypoints = DoubleArray(3 * kp.size) { kp[it / 3][it % 3] },
        )
        assertArrayEquals(bin(name), Kfv1.encodeFrame(built))
    }

    @Test
    fun syncPing() {
        val f = fields("kfv1_sync_ping")
        val p = Kfv1.decode(bin("kfv1_sync_ping")) as SyncPing
        assertEquals((f["seq"] as Number).toLong(), p.seq)
        assertEquals((f["t_hub_send_ns"] as Number).toLong(), p.tHubSendNs)
        assertArrayEquals(bin("kfv1_sync_ping"), Kfv1.encodePing(p))
    }

    @Test
    fun syncPong() {
        val f = fields("kfv1_sync_pong")
        val p = Kfv1.decode(bin("kfv1_sync_pong")) as SyncPong
        assertEquals(f["device_id"], DeviceId.toHex(p.deviceId))
        assertEquals((f["seq"] as Number).toLong(), p.seq)
        assertEquals((f["t_hub_send_ns"] as Number).toLong(), p.tHubSendNs)
        assertEquals((f["t_phone_recv_ns"] as Number).toLong(), p.tPhoneRecvNs)
        assertEquals((f["t_phone_send_ns"] as Number).toLong(), p.tPhoneSendNs)
        assertArrayEquals(bin("kfv1_sync_pong"), Kfv1.encodePong(p))
    }

    @Test
    fun pongBuilderAnswersGoldenPing() {
        val f = fields("kfv1_sync_pong")
        val ping = bin("kfv1_sync_ping")
        val b = PongBuilderFor(DeviceId.parse(f["device_id"] as String)!!)
        assertTrue(b.prepare(ping, ping.size, (f["t_phone_recv_ns"] as Number).toLong()))
        b.stampSend((f["t_phone_send_ns"] as Number).toLong())
        assertArrayEquals(bin("kfv1_sync_pong"), b.bytes)
    }

    @Test
    fun helloDecodeAndEncode() {
        val f = fields("kfv1_hello")
        val msg = Kfv1.decode(bin("kfv1_hello")) as JsonMessage
        assertEquals(Kfv1.MSG_HELLO, msg.type)
        assertEquals(0, msg.flags)
        assertEquals(f, msg.body)
        // generic JSON encoder: same bytes as the Python generator (sorted keys, compact)
        assertArrayEquals(bin("kfv1_hello"), Kfv1.encodeJson(Kfv1.MSG_HELLO, f))
        // typed message model with only these fields set
        val cam = f["camera"].m()
        val model = f["model"].m()
        val status = PhoneStatus(
            deviceId = f["device_id"] as String,
            name = f["name"] as String,
            state = PhoneMode.fromWire(f["state"] as String),
            camera = CameraStatus(
                width = cam["width"].i(), height = cam["height"].i(), fps = cam["fps"].i(),
                timestampSource = cam["timestamp_source"] as String,
            ),
            model = ModelStatus(
                id = model["id"] as String, layoutId = model["layout_id"].i(),
                backend = model["backend"] as String, loaded = model["loaded"] as Boolean,
            ),
        )
        assertArrayEquals(bin("kfv1_hello"), Kfv1.encodeJson(Kfv1.MSG_HELLO, status.toJson()))
    }

    @Test
    fun kfllStatic() {
        for (name in listOf("kfll_static", "kfll_static_basic")) {
            val f = fields(name)
            val s = Kfll.decode(bin(name)) as Kfll.Static
            assertEquals(f["subject"], s.subject)
            assertEquals(f["role"].i(), s.role)
            assertEquals(f["bones"].l().map { b -> b.l()[0] as String to b.l()[1].i() }, s.bones.map { it.name to it.parent })
            assertEquals(f["curves"], s.curves)
            assertEquals((f["static_id"] as Number).toLong(), s.staticId)
            val (bytes, id) = Kfll.encodeStatic(s.copy(staticId = 0))
            assertEquals((f["static_id"] as Number).toLong(), id)
            assertArrayEquals(bin(name), bytes)
        }
    }

    @Test
    fun kfllFrame() {
        val f = fields("kfll_frame")
        val fr = Kfll.decode(bin("kfll_frame")) as Kfll.Frame
        assertEquals(f["subject"], fr.subject)
        assertEquals((f["static_id"] as Number).toLong(), fr.staticId)
        assertEquals((f["frame_seq"] as Number).toLong(), fr.frameSeq)
        assertEquals(f["timestamp_s"].d(), fr.timestampS, 0.0)
        val tr = f["transforms"].l().flatMap { it.l().map { v -> v.d().toFloat() } }.toFloatArray()
        assertArrayEquals(tr, fr.transforms, 0f)
        val cv = f["curves"].l().map { it.d().toFloat() }.toFloatArray()
        assertArrayEquals(cv, fr.curves, 0f)
        val enc = Kfll.encodeFrame(Kfll.Frame(fr.subject, fr.staticId, fr.frameSeq, fr.timestampS, tr, cv))
        assertArrayEquals(bin("kfll_frame"), enc)
    }

    @Test
    fun allVectorsCovered() {
        // guard: a new golden vector must get a test here
        val known = setOf(
            "kfv1_frame", "kfv1_frame_converted", "kfv1_sync_ping", "kfv1_sync_pong", "kfv1_hello",
            "kfll_static", "kfll_frame", "kfll_static_basic",
        )
        assertEquals(known, vectors.keys)
        for (k in known) assertNotNull(bin(k))
        // the HELLO body is the generator's compact sorted JSON
        val body = String(bin("kfv1_hello"), 8, bin("kfv1_hello").size - 8, Charsets.UTF_8)
        assertEquals(Json.stringify(Json.parse(body)), body)
    }

    private fun PongBuilderFor(id: Long) = app.kifive.capture.core.sync.PongBuilder(id)
}
