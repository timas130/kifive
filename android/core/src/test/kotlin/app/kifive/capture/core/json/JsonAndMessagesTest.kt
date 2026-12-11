package app.kifive.capture.core.json

import app.kifive.capture.core.messages.Beacon
import app.kifive.capture.core.messages.CameraStatus
import app.kifive.capture.core.messages.HostPort
import app.kifive.capture.core.messages.HubCommand
import app.kifive.capture.core.messages.HubConfig
import app.kifive.capture.core.messages.ModelStatus
import app.kifive.capture.core.messages.PhoneMode
import app.kifive.capture.core.messages.PhoneStats
import app.kifive.capture.core.messages.PhoneStatus
import app.kifive.capture.core.pose.ModelMeta
import app.kifive.capture.core.protocol.JsonMessage
import app.kifive.capture.core.protocol.Kfv1
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class JsonAndMessagesTest {

    @Test
    fun pythonFloatRepr() {
        val cases = mapOf(
            1.0 to "1.0", 59.8 to "59.8", 0.35 to "0.35", 37.5 to "37.5", -2.25 to "-2.25",
            1e-5 to "1e-05", 1.5e-7 to "1.5e-07", 0.0001 to "0.0001", 1e16 to "1e+16",
            1.2345e21 to "1.2345e+21", 123456789.0 to "123456789.0", 1234567890123456.0 to "1234567890123456.0",
            0.0 to "0.0", -0.0 to "-0.0", 0.1 + 0.2 to "0.30000000000000004", 100.0 to "100.0",
            Double.NaN to "null", Double.POSITIVE_INFINITY to "null",
        )
        for ((v, s) in cases) assertEquals(s, Json.formatDouble(v), "repr($v)")
    }

    @Test
    fun stringifySortedCompact() {
        val obj = linkedMapOf("b" to 1, "a" to listOf(1.5, null, true, "x\"y\\z\n\u0001"), "c" to mapOf("z" to 0L, "y" to -3))
        assertEquals("{\"a\":[1.5,null,true,\"x\\\"y\\\\z\\n\\u0001\"],\"b\":1,\"c\":{\"y\":-3,\"z\":0}}", Json.stringify(obj))
        assertEquals("\"Kamera Ö\"", Json.stringify("Kamera Ö")) // ensure_ascii=False, like the hub
        assertEquals("[1.0,2.0]", Json.stringify(doubleArrayOf(1.0, 2.0)))
    }

    @Test
    fun parse() {
        val v = Json.parse(" {\"a\": [1, -2.5e3, true, false, null, \"\\u00e9\\n\\/\"], \"b\": {}, \"c\": [] , \"d\": 12345678901234} ")
        val m = v as Map<*, *>
        assertEquals(listOf(1L, -2500.0, true, false, null, "é\n/"), m["a"])
        assertEquals(emptyMap<String, Any?>(), m["b"])
        assertEquals(12345678901234L, m["d"])
        for (bad in listOf("", "{", "[1,]", "{\"a\" 1}", "tru", "01", "1.", "\"abc", "{} x", "[\"\u0001\"]", "-")) {
            assertThrows(Json.ParseException::class.java, { Json.parse(bad) }, bad)
        }
        assertNull(Json.parseObjectOrNull("[1]"))
        // round trip
        val text = "{\"a\":[1,2.5,\"x\"],\"b\":{\"c\":null}}"
        assertEquals(text, Json.stringify(Json.parse(text)))
    }

    @Test
    fun typedAccessors() {
        val m = Json.parse("{\"i\": 5, \"d\": 2.0, \"f\": 2.5, \"s\": \"x\", \"b\": true, \"l\": [1, 2.5], \"o\": {\"k\": 1}}") as Map<String, Any?>
        assertEquals(5, m.int("i")); assertEquals(2L, m.long("d")); assertNull(m.long("f"))
        assertEquals(2.5, m.double("f")); assertEquals("x", m.str("s")); assertEquals(true, m.bool("b"))
        assertEquals(listOf(1.0, 2.5), m.doubles("l")!!.toList()); assertEquals(1, m.obj("o")!!.int("k"))
        assertNull(m.int("s")); assertNull(m.str("i")); assertNull(m.obj("missing"))
    }

    @Test
    fun configParsing() {
        val body = Json.parse(
            """{"hub_id":"c0ffee12","hub_name":"studio-pc","http_base":"http://192.168.1.10:39580/","mode":"track",
               "camera":{"width":1920,"height":1080,"fps":30},"model_id":"rtmw-m-256","calib_interval_ms":250,
               "preview_interval_ms":0,"preview_max_width":640,"jpeg_quality":90,"future_key":{"x":1}}""",
        ) as Map<String, Any?>
        val c = HubConfig.fromJson(body)
        assertEquals("c0ffee12", c.hubId)
        assertEquals("http://192.168.1.10:39580", c.httpBase)
        assertEquals(PhoneMode.TRACK, c.mode)
        assertEquals(1920, c.cameraWidth); assertEquals(1080, c.cameraHeight); assertEquals(30, c.cameraFps)
        assertEquals(0, c.previewIntervalMs); assertEquals(90, c.jpegQuality)
        // absent / null keys = keep current value
        val partial = HubConfig.fromJson(mapOf("mode" to null, "camera" to mapOf("fps" to 60)))
        assertNull(partial.mode); assertNull(partial.cameraWidth); assertEquals(60, partial.cameraFps)
        assertNull(HubConfig.fromJson(mapOf("mode" to "dance")).mode)
    }

    @Test
    fun commandsAndBeacon() {
        val cmd = HubCommand.fromJson(mapOf("cmd" to "set_name", "name" to "Phone B"))!!
        assertEquals(HubCommand.SET_NAME, cmd.cmd); assertEquals("Phone B", cmd.name)
        assertNull(HubCommand.fromJson(mapOf("x" to 1)))
        val pkt = Kfv1.encodeJson(Kfv1.MSG_BEACON, mapOf("hub_id" to "c0ffee12", "hub_name" to "studio-pc", "udp_port" to 39500, "http_port" to 39580, "version" to 1))
        val b = Beacon.fromJson((Kfv1.decode(pkt) as JsonMessage).body)!!
        assertEquals(Beacon("c0ffee12", "studio-pc", 39500, 39580, 1), b)
    }

    @Test
    fun statusEncodesSpecShape() {
        val s = PhoneStatus(
            deviceId = "9f3c2a1b7d4e5f60", name = "Phone A", deviceModel = "SM-S928B", soc = "SM8650",
            androidSdk = 36, appVersion = "0.1.0", state = PhoneMode.TRACK,
            camera = CameraStatus(
                cameraId = "0", physicalId = null, width = 1280, height = 720, fps = 60, timestampSource = "REALTIME",
                sensorOrientation = 90, uprightRotationDeg = 90.0, focusLocked = true, focusDistanceDiopters = 0.35,
                exposureLocked = true, exposureNs = 4_000_000, iso = 800,
                intrinsicsHint = doubleArrayOf(968.0, 967.5, 639.5, 359.5, 0.0), distortionHint = doubleArrayOf(0.08, -0.21, 0.0011, -0.0007, 0.11),
            ),
            model = ModelStatus("rtmw-m-256", 1, "qnn-htp", true),
            stats = PhoneStats(59.8, 9.4, 0.0, 12, 81, 37.5, 0, true),
        )
        val bytes = Kfv1.encodeJson(Kfv1.MSG_STATUS, s.toJson())
        val back = (Kfv1.decode(bytes) as JsonMessage).body
        val text = String(bytes, 8, bytes.size - 8)
        assertTrue(text.startsWith("{\"android_sdk\":36,\"app_version\":\"0.1.0\",\"camera\":{\"camera_id\":\"0\",\"distortion_hint\":[0.08,-0.21,0.0011,-0.0007,0.11]"), text)
        assertEquals("9f3c2a1b7d4e5f60", back["device_id"])
        assertEquals("track", back["state"])
        assertEquals(59.8, (back["stats"] as Map<*, *>)["fps"])
        assertEquals(4_000_000L, (back["camera"] as Map<*, *>)["exposure_ns"])
        assertFalse((back["camera"] as Map<*, *>).containsKey("physical_id")) // null = omitted (unknown)
        assertTrue(bytes.size < 1400)
    }

    @Test
    fun statusTimingBreakdownKeysAreOptionalAndFitOneDatagram() {
        // every optional stats / model key filled: still one unfragmented datagram
        val s = PhoneStatus(
            deviceId = "9f3c2a1b7d4e5f60", name = "Phone A with a long name", deviceModel = "SM-S928B", soc = "SM8650",
            androidSdk = 36, appVersion = "0.1.0", state = PhoneMode.TRACK,
            camera = CameraStatus(
                cameraId = "0", physicalId = "2", width = 1280, height = 720, fps = 60, timestampSource = "REALTIME",
                sensorOrientation = 90, uprightRotationDeg = 90.0, focusLocked = true, focusDistanceDiopters = 0.35,
                exposureLocked = true, exposureNs = 4_000_000, iso = 5417,
                intrinsicsHint = doubleArrayOf(968.123, 967.5, 639.5, 359.5, 0.0), distortionHint = doubleArrayOf(0.08, -0.21, 0.0011, -0.0007, 0.11),
            ),
            model = ModelStatus(
                "rtmw-m-256-a16w8", 1, "qnn-htp", true, error = null, precision = "a16w8",
                detail = "QNN HTP SM8750 (HTP v79), compiled in 12.3 s (cached); det CPU (XNNPACK, 2 threads)",
            ),
            stats = PhoneStats(
                fps = 59.8, inferMs = 9.4, detMs = 61.2, dropped = 123456, batteryPct = 81, batteryTempC = 37.5,
                thermalStatus = 1, charging = false, cameraFps = 60.0, frameMs = 11.3, copyMs = 0.4, sampleMs = 2.1,
                poseMs = 5.6, decodeMs = 0.3, detInputMs = 9.8, detRunMs = 50.1, detPerS = 1.9, intervalP50Ms = 16.7,
                intervalP90Ms = 16.8, intervalMaxMs = 33.4, powerSave = false, sustainedPerf = false, debuggable = false,
                thermalHeadroom = 0.42,
            ),
        )
        val bytes = Kfv1.encodeJson(Kfv1.MSG_STATUS, s.toJson())
        val back = (Kfv1.decode(bytes) as JsonMessage).body
        val st = back["stats"] as Map<*, *>
        for (k in listOf(
            "camera_fps", "frame_ms", "copy_ms", "sample_ms", "pose_ms", "decode_ms", "det_input_ms", "det_run_ms",
            "det_per_s", "interval_p50_ms", "interval_p90_ms", "interval_max_ms", "power_save", "sustained_perf",
            "debuggable", "thermal_headroom",
        )) assertTrue(st.containsKey(k), k)
        assertEquals(5.6, st["pose_ms"])
        assertEquals(false, st["power_save"])
        assertTrue((back["model"] as Map<*, *>)["detail"].toString().startsWith("QNN HTP"))
        assertTrue(bytes.size < 1400, "STATUS is ${bytes.size} bytes")
        // and an old-style object has none of them
        val minimal = PhoneStats(59.8, 9.4, 0.0, 12).toJson()
        assertEquals(setOf("fps", "infer_ms", "det_ms", "dropped"), minimal.keys)
    }

    @Test
    fun hostPort() {
        assertEquals("192.168.1.10" to 39500, HostPort.parse(" 192.168.1.10 "))
        assertEquals("studio-pc.local" to 40000, HostPort.parse("studio-pc.local:40000"))
        assertEquals("fe80::1" to 39500, HostPort.parse("fe80::1"))
        assertEquals("fe80::1" to 39555, HostPort.parse("[fe80::1]:39555"))
        assertNull(HostPort.parse("host:99999")); assertNull(HostPort.parse("")); assertNull(HostPort.parse(":5"))
    }

    @Test
    fun modelMeta() {
        val text = """{"id":"rtmw-m-256-a16w8","name":"RTMW-m [a16w8]","layout_id":1,"num_kpts":133,
          "pose":{"file":"pose.onnx","sha256":"ab","size":33000000,"input_w":192,"input_h":256,"simcc_split_ratio":2.0,
                  "mean":[123.675,116.28,103.53],"std":[58.395,57.12,57.375],"color":"RGB","bbox_padding":1.25},
          "det":{"file":"det.onnx","sha256":"cd","size":20283006,"type":"yolox_end2end","input_w":416,"input_h":416,
                 "color":"BGR","pad_value":114,"score_threshold":0.3,"person_label":0},
          "precision":"a16w8","base_id":"rtmw-m-256","quant_eval":{"median_px":0.18}}"""
        val m = ModelMeta.parse(text)
        assertEquals("rtmw-m-256-a16w8", m.id); assertTrue(m.isQuantized); assertEquals("rtmw-m-256", m.baseId)
        assertEquals(192, m.pose.inputW); assertTrue(m.pose.rgb); assertEquals(33_000_000L, m.pose.size)
        assertFalse(m.det!!.rgb); assertEquals(114.0, m.det!!.padValue); assertEquals(0L, m.det!!.personLabel)
        assertEquals("rtmw-m-256" to "a16w8", ModelMeta.splitVariantId("rtmw-m-256-a16w8"))
        assertEquals("rtmw-m-256" to "fp32", ModelMeta.splitVariantId("rtmw-m-256"))
        assertThrows(IllegalArgumentException::class.java) { ModelMeta.parse("{\"id\":\"x\"}") }
    }
}
