package app.kifive.capture.core.protocol

import app.kifive.capture.core.sync.PongBuilder
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ProtocolTest {

    @Test
    fun quantisationRoundsHalfUp() {
        // floor(v + 0.5): 0.5 -> 1, -0.5 -> 0, 2.5 -> 3 (banker's rounding would give 2)
        assertEquals(1.toShort(), Kfv1.quantizeXy(0.0625))       // 0.5 in 1/8 px
        assertEquals(0.toShort(), Kfv1.quantizeXy(-0.0625))      // -0.5 -> 0
        assertEquals(3.toShort(), Kfv1.quantizeXy(2.5 / 8))
        assertEquals((-3).toShort(), Kfv1.quantizeXy(-3.5 / 8))  // -3.5 -> -3
        assertEquals(Short.MAX_VALUE, Kfv1.quantizeXy(5000.0))
        assertEquals(Short.MIN_VALUE, Kfv1.quantizeXy(-5000.0))
        assertEquals(0.toShort(), Kfv1.quantizeXy(Double.NaN))
        assertEquals(255, Kfv1.quantizeConf(1.7))
        assertEquals(0, Kfv1.quantizeConf(-0.2))
        assertEquals(128, Kfv1.quantizeConf(0.5))                 // 127.5 -> 128
        assertEquals(0, Kfv1.quantizeConf(Double.NaN))
        assertEquals(94, Kfv1.roundHalfUpClamp(9.4 * 10.0, 0, 0xFFFF))
        assertEquals(1000, Kfv1.roundHalfUpClamp(1.5 * 1000.0, 0, 1000))
    }

    private fun frame(n: Int) = FramePacket(
        deviceId = -0x1234_5678_9abc_def0L, frameSeq = 0xFFFF_FFFFL, captureTsNs = 42, exposureNs = 0xFFFF_FFFFL,
        rollingSkewNs = 1, imageW = 1920, imageH = 1080, layoutId = 1, inferTimeMs = 10000.0, personScore = 0.999,
        bbox = doubleArrayOf(-40000.0, 0.5, 1919.49, 40000.0), flags = 7, keypoints = DoubleArray(3 * n) { it * 1.5 },
    )

    @Test
    fun frameRoundTripFull133() {
        val p = frame(133)
        val b = Kfv1.encodeFrame(p)
        assertEquals(56 + 133 * 5, b.size) // 721 bytes: fits one UDP datagram
        val d = Kfv1.decode(b) as FramePacket
        assertEquals(p.deviceId, d.deviceId)
        assertEquals("edcba98765432110", DeviceId.toHex(d.deviceId))
        assertEquals(0xFFFF_FFFFL, d.frameSeq)
        assertEquals(0xFFFF_FFFFL, d.exposureNs)
        assertEquals(1920, d.imageW)
        assertEquals(6553.5, d.inferTimeMs, 1e-9) // clamped to u16
        assertEquals(0.999, d.personScore, 1e-9)
        assertArrayEquals(doubleArrayOf(-32768.0, 1.0, 1919.0, 32767.0), d.bbox, 0.0)
        assertEquals(7, d.flags)
        assertEquals(133, d.numKpts)
        assertArrayEquals(b, Kfv1.encodeFrame(d))
    }

    @Test
    fun receiversIgnoreBadDatagrams() {
        val good = Kfv1.encodePing(SyncPing(1, 2))
        assertTrue(Kfv1.decode(good) is SyncPing)
        // wrong magic
        assertNull(Kfv1.decode(good.copyOf().also { it[0] = 'X'.code.toByte() }))
        // higher version
        assertNull(Kfv1.decode(good.copyOf().also { it[5] = 2 }))
        // unknown type
        assertNull(Kfv1.decode(good.copyOf().also { it[4] = 0x7F }))
        // wrong length
        assertNull(Kfv1.decode(good.copyOf(19)))
        assertNull(Kfv1.decode(good + byteArrayOf(0)))
        assertNull(Kfv1.decode(ByteArray(3)))
        // frame whose length disagrees with num_kpts
        val f = Kfv1.encodeFrame(frame(5))
        assertNull(Kfv1.decode(f.copyOf(f.size - 1)))
        // JSON: invalid / not an object / too big / bad UTF-8
        assertNull(Kfv1.decode(Kfv1.encodeJson(Kfv1.MSG_STATUS, mapOf("a" to 1)).copyOf(10)))
        val arr = byteArrayOf(0x4B, 0x46, 0x56, 0x31, 0x02, 1, 0, 0) + "[1,2]".toByteArray()
        assertNull(Kfv1.decode(arr))
        val big = byteArrayOf(0x4B, 0x46, 0x56, 0x31, 0x02, 1, 0, 0) + ("{\"a\":\"" + "x".repeat(9000) + "\"}").toByteArray()
        assertNull(Kfv1.decode(big))
        val badUtf8 = byteArrayOf(0x4B, 0x46, 0x56, 0x31, 0x02, 1, 0, 0, '{'.code.toByte(), 0xC3.toByte(), '}'.code.toByte())
        assertNull(Kfv1.decode(badUtf8))
        // decode honours an explicit length (receive buffers are larger than the datagram)
        val buf = ByteArray(Kfv1.MAX_DATAGRAM)
        System.arraycopy(good, 0, buf, 0, good.size)
        assertEquals(SyncPing(1, 2), Kfv1.decode(buf, good.size))
    }

    @Test
    fun jsonMessages() {
        val body = mapOf("cmd" to "set_name", "name" to "Kamera Ö")
        val b = Kfv1.encodeJson(Kfv1.MSG_COMMAND, body, flags = 3)
        val m = Kfv1.decode(b) as JsonMessage
        assertEquals(Kfv1.MSG_COMMAND, m.type)
        assertEquals(3, m.flags)
        assertEquals(body, m.body)
        assertThrows(IllegalArgumentException::class.java) { Kfv1.encodeJson(Kfv1.MSG_FRAME, body) }
        assertThrows(IllegalArgumentException::class.java) {
            Kfv1.encodeJson(Kfv1.MSG_STATUS, mapOf("x" to "y".repeat(9000)))
        }
    }

    @Test
    fun deviceIds() {
        assertEquals("0000000000000001", DeviceId.toHex(1))
        assertEquals("ffffffffffffffff", DeviceId.toHex(-1))
        assertEquals(-1L, DeviceId.parse("FFFFFFFFFFFFFFFF"))
        assertEquals(0x9f3c2a1b7d4e5f60uL.toLong(), DeviceId.parse("9f3c2a1b7d4e5f60"))
        assertNull(DeviceId.parse("xyz"))
        assertNull(DeviceId.parse("1".repeat(17)))
        val r = DeviceId.random()
        assertEquals(r, DeviceId.parse(DeviceId.toHex(r)))
    }

    @Test
    fun deviceIdFromAndroidId() {
        // First 8 bytes of SHA-256("kifive.device_id:" + the lowercase ANDROID_ID), big-endian.
        val md = java.security.MessageDigest.getInstance("SHA-256").digest("kifive.device_id:4f2a9c1e7b3d5a60".toByteArray())
        val hex = md.take(8).joinToString("") { "%02x".format(it) }
        assertEquals(hex, DeviceId.toHex(DeviceId.fromAndroidId("4f2a9c1e7b3d5a60")!!))
        assertEquals(DeviceId.fromAndroidId("4f2a9c1e7b3d5a60"), DeviceId.fromAndroidId(" 4F2A9C1E7B3D5A60 "))
        assertNotEquals(DeviceId.fromAndroidId("4f2a9c1e7b3d5a60"), DeviceId.fromAndroidId("4f2a9c1e7b3d5a61"))
        assertNull(DeviceId.fromAndroidId(null))
        assertNull(DeviceId.fromAndroidId(""))
        assertNull(DeviceId.fromAndroidId("0000000000000000"))
    }

    @Test
    fun pongBuilder() {
        val ping = Kfv1.encodePing(SyncPing(seq = 0xFFFF_FFFEL, tHubSendNs = -5))
        val b = PongBuilder(0x0102030405060708L)
        assertFalse(b.prepare(ping, 19, 0))
        assertFalse(b.prepare(Kfv1.encodePong(SyncPong(1, 1, 1, 1, 1)), 44, 0))
        assertTrue(b.prepare(ping, ping.size, 111))
        b.stampSend(222)
        val pong = Kfv1.decode(b.bytes) as SyncPong
        assertEquals(SyncPong(0x0102030405060708L, 0xFFFF_FFFEL, -5, 111, 222), pong)
        assertEquals(-5L, b.hubSendNs)
        assertTrue(b.prepare(Kfv1.encodePing(SyncPing(seq = 1, tHubSendNs = 0x7123_4567_89AB_CDEFL)), 20, 0))
        assertEquals(0x7123_4567_89AB_CDEFL, b.hubSendNs)
        b.setDeviceId(9)
        assertEquals(9L, ByteBuffer.wrap(b.bytes, 8, 8).order(ByteOrder.LITTLE_ENDIAN).long)
    }
}
