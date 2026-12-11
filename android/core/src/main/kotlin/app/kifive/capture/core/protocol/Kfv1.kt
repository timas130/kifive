package app.kifive.capture.core.protocol

import app.kifive.capture.core.json.Json
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.floor

/**
 * KFV1 phone <-> hub UDP protocol (SPEC section 4), byte for byte.
 *
 * Every datagram starts with the 8-byte header `magic 'KFV1' | type u8 | version u8 (=1) |
 * flags u16`, all little-endian. [decode] returns null for anything a receiver must ignore
 * (wrong magic, unknown type, higher version, malformed body). Quantisation always rounds half
 * up with `floor(v + 0.5)` (SPEC 4.2), never banker's rounding.
 */
object Kfv1 {
    val MAGIC = byteArrayOf(0x4B, 0x46, 0x56, 0x31) // "KFV1"
    const val VERSION = 1
    const val HEADER_SIZE = 8

    const val MSG_HELLO = 0x01
    const val MSG_STATUS = 0x02
    const val MSG_CONFIG = 0x03
    const val MSG_COMMAND = 0x04
    const val MSG_FRAME = 0x10
    const val MSG_SYNC_PING = 0x20
    const val MSG_SYNC_PONG = 0x21
    const val MSG_BEACON = 0x30

    val JSON_TYPES = setOf(MSG_HELLO, MSG_STATUS, MSG_CONFIG, MSG_COMMAND, MSG_BEACON)

    /** FRAME flags (SPEC 4.2). */
    const val FLAG_PERSON = 1 shl 0
    const val FLAG_TS_REALTIME = 1 shl 1
    const val FLAG_ROTATED_CROP = 1 shl 2
    /** capture_ts_ns was converted to the elapsedRealtime base from an UNKNOWN (uptime) sensor timestamp. */
    const val FLAG_TS_CONVERTED = 1 shl 3

    /** Ports (SPEC 3). */
    const val PORT_UDP = 39500
    const val PORT_BEACON = 39501
    const val PORT_HTTP = 39580

    /** JSON bodies are at most 8 KiB (SPEC 4.1). */
    const val MAX_JSON_BYTES = 8192

    const val FRAME_HEADER_SIZE = 56
    const val FRAME_KPT_SIZE = 5
    const val SYNC_PING_SIZE = 20
    const val SYNC_PONG_SIZE = 44

    /** Largest datagram we ever need to receive (JSON max + header, with headroom). */
    const val MAX_DATAGRAM = 16 * 1024

    // ---------------------------------------------------------------------------------------
    // quantisation helpers (SPEC 4.2)
    // ---------------------------------------------------------------------------------------

    /** `floor(v + 0.5)` clamped to [lo, hi]; non-finite values encode as 0. */
    fun roundHalfUpClamp(v: Double, lo: Long, hi: Long): Long {
        if (!v.isFinite()) return 0
        val r = floor(v + 0.5)
        return when {
            r < lo -> lo
            r > hi -> hi
            else -> r.toLong()
        }
    }

    /** Pixel coordinate -> i16 in 1/8 px units: `clamp(floor(x*8 + 0.5), -32768, 32767)`. */
    fun quantizeXy(x: Double): Short = roundHalfUpClamp(x * 8.0, -32768, 32767).toInt().toShort()

    /** Confidence -> u8: `clamp(floor(clamp(c,0,1)*255 + 0.5), 0, 255)`. */
    fun quantizeConf(c: Double): Int {
        if (!c.isFinite()) return 0
        val cc = if (c < 0.0) 0.0 else if (c > 1.0) 1.0 else c
        return roundHalfUpClamp(cc * 255.0, 0, 255).toInt()
    }

    // ---------------------------------------------------------------------------------------
    // encode
    // ---------------------------------------------------------------------------------------

    private fun header(bb: ByteBuffer, type: Int, flags: Int) {
        bb.put(MAGIC)
        bb.put(type.toByte())
        bb.put(VERSION.toByte())
        bb.putShort((flags and 0xFFFF).toShort())
    }

    /** Size in bytes of a FRAME with [numKpts] keypoints. */
    fun frameSize(numKpts: Int): Int = FRAME_HEADER_SIZE + FRAME_KPT_SIZE * numKpts

    /**
     * Encode a FRAME into [out] starting at index 0 (no allocation; [out] must hold
     * [frameSize] bytes). Returns the number of bytes written.
     */
    fun encodeFrameInto(p: FramePacket, out: ByteArray): Int {
        val nk = p.numKpts
        require(nk in 0..0xFFFF) { "too many keypoints: $nk" }
        val size = frameSize(nk)
        require(out.size >= size) { "buffer too small: ${out.size} < $size" }
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        header(bb, MSG_FRAME, p.flags)
        bb.putLong(p.deviceId)
        bb.putInt(p.frameSeq.toInt())
        bb.putLong(p.captureTsNs)
        bb.putInt(p.exposureNs.toInt())
        bb.putInt(p.rollingSkewNs.toInt())
        bb.putShort(p.imageW.toShort())
        bb.putShort(p.imageH.toShort())
        bb.put(p.layoutId.toByte())
        bb.put(0) // reserved
        bb.putShort(nk.toShort())
        bb.putShort(roundHalfUpClamp(p.inferTimeMs * 10.0, 0, 0xFFFF).toInt().toShort())
        bb.putShort(roundHalfUpClamp(p.personScore * 1000.0, 0, 1000).toInt().toShort())
        for (i in 0 until 4) bb.putShort(roundHalfUpClamp(p.bbox[i], -32768, 32767).toInt().toShort())
        val k = p.keypoints
        for (i in 0 until nk) {
            bb.putShort(quantizeXy(k[3 * i]))
            bb.putShort(quantizeXy(k[3 * i + 1]))
            bb.put(quantizeConf(k[3 * i + 2]).toByte())
        }
        return size
    }

    fun encodeFrame(p: FramePacket): ByteArray = ByteArray(frameSize(p.numKpts)).also { encodeFrameInto(p, it) }

    fun encodePing(p: SyncPing): ByteArray {
        val bb = ByteBuffer.allocate(SYNC_PING_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        header(bb, MSG_SYNC_PING, 0)
        bb.putInt(p.seq.toInt())
        bb.putLong(p.tHubSendNs)
        return bb.array()
    }

    fun encodePong(p: SyncPong): ByteArray {
        val out = ByteArray(SYNC_PONG_SIZE)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        header(bb, MSG_SYNC_PONG, 0)
        bb.putLong(p.deviceId)
        bb.putInt(p.seq.toInt())
        bb.putLong(p.tHubSendNs)
        bb.putLong(p.tPhoneRecvNs)
        bb.putLong(p.tPhoneSendNs)
        return out
    }

    /**
     * Header + compact UTF-8 JSON with sorted keys (identical bytes to the hub's
     * `encode_json`). Throws if the body exceeds 8 KiB or the type does not carry JSON.
     */
    fun encodeJson(type: Int, body: Map<String, Any?>, flags: Int = 0): ByteArray {
        require(type in JSON_TYPES) { "message type 0x%02x does not carry JSON".format(type) }
        val payload = Json.toBytes(body)
        require(payload.size <= MAX_JSON_BYTES) { "JSON body of ${payload.size} bytes exceeds $MAX_JSON_BYTES" }
        val out = ByteArray(HEADER_SIZE + payload.size)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        header(bb, type, flags)
        bb.put(payload)
        return out
    }

    // ---------------------------------------------------------------------------------------
    // decode
    // ---------------------------------------------------------------------------------------

    /** `(type, version, flags)` of a KFV1 datagram, or null if it is not one. */
    fun decodeHeader(data: ByteArray, length: Int = data.size): Header? {
        if (length < HEADER_SIZE) return null
        for (i in 0 until 4) if (data[i] != MAGIC[i]) return null
        val type = data[4].toInt() and 0xFF
        val version = data[5].toInt() and 0xFF
        val flags = (data[6].toInt() and 0xFF) or ((data[7].toInt() and 0xFF) shl 8)
        return Header(type, version, flags)
    }

    /**
     * Decode one datagram (the first [length] bytes of [data]); null for anything a receiver
     * must ignore. FRAME packets are checked structurally (length = 56 + 5 * num_kpts).
     */
    fun decode(data: ByteArray, length: Int = data.size): Kfv1Message? {
        val h = decodeHeader(data, length) ?: return null
        if (h.version > VERSION || h.version < 1) return null
        val bb = ByteBuffer.wrap(data, 0, length).order(ByteOrder.LITTLE_ENDIAN)
        bb.position(HEADER_SIZE)
        return when (h.type) {
            MSG_FRAME -> decodeFrame(bb, length, h.flags)
            MSG_SYNC_PING -> {
                if (length != SYNC_PING_SIZE) return null
                SyncPing(seq = bb.int.toLong() and 0xFFFFFFFFL, tHubSendNs = bb.long)
            }
            MSG_SYNC_PONG -> {
                if (length != SYNC_PONG_SIZE) return null
                SyncPong(
                    deviceId = bb.long, seq = bb.int.toLong() and 0xFFFFFFFFL, tHubSendNs = bb.long,
                    tPhoneRecvNs = bb.long, tPhoneSendNs = bb.long,
                )
            }
            in JSON_TYPES -> {
                val n = length - HEADER_SIZE
                if (n > MAX_JSON_BYTES) return null
                val text = try {
                    val dec = Charsets.UTF_8.newDecoder()
                    dec.decode(ByteBuffer.wrap(data, HEADER_SIZE, n)).toString()
                } catch (e: java.nio.charset.CharacterCodingException) {
                    return null
                }
                val obj = Json.parseObjectOrNull(text) ?: return null
                JsonMessage(h.type, obj, h.flags)
            }
            else -> null
        }
    }

    private fun decodeFrame(bb: ByteBuffer, length: Int, flags: Int): FramePacket? {
        if (length < FRAME_HEADER_SIZE) return null
        val dev = bb.long
        val seq = bb.int.toLong() and 0xFFFFFFFFL
        val ts = bb.long
        val exp = bb.int.toLong() and 0xFFFFFFFFL
        val skew = bb.int.toLong() and 0xFFFFFFFFL
        val w = bb.short.toInt() and 0xFFFF
        val h = bb.short.toInt() and 0xFFFF
        val layout = bb.get().toInt() and 0xFF
        bb.get() // reserved
        val nk = bb.short.toInt() and 0xFFFF
        val infer = bb.short.toInt() and 0xFFFF
        val scoreQ = bb.short.toInt() and 0xFFFF
        val bbox = DoubleArray(4) { bb.short.toDouble() }
        if (length != frameSize(nk)) return null
        val k = DoubleArray(3 * nk)
        for (i in 0 until nk) {
            k[3 * i] = bb.short / 8.0
            k[3 * i + 1] = bb.short / 8.0
            k[3 * i + 2] = (bb.get().toInt() and 0xFF) / 255.0
        }
        return FramePacket(
            deviceId = dev, frameSeq = seq, captureTsNs = ts, exposureNs = exp, rollingSkewNs = skew,
            imageW = w, imageH = h, layoutId = layout, inferTimeMs = infer / 10.0,
            personScore = scoreQ / 1000.0, bbox = bbox, flags = flags, keypoints = k,
        )
    }

    data class Header(val type: Int, val version: Int, val flags: Int)
}

/** Any decoded KFV1 message. */
sealed interface Kfv1Message

/**
 * FRAME (0x10). [keypoints] holds `numKpts x (x, y, conf)` with x/y in image pixels of the raw
 * ImageReader frame and conf in [0, 1]; [bbox] is (x1, y1, x2, y2) in pixels.
 * [deviceId] is the u64 as a (possibly negative) Long; see [DeviceId].
 */
class FramePacket(
    val deviceId: Long,
    val frameSeq: Long,
    val captureTsNs: Long,
    val exposureNs: Long,
    val rollingSkewNs: Long,
    val imageW: Int,
    val imageH: Int,
    val layoutId: Int,
    val inferTimeMs: Double,
    val personScore: Double,
    val bbox: DoubleArray,
    val flags: Int,
    val keypoints: DoubleArray,
) : Kfv1Message {
    init {
        require(bbox.size == 4) { "bbox must have 4 values" }
        require(keypoints.size % 3 == 0) { "keypoints must be K x 3" }
    }

    val numKpts: Int get() = keypoints.size / 3

    /** Middle of exposure and of the rolling-shutter readout, phone clock (SPEC 2.2). */
    val effectiveTsNs: Long get() = captureTsNs + exposureNs / 2 + rollingSkewNs / 2
}

/** SYNC_PING (0x20), hub -> phone. */
data class SyncPing(val seq: Long, val tHubSendNs: Long) : Kfv1Message

/** SYNC_PONG (0x21), phone -> hub. */
data class SyncPong(
    val deviceId: Long,
    val seq: Long,
    val tHubSendNs: Long,
    val tPhoneRecvNs: Long,
    val tPhoneSendNs: Long,
) : Kfv1Message

/** HELLO / STATUS / CONFIG / COMMAND / BEACON with a JSON object body. */
data class JsonMessage(val type: Int, val body: Map<String, Any?>, val flags: Int = 0) : Kfv1Message

/** device_id helpers: u64 <-> 16 lowercase hex chars (SPEC 4.3). */
object DeviceId {
    fun toHex(id: Long): String {
        val s = java.lang.Long.toHexString(id)
        return if (s.length >= 16) s else "0".repeat(16 - s.length) + s
    }

    /** Parse 16 (or fewer) hex chars; null if invalid. */
    fun parse(hex: String): Long? {
        val t = hex.trim().lowercase()
        if (t.isEmpty() || t.length > 16 || t.any { it !in '0'..'9' && it !in 'a'..'f' }) return null
        return java.lang.Long.parseUnsignedLong(t, 16)
    }

    /**
     * The id for Android's `Settings.Secure.ANDROID_ID`, or null if there is none. Since Android 8
     * that value is per device, user and app signing key, and stays the same when the app is
     * uninstalled and installed again. Every kifive APK is signed with one key
     * (android/signing/), so a reinstalled phone keeps its id and the hub's calibration of it.
     * Hashed, so the raw value never leaves the phone.
     */
    fun fromAndroidId(androidId: String?): Long? {
        val a = androidId?.trim()?.lowercase()
        if (a.isNullOrEmpty() || a.all { it == '0' }) return null
        val h = java.security.MessageDigest.getInstance("SHA-256").digest("kifive.device_id:$a".toByteArray())
        var v = 0L
        for (i in 0 until 8) v = (v shl 8) or (h[i].toLong() and 0xFF)
        return v.takeIf { it != 0L }
    }

    /** A fresh random non-zero id. */
    fun random(rng: java.util.Random = java.security.SecureRandom()): Long {
        var v: Long
        do v = rng.nextLong() while (v == 0L)
        return v
    }
}
