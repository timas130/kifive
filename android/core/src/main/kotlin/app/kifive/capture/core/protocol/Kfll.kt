package app.kifive.capture.core.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.CRC32

/**
 * KFLL hub -> Unreal Live Link stream (SPEC section 10).
 *
 * The phone never sends KFLL; this codec exists so that the shared golden vectors in
 * `protocol/testvectors` are checked by every code base (and for debugging tools that want to
 * listen to the hub's output on a phone). Little-endian; strings are UTF-8 with a length
 * prefix (u16 for the subject name, u8 for bone/curve names).
 */
object Kfll {
    val MAGIC = byteArrayOf(0x4B, 0x46, 0x4C, 0x4C) // "KFLL"
    const val TYPE_STATIC = 1
    const val TYPE_FRAME = 2
    const val VERSION = 1

    const val ROLE_ANIMATION = 0
    const val ROLE_BASIC = 1

    data class Bone(val name: String, val parent: Int)

    data class Static(
        val subject: String,
        val role: Int,
        val bones: List<Bone>,
        val curves: List<String>,
        /** CRC-32 of everything after the static_id field; filled in by [encodeStatic]. */
        val staticId: Long = 0,
    )

    class Frame(
        val subject: String,
        val staticId: Long,
        val frameSeq: Long,
        val timestampS: Double,
        /** num_bones x 7 (tx, ty, tz, qx, qy, qz, qw), parent-relative, Unreal frame, cm. */
        val transforms: FloatArray,
        val curves: FloatArray,
    ) {
        val numBones: Int get() = transforms.size / 7
    }

    private fun str8(bb: ByteBuffer, s: String) {
        val b = s.toByteArray(Charsets.UTF_8)
        require(b.size <= 0xFF) { "name too long: $s" }
        bb.put(b.size.toByte()).put(b)
    }

    private fun str16(bb: ByteBuffer, s: String) {
        val b = s.toByteArray(Charsets.UTF_8)
        require(b.size <= 0xFFFF) { "subject too long" }
        bb.putShort(b.size.toShort()).put(b)
    }

    private fun header(bb: ByteBuffer, type: Int) {
        bb.put(MAGIC).put(type.toByte()).put(VERSION.toByte()).putShort(0)
    }

    /** Encode STATIC and return `(packet, static_id)`. */
    fun encodeStatic(s: Static): Pair<ByteArray, Long> {
        val rest = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN)
        rest.put(s.role.toByte())
        rest.putShort(s.bones.size.toShort())
        for (b in s.bones) {
            str8(rest, b.name)
            rest.putShort(b.parent.toShort())
        }
        rest.putShort(s.curves.size.toShort())
        for (c in s.curves) str8(rest, c)
        val restBytes = rest.array().copyOf(rest.position())
        val crc = CRC32().apply { update(restBytes) }.value
        val subj = s.subject.toByteArray(Charsets.UTF_8)
        val out = ByteBuffer.allocate(8 + 2 + subj.size + 4 + restBytes.size).order(ByteOrder.LITTLE_ENDIAN)
        header(out, TYPE_STATIC)
        str16(out, s.subject)
        out.putInt(crc.toInt())
        out.put(restBytes)
        return out.array() to crc
    }

    fun encodeFrame(f: Frame): ByteArray {
        val subj = f.subject.toByteArray(Charsets.UTF_8)
        val nb = f.numBones
        val out = ByteBuffer.allocate(8 + 2 + subj.size + 4 + 4 + 8 + 2 + nb * 28 + 2 + 4 * f.curves.size)
            .order(ByteOrder.LITTLE_ENDIAN)
        header(out, TYPE_FRAME)
        str16(out, f.subject)
        out.putInt(f.staticId.toInt())
        out.putInt(f.frameSeq.toInt())
        out.putDouble(f.timestampS)
        out.putShort(nb.toShort())
        for (v in f.transforms) out.putFloat(v)
        out.putShort(f.curves.size.toShort())
        for (v in f.curves) out.putFloat(v)
        return out.array()
    }

    /** Decode a KFLL datagram (STATIC -> [Static], FRAME -> [Frame]); null if malformed. */
    fun decode(data: ByteArray): Any? {
        if (data.size < 8) return null
        for (i in 0 until 4) if (data[i] != MAGIC[i]) return null
        if ((data[5].toInt() and 0xFF) != VERSION) return null
        val bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        bb.position(8)
        return try {
            when (data[4].toInt() and 0xFF) {
                TYPE_STATIC -> {
                    val subject = readStr16(bb)
                    val staticId = bb.int.toLong() and 0xFFFFFFFFL
                    val restStart = bb.position()
                    val role = bb.get().toInt() and 0xFF
                    val nb = bb.short.toInt() and 0xFFFF
                    val bones = List(nb) { Bone(readStr8(bb), bb.short.toInt()) }
                    val nc = bb.short.toInt() and 0xFFFF
                    val curves = List(nc) { readStr8(bb) }
                    if (bb.remaining() != 0) return null
                    val crc = CRC32().apply { update(data, restStart, data.size - restStart) }.value
                    if (crc != staticId) return null
                    Static(subject, role, bones, curves, staticId)
                }
                TYPE_FRAME -> {
                    val subject = readStr16(bb)
                    val staticId = bb.int.toLong() and 0xFFFFFFFFL
                    val seq = bb.int.toLong() and 0xFFFFFFFFL
                    val ts = bb.double
                    val nb = bb.short.toInt() and 0xFFFF
                    val tr = FloatArray(nb * 7) { bb.float }
                    val nc = bb.short.toInt() and 0xFFFF
                    val cv = FloatArray(nc) { bb.float }
                    if (bb.remaining() != 0) return null
                    Frame(subject, staticId, seq, ts, tr, cv)
                }
                else -> null
            }
        } catch (e: java.nio.BufferUnderflowException) {
            null
        }
    }

    private fun readStr8(bb: ByteBuffer): String {
        val n = bb.get().toInt() and 0xFF
        val b = ByteArray(n).also { bb.get(it) }
        return String(b, Charsets.UTF_8)
    }

    private fun readStr16(bb: ByteBuffer): String {
        val n = bb.short.toInt() and 0xFFFF
        val b = ByteArray(n).also { bb.get(it) }
        return String(b, Charsets.UTF_8)
    }
}
