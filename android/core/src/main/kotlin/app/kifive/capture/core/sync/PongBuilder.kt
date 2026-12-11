package app.kifive.capture.core.sync

import app.kifive.capture.core.protocol.Kfv1

/**
 * Builds SYNC_PONG answers to SYNC_PING (SPEC 4.5) with no allocation per ping.
 *
 * Timing matters (the hub's clock model takes the round-trip midpoint), so the protocol wants
 * `t_phone_recv_ns` taken as soon as the datagram has been read and `t_phone_send_ns`
 * **immediately before `send()`**. Usage on the UDP receive thread:
 *
 * ```
 * val tRecv = SystemClock.elapsedRealtimeNanos()      // right after receive()
 * if (pong.prepare(buf, len, tRecv)) {
 *     pong.stampSend(SystemClock.elapsedRealtimeNanos())
 *     socket.send(packet(pong.bytes))
 * }
 * ```
 *
 * Not thread-safe: use one instance per receive thread.
 */
class PongBuilder(deviceId: Long) {
    /** The 44-byte SYNC_PONG datagram (valid after [prepare] + [stampSend]). */
    val bytes = ByteArray(Kfv1.SYNC_PONG_SIZE)

    init {
        System.arraycopy(Kfv1.MAGIC, 0, bytes, 0, 4)
        bytes[4] = Kfv1.MSG_SYNC_PONG.toByte()
        bytes[5] = Kfv1.VERSION.toByte()
        bytes[6] = 0
        bytes[7] = 0
        putLong(8, deviceId)
    }

    /** Change the device id written into subsequent pongs. */
    fun setDeviceId(deviceId: Long) = putLong(8, deviceId)

    /**
     * If the first [length] bytes of [data] are a valid SYNC_PING, copy its `seq` and
     * `t_hub_send_ns` into the pong, stamp [tPhoneRecvNs] and return true.
     */
    fun prepare(data: ByteArray, length: Int, tPhoneRecvNs: Long): Boolean {
        if (length != Kfv1.SYNC_PING_SIZE) return false
        for (i in 0 until 4) if (data[i] != Kfv1.MAGIC[i]) return false
        if ((data[4].toInt() and 0xFF) != Kfv1.MSG_SYNC_PING) return false
        val ver = data[5].toInt() and 0xFF
        if (ver < 1 || ver > Kfv1.VERSION) return false
        // ping: seq u32 @8, t_hub_send i64 @12  ->  pong: seq @16, t_hub_send @20
        System.arraycopy(data, 8, bytes, 16, 4)
        System.arraycopy(data, 12, bytes, 20, 8)
        putLong(28, tPhoneRecvNs)
        return true
    }

    /** Stamp `t_phone_send_ns`; call immediately before sending [bytes]. */
    fun stampSend(tPhoneSendNs: Long) = putLong(36, tPhoneSendNs)

    /** `t_hub_send_ns` of the last prepared ping (for [HubTimeEstimator]). */
    val hubSendNs: Long get() = getLong(20)

    private fun getLong(off: Int): Long {
        var x = 0L
        for (i in 7 downTo 0) x = (x shl 8) or (bytes[off + i].toLong() and 0xFF)
        return x
    }

    private fun putLong(off: Int, v: Long) {
        var x = v
        for (i in 0 until 8) {
            bytes[off + i] = (x and 0xFF).toByte()
            x = x ushr 8
        }
    }
}
