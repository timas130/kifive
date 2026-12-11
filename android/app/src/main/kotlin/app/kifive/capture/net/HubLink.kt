package app.kifive.capture.net

import android.os.SystemClock
import android.util.Log
import app.kifive.capture.core.messages.HubCommand
import app.kifive.capture.core.messages.HubConfig
import app.kifive.capture.core.protocol.JsonMessage
import app.kifive.capture.core.protocol.Kfv1
import app.kifive.capture.core.sync.HubTimeEstimator
import app.kifive.capture.core.sync.PongBuilder
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetSocketAddress
import java.net.SocketException
import java.net.SocketTimeoutException

/**
 * The phone's single UDP socket to the hub (SPEC 3, 4): an ephemeral local port used for every
 * datagram in both directions (HELLO/STATUS/FRAME/SYNC_PONG out, CONFIG/COMMAND/SYNC_PING in).
 *
 * SYNC_PING is answered **on the receive thread** right away: `t_phone_recv_ns` is taken
 * immediately after `receive()` returns and `t_phone_send_ns` immediately before `send()`,
 * both with `SystemClock.elapsedRealtimeNanos()` (the Camera2 REALTIME timestamp base). Each
 * ping also feeds [hubClock] (the hub's time as the phone sees it, for synchronised calibration
 * uploads). CONFIG / COMMAND are handed to [Listener] (also on the receive thread; keep it short).
 *
 * [send] may be called from any thread except the main thread (Android throws
 * NetworkOnMainThreadException for a datagram to an address); it never throws.
 */
class HubLink(deviceId: Long, private val listener: Listener) {
    interface Listener {
        fun onConfig(config: HubConfig, raw: Map<String, Any?>)
        fun onCommand(command: HubCommand)
    }

    @Volatile
    var target: InetSocketAddress? = null
        private set

    /** elapsedRealtime (ms) of the last datagram from the hub, 0 = never. */
    @Volatile
    var lastRxMs: Long = 0
        private set

    @Volatile
    var pings: Long = 0
        private set

    @Volatile
    var sendErrors: Long = 0
        private set

    /** The hub's clock estimated from its pings (reset when the target changes). */
    val hubClock = HubTimeEstimator()

    /** elapsedRealtime (ms) when the current target was set. */
    @Volatile
    private var targetSinceMs: Long = 0

    private val pong = PongBuilder(deviceId)
    @Volatile
    private var socket: DatagramSocket? = null
    @Volatile
    private var running = false
    private var thread: Thread? = null

    fun setDeviceId(id: Long) = synchronized(pong) { pong.setDeviceId(id) }

    /** Point the link at a hub (resolved address) or disconnect (null). */
    fun setTarget(addr: InetSocketAddress?) {
        if (addr != target) hubClock.reset()
        target = addr
        lastRxMs = 0
        targetSinceMs = SystemClock.elapsedRealtime()
    }

    /** ms since the hub last sent anything (or since the target was set, if it never did). */
    fun silentForMs(nowMs: Long): Long = nowMs - (lastRxMs.takeIf { it != 0L } ?: targetSinceMs)

    /** Drop the socket; the next send/receive opens a new one (on the network the process is bound to now). */
    fun resetSocket() = recreate()

    @Synchronized
    fun start() {
        if (running) return
        running = true
        thread = Thread({ receiveLoop() }, "kf-udp-rx").apply {
            priority = Thread.MAX_PRIORITY
            isDaemon = true
            start()
        }
    }

    @Synchronized
    fun stop() {
        running = false
        socket?.close()
        socket = null
        thread?.interrupt()
        thread = null
    }

    private fun ensureSocket(): DatagramSocket {
        socket?.let { if (!it.isClosed) return it }
        synchronized(this) {
            socket?.let { if (!it.isClosed) return it }
            val s = DatagramSocket() // ephemeral port, all interfaces
            s.soTimeout = 500
            s.receiveBufferSize = 64 * 1024
            s.sendBufferSize = 256 * 1024
            socket = s
            return s
        }
    }

    /** Send [len] bytes of [data] to the hub; false when there is no hub or the send failed. */
    fun send(data: ByteArray, len: Int = data.size): Boolean {
        val t = target ?: return false
        return try {
            ensureSocket().send(DatagramPacket(data, 0, len, t))
            true
        } catch (e: IOException) {
            sendErrors++
            if (sendErrors % 100 == 1L) Log.w(TAG, "send failed: ${e.message}")
            if (e is SocketException) recreate()
            false
        } catch (e: RuntimeException) {
            sendErrors++
            Log.e(TAG, "send failed", e)
            false
        }
    }

    private fun recreate() = synchronized(this) {
        socket?.close()
        socket = null
    }

    private fun receiveLoop() {
        val buf = ByteArray(Kfv1.MAX_DATAGRAM)
        val pkt = DatagramPacket(buf, buf.size)
        while (running) {
            val s = try {
                ensureSocket()
            } catch (e: SocketException) {
                Log.w(TAG, "cannot open UDP socket: ${e.message}")
                SystemClock.sleep(1000)
                continue
            }
            try {
                pkt.setData(buf, 0, buf.size)
                s.receive(pkt)
                val tRecv = SystemClock.elapsedRealtimeNanos()
                val t = target ?: continue
                // only the hub we talk to (it replies from its fixed port 39500)
                if (pkt.address != t.address) continue
                val len = pkt.length
                synchronized(pong) {
                    if (pong.prepare(buf, len, tRecv)) {
                        pong.stampSend(SystemClock.elapsedRealtimeNanos())
                        s.send(DatagramPacket(pong.bytes, 0, pong.bytes.size, pkt.socketAddress))
                        hubClock.addPing(pong.hubSendNs, tRecv)
                        pings++
                        lastRxMs = SystemClock.elapsedRealtime()
                        return@synchronized
                    }
                    when (val m = Kfv1.decode(buf, len)) {
                        is JsonMessage -> {
                            lastRxMs = SystemClock.elapsedRealtime()
                            when (m.type) {
                                Kfv1.MSG_CONFIG -> listener.onConfig(HubConfig.fromJson(m.body), m.body)
                                Kfv1.MSG_COMMAND -> HubCommand.fromJson(m.body)?.let { listener.onCommand(it) }
                            }
                        }
                        null -> Unit
                        else -> lastRxMs = SystemClock.elapsedRealtime()
                    }
                }
            } catch (_: SocketTimeoutException) {
                // poll running flag
            } catch (e: IOException) {
                // a socket closed by resetSocket() is simply replaced by the next ensureSocket()
                if (running && !s.isClosed) {
                    Log.w(TAG, "receive failed: ${e.message}")
                    recreate()
                    SystemClock.sleep(200)
                }
            } catch (e: RuntimeException) {
                Log.e(TAG, "error handling hub datagram", e)
            }
        }
    }

    companion object {
        const val TAG = "kifive.udp"
    }
}
