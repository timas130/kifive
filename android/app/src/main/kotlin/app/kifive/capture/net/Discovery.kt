package app.kifive.capture.net

import android.content.Context
import android.net.wifi.WifiManager
import android.os.SystemClock
import android.util.Log
import app.kifive.capture.core.messages.Beacon
import app.kifive.capture.core.protocol.JsonMessage
import app.kifive.capture.core.protocol.Kfv1
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.SocketTimeoutException
import java.util.concurrent.ConcurrentHashMap

/** A hub seen through its BEACON. */
data class DiscoveredHub(
    val hubId: String,
    val name: String,
    val address: InetAddress,
    val udpPort: Int,
    val httpPort: Int,
    val lastSeenMs: Long,
) {
    val udpAddress: InetSocketAddress get() = InetSocketAddress(address, udpPort)
    val label: String get() = "$name (${address.hostAddress}:$udpPort)"
}

/**
 * Listens for hub BEACONs on UDP 39501 (SPEC 4.6). Wi-Fi drivers drop broadcast/multicast
 * frames for apps that do not hold a [WifiManager.MulticastLock], so one is held while
 * discovering (and released on [stop] to save battery).
 */
class Discovery(context: Context, private val onChange: (List<DiscoveredHub>) -> Unit) {
    private val wifi = context.applicationContext.getSystemService(WifiManager::class.java)
    private var lock: WifiManager.MulticastLock? = null
    private val hubs = ConcurrentHashMap<String, DiscoveredHub>()
    @Volatile
    private var running = false
    private var socket: DatagramSocket? = null
    private var thread: Thread? = null

    val current: List<DiscoveredHub>
        get() = hubs.values.filter { SystemClock.elapsedRealtime() - it.lastSeenMs < STALE_MS }.sortedBy { it.name }

    @Synchronized
    fun start() {
        if (running) return
        running = true
        try {
            lock = wifi?.createMulticastLock("kifive-discovery")?.apply {
                setReferenceCounted(false)
                acquire()
            }
        } catch (e: SecurityException) {
            Log.w(TAG, "no multicast lock: ${e.message}")
        }
        thread = Thread({ loop() }, "kf-discovery").apply { isDaemon = true; start() }
    }

    @Synchronized
    fun stop() {
        running = false
        socket?.close()
        socket = null
        thread?.interrupt()
        thread = null
        try { lock?.release() } catch (_: Exception) {}
        lock = null
    }

    val isRunning: Boolean get() = running

    /** Close the listening socket; the loop opens a new one (on the network the process is bound to now). */
    @Synchronized
    fun resetSocket() {
        socket?.close()
    }

    private fun loop() {
        val buf = ByteArray(Kfv1.MAX_DATAGRAM)
        while (running) {
            val s = try {
                DatagramSocket(null).apply {
                    reuseAddress = true
                    broadcast = true
                    soTimeout = 1000
                    bind(InetSocketAddress(Kfv1.PORT_BEACON))
                }
            } catch (e: IOException) {
                Log.w(TAG, "cannot bind UDP ${Kfv1.PORT_BEACON}: ${e.message}")
                SystemClock.sleep(2000)
                continue
            }
            synchronized(this) { socket = s }
            try {
                val pkt = DatagramPacket(buf, buf.size)
                while (running) {
                    try {
                        pkt.setData(buf, 0, buf.size)
                        s.receive(pkt)
                    } catch (_: SocketTimeoutException) {
                        prune()
                        continue
                    }
                    val m = Kfv1.decode(buf, pkt.length) as? JsonMessage ?: continue
                    if (m.type != Kfv1.MSG_BEACON) continue
                    val b = Beacon.fromJson(m.body) ?: continue
                    val hub = DiscoveredHub(b.hubId, b.hubName, pkt.address, b.udpPort, b.httpPort, SystemClock.elapsedRealtime())
                    val old = hubs.put(b.hubId, hub)
                    if (old == null || old.address != hub.address || old.name != hub.name || old.udpPort != hub.udpPort) {
                        onChange(current)
                    }
                }
            } catch (e: IOException) {
                if (running && !s.isClosed) Log.w(TAG, "discovery receive failed: ${e.message}")
            } finally {
                s.close()
            }
        }
    }

    private fun prune() {
        val now = SystemClock.elapsedRealtime()
        if (hubs.values.removeIf { now - it.lastSeenMs > STALE_MS }) onChange(current)
    }

    companion object {
        const val TAG = "kifive.discovery"
        const val STALE_MS = 5000L
    }
}
