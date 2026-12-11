package app.kifive.capture.net

import android.content.Context
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.wifi.WifiManager
import android.util.Log
import app.kifive.capture.core.net.LanRoute
import java.net.InetAddress
import java.net.UnknownHostException
import java.util.concurrent.ConcurrentHashMap

/**
 * Keeps the hub traffic on the local network while a hub is targeted.
 *
 * * Routing: Android sends unbound sockets over the *default* network. On a studio router
 *   without internet a phone with mobile data keeps cellular as the default, so HELLO, FRAME,
 *   pongs and HTTP to the hub's private address would leave over cellular and get lost (the
 *   beacons still arrive over Wi-Fi). The process is bound (`bindProcessToNetwork`) to the
 *   Wi-Fi / Ethernet network the hub is on ([LanRoute.choose]); sockets created afterwards
 *   (UDP link, uploads, model downloads, DNS) use it. [onRebound] runs after every change of
 *   that binding so the caller can recreate its long-lived sockets.
 * * Latency: a `WIFI_MODE_FULL_LOW_LATENCY` Wi-Fi lock is held (802.11 power save otherwise
 *   buffers downlink datagrams such as SYNC_PING at the access point for up to a beacon interval).
 *   Android honours it while the app is in the foreground with the screen on.
 */
class HubNetwork(context: Context, private val onRebound: () -> Unit) {
    private val cm = context.getSystemService(ConnectivityManager::class.java)
    private val wifi = context.applicationContext.getSystemService(WifiManager::class.java)
    private val transports = ConcurrentHashMap<Network, LanRoute.Transport>()
    private val links = ConcurrentHashMap<Network, LinkProperties>()
    private var lock: WifiManager.WifiLock? = null
    private var hub: InetAddress? = null

    /** The network the process is bound to for the hub, or null (default routing). */
    @Volatile
    var bound: Network? = null
        private set

    private val callback = object : ConnectivityManager.NetworkCallback() {
        override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
            transports[network] = if (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) LanRoute.Transport.WIFI else LanRoute.Transport.ETHERNET
            update()
        }

        override fun onLinkPropertiesChanged(network: Network, lp: LinkProperties) {
            links[network] = lp
            update()
        }

        override fun onLost(network: Network) {
            transports.remove(network)
            links.remove(network)
            update()
        }
    }

    /** Start tracking the local networks (Wi-Fi and Ethernet, with or without internet access). */
    fun start() {
        val request = NetworkRequest.Builder()
            .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
            .addTransportType(NetworkCapabilities.TRANSPORT_ETHERNET)
            .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            .build()
        try {
            cm?.registerNetworkCallback(request, callback)
        } catch (e: RuntimeException) {
            Log.w(TAG, "cannot track networks: ${e.message}")
        }
    }

    /** A hub at [addr] is the target: route to it over its local network and hold the low-latency lock. */
    @Synchronized
    fun attach(addr: InetAddress) {
        hub = addr
        val l = lock ?: wifi?.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "kifive-hub")?.apply { setReferenceCounted(false) }
        lock = l
        try {
            if (l != null && !l.isHeld) l.acquire()
        } catch (e: RuntimeException) {
            Log.w(TAG, "no low-latency Wi-Fi lock: ${e.message}")
        }
        update()
    }

    /** No hub target any more: default routing, lock released. */
    @Synchronized
    fun detach() {
        hub = null
        try {
            lock?.takeIf { it.isHeld }?.release()
        } catch (e: RuntimeException) {
            Log.w(TAG, "releasing the Wi-Fi lock: ${e.message}")
        }
        update()
    }

    /**
     * Resolve [host] (a hub name or address): the default resolver first, then the DNS of each
     * local network (a LAN-only name is unknown to the mobile network's DNS).
     */
    fun resolve(host: String): InetAddress {
        try {
            return InetAddress.getByName(host)
        } catch (e: UnknownHostException) {
            for (n in transports.keys) {
                try {
                    return n.getByName(host)
                } catch (_: UnknownHostException) {
                }
            }
            throw e
        }
    }

    @Synchronized
    private fun update() {
        val h = hub
        val target = if (h == null) null else LanRoute.choose(h.address, candidates())
        if (target == bound) return
        val ok = cm?.bindProcessToNetwork(target) == true
        if (!ok && target != null) Log.w(TAG, "cannot bind to network $target")
        bound = if (ok) target else null
        Log.i(TAG, "hub traffic ${if (bound != null) "bound to network $bound" else "on the default network"}")
        onRebound()
    }

    private fun candidates(): List<LanRoute.Candidate<Network>> = transports.mapNotNull { (n, t) ->
        val lp = links[n] ?: return@mapNotNull null
        LanRoute.Candidate(n, t, lp.linkAddresses.map { it.address.address to it.prefixLength })
    }

    companion object {
        const val TAG = "kifive.net"
    }
}
