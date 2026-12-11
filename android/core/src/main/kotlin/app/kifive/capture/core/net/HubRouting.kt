package app.kifive.capture.core.net

/**
 * Which local network carries the hub traffic. Android sends unbound sockets over the default
 * network; on a studio router without internet access a phone with mobile data keeps cellular
 * as the default, so HELLO / FRAME / HTTP to the hub's private address would leave over
 * cellular. The app binds its traffic to the network this picks (fed from ConnectivityManager).
 */
object LanRoute {
    enum class Transport { WIFI, ETHERNET }

    /** A local network: its handle, transport and on-link prefixes `(address bytes, prefix length)`. */
    class Candidate<N>(val network: N, val transport: Transport, val prefixes: List<Pair<ByteArray, Int>>)

    /** True if [addr] is inside `prefix/len` (same address family). */
    fun inPrefix(addr: ByteArray, prefix: ByteArray, len: Int): Boolean {
        if (addr.size != prefix.size || len < 0 || len > 8 * addr.size) return false
        var bits = len
        var i = 0
        while (bits > 0) {
            val mask = if (bits >= 8) 0xFF else (0xFF shl (8 - bits)) and 0xFF
            if ((addr[i].toInt() and mask) != (prefix[i].toInt() and mask)) return false
            bits -= 8
            i++
        }
        return true
    }

    /** RFC 1918 / link-local IPv4, unique-local / link-local IPv6: an address that is never on the internet. */
    fun isPrivate(addr: ByteArray): Boolean {
        val b0 = addr[0].toInt() and 0xFF
        val b1 = if (addr.size > 1) addr[1].toInt() and 0xFF else 0
        return when (addr.size) {
            4 -> b0 == 10 || (b0 == 172 && b1 in 16..31) || (b0 == 192 && b1 == 168) || (b0 == 169 && b1 == 254)
            16 -> (b0 and 0xFE) == 0xFC || (b0 == 0xFE && (b1 and 0xC0) == 0x80)
            else -> false
        }
    }

    /**
     * The network for a hub at [hub] (address bytes): the candidate with an on-link prefix
     * containing it; for another private address the first Wi-Fi (else Ethernet) network (a
     * routed LAN); null for public or VPN addresses (normal routing) and without candidates.
     */
    fun <N> choose(hub: ByteArray, candidates: List<Candidate<N>>): N? {
        candidates.firstOrNull { c -> c.prefixes.any { (p, len) -> inPrefix(hub, p, len) } }?.let { return it.network }
        if (!isPrivate(hub)) return null
        return (candidates.firstOrNull { it.transport == Transport.WIFI } ?: candidates.firstOrNull())?.network
    }
}

/** Which discovered hub the phone connects to without being asked. */
object HubChoice {
    /** A discovered hub: its hub_id and whether its beacon address is the link's current target. */
    class Seen(val hubId: String, val isTarget: Boolean)

    /**
     * Index into [hubs] of the hub to connect to, or -1:
     * * no target: the hub last configured by ([lastHubId]), or the only hub when none was used
     *   yet (discovery mode only: a manual address is resolved instead);
     * * target set but the hub has been silent ([stale]): the last hub when it now beacons from
     *   another address (new DHCP lease, hub PC moved to another network), manual address or not;
     * * otherwise none.
     */
    fun pick(
        hasTarget: Boolean, stale: Boolean, autoConnect: Boolean, manualHost: Boolean, lastHubId: String, hubs: List<Seen>,
    ): Int {
        if (!autoConnect) return -1
        if (!hasTarget) {
            if (manualHost) return -1
            val i = hubs.indexOfFirst { it.hubId == lastHubId }
            return if (i >= 0) i else if (lastHubId.isEmpty() && hubs.size == 1) 0 else -1
        }
        if (!stale || lastHubId.isEmpty()) return -1
        return hubs.indexOfFirst { it.hubId == lastHubId && !it.isTarget }
    }
}
