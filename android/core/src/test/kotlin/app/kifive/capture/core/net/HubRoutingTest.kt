package app.kifive.capture.core.net

import app.kifive.capture.core.net.HubChoice.Seen
import app.kifive.capture.core.net.LanRoute.Candidate
import app.kifive.capture.core.net.LanRoute.Transport
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.net.InetAddress

class HubRoutingTest {
    private fun ip(s: String): ByteArray = InetAddress.getByName(s).address

    @Test
    fun prefixes() {
        assertTrue(LanRoute.inPrefix(ip("192.168.1.10"), ip("192.168.1.0"), 24))
        assertFalse(LanRoute.inPrefix(ip("192.168.2.10"), ip("192.168.1.0"), 24))
        assertTrue(LanRoute.inPrefix(ip("10.1.200.3"), ip("10.1.192.0"), 18))
        assertFalse(LanRoute.inPrefix(ip("10.1.128.3"), ip("10.1.192.0"), 18))
        assertTrue(LanRoute.inPrefix(ip("1.2.3.4"), ip("9.9.9.9"), 0))
        assertFalse(LanRoute.inPrefix(ip("fe80::1"), ip("192.168.1.0"), 24)) // other family
        assertTrue(LanRoute.inPrefix(ip("fd00:1::5"), ip("fd00:1::"), 64))
        assertTrue(LanRoute.isPrivate(ip("172.20.0.1")))
        assertTrue(LanRoute.isPrivate(ip("169.254.3.3")))
        assertTrue(LanRoute.isPrivate(ip("fe80::1")))
        assertFalse(LanRoute.isPrivate(ip("100.101.102.103"))) // CGNAT / Tailscale: leave to the VPN
        assertFalse(LanRoute.isPrivate(ip("8.8.8.8")))
    }

    @Test
    fun hubTrafficGoesToTheNetworkTheHubIsOn() {
        val wifi = Candidate("wifi", Transport.WIFI, listOf(ip("192.168.50.23") to 24, ip("fe80::2") to 64))
        val eth = Candidate("eth", Transport.ETHERNET, listOf(ip("10.0.0.7") to 16))
        val both = listOf(eth, wifi)
        // on-link: the network with the matching prefix (also for an Ethernet-attached phone)
        assertEquals("wifi", LanRoute.choose(ip("192.168.50.10"), both))
        assertEquals("eth", LanRoute.choose(ip("10.0.3.1"), both))
        // another private subnet (routed LAN): Wi-Fi first
        assertEquals("wifi", LanRoute.choose(ip("192.168.7.1"), both))
        assertEquals("eth", LanRoute.choose(ip("192.168.7.1"), listOf(eth)))
        // public / VPN addresses: normal routing
        assertNull(LanRoute.choose(ip("100.90.1.2"), both))
        assertNull(LanRoute.choose(ip("192.168.50.10"), emptyList<Candidate<String>>()))
    }

    @Test
    fun autoConnectAndFollowingTheHubToANewAddress() {
        val a = Seen("hubA", isTarget = false)
        val b = Seen("hubB", isTarget = false)
        // no target: last hub, or the only hub
        assertEquals(1, HubChoice.pick(false, false, true, false, "hubB", listOf(a, b)))
        assertEquals(0, HubChoice.pick(false, false, true, false, "", listOf(a)))
        assertEquals(-1, HubChoice.pick(false, false, true, false, "", listOf(a, b)))
        assertEquals(-1, HubChoice.pick(false, false, false, false, "hubA", listOf(a)))  // disconnected by the user
        assertEquals(-1, HubChoice.pick(false, false, true, true, "hubA", listOf(a)))    // manual address: resolved instead

        // connected and healthy: stay
        assertEquals(-1, HubChoice.pick(true, false, true, false, "hubA", listOf(a)))
        // the hub went silent and its beacon now comes from another address: follow it
        assertEquals(0, HubChoice.pick(true, true, true, false, "hubA", listOf(a, b)))
        assertEquals(0, HubChoice.pick(true, true, true, true, "hubA", listOf(a)))     // manual address too
        // ... but not to the address that is already the target, nor to another hub
        assertEquals(-1, HubChoice.pick(true, true, true, false, "hubA", listOf(Seen("hubA", isTarget = true))))
        assertEquals(-1, HubChoice.pick(true, true, true, false, "hubA", listOf(b)))
        assertEquals(-1, HubChoice.pick(true, true, true, false, "", listOf(a)))
    }
}
