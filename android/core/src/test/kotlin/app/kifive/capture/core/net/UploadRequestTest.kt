package app.kifive.capture.core.net

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Test

class UploadRequestTest {
    @Test
    fun calibUploadCarriesTheSlotAsDecimalInt64() {
        val h = UploadRequest.headers("calib", 123_456_789_012_345L, 4_000_000L, 16_500_000L, 77L, -42L)
        assertEquals(
            listOf(
                "Content-Type" to "image/jpeg", "X-KF-Timestamp" to "123456789012345", "X-KF-Exposure" to "4000000",
                "X-KF-Skew" to "16500000", "X-KF-Seq" to "77", "X-KF-Kind" to "calib", "X-KF-Slot" to "-42",
            ),
            h,
        )
        assertEquals("9223372036854775807", UploadRequest.headers("calib", 1, 0, 0, 0, Long.MAX_VALUE).last().second)
    }

    @Test
    fun noSlotWithoutHubTimeAndNoOrigin() {
        for (kind in listOf("calib", "preview", "snapshot")) {
            val names = UploadRequest.headers(kind, 1, 0, 0, 0, null).map { it.first.lowercase() }
            assertFalse("x-kf-slot" in names)
            assertFalse("origin" in names)
        }
    }

    @Test
    fun refusedUploadsShowTheHubMessage() {
        assertEquals("HTTP 409", UploadRequest.errorText(409, null))
        assertEquals("HTTP 409", UploadRequest.errorText(409, "  "))
        assertEquals(
            "HTTP 409: capture timestamps do not match the hub clock (camera timestamp source UNKNOWN",
            UploadRequest.errorText(409, "capture timestamps do not match\nthe hub clock (camera timestamp source UNKNOWN"),
        )
        assertEquals(160, UploadRequest.errorText(400, "x".repeat(500)).length - "HTTP 400: ".length)
    }
}
