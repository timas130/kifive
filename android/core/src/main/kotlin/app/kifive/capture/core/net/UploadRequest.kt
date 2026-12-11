package app.kifive.capture.core.net

/**
 * The JPEG upload request, `POST /api/phones/{device_id}/frame` (SPEC 5), as the hub parses it:
 * the capture metadata in `X-KF-*` headers (decimal integers), `X-KF-Slot` (decimal int64) only
 * on slot-synchronised calibration uploads. No `Origin` header: the hub refuses a state-changing
 * request whose Origin is not its own (403); phones and scripts send none.
 */
object UploadRequest {
    const val CONTENT_TYPE = "image/jpeg"

    fun headers(
        kind: String, captureTsNs: Long, exposureNs: Long, skewNs: Long, seq: Long, slot: Long?,
    ): List<Pair<String, String>> {
        val h = ArrayList<Pair<String, String>>(7)
        h += "Content-Type" to CONTENT_TYPE
        h += "X-KF-Timestamp" to captureTsNs.toString()
        h += "X-KF-Exposure" to exposureNs.toString()
        h += "X-KF-Skew" to skewNs.toString()
        h += "X-KF-Seq" to seq.toString()
        h += "X-KF-Kind" to kind
        if (slot != null) h += "X-KF-Slot" to slot.toString()
        return h
    }

    /**
     * Error text of a refused upload, with the start of the hub's message, e.g. `HTTP 409: capture
     * timestamps do not match the hub clock ...` (the upload is dropped, never retried).
     */
    fun errorText(code: Int, body: String?): String {
        val msg = body?.trim()?.replace(Regex("\\s+"), " ")?.take(160)
        return if (msg.isNullOrEmpty()) "HTTP $code" else "HTTP $code: $msg"
    }
}
