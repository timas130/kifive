package app.kifive.capture.core.pose

import app.kifive.capture.core.protocol.FramePacket
import app.kifive.capture.core.protocol.Kfv1

/** Per-frame capture metadata that goes into a FRAME next to the keypoints (SPEC 4.2). */
data class CaptureInfo(
    /**
     * Start of exposure in the phone clock (`elapsedRealtimeNanos`, SPEC 2.2): `Image.getTimestamp()`,
     * converted by [app.kifive.capture.core.sync.SensorClock] when the sensor timestamps are not REALTIME.
     */
    val captureTsNs: Long,
    /** `SENSOR_EXPOSURE_TIME` of this frame, 0 if unknown. */
    val exposureNs: Long,
    /** `SENSOR_ROLLING_SHUTTER_SKEW`, 0 if unknown. */
    val rollingSkewNs: Long,
    val imageW: Int,
    val imageH: Int,
    /** `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME`. */
    val timestampRealtime: Boolean,
    /** [captureTsNs] was converted from an UNKNOWN (uptime) sensor timestamp. */
    val timestampConverted: Boolean = false,
) {
    /** Middle of exposure and of the rolling-shutter readout (SPEC 2.2 effective capture time). */
    val effectiveTsNs: Long get() = captureTsNs + exposureNs / 2 + rollingSkewNs / 2
}

/** Builds FRAME packets from pipeline results (SPEC 4.2 / 4.7 step 7). */
object FrameFactory {
    fun flags(result: Pose2DResult?, info: CaptureInfo): Int {
        var f = 0
        if (result != null && result.person) f = f or Kfv1.FLAG_PERSON
        if (info.timestampRealtime) f = f or Kfv1.FLAG_TS_REALTIME
        if (result != null && result.person && result.uprightDeg % 360.0 != 0.0) f = f or Kfv1.FLAG_ROTATED_CROP
        if (info.timestampConverted) f = f or Kfv1.FLAG_TS_CONVERTED
        return f
    }

    /**
     * FRAME for one processed camera frame. Without a person (or [result] == null) all
     * keypoints, the score and the box are zero and flags bit0 is clear. `infer_time` is the
     * result's [Pose2DResult.inferMs] plus [extraMs] (e.g. the copy of the camera planes).
     */
    fun build(
        deviceId: Long, frameSeq: Long, layoutId: Int, numKpts: Int, info: CaptureInfo, result: Pose2DResult?,
        extraMs: Double = 0.0,
    ): FramePacket {
        val r = result?.takeIf { it.person }
        val k = r?.keypoints?.copyOf(3 * numKpts) ?: DoubleArray(3 * numKpts)
        return FramePacket(
            deviceId = deviceId,
            frameSeq = frameSeq and 0xFFFFFFFFL,
            captureTsNs = info.captureTsNs,
            exposureNs = info.exposureNs.coerceIn(0L, 0xFFFFFFFFL),
            rollingSkewNs = info.rollingSkewNs.coerceIn(0L, 0xFFFFFFFFL),
            imageW = info.imageW,
            imageH = info.imageH,
            layoutId = layoutId,
            inferTimeMs = (result?.inferMs ?: 0.0) + extraMs,
            personScore = r?.score ?: 0.0,
            bbox = r?.bbox?.copyOf() ?: DoubleArray(4),
            flags = flags(result, info),
            keypoints = k,
        )
    }
}
