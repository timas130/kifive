package kifive.camera

import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.SystemClock
import android.util.Range
import android.util.Size
import java.util.concurrent.Executor

/** Everything the PC hub needs to know about how a phone camera was locked (send once per session). */
data class LockedCameraInfo(
    val cameraId: String, val physicalId: String?, val size: Size, val fps: Int,
    val timestampRealtime: Boolean,          // SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME
    val intrinsics: FloatArray?,             // LENS_INTRINSIC_CALIBRATION [fx, fy, cx, cy, s] (pre-correction array px)
    val distortion: FloatArray?,             // LENS_DISTORTION [k1, k2, k3, p1, p2]  (Android order!)
    val preCorrectionArray: Rect?, val activeArray: Rect?
)

object MocapCamera {
    private fun has(chars: CameraCharacteristics, cap: Int) =
        chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.contains(cap) == true

    /** true if a regular session can stream YUV_420_888 at `size` at exactly `fps` (e.g. 60). */
    fun supportsFps(chars: CameraCharacteristics, size: Size, fps: Int): Boolean {
        val ranges: Array<Range<Int>> = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: return false
        if (ranges.none { it.lower == fps && it.upper == fps }) return false
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return false
        val sizes = map.getOutputSizes(ImageFormat.YUV_420_888) ?: return false
        if (sizes.none { it == size }) return false
        val minDurNs = map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, size)   // 0 = unknown (no MANUAL_SENSOR)
        return minDurNs == 0L || minDurNs <= 1_000_000_000L / fps
    }

    /** Pick the physical camera backing a logical multi-camera whose focal length is the "main" (1x) one. */
    fun mainPhysicalId(cm: CameraManager, logicalId: String): String? {
        val chars = cm.getCameraCharacteristics(logicalId)
        if (!has(chars, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) return null
        val logicalF = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        return chars.physicalCameraIds.minByOrNull { pid ->
            val f = cm.getCameraCharacteristics(pid).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            if (logicalF == null) 0f else kotlin.math.abs(f - logicalF)
        }
    }

    fun describe(cm: CameraManager, id: String, physicalId: String?, size: Size, fps: Int): LockedCameraInfo {
        val c = cm.getCameraCharacteristics(physicalId ?: id)
        return LockedCameraInfo(
            id, physicalId, size, fps,
            c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME,
            c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
            if (Build.VERSION.SDK_INT >= 28) c.get(CameraCharacteristics.LENS_DISTORTION) else null,
            c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE),
            c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE))
    }

    /** Fill a repeating request that freezes geometry + timing for mocap. */
    fun lockForMocap(
        b: CaptureRequest.Builder, chars: CameraCharacteristics, fps: Int,
        focusDiopters: Float,                 // e.g. 1/3 m -> 0.333f ; 0f = infinity
        exposureNs: Long?, iso: Int?          // null -> AE on, then lock it (see lockAe())
    ) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_CAPTURE_INTENT, CameraMetadata.CONTROL_CAPTURE_INTENT_VIDEO_RECORD)
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(fps, fps))
        // --- focus: manual, fixed ---
        val minFocus = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f   // 0 => fixed focus
        if (minFocus > 0f && chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDiopters.coerceIn(0f, minFocus))
        }
        // --- no geometric processing that changes per frame ---
        if (chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) == true)
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        if (Build.VERSION.SDK_INT >= 28 &&
            chars.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)?.contains(CameraMetadata.DISTORTION_CORRECTION_MODE_OFF) == true)
            b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        if (Build.VERSION.SDK_INT >= 30 && chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null)
            b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
        // --- exposure ---
        if (exposureNs != null && iso != null &&
            has(chars, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)          // ns, e.g. 2_000_000 (1/500 s)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)                  // ISO
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / fps)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
        }
        b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
    }

    fun lockAe(b: CaptureRequest.Builder) { b.set(CaptureRequest.CONTROL_AE_LOCK, true); b.set(CaptureRequest.CONTROL_AWB_LOCK, true) }

    /** Session with a single YUV ImageReader, optionally pinned to one physical camera. */
    fun createSession(
        device: CameraDevice, reader: ImageReader, physicalId: String?, sessionParams: CaptureRequest,
        executor: Executor, cb: CameraCaptureSession.StateCallback
    ) {
        val oc = OutputConfiguration(reader.surface)
        if (physicalId != null) oc.setPhysicalCameraId(physicalId)
        if (Build.VERSION.SDK_INT >= 33) oc.setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
        val sc = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, listOf(oc), executor, cb)
        sc.setSessionParameters(sessionParams)       // fps range / stabilization are session keys on many devices
        device.createCaptureSession(sc)
    }

    /** Per-frame metadata to forward with the keypoints (match to Image.getTimestamp()). */
    val resultCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
            val tStartExposure = res.get(CaptureResult.SENSOR_TIMESTAMP)              // == Image.getTimestamp()
            val exposure = res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val skew = res.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
            val active = if (Build.VERSION.SDK_INT >= 29) res.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) else null
            val crop = res.get(CaptureResult.SCALER_CROP_REGION)
            val focus = res.get(CaptureResult.LENS_FOCUS_DISTANCE)
            val nowRt = SystemClock.elapsedRealtimeNanos()
            // mid-exposure of the image centre row ~= tStartExposure + exposure/2 + skew/2
        }
    }
    fun newReader(size: Size, handler: Handler, onImage: (ImageReader) -> Unit): ImageReader =
        ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4).also {
            it.setOnImageAvailableListener({ r -> onImage(r) }, handler)
        }
}
