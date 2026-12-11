package app.kifive.capture.camera

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import app.kifive.capture.ExposureMode
import app.kifive.capture.core.camera.Camera2Intrinsics
import app.kifive.capture.core.camera.FrameIntervalEstimator
import app.kifive.capture.core.camera.LockIntent
import app.kifive.capture.core.camera.ReopenBackoff
import java.util.concurrent.Executor
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Camera2 capture for motion capture (SPEC 4.7 step 1, docs/research/calib-camera2.md part B).
 *
 * * Main back camera, or a chosen camera; on a logical multi-camera the main physical lens is
 *   opened directly when it is listed, else pinned with `OutputConfiguration.setPhysicalCameraId`
 *   (zoom 1.0 alone does not stop lens switching).
 * * `YUV_420_888` ImageReader at the configured size (default 1280x720), 60 fps when the device
 *   lists a fixed (60, 60) AE range and the stream's min frame duration allows it, else 30;
 *   AE target fps range fixed; a TextureView preview as the second output.
 * * OIS / video stabilisation / distortion correction off, zoom ratio 1.0 (geometry stays fixed
 *   and matches LENS_INTRINSIC_CALIBRATION + LENS_DISTORTION, reported as hints).
 * * Focus: one-shot AF (or tap-to-focus) then locked with `CONTROL_AF_MODE_OFF` +
 *   `LENS_FOCUS_DISTANCE`; a remembered distance is re-applied on start. Focus and exposure
 *   locks / unlocks are kept in a [LockIntent], so a session rebuild (preview attached or
 *   detached, configure retry, reopen) restores them instead of the state at [start].
 * * A camera that is disconnected or fails while it should run is reopened with a backoff
 *   ([ReopenBackoff]) and as soon as `CameraManager` reports it available again.
 * * Exposure: AE converges, then locks (AE + AWB lock); a converged exposure longer than the
 *   maximum (default 1/250 s, against motion blur) becomes a manual exposure of that maximum with
 *   the ISO raised to keep the brightness (needs MANUAL_SENSOR); or fully manual.
 * * Per-frame `SENSOR_EXPOSURE_TIME` / `SENSOR_ROLLING_SHUTTER_SKEW` are recorded by
 *   `SENSOR_TIMESTAMP` in [metaCache]; the real frame period (auto exposure may run slower than
 *   the requested fps) is measured from consecutive `SENSOR_TIMESTAMP`s in [frameInterval].
 *
 * All camera work happens on one handler thread; the public methods are thread-safe.
 */
class CameraController(private val context: Context, private val listener: Listener) {

    interface Listener {
        /** Camera streaming; called on start and again when the info is refined (intrinsics hint from the first result). Camera thread. */
        fun onCameraInfo(info: CameraInfo)
        fun onCameraStopped()
        fun onCameraError(message: String)
        /** Focus / exposure state or live values changed. */
        fun onControlState(state: ControlState)
        /** A new image is available (image thread). Must not block. */
        fun onImageAvailable(reader: ImageReader)
        /**
         * The ImageReader is about to be closed (camera thread): stop using its images and
         * return only when none is held any more (closing the reader frees their buffers).
         */
        fun onReaderClosing()
    }

    /** What to open and how to lock it. */
    data class Request(
        val width: Int = 1280,
        val height: Int = 720,
        val fps: Int = 60,
        val cameraId: String? = null,
        val physicalId: String? = null,
        val exposureMode: ExposureMode = ExposureMode.AUTO_LOCK,
        val manualExposureNs: Long = 2_000_000,
        val manualIso: Int = 800,
        val maxExposureNs: Long = 4_000_000,
        val focusLockDiopters: Float? = null,
        val autoLockFocus: Boolean = true,
    ) {
        /** Fields whose change needs a new capture session. */
        fun sessionKey() = listOf(width, height, fps, cameraId, physicalId)
    }

    data class CameraInfo(
        val cameraId: String,
        val physicalId: String?,
        val width: Int,
        val height: Int,
        val fps: Int,
        val sensorOrientation: Int,
        val facingFront: Boolean,
        val timestampRealtime: Boolean,
        val hasManualSensor: Boolean,
        val fixedFocus: Boolean,
        val focusCalibrated: Boolean,
        val flashAvailable: Boolean,
        /** `[fx, fy, cx, cy, s]` for width x height, OpenCV convention (null until known / unavailable). */
        val intrinsicsHint: DoubleArray?,
        /** `[k1, k2, p1, p2, k3]`. */
        val distortionHint: DoubleArray?,
        val previewWidth: Int,
        val previewHeight: Int,
        /** Deviations from the request (e.g. "60 fps not supported, using 30"). */
        val note: String?,
    )

    data class ControlState(
        val focusLocked: Boolean = false,
        val focusScanning: Boolean = false,
        val focusDiopters: Float? = null,
        val exposureLocked: Boolean = false,
        val exposureManual: Boolean = false,
        val exposureNs: Long? = null,
        val iso: Int? = null,
        val torch: Boolean = false,
        val note: String? = null,
    )

    /** Frame metadata by sensor timestamp (read by the processing thread). */
    val metaCache = FrameMetaCache()

    /** Measured frame period of the current session (read by the processing thread). */
    val frameInterval = FrameIntervalEstimator()

    private val manager = context.getSystemService(CameraManager::class.java)
    private val thread = HandlerThread("kf-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val executor = Executor { handler.post(it) }
    private val imageThread = HandlerThread("kf-images").apply { start() }
    private val imageHandler = Handler(imageThread.looper)

    // ---- state (camera thread only) ----------------------------------------------------------
    private var req: Request? = null
    private var preview: SurfaceTexture? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var previewSurface: Surface? = null
    private var chars: CameraCharacteristics? = null          // of the opened device
    private var lensChars: CameraCharacteristics? = null      // of the physical lens actually streaming
    private var openedId: String? = null
    private var physicalId: String? = null
    private var size: Size = Size(1280, 720)
    private var previewSize: Size? = null
    private var fps: Int = 30
    private var note: String? = null
    private var attempt = 0
    private var generation = 0
    private var info: CameraInfo? = null
    private var intrinsicsDone = false

    private sealed interface Focus {
        data object Continuous : Focus
        data class Scanning(val sinceMs: Long, val region: MeteringRectangle?) : Focus
        data class Locked(val diopters: Float) : Focus
        data object Fixed : Focus
    }

    private sealed interface Exposure {
        data object Auto : Exposure
        data class Converging(val sinceMs: Long) : Exposure
        data object AeLocked : Exposure
        data class Manual(val exposureNs: Long, val iso: Int) : Exposure
    }

    private var intent = LockIntent(focusDiopters = null, autoFocusScan = true)
    private var focus: Focus = Focus.Continuous
    private var exposure: Exposure = Exposure.Auto
    private var torch = false
    private var lastExposureNs: Long? = null
    private var lastIso: Int? = null
    private var lastFocus: Float? = null
    private var lastState: ControlState? = null
    private var sessionStartMs = 0L
    private var frameCount = 0L
    private var autoFocusPending = false
    private var reopenFailures = 0
    private var reopenPending = false
    private val reopenTask = Runnable { reopenNow() }

    private val availability = object : CameraManager.AvailabilityCallback() {
        override fun onCameraAvailable(cameraId: String) {
            if (cameraId == openedId) reopenNow()
        }
    }

    init {
        manager.registerAvailabilityCallback(availability, handler)
    }

    // ---------------------------------------------------------------------------------------
    // public API
    // ---------------------------------------------------------------------------------------

    /** Open the camera (or reconfigure if the session-relevant parts of [r] changed). */
    fun start(r: Request) = handler.post {
        val old = req
        req = r
        if (device != null && old != null && old.sessionKey() == r.sessionKey()) {
            applyLockSettings(old, r)
        } else {
            intent = LockIntent(r.focusLockDiopters, r.autoLockFocus)
            cancelReopen()
            closeInternal(notify = false)
            attempt = 0
            openInternal()
        }
    }

    fun stop() = handler.post {
        req = null
        cancelReopen()
        closeInternal(notify = true)
    }

    /** Set (or clear) the preview SurfaceTexture; reconfigures the running session. */
    fun setPreview(st: SurfaceTexture?) = handler.post {
        if (st === preview) return@post
        preview = st
        // a camera is supposed to run (open or still opening): rebuild it with/without the preview
        if (req != null) {
            cancelReopen()
            closeInternal(notify = false)
            attempt = 0
            openInternal()
        }
    }

    /** One-shot AF at the centre (or [region] in normalised image coordinates), then lock. */
    fun lockFocus() = handler.post { startFocusScan(null) }

    /** Tap-to-focus at normalised raw-image coordinates ([0,1] x [0,1]), then lock. */
    fun focusAt(nx: Double, ny: Double) = handler.post { startFocusScan(nx to ny) }

    fun unlockFocus() = handler.post {
        if (focus == Focus.Fixed) return@post
        intent = intent.withFocusUnlocked()
        focus = Focus.Continuous
        autoFocusPending = false
        applyRequest()
    }

    fun lockExposure() = handler.post {
        val r = req ?: return@post
        intent = intent.withExposureLocked(true)
        exposure = exposureFor(r)
        applyRequest()
    }

    fun unlockExposure() = handler.post {
        val r = req ?: return@post
        intent = intent.withExposureLocked(false)
        exposure = exposureFor(r)
        applyRequest()
    }

    fun setTorch(on: Boolean) = handler.post {
        if (torch == on) return@post
        torch = on
        applyRequest()
    }

    fun release() {
        manager.unregisterAvailabilityCallback(availability)
        handler.post {
            cancelReopen()
            closeInternal(notify = true)
        }
        thread.quitSafely()
        imageThread.quitSafely()
    }

    /** All cameras that can be chosen in the settings: back/external cameras and their physical lenses. */
    fun listCameras(): List<Pair<String, String>> = try {
        CameraSelection.listOptions(manager)
    } catch (e: Exception) {
        emptyList()
    }

    // ---------------------------------------------------------------------------------------
    // open / session
    // ---------------------------------------------------------------------------------------

    private fun now() = SystemClock.elapsedRealtime()

    private fun hasManual(): Boolean = chars?.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true

    private fun openInternal() {
        val r = req ?: return
        if (context.checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            listener.onCameraError("camera permission not granted")
            return
        }
        val gen = ++generation
        try {
            val sel = CameraSelection.select(manager, r.cameraId, r.physicalId)
                ?: run { listener.onCameraError("no back camera found"); return }
            openedId = sel.openId
            physicalId = sel.physicalId
            val c = manager.getCameraCharacteristics(sel.openId)
            chars = c
            lensChars = sel.physicalId?.let { manager.getCameraCharacteristics(it) } ?: c
            val map = (lensChars?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?: c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP))
                ?: run { listener.onCameraError("camera ${sel.openId} has no stream configurations"); return }
            val notes = ArrayList<String>()
            sel.note?.let { notes += it }
            size = CameraSelection.chooseYuvSize(map, r.width, r.height).also {
                if (it.width != r.width || it.height != r.height) notes += "${r.width}x${r.height} not available, using ${it.width}x${it.height}"
            }
            previewSize = if (preview != null && attempt < 2) CameraSelection.choosePreviewSize(map, size) else null
            val wantFps = if (attempt >= 1) minOf(r.fps, 30) else r.fps
            fps = CameraSelection.chooseFps(c, map, size, previewSize, wantFps)
            if (fps != r.fps) notes += "${r.fps} fps not supported at ${size.width}x${size.height}, using $fps"
            if (preview != null && previewSize == null) notes += "preview disabled (stream combination)"
            note = notes.joinToString("; ").ifEmpty { null }
            Log.i(TAG, "opening camera ${sel.openId} phys=${sel.physicalId} ${size.width}x${size.height}@$fps preview=$previewSize")
            manager.openCamera(sel.openId, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (gen != generation || req == null) { d.close(); return }
                    device = d
                    createSession(gen)
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    if (gen != generation) return // a superseded open
                    device = null
                    closeInternal(notify = true)
                    scheduleReopen("camera disconnected (in use by another app?)")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    if (gen != generation) return
                    device = null
                    closeInternal(notify = true)
                    if (error == CameraDevice.StateCallback.ERROR_CAMERA_DISABLED) {
                        listener.onCameraError("camera disabled by a device policy")
                    } else {
                        scheduleReopen("camera error $error")
                    }
                }
            })
        } catch (e: CameraAccessException) {
            if (e.reason == CameraAccessException.CAMERA_DISABLED) {
                listener.onCameraError("cannot open camera: ${e.message}")
            } else {
                scheduleReopen("cannot open camera: ${e.message}")
            }
        } catch (e: SecurityException) {
            listener.onCameraError("camera permission denied")
        } catch (e: IllegalArgumentException) {
            listener.onCameraError("cannot open camera: ${e.message}")
        }
    }

    private fun createSession(gen: Int) {
        val d = device ?: return
        val rd = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, MAX_IMAGES)
        rd.setOnImageAvailableListener({ listener.onImageAvailable(it) }, imageHandler)
        reader = rd
        val outputs = ArrayList<OutputConfiguration>()
        outputs += OutputConfiguration(rd.surface).apply {
            physicalId?.let { setPhysicalCameraId(it) }
            if (Build.VERSION.SDK_INT >= 33) setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
        }
        val st = preview
        val ps = previewSize
        if (st != null && ps != null) {
            st.setDefaultBufferSize(ps.width, ps.height)
            val s = Surface(st)
            previewSurface = s
            outputs += OutputConfiguration(s).apply { physicalId?.let { setPhysicalCameraId(it) } }
        }
        val sessionParams = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply { baseSettings(this) }.build()
        val config = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (gen != generation || device == null) { s.close(); return }
                    session = s
                    onSessionReady()
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    s.close()
                    if (gen != generation) return
                    Log.w(TAG, "session configuration failed (attempt $attempt)")
                    closeInternal(notify = false)
                    if (attempt < 2) {
                        attempt++
                        openInternal() // retry at 30 fps, then without the preview stream
                    } else {
                        listener.onCameraError("camera session configuration failed")
                    }
                }
            })
        config.setSessionParameters(sessionParams)
        try {
            d.createCaptureSession(config)
        } catch (e: Exception) {
            listener.onCameraError("cannot create capture session: ${e.message}")
        }
    }

    private fun onSessionReady() {
        val r = req ?: return
        val c = chars ?: return
        cancelReopen()
        reopenFailures = 0
        sessionStartMs = now()
        frameCount = 0
        intrinsicsDone = false
        metaCache.clear()
        frameInterval.reset()
        val minFocus = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val afOff = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true
        val f = intent.initialFocus(minFocus, afOff)
        focus = when (f) {
            LockIntent.InitialFocus.Fixed -> Focus.Fixed
            is LockIntent.InitialFocus.Locked -> Focus.Locked(f.diopters)
            is LockIntent.InitialFocus.Continuous -> Focus.Continuous
        }
        autoFocusPending = f is LockIntent.InitialFocus.Continuous && f.autoScan
        exposure = exposureFor(r)
        applyRequest()
        info = buildInfo(null)
        listener.onCameraInfo(info!!)
        publishState(force = true)
    }

    /** The exposure state a session (or an exposure command) starts from: settings + [intent]. */
    private fun exposureFor(r: Request): Exposure {
        val configured = when (r.exposureMode) {
            ExposureMode.MANUAL -> LockIntent.InitialExposure.MANUAL
            ExposureMode.AUTO_LOCK -> LockIntent.InitialExposure.LOCK_WHEN_CONVERGED
            ExposureMode.AUTO -> LockIntent.InitialExposure.CONTINUOUS
        }
        return when (intent.initialExposure(configured, hasManual())) {
            LockIntent.InitialExposure.CONTINUOUS -> Exposure.Auto
            LockIntent.InitialExposure.LOCK_WHEN_CONVERGED -> Exposure.Converging(now())
            LockIntent.InitialExposure.MANUAL -> manualFromRequest(r)
        }
    }

    /** The camera went away while it should run: open it again after a backoff, or once it is available again. */
    private fun scheduleReopen(message: String) {
        if (req == null) return
        val delay = ReopenBackoff.delayMs(reopenFailures++)
        reopenPending = true
        handler.removeCallbacks(reopenTask)
        handler.postDelayed(reopenTask, delay)
        listener.onCameraError("$message; reopening in ${delay / 1000} s")
    }

    private fun reopenNow() {
        if (!reopenPending) return
        cancelReopen()
        if (req == null || device != null) return
        attempt = 0
        openInternal()
    }

    private fun cancelReopen() {
        reopenPending = false
        handler.removeCallbacks(reopenTask)
    }

    private fun manualFromRequest(r: Request): Exposure.Manual {
        val c = chars!!
        val er = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val ir = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val e = er?.let { r.manualExposureNs.coerceIn(it.lower, it.upper) } ?: r.manualExposureNs
        val iso = ir?.let { r.manualIso.coerceIn(it.lower, it.upper) } ?: r.manualIso
        return Exposure.Manual(minOf(e, 1_000_000_000L / fps), iso)
    }

    private fun applyLockSettings(old: Request, r: Request) {
        // same session: only the exposure / focus strategy may have changed
        if (old.exposureMode != r.exposureMode || old.manualExposureNs != r.manualExposureNs ||
            old.manualIso != r.manualIso || old.maxExposureNs != r.maxExposureNs
        ) {
            intent = intent.copy(exposureLocked = null)
            exposure = exposureFor(r)
            applyRequest()
        }
    }

    private fun closeInternal(notify: Boolean) {
        generation++
        val hadDevice = device != null
        try { session?.close() } catch (_: Exception) {}
        session = null
        try { device?.close() } catch (_: Exception) {}
        device = null
        reader?.let { rd ->
            listener.onReaderClosing()
            try { rd.close() } catch (_: Exception) {}
        }
        reader = null
        previewSurface?.release()
        previewSurface = null
        info = null
        if (notify && hadDevice) listener.onCameraStopped()
    }

    // ---------------------------------------------------------------------------------------
    // requests
    // ---------------------------------------------------------------------------------------

    /** Settings that never change while streaming (also used as session parameters). */
    private fun baseSettings(b: CaptureRequest.Builder) {
        val c = chars ?: return
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_CAPTURE_INTENT, CameraMetadata.CONTROL_CAPTURE_INTENT_VIDEO_RECORD)
        if (c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.any { it.lower == fps && it.upper == fps } == true) {
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(fps, fps))
        } else {
            CameraSelection.bestFpsRange(c, fps)?.let { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
        }
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        if (c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) == true) {
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        }
        if (c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)?.contains(CameraMetadata.DISTORTION_CORRECTION_MODE_OFF) == true) {
            b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        }
        if (c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
    }

    private fun buildRequest(d: CameraDevice): CaptureRequest.Builder {
        val c = chars!!
        val b = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
        reader?.surface?.let { b.addTarget(it) }
        previewSurface?.let { b.addTarget(it) }
        baseSettings(b)
        // focus
        when (val f = focus) {
            Focus.Continuous -> {
                val modes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
                b.set(
                    CaptureRequest.CONTROL_AF_MODE,
                    if (modes?.contains(CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO) == true) CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO
                    else CameraMetadata.CONTROL_AF_MODE_AUTO,
                )
            }
            is Focus.Scanning -> {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
                if (f.region != null && (c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0) > 0) {
                    b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(f.region))
                }
            }
            is Focus.Locked -> {
                if (c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true) {
                    b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                    b.set(CaptureRequest.LENS_FOCUS_DISTANCE, f.diopters)
                } else {
                    // no manual focus: stay in AUTO without a new trigger (the lens does not move)
                    b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
                }
            }
            Focus.Fixed -> Unit
        }
        // exposure + white balance
        b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
        when (val e = exposure) {
            Exposure.Auto, is Exposure.Converging -> {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_LOCK, false)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, false)
            }
            Exposure.AeLocked -> {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_LOCK, true)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
            is Exposure.Manual -> {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, e.exposureNs)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, e.iso)
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / fps)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
        }
        val flash = c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        if (flash) b.set(CaptureRequest.FLASH_MODE, if (torch) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF)
        return b
    }

    private fun applyRequest() {
        val s = session ?: return
        val d = device ?: return
        try {
            s.setSingleRepeatingRequest(buildRequest(d).build(), executor, captureCallback)
        } catch (e: Exception) {
            Log.w(TAG, "setRepeatingRequest failed: ${e.message}")
        }
        publishState(force = true)
    }

    private fun startFocusScan(normalised: Pair<Double, Double>?) {
        val s = session ?: return
        val d = device ?: return
        if (focus == Focus.Fixed) return
        val c = chars ?: return
        val region = normalised?.let { (nx, ny) ->
            val crop = latestCrop ?: c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.let { Rect(0, 0, it.width(), it.height()) }
            // raw-image coordinates -> the part of the crop region this stream shows (letterbox / pillarbox)
            crop?.let { Camera2Intrinsics.focusRegion(intArrayOf(it.left, it.top, it.right, it.bottom), size.width, size.height, nx, ny) }
                ?.let { (x, y, w, h) -> MeteringRectangle(x, y, w, h, MeteringRectangle.METERING_WEIGHT_MAX - 1) }
        }
        focus = Focus.Scanning(now(), region)
        autoFocusPending = false
        applyRequest()
        try {
            val trig = buildRequest(d).apply { set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START) }
            s.captureSingleRequest(trig.build(), executor, captureCallback)
        } catch (e: Exception) {
            Log.w(TAG, "AF trigger failed: ${e.message}")
        }
    }

    private fun lockFocusAt(d: Float?) {
        val v = d ?: lastFocus ?: 0f
        val minFocus = chars?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val locked = v.coerceIn(0f, maxOf(minFocus, 0f))
        intent = intent.withFocusLocked(locked)
        focus = Focus.Locked(locked)
        applyRequest()
    }

    private fun lockExposureFrom(expNs: Long?, iso: Int?) {
        val r = req ?: return
        val c = chars ?: return
        val maxExp = r.maxExposureNs
        exposure = if (expNs != null && iso != null && expNs > maxExp && hasManual()) {
            val er = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            val ir = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            val e = er?.let { maxExp.coerceIn(it.lower, it.upper) } ?: maxExp
            // keep exposure x gain constant (same brightness), limited by the sensor's ISO range
            val wantIso = (iso.toDouble() * expNs / e).roundToInt()
            val i = ir?.let { wantIso.coerceIn(it.lower, it.upper) } ?: wantIso
            Exposure.Manual(e, i)
        } else {
            Exposure.AeLocked
        }
        applyRequest()
    }

    // ---------------------------------------------------------------------------------------
    // results
    // ---------------------------------------------------------------------------------------

    @Volatile
    private var latestCrop: Rect? = null

    private val captureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            if (s !== session) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            val exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val skew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
            val iso = result.get(CaptureResult.SENSOR_SENSITIVITY)
            val fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
            metaCache.put(FrameMetaCache.Entry(ts, exp ?: 0L, skew ?: 0L, iso ?: 0, fd ?: -1f))
            frameInterval.add(ts)
            lastExposureNs = exp ?: lastExposureNs
            lastIso = iso ?: lastIso
            lastFocus = fd ?: lastFocus
            result.get(CaptureResult.SCALER_CROP_REGION)?.let { latestCrop = it }
            frameCount++
            if (!intrinsicsDone) {
                intrinsicsDone = true
                info = buildInfo(latestCrop)
                info?.let { listener.onCameraInfo(it) }
            }
            val t = now()
            // focus: scan finished -> lock at the distance the AF settled on
            val f = focus
            if (f is Focus.Scanning) {
                // only results of AUTO-mode requests count (older in-flight ones still carry the previous mode)
                val auto = result.get(CaptureResult.CONTROL_AF_MODE) == CameraMetadata.CONTROL_AF_MODE_AUTO
                val af = result.get(CaptureResult.CONTROL_AF_STATE)
                val done = af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED || af == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
                if ((auto && done && t - f.sinceMs > 150) || t - f.sinceMs > 3000) lockFocusAt(fd)
            } else if (autoFocusPending && t - sessionStartMs > 1000) {
                startFocusScan(null)
            }
            // exposure: converged -> lock (or switch to a shorter manual exposure)
            val e = exposure
            if (e is Exposure.Converging) {
                val ae = result.get(CaptureResult.CONTROL_AE_STATE)
                val converged = ae == CaptureResult.CONTROL_AE_STATE_CONVERGED || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED
                if ((converged && t - e.sinceMs > 700) || t - e.sinceMs > 2500) lockExposureFrom(exp, iso)
            }
            if (frameCount % 15 == 0L) publishState(force = false)
        }
    }

    private fun publishState(force: Boolean) {
        val st = ControlState(
            focusLocked = focus is Focus.Locked || focus == Focus.Fixed,
            focusScanning = focus is Focus.Scanning,
            focusDiopters = (focus as? Focus.Locked)?.diopters ?: lastFocus,
            exposureLocked = exposure == Exposure.AeLocked || exposure is Exposure.Manual,
            exposureManual = exposure is Exposure.Manual,
            exposureNs = (exposure as? Exposure.Manual)?.exposureNs ?: lastExposureNs,
            iso = (exposure as? Exposure.Manual)?.iso ?: lastIso,
            torch = torch,
            note = if (exposure is Exposure.Converging) "exposure converging" else null,
        )
        if (force || st != lastState) {
            lastState = st
            listener.onControlState(st)
        }
    }

    private fun buildInfo(crop: Rect?): CameraInfo {
        val c = chars!!
        val lc = lensChars ?: c
        val so = lc.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val front = c.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
        val tsRt = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        val minFocus = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val cal = c.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)
        // intrinsics hint: physical lens calibration rescaled to the output size
        val intr = lc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        val dist = lc.get(CameraCharacteristics.LENS_DISTORTION)
        val pre = lc.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        val cropArr = crop?.let { intArrayOf(it.left, it.top, it.right, it.bottom) }
            ?: pre?.let { intArrayOf(0, 0, it.width(), it.height()) }
        val cv = if (intr != null && cropArr != null) Camera2Intrinsics.toOpenCv(intr, dist, cropArr, size.width, size.height) else null
        return CameraInfo(
            cameraId = openedId ?: "",
            physicalId = physicalId,
            width = size.width,
            height = size.height,
            fps = fps,
            sensorOrientation = so,
            facingFront = front,
            timestampRealtime = tsRt,
            hasManualSensor = hasManual(),
            fixedFocus = minFocus <= 0f,
            focusCalibrated = cal != null && cal != CameraMetadata.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED,
            flashAvailable = c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true,
            intrinsicsHint = cv?.intrinsics,
            distortionHint = cv?.distortion,
            previewWidth = previewSize?.width ?: 0,
            previewHeight = previewSize?.height ?: 0,
            note = note,
        )
    }

    companion object {
        const val TAG = "kifive.camera"
        /** Processing holds at most 2 images (in flight + mailbox); acquireLatestImage needs 2 free. */
        const val MAX_IMAGES = 5
    }
}

/** Camera / size / fps choice (pure functions over CameraCharacteristics). */
object CameraSelection {
    class Selection(val openId: String, val physicalId: String?, val note: String?)

    private fun caps(c: CameraCharacteristics) = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)

    private fun isBackOrExternal(c: CameraCharacteristics): Boolean {
        val f = c.get(CameraCharacteristics.LENS_FACING)
        return f == CameraMetadata.LENS_FACING_BACK || f == CameraMetadata.LENS_FACING_EXTERNAL
    }

    /** The physical lens of a logical multi-camera whose focal length is closest to the logical default. */
    fun mainPhysicalId(cm: CameraManager, logicalId: String): String? {
        val c = cm.getCameraCharacteristics(logicalId)
        if (!caps(c).contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) return null
        val f0 = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        return c.physicalCameraIds.minByOrNull { pid ->
            val f = cm.getCameraCharacteristics(pid).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            if (f0 == null) 0f else abs(f - f0)
        }
    }

    fun select(cm: CameraManager, wantId: String?, wantPhysical: String?): Selection? {
        val ids = cm.cameraIdList.toList()
        if (!wantId.isNullOrEmpty() && wantId in ids) {
            val c = cm.getCameraCharacteristics(wantId)
            val phys = if (!wantPhysical.isNullOrEmpty() && wantPhysical in c.physicalCameraIds) wantPhysical else null
            return Selection(wantId, phys, null)
        }
        val back = ids.firstOrNull { isBackOrExternal(cm.getCameraCharacteristics(it)) } ?: return null
        val main = mainPhysicalId(cm, back)
        return when {
            main == null -> Selection(back, null, if (!wantId.isNullOrEmpty()) "camera $wantId not found" else null)
            main in ids -> Selection(main, null, "opened main lens $main of logical camera $back directly")
            else -> Selection(back, main, null)
        }
    }

    /** `(id, label)` options for the settings screen ("" = automatic). */
    fun listOptions(cm: CameraManager): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>()
        out += "" to "Auto (main back camera)"
        for (id in cm.cameraIdList) {
            val c = cm.getCameraCharacteristics(id)
            if (!isBackOrExternal(c)) continue
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            out += id to "Camera $id" + (f?.let { " (f=%.2f mm)".format(it) } ?: "")
            if (caps(c).contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) {
                for (p in c.physicalCameraIds) {
                    val pf = cm.getCameraCharacteristics(p).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
                    out += "$id:$p" to "Camera $id, lens $p" + (pf?.let { " (f=%.2f mm)".format(it) } ?: "")
                }
            }
        }
        return out
    }

    fun chooseYuvSize(map: android.hardware.camera2.params.StreamConfigurationMap, w: Int, h: Int): Size {
        val sizes = map.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        if (sizes.isEmpty()) return Size(w, h)
        sizes.firstOrNull { it.width == w && it.height == h }?.let { return it }
        val aspect = w.toDouble() / h
        val area = w.toDouble() * h
        val sameAspect = sizes.filter { abs(it.width.toDouble() / it.height - aspect) < 0.01 }
        val pool = sameAspect.ifEmpty { sizes }
        return pool.minBy { abs(it.width.toDouble() * it.height - area) }
    }

    fun choosePreviewSize(map: android.hardware.camera2.params.StreamConfigurationMap, yuv: Size): Size? {
        val sizes = map.getOutputSizes(SurfaceTexture::class.java)?.toList().orEmpty()
        if (sizes.isEmpty()) return null
        sizes.firstOrNull { it == yuv }?.let { return it }
        val aspect = yuv.width.toDouble() / yuv.height
        val same = sizes.filter { abs(it.width.toDouble() / it.height - aspect) < 0.01 && it.width <= 1920 }
        return same.maxByOrNull { it.width * it.height }
            ?: sizes.filter { it.width <= 1920 }.minByOrNull { abs(it.width.toDouble() / it.height - aspect) }
    }

    /** [want] fps if a fixed (want, want) AE range exists and the streams can run that fast; else 30 (or lower). */
    fun chooseFps(
        c: CameraCharacteristics, map: android.hardware.camera2.params.StreamConfigurationMap,
        yuv: Size, preview: Size?, want: Int,
    ): Int {
        val ranges = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.toList().orEmpty()
        fun ok(f: Int): Boolean {
            if (ranges.none { it.lower == f && it.upper == f }) return false
            val budget = 1_000_000_000L / f
            val dy = map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, yuv)
            if (dy != 0L && dy > budget) return false
            if (preview != null) {
                val dp = map.getOutputMinFrameDuration(SurfaceTexture::class.java, preview)
                if (dp != 0L && dp > budget) return false
            }
            return true
        }
        for (f in listOf(want, 60, 30, 24, 15).filter { it <= want }.distinct()) if (ok(f)) return f
        return bestFpsRange(c, minOf(want, 30))?.upper ?: 30
    }

    /** The fixed range closest to [fps], else the range with the highest lower bound <= fps. */
    fun bestFpsRange(c: CameraCharacteristics, fps: Int): Range<Int>? {
        val ranges = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.toList().orEmpty()
        ranges.filter { it.lower == it.upper && it.upper <= fps }.maxByOrNull { it.upper }?.let { return it }
        return ranges.filter { it.upper <= fps }.maxWithOrNull(compareBy({ it.upper }, { it.lower }))
    }
}
