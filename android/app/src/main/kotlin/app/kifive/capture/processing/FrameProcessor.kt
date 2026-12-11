package app.kifive.capture.processing

import android.media.Image
import android.media.ImageReader
import android.os.Process
import android.os.SystemClock
import android.util.Log
import app.kifive.capture.camera.FrameMetaCache
import app.kifive.capture.core.image.Nv21
import app.kifive.capture.core.image.YuvPlanes
import app.kifive.capture.core.image.YuvSource
import app.kifive.capture.core.messages.PhoneMode
import app.kifive.capture.core.pose.CaptureInfo
import app.kifive.capture.core.pose.FrameFactory
import app.kifive.capture.core.pose.ModelRunner
import app.kifive.capture.core.pose.PipelineConfig
import app.kifive.capture.core.pose.TopDownPipeline
import app.kifive.capture.core.protocol.Kfv1
import app.kifive.capture.core.sync.CalibSlotPicker
import app.kifive.capture.core.sync.SensorClock
import app.kifive.capture.net.JpegUploader
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/** What the processing thread should do with frames (a snapshot taken per frame). */
data class FrameConfig(
    val mode: PhoneMode,
    /** Run detector + pose model. */
    val runModel: Boolean,
    /** Send FRAME packets to the hub. */
    val sendFrames: Boolean,
    val calibIntervalMs: Int,
    val previewIntervalMs: Int,
    val previewMaxWidth: Int,
    val jpegQuality: Int,
    /** `{http_base}/api/phones/{device_id}/frame`, or null without a hub. */
    val uploadUrl: String?,
    val timestampRealtime: Boolean,
    val detectorInterval: Int,
    /**
     * Camera frame period: measured from the sensor timestamps, else from the configured fps
     * ([app.kifive.capture.core.camera.FrameIntervalEstimator]; calibration slot tolerance = half of it).
     */
    val framePeriodNs: Long,
    /** [app.kifive.capture.core.pose.PipelineConfig.emptySceneDetectorMs]. */
    val emptySceneDetectorMs: Long,
    /** Minimum time between model runs (0 = every frame; raised when the phone is hot). */
    val minModelIntervalMs: Long,
)

/** Keypoints for the on-screen overlay (raw image pixel coordinates). */
class OverlayFrame(
    val keypoints: FloatArray,
    val numKpts: Int,
    val layoutId: Int,
    val bbox: FloatArray,
    val person: Boolean,
    val imageW: Int,
    val imageH: Int,
    val boxSource: String,
)

data class ProcStats(
    /** Frames delivered by the camera per second. */
    val cameraFps: Double = 0.0,
    /** Frames processed (model run or uploads) per second. */
    val processedFps: Double = 0.0,
    val inferMs: Double = 0.0,
    val poseMs: Double = 0.0,
    val detMs: Double = 0.0,
    val dropped: Long = 0,
    val framesSent: Long = 0,
    val uploadsSent: Long = 0,
    val uploadErrors: Long = 0,
    val lastUploadError: String? = null,
    /** [app.kifive.capture.core.net.UploadBackoff.statusText] while uploads back off, else null. */
    val uploadBackoff: String? = null,
    val lastError: String? = null,
)

/**
 * The processing thread (SPEC 4.7): takes the newest camera image (a one-slot mailbox filled
 * with `acquireLatestImage`; a frame that arrives while the previous one is still waiting
 * replaces it and is counted as dropped, the camera is never blocked), samples the model inputs
 * straight from the YUV planes, runs the pipeline, sends the FRAME, prepares JPEG uploads and
 * closes the image. The model runner is only ever used from this thread.
 */
class FrameProcessor(private val host: Host, private val uploader: JpegUploader) {

    interface Host {
        val deviceId: Long
        fun frameConfig(): FrameConfig
        fun uprightDeg(): Double
        fun metaCache(): FrameMetaCache?
        /** [app.kifive.capture.core.sync.HubTimeEstimator.offsetNs] of the hub link, null before its first ping. */
        fun hubClockOffsetNs(): Long?
        fun send(data: ByteArray, len: Int): Boolean
        fun onOverlay(frame: OverlayFrame?)
        fun onStats(stats: ProcStats)
        /** A model runner failed at run time (e.g. HTP subsystem restart): reload it. */
        fun onRunnerFailed(error: String)
    }

    private val lock = ReentrantLock()
    private val changed = lock.newCondition()
    private var pending: Image? = null
    private var busy = false
    @Volatile
    private var paused = true
    @Volatile
    private var running = false
    private var thread: Thread? = null

    private val newRunner = AtomicReference<RunnerSwap?>(null)
    private class RunnerSwap(val runner: ModelRunner?)

    private var pipeline: TopDownPipeline? = null
    private val snapshot = AtomicBoolean(false)
    private val sensorClock = SensorClock(SystemClock::elapsedRealtimeNanos, System::nanoTime)
    private val calibSlots = CalibSlotPicker()
    private var frameSeq = 0L
    private var frameBuf = ByteArray(Kfv1.frameSize(133))

    // stats (processing thread, except the counters)
    @Volatile
    private var framesIn = 0L
    @Volatile
    private var dropped = 0L
    private var framesSent = 0L
    private var processed = 0L
    private var inferEma = 0.0
    private var poseEma = 0.0
    private var detLast = 0.0
    private var lastError: String? = null
    private var statWindowStart = SystemClock.elapsedRealtime()
    private var statFramesIn = 0L
    private var statProcessed = 0L
    private var cameraFps = 0.0
    private var procFps = 0.0
    private var lastOverlayMs = 0L
    private var lastModelMs = 0L
    private var lastCalibMs = 0L
    private var lastPreviewMs = 0L
    private var backoffMode: PhoneMode? = null
    private var backoffUrl: String? = null

    fun start() {
        if (running) return
        running = true
        thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY)
            loop()
        }, "kf-process").apply { start() }
    }

    fun stop() {
        running = false
        drain()
        lock.withLock { changed.signalAll() }
        thread?.join(2000)
        thread = null
        pipeline?.runner?.close()
        pipeline = null
        newRunner.getAndSet(null)?.runner?.close()
    }

    /** Accept frames again (camera started). */
    fun resume() {
        paused = false
    }

    /** Stop accepting frames, drop the pending one and wait for the in-flight frame to finish. */
    fun drain() {
        paused = true
        lock.withLock {
            pending?.close()
            pending = null
            val until = SystemClock.elapsedRealtime() + 3000
            while (busy && SystemClock.elapsedRealtime() < until) changed.await(50, TimeUnit.MILLISECONDS)
        }
    }

    /** Swap in a new model runner (closes the old one on the processing thread); null = none. */
    fun setRunner(r: ModelRunner?) {
        newRunner.getAndSet(RunnerSwap(r))?.runner?.let { if (it !== r) it.close() }
    }

    fun requestSnapshot() = snapshot.set(true)

    /** ImageReader listener (image thread): acquire the newest image into the mailbox. */
    fun onImageAvailable(reader: ImageReader) {
        val img = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            dropped++
            return
        } ?: return
        framesIn++
        if (paused) {
            img.close()
            return
        }
        lock.withLock {
            pending?.let {
                it.close()
                dropped++
            }
            pending = img
            changed.signalAll()
        }
    }

    private fun loop() {
        while (running) {
            val img: Image = lock.withLock {
                while (running && pending == null) changed.await(250, TimeUnit.MILLISECONDS)
                if (!running) return
                val p = pending!!
                pending = null
                busy = true
                p
            }
            try {
                swapRunner()
                process(img)
            } catch (e: IllegalStateException) {
                // image closed under us (camera stopped)
                lastError = e.message
            } catch (e: Exception) {
                lastError = e.message
                Log.e(TAG, "frame processing failed", e)
            } finally {
                try { img.close() } catch (_: Exception) {}
                lock.withLock {
                    busy = false
                    changed.signalAll()
                }
            }
            updateStats()
        }
    }

    private fun swapRunner() {
        val swap = newRunner.getAndSet(null) ?: return
        val old = pipeline?.runner
        val r = swap.runner
        if (r == null) {
            pipeline = null
        } else {
            val p = pipeline
            if (p == null) pipeline = TopDownPipeline(r, PipelineConfig()) else p.setRunner(r)
            frameBuf = ByteArray(Kfv1.frameSize(r.meta.numKpts))
        }
        if (old != null && old !== r) old.close()
        if (r == null) host.onOverlay(null)
    }

    private fun process(img: Image) {
        val cfg = host.frameConfig()
        // the metadata cache is keyed by the raw SENSOR_TIMESTAMP; the hub gets the phone clock
        val ts = img.timestamp
        val stamp = sensorClock.toRealtime(ts, cfg.timestampRealtime)
        val w = img.width
        val h = img.height
        val p = img.planes
        val planes = YuvPlanes(
            w, h, p[0].buffer, p[0].rowStride, p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride, p[0].pixelStride,
        )
        val meta = host.metaCache()?.lookup(ts)
        val info = CaptureInfo(
            stamp.tsNs, meta?.exposureNs ?: 0L, meta?.rollingSkewNs ?: 0L, w, h, cfg.timestampRealtime, stamp.converted,
        )

        maybeUpload(cfg, planes, info)

        val pipe = pipeline
        val nowMs = SystemClock.elapsedRealtime()
        if (cfg.runModel && pipe != null) {
            if (nowMs - lastModelMs < cfg.minModelIntervalMs) return
            if (pipe.config.detectorInterval != cfg.detectorInterval || pipe.config.emptySceneDetectorMs != cfg.emptySceneDetectorMs) {
                pipe.config = pipe.config.copy(detectorInterval = cfg.detectorInterval, emptySceneDetectorMs = cfg.emptySceneDetectorMs)
            }
            // the tracker box is only valid for consecutive frames: after a pause, detect again
            if (nowMs - lastModelMs > 500) pipe.reset()
            lastModelMs = nowMs
            val res = try {
                pipe.process(YuvSource(planes), host.uprightDeg())
            } catch (e: Exception) {
                // ORT errors (e.g. HTP subsystem restart): drop the runner and let the host reload
                Log.e(TAG, "model run failed", e)
                lastError = "model run failed: ${e.message}"
                pipeline = null
                try { pipe.runner.close() } catch (_: Exception) {}
                host.onOverlay(null)
                host.onRunnerFailed(lastError!!)
                return
            }
            frameSeq = (frameSeq + 1) and 0xFFFFFFFFL
            processed++
            inferEma = if (inferEma == 0.0) res.inferMs else 0.9 * inferEma + 0.1 * res.inferMs
            poseEma = if (poseEma == 0.0) res.poseMs else 0.9 * poseEma + 0.1 * res.poseMs
            if (res.detRan) detLast = res.detMs
            if (cfg.sendFrames) {
                val m = pipe.runner.meta
                val pkt = FrameFactory.build(host.deviceId, frameSeq, m.layoutId, m.numKpts, info, res)
                val n = Kfv1.encodeFrameInto(pkt, frameBuf)
                if (host.send(frameBuf, n)) framesSent++
            }
            val now = SystemClock.elapsedRealtime()
            if (now - lastOverlayMs >= 33) {
                lastOverlayMs = now
                val k = FloatArray(res.keypoints.size) { res.keypoints[it].toFloat() }
                host.onOverlay(
                    OverlayFrame(k, res.numKpts, pipe.runner.meta.layoutId, FloatArray(4) { res.bbox[it].toFloat() },
                        res.person, w, h, res.boxSource.label),
                )
            }
        } else if (cfg.calibIntervalMs > 0 || cfg.previewIntervalMs > 0) {
            processed++
        }
    }

    private fun maybeUpload(cfg: FrameConfig, planes: YuvPlanes, info: CaptureInfo) {
        // failures in another mode or with another hub say nothing about the next upload
        if (cfg.mode != backoffMode || cfg.uploadUrl != backoffUrl) {
            backoffMode = cfg.mode
            backoffUrl = cfg.uploadUrl
            uploader.backoff.reset()
        }
        val url = cfg.uploadUrl ?: return
        val now = SystemClock.elapsedRealtime()
        var slot: Long? = null
        val kind = when {
            snapshot.get() -> JpegUploader.Kind.SNAPSHOT
            cfg.mode == PhoneMode.CALIBRATE && cfg.calibIntervalMs > 0 -> {
                val off = host.hubClockOffsetNs()
                if (off != null) {
                    // synchronised with the other phones: the frame of each hub-time slot; a slot
                    // whose frame cannot be uploaded (uploader busy, backing off) is skipped, never retried
                    val k = calibSlots.pick(info.effectiveTsNs, off, cfg.calibIntervalMs * 1_000_000L, cfg.framePeriodNs) ?: return
                    calibSlots.consume(k)
                    slot = k
                } else if (now - lastCalibMs < cfg.calibIntervalMs) {
                    return // before the hub's first ping: free-running timer, no slot
                }
                JpegUploader.Kind.CALIB
            }
            cfg.previewIntervalMs > 0 && (cfg.mode == PhoneMode.PREVIEW || cfg.mode == PhoneMode.TRACK) &&
                now - lastPreviewMs >= cfg.previewIntervalMs -> JpegUploader.Kind.PREVIEW
            else -> return
        }
        // a hub that keeps refusing uploads (e.g. 409, timestamps not on its clock) gets fewer
        if (kind != JpegUploader.Kind.SNAPSHOT && !uploader.backoff.allow(now)) return
        if (!uploader.isIdle) return
        val w = planes.width
        val h = planes.height
        val full = uploader.obtainBuffer(Nv21.size(w, h)) ?: return
        Nv21.fromPlanes(planes, full)
        var buf = full
        var ow = w
        var oh = h
        if (kind == JpegUploader.Kind.PREVIEW) {
            val f = Nv21.downscaleFactor(w, cfg.previewMaxWidth)
            if (f > 1) {
                val sz = Nv21.downscaledSize(w, h, f)
                val small = uploader.obtainBuffer(Nv21.size(sz[0], sz[1]))
                if (small == null) {
                    uploader.recycle(full)
                    return
                }
                Nv21.downscale(full, w, h, f, small)
                uploader.recycle(full)
                buf = small
                ow = sz[0]
                oh = sz[1]
            }
        }
        val job = JpegUploader.Job(
            url, buf, ow, oh, cfg.jpegQuality, kind, info.captureTsNs, info.exposureNs, info.rollingSkewNs, frameSeq,
            slot,
        )
        if (uploader.submit(job)) {
            when (kind) {
                JpegUploader.Kind.SNAPSHOT -> snapshot.set(false)
                JpegUploader.Kind.CALIB -> lastCalibMs = now
                JpegUploader.Kind.PREVIEW -> lastPreviewMs = now
            }
        }
    }

    private fun updateStats() {
        val now = SystemClock.elapsedRealtime()
        val dt = now - statWindowStart
        if (dt < 500) return
        cameraFps = (framesIn - statFramesIn) * 1000.0 / dt
        procFps = (processed - statProcessed) * 1000.0 / dt
        statFramesIn = framesIn
        statProcessed = processed
        statWindowStart = now
        host.onStats(
            ProcStats(
                cameraFps = cameraFps, processedFps = procFps, inferMs = inferEma, poseMs = poseEma, detMs = detLast,
                dropped = dropped, framesSent = framesSent, uploadsSent = uploader.sent.get(),
                uploadErrors = uploader.failed.get(), lastUploadError = uploader.lastError,
                uploadBackoff = uploader.backoff.statusText(now), lastError = lastError,
            ),
        )
    }

    /** Stats while no frames flow (camera stopped): rates decay to 0. */
    fun idleStats(): ProcStats = ProcStats(dropped = dropped, framesSent = framesSent, uploadsSent = uploader.sent.get(),
        uploadErrors = uploader.failed.get(), lastUploadError = uploader.lastError,
        uploadBackoff = uploader.backoff.statusText(SystemClock.elapsedRealtime()), lastError = lastError)

    companion object {
        const val TAG = "kifive.proc"
    }
}
