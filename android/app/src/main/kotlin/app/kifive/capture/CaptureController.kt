package app.kifive.capture

import android.content.Context
import android.content.pm.ApplicationInfo
import android.graphics.SurfaceTexture
import android.media.ImageReader
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import app.kifive.capture.camera.CameraController
import app.kifive.capture.camera.FrameMetaCache
import app.kifive.capture.core.messages.CameraStatus
import app.kifive.capture.core.messages.HostPort
import app.kifive.capture.core.messages.HubCommand
import app.kifive.capture.core.messages.HubConfig
import app.kifive.capture.core.messages.ModelStatus
import app.kifive.capture.core.messages.PhoneMode
import app.kifive.capture.core.messages.PhoneStats
import app.kifive.capture.core.messages.PhoneStatus
import app.kifive.capture.core.net.HubChoice
import app.kifive.capture.core.pose.FrameSchedule
import app.kifive.capture.core.pose.ModelMeta
import app.kifive.capture.core.pose.ModelVariants
import app.kifive.capture.core.protocol.Kfv1
import app.kifive.capture.inference.OrtModelRunner
import app.kifive.capture.inference.OrtSessions
import app.kifive.capture.inference.SocInfo
import app.kifive.capture.models.ModelStore
import app.kifive.capture.net.DiscoveredHub
import app.kifive.capture.net.Discovery
import app.kifive.capture.net.HubLink
import app.kifive.capture.net.HubNetwork
import app.kifive.capture.net.JpegUploader
import app.kifive.capture.processing.FrameConfig
import app.kifive.capture.processing.FrameProcessor
import app.kifive.capture.processing.OverlayFrame
import app.kifive.capture.processing.ProcStats
import app.kifive.capture.system.DeviceStatus
import app.kifive.capture.system.UprightSensor
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.URLEncoder

/** Connection to the hub as shown in the UI. */
enum class LinkState { DISCONNECTED, CONNECTING, CONNECTED, LOST }

/** Model loading state for the UI and STATUS. */
data class ModelUi(
    val id: String = "",
    val loaded: Boolean = false,
    val busy: Boolean = false,
    /** "loading", "downloading pose.onnx 12/130 MB", "error: ...". */
    val message: String = "",
    val backend: String? = null,
    val detail: String? = null,
    val fallbackReason: String? = null,
    val layoutId: Int? = null,
    val precision: String? = null,
    val progress: Float? = null,
)

/** Everything the main screen shows. */
data class UiState(
    val link: LinkState = LinkState.DISCONNECTED,
    val hubName: String? = null,
    val hubAddress: String? = null,
    val configured: Boolean = false,
    val mode: PhoneMode = PhoneMode.IDLE,
    val discovered: List<DiscoveredHub> = emptyList(),
    val camera: CameraController.CameraInfo? = null,
    val cameraError: String? = null,
    val control: CameraController.ControlState = CameraController.ControlState(),
    val stats: ProcStats = ProcStats(),
    val model: ModelUi = ModelUi(),
    val uprightDeg: Double = 0.0,
    val device: DeviceStatus.Snapshot? = null,
    /** elapsedRealtime until which the identify flash runs. */
    val identifyUntilMs: Long = 0,
    val localModels: List<ModelStore.LocalModel> = emptyList(),
    val hubModels: List<ModelMeta> = emptyList(),
    val cameraOptions: List<Pair<String, String>> = emptyList(),
    val message: String? = null,
    /** The APK is debuggable (slow Kotlin on ART): shown as a warning. */
    val debugBuild: Boolean = false,
)

/**
 * The app's orchestrator (application-scoped): owns the camera, the processing thread, the hub
 * link, discovery, uploads, models and sensors; applies CONFIG / COMMAND from the hub; sends
 * HELLO / STATUS once per second (SPEC 4.1); exposes [ui] and [overlay] to Compose.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class CaptureController(private val context: Context, val settings: AppSettings) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val modelDispatcher = Dispatchers.IO.limitedParallelism(1)

    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui.asStateFlow()
    private val _overlay = MutableStateFlow<OverlayFrame?>(null)
    val overlay: StateFlow<OverlayFrame?> = _overlay.asStateFlow()

    private val store = ModelStore(context)
    private val sessions = OrtSessions(context)
    private val uploader = JpegUploader()
    private val upright = UprightSensor(context)
    private val deviceStatus = DeviceStatus(context)

    // ---- hub runtime state (guarded by `this`) ----------------------------------------------
    @Volatile private var mode: PhoneMode = PhoneMode.IDLE
    @Volatile private var configured = false
    @Volatile private var httpBase: String? = null
    @Volatile private var hubId: String? = null
    @Volatile private var hubName: String? = null
    @Volatile private var calibIntervalMs = 250
    @Volatile private var previewIntervalMs = 0
    @Volatile private var previewMaxWidth = 640
    @Volatile private var jpegQuality = 90
    @Volatile private var helloDirty = true
    @Volatile private var hubIndex: List<ModelMeta> = emptyList()
    @Volatile private var lastConfigModelId: String? = null

    @Volatile private var cameraInfo: CameraController.CameraInfo? = null
    @Volatile private var lastCameraRequest: CameraController.Request? = null
    @Volatile private var activityStarted = false
    @Volatile private var previewTexture: SurfaceTexture? = null
    /** The on-phone preview is on screen (not covered by Settings or the screen-off overlay). */
    @Volatile private var previewVisible = false
    @Volatile private var thermalStatus = PowerManager.THERMAL_STATUS_NONE
    @Volatile private var lastResolveMs = 0L

    /** This APK is debuggable: ART runs the app's Kotlin code much slower (no inlining, more interpretation). */
    val debuggable: Boolean = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

    /** `PowerManager.isSustainedPerformanceModeSupported` (constant per device / release). */
    val sustainedPerformanceSupported: Boolean =
        context.getSystemService(PowerManager::class.java)?.isSustainedPerformanceModeSupported == true

    /** Set by the activity: its window currently requests sustained performance mode. */
    @Volatile var sustainedPerformanceActive = false
    private var modelJob: Job? = null
    private var identifyJob: Job? = null
    private var persistedFocus: Float? = settings.current.focusLockDiopters

    private val link = HubLink(settings.current.deviceId, object : HubLink.Listener {
        override fun onConfig(config: HubConfig, raw: Map<String, Any?>) = applyConfig(config)
        override fun onCommand(command: HubCommand) = runCommand(command)
    })

    private val discovery = Discovery(context) { hubs ->
        _ui.update { it.copy(discovered = hubs) }
        maybeAutoConnect(hubs)
    }

    // sockets made before a (re)binding of the process still use the old network
    private val hubNet = HubNetwork(context) {
        link.resetSocket()
        discovery.resetSocket()
    }

    private val processor: FrameProcessor = FrameProcessor(object : FrameProcessor.Host {
        override val deviceId: Long get() = settings.current.deviceId
        override fun frameConfig(): FrameConfig = currentFrameConfig()
        override fun uprightDeg(): Double = upright.thetaDeg
        override fun metaCache(): FrameMetaCache = camera.metaCache
        override fun hubClockOffsetNs(): Long? = link.hubClock.offsetNs
        override fun send(data: ByteArray, len: Int): Boolean = link.send(data, len)
        override fun onOverlay(frame: OverlayFrame?) { _overlay.value = frame }
        override fun onStats(stats: ProcStats) = _ui.update { it.copy(stats = stats) }
        override fun onRunnerFailed(error: String) {
            _ui.update { it.copy(model = it.model.copy(loaded = false, message = "error: $error (reloading)")) }
            scope.launch { delay(1000); reloadModel() }
        }
    }, uploader)

    private val camera: CameraController = CameraController(context, object : CameraController.Listener {
        override fun onCameraInfo(info: CameraController.CameraInfo) {
            cameraInfo = info
            val s = settings.current
            upright.configure(info.sensorOrientation, info.facingFront, s.rotation == RotationMode.AUTO_CONTINUOUS, s.rotation.fixedDeg)
            _ui.update { it.copy(camera = info, cameraError = null) }
            // a (re)configured session is streaming from a new ImageReader: accept frames again
            processor.resume()
            helloDirty = true
        }

        override fun onCameraStopped() {
            cameraInfo = null
            _ui.update { it.copy(camera = null) }
            helloDirty = true
        }

        override fun onCameraError(message: String) {
            Log.w(TAG, "camera: $message")
            cameraInfo = null
            _ui.update { it.copy(camera = null, cameraError = message) }
        }

        override fun onControlState(state: CameraController.ControlState) {
            _ui.update { it.copy(control = state) }
            rememberFocus(state)
        }

        override fun onImageAvailable(reader: ImageReader) = processor.onImageAvailable(reader)

        override fun onReaderClosing() = processor.drain()
    })

    init {
        hubNet.start()
        link.start()
        processor.start()
        scope.launch { tickLoop() }
        val s = settings.current
        _ui.update { it.copy(cameraOptions = camera.listCameras(), debugBuild = debuggable) }
        if (s.autoConnect && s.hubHost.isNotBlank()) connectManual(s.hubHost) else discovery.start()
        reloadModel()
    }

    // ---------------------------------------------------------------------------------------
    // lifecycle (from the activity)
    // ---------------------------------------------------------------------------------------

    fun onActivityStart() {
        if (activityStarted) {
            // e.g. a permission result while already started: just make sure the camera runs
            if (lastCameraRequest == null && previewTexture != null) startCamera()
            return
        }
        activityStarted = true
        upright.start()
        if (previewTexture != null) {
            startCamera()
        } else {
            // give the TextureView a moment so the session is created once, with the preview
            scope.launch(Dispatchers.Main) {
                delay(700)
                if (activityStarted && lastCameraRequest == null) startCamera()
            }
        }
    }

    fun onActivityStop() {
        activityStarted = false
        lastCameraRequest = null
        camera.stop() // drains the processor before the ImageReader closes (onReaderClosing)
        upright.stop()
        _overlay.value = null
    }

    /** The UI shows (true) or covers / blanks (false) the camera preview. */
    fun setPreviewVisible(visible: Boolean) {
        previewVisible = visible
    }

    fun setPreviewTexture(st: SurfaceTexture?) {
        if (st === previewTexture) return
        previewTexture = st
        // the session is rebuilt with/without the preview output (the processor is drained
        // before the old ImageReader closes, and resumed in onCameraInfo)
        camera.setPreview(st)
        if (st != null && activityStarted && lastCameraRequest == null) startCamera()
    }

    private fun cameraRequest(s: Settings): CameraController.Request = CameraController.Request(
        width = s.width, height = s.height, fps = s.fps,
        cameraId = s.cameraId.ifEmpty { null }, physicalId = s.physicalId.ifEmpty { null },
        exposureMode = s.exposureMode, manualExposureNs = s.manualExposureUs * 1000L, manualIso = s.manualIso,
        maxExposureNs = s.maxExposureUs * 1000L, focusLockDiopters = s.focusLockDiopters, autoLockFocus = s.autoLockFocus,
    )

    private fun startCamera() {
        if (!activityStarted) return
        val r = cameraRequest(settings.current)
        lastCameraRequest = r
        camera.start(r)
    }

    // ---------------------------------------------------------------------------------------
    // settings changes from the UI
    // ---------------------------------------------------------------------------------------

    fun updateSettings(f: (Settings) -> Settings) {
        val old = settings.current
        settings.update(f)
        val s = settings.current
        if (s.name != old.name) helloDirty = true
        if (s.rotation != old.rotation) {
            cameraInfo?.let { upright.configure(it.sensorOrientation, it.facingFront, s.rotation == RotationMode.AUTO_CONTINUOUS, s.rotation.fixedDeg) }
        }
        val camKeys = listOf(old.width, old.height, old.fps, old.cameraId, old.physicalId, old.exposureMode, old.manualExposureUs, old.manualIso, old.maxExposureUs)
        val newKeys = listOf(s.width, s.height, s.fps, s.cameraId, s.physicalId, s.exposureMode, s.manualExposureUs, s.manualIso, s.maxExposureUs)
        if (camKeys != newKeys) startCamera()
        if (s.modelId != old.modelId || s.backend != old.backend || s.quantPref != old.quantPref || s.perfMode != old.perfMode) reloadModel()
    }

    // ---------------------------------------------------------------------------------------
    // hub connection
    // ---------------------------------------------------------------------------------------

    /** Connect to a discovered hub (any thread: the first HELLO is sent off the caller's thread). */
    fun connectTo(hub: DiscoveredHub) {
        updateSettings { it.copy(lastHubId = hub.hubId, hubHost = "", autoConnect = true) }
        scope.launch(Dispatchers.IO) { retarget(hub) }
    }

    /** Manual `host[:port]` entry; resolves in the background. */
    fun connectManual(text: String) {
        val hp = HostPort.parse(text, Kfv1.PORT_UDP)
        if (hp == null) {
            _ui.update { it.copy(message = "invalid hub address: $text") }
            return
        }
        updateSettings { it.copy(hubHost = text.trim(), autoConnect = true) }
        resolveManual(hp, quiet = false)
    }

    /**
     * Resolve a manual hub address in the background and target it; [quiet] = a periodic retry
     * while the hub is unreachable (no message, and only when the address changed).
     */
    private fun resolveManual(hp: Pair<String, Int>, quiet: Boolean) {
        lastResolveMs = SystemClock.elapsedRealtime()
        scope.launch(Dispatchers.IO) {
            try {
                val addr = InetSocketAddress(hubNet.resolve(hp.first), hp.second)
                if (quiet && addr == link.target) return@launch
                setTarget(addr, hp.first, "http://${hostLiteral(addr.address)}:${Kfv1.PORT_HTTP}")
            } catch (e: Exception) {
                if (!quiet) _ui.update { it.copy(message = "cannot resolve ${hp.first}: ${e.message}", link = LinkState.DISCONNECTED) }
            }
        }
    }

    fun disconnect() {
        updateSettings { it.copy(autoConnect = false) }
        link.setTarget(null)
        hubNet.detach()
        synchronized(this) {
            configured = false
            mode = PhoneMode.IDLE
            hubId = null
        }
        _ui.update { it.copy(link = LinkState.DISCONNECTED, hubName = null, hubAddress = null, configured = false, mode = PhoneMode.IDLE) }
        discovery.start()
    }

    private fun hostLiteral(a: InetAddress): String {
        val h = a.hostAddress ?: return a.hostName
        return if (h.contains(':')) "[${h.substringBefore('%')}]" else h
    }

    /** Target a hub and send HELLO. Does network I/O: never call on the main thread. */
    private fun setTarget(addr: InetSocketAddress, name: String, defaultHttp: String) {
        synchronized(this) {
            configured = false
            helloDirty = true
            httpBase = defaultHttp
            hubName = name
        }
        hubNet.attach(addr.address)
        link.setTarget(addr)
        _ui.update {
            it.copy(link = LinkState.CONNECTING, hubName = name, hubAddress = "${addr.address.hostAddress}:${addr.port}", configured = false)
        }
        sendStatus(hello = true)
    }

    /** Target a discovered hub without changing the settings (the caller is off the main thread). */
    private fun retarget(hub: DiscoveredHub) =
        setTarget(hub.udpAddress, hub.name, "http://${hostLiteral(hub.address)}:${hub.httpPort}")

    /**
     * Connect to the last (or the only) hub when it is discovered, and follow it to a new
     * address when it went silent and now beacons from elsewhere ([HubChoice]). Called from the
     * discovery thread and the tick loop.
     */
    private fun maybeAutoConnect(hubs: List<DiscoveredHub>) {
        val s = settings.current
        val target = link.target
        val stale = target != null && link.silentForMs(SystemClock.elapsedRealtime()) > HUB_SILENT_MS
        val seen = hubs.map { HubChoice.Seen(it.hubId, it.udpAddress == target) }
        val i = HubChoice.pick(target != null, stale, s.autoConnect, s.hubHost.isNotBlank(), s.lastHubId, seen)
        if (i < 0) return
        if (target == null) connectTo(hubs[i]) else retarget(hubs[i])
    }

    /** No answer from the hub: look for it at a new address (its beacon, or the manual name again). */
    private fun findHub(now: Long) {
        maybeAutoConnect(discovery.current)
        val s = settings.current
        if (s.autoConnect && s.hubHost.isNotBlank() && now - lastResolveMs >= HUB_SILENT_MS) {
            HostPort.parse(s.hubHost, Kfv1.PORT_UDP)?.let { resolveManual(it, quiet = true) }
        }
    }

    // ---------------------------------------------------------------------------------------
    // CONFIG / COMMAND (receive thread)
    // ---------------------------------------------------------------------------------------

    private fun applyConfig(c: HubConfig) {
        var restartCamera = false
        var newModel: String? = null
        synchronized(this) {
            c.hubId?.let { hubId = it }
            c.hubName?.let { hubName = it }
            c.httpBase?.takeIf { it.startsWith("http") }?.let { httpBase = it }
            c.mode?.let { mode = it }
            c.calibIntervalMs?.let { calibIntervalMs = it.coerceAtLeast(0) }
            c.previewIntervalMs?.let { previewIntervalMs = it.coerceAtLeast(0) }
            c.previewMaxWidth?.let { previewMaxWidth = it.coerceAtLeast(16) }
            c.jpegQuality?.let { jpegQuality = it }
            if (!configured) helloDirty = true
            configured = true
            val s = settings.current
            val w = c.cameraWidth ?: s.width
            val h = c.cameraHeight ?: s.height
            val f = c.cameraFps ?: s.fps
            if (w != s.width || h != s.height || f != s.fps) restartCamera = true
            if (c.modelId != null && c.modelId != lastConfigModelId) {
                lastConfigModelId = c.modelId
                if (c.modelId != s.modelId || !_ui.value.model.loaded) newModel = c.modelId
            }
            settings.update { it.copy(width = w, height = h, fps = f, lastHubId = c.hubId ?: it.lastHubId, modelId = c.modelId ?: it.modelId) }
        }
        _ui.update { it.copy(configured = true, mode = mode, hubName = hubName, link = LinkState.CONNECTED) }
        if (restartCamera) scope.launch(Dispatchers.Main) { startCamera() }
        if (newModel != null) reloadModel()
    }

    private fun runCommand(cmd: HubCommand) {
        Log.i(TAG, "command ${cmd.cmd}")
        when (cmd.cmd) {
            HubCommand.IDENTIFY -> identify()
            HubCommand.LOCK_FOCUS -> camera.lockFocus()
            HubCommand.UNLOCK_FOCUS -> unlockFocus()
            HubCommand.LOCK_EXPOSURE -> camera.lockExposure()
            HubCommand.UNLOCK_EXPOSURE -> camera.unlockExposure()
            HubCommand.RELOAD_MODEL -> reloadModel()
            HubCommand.SET_NAME -> cmd.name?.takeIf { it.isNotBlank() }?.let { n -> updateSettings { it.copy(name = n.take(64)) } }
            HubCommand.SNAPSHOT -> processor.requestSnapshot()
            else -> Log.w(TAG, "unknown command ${cmd.cmd}")
        }
    }

    // ---------------------------------------------------------------------------------------
    // UI actions
    // ---------------------------------------------------------------------------------------

    fun lockFocus() = camera.lockFocus()

    fun unlockFocus() {
        camera.unlockFocus()
        updateSettings { it.copy(focusLockDiopters = null) }
        persistedFocus = null
    }

    fun focusAt(nx: Double, ny: Double) = camera.focusAt(nx, ny)
    fun lockExposure() = camera.lockExposure()
    fun unlockExposure() = camera.unlockExposure()

    fun identify() {
        _ui.update { it.copy(identifyUntilMs = SystemClock.elapsedRealtime() + 2000) }
        identifyJob?.cancel()
        identifyJob = scope.launch {
            val flash = cameraInfo?.flashAvailable == true
            for (i in 0 until 8) {
                if (flash) camera.setTorch(i % 2 == 0)
                delay(250)
            }
            camera.setTorch(false)
        }
    }

    fun clearMessage() = _ui.update { it.copy(message = null) }

    private fun rememberFocus(st: CameraController.ControlState) {
        val info = cameraInfo ?: return
        if (info.fixedFocus) return
        if (st.focusLocked && !st.focusScanning && st.focusDiopters != null && st.focusDiopters != persistedFocus) {
            persistedFocus = st.focusDiopters
            val d = st.focusDiopters
            settings.update { it.copy(focusLockDiopters = d) }
            helloDirty = true
        }
    }

    // ---------------------------------------------------------------------------------------
    // models
    // ---------------------------------------------------------------------------------------

    fun refreshModelLists() {
        scope.launch(modelDispatcher) {
            val base = httpBase
            if (base != null && link.target != null) {
                try { hubIndex = store.fetchIndex(base) } catch (e: Exception) { Log.w(TAG, "index: ${e.message}") }
            }
            _ui.update { it.copy(localModels = store.listLocal(), hubModels = hubIndex) }
        }
    }

    fun deleteModel(id: String) {
        scope.launch(modelDispatcher) {
            store.delete(id)
            _ui.update { it.copy(localModels = store.listLocal()) }
        }
    }

    fun reloadModel() {
        modelJob?.cancel()
        modelJob = scope.launch(modelDispatcher) { loadModel(settings.current) }
    }

    private fun setModelUi(f: (ModelUi) -> ModelUi) = _ui.update { it.copy(model = f(it.model)) }

    private suspend fun loadModel(s: Settings) {
        val requested = s.modelId
        setModelUi { ModelUi(id = requested, busy = true, message = "loading") }
        processor.setRunner(null)
        val base = httpBase
        if (base != null && link.target != null) {
            try {
                hubIndex = store.fetchIndex(base)
            } catch (e: Exception) {
                Log.w(TAG, "cannot fetch the hub's model index: ${e.message}")
            }
        }
        val id = store.chooseVariant(requested, hubIndex, s.quantPref)
        var found = store.find(id)
        if (found == null) {
            val onHub = hubIndex.firstOrNull { it.id == id } ?: hubIndex.firstOrNull { it.id == requested }
            if (onHub != null && base != null) {
                try {
                    found = download(base, onHub)
                } catch (e: Exception) {
                    setModelUi { it.copy(busy = false, progress = null, message = "error: download of ${onHub.id} failed: ${e.message}") }
                    _ui.update { it.copy(localModels = store.listLocal()) }
                    helloDirty = true
                    return
                }
            } else {
                found = store.find(requested)
            }
        }
        _ui.update { it.copy(localModels = store.listLocal(), hubModels = hubIndex) }
        if (found == null) {
            setModelUi {
                it.copy(busy = false, progress = null, message = "model $id not on this phone" +
                    if (base == null) " (connect to a hub or adb push it)" else " and not on the hub")
            }
            helloDirty = true
            return
        }
        val local: ModelStore.LocalModel = found
        setModelUi { it.copy(id = local.meta.id, message = "verifying", progress = null) }
        if (!store.verify(local)) {
            setModelUi { it.copy(busy = false, message = "error: sha256 mismatch in ${local.dir.name} (re-download or re-push)") }
            helloDirty = true
            return
        }
        setModelUi { it.copy(message = if (s.backend == BackendPref.CPU) "creating CPU session" else "creating session (first QNN compile can take a minute)") }
        fun create(m: ModelStore.LocalModel) = OrtModelRunner.create(sessions, m.meta, m.dir, m.cacheKey, s.backend, s.perfMode)
        try {
            // Auto quantization: an fp32 model that does not compile for this SoC's NPU (no fp16
            // on the HTP, also on SoCs missing from the table) is retried as its a16w8 variant
            val retryQuantized = s.quantPref == QuantPref.AUTO && s.backend != BackendPref.CPU && !local.meta.isQuantized
            var fp32Failure: String? = null
            val runner = if (!retryQuantized) create(local) else ModelVariants.withQuantizedFallback(
                load = {
                    try {
                        create(local).also { fp32Failure = it.fallbackReason }
                    } catch (e: Exception) {
                        fp32Failure = OrtSessions.describe(e)
                        throw e
                    }
                },
                onNpu = { it.backend == OrtSessions.BACKEND_QNN },
                loadQuantized = {
                    quantizedVariant(local.meta, base)?.let { q ->
                        setModelUi { it.copy(id = q.meta.id, busy = true, progress = null, message = "${local.meta.id} failed on the NPU, trying ${q.meta.id}") }
                        create(q)
                    }
                },
            )
            val meta = runner.meta
            val detail = runner.detail + if (meta.id != local.meta.id) "; ${meta.id} because ${local.meta.id} failed on the NPU: $fp32Failure" else ""
            processor.setRunner(runner)
            setModelUi {
                ModelUi(
                    id = meta.id, loaded = true, busy = false, message = "", backend = runner.backend,
                    detail = detail, fallbackReason = runner.fallbackReason, layoutId = meta.layoutId,
                    precision = meta.precision,
                )
            }
            Log.i(TAG, "model ${meta.id} ready: $detail${runner.fallbackReason?.let { " (QNN fallback: $it)" } ?: ""}")
        } catch (e: Throwable) {
            Log.e(TAG, "cannot create sessions for ${local.meta.id}", e)
            setModelUi { it.copy(busy = false, loaded = false, message = "error: ${OrtSessions.describe(e)}") }
        }
        helloDirty = true
    }

    private fun download(base: String, meta: ModelMeta): ModelStore.LocalModel {
        setModelUi { it.copy(id = meta.id, message = "downloading", progress = 0f) }
        return store.download(base, meta) { stage, done, total ->
            val p = if (total > 0) done.toFloat() / total else null
            setModelUi { it.copy(message = "downloading $stage %.0f/%.0f MB".format(done / 1e6, total.coerceAtLeast(0) / 1e6), progress = p) }
        }
    }

    /** The verified quantized variant of fp32 model [fp32] (on the phone, else downloaded from the hub), or null. */
    private fun quantizedVariant(fp32: ModelMeta, base: String?): ModelStore.LocalModel? {
        val id = ModelVariants.quantizedOf(fp32.id, store.listLocal().map { it.meta } + hubIndex) ?: return null
        val q = store.find(id) ?: run {
            val onHub = hubIndex.firstOrNull { it.id == id } ?: return null
            if (base == null) return null
            try {
                download(base, onHub)
            } catch (e: Exception) {
                Log.w(TAG, "download of $id failed: ${e.message}")
                return null
            }
        }
        return q.takeIf { store.verify(it) }
    }

    // ---------------------------------------------------------------------------------------
    // periodic: HELLO / STATUS, link state, device status
    // ---------------------------------------------------------------------------------------

    private suspend fun tickLoop() {
        while (scope.isActive) {
            try {
                tick()
            } catch (e: Exception) {
                Log.e(TAG, "tick failed", e)
            }
            delay(1000)
        }
    }

    private fun tick() {
        val now = SystemClock.elapsedRealtime()
        val dev = deviceStatus.read()
        thermalStatus = dev.thermalStatus
        val rx = link.lastRxMs
        val target = link.target
        val state = when {
            target == null -> LinkState.DISCONNECTED
            rx == 0L -> LinkState.CONNECTING
            now - rx <= 3000 -> LinkState.CONNECTED
            else -> LinkState.LOST
        }
        if (state == LinkState.LOST && configured && now - rx > HUB_SILENT_MS) {
            // the hub went away: announce ourselves again so a restarted hub re-configures us
            configured = false
            helloDirty = true
        }
        val searching = if (target == null) settings.current.autoConnect else link.silentForMs(now) > HUB_SILENT_MS
        if (searching) findHub(now)
        // listen for beacons (MulticastLock held) only while we have no working hub link
        if (state == LinkState.CONNECTED) {
            if (discovery.isRunning) discovery.stop()
        } else if (!discovery.isRunning) {
            discovery.start()
        }
        val stats = if (cameraInfo == null) processor.idleStats() else _ui.value.stats
        _ui.update {
            it.copy(link = state, configured = configured, mode = mode, device = dev, uprightDeg = upright.thetaDeg, stats = stats)
        }
        if (target != null) {
            if (!configured || helloDirty) sendStatus(hello = true) else sendStatus(hello = false)
        }
    }

    private fun sendStatus(hello: Boolean) {
        if (link.target == null) return
        val body = buildStatus().toJson()
        try {
            if (link.send(Kfv1.encodeJson(if (hello) Kfv1.MSG_HELLO else Kfv1.MSG_STATUS, body))) {
                if (hello && configured) helloDirty = false
            }
        } catch (e: IllegalArgumentException) {
            Log.e(TAG, "status too large: ${e.message}")
        }
    }

    fun buildStatus(): PhoneStatus {
        val s = settings.current
        val u = _ui.value
        val ci = cameraInfo
        val ctl = u.control
        val cam = if (ci != null) {
            CameraStatus(
                cameraId = ci.cameraId, physicalId = ci.physicalId, width = ci.width, height = ci.height, fps = ci.fps,
                timestampSource = if (ci.timestampRealtime) "REALTIME" else "UNKNOWN",
                sensorOrientation = ci.sensorOrientation, uprightRotationDeg = upright.thetaDeg,
                focusLocked = ctl.focusLocked, focusDistanceDiopters = ctl.focusDiopters?.toDouble()?.let { Math.round(it * 1000) / 1000.0 },
                exposureLocked = ctl.exposureLocked, exposureNs = ctl.exposureNs, iso = ctl.iso,
                intrinsicsHint = ci.intrinsicsHint?.map { Math.round(it * 1000) / 1000.0 }?.toDoubleArray(),
                distortionHint = ci.distortionHint,
            )
        } else {
            CameraStatus(width = s.width, height = s.height, fps = s.fps, uprightRotationDeg = upright.thetaDeg)
        }
        val m = u.model
        val dev = u.device
        val st = u.stats
        return PhoneStatus(
            deviceId = s.deviceIdHex,
            name = s.name,
            deviceModel = Build.MODEL,
            soc = SocInfo.socModel.ifEmpty { null },
            androidSdk = Build.VERSION.SDK_INT,
            appVersion = BuildConfig.VERSION_NAME,
            state = mode,
            camera = cam,
            model = ModelStatus(
                id = m.id.ifEmpty { s.modelId }, layoutId = m.layoutId, backend = m.backend, loaded = m.loaded,
                error = (m.fallbackReason ?: m.message.takeIf { it.startsWith("error") })?.take(200), precision = m.precision,
                detail = m.detail?.take(160),
            ),
            stats = PhoneStats(
                fps = round1(st.processedFps), inferMs = round1(st.inferMs) ?: 0.0, detMs = round1(st.detMs) ?: 0.0,
                dropped = st.dropped, batteryPct = dev?.batteryPct, batteryTempC = dev?.batteryTempC,
                thermalStatus = dev?.thermalStatus, charging = dev?.charging,
                cameraFps = round1(st.cameraFps), frameMs = round1(st.frameMs), copyMs = round2(st.copyMs),
                sampleMs = round1(st.sampleMs), poseMs = round1(st.poseMs), decodeMs = round2(st.decodeMs),
                detInputMs = round1(st.detInputMs), detRunMs = round1(st.detRunMs), detPerS = round1(st.detPerS),
                intervalP50Ms = round1(st.intervalP50Ms), intervalP90Ms = round1(st.intervalP90Ms),
                intervalMaxMs = round1(st.intervalMaxMs), powerSave = dev?.powerSave,
                sustainedPerf = sustainedPerformanceActive, debuggable = debuggable, thermalHeadroom = dev?.thermalHeadroom,
            ),
        )
    }

    /** One decimal; null for NaN (no sample yet: the key is omitted = unknown). */
    private fun round1(v: Double): Double? = if (v.isFinite()) Math.round(v * 10) / 10.0 else null

    private fun round2(v: Double): Double? = if (v.isFinite()) Math.round(v * 100) / 100.0 else null

    @Volatile private var uploadUrlCache: Triple<String, String, String>? = null

    /** `{http_base}/api/phones/{device_id}/frame` (SPEC 5), cached (called per frame). */
    private fun uploadUrl(base: String, deviceIdHex: String): String {
        uploadUrlCache?.let { (b, d, u) -> if (b == base && d == deviceIdHex) return u }
        val u = "$base/api/phones/${URLEncoder.encode(deviceIdHex, "UTF-8")}/frame"
        uploadUrlCache = Triple(base, deviceIdHex, u)
        return u
    }

    private fun currentFrameConfig(): FrameConfig {
        val s = settings.current
        val m = mode
        val connected = link.target != null && configured
        val base = httpBase
        val url = if (connected && base != null) uploadUrl(base, s.deviceIdHex) else null
        val runModel = FrameSchedule.runModel(m, s.localPreview, previewVisible)
        val hot = thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE
        val fps = cameraInfo?.fps ?: s.fps
        return FrameConfig(
            mode = m, runModel = runModel, sendFrames = FrameSchedule.sendFrames(m, connected, runModel),
            calibIntervalMs = calibIntervalMs, previewIntervalMs = if (m == PhoneMode.PREVIEW && previewIntervalMs <= 0) 500 else previewIntervalMs,
            previewMaxWidth = previewMaxWidth, jpegQuality = jpegQuality, uploadUrl = url,
            timestampRealtime = cameraInfo?.timestampRealtime == true, detectorInterval = s.detectorInterval.coerceIn(1, 1000),
            framePeriodNs = camera.frameInterval.periodNs(fps),
            emptySceneDetectorMs = FrameSchedule.emptySceneDetectorMs(m, hot),
            minModelIntervalMs = FrameSchedule.minModelIntervalMs(m, hot),
        )
    }

    companion object {
        const val TAG = "kifive"
        /** A hub silent for this long is looked for at a new address (and re-HELLOed). */
        private const val HUB_SILENT_MS = 5000L
    }
}
