package app.kifive.capture.ui

import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.os.SystemClock
import android.view.TextureView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import app.kifive.capture.CaptureController
import app.kifive.capture.LinkState
import app.kifive.capture.UiState
import app.kifive.capture.camera.CameraController
import app.kifive.capture.core.layout.Layouts
import app.kifive.capture.core.messages.PhoneMode
import app.kifive.capture.processing.OverlayFrame
import app.kifive.capture.system.DeviceStatus
import kotlinx.coroutines.delay

/**
 * Root: permission gate, then the main screen with the settings on top of it. The main screen
 * (and its TextureView) stays composed under the settings, so opening them does not rebuild the
 * camera session.
 */
@Composable
fun KiFiveRoot(
    controller: CaptureController,
    permissionGranted: Boolean,
    localNetworkDenied: Boolean,
    requestPermission: () -> Unit,
    setDimmed: (Boolean) -> Unit,
) {
    var showSettings by rememberSaveable { mutableStateOf(false) }
    if (!permissionGranted) {
        PermissionScreen(requestPermission)
        return
    }
    Box(Modifier.fillMaxSize()) {
        MainScreen(
            controller, localNetworkDenied, requestPermission, onOpenSettings = { showSettings = true },
            setDimmed = setDimmed, covered = showSettings,
        )
        if (showSettings) {
            androidx.activity.compose.BackHandler { showSettings = false }
            // an opaque surface that also keeps touches from reaching the preview below
            Surface(Modifier.fillMaxSize()) { SettingsScreen(controller, onBack = { showSettings = false }) }
        }
    }
}

@Composable
private fun PermissionScreen(requestPermission: () -> Unit) {
    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).windowInsetsPadding(WindowInsets.safeDrawing).padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("kifive capture needs the camera", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(8.dp))
        Text("Keypoints are computed on this phone and sent to the kifive hub on your network. No images leave the phone except calibration/preview JPEGs the hub asks for.")
        Spacer(Modifier.height(16.dp))
        Button(onClick = requestPermission) { Text("Allow camera") }
    }
}

@Composable
fun MainScreen(
    controller: CaptureController,
    localNetworkDenied: Boolean,
    requestPermission: () -> Unit,
    onOpenSettings: () -> Unit,
    setDimmed: (Boolean) -> Unit,
    covered: Boolean,
) {
    val ui by controller.ui.collectAsState()
    val overlay by controller.overlay.collectAsState()
    val settings by controller.settings.flow.collectAsState()
    var dark by rememberSaveable { mutableStateOf(false) }
    var hubDialog by remember { mutableStateOf(false) }
    val displayRotation = rememberDisplayRotationDeg()
    var viewSize by remember { mutableStateOf(IntSize.Zero) }

    LaunchedEffect(dark) { setDimmed(dark) }
    DisposableEffect(dark, covered) {
        controller.setPreviewVisible(!dark && !covered)
        onDispose { controller.setPreviewVisible(false) }
    }
    val cam = ui.camera
    val geometry = remember(cam, viewSize, displayRotation) {
        if (cam != null && viewSize.width > 0 && viewSize.height > 0) {
            PreviewGeometry(cam, viewSize.width.toFloat(), viewSize.height.toFloat(), displayRotation)
        } else {
            null
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        CameraPreview(controller, geometry, Modifier.fillMaxSize().onSizeChanged { viewSize = it })
        if (geometry != null) KeypointOverlay(overlay, geometry, Modifier.fillMaxSize())

        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
            StatusPanel(ui, settings.name, settings.deviceIdHex)
            if (localNetworkDenied) {
                Row(
                    Modifier.fillMaxWidth().background(OverlayColors.panel).padding(horizontal = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        "Local network access denied: the hub cannot be reached.",
                        color = MaterialTheme.colorScheme.error, fontSize = 12.sp, modifier = Modifier.weight(1f),
                    )
                    TextButton(onClick = requestPermission) { Text("Allow") }
                }
            }
            Spacer(Modifier.weight(1f))
            ControlBar(
                ui = ui,
                onConnect = { hubDialog = true },
                onDisconnect = controller::disconnect,
                onFocus = { if (ui.control.focusLocked) controller.unlockFocus() else controller.lockFocus() },
                onExposure = { if (ui.control.exposureLocked) controller.unlockExposure() else controller.lockExposure() },
                onDark = { dark = true },
                onSettings = onOpenSettings,
            )
        }
        IdentifyFlash(ui.identifyUntilMs)
        if (dark) {
            Box(
                Modifier.fillMaxSize().background(Color.Black).clickable { dark = false },
                contentAlignment = Alignment.BottomCenter,
            ) {
                Text(
                    "screen off - tap to wake   ${ui.stats.processedFps.fmt(0)} fps   ${linkText(ui)}",
                    color = Color(0xFF303030), fontSize = 12.sp, modifier = Modifier.padding(24.dp),
                )
            }
        }
    }
    if (hubDialog) HubDialog(controller, ui, settings.hubHost, onDismiss = { hubDialog = false })
    ui.message?.let { msg ->
        AlertDialog(
            onDismissRequest = controller::clearMessage,
            confirmButton = { TextButton(onClick = controller::clearMessage) { Text("OK") } },
            text = { Text(msg) },
        )
    }
}

/** TextureView preview; tap = tap-to-focus at that point. */
@Composable
private fun CameraPreview(controller: CaptureController, geometry: PreviewGeometry?, modifier: Modifier) {
    AndroidView(
        factory = { ctx ->
            TextureView(ctx).apply {
                surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                    override fun onSurfaceTextureAvailable(st: SurfaceTexture, width: Int, height: Int) = controller.setPreviewTexture(st)
                    override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, width: Int, height: Int) = Unit
                    override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                        controller.setPreviewTexture(null)
                        return true
                    }

                    override fun onSurfaceTextureUpdated(st: SurfaceTexture) = Unit
                }
            }
        },
        update = { tv ->
            val m = Matrix()
            geometry?.let { m.setValues(it.textureMatrix) }
            tv.setTransform(m)
        },
        modifier = modifier.pointerInput(geometry) {
            detectTapGestures { p ->
                geometry?.let { g ->
                    val (nx, ny) = g.viewToNormalised(p.x, p.y)
                    if (nx in 0.0..1.0 && ny in 0.0..1.0) controller.focusAt(nx, ny)
                }
            }
        },
    )
}

/** Skeleton + person box in raw-image coordinates, mapped like the preview. */
@Composable
private fun KeypointOverlay(frame: OverlayFrame?, geometry: PreviewGeometry, modifier: Modifier) {
    Canvas(modifier) {
        val f = frame ?: return@Canvas
        if (!f.person || f.imageW != geometry.mapping.imageW || f.imageH != geometry.mapping.imageH) return@Canvas
        val m = geometry.mapping
        val k = f.keypoints
        val n = f.numKpts
        val pts = Array(n) { i ->
            val p = m.mapKeypoint(k[3 * i].toDouble(), k[3 * i + 1].toDouble())
            Offset(p[0].toFloat(), p[1].toFloat())
        }
        val layout = Layouts.getOrNull(f.layoutId)
        val thr = 0.3f
        // person box (axis-aligned image bounds)
        val b = f.bbox
        val corners = listOf(b[0] to b[1], b[2] to b[1], b[2] to b[3], b[0] to b[3]).map { (x, y) ->
            val p = m.matrix.apply(x + 0.5, y + 0.5)
            Offset(p[0].toFloat(), p[1].toFloat())
        }
        val path = Path().apply {
            moveTo(corners[0].x, corners[0].y)
            for (c in corners.drop(1)) lineTo(c.x, c.y)
            close()
        }
        drawPath(path, OverlayColors.box, style = Stroke(width = 2f))
        if (layout != null) {
            for ((a, c) in layout.skeletonEdges) {
                if (a >= n || c >= n || k[3 * a + 2] < thr || k[3 * c + 2] < thr) continue
                val col = colorFor(f.layoutId, a)
                drawLine(col, pts[a], pts[c], strokeWidth = if (a >= 23 && f.layoutId == 1) 1.5f else 4f)
            }
        }
        for (i in 0 until n) {
            if (k[3 * i + 2] < thr) continue
            val face = f.layoutId == 1 && i in 23..90
            drawCircle(colorFor(f.layoutId, i), radius = if (face) 1.8f else 5f, center = pts[i])
        }
    }
}

private fun colorFor(layoutId: Int, i: Int): Color = when {
    layoutId == 1 && i in 23..90 -> OverlayColors.face
    layoutId == 1 && i in 91..111 -> OverlayColors.left
    layoutId == 1 && i in 112..132 -> OverlayColors.right
    i in listOf(1, 3, 5, 7, 9, 11, 13, 15) || (layoutId == 1 && i in 17..19) || (layoutId == 2 && i in listOf(20, 22, 24)) -> OverlayColors.left
    i in listOf(2, 4, 6, 8, 10, 12, 14, 16) || (layoutId == 1 && i in 20..22) || (layoutId == 2 && i in listOf(21, 23, 25)) -> OverlayColors.right
    else -> OverlayColors.body
}

private fun Double.fmt(d: Int): String = "%.${d}f".format(this)

/** A stage time in ms ("-" before the first sample). */
private fun Double.ms(): String = if (isFinite()) (if (this < 10.0) "%.1f" else "%.0f").format(this) else "-"

private fun linkText(ui: UiState): String = when (ui.link) {
    LinkState.DISCONNECTED -> "no hub"
    LinkState.CONNECTING -> "connecting to ${ui.hubName ?: ui.hubAddress ?: "hub"}"
    LinkState.CONNECTED -> "hub ${ui.hubName ?: ""}" + if (ui.configured) "" else " (waiting for CONFIG)"
    LinkState.LOST -> "hub ${ui.hubName ?: ""} not responding"
}

@Composable
private fun StatusPanel(ui: UiState, name: String, deviceId: String) {
    val mono = FontFamily.Monospace
    Column(
        Modifier.fillMaxWidth().background(OverlayColors.panel).padding(horizontal = 10.dp, vertical = 6.dp),
    ) {
        val linkColor = when (ui.link) {
            LinkState.CONNECTED -> Color(0xFF81C784)
            LinkState.CONNECTING -> Color(0xFFFFF176)
            LinkState.LOST -> Color(0xFFFF8A65)
            LinkState.DISCONNECTED -> Color(0xFF9E9E9E)
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(name, style = MaterialTheme.typography.titleMedium, color = Color.White)
            Spacer(Modifier.padding(4.dp))
            Text("●", color = linkColor)
            Spacer(Modifier.padding(2.dp))
            Text(
                linkText(ui) + "  ·  " + ui.mode.wire.uppercase(),
                color = Color.White, fontSize = 13.sp,
            )
        }
        val cam = ui.camera
        val ctl = ui.control
        val camLine = if (cam != null) {
            "cam ${cam.cameraId}${cam.physicalId?.let { "/$it" } ?: ""} ${cam.width}x${cam.height}@${cam.fps}  θ ${ui.uprightDeg.fmt(0)}°  " +
                "focus ${if (ctl.focusLocked) "locked" else if (ctl.focusScanning) "scanning" else "auto"}" +
                (ctl.focusDiopters?.let { " %.2fD".format(it) } ?: "") +
                "  exp ${if (ctl.exposureLocked) (if (ctl.exposureManual) "manual" else "locked") else "auto"}" +
                (ctl.exposureNs?.let { " %.2fms".format(it / 1e6) } ?: "") + (ctl.iso?.let { " ISO$it" } ?: "")
        } else {
            ui.cameraError?.let { "camera: $it" } ?: "camera starting…"
        }
        Text(camLine, color = Color.White, fontSize = 11.sp, fontFamily = mono)
        val st = ui.stats
        val dev = ui.device
        val m = ui.model
        val perf = "fps ${st.processedFps.fmt(1)} (cam ${st.cameraFps.fmt(1)})  frame ${st.frameMs.ms()}: copy ${st.copyMs.ms()}" +
            " crop ${st.sampleMs.ms()} pose ${st.poseMs.ms()} dec ${st.decodeMs.ms()}  drop ${st.dropped}"
        Text(perf, color = Color.White, fontSize = 11.sp, fontFamily = mono)
        val gaps = st.intervalMaxMs.isFinite() && st.intervalMaxMs > 100.0
        Text(
            "interval p50 ${st.intervalP50Ms.ms()} p90 ${st.intervalP90Ms.ms()} max ${st.intervalMaxMs.ms()}  " +
                "det ${st.detMs.ms()} (input ${st.detInputMs.ms()} run ${st.detRunMs.ms()}) ${st.detPerS.fmt(1)}/s",
            color = if (gaps) Color(0xFFFFB74D) else Color.White, fontSize = 11.sp, fontFamily = mono,
        )
        val thermal = dev?.let { DeviceStatus.thermalLabel(it.thermalStatus) } ?: "?"
        val hot = (dev?.thermalStatus ?: 0) >= android.os.PowerManager.THERMAL_STATUS_MODERATE
        val thermalColor = if (hot) Color(0xFFFF5252) else Color.White
        Text(
            "model ${m.id.ifEmpty { "-" }} ${m.backend?.let { "[$it]" } ?: ""}  thermal $thermal  " +
                "bat ${dev?.batteryPct ?: "?"}% ${dev?.batteryTempC?.fmt(1) ?: "?"}°C${if (dev?.charging == true) " chg" else ""}  id $deviceId",
            color = thermalColor, fontSize = 11.sp, fontFamily = mono,
        )
        if (m.message.isNotEmpty()) {
            Text(m.message, color = if (m.message.startsWith("error")) MaterialTheme.colorScheme.error else Color(0xFFFFF176), fontSize = 12.sp)
            m.progress?.let { LinearProgressIndicator(progress = { it }, modifier = Modifier.fillMaxWidth()) }
        }
        m.fallbackReason?.let { Text("CPU fallback: $it", color = Color(0xFFFFB74D), fontSize = 11.sp) }
        if (ui.debugBuild) {
            Text(
                "debuggable build: ART runs the app's code several times slower; install a release build for capture",
                color = Color(0xFFFF8A65), fontSize = 11.sp,
            )
        }
        if (dev?.powerSave == true) {
            Text("battery saver is on: the system throttles the phone; turn it off for capture", color = Color(0xFFFF8A65), fontSize = 11.sp)
        } else if (dev?.lowBattery == true) {
            Text("battery ${dev.batteryPct}% and not charging: plug in (phones throttle when nearly empty)", color = Color(0xFFFFB74D), fontSize = 11.sp)
        }
        if (hot) {
            Text(
                "phone is hot ($thermal): detector and preview keypoints slowed down; use Screen off, a fan or 30 fps",
                color = Color(0xFFFF8A65), fontSize = 11.sp,
            )
        }
        cam?.note?.let { Text(it, color = Color(0xFFFFB74D), fontSize = 11.sp) }
        st.lastUploadError?.let { Text("upload: $it", color = Color(0xFFFF8A65), fontSize = 11.sp) }
        st.uploadBackoff?.let { Text("uploads backing off: $it", color = Color(0xFFFF8A65), fontSize = 11.sp) }
    }
}

@Composable
private fun ControlBar(
    ui: UiState,
    onConnect: () -> Unit,
    onDisconnect: () -> Unit,
    onFocus: () -> Unit,
    onExposure: () -> Unit,
    onDark: () -> Unit,
    onSettings: () -> Unit,
) {
    Row(
        Modifier.fillMaxWidth().background(OverlayColors.panel).horizontalScroll(rememberScrollState()).padding(8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (ui.link == LinkState.DISCONNECTED) {
            Button(onClick = onConnect) { Text("Connect") }
        } else {
            FilledTonalButton(onClick = onDisconnect) { Text("Disconnect") }
        }
        val cam = ui.camera
        FilledTonalButton(onClick = onFocus, enabled = cam != null && !cam.fixedFocus) {
            Text(if (ui.control.focusLocked) "Unlock focus" else "Lock focus")
        }
        FilledTonalButton(onClick = onExposure, enabled = cam != null) {
            Text(if (ui.control.exposureLocked) "Unlock exposure" else "Lock exposure")
        }
        FilledTonalButton(onClick = onDark) { Text("Screen off") }
        FilledTonalButton(onClick = onSettings) { Text("Settings") }
    }
}

/** The hub's `identify` command: flash the screen for 2 s. */
@Composable
private fun IdentifyFlash(untilMs: Long) {
    var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    LaunchedEffect(untilMs) {
        while (SystemClock.elapsedRealtime() < untilMs) {
            now = SystemClock.elapsedRealtime()
            delay(50)
        }
        now = SystemClock.elapsedRealtime()
    }
    if (now < untilMs && ((untilMs - now) / 250) % 2 == 0L) {
        Box(Modifier.fillMaxSize().background(Color.White), contentAlignment = Alignment.Center) {
            Text("IDENTIFY", color = Color.Black, fontSize = 48.sp)
        }
    }
}

@Composable
private fun HubDialog(controller: CaptureController, ui: UiState, savedHost: String, onDismiss: () -> Unit) {
    var host by remember { mutableStateOf(savedHost) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Connect to a hub") },
        text = {
            Column {
                if (ui.discovered.isEmpty()) {
                    Text("Searching for hubs on this network (UDP ${app.kifive.capture.core.protocol.Kfv1.PORT_BEACON})…", fontSize = 13.sp)
                } else {
                    for (h in ui.discovered) {
                        TextButton(onClick = { controller.connectTo(h); onDismiss() }) { Text(h.label) }
                    }
                }
                HorizontalDivider(Modifier.padding(vertical = 8.dp))
                OutlinedTextField(
                    value = host,
                    onValueChange = { host = it },
                    label = { Text("Hub address (host[:port])") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Done),
                )
            }
        },
        confirmButton = {
            TextButton(enabled = host.isNotBlank(), onClick = { controller.connectManual(host); onDismiss() }) { Text("Connect") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

/** Mode label for the settings screen. */
fun PhoneMode.label(): String = wire.replaceFirstChar { it.uppercase() }

/** Camera summary for the settings screen. */
fun CameraController.CameraInfo.summary(): String =
    "camera $cameraId${physicalId?.let { " (lens $it)" } ?: ""}: ${width}x$height @ $fps fps, sensor orientation $sensorOrientation°, " +
        "timestamps ${if (timestampRealtime) "REALTIME" else "UNKNOWN (converted to elapsedRealtime)"}, manual sensor ${if (hasManualSensor) "yes" else "no"}" +
        (intrinsicsHint?.let { " , K hint fx=%.1f fy=%.1f cx=%.1f cy=%.1f".format(it[0], it[1], it[2], it[3]) } ?: "")
