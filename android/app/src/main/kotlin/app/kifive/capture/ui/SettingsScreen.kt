package app.kifive.capture.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.kifive.capture.AppSettings
import app.kifive.capture.BackendPref
import app.kifive.capture.BuildConfig
import app.kifive.capture.CaptureController
import app.kifive.capture.ExposureMode
import app.kifive.capture.PERF_MODES
import app.kifive.capture.QuantPref
import app.kifive.capture.RotationMode
import app.kifive.capture.inference.SocInfo

/** All persisted settings (SPEC 4.7 + the hub connection). Changes apply immediately. */
@Composable
fun SettingsScreen(controller: CaptureController, onBack: () -> Unit) {
    val s by controller.settings.flow.collectAsState()
    val ui by controller.ui.collectAsState()
    LaunchedEffect(Unit) { controller.refreshModelLists() }

    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing).verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            OutlinedButton(onClick = onBack) { Text("Back") }
            Spacer(Modifier.width(12.dp))
            Text("Settings", style = MaterialTheme.typography.titleLarge)
        }

        Section("Phone")
        TextSetting("Phone name", s.name) { v -> if (v.isNotBlank()) controller.updateSettings { it.copy(name = v.take(64)) } }
        Text("device_id ${s.deviceIdHex}", fontSize = 12.sp)

        Section("Hub")
        var host by remember(s.hubHost) { mutableStateOf(s.hubHost) }
        Row(verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(
                value = host, onValueChange = { host = it }, singleLine = true, modifier = Modifier.weight(1f),
                label = { Text("Manual hub address host[:port] (empty = discovery)") },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            )
            Spacer(Modifier.width(8.dp))
            Button(onClick = {
                if (host.isBlank()) {
                    controller.updateSettings { it.copy(hubHost = "") }
                } else {
                    controller.connectManual(host)
                }
            }) { Text(if (host.isBlank()) "Use discovery" else "Connect") }
        }
        SwitchSetting("Connect automatically", s.autoConnect) { v -> controller.updateSettings { it.copy(autoConnect = v) } }
        if (ui.discovered.isNotEmpty()) {
            Text("Discovered: " + ui.discovered.joinToString { it.label }, fontSize = 12.sp)
        }

        Section("Camera")
        Choice("Resolution", listOf(Triple(640, 480, "640x480"), Triple(1280, 720, "1280x720"), Triple(1920, 1080, "1920x1080")),
            selected = { it.first == s.width && it.second == s.height }, label = { it.third },
        ) { v -> controller.updateSettings { it.copy(width = v.first, height = v.second) } }
        Choice("Frame rate", listOf(30, 60), selected = { it == s.fps }, label = { "$it fps" }) { v ->
            controller.updateSettings { it.copy(fps = v) }
        }
        if (ui.cameraOptions.size > 1) {
            val cur = if (s.physicalId.isNotEmpty()) "${s.cameraId}:${s.physicalId}" else s.cameraId
            Choice("Camera", ui.cameraOptions, selected = { it.first == cur }, label = { it.second }) { v ->
                val parts = v.first.split(':')
                controller.updateSettings { it.copy(cameraId = parts[0], physicalId = parts.getOrElse(1) { "" }) }
            }
        }
        ui.camera?.let { Text(it.summary(), fontSize = 12.sp) }
        Choice("Upright rotation", RotationMode.entries, selected = { it == s.rotation }, label = { it.label }) { v ->
            controller.updateSettings { it.copy(rotation = v) }
        }
        Text("current θ = %.0f°".format(ui.uprightDeg), fontSize = 12.sp)
        Choice("Exposure", ExposureMode.entries, selected = { it == s.exposureMode }, label = { it.label }) { v ->
            controller.updateSettings { it.copy(exposureMode = v) }
        }
        when (s.exposureMode) {
            ExposureMode.AUTO_LOCK -> NumberSetting("Max exposure (µs) before switching to manual", s.maxExposureUs, 100..100_000) { v ->
                controller.updateSettings { it.copy(maxExposureUs = v) }
            }
            ExposureMode.MANUAL -> {
                NumberSetting("Exposure time (µs)", s.manualExposureUs, 50..100_000) { v -> controller.updateSettings { it.copy(manualExposureUs = v) } }
                NumberSetting("ISO", s.manualIso, 25..25_600) { v -> controller.updateSettings { it.copy(manualIso = v) } }
            }
            ExposureMode.AUTO -> Text("Continuous AE changes brightness and blur during capture; use only for testing.", fontSize = 12.sp)
        }
        SwitchSetting("Focus once and lock on start (when no lock is remembered)", s.autoLockFocus) { v ->
            controller.updateSettings { it.copy(autoLockFocus = v) }
        }
        Text(
            "Remembered focus lock: " + (s.focusLockDiopters?.let { "%.3f diopters".format(it) } ?: "none") +
                " (tap the preview to focus there; keep the lock for calibration and capture)",
            fontSize = 12.sp,
        )

        Section("Model")
        val local = ui.localModels.map { it.meta.id }
        val hub = ui.hubModels.map { it.id }
        val ids = (listOf(s.modelId, AppSettings.DEFAULT_MODEL_ID) + local + hub).distinct()
        Choice("Pose model", ids, selected = { it == s.modelId }, label = { id ->
            id + when {
                id in local -> " (on phone)"
                id in hub -> " (hub)"
                else -> ""
            }
        }) { v -> controller.updateSettings { it.copy(modelId = v) } }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilledTonalButton(onClick = controller::refreshModelLists) { Text("Refresh lists") }
            FilledTonalButton(onClick = controller::reloadModel) { Text("Reload model") }
        }
        for (m in ui.localModels) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("${m.meta.id} [${m.meta.precision}] ${m.source.label}", fontSize = 12.sp, modifier = Modifier.weight(1f))
                if (m.source == app.kifive.capture.models.ModelStore.LocalModel.Source.DOWNLOADED) {
                    OutlinedButton(onClick = { controller.deleteModel(m.meta.id) }) { Text("Delete") }
                }
            }
        }
        ui.model.detail?.let { Text("running: $it", fontSize = 12.sp) }
        if (ui.model.message.isNotEmpty()) Text(ui.model.message, fontSize = 12.sp)
        Choice("Backend", BackendPref.entries, selected = { it == s.backend }, label = { it.label }) { v ->
            controller.updateSettings { it.copy(backend = v) }
        }
        Choice("Quantized (a16w8) variant", QuantPref.entries, selected = { it == s.quantPref }, label = { it.label }) { v ->
            controller.updateSettings { it.copy(quantPref = v) }
        }
        Choice("Performance mode (HTP)", PERF_MODES, selected = { it == s.perfMode }, label = { it }) { v ->
            controller.updateSettings { it.copy(perfMode = v) }
        }
        NumberSetting("Detector interval (frames)", s.detectorInterval, 1..1000) { v -> controller.updateSettings { it.copy(detectorInterval = v) } }
        SwitchSetting("Run the model outside track mode (keypoints in the previews)", s.localPreview) { v ->
            controller.updateSettings { it.copy(localPreview = v) }
        }
        if (controller.sustainedPerformanceSupported) {
            SwitchSetting("Sustained performance mode (steady but lower clocks)", s.sustainedPerformance) { v ->
                controller.updateSettings { it.copy(sustainedPerformance = v) }
            }
        }

        Section("About")
        Text(
            "kifive capture ${BuildConfig.VERSION_NAME} · ONNX Runtime ${BuildConfig.ORT_VERSION} · QNN plugin ${BuildConfig.QNN_PLUGIN_VERSION} " +
                "(QAIRT ${BuildConfig.QNN_RUNTIME_VERSION}) · SoC ${SocInfo.describe()} · Android ${android.os.Build.VERSION.SDK_INT}",
            fontSize = 12.sp,
        )
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun Section(title: String) {
    HorizontalDivider()
    Text(title, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
}

@Composable
private fun <T> Choice(title: String, options: List<T>, selected: (T) -> Boolean, label: (T) -> String, onSelect: (T) -> Unit) {
    Column {
        Text(title, fontSize = 13.sp)
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            for (o in options) {
                FilterChip(selected = selected(o), onClick = { onSelect(o) }, label = { Text(label(o), fontSize = 12.sp) })
            }
        }
    }
}

@Composable
private fun SwitchSetting(title: String, value: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(title, modifier = Modifier.weight(1f))
        Switch(checked = value, onCheckedChange = onChange)
    }
}

@Composable
private fun TextSetting(title: String, value: String, onCommit: (String) -> Unit) {
    var text by remember(value) { mutableStateOf(value) }
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(value = text, onValueChange = { text = it }, label = { Text(title) }, singleLine = true, modifier = Modifier.weight(1f))
        Spacer(Modifier.width(8.dp))
        FilledTonalButton(onClick = { onCommit(text.trim()) }, enabled = text.trim() != value) { Text("Save") }
    }
}

@Composable
private fun NumberSetting(title: String, value: Int, range: IntRange, onCommit: (Int) -> Unit) {
    var text by remember(value) { mutableStateOf(value.toString()) }
    val parsed = text.trim().toIntOrNull()?.takeIf { it in range }
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(
            value = text, onValueChange = { text = it }, label = { Text("$title (${range.first}..${range.last})") }, singleLine = true,
            isError = parsed == null, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f),
        )
        Spacer(Modifier.width(8.dp))
        FilledTonalButton(onClick = { parsed?.let(onCommit) }, enabled = parsed != null && parsed != value) { Text("Save") }
    }
}
