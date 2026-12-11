package app.kifive.capture

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import app.kifive.capture.ui.KiFiveRoot
import app.kifive.capture.ui.KiFiveTheme

/**
 * The single activity: keeps the screen on, handles the CAMERA permission and ties the camera
 * to the activity lifecycle (started/stopped); networking lives in the application-scoped
 * [CaptureController]. Rotation is handled in-place (configChanges) so the camera keeps running.
 */
class MainActivity : ComponentActivity() {
    private val controller: CaptureController get() = (application as KiFiveApp).controller
    private var permissionGranted by mutableStateOf(false)
    private var localNetworkDenied by mutableStateOf(false)
    private var started = false

    private val permissionLauncher = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        permissionGranted = hasPermission(Manifest.permission.CAMERA)
        localNetworkDenied = LOCAL_NETWORK != null && result[LOCAL_NETWORK] == false
        if (permissionGranted && started) controller.onActivityStart()
    }

    private fun hasPermission(p: String) = checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED

    /** CAMERA, plus ACCESS_LOCAL_NETWORK on API 37+ (traffic to the hub on the LAN). */
    private fun missingPermissions(): Array<String> =
        listOfNotNull(Manifest.permission.CAMERA, LOCAL_NETWORK).filter { !hasPermission(it) }.toTypedArray()

    private fun requestPermissions() {
        val missing = missingPermissions()
        if (missing.isNotEmpty()) permissionLauncher.launch(missing)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        permissionGranted = hasPermission(Manifest.permission.CAMERA)
        setContent {
            KiFiveTheme {
                KiFiveRoot(
                    controller = controller,
                    permissionGranted = permissionGranted,
                    localNetworkDenied = localNetworkDenied,
                    requestPermission = ::requestPermissions,
                    setDimmed = ::setDimmed,
                )
            }
        }
        if (savedInstanceState == null) requestPermissions()
        // Window.setSustainedPerformanceMode follows the setting (only where the device supports it)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                controller.settings.flow.map { it.sustainedPerformance }.distinctUntilChanged().collect { applySustainedPerformance(it) }
            }
        }
    }

    private fun applySustainedPerformance(on: Boolean) {
        val active = on && controller.sustainedPerformanceSupported
        window.setSustainedPerformanceMode(active)
        controller.sustainedPerformanceActive = active
    }

    override fun onStart() {
        super.onStart()
        started = true
        permissionGranted = hasPermission(Manifest.permission.CAMERA)
        if (LOCAL_NETWORK != null && hasPermission(LOCAL_NETWORK)) localNetworkDenied = false
        if (permissionGranted) controller.onActivityStart()
    }

    override fun onStop() {
        started = false
        controller.onActivityStop()
        // the window's request ends when it is not visible
        controller.sustainedPerformanceActive = false
        super.onStop()
    }

    companion object {
        /** `Manifest.permission.ACCESS_LOCAL_NETWORK` (API 37); null on older releases. */
        val LOCAL_NETWORK: String? =
            if (Build.VERSION.SDK_INT >= 37) "android.permission.ACCESS_LOCAL_NETWORK" else null
    }

    /** "Screen off" mode: minimum backlight behind a black overlay (less heat, camera keeps running). */
    private fun setDimmed(dim: Boolean) {
        window.attributes = window.attributes.apply {
            screenBrightness = if (dim) 0.0f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        }
    }
}
