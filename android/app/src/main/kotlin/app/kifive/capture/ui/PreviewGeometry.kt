package app.kifive.capture.ui

import android.content.Context
import android.hardware.display.DisplayManager
import android.os.Handler
import android.os.Looper
import android.view.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import app.kifive.capture.camera.CameraController
import app.kifive.capture.core.camera.DisplayMapping
import app.kifive.capture.core.geometry.Affine2

/**
 * Geometry shared by the camera preview and the keypoint overlay, so both line up.
 *
 * Keypoints live in the raw sensor orientation of the ImageReader frames (SPEC 2.1). On screen the
 * image is rotated clockwise by `A = SENSOR_ORIENTATION - displayRotation` (back camera) and
 * fitted into the view ([mapping], continuous image coordinates -> view pixels).
 *
 * A Camera2 preview stream drawn by a TextureView is already rotated by `SENSOR_ORIENTATION`
 * (into the device's natural orientation) by the SurfaceTexture transform and stretched to the
 * view; [textureMatrix] (for `TextureView.setTransform`) undoes the stretch and applies the
 * remaining rotation and the fit: `M = F ∘ R_S⁻¹ ∘ D⁻¹`. The preview stream has the YUV
 * stream's aspect ratio (same field of view), so YUV pixel units can stand in for preview pixels.
 */
class PreviewGeometry(cam: CameraController.CameraInfo, viewW: Float, viewH: Float, displayRotationDeg: Int) {
    val rotationDeg: Int = Math.floorMod(cam.sensorOrientation - displayRotationDeg, 360) / 90 * 90
    val mapping = DisplayMapping(cam.width, cam.height, rotationDeg, viewW.toDouble(), viewH.toDouble())

    /** 3x3 values for android.graphics.Matrix.setValues. */
    val textureMatrix: FloatArray = run {
        val s = Math.floorMod(cam.sensorOrientation, 360) / 90 * 90
        val natW = if (s % 180 == 0) cam.width else cam.height
        val natH = if (s % 180 == 0) cam.height else cam.width
        // pure rotation into the natural orientation (view = rotated size -> scale 1, no offset)
        val rs = DisplayMapping(cam.width, cam.height, s, natW.toDouble(), natH.toDouble()).matrix
        val d = Affine2(viewW.toDouble() / natW, 0.0, 0.0, 0.0, viewH.toDouble() / natH, 0.0)
        val m = mapping.matrix.compose(rs.inverse()).compose(d.inverse())
        floatArrayOf(
            m.m00.toFloat(), m.m01.toFloat(), m.m02.toFloat(),
            m.m10.toFloat(), m.m11.toFloat(), m.m12.toFloat(),
            0f, 0f, 1f,
        )
    }

    /** View point -> normalised raw-image coordinates ([0,1]², for tap-to-focus). */
    fun viewToNormalised(x: Float, y: Float): Pair<Double, Double> {
        val p = mapping.viewToImage(x.toDouble(), y.toDouble())
        return (p[0] / mapping.imageW) to (p[1] / mapping.imageH)
    }
}

/** Current display rotation in degrees (0/90/180/270), tracking 180-degree flips too. */
@Composable
fun rememberDisplayRotationDeg(): Int {
    val view = LocalView.current
    val context = LocalContext.current
    var rot by remember { mutableIntStateOf(view.display?.rotation ?: Surface.ROTATION_0) }
    DisposableEffect(view) {
        val dm = context.getSystemService(Context.DISPLAY_SERVICE) as DisplayManager
        val l = object : DisplayManager.DisplayListener {
            override fun onDisplayAdded(displayId: Int) = Unit
            override fun onDisplayRemoved(displayId: Int) = Unit
            override fun onDisplayChanged(displayId: Int) {
                view.display?.rotation?.let { rot = it }
            }
        }
        dm.registerDisplayListener(l, Handler(Looper.getMainLooper()))
        onDispose { dm.unregisterDisplayListener(l) }
    }
    val conf = LocalConfiguration.current
    LaunchedEffect(conf) { view.display?.rotation?.let { rot = it } }
    return when (rot) {
        Surface.ROTATION_90 -> 90
        Surface.ROTATION_180 -> 180
        Surface.ROTATION_270 -> 270
        else -> 0
    }
}
