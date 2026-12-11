package app.kifive.capture.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val Scheme = darkColorScheme(
    primary = Color(0xFF7FD1AE),
    onPrimary = Color(0xFF00382A),
    secondary = Color(0xFFB2CCC0),
    tertiary = Color(0xFFFFB870),
    background = Color(0xFF0E1412),
    surface = Color(0xFF151C19),
    error = Color(0xFFFF8A80),
)

@Composable
fun KiFiveTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = Scheme, content = content)
}

/** Overlay colours per keypoint group. */
object OverlayColors {
    val body = Color(0xFF7FD1AE)
    val left = Color(0xFF64B5F6)
    val right = Color(0xFFFFB74D)
    val face = Color(0xFFE0E0E0)
    val box = Color(0xFFFFF176)
    val panel = Color(0xB0000000)
}
