package app.kifive.capture.core.camera

import app.kifive.capture.core.camera.LockIntent.InitialExposure
import app.kifive.capture.core.camera.LockIntent.InitialFocus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class CameraSessionTest {
    private val minFocus = 10f

    @Test
    fun focusLockSurvivesSessionRebuilds() {
        // started without a remembered lock: AF scan once, then lock
        var intent = LockIntent(focusDiopters = null, autoFocusScan = true)
        assertEquals(InitialFocus.Continuous(autoScan = true), intent.initialFocus(minFocus, manualFocus = true))
        // the user taps the actor: lock at 0.33 D; a rebuild (Settings, preview detach, retry) keeps it
        intent = intent.withFocusLocked(0.33f)
        assertEquals(InitialFocus.Locked(0.33f), intent.initialFocus(minFocus, manualFocus = true))

        // started with remembered L0, re-locked to L1 for calibration: a rebuild restores L1, not L0
        var remembered = LockIntent(focusDiopters = 0.5f, autoFocusScan = true)
        assertEquals(InitialFocus.Locked(0.5f), remembered.initialFocus(minFocus, manualFocus = true))
        remembered = remembered.withFocusLocked(0.25f)
        assertEquals(InitialFocus.Locked(0.25f), remembered.initialFocus(minFocus, manualFocus = true))

        // unlock: continuous AF without an automatic re-scan + re-lock of the old distance
        remembered = remembered.withFocusUnlocked()
        assertEquals(InitialFocus.Continuous(autoScan = false), remembered.initialFocus(minFocus, manualFocus = true))
        // and a later lock again
        assertEquals(InitialFocus.Locked(0.4f), remembered.withFocusLocked(0.4f).initialFocus(minFocus, manualFocus = true))
    }

    @Test
    fun focusLimits() {
        val i = LockIntent(focusDiopters = 12f, autoFocusScan = true)
        assertEquals(InitialFocus.Locked(minFocus), i.initialFocus(minFocus, manualFocus = true))
        assertEquals(InitialFocus.Fixed, i.initialFocus(0f, manualFocus = true))
        // no CONTROL_AF_MODE_OFF: a distance cannot be locked, AF scans instead
        assertEquals(InitialFocus.Continuous(autoScan = true), i.initialFocus(minFocus, manualFocus = false))
    }

    @Test
    fun exposureCommandsSurviveSessionRebuilds() {
        val i = LockIntent(focusDiopters = null, autoFocusScan = true)
        assertEquals(InitialExposure.LOCK_WHEN_CONVERGED, i.initialExposure(InitialExposure.LOCK_WHEN_CONVERGED, manualSensor = true))
        assertEquals(InitialExposure.MANUAL, i.initialExposure(InitialExposure.MANUAL, manualSensor = true))
        assertEquals(InitialExposure.LOCK_WHEN_CONVERGED, i.initialExposure(InitialExposure.MANUAL, manualSensor = false))
        assertEquals(InitialExposure.CONTINUOUS, i.initialExposure(InitialExposure.CONTINUOUS, manualSensor = true))
        // unlocked by a command: stays continuous after a rebuild
        val unlocked = i.withExposureLocked(false)
        assertEquals(InitialExposure.CONTINUOUS, unlocked.initialExposure(InitialExposure.LOCK_WHEN_CONVERGED, manualSensor = true))
        assertEquals(InitialExposure.CONTINUOUS, unlocked.initialExposure(InitialExposure.MANUAL, manualSensor = true))
        // locked by a command: locks again after a rebuild, even in continuous mode
        val locked = unlocked.withExposureLocked(true)
        assertEquals(InitialExposure.LOCK_WHEN_CONVERGED, locked.initialExposure(InitialExposure.CONTINUOUS, manualSensor = true))
        assertEquals(InitialExposure.MANUAL, locked.initialExposure(InitialExposure.MANUAL, manualSensor = true))
        // focus actions leave the exposure decision alone
        assertEquals(locked.exposureLocked, locked.withFocusUnlocked().exposureLocked)
    }

    @Test
    fun reopenBackoff() {
        assertEquals(listOf(1000L, 2000L, 5000L, 10000L, 10000L), (0..4).map { ReopenBackoff.delayMs(it) })
        assertEquals(1000L, ReopenBackoff.delayMs(-1))
    }
}
