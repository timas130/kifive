package app.kifive.capture.core.camera

/**
 * The live focus / exposure decisions of a camera, kept across capture-session rebuilds
 * (preview attached or detached, configure retries, reopen after an error), so a rebuild
 * restores what the user or the hub locked last instead of the state the camera was started
 * with. A new [LockIntent] is made only by a real start (from the persisted settings).
 */
data class LockIntent(
    /** Focus distance to lock (diopters); null = not locked. */
    val focusDiopters: Float?,
    /** Without a lock: one AF scan shortly after the session starts, then lock where it settled. */
    val autoFocusScan: Boolean,
    /** Explicit exposure lock: null = as configured, true = locked by a command, false = unlocked by a command. */
    val exposureLocked: Boolean? = null,
) {
    /** How a session starts its focus. */
    sealed interface InitialFocus {
        data object Fixed : InitialFocus
        data class Locked(val diopters: Float) : InitialFocus
        data class Continuous(val autoScan: Boolean) : InitialFocus
    }

    /** How a session starts its exposure. */
    enum class InitialExposure { CONTINUOUS, LOCK_WHEN_CONVERGED, MANUAL }

    fun withFocusLocked(diopters: Float): LockIntent = copy(focusDiopters = diopters)

    /** Unlocked focus stays in continuous AF (no automatic re-scan and re-lock after a rebuild). */
    fun withFocusUnlocked(): LockIntent = copy(focusDiopters = null, autoFocusScan = false)

    fun withExposureLocked(locked: Boolean): LockIntent = copy(exposureLocked = locked)

    /**
     * [minFocusDiopters] = `LENS_INFO_MINIMUM_FOCUS_DISTANCE` (0 = fixed focus);
     * [manualFocus] = `CONTROL_AF_MODE_OFF` is available (a distance can be locked).
     */
    fun initialFocus(minFocusDiopters: Float, manualFocus: Boolean): InitialFocus = when {
        minFocusDiopters <= 0f -> InitialFocus.Fixed
        focusDiopters != null && manualFocus -> InitialFocus.Locked(focusDiopters.coerceIn(0f, minFocusDiopters))
        else -> InitialFocus.Continuous(autoFocusScan)
    }

    /** [configured] = the exposure mode of the settings; [manualSensor] = MANUAL_SENSOR capability. */
    fun initialExposure(configured: InitialExposure, manualSensor: Boolean): InitialExposure {
        val base = if (configured == InitialExposure.MANUAL && !manualSensor) InitialExposure.LOCK_WHEN_CONVERGED else configured
        return when (exposureLocked) {
            null -> base
            false -> InitialExposure.CONTINUOUS
            true -> if (base == InitialExposure.MANUAL) InitialExposure.MANUAL else InitialExposure.LOCK_WHEN_CONVERGED
        }
    }
}

/** Delays between attempts to reopen a camera that was disconnected or failed. */
object ReopenBackoff {
    private val DELAYS_MS = longArrayOf(1000, 2000, 5000, 10000)

    /** Delay before the next attempt after [failures] failed attempts in a row (0 = the first). */
    fun delayMs(failures: Int): Long = DELAYS_MS[failures.coerceIn(0, DELAYS_MS.size - 1)]
}
