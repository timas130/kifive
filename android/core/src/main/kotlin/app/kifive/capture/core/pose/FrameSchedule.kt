package app.kifive.capture.core.pose

import app.kifive.capture.core.messages.PhoneMode

/** What the phone does with camera frames in each hub mode (SPEC 4.4), and how it backs off when hot. */
object FrameSchedule {
    /** Detector period on an empty scene (no person tracked, the last detection found nobody). */
    const val EMPTY_SCENE_DETECTOR_TRACK_MS = 100L
    const val EMPTY_SCENE_DETECTOR_MS = 250L

    /** At `THERMAL_STATUS_MODERATE` and above the empty-scene detector runs this much less often... */
    const val HOT_SLOWDOWN = 4L

    /** ...and outside track mode the model runs at most every this many ms (~15 fps). */
    const val HOT_MODEL_INTERVAL_MS = 66L

    /**
     * [PipelineConfig.holdBoxMs] on the phone: when the tracker loses the person, the pose model
     * keeps running on the last box for at most this long while the asynchronous detector decides.
     */
    const val HOLD_BOX_MS = 300L

    /**
     * XNNPACK threads of the CPU person detector. It runs on its own thread and never delays a
     * frame, so it does not need all cores (desktop ORT, YOLOX-tiny 416: 52 ms on 1 thread,
     * 37 ms on 2, 28 ms on 4); fewer threads leave the cores to the processing and camera threads.
     */
    const val DETECTOR_THREADS = 2

    /**
     * Run detector + pose model: always in track mode, never in calibrate mode; in preview mode
     * when [localPreview] is on (the hub's previews show the FRAME keypoints); in idle mode only
     * while the phone's own preview is on screen ([previewVisible]) and [localPreview] is on.
     */
    fun runModel(mode: PhoneMode, localPreview: Boolean, previewVisible: Boolean): Boolean = when (mode) {
        PhoneMode.TRACK -> true
        PhoneMode.CALIBRATE -> false
        PhoneMode.PREVIEW -> localPreview
        PhoneMode.IDLE -> localPreview && previewVisible
    }

    /** Send FRAMEs: in track and preview mode, when configured by a hub and the model runs. */
    fun sendFrames(mode: PhoneMode, connected: Boolean, runModel: Boolean): Boolean =
        connected && runModel && (mode == PhoneMode.TRACK || mode == PhoneMode.PREVIEW)

    /** [PipelineConfig.emptySceneDetectorMs] for [mode]; [hot] = thermal status MODERATE or worse. */
    fun emptySceneDetectorMs(mode: PhoneMode, hot: Boolean): Long =
        (if (mode == PhoneMode.TRACK) EMPTY_SCENE_DETECTOR_TRACK_MS else EMPTY_SCENE_DETECTOR_MS) * (if (hot) HOT_SLOWDOWN else 1L)

    /** Minimum time between model runs (track mode keeps the full rate for the hub). */
    fun minModelIntervalMs(mode: PhoneMode, hot: Boolean): Long =
        if (hot && mode != PhoneMode.TRACK) HOT_MODEL_INTERVAL_MS else 0L
}
