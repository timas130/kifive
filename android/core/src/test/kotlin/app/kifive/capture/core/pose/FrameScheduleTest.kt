package app.kifive.capture.core.pose

import app.kifive.capture.core.messages.PhoneMode
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class FrameScheduleTest {
    @Test
    fun previewModeSendsFramesWhenTheModelRuns() {
        // track: always model + FRAMEs (when configured by a hub)
        assertTrue(FrameSchedule.runModel(PhoneMode.TRACK, localPreview = false, previewVisible = false))
        assertTrue(FrameSchedule.sendFrames(PhoneMode.TRACK, connected = true, runModel = true))
        assertFalse(FrameSchedule.sendFrames(PhoneMode.TRACK, connected = false, runModel = true))
        // preview: keypoints for the hub's previews, like the simulator / virtual phones
        val preview = FrameSchedule.runModel(PhoneMode.PREVIEW, localPreview = true, previewVisible = false)
        assertTrue(preview)
        assertTrue(FrameSchedule.sendFrames(PhoneMode.PREVIEW, connected = true, runModel = preview))
        assertFalse(FrameSchedule.runModel(PhoneMode.PREVIEW, localPreview = false, previewVisible = true))
        assertFalse(FrameSchedule.sendFrames(PhoneMode.PREVIEW, connected = true, runModel = false))
        // calibrate: JPEGs only
        assertFalse(FrameSchedule.runModel(PhoneMode.CALIBRATE, localPreview = true, previewVisible = true))
        // idle: the model only runs for the phone's own visible preview, and sends nothing
        assertTrue(FrameSchedule.runModel(PhoneMode.IDLE, localPreview = true, previewVisible = true))
        assertFalse(FrameSchedule.runModel(PhoneMode.IDLE, localPreview = true, previewVisible = false))
        assertFalse(FrameSchedule.sendFrames(PhoneMode.IDLE, connected = true, runModel = true))
    }

    @Test
    fun emptySceneAndThermalBackoff() {
        assertEquals(100L, FrameSchedule.emptySceneDetectorMs(PhoneMode.TRACK, hot = false))
        assertEquals(250L, FrameSchedule.emptySceneDetectorMs(PhoneMode.PREVIEW, hot = false))
        assertEquals(400L, FrameSchedule.emptySceneDetectorMs(PhoneMode.TRACK, hot = true))
        assertEquals(1000L, FrameSchedule.emptySceneDetectorMs(PhoneMode.IDLE, hot = true))
        assertEquals(0L, FrameSchedule.minModelIntervalMs(PhoneMode.TRACK, hot = true))
        assertEquals(0L, FrameSchedule.minModelIntervalMs(PhoneMode.PREVIEW, hot = false))
        assertEquals(66L, FrameSchedule.minModelIntervalMs(PhoneMode.PREVIEW, hot = true))
    }
}
