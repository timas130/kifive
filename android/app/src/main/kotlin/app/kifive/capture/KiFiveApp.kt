package app.kifive.capture

import android.app.Application

/** Holds the application-scoped [CaptureController] (survives activity recreation). */
class KiFiveApp : Application() {
    lateinit var controller: CaptureController
        private set

    override fun onCreate() {
        super.onCreate()
        controller = CaptureController(this, AppSettings(this))
    }
}
